//! Complex Tensor-Cross Interpolation (TCI / PRRLU) MPS surrogate sampler
//! for [`TensorNetworkBackend`].
//!
//! Builds a right-canonical MPS approximation of the circuit state by querying an
//! undoubled single-copy ket amplitude oracle `<x|psi>` through two-site complete-pivoted
//! rank-revealing LU sweeps with global pivot enrichment. Validates the surrogate with
//! the exact right-canonical squared norm `||psi_TCI||^2` and a 200-sample amplitude
//! residual check before drawing Born samples in parallel.

use num_complex::Complex64;
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use smallvec::{SmallVec, smallvec};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::backend::{BasisSamples, NORM_CLAMP_MIN};
use crate::error::{PrismError, Result};
use crate::hash::FxHashMap;

use super::TensorNetworkBackend;
use super::plan::{ContractionPlan, plan_with_restarts};
use super::slice::{ContractionLimits, contract_within_with_pool};
use super::tensor::{BufferPool, Tensor, contract_with};

/// Minimum shot count for `BackendKind::TensorNetworkTci` to engage TCI above the dense
/// probability cap; smaller shot counts stay on exact sequential conditional sampling.
pub(super) const TCI_MIN_SHOTS: usize = 200;

/// Maximum alternating two-site PRRLU sweeps.
const MAX_TCI_SWEEPS: usize = 4;

/// Initial random bitstring probes used to locate non-zero support before sweeping.
const INITIAL_PROBES: usize = 256;

/// Candidate bitstrings inspected per global enrichment round.
const GLOBAL_ENRICH_PROBES: usize = 32;

/// Maximum distinct high-residual bitstrings injected per enrichment round.
const GLOBAL_ENRICH_MAX_INJECT: usize = 4;

/// Fresh validation bitstrings checked against exact ket amplitudes before sampling.
const VALIDATION_PROBES: usize = 200;

/// Relative singular-value cutoff for stabilized core assembly `A_k = T_k P_k^+`.
const PINV_REL_CUT: f64 = 1e-13;

/// Configuration for TCI high-shot sampling on [`TensorNetworkBackend`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct TciConfig {
    pub(crate) max_bond_dim: usize,
    pub(crate) tolerance: f64,
}

/// Self-diagnostic metrics captured from the latest TCI surrogate build.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TciReport {
    #[cfg(test)]
    pub(crate) norm_sq: f64,
    #[cfg(test)]
    pub(crate) val_rel_err: f64,
    #[cfg(test)]
    pub(crate) max_bond_used: usize,
    #[cfg(test)]
    pub(crate) oracle_calls: usize,
    pub(crate) fidelity_lower_bound: f64,
}

/// Bit-packed computational-basis key supporting arbitrary qubit counts inline up to 128q.
type BitKey = SmallVec<[u64; 2]>;

#[inline]
fn words_for_bits(bits: usize) -> usize {
    bits.div_ceil(64)
}

#[inline]
fn zero_key(bits: usize) -> BitKey {
    smallvec![0u64; words_for_bits(bits)]
}

#[inline]
fn key_get(key: &BitKey, bit: usize) -> bool {
    ((key[bit >> 6] >> (bit & 63)) & 1) != 0
}

#[inline]
fn key_set(key: &mut BitKey, bit: usize, val: bool) {
    if val {
        key[bit >> 6] |= 1u64 << (bit & 63);
    } else {
        key[bit >> 6] &= !(1u64 << (bit & 63));
    }
}

#[inline]
fn key_slice(src: &BitKey, start: usize, len: usize) -> BitKey {
    let mut dst = zero_key(len);
    for i in 0..len {
        if key_get(src, start + i) {
            key_set(&mut dst, i, true);
        }
    }
    dst
}

#[inline]
fn key_append_bit(prefix: &BitKey, prefix_len: usize, bit: bool) -> BitKey {
    let mut dst = zero_key(prefix_len + 1);
    for i in 0..prefix_len {
        if key_get(prefix, i) {
            key_set(&mut dst, i, true);
        }
    }
    if bit {
        key_set(&mut dst, prefix_len, true);
    }
    dst
}

#[inline]
fn key_prepend_bit(bit: bool, suffix: &BitKey, suffix_len: usize) -> BitKey {
    let mut dst = zero_key(suffix_len + 1);
    if bit {
        key_set(&mut dst, 0, true);
    }
    for i in 0..suffix_len {
        if key_get(suffix, i) {
            key_set(&mut dst, i + 1, true);
        }
    }
    dst
}

#[inline]
fn key_concat(left: &BitKey, left_len: usize, right: &BitKey, right_len: usize) -> BitKey {
    let mut dst = zero_key(left_len + right_len);
    for i in 0..left_len {
        if key_get(left, i) {
            key_set(&mut dst, i, true);
        }
    }
    for j in 0..right_len {
        if key_get(right, j) {
            key_set(&mut dst, left_len + j, true);
        }
    }
    dst
}

#[inline]
fn key_concat3(
    left: &BitKey,
    left_len: usize,
    mid: bool,
    right: &BitKey,
    right_len: usize,
) -> BitKey {
    let mut dst = zero_key(left_len + 1 + right_len);
    for i in 0..left_len {
        if key_get(left, i) {
            key_set(&mut dst, i, true);
        }
    }
    if mid {
        key_set(&mut dst, left_len, true);
    }
    for j in 0..right_len {
        if key_get(right, j) {
            key_set(&mut dst, left_len + 1 + j, true);
        }
    }
    dst
}

fn random_key(rng: &mut ChaCha8Rng, n: usize) -> BitKey {
    let words = words_for_bits(n);
    let mut key: BitKey = smallvec![0u64; words];
    for w in &mut key {
        *w = rng.random::<u64>();
    }
    let rem = n & 63;
    if rem != 0
        && let Some(last) = key.last_mut()
    {
        *last &= (1u64 << rem) - 1;
    }
    key
}

/// Key-independent subtrees contracted once and replayed with borrowed leaf tensors.
struct HoistedPlan {
    leaf_count: usize,
    num_steps: usize,
    dep: Vec<bool>,
    hoisted: Vec<Option<Tensor>>,
    active_pairs: Vec<(usize, usize, usize)>,
    dep_roots: Vec<usize>,
    clean_scalar: Complex64,
}

impl HoistedPlan {
    fn build(template: &[Tensor], base: usize, plan: &ContractionPlan) -> Option<Self> {
        let leaf_count = template.len();
        let num_steps = plan.pairs.len();
        let total_slots = leaf_count + num_steps;
        let mut dep = vec![false; total_slots];
        for slot in &mut dep[base..leaf_count] {
            *slot = true;
        }
        let mut live = vec![false; total_slots];
        for slot in &mut live[..leaf_count] {
            *slot = true;
        }

        let mut hoisted: Vec<Option<Tensor>> = (0..num_steps).map(|_| None).collect();
        let mut active_pairs = Vec::new();
        let mut pool = BufferPool::default();

        for (step, &(i, j)) in plan.pairs.iter().enumerate() {
            let dst = leaf_count + step;
            live[i] = false;
            live[j] = false;
            live[dst] = true;
            if dep[i] || dep[j] {
                dep[dst] = true;
                active_pairs.push((i, j, step));
            } else {
                let owned_a = (i >= leaf_count).then(|| hoisted[i - leaf_count].take().unwrap());
                let owned_b = (j >= leaf_count).then(|| hoisted[j - leaf_count].take().unwrap());
                let a_ref = owned_a.as_ref().unwrap_or_else(|| &template[i]);
                let b_ref = owned_b.as_ref().unwrap_or_else(|| &template[j]);
                let out = contract_with(a_ref, b_ref, &mut pool);
                if let Some(a) = owned_a {
                    pool.give(a.data);
                }
                if let Some(b) = owned_b {
                    pool.give(b.data);
                }
                hoisted[step] = Some(out);
            }
        }

        let mut clean_scalar = Complex64::new(1.0, 0.0);
        let mut dep_roots = Vec::new();
        for idx in 0..total_slots {
            if !live[idx] {
                continue;
            }
            if dep[idx] {
                dep_roots.push(idx);
            } else {
                let t = if idx < leaf_count {
                    &template[idx]
                } else {
                    hoisted[idx - leaf_count].as_ref()?
                };
                if !t.legs.is_empty() || t.data.len() != 1 {
                    return None;
                }
                clean_scalar *= t.data[0];
            }
        }

        Some(Self {
            leaf_count,
            num_steps,
            dep,
            hoisted,
            active_pairs,
            dep_roots,
            clean_scalar,
        })
    }
}

/// Memoized single-copy ket amplitude oracle `<x|psi>` backed by one cached contraction plan.
struct TnAmplitudeOracle {
    template: Vec<Tensor>,
    ket_zero: Vec<Tensor>,
    ket_one: Vec<Tensor>,
    base: usize,
    num_qubits: usize,
    plan: ContractionPlan,
    hoisted: Option<HoistedPlan>,
    limits: ContractionLimits,
    cache: FxHashMap<BitKey, Complex64>,
}

impl TnAmplitudeOracle {
    fn new(tn: &TensorNetworkBackend) -> Self {
        let one = Complex64::new(1.0, 0.0);
        let zero = Complex64::new(0.0, 0.0);
        let base = tn.tensors.len();
        let mut template = Vec::with_capacity(base + tn.num_qubits);
        template.extend(tn.tensors.iter().cloned());
        let mut ket_zero = Vec::with_capacity(tn.num_qubits);
        let mut ket_one = Vec::with_capacity(tn.num_qubits);
        for &leg in &tn.output_legs {
            let z_t = Tensor {
                data: vec![one, zero],
                shape: smallvec![2],
                legs: smallvec![leg],
            };
            let o_t = Tensor {
                data: vec![zero, one],
                shape: smallvec![2],
                legs: smallvec![leg],
            };
            template.push(z_t.clone());
            ket_zero.push(z_t);
            ket_one.push(o_t);
        }
        let plan = plan_with_restarts(&template);
        let limits = ContractionLimits::new(&tn.limits, None);
        let hoisted = if plan.peak <= limits.peak_cap {
            HoistedPlan::build(&template, base, &plan)
        } else {
            None
        };
        Self {
            template,
            ket_zero,
            ket_one,
            base,
            num_qubits: tn.num_qubits,
            plan,
            hoisted,
            limits,
            cache: FxHashMap::default(),
        }
    }

    fn make_slots(&self) -> Vec<Option<Tensor>> {
        match &self.hoisted {
            Some(hp) => (0..hp.num_steps).map(|_| None).collect(),
            None => Vec::new(),
        }
    }

    fn eval_uncached(
        &self,
        key: &BitKey,
        slots: &mut [Option<Tensor>],
        pool: &mut BufferPool,
    ) -> Result<Complex64> {
        if let Some(hp) = &self.hoisted {
            let base = self.base;
            let leaf_count = hp.leaf_count;
            for &(i, j, dst_step) in &hp.active_pairs {
                let owned_a = (i >= leaf_count && hp.dep[i])
                    .then(|| slots[i - leaf_count].take().expect("active operand live"));
                let owned_b = (j >= leaf_count && hp.dep[j])
                    .then(|| slots[j - leaf_count].take().expect("active operand live"));
                let a_ref = if let Some(ref t) = owned_a {
                    t
                } else if i < base {
                    &self.template[i]
                } else if i < leaf_count {
                    let q = i - base;
                    if key_get(key, q) {
                        &self.ket_one[q]
                    } else {
                        &self.ket_zero[q]
                    }
                } else {
                    hp.hoisted[i - leaf_count]
                        .as_ref()
                        .expect("hoisted operand live")
                };
                let b_ref = if let Some(ref t) = owned_b {
                    t
                } else if j < base {
                    &self.template[j]
                } else if j < leaf_count {
                    let q = j - base;
                    if key_get(key, q) {
                        &self.ket_one[q]
                    } else {
                        &self.ket_zero[q]
                    }
                } else {
                    hp.hoisted[j - leaf_count]
                        .as_ref()
                        .expect("hoisted operand live")
                };
                let out = contract_with(a_ref, b_ref, pool);
                if let Some(a) = owned_a {
                    pool.give(a.data);
                }
                if let Some(b) = owned_b {
                    pool.give(b.data);
                }
                slots[dst_step] = Some(out);
            }

            let mut val = hp.clean_scalar;
            for &root in &hp.dep_roots {
                if root < base {
                    val *= self.template[root].data[0];
                } else if root < leaf_count {
                    let q = root - base;
                    val *= if key_get(key, q) {
                        self.ket_one[q].data[0]
                    } else {
                        self.ket_zero[q].data[0]
                    };
                } else {
                    let t = slots[root - leaf_count].take().expect("dep root live");
                    debug_assert!(t.legs.is_empty(), "amplitude closes every output leg");
                    val *= t.data[0];
                    pool.give(t.data);
                }
            }
            return Ok(val);
        }

        let one = Complex64::new(1.0, 0.0);
        let zero = Complex64::new(0.0, 0.0);
        let mut network = self.template.clone();
        for q in 0..self.num_qubits {
            if key_get(key, q) {
                network[self.base + q].data[0] = zero;
                network[self.base + q].data[1] = one;
            }
        }
        let result = contract_within_with_pool(
            &mut network,
            &self.plan,
            self.limits,
            "tensornetwork_tci",
            "tci amplitude",
            pool,
        )?;
        debug_assert!(result.legs.is_empty(), "amplitude closes every output leg");
        Ok(result.data[0])
    }

    /// Evaluate every requested bitstring, computing unseen entries in parallel and storing
    /// all results in the memoization table.
    fn eval_batch(&mut self, keys: &[BitKey]) -> Result<Vec<Complex64>> {
        let mut missing: Vec<BitKey> = Vec::new();
        let mut seen_missing: FxHashMap<BitKey, ()> = FxHashMap::default();
        for k in keys {
            if !self.cache.contains_key(k) && seen_missing.insert(k.clone(), ()).is_none() {
                missing.push(k.clone());
            }
        }

        if !missing.is_empty() {
            #[cfg(feature = "parallel")]
            let computed: Result<Vec<Complex64>> = if missing.len() >= 4 {
                crate::backend::with_serial_kernels(|| {
                    missing
                        .par_iter()
                        .map_init(
                            || (BufferPool::default(), self.make_slots()),
                            |(pool, slots), k| self.eval_uncached(k, slots, pool),
                        )
                        .collect()
                })
            } else {
                let mut pool = BufferPool::default();
                let mut slots = self.make_slots();
                missing
                    .iter()
                    .map(|k| self.eval_uncached(k, &mut slots, &mut pool))
                    .collect()
            };

            #[cfg(not(feature = "parallel"))]
            let computed: Result<Vec<Complex64>> = {
                let mut pool = BufferPool::default();
                let mut slots = self.make_slots();
                missing
                    .iter()
                    .map(|k| self.eval_uncached(k, &mut slots, &mut pool))
                    .collect()
            };

            let values = computed?;
            for (k, v) in missing.into_iter().zip(values) {
                self.cache.insert(k, v);
            }
        }

        Ok(keys.iter().map(|k| self.cache[k]).collect())
    }

    #[cfg(test)]
    fn oracle_calls(&self) -> usize {
        self.cache.len()
    }
}

/// Three-index MPS site tensor stored row-major with shape `(left, 2, right)`.
#[derive(Clone)]
struct MpsCore {
    left: usize,
    right: usize,
    data: Vec<Complex64>,
}

impl MpsCore {
    #[inline]
    fn idx(&self, a: usize, s: usize, b: usize) -> usize {
        (a * 2 + s) * self.right + b
    }
}

/// Evaluate `<key | psi_MPS>` on a sequence of MPS cores.
fn eval_mps(cores: &[MpsCore], key: &BitKey) -> Complex64 {
    let zero = Complex64::new(0.0, 0.0);
    let mut cur = vec![Complex64::new(1.0, 0.0)];
    let mut next = Vec::new();
    for (k, core) in cores.iter().enumerate() {
        let s = usize::from(key_get(key, k));
        next.clear();
        next.resize(core.right, zero);
        for (a, &va) in cur.iter().enumerate() {
            if va == zero {
                continue;
            }
            let base = (a * 2 + s) * core.right;
            let row = &core.data[base..base + core.right];
            for (dst, &w) in next.iter_mut().zip(row) {
                *dst += va * w;
            }
        }
        std::mem::swap(&mut cur, &mut next);
    }
    cur.first().copied().unwrap_or(zero)
}

/// Complete-pivoted rank-revealing LU on row-major `m x p` complex matrix `pi`.
/// Returns `(row_pivots, col_pivots, max_residual)` keeping at least 1 and at most `max_rank`
/// pivots.
fn prrlu_select_pivots(
    pi: &[Complex64],
    m: usize,
    p: usize,
    max_rank: usize,
    abs_tol: f64,
) -> (Vec<usize>, Vec<usize>, f64) {
    let zero = Complex64::new(0.0, 0.0);
    let mut res = pi.to_vec();
    let mut active_rows: Vec<usize> = (0..m).collect();
    let mut active_cols: Vec<usize> = (0..p).collect();
    let lim = max_rank.min(m).min(p);
    let mut row_pivots = Vec::with_capacity(lim);
    let mut col_pivots = Vec::with_capacity(lim);
    let mut piv_row = vec![zero; p];

    let mut max_rem = 0.0f64;
    for step in 0..lim {
        let mut best_norm = -1.0f64;
        let mut best_ri = 0usize;
        let mut best_ci = 0usize;
        for (ri, &r) in active_rows.iter().enumerate() {
            let row = &res[r * p..(r + 1) * p];
            for (ci, &c) in active_cols.iter().enumerate() {
                let n2 = row[c].norm_sqr();
                if n2 > best_norm {
                    best_norm = n2;
                    best_ri = ri;
                    best_ci = ci;
                }
            }
        }
        let best_mag = if best_norm > 0.0 {
            best_norm.sqrt()
        } else {
            0.0
        };
        if step > 0 && best_mag <= abs_tol {
            max_rem = best_mag;
            break;
        }
        let best_r = active_rows.swap_remove(best_ri);
        let best_c = active_cols.swap_remove(best_ci);
        row_pivots.push(best_r);
        col_pivots.push(best_c);

        let piv = res[best_r * p + best_c];
        if piv.norm_sqr() <= 1e-300 {
            max_rem = 0.0;
            break;
        }
        let inv_piv = Complex64::new(1.0, 0.0) / piv;
        let src_row = &res[best_r * p..(best_r + 1) * p];
        for &c in &active_cols {
            piv_row[c] = src_row[c];
        }
        for &r in &active_rows {
            let factor = res[r * p + best_c] * inv_piv;
            if factor == zero {
                continue;
            }
            let row = &mut res[r * p..(r + 1) * p];
            for &c in &active_cols {
                row[c] -= factor * piv_row[c];
            }
        }
    }

    if row_pivots.len() == lim {
        let mut rem_n2 = 0.0f64;
        for &r in &active_rows {
            let row = &res[r * p..(r + 1) * p];
            for &c in &active_cols {
                rem_n2 = rem_n2.max(row[c].norm_sqr());
            }
        }
        max_rem = rem_n2.sqrt();
    }

    (row_pivots, col_pivots, max_rem)
}

/// SVD-stabilized pseudoinverse of row-major `r x r` complex matrix `p_mat`.
fn pinv_svd(p_mat: &[Complex64], r: usize) -> Vec<Complex64> {
    let zero = Complex64::new(0.0, 0.0);
    if r == 0 {
        return Vec::new();
    }
    if r == 1 {
        let v = p_mat[0];
        return vec![if v.norm_sqr() > 1e-300 {
            Complex64::new(1.0, 0.0) / v
        } else {
            zero
        }];
    }

    #[cfg(feature = "parallel")]
    {
        use faer::{Mat, c64};
        let a = Mat::<c64>::from_fn(r, r, |i, j| {
            let z = p_mat[i * r + j];
            c64::new(z.re, z.im)
        });
        if let Ok(svd) = a.thin_svd() {
            let u = svd.U();
            let s = svd.S();
            let v = svd.V();
            let mut s_max = 0.0f64;
            for k in 0..r {
                s_max = s_max.max(s[k].re.abs());
            }
            let cut = s_max * PINV_REL_CUT;
            let mut inv_s = vec![0.0f64; r];
            for k in 0..r {
                let sv = s[k].re;
                if sv > cut {
                    inv_s[k] = 1.0 / sv;
                }
            }
            // P^+ = V * diag(inv_s) * U^H
            let mut out = vec![zero; r * r];
            for i in 0..r {
                for j in 0..r {
                    let mut acc = zero;
                    for k in 0..r {
                        let is = inv_s[k];
                        if is == 0.0 {
                            continue;
                        }
                        let vik = Complex64::new(v[(i, k)].re, v[(i, k)].im);
                        let ujk = Complex64::new(u[(j, k)].re, -u[(j, k)].im);
                        acc += vik * (ujk * is);
                    }
                    out[i * r + j] = acc;
                }
            }
            return out;
        }
    }

    // Column-major input for crate Jacobi thin SVD fallback.
    let mut col_major = vec![zero; r * r];
    for i in 0..r {
        for j in 0..r {
            col_major[j * r + i] = p_mat[i * r + j];
        }
    }
    let svd = crate::linalg::svd_jacobi(&col_major, r, r);
    let s_max = svd.s.first().copied().unwrap_or(0.0);
    let cut = s_max * PINV_REL_CUT;
    let mut out = vec![zero; r * r];
    for i in 0..r {
        for j in 0..r {
            let mut acc = zero;
            for k in 0..r {
                let sv = svd.s[k];
                if sv <= cut {
                    continue;
                }
                let vik = svd.vt[k * r + i].conj();
                let ujk_conj = svd.u[k * r + j].conj();
                acc += vik * (ujk_conj / sv);
            }
            out[i * r + j] = acc;
        }
    }
    out
}

/// Thin QR factorization of row-major `rows x cols` complex matrix `m` (`rows >= 1, cols >= 1`).
/// Returns `(q, r_mat, rank)` where `q` is row-major `rows x rank` with orthonormal columns
/// and `r_mat` is row-major `rank x cols` satisfying `m == q * r_mat`.
fn thin_qr_complex(
    m: &[Complex64],
    rows: usize,
    cols: usize,
) -> (Vec<Complex64>, Vec<Complex64>, usize) {
    let rank = rows.min(cols);
    let zero = Complex64::new(0.0, 0.0);

    #[cfg(feature = "parallel")]
    {
        use faer::{Mat, c64};
        let mat = Mat::<c64>::from_fn(rows, cols, |i, j| {
            let z = m[i * cols + j];
            c64::new(z.re, z.im)
        });
        let qr = mat.qr();
        let q_mat = qr.compute_thin_Q();
        let r_tri = qr.R();
        let mut q = vec![zero; rows * rank];
        for i in 0..rows {
            for k in 0..rank {
                let z = q_mat[(i, k)];
                q[i * rank + k] = Complex64::new(z.re, z.im);
            }
        }
        let mut r_out = vec![zero; rank * cols];
        for k in 0..rank {
            for j in k..cols {
                let z = r_tri[(k, j)];
                r_out[k * cols + j] = Complex64::new(z.re, z.im);
            }
        }
        (q, r_out, rank)
    }

    #[cfg(not(feature = "parallel"))]
    {
        // Two-pass Modified Gram-Schmidt with Householder-free fallback when faer is absent.
        let mut q_cols: Vec<Vec<Complex64>> = Vec::with_capacity(rank);
        let mut r_out = vec![zero; rank * cols];
        for j in 0..cols {
            let mut v: Vec<Complex64> = (0..rows).map(|i| m[i * cols + j]).collect();
            let k_lim = q_cols.len();
            for _ in 0..2 {
                for (k, qk) in q_cols.iter().enumerate().take(k_lim) {
                    let mut dot = zero;
                    for (vi, &qki) in v.iter().zip(qk.iter()) {
                        dot += qki.conj() * *vi;
                    }
                    r_out[k * cols + j] += dot;
                    for (vi, &qki) in v.iter_mut().zip(qk.iter()) {
                        *vi -= dot * qki;
                    }
                }
            }
            if q_cols.len() < rank {
                let nrm = v.iter().map(Complex64::norm_sqr).sum::<f64>().sqrt();
                let k = q_cols.len();
                r_out[k * cols + j] = Complex64::new(nrm, 0.0);
                if nrm > 1e-30 {
                    let inv = 1.0 / nrm;
                    for vi in &mut v {
                        *vi *= inv;
                    }
                } else {
                    v.fill(zero);
                }
                q_cols.push(v);
            }
        }
        let mut q = vec![zero; rows * rank];
        for (k, qk) in q_cols.iter().enumerate() {
            for (i, &val) in qk.iter().enumerate() {
                q[i * rank + k] = val;
            }
        }
        (q, r_out, rank)
    }
}

/// Assemble un-normalized TCI MPS cores `A_k = T_k * P_{k+1}^+` (`k < n-1`), `A_{n-1} = T_{n-1}`.
fn assemble_tci_cores(
    oracle: &mut TnAmplitudeOracle,
    i_sets: &[Vec<BitKey>],
    j_sets: &[Vec<BitKey>],
) -> Result<Vec<MpsCore>> {
    let n = oracle.num_qubits;
    let zero = Complex64::new(0.0, 0.0);

    // Pre-fetch all site-tensor and pivot-matrix queries in one parallel batch.
    let mut keys = Vec::new();
    for k in 0..n {
        let right_len = n - (k + 1);
        for left_key in &i_sets[k] {
            for s in 0..2 {
                for right_key in &j_sets[k + 1] {
                    keys.push(key_concat3(left_key, k, s == 1, right_key, right_len));
                }
            }
        }
    }
    for k in 1..n {
        let right_len = n - k;
        for left_key in &i_sets[k] {
            for right_key in &j_sets[k] {
                keys.push(key_concat(left_key, k, right_key, right_len));
            }
        }
    }
    let vals = oracle.eval_batch(&keys)?;

    let mut t_offsets = Vec::with_capacity(n);
    let mut t_cursor = 0usize;
    for k in 0..n {
        t_offsets.push(t_cursor);
        t_cursor += i_sets[k].len() * 2 * j_sets[k + 1].len();
    }
    let mut p_offsets = Vec::with_capacity(n);
    let mut p_cursor = t_cursor;
    for k in 0..n {
        p_offsets.push(p_cursor);
        if k + 1 < n {
            let r_r = j_sets[k + 1].len();
            p_cursor += r_r * r_r;
        }
    }

    let build_core = |k: usize| -> MpsCore {
        let r_l = i_sets[k].len();
        let r_r = j_sets[k + 1].len();
        let t_len = r_l * 2 * r_r;
        let t_data = &vals[t_offsets[k]..t_offsets[k] + t_len];

        if k + 1 < n {
            debug_assert_eq!(r_r, i_sets[k + 1].len());
            let p_len = r_r * r_r;
            let p_mat = &vals[p_offsets[k]..p_offsets[k] + p_len];
            let p_inv = pinv_svd(p_mat, r_r);
            let mut a_data = vec![zero; t_len];
            for a in 0..r_l {
                for s in 0..2 {
                    let row = &t_data[(a * 2 + s) * r_r..(a * 2 + s + 1) * r_r];
                    let dst = &mut a_data[(a * 2 + s) * r_r..(a * 2 + s + 1) * r_r];
                    for (c, &rc) in row.iter().enumerate() {
                        if rc == zero {
                            continue;
                        }
                        let p_row = &p_inv[c * r_r..(c + 1) * r_r];
                        for (d, &pv) in dst.iter_mut().zip(p_row) {
                            *d += rc * pv;
                        }
                    }
                }
            }
            MpsCore {
                left: r_l,
                right: r_r,
                data: a_data,
            }
        } else {
            MpsCore {
                left: r_l,
                right: r_r,
                data: t_data.to_vec(),
            }
        }
    };

    #[cfg(feature = "parallel")]
    let cores: Vec<MpsCore> = (0..n).into_par_iter().map(build_core).collect();
    #[cfg(not(feature = "parallel"))]
    let cores: Vec<MpsCore> = (0..n).map(build_core).collect();

    Ok(cores)
}

/// Sweep backward thin QR canonicalization so `cores[1..n]` are right-isometric and
/// return the exact global squared norm `||psi_MPS||_2^2`.
fn right_canonicalize(cores: &mut [MpsCore]) -> f64 {
    let n = cores.len();
    let zero = Complex64::new(0.0, 0.0);
    for k in (1..n).rev() {
        let left = cores[k].left;
        let right = cores[k].right;
        let rows = 2 * right;
        let mut ah = vec![zero; rows * left];
        for a in 0..left {
            for s in 0..2 {
                for b in 0..right {
                    ah[(s * right + b) * left + a] = cores[k].data[cores[k].idx(a, s, b)].conj();
                }
            }
        }
        let (q, r_mat, r_new) = thin_qr_complex(&ah, rows, left);
        let mut b_data = vec![zero; r_new * 2 * right];
        for a_new in 0..r_new {
            for s in 0..2 {
                for b in 0..right {
                    b_data[(a_new * 2 + s) * right + b] = q[(s * right + b) * r_new + a_new].conj();
                }
            }
        }
        cores[k] = MpsCore {
            left: r_new,
            right,
            data: b_data,
        };

        // Absorb `R^H` (`left x r_new`) into `cores[k - 1]` on its right bond.
        let prev_left = cores[k - 1].left;
        let mut prev_new = vec![zero; prev_left * 2 * r_new];
        for a in 0..prev_left {
            for s in 0..2 {
                let src = &cores[k - 1].data[(a * 2 + s) * left..(a * 2 + s + 1) * left];
                let dst = &mut prev_new[(a * 2 + s) * r_new..(a * 2 + s + 1) * r_new];
                for (a_new, dst_val) in dst.iter_mut().enumerate() {
                    let r_row = &r_mat[a_new * left..(a_new + 1) * left];
                    let mut acc = zero;
                    for (&sv, &rv) in src.iter().zip(r_row) {
                        acc += sv * rv.conj();
                    }
                    *dst_val = acc;
                }
            }
        }
        cores[k - 1] = MpsCore {
            left: prev_left,
            right: r_new,
            data: prev_new,
        };
    }

    cores[0].data.iter().map(Complex64::norm_sqr).sum()
}

/// Draw one computational-basis bitstring from normalized right-canonical MPS cores.
fn sample_one_from_mps(cores: &[MpsCore], rng: &mut ChaCha8Rng) -> BitKey {
    let n = cores.len();
    let zero = Complex64::new(0.0, 0.0);
    let mut key = zero_key(n);
    let mut cur = vec![Complex64::new(1.0, 0.0)];
    let mut v0 = Vec::new();
    let mut v1 = Vec::new();

    for (k, core) in cores.iter().enumerate() {
        let right = core.right;
        v0.clear();
        v0.resize(right, zero);
        v1.clear();
        v1.resize(right, zero);
        for (a, &va) in cur.iter().enumerate() {
            if va == zero {
                continue;
            }
            let base0 = (a * 2) * right;
            let base1 = (a * 2 + 1) * right;
            for b in 0..right {
                v0[b] += va * core.data[base0 + b];
                v1[b] += va * core.data[base1 + b];
            }
        }
        let p0: f64 = v0.iter().map(Complex64::norm_sqr).sum();
        let p1: f64 = v1.iter().map(Complex64::norm_sqr).sum();
        let total = (p0 + p1).max(NORM_CLAMP_MIN);
        let u = rng.random::<f64>() * total;
        let pick_one = u >= p0 && p1 > 0.0;
        if pick_one {
            key_set(&mut key, k, true);
            let inv = 1.0 / p1.sqrt().max(NORM_CLAMP_MIN);
            cur.clear();
            cur.extend(v1.iter().map(|&z| z * inv));
        } else {
            let inv = 1.0 / p0.sqrt().max(NORM_CLAMP_MIN);
            cur.clear();
            cur.extend(v0.iter().map(|&z| z * inv));
        }
    }
    key
}

/// Draw `num_shots` independent Born samples from normalized right-canonical MPS cores,
/// deterministically seeded per shot so parallel and serial builds match bit for bit.
fn sample_batch_from_mps(cores: &[MpsCore], num_shots: usize, seed: u64) -> BasisSamples {
    let n = cores.len();
    let shot_seed = |shot: usize| -> u64 {
        let mut x = seed
            ^ ((shot as u64)
                .wrapping_add(1)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15));
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^ (x >> 31)
    };

    #[cfg(feature = "parallel")]
    let keys: Vec<BitKey> = if num_shots >= 64 {
        (0..num_shots)
            .into_par_iter()
            .map(|shot| {
                let mut rng = ChaCha8Rng::seed_from_u64(shot_seed(shot));
                sample_one_from_mps(cores, &mut rng)
            })
            .collect()
    } else {
        (0..num_shots)
            .map(|shot| {
                let mut rng = ChaCha8Rng::seed_from_u64(shot_seed(shot));
                sample_one_from_mps(cores, &mut rng)
            })
            .collect()
    };

    #[cfg(not(feature = "parallel"))]
    let keys: Vec<BitKey> = (0..num_shots)
        .map(|shot| {
            let mut rng = ChaCha8Rng::seed_from_u64(shot_seed(shot));
            sample_one_from_mps(cores, &mut rng)
        })
        .collect();

    let mut samples = BasisSamples::new(num_shots, n);
    for (shot, key) in keys.iter().enumerate() {
        for q in 0..n {
            if key_get(key, q) {
                samples.set(shot, q);
            }
        }
    }
    samples
}

fn inject_global_pivot(
    bitstring: &BitKey,
    n: usize,
    max_bond_dim: usize,
    i_sets: &mut [Vec<BitKey>],
    j_sets: &mut [Vec<BitKey>],
) -> bool {
    let mut changed = false;
    for k in 1..n {
        let pref = key_slice(bitstring, 0, k);
        if i_sets[k].len() < max_bond_dim && !i_sets[k].contains(&pref) {
            i_sets[k].push(pref);
            changed = true;
        }
        let suff = key_slice(bitstring, k, n - k);
        if j_sets[k].len() < max_bond_dim && !j_sets[k].contains(&suff) {
            j_sets[k].push(suff);
            changed = true;
        }
    }
    changed
}

fn update_bond_prrlu(
    oracle: &mut TnAmplitudeOracle,
    bond: usize,
    max_bond_dim: usize,
    pivot_tol: f64,
    global_max_amp: &mut f64,
    i_sets: &mut [Vec<BitKey>],
    j_sets: &mut [Vec<BitKey>],
) -> Result<f64> {
    let n = oracle.num_qubits;
    let mut l_cands: Vec<BitKey> = Vec::with_capacity(i_sets[bond].len() * 2);
    for pref in &i_sets[bond] {
        l_cands.push(key_append_bit(pref, bond, false));
        l_cands.push(key_append_bit(pref, bond, true));
    }
    let right_len = n - (bond + 2);
    let mut r_cands: Vec<BitKey> = Vec::with_capacity(j_sets[bond + 2].len() * 2);
    for suff in &j_sets[bond + 2] {
        r_cands.push(key_prepend_bit(false, suff, right_len));
        r_cands.push(key_prepend_bit(true, suff, right_len));
    }

    let m = l_cands.len();
    let p = r_cands.len();
    let mut keys = Vec::with_capacity(m * p);
    for l in &l_cands {
        for r in &r_cands {
            keys.push(key_concat(l, bond + 1, r, right_len + 1));
        }
    }
    let pi = oracle.eval_batch(&keys)?;
    for &z in &pi {
        *global_max_amp = global_max_amp.max(z.norm());
    }
    let abs_tol = (*global_max_amp * pivot_tol).max(1e-14);
    let (row_pivs, col_pivs, rem) = prrlu_select_pivots(&pi, m, p, max_bond_dim, abs_tol);

    i_sets[bond + 1] = row_pivs.into_iter().map(|r| l_cands[r].clone()).collect();
    j_sets[bond + 1] = col_pivs.into_iter().map(|c| r_cands[c].clone()).collect();
    Ok(rem)
}

/// Build, certify, and sample from a Complex TCI MPS approximation of `tn`.
///
/// Fails fast with [`PrismError::IncompatibleBackend`] when the exact right-canonical
/// norm deviation `|target_norm_sq - ||psi_TCI||^2|` or the 200-sample validation
/// residual violates the tolerance guard.
pub(super) fn sample_tci(
    tn: &TensorNetworkBackend,
    config: TciConfig,
    num_shots: usize,
    seed: u64,
) -> Result<(BasisSamples, TciReport)> {
    let n = tn.num_qubits;
    if n == 0 || num_shots == 0 {
        return Ok((
            BasisSamples::new(num_shots, n),
            TciReport {
                #[cfg(test)]
                norm_sq: 1.0,
                #[cfg(test)]
                val_rel_err: 0.0,
                #[cfg(test)]
                max_bond_used: 1,
                #[cfg(test)]
                oracle_calls: 0,
                fidelity_lower_bound: 1.0,
            },
        ));
    }

    let mut oracle = TnAmplitudeOracle::new(tn);
    let target_norm_sq = if tn.is_unitary.iter().all(|&u| u) {
        1.0
    } else {
        tn.contract_norm_sq("tci norm check")?
    };

    // Single-qubit exact shortcut.
    if n == 1 {
        let k0 = zero_key(1);
        let mut k1 = zero_key(1);
        key_set(&mut k1, 0, true);
        let amps = oracle.eval_batch(&[k0, k1])?;
        let norm_sq = amps[0].norm_sqr() + amps[1].norm_sqr();
        let inv = if norm_sq > NORM_CLAMP_MIN {
            1.0 / norm_sq.sqrt()
        } else {
            0.0
        };
        let cores = vec![MpsCore {
            left: 1,
            right: 1,
            data: vec![amps[0] * inv, amps[1] * inv],
        }];
        let samples = sample_batch_from_mps(&cores, num_shots, seed);
        return Ok((
            samples,
            TciReport {
                #[cfg(test)]
                norm_sq,
                #[cfg(test)]
                val_rel_err: 0.0,
                #[cfg(test)]
                max_bond_used: 1,
                #[cfg(test)]
                oracle_calls: oracle.oracle_calls(),
                fidelity_lower_bound: 1.0,
            },
        ));
    }

    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x5443_495F_5345_4544);
    let max_bond_dim = config.max_bond_dim;
    let tol = config.tolerance;
    let pivot_tol = tol.clamp(1e-12, 1e-3);
    let guard_norm_tol = tol.sqrt().clamp(1e-3, 0.1);
    let guard_rel_tol = (tol.sqrt() * 2.0).clamp(2e-3, 0.15);

    // Step 1: initial support probes (`|0...0>`, `|1...1>`, alternating, and random bitstrings).
    let mut init_keys = Vec::with_capacity(INITIAL_PROBES + 4);
    init_keys.push(zero_key(n));
    let mut all_ones = zero_key(n);
    let mut alt_even = zero_key(n);
    let mut alt_odd = zero_key(n);
    for q in 0..n {
        key_set(&mut all_ones, q, true);
        key_set(&mut alt_even, q, q % 2 == 0);
        key_set(&mut alt_odd, q, q % 2 == 1);
    }
    init_keys.push(all_ones);
    init_keys.push(alt_even);
    init_keys.push(alt_odd);
    for _ in 0..INITIAL_PROBES {
        init_keys.push(random_key(&mut rng, n));
    }
    let init_vals = oracle.eval_batch(&init_keys)?;

    let mut ranked: Vec<(usize, f64)> = init_vals
        .iter()
        .enumerate()
        .map(|(idx, z)| (idx, z.norm()))
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));

    let best_init_amp = ranked[0].1;
    if best_init_amp <= 1e-15 {
        return Err(PrismError::IncompatibleBackend {
            backend: "TensorNetworkTci".into(),
            reason: format!(
                "TCI needle guard failed: no non-zero amplitude found in {} initial probes \
                 (norm_sq=0.0, target_norm_sq={target_norm_sq:.6}, max_bond_dim={max_bond_dim}, \
                 tolerance={tol:.3e}); use TensorNetwork or increase max_bond_dim",
                init_keys.len()
            ),
        });
    }

    let mut global_max_amp = best_init_amp;
    let seed_pivot = &init_keys[ranked[0].0];
    let mut i_sets: Vec<Vec<BitKey>> = Vec::with_capacity(n);
    let mut j_sets: Vec<Vec<BitKey>> = Vec::with_capacity(n + 1);
    i_sets.push(vec![zero_key(0)]);
    for k in 1..n {
        i_sets.push(vec![key_slice(seed_pivot, 0, k)]);
    }
    j_sets.push(Vec::new());
    for k in 1..n {
        j_sets.push(vec![key_slice(seed_pivot, k, n - k)]);
    }
    j_sets.push(vec![zero_key(0)]);

    // Inject up to 3 additional diverse high-amplitude probes before the first sweep.
    for &(idx, amp) in ranked.iter().skip(1).take(3) {
        if amp > best_init_amp * 1e-6 {
            inject_global_pivot(&init_keys[idx], n, max_bond_dim, &mut i_sets, &mut j_sets);
        }
    }

    // Step 2: alternating backward then forward two-site PRRLU sweeps with global pivot
    // enrichment. Ending every sweep on the forward pass preserves strict left nestedness
    // (`I_k <= I_{k-1} x {0, 1}`), which makes `A_k = T_k P_{k+1}^+` exact.
    let mut final_cores: Option<(Vec<MpsCore>, f64)> = None;
    let mut prev_norm_err = f64::INFINITY;
    for sweep in 0..MAX_TCI_SWEEPS {
        let prev_i = i_sets.clone();
        let prev_j = j_sets.clone();
        let mut sweep_rem = 0.0f64;
        for bond in (0..(n - 1)).rev() {
            let rem = update_bond_prrlu(
                &mut oracle,
                bond,
                max_bond_dim,
                pivot_tol,
                &mut global_max_amp,
                &mut i_sets,
                &mut j_sets,
            )?;
            sweep_rem = sweep_rem.max(rem);
        }
        for bond in 0..(n - 1) {
            let rem = update_bond_prrlu(
                &mut oracle,
                bond,
                max_bond_dim,
                pivot_tol,
                &mut global_max_amp,
                &mut i_sets,
                &mut j_sets,
            )?;
            sweep_rem = sweep_rem.max(rem);
        }
        let sets_unchanged = i_sets == prev_i && j_sets == prev_j;

        // Assemble and canonicalize to check exact norm + enrich missing global pivots.
        let mut probe_cores = assemble_tci_cores(&mut oracle, &i_sets, &j_sets)?;
        let probe_norm_sq = right_canonicalize(&mut probe_cores);
        let rel_norm_err = (target_norm_sq - probe_norm_sq).abs() / target_norm_sq.max(1e-30);

        let mut cand_keys = Vec::with_capacity(GLOBAL_ENRICH_PROBES);
        let half = GLOBAL_ENRICH_PROBES / 2;
        for _ in 0..half {
            cand_keys.push(random_key(&mut rng, n));
        }
        if probe_norm_sq > NORM_CLAMP_MIN {
            let mut norm_cores = probe_cores.clone();
            let inv = 1.0 / probe_norm_sq.sqrt();
            for z in &mut norm_cores[0].data {
                *z *= inv;
            }
            for _ in half..GLOBAL_ENRICH_PROBES {
                let mut sample = sample_one_from_mps(&norm_cores, &mut rng);
                if rng.random::<u32>() & 1 == 1 {
                    let flip = (rng.random::<u64>() as usize) % n;
                    let flipped = !key_get(&sample, flip);
                    key_set(&mut sample, flip, flipped);
                }
                cand_keys.push(sample);
            }
        } else {
            for _ in half..GLOBAL_ENRICH_PROBES {
                cand_keys.push(random_key(&mut rng, n));
            }
        }

        let exact_vals = oracle.eval_batch(&cand_keys)?;
        let mut residuals: Vec<(usize, f64)> = Vec::with_capacity(cand_keys.len());
        let mut probe_err_sq = 0.0f64;
        let mut probe_ref_sq = 0.0f64;
        for (idx, (key, &exact)) in cand_keys.iter().zip(&exact_vals).enumerate() {
            global_max_amp = global_max_amp.max(exact.norm());
            let approx = eval_mps(&probe_cores, key);
            let diff_sq = (exact - approx).norm_sqr();
            probe_err_sq += diff_sq;
            probe_ref_sq += exact.norm_sqr();
            residuals.push((idx, diff_sq.sqrt()));
        }
        let probe_rel_err = if probe_ref_sq > 1e-30 {
            (probe_err_sq / probe_ref_sq).sqrt()
        } else {
            probe_err_sq.sqrt()
        };

        let tight_converged =
            rel_norm_err <= guard_norm_tol * 0.25 && probe_rel_err <= guard_rel_tol * 0.25;
        let good_converged = sweep >= 1
            && rel_norm_err <= guard_norm_tol * 0.5
            && probe_rel_err <= guard_rel_tol * 0.5;
        let plateau_converged = sweep >= 1
            && rel_norm_err <= guard_norm_tol * 0.8
            && probe_rel_err <= guard_rel_tol * 0.8
            && (prev_norm_err - rel_norm_err) < guard_norm_tol * 0.05;
        if tight_converged || good_converged || plateau_converged || sweep + 1 == MAX_TCI_SWEEPS {
            final_cores = Some((probe_cores, probe_norm_sq));
            break;
        }
        prev_norm_err = rel_norm_err;

        residuals.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut injected = 0usize;
        let inject_floor = global_max_amp * pivot_tol;
        for &(idx, err) in &residuals {
            if err <= inject_floor || injected >= GLOBAL_ENRICH_MAX_INJECT {
                break;
            }
            if inject_global_pivot(&cand_keys[idx], n, max_bond_dim, &mut i_sets, &mut j_sets) {
                injected += 1;
            }
        }
        if injected == 0 && (sets_unchanged || sweep_rem <= global_max_amp * pivot_tol * 2.0) {
            final_cores = Some((probe_cores, probe_norm_sq));
            break;
        }
    }

    // Step 3: reuse the canonicalized surrogate from the final sweep.
    let (cores, norm_sq) = match final_cores {
        Some(pair) => pair,
        None => {
            let mut cores = assemble_tci_cores(&mut oracle, &i_sets, &j_sets)?;
            let norm_sq = right_canonicalize(&mut cores);
            (cores, norm_sq)
        }
    };
    #[cfg(test)]
    let max_bond_used = cores.iter().map(|c| c.right).max().unwrap_or(1);
    let norm_err = (target_norm_sq - norm_sq).abs() / target_norm_sq.max(1e-30);

    // Build normalized copy for importance-sampled validation probes and Born sampling.
    let mut norm_cores = cores.clone();
    if norm_sq > NORM_CLAMP_MIN {
        let inv = 1.0 / norm_sq.sqrt();
        for z in &mut norm_cores[0].data {
            *z *= inv;
        }
    }

    // Step 4: 200-sample validation residual check (100 TCI-sampled + 100 uniform random).
    let mut val_rng = ChaCha8Rng::seed_from_u64(seed ^ 0x5641_4C5F_5443_4932);
    let mut val_keys = Vec::with_capacity(VALIDATION_PROBES);
    let mps_probes = if norm_sq > NORM_CLAMP_MIN {
        VALIDATION_PROBES / 2
    } else {
        0
    };
    for _ in 0..mps_probes {
        val_keys.push(sample_one_from_mps(&norm_cores, &mut val_rng));
    }
    for _ in mps_probes..VALIDATION_PROBES {
        val_keys.push(random_key(&mut val_rng, n));
    }
    let val_exact = oracle.eval_batch(&val_keys)?;
    let mut err_sq = 0.0f64;
    let mut ref_sq = 0.0f64;
    for (key, &exact) in val_keys.iter().zip(&val_exact) {
        let approx = eval_mps(&cores, key);
        err_sq += (exact - approx).norm_sqr();
        ref_sq += exact.norm_sqr();
    }
    let val_rel_err = if ref_sq > 1e-30 {
        (err_sq / ref_sq).sqrt()
    } else {
        err_sq.sqrt()
    };

    if !norm_sq.is_finite()
        || norm_sq <= NORM_CLAMP_MIN
        || norm_err > guard_norm_tol
        || val_rel_err > guard_rel_tol
    {
        return Err(PrismError::IncompatibleBackend {
            backend: "TensorNetworkTci".into(),
            reason: format!(
                "TCI needle guard rejected surrogate (norm_sq={norm_sq:.6}, \
                 target_norm_sq={target_norm_sq:.6}, rel_norm_err={norm_err:.3e} [limit \
                 {guard_norm_tol:.3e}], val_rel_err={val_rel_err:.3e} [limit \
                 {guard_rel_tol:.3e}], max_bond_dim={max_bond_dim}, tolerance={tol:.3e}); \
                 increase max_bond_dim, relax tolerance, or use TensorNetwork"
            ),
        });
    }

    // Step 5: exact parallel Born sampling from the certified right-canonical MPS.
    let samples = sample_batch_from_mps(&norm_cores, num_shots, seed);
    let fidelity_lower_bound = (1.0 - (norm_err + val_rel_err * val_rel_err)).clamp(0.0, 1.0);
    let report = TciReport {
        #[cfg(test)]
        norm_sq,
        #[cfg(test)]
        val_rel_err,
        #[cfg(test)]
        max_bond_used,
        #[cfg(test)]
        oracle_calls: oracle.oracle_calls(),
        fidelity_lower_bound,
    };
    Ok((samples, report))
}
