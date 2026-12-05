//! Pauli sum contraction kernels for Meet-in-the-Middle `Mps x SPD`.
//!
//! Uses a bidirectional split midpoint Pauli trie (`K2`) that factors Pauli strings across
//! an internal bond cut, materializes only the smaller side's unique boundary matrices in
//! bounded memory chunks, and closes each leaf of the streaming opposite trie in `O(chi^2)`.

use num_complex::Complex64;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::{MpsBackend, ONE, ZERO};
use crate::hash::{FxBuildHasher, FxHashMap};

/// Site-indexed Pauli letter encoded in 2 bits: `0 = I, 1 = X, 2 = Y, 3 = Z`.
pub(crate) const PAULI_I: u8 = 0;
pub(crate) const PAULI_X: u8 = 1;
pub(crate) const PAULI_Y: u8 = 2;
pub(crate) const PAULI_Z: u8 = 3;

/// Maximum resident matrix cache per chunk of `K2` (128 MiB).
const MAX_K2_CACHE_BYTES: usize = 128 * 1024 * 1024;

/// Target minimum parallel task count before expanding top-level trie tasks one level deeper.
#[cfg(feature = "parallel")]
const MIN_TRIE_PAR_TASKS: usize = 12;

/// Contraction kernel choice for benchmarking and differential tests.
#[cfg(any(test, feature = "bench-internal"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MitmContractKernel {
    /// Baseline `MpsBackend::windowed_pauli_expectations`.
    K0Windowed,
    /// Left Pauli-trie with shared bra-half GEMM, identity-env jumps, and `Par::Seq`.
    K1LeftTrie,
    /// Bidirectional split-midpoint Pauli-trie with chunked matrix caching.
    K2SplitMidpointTrie,
}

/// Site-order Hermitian Pauli string paired with its real weight.
#[derive(Debug, Clone)]
pub(crate) struct SitePauliTerm {
    /// Site-indexed letters (`0..num_qubits`), each in `{0=I, 1=X, 2=Y, 3=Z}`.
    pub(crate) letters: Vec<u8>,
    /// First non-identity site (`usize::MAX` if pure identity).
    pub(crate) first: usize,
    /// Last non-identity site (`0` if pure identity).
    pub(crate) last: usize,
    /// Real coefficient multiplying the Hermitian Pauli string.
    pub(crate) weight: f64,
}

/// Diagnostic counts from a MitM Pauli-sum contraction.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct MitmContractStats {
    pub(crate) num_terms: usize,
    pub(crate) unique_left_halves: usize,
    pub(crate) unique_right_halves: usize,
    pub(crate) split_site: usize,
    pub(crate) gemm_steps: usize,
    pub(crate) dot_closes: usize,
}

type BoundaryMatsBatch = (Vec<(u32, Vec<Complex64>)>, usize);

/// Pure chunk range helper for bounded memory `K2` batching.
#[inline]
fn k2_chunk_range(chunk_idx: usize, chunk_cap: usize, total: usize) -> (usize, usize) {
    let start = chunk_idx.saturating_mul(chunk_cap).min(total);
    let end = start.saturating_add(chunk_cap).min(total);
    (start, end)
}

/// Pure transpose index helper for `d x d` square matrices.
#[inline]
fn transpose_sq_index(row: usize, col: usize, d: usize) -> usize {
    col * d + row
}

/// Serial `out = x^T * y` (`y` conjugated if `CONJ_Y`), using `faer` with `Par::Seq`
/// above the work floor so outer Rayon parallelism avoids nested thread contention.
#[inline]
fn gemm_tn_seq<const CONJ_Y: bool>(
    out: &mut [Complex64],
    x: &[Complex64],
    y: &[Complex64],
    r: usize,
    m: usize,
    n: usize,
) {
    debug_assert_eq!((x.len(), y.len(), out.len()), (r * m, r * n, m * n));
    if m == 0 || n == 0 {
        return;
    }
    if r == 0 {
        out.fill(ZERO);
        return;
    }
    #[cfg(feature = "parallel")]
    if r * m * n >= 1 << 14 {
        use faer::linalg::matmul::matmul;
        use faer::{Accum, MatMut, MatRef, Par};
        let out_mat = MatMut::from_column_major_slice_mut(out, n, m);
        let y_mat = MatRef::from_column_major_slice(y, n, r);
        let x_mat = MatRef::from_column_major_slice(x, m, r).transpose();
        if CONJ_Y {
            matmul(
                out_mat,
                Accum::Replace,
                y_mat.conjugate(),
                x_mat,
                ONE,
                Par::Seq,
            );
        } else {
            matmul(out_mat, Accum::Replace, y_mat, x_mat, ONE, Par::Seq);
        }
        return;
    }
    out.fill(ZERO);
    for (x_row, y_row) in x.chunks_exact(m).zip(y.chunks_exact(n)) {
        for (&xv, out_row) in x_row.iter().zip(out.chunks_exact_mut(n)) {
            if xv == ZERO {
                continue;
            }
            for (o, &yv) in out_row.iter_mut().zip(y_row) {
                *o += xv * if CONJ_Y { yv.conj() } else { yv };
            }
        }
    }
}

/// Serial `out = x * y` using `faer` with `Par::Seq` above the work floor.
#[inline]
fn gemm_nn_seq(
    out: &mut [Complex64],
    x: &[Complex64],
    y: &[Complex64],
    m: usize,
    k: usize,
    n: usize,
) {
    debug_assert_eq!((x.len(), y.len(), out.len()), (m * k, k * n, m * n));
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        out.fill(ZERO);
        return;
    }
    #[cfg(feature = "parallel")]
    if m * k * n >= 1 << 14 {
        use faer::linalg::matmul::matmul;
        use faer::{Accum, MatMut, MatRef, Par};
        matmul(
            MatMut::from_column_major_slice_mut(out, n, m),
            Accum::Replace,
            MatRef::from_column_major_slice(y, n, k),
            MatRef::from_column_major_slice(x, k, m),
            ONE,
            Par::Seq,
        );
        return;
    }
    out.fill(ZERO);
    for (out_row, x_row) in out.chunks_exact_mut(n).zip(x.chunks_exact(k)) {
        for (&xv, y_row) in x_row.iter().zip(y.chunks_exact(n)) {
            if xv == ZERO {
                continue;
            }
            for (o, &yv) in out_row.iter_mut().zip(y_row) {
                *o += xv * yv;
            }
        }
    }
}

/// Serial `out = x * y^H` using `faer` with `Par::Seq` above the work floor.
#[inline]
fn gemm_nh_seq(
    out: &mut [Complex64],
    x: &[Complex64],
    y: &[Complex64],
    m: usize,
    k: usize,
    n: usize,
) {
    debug_assert_eq!((x.len(), y.len(), out.len()), (m * k, n * k, m * n));
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        out.fill(ZERO);
        return;
    }
    #[cfg(feature = "parallel")]
    if m * k * n >= 1 << 14 {
        use faer::linalg::matmul::matmul;
        use faer::{Accum, MatMut, MatRef, Par};
        matmul(
            MatMut::from_column_major_slice_mut(out, n, m),
            Accum::Replace,
            MatRef::from_column_major_slice(y, k, n).adjoint(),
            MatRef::from_column_major_slice(x, k, m),
            ONE,
            Par::Seq,
        );
        return;
    }
    for (out_row, x_row) in out.chunks_exact_mut(n).zip(x.chunks_exact(k)) {
        for (o, y_row) in out_row.iter_mut().zip(y.chunks_exact(k)) {
            *o = x_row
                .iter()
                .zip(y_row)
                .fold(ZERO, |acc, (&xv, &yv)| acc + xv * yv.conj());
        }
    }
}

/// Apply Pauli letter `letter` on left-sweep intermediate `src` (`[beta, j, alpha']`)
/// into `dst` (`sum_j src[beta, j, alpha'] * P[j, k]`).
#[inline]
fn fold_left_pauli(src: &[Complex64], dst: &mut [Complex64], br: usize, letter: u8) {
    debug_assert_eq!(src.len(), dst.len());
    match letter {
        PAULI_I => dst.copy_from_slice(src),
        PAULI_X => {
            for (s, d) in src.chunks_exact(2 * br).zip(dst.chunks_exact_mut(2 * br)) {
                let (s0, s1) = s.split_at(br);
                let (d0, d1) = d.split_at_mut(br);
                d0.copy_from_slice(s1);
                d1.copy_from_slice(s0);
            }
        }
        PAULI_Y => {
            for (s, d) in src.chunks_exact(2 * br).zip(dst.chunks_exact_mut(2 * br)) {
                let (s0, s1) = s.split_at(br);
                let (d0, d1) = d.split_at_mut(br);
                for (o, &v) in d0.iter_mut().zip(s1) {
                    *o = Complex64::new(-v.im, v.re);
                }
                for (o, &v) in d1.iter_mut().zip(s0) {
                    *o = Complex64::new(v.im, -v.re);
                }
            }
        }
        PAULI_Z => {
            for (s, d) in src.chunks_exact(2 * br).zip(dst.chunks_exact_mut(2 * br)) {
                let (s0, s1) = s.split_at(br);
                let (d0, d1) = d.split_at_mut(br);
                d0.copy_from_slice(s0);
                for (o, &v) in d1.iter_mut().zip(s1) {
                    *o = -v;
                }
            }
        }
        _ => unreachable!(),
    }
}

/// Apply Pauli letter `letter` on right-sweep intermediate `src` (`[alpha, i, beta']`)
/// into `dst` (`sum_i P[j, i] * src[alpha, i, beta']`). Because `Y^T = -Y`, the `Y`
/// sign is opposite to [`fold_left_pauli`].
#[inline]
fn fold_right_pauli(src: &[Complex64], dst: &mut [Complex64], br: usize, letter: u8) {
    debug_assert_eq!(src.len(), dst.len());
    match letter {
        PAULI_I => dst.copy_from_slice(src),
        PAULI_X => {
            for (s, d) in src.chunks_exact(2 * br).zip(dst.chunks_exact_mut(2 * br)) {
                let (s0, s1) = s.split_at(br);
                let (d0, d1) = d.split_at_mut(br);
                d0.copy_from_slice(s1);
                d1.copy_from_slice(s0);
            }
        }
        PAULI_Y => {
            for (s, d) in src.chunks_exact(2 * br).zip(dst.chunks_exact_mut(2 * br)) {
                let (s0, s1) = s.split_at(br);
                let (d0, d1) = d.split_at_mut(br);
                for (o, &v) in d0.iter_mut().zip(s1) {
                    *o = Complex64::new(v.im, -v.re);
                }
                for (o, &v) in d1.iter_mut().zip(s0) {
                    *o = Complex64::new(-v.im, v.re);
                }
            }
        }
        PAULI_Z => {
            for (s, d) in src.chunks_exact(2 * br).zip(dst.chunks_exact_mut(2 * br)) {
                let (s0, s1) = s.split_at(br);
                let (d0, d1) = d.split_at_mut(br);
                d0.copy_from_slice(s0);
                for (o, &v) in d1.iter_mut().zip(s1) {
                    *o = -v;
                }
            }
        }
        _ => unreachable!(),
    }
}

/// Real part of `Tr(L * R) = sum_{a, b} L[a, b] * R[b, a]` where both are `d x d`.
#[inline]
fn trace_lr_re(l: &[Complex64], r: &[Complex64], d: usize) -> f64 {
    debug_assert_eq!(l.len(), d * d);
    debug_assert_eq!(r.len(), d * d);
    let mut sum = 0.0;
    for a in 0..d {
        let l_row = &l[a * d..(a + 1) * d];
        for b in 0..d {
            let lv = l_row[b];
            let rv = r[b * d + a];
            sum += lv.re * rv.re - lv.im * rv.im;
        }
    }
    sum
}

/// Real part of flat dot product `sum_k a[k] * b[k]` (one side pre-transposed).
#[inline]
fn dot_flat_re(a: &[Complex64], b: &[Complex64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut sum = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += x.re * y.re - x.im * y.im;
    }
    sum
}

/// Transpose a `d x d` matrix from `src` into `dst`.
#[inline]
fn transpose_sq(src: &[Complex64], dst: &mut Vec<Complex64>, d: usize) {
    dst.resize(d * d, ZERO);
    for a in 0..d {
        for b in 0..d {
            dst[transpose_sq_index(a, b, d)] = src[a * d + b];
        }
    }
}

struct TrieNode {
    children: [u32; 4],
    leaf: u32,
}

impl TrieNode {
    fn new() -> Self {
        Self {
            children: [u32::MAX; 4],
            leaf: u32::MAX,
        }
    }
}

struct PauliTrie {
    nodes: Vec<TrieNode>,
}

impl PauliTrie {
    fn new() -> Self {
        Self {
            nodes: vec![TrieNode::new()],
        }
    }

    fn insert(&mut self, letters: &[u8], leaf_id: u32) {
        let mut cur = 0usize;
        for &l in letters {
            let li = l as usize;
            let next = self.nodes[cur].children[li];
            if next == u32::MAX {
                let id = self.nodes.len() as u32;
                self.nodes.push(TrieNode::new());
                self.nodes[cur].children[li] = id;
                cur = id as usize;
            } else {
                cur = next as usize;
            }
        }
        self.nodes[cur].leaf = leaf_id;
    }
}

/// Parallel work item rooted 1 or 2 levels deep in a trie.
struct TrieSubtask<'a> {
    start_site: usize,
    letter0: u8,
    letter1: Option<u8>,
    node: usize,
    trie: &'a PauliTrie,
}

/// Collect top-level `(start_site, letter0)` tasks across `groups`, expanding one level
/// deeper when task count is below `MIN_TRIE_PAR_TASKS` so wide CPUs stay saturated even
/// when most terms share one opening site.
fn build_trie_subtasks<'a>(
    groups: &'a [(usize, PauliTrie)],
    can_expand: impl Fn(usize) -> bool,
) -> Vec<TrieSubtask<'a>> {
    let mut subs: Vec<TrieSubtask<'a>> = Vec::new();
    for (site, trie) in groups {
        for l0 in 1..4u8 {
            let c0 = trie.nodes[0].children[l0 as usize];
            if c0 != u32::MAX {
                subs.push(TrieSubtask {
                    start_site: *site,
                    letter0: l0,
                    letter1: None,
                    node: c0 as usize,
                    trie,
                });
            }
        }
    }
    #[cfg(feature = "parallel")]
    if subs.len() < MIN_TRIE_PAR_TASKS {
        let mut expanded = Vec::with_capacity(subs.len() * 4);
        for sub in subs {
            if can_expand(sub.start_site) {
                let mut pushed = false;
                for l1 in 0..4u8 {
                    let c1 = sub.trie.nodes[sub.node].children[l1 as usize];
                    if c1 != u32::MAX {
                        expanded.push(TrieSubtask {
                            start_site: sub.start_site,
                            letter0: sub.letter0,
                            letter1: Some(l1),
                            node: c1 as usize,
                            trie: sub.trie,
                        });
                        pushed = true;
                    }
                }
                if !pushed {
                    expanded.push(sub);
                }
            } else {
                expanded.push(sub);
            }
        }
        return expanded;
    }
    let _ = can_expand;
    subs
}

struct TrieScratch {
    bra_half: Vec<Vec<Complex64>>,
    folded: Vec<Vec<Complex64>>,
    envs: Vec<Vec<Complex64>>,
    gemm_steps: usize,
    dot_closes: usize,
}

impl TrieScratch {
    fn new(max_depth: usize) -> Self {
        Self {
            bra_half: vec![Vec::new(); max_depth + 2],
            folded: vec![Vec::new(); max_depth + 2],
            envs: vec![Vec::new(); max_depth + 2],
            gemm_steps: 0,
            dot_closes: 0,
        }
    }
}

impl MpsBackend {
    /// Site index of logical qubit `q`.
    #[inline]
    pub(crate) fn site_of_logical(&self, q: usize) -> usize {
        self.logical_to_site[q]
    }

    /// Current peak bond dimension across all internal bonds.
    pub(crate) fn current_peak_bond_dim(&self) -> usize {
        self.sites
            .iter()
            .map(|s| s.bond_left.max(s.bond_right))
            .max()
            .unwrap_or(1)
    }

    fn precompute_identity_envs(&self) -> (Vec<Vec<Complex64>>, Vec<Vec<Complex64>>, f64) {
        let n = self.num_qubits;
        let mut left_id = Vec::with_capacity(n + 1);
        left_id.push(vec![ONE]);
        let mut tmp = Vec::new();
        for s in 0..n {
            let mut next = Vec::new();
            let a = &self.sites[s];
            let bl = a.bond_left;
            let br = a.bond_right;
            tmp.resize(bl * 2 * br, ZERO);
            gemm_tn_seq::<true>(&mut tmp, left_id.last().unwrap(), &a.data, bl, bl, 2 * br);
            next.resize(br * br, ZERO);
            gemm_tn_seq::<false>(&mut next, &tmp, &a.data, 2 * bl, br, br);
            left_id.push(next);
        }
        let norm = left_id[n][0].re;

        let mut right_id = vec![Vec::new(); n + 1];
        right_id[n] = vec![ONE];
        for s in (0..n).rev() {
            let a = &self.sites[s];
            let bl = a.bond_left;
            let br = a.bond_right;
            tmp.resize(bl * 2 * br, ZERO);
            gemm_nn_seq(&mut tmp, &a.data, &right_id[s + 1], 2 * bl, br, br);
            let mut next = vec![ZERO; bl * bl];
            gemm_nh_seq(&mut next, &tmp, &a.data, bl, 2 * br, bl);
            right_id[s] = next;
        }
        (left_id, right_id, norm)
    }

    #[inline]
    fn left_step_seq(
        &self,
        site: usize,
        env_in: &[Complex64],
        letter: u8,
        bra_buf: &mut Vec<Complex64>,
        folded_buf: &mut Vec<Complex64>,
        env_out: &mut Vec<Complex64>,
    ) {
        let a = &self.sites[site];
        let bl = a.bond_left;
        let br = a.bond_right;
        bra_buf.resize(bl * 2 * br, ZERO);
        gemm_tn_seq::<true>(bra_buf, env_in, &a.data, bl, bl, 2 * br);
        folded_buf.resize(bl * 2 * br, ZERO);
        fold_left_pauli(bra_buf, folded_buf, br, letter);
        env_out.resize(br * br, ZERO);
        gemm_tn_seq::<false>(env_out, folded_buf, &a.data, 2 * bl, br, br);
    }

    #[inline]
    fn right_step_seq(
        &self,
        site: usize,
        env_in: &[Complex64],
        letter: u8,
        ket_buf: &mut Vec<Complex64>,
        folded_buf: &mut Vec<Complex64>,
        env_out: &mut Vec<Complex64>,
    ) {
        let a = &self.sites[site];
        let bl = a.bond_left;
        let br = a.bond_right;
        ket_buf.resize(bl * 2 * br, ZERO);
        gemm_nn_seq(ket_buf, &a.data, env_in, 2 * bl, br, br);
        folded_buf.resize(bl * 2 * br, ZERO);
        fold_right_pauli(ket_buf, folded_buf, br, letter);
        env_out.resize(bl * bl, ZERO);
        gemm_nh_seq(env_out, folded_buf, &a.data, bl, 2 * br, bl);
    }

    /// Evaluate `sum_k weight_k <psi|P_k|psi> / <psi|psi>` using chunked `K2` split-midpoint
    /// Pauli-trie contraction.
    pub(crate) fn contract_pauli_sum_default(
        &self,
        terms: &[SitePauliTerm],
    ) -> (f64, MitmContractStats) {
        if terms.is_empty() {
            return (0.0, MitmContractStats::default());
        }
        self.contract_pauli_sum_k2(terms)
    }

    /// Evaluate `sum_k weight_k <psi|P_k|psi> / <psi|psi>` using an explicit kernel variant.
    #[cfg(any(test, feature = "bench-internal"))]
    pub(crate) fn contract_pauli_sum(
        &self,
        terms: &[SitePauliTerm],
        kernel: MitmContractKernel,
    ) -> (f64, MitmContractStats) {
        if terms.is_empty() {
            return (0.0, MitmContractStats::default());
        }
        match kernel {
            MitmContractKernel::K0Windowed => self.contract_pauli_sum_k0(terms),
            MitmContractKernel::K1LeftTrie => self.contract_pauli_sum_k1(terms),
            MitmContractKernel::K2SplitMidpointTrie => self.contract_pauli_sum_k2(terms),
        }
    }

    #[cfg(any(test, feature = "bench-internal"))]
    fn contract_pauli_sum_k0(&self, terms: &[SitePauliTerm]) -> (f64, MitmContractStats) {
        use crate::sim::unified_pauli::{PauliAxis, PauliTerm};
        let mut obs_list: Vec<Vec<PauliTerm>> = Vec::with_capacity(terms.len());
        for t in terms {
            let mut factors = Vec::new();
            for (site, &l) in t.letters.iter().enumerate() {
                if l == PAULI_I {
                    continue;
                }
                let q = self.site_to_logical[site];
                let axis = match l {
                    PAULI_X => PauliAxis::X,
                    PAULI_Y => PauliAxis::Y,
                    PAULI_Z => PauliAxis::Z,
                    _ => unreachable!(),
                };
                factors.push(PauliTerm::new(q, axis));
            }
            obs_list.push(factors);
        }
        let vals = self
            .windowed_pauli_expectations(&obs_list)
            .expect("site-indexed terms are valid");
        let total: f64 = vals
            .iter()
            .zip(terms.iter())
            .map(|(&v, t)| v * t.weight)
            .sum();
        (
            total,
            MitmContractStats {
                num_terms: terms.len(),
                ..Default::default()
            },
        )
    }

    /// Left Pauli-trie used directly for tiny spans (`<= 2` sites) and `K1` ablations.
    fn contract_pauli_sum_k1(&self, terms: &[SitePauliTerm]) -> (f64, MitmContractStats) {
        let n = self.num_qubits;
        let (left_id, right_id, norm) = self.precompute_identity_envs();
        if norm == 0.0 {
            return (0.0, MitmContractStats::default());
        }

        let mut id_sum = 0.0;
        let mut by_first: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (idx, t) in terms.iter().enumerate() {
            if t.first == usize::MAX {
                id_sum += t.weight;
            } else {
                by_first[t.first].push(idx);
            }
        }

        struct K1Task {
            first: usize,
            trie: PauliTrie,
            leaf_weights: Vec<f64>,
            max_depth: usize,
        }

        let mut tasks: Vec<K1Task> = Vec::new();
        for (first, indices) in by_first.into_iter().enumerate() {
            if indices.is_empty() {
                continue;
            }
            let mut trie = PauliTrie::new();
            let mut leaf_weights: Vec<f64> = Vec::new();
            let mut max_depth = 0usize;
            for ti in indices {
                let t = &terms[ti];
                let slice = &t.letters[first..=t.last];
                max_depth = max_depth.max(slice.len());
                let mut cur = 0usize;
                for &l in slice {
                    let li = l as usize;
                    let next = trie.nodes[cur].children[li];
                    if next == u32::MAX {
                        let id = trie.nodes.len() as u32;
                        trie.nodes.push(TrieNode::new());
                        trie.nodes[cur].children[li] = id;
                        cur = id as usize;
                    } else {
                        cur = next as usize;
                    }
                }
                let lid = trie.nodes[cur].leaf;
                if lid == u32::MAX {
                    trie.nodes[cur].leaf = leaf_weights.len() as u32;
                    leaf_weights.push(t.weight);
                } else {
                    leaf_weights[lid as usize] += t.weight;
                }
            }
            tasks.push(K1Task {
                first,
                trie,
                leaf_weights,
                max_depth,
            });
        }

        struct K1Subtask<'a> {
            first: usize,
            letter: u8,
            child_node: usize,
            task: &'a K1Task,
        }
        let mut subtasks: Vec<K1Subtask<'_>> = Vec::new();
        for task in &tasks {
            for l in 1..4u8 {
                let child = task.trie.nodes[0].children[l as usize];
                if child != u32::MAX {
                    subtasks.push(K1Subtask {
                        first: task.first,
                        letter: l,
                        child_node: child as usize,
                        task,
                    });
                }
            }
        }

        let eval_subtask = |sub: &K1Subtask<'_>| -> (f64, usize, usize) {
            let mut scratch = TrieScratch::new(sub.task.max_depth);
            let s0 = sub.first;
            self.left_step_seq(
                s0,
                &left_id[s0],
                sub.letter,
                &mut scratch.bra_half[0],
                &mut scratch.folded[0],
                &mut scratch.envs[0],
            );
            scratch.gemm_steps += 2;

            let mut acc = 0.0;
            self.dfs_k1(
                sub.child_node,
                s0 + 1,
                0,
                &sub.task.trie,
                &sub.task.leaf_weights,
                &right_id,
                &mut scratch,
                &mut acc,
            );
            (acc, scratch.gemm_steps, scratch.dot_closes)
        };

        #[cfg(feature = "parallel")]
        let (acc_sum, gemm_steps, dot_closes) = if subtasks.len() >= 2 {
            subtasks
                .par_iter()
                .map(eval_subtask)
                .reduce(|| (0.0, 0, 0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2))
        } else {
            subtasks
                .iter()
                .map(eval_subtask)
                .fold((0.0, 0, 0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2))
        };
        #[cfg(not(feature = "parallel"))]
        let (acc_sum, gemm_steps, dot_closes) = subtasks
            .iter()
            .map(eval_subtask)
            .fold((0.0, 0, 0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));

        let total = id_sum + acc_sum / norm;
        (
            total,
            MitmContractStats {
                num_terms: terms.len(),
                gemm_steps,
                dot_closes,
                ..Default::default()
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn dfs_k1(
        &self,
        node: usize,
        next_site: usize,
        depth: usize,
        trie: &PauliTrie,
        leaf_weights: &[f64],
        right_id: &[Vec<Complex64>],
        scratch: &mut TrieScratch,
        acc: &mut f64,
    ) {
        let lid = trie.nodes[node].leaf;
        if lid != u32::MAX {
            let d = self.sites[next_site - 1].bond_right;
            let val = trace_lr_re(&scratch.envs[depth], &right_id[next_site], d);
            *acc += leaf_weights[lid as usize] * val;
            scratch.dot_closes += 1;
        }
        let children = trie.nodes[node].children;
        if children.iter().all(|&c| c == u32::MAX) {
            return;
        }
        let a = &self.sites[next_site];
        let bl = a.bond_left;
        let br = a.bond_right;
        {
            let bra_buf = &mut scratch.bra_half[depth + 1];
            bra_buf.resize(bl * 2 * br, ZERO);
            gemm_tn_seq::<true>(bra_buf, &scratch.envs[depth], &a.data, bl, bl, 2 * br);
            scratch.gemm_steps += 1;
        }
        for (li, &child) in children.iter().enumerate() {
            if child == u32::MAX {
                continue;
            }
            let len = scratch.bra_half[depth + 1].len();
            scratch.folded[depth + 1].resize(len, ZERO);
            fold_left_pauli(
                &scratch.bra_half[depth + 1],
                &mut scratch.folded[depth + 1],
                br,
                li as u8,
            );
            let out_env = &mut scratch.envs[depth + 1];
            out_env.resize(br * br, ZERO);
            gemm_tn_seq::<false>(out_env, &scratch.folded[depth + 1], &a.data, 2 * bl, br, br);
            scratch.gemm_steps += 1;

            self.dfs_k1(
                child as usize,
                next_site + 1,
                depth + 1,
                trie,
                leaf_weights,
                right_id,
                scratch,
                acc,
            );
        }
    }

    /// Chunked Bidirectional Split-Midpoint Pauli-Trie (`K2`).
    ///
    /// Materializes at most `MAX_K2_CACHE_BYTES` of the smaller side's unique boundary
    /// matrices per chunk (never falling back to `K1`), then streams only the paired
    /// opposite-side trie keys for each chunk and closes in `O(chi_m^2)` flat dot products.
    fn contract_pauli_sum_k2(&self, terms: &[SitePauliTerm]) -> (f64, MitmContractStats) {
        let n = self.num_qubits;
        if n <= 2 {
            return self.contract_pauli_sum_k1(terms);
        }
        let (left_id, right_id, norm) = self.precompute_identity_envs();
        if norm == 0.0 {
            return (0.0, MitmContractStats::default());
        }

        let mut s_min = n;
        let mut s_max = 0usize;
        let mut mid_sum = 0usize;
        let mut non_id = 0usize;
        for t in terms {
            if t.first != usize::MAX {
                s_min = s_min.min(t.first);
                s_max = s_max.max(t.last);
                mid_sum += (t.first + t.last).div_ceil(2);
                non_id += 1;
            }
        }
        if non_id == 0 {
            let id_sum: f64 = terms.iter().map(|t| t.weight).sum();
            return (
                id_sum,
                MitmContractStats {
                    num_terms: terms.len(),
                    ..Default::default()
                },
            );
        }
        if s_max <= s_min + 1 {
            return self.contract_pauli_sum_k1(terms);
        }
        let m = (mid_sum / non_id).clamp(s_min + 1, s_max);
        let chi_m = self.sites[m].bond_left;

        let mut id_sum = 0.0;
        let mut left_map: FxHashMap<&[u8], u32> =
            FxHashMap::with_capacity_and_hasher(terms.len().min(4096), FxBuildHasher);
        let mut right_map: FxHashMap<&[u8], u32> =
            FxHashMap::with_capacity_and_hasher(terms.len().min(4096), FxBuildHasher);
        let mut left_keys: Vec<&[u8]> = Vec::new();
        let mut right_keys: Vec<&[u8]> = Vec::new();
        let mut pairs: Vec<(u32, u32, f64)> = Vec::with_capacity(terms.len());

        for t in terms {
            if t.first == usize::MAX {
                id_sum += t.weight;
                continue;
            }
            let l_slice = if t.first >= m {
                &[][..]
            } else {
                &t.letters[t.first..m]
            };
            let r_slice = if t.last < m {
                &[][..]
            } else {
                &t.letters[m..=t.last]
            };
            let lid = match left_map.get(l_slice) {
                Some(&id) => id,
                None => {
                    let id = left_keys.len() as u32;
                    left_map.insert(l_slice, id);
                    left_keys.push(l_slice);
                    id
                }
            };
            let rid = match right_map.get(r_slice) {
                Some(&id) => id,
                None => {
                    let id = right_keys.len() as u32;
                    right_map.insert(r_slice, id);
                    right_keys.push(r_slice);
                    id
                }
            };
            pairs.push((lid, rid, t.weight));
        }

        let u_l = left_keys.len();
        let u_r = right_keys.len();
        let mat_elems = chi_m * chi_m;
        let mat_bytes = mat_elems.saturating_mul(16).max(1);
        let chunk_cap = (MAX_K2_CACHE_BYTES / mat_bytes).max(1);

        let mut acc_sum = 0.0;
        let mut gemm_steps = 0usize;
        let mut dot_closes = 0usize;

        if u_l <= u_r {
            let num_chunks = u_l.div_ceil(chunk_cap);
            let mut by_right: Vec<Vec<(u32, f64)>> = vec![Vec::new(); u_r];
            for chunk_idx in 0..num_chunks {
                let (c_start, c_end) = k2_chunk_range(chunk_idx, chunk_cap, u_l);
                let chunk_keys = &left_keys[c_start..c_end];
                let (left_mats_t, g_l) =
                    self.materialize_left_halves(m, chunk_keys, &left_id, mat_elems);
                gemm_steps += g_l;

                for v in &mut by_right {
                    v.clear();
                }
                for &(lid, rid, w) in &pairs {
                    let li = lid as usize;
                    if li >= c_start && li < c_end {
                        by_right[rid as usize].push(((li - c_start) as u32, w));
                    }
                }
                let (sum, g_r, dots) = self.stream_right_halves_and_close(
                    m,
                    &right_keys,
                    &right_id,
                    &left_mats_t,
                    &by_right,
                    mat_elems,
                );
                acc_sum += sum;
                gemm_steps += g_r;
                dot_closes += dots;
            }
        } else {
            let num_chunks = u_r.div_ceil(chunk_cap);
            let mut by_left: Vec<Vec<(u32, f64)>> = vec![Vec::new(); u_l];
            for chunk_idx in 0..num_chunks {
                let (c_start, c_end) = k2_chunk_range(chunk_idx, chunk_cap, u_r);
                let chunk_keys = &right_keys[c_start..c_end];
                let (right_mats_t, g_r) =
                    self.materialize_right_halves(m, chunk_keys, &right_id, mat_elems);
                gemm_steps += g_r;

                for v in &mut by_left {
                    v.clear();
                }
                for &(lid, rid, w) in &pairs {
                    let ri = rid as usize;
                    if ri >= c_start && ri < c_end {
                        by_left[lid as usize].push(((ri - c_start) as u32, w));
                    }
                }
                let (sum, g_l, dots) = self.stream_left_halves_and_close(
                    m,
                    &left_keys,
                    &left_id,
                    &right_mats_t,
                    &by_left,
                    mat_elems,
                );
                acc_sum += sum;
                gemm_steps += g_l;
                dot_closes += dots;
            }
        }

        let total = id_sum + acc_sum / norm;
        (
            total,
            MitmContractStats {
                num_terms: terms.len(),
                unique_left_halves: u_l,
                unique_right_halves: u_r,
                split_site: m,
                gemm_steps,
                dot_closes,
            },
        )
    }

    fn materialize_left_halves(
        &self,
        m: usize,
        left_keys: &[&[u8]],
        left_id: &[Vec<Complex64>],
        mat_elems: usize,
    ) -> (Vec<Complex64>, usize) {
        let chi_m = self.sites[m].bond_left;
        let u_l = left_keys.len();
        let mut out_mats = vec![ZERO; u_l * mat_elems];

        let mut by_first: Vec<Vec<u32>> = vec![Vec::new(); m];
        for (lid, key) in left_keys.iter().enumerate() {
            if key.is_empty() {
                let mut t = Vec::with_capacity(mat_elems);
                transpose_sq(&left_id[m], &mut t, chi_m);
                out_mats[lid * mat_elems..(lid + 1) * mat_elems].copy_from_slice(&t);
            } else {
                let first = m - key.len();
                by_first[first].push(lid as u32);
            }
        }

        let mut groups: Vec<(usize, PauliTrie)> = Vec::new();
        for (first, lids) in by_first.into_iter().enumerate() {
            if lids.is_empty() {
                continue;
            }
            let mut trie = PauliTrie::new();
            for lid in lids {
                trie.insert(left_keys[lid as usize], lid);
            }
            groups.push((first, trie));
        }

        let subs = build_trie_subtasks(&groups, |first| first + 1 < m);

        let eval_sub = |sub: &TrieSubtask<'_>| -> (Vec<(u32, Vec<Complex64>)>, usize) {
            let max_depth = m - sub.start_site;
            let mut scratch = TrieScratch::new(max_depth);
            let s0 = sub.start_site;
            self.left_step_seq(
                s0,
                &left_id[s0],
                sub.letter0,
                &mut scratch.bra_half[0],
                &mut scratch.folded[0],
                &mut scratch.envs[0],
            );
            scratch.gemm_steps += 2;
            let (next_site, depth) = if let Some(l1) = sub.letter1 {
                let (e0, e1) = scratch.envs.split_at_mut(1);
                self.left_step_seq(
                    s0 + 1,
                    &e0[0],
                    l1,
                    &mut scratch.bra_half[1],
                    &mut scratch.folded[1],
                    &mut e1[0],
                );
                scratch.gemm_steps += 2;
                (s0 + 2, 1)
            } else {
                (s0 + 1, 0)
            };

            let mut results: Vec<(u32, Vec<Complex64>)> = Vec::new();
            self.dfs_left_collect(
                sub.node,
                next_site,
                depth,
                m,
                sub.trie,
                &mut scratch,
                &mut results,
            );
            (results, scratch.gemm_steps)
        };

        #[cfg(feature = "parallel")]
        let collected: Vec<BoundaryMatsBatch> = if subs.len() >= 2 {
            subs.par_iter().map(eval_sub).collect()
        } else {
            subs.iter().map(eval_sub).collect()
        };
        #[cfg(not(feature = "parallel"))]
        let collected: Vec<BoundaryMatsBatch> = subs.iter().map(eval_sub).collect();

        let mut gemm_steps = 0usize;
        let mut tmp_t = Vec::with_capacity(mat_elems);
        for (vec, g) in collected {
            gemm_steps += g;
            for (lid, mat) in vec {
                transpose_sq(&mat, &mut tmp_t, chi_m);
                let base = lid as usize * mat_elems;
                out_mats[base..base + mat_elems].copy_from_slice(&tmp_t);
            }
        }
        (out_mats, gemm_steps)
    }

    #[allow(clippy::too_many_arguments)]
    fn dfs_left_collect(
        &self,
        node: usize,
        next_site: usize,
        depth: usize,
        m: usize,
        trie: &PauliTrie,
        scratch: &mut TrieScratch,
        results: &mut Vec<(u32, Vec<Complex64>)>,
    ) {
        if next_site == m {
            let lid = trie.nodes[node].leaf;
            if lid != u32::MAX {
                results.push((lid, scratch.envs[depth].clone()));
            }
            return;
        }
        let children = trie.nodes[node].children;
        let a = &self.sites[next_site];
        let bl = a.bond_left;
        let br = a.bond_right;
        {
            let bra_buf = &mut scratch.bra_half[depth + 1];
            bra_buf.resize(bl * 2 * br, ZERO);
            gemm_tn_seq::<true>(bra_buf, &scratch.envs[depth], &a.data, bl, bl, 2 * br);
            scratch.gemm_steps += 1;
        }
        for (li, &child) in children.iter().enumerate() {
            if child == u32::MAX {
                continue;
            }
            let len = scratch.bra_half[depth + 1].len();
            scratch.folded[depth + 1].resize(len, ZERO);
            fold_left_pauli(
                &scratch.bra_half[depth + 1],
                &mut scratch.folded[depth + 1],
                br,
                li as u8,
            );
            let out_env = &mut scratch.envs[depth + 1];
            out_env.resize(br * br, ZERO);
            gemm_tn_seq::<false>(out_env, &scratch.folded[depth + 1], &a.data, 2 * bl, br, br);
            scratch.gemm_steps += 1;
            self.dfs_left_collect(
                child as usize,
                next_site + 1,
                depth + 1,
                m,
                trie,
                scratch,
                results,
            );
        }
    }

    fn stream_right_halves_and_close(
        &self,
        m: usize,
        right_keys: &[&[u8]],
        right_id: &[Vec<Complex64>],
        left_mats_t: &[Complex64],
        by_right: &[Vec<(u32, f64)>],
        mat_elems: usize,
    ) -> (f64, usize, usize) {
        let n = self.num_qubits;
        let mut acc_empty = 0.0;
        let mut dots_empty = 0usize;

        let mut by_last: Vec<Vec<u32>> = vec![Vec::new(); n];
        for (rid, key) in right_keys.iter().enumerate() {
            if by_right[rid].is_empty() {
                continue;
            }
            if key.is_empty() {
                for &(lid, w) in &by_right[rid] {
                    let base = lid as usize * mat_elems;
                    acc_empty +=
                        w * dot_flat_re(&left_mats_t[base..base + mat_elems], &right_id[m]);
                    dots_empty += 1;
                }
            } else {
                let last = m + key.len() - 1;
                by_last[last].push(rid as u32);
            }
        }

        let mut groups: Vec<(usize, PauliTrie)> = Vec::new();
        let mut rev_buf: Vec<u8> = Vec::new();
        for (last, rids) in by_last.into_iter().enumerate() {
            if rids.is_empty() {
                continue;
            }
            let mut trie = PauliTrie::new();
            for rid in rids {
                rev_buf.clear();
                rev_buf.extend(right_keys[rid as usize].iter().rev().copied());
                trie.insert(&rev_buf, rid);
            }
            groups.push((last, trie));
        }

        let subs = build_trie_subtasks(&groups, |last| last > m);

        let eval_sub = |sub: &TrieSubtask<'_>| -> (f64, usize, usize) {
            let max_depth = sub.start_site - m + 1;
            let mut scratch = TrieScratch::new(max_depth);
            let s0 = sub.start_site;
            self.right_step_seq(
                s0,
                &right_id[s0 + 1],
                sub.letter0,
                &mut scratch.bra_half[0],
                &mut scratch.folded[0],
                &mut scratch.envs[0],
            );
            scratch.gemm_steps += 2;
            let (cur_site, depth) = if let Some(l1) = sub.letter1 {
                let (e0, e1) = scratch.envs.split_at_mut(1);
                self.right_step_seq(
                    s0 - 1,
                    &e0[0],
                    l1,
                    &mut scratch.bra_half[1],
                    &mut scratch.folded[1],
                    &mut e1[0],
                );
                scratch.gemm_steps += 2;
                (s0 - 1, 1)
            } else {
                (s0, 0)
            };

            let mut acc = 0.0;
            self.dfs_right_close(
                sub.node,
                cur_site,
                depth,
                m,
                sub.trie,
                left_mats_t,
                by_right,
                mat_elems,
                &mut scratch,
                &mut acc,
            );
            (acc, scratch.gemm_steps, scratch.dot_closes)
        };

        #[cfg(feature = "parallel")]
        let (acc_sub, g_sub, d_sub) = if subs.len() >= 2 {
            subs.par_iter()
                .map(eval_sub)
                .reduce(|| (0.0, 0, 0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2))
        } else {
            subs.iter()
                .map(eval_sub)
                .fold((0.0, 0, 0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2))
        };
        #[cfg(not(feature = "parallel"))]
        let (acc_sub, g_sub, d_sub) = subs
            .iter()
            .map(eval_sub)
            .fold((0.0, 0, 0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));

        (acc_empty + acc_sub, g_sub, dots_empty + d_sub)
    }

    #[allow(clippy::too_many_arguments)]
    fn dfs_right_close(
        &self,
        node: usize,
        cur_site: usize,
        depth: usize,
        m: usize,
        trie: &PauliTrie,
        left_mats_t: &[Complex64],
        by_right: &[Vec<(u32, f64)>],
        mat_elems: usize,
        scratch: &mut TrieScratch,
        acc: &mut f64,
    ) {
        if cur_site == m {
            let rid = trie.nodes[node].leaf;
            if rid != u32::MAX {
                let r_mat = &scratch.envs[depth];
                for &(lid, w) in &by_right[rid as usize] {
                    let base = lid as usize * mat_elems;
                    *acc += w * dot_flat_re(&left_mats_t[base..base + mat_elems], r_mat);
                    scratch.dot_closes += 1;
                }
            }
            return;
        }
        let next_site = cur_site - 1;
        let children = trie.nodes[node].children;
        let a = &self.sites[next_site];
        let bl = a.bond_left;
        let br = a.bond_right;
        {
            let ket_buf = &mut scratch.bra_half[depth + 1];
            ket_buf.resize(bl * 2 * br, ZERO);
            gemm_nn_seq(ket_buf, &a.data, &scratch.envs[depth], 2 * bl, br, br);
            scratch.gemm_steps += 1;
        }
        for (li, &child) in children.iter().enumerate() {
            if child == u32::MAX {
                continue;
            }
            let len = scratch.bra_half[depth + 1].len();
            scratch.folded[depth + 1].resize(len, ZERO);
            fold_right_pauli(
                &scratch.bra_half[depth + 1],
                &mut scratch.folded[depth + 1],
                br,
                li as u8,
            );
            let out_env = &mut scratch.envs[depth + 1];
            out_env.resize(bl * bl, ZERO);
            gemm_nh_seq(out_env, &scratch.folded[depth + 1], &a.data, bl, 2 * br, bl);
            scratch.gemm_steps += 1;
            self.dfs_right_close(
                child as usize,
                next_site,
                depth + 1,
                m,
                trie,
                left_mats_t,
                by_right,
                mat_elems,
                scratch,
                acc,
            );
        }
    }

    fn materialize_right_halves(
        &self,
        m: usize,
        right_keys: &[&[u8]],
        right_id: &[Vec<Complex64>],
        mat_elems: usize,
    ) -> (Vec<Complex64>, usize) {
        let n = self.num_qubits;
        let chi_m = self.sites[m].bond_left;
        let u_r = right_keys.len();
        let mut out_mats = vec![ZERO; u_r * mat_elems];

        let mut by_last: Vec<Vec<u32>> = vec![Vec::new(); n];
        for (rid, key) in right_keys.iter().enumerate() {
            if key.is_empty() {
                let mut t = Vec::with_capacity(mat_elems);
                transpose_sq(&right_id[m], &mut t, chi_m);
                out_mats[rid * mat_elems..(rid + 1) * mat_elems].copy_from_slice(&t);
            } else {
                let last = m + key.len() - 1;
                by_last[last].push(rid as u32);
            }
        }

        let mut groups: Vec<(usize, PauliTrie)> = Vec::new();
        let mut rev_buf: Vec<u8> = Vec::new();
        for (last, rids) in by_last.into_iter().enumerate() {
            if rids.is_empty() {
                continue;
            }
            let mut trie = PauliTrie::new();
            for rid in rids {
                rev_buf.clear();
                rev_buf.extend(right_keys[rid as usize].iter().rev().copied());
                trie.insert(&rev_buf, rid);
            }
            groups.push((last, trie));
        }

        let subs = build_trie_subtasks(&groups, |last| last > m);

        let eval_sub = |sub: &TrieSubtask<'_>| -> (Vec<(u32, Vec<Complex64>)>, usize) {
            let max_depth = sub.start_site - m + 1;
            let mut scratch = TrieScratch::new(max_depth);
            let s0 = sub.start_site;
            self.right_step_seq(
                s0,
                &right_id[s0 + 1],
                sub.letter0,
                &mut scratch.bra_half[0],
                &mut scratch.folded[0],
                &mut scratch.envs[0],
            );
            scratch.gemm_steps += 2;
            let (cur_site, depth) = if let Some(l1) = sub.letter1 {
                let (e0, e1) = scratch.envs.split_at_mut(1);
                self.right_step_seq(
                    s0 - 1,
                    &e0[0],
                    l1,
                    &mut scratch.bra_half[1],
                    &mut scratch.folded[1],
                    &mut e1[0],
                );
                scratch.gemm_steps += 2;
                (s0 - 1, 1)
            } else {
                (s0, 0)
            };

            let mut results = Vec::new();
            self.dfs_right_collect(
                sub.node,
                cur_site,
                depth,
                m,
                sub.trie,
                &mut scratch,
                &mut results,
            );
            (results, scratch.gemm_steps)
        };

        #[cfg(feature = "parallel")]
        let collected: Vec<BoundaryMatsBatch> = if subs.len() >= 2 {
            subs.par_iter().map(eval_sub).collect()
        } else {
            subs.iter().map(eval_sub).collect()
        };
        #[cfg(not(feature = "parallel"))]
        let collected: Vec<BoundaryMatsBatch> = subs.iter().map(eval_sub).collect();

        let mut gemm_steps = 0usize;
        let mut tmp_t = Vec::with_capacity(mat_elems);
        for (vec, g) in collected {
            gemm_steps += g;
            for (rid, mat) in vec {
                transpose_sq(&mat, &mut tmp_t, chi_m);
                let base = rid as usize * mat_elems;
                out_mats[base..base + mat_elems].copy_from_slice(&tmp_t);
            }
        }
        (out_mats, gemm_steps)
    }

    #[allow(clippy::too_many_arguments)]
    fn dfs_right_collect(
        &self,
        node: usize,
        cur_site: usize,
        depth: usize,
        m: usize,
        trie: &PauliTrie,
        scratch: &mut TrieScratch,
        results: &mut Vec<(u32, Vec<Complex64>)>,
    ) {
        if cur_site == m {
            let rid = trie.nodes[node].leaf;
            if rid != u32::MAX {
                results.push((rid, scratch.envs[depth].clone()));
            }
            return;
        }
        let next_site = cur_site - 1;
        let children = trie.nodes[node].children;
        let a = &self.sites[next_site];
        let bl = a.bond_left;
        let br = a.bond_right;
        {
            let ket_buf = &mut scratch.bra_half[depth + 1];
            ket_buf.resize(bl * 2 * br, ZERO);
            gemm_nn_seq(ket_buf, &a.data, &scratch.envs[depth], 2 * bl, br, br);
            scratch.gemm_steps += 1;
        }
        for (li, &child) in children.iter().enumerate() {
            if child == u32::MAX {
                continue;
            }
            let len = scratch.bra_half[depth + 1].len();
            scratch.folded[depth + 1].resize(len, ZERO);
            fold_right_pauli(
                &scratch.bra_half[depth + 1],
                &mut scratch.folded[depth + 1],
                br,
                li as u8,
            );
            let out_env = &mut scratch.envs[depth + 1];
            out_env.resize(bl * bl, ZERO);
            gemm_nh_seq(out_env, &scratch.folded[depth + 1], &a.data, bl, 2 * br, bl);
            scratch.gemm_steps += 1;
            self.dfs_right_collect(
                child as usize,
                next_site,
                depth + 1,
                m,
                trie,
                scratch,
                results,
            );
        }
    }

    fn stream_left_halves_and_close(
        &self,
        m: usize,
        left_keys: &[&[u8]],
        left_id: &[Vec<Complex64>],
        right_mats_t: &[Complex64],
        by_left: &[Vec<(u32, f64)>],
        mat_elems: usize,
    ) -> (f64, usize, usize) {
        let mut acc_empty = 0.0;
        let mut dots_empty = 0usize;

        let mut by_first: Vec<Vec<u32>> = vec![Vec::new(); m];
        for (lid, key) in left_keys.iter().enumerate() {
            if by_left[lid].is_empty() {
                continue;
            }
            if key.is_empty() {
                for &(rid, w) in &by_left[lid] {
                    let base = rid as usize * mat_elems;
                    acc_empty +=
                        w * dot_flat_re(&left_id[m], &right_mats_t[base..base + mat_elems]);
                    dots_empty += 1;
                }
            } else {
                let first = m - key.len();
                by_first[first].push(lid as u32);
            }
        }

        let mut groups: Vec<(usize, PauliTrie)> = Vec::new();
        for (first, lids) in by_first.into_iter().enumerate() {
            if lids.is_empty() {
                continue;
            }
            let mut trie = PauliTrie::new();
            for lid in lids {
                trie.insert(left_keys[lid as usize], lid);
            }
            groups.push((first, trie));
        }

        let subs = build_trie_subtasks(&groups, |first| first + 1 < m);

        let eval_sub = |sub: &TrieSubtask<'_>| -> (f64, usize, usize) {
            let max_depth = m - sub.start_site;
            let mut scratch = TrieScratch::new(max_depth);
            let s0 = sub.start_site;
            self.left_step_seq(
                s0,
                &left_id[s0],
                sub.letter0,
                &mut scratch.bra_half[0],
                &mut scratch.folded[0],
                &mut scratch.envs[0],
            );
            scratch.gemm_steps += 2;
            let (next_site, depth) = if let Some(l1) = sub.letter1 {
                let (e0, e1) = scratch.envs.split_at_mut(1);
                self.left_step_seq(
                    s0 + 1,
                    &e0[0],
                    l1,
                    &mut scratch.bra_half[1],
                    &mut scratch.folded[1],
                    &mut e1[0],
                );
                scratch.gemm_steps += 2;
                (s0 + 2, 1)
            } else {
                (s0 + 1, 0)
            };

            let mut acc = 0.0;
            self.dfs_left_close(
                sub.node,
                next_site,
                depth,
                m,
                sub.trie,
                right_mats_t,
                by_left,
                mat_elems,
                &mut scratch,
                &mut acc,
            );
            (acc, scratch.gemm_steps, scratch.dot_closes)
        };

        #[cfg(feature = "parallel")]
        let (acc_sub, g_sub, d_sub) = if subs.len() >= 2 {
            subs.par_iter()
                .map(eval_sub)
                .reduce(|| (0.0, 0, 0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2))
        } else {
            subs.iter()
                .map(eval_sub)
                .fold((0.0, 0, 0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2))
        };
        #[cfg(not(feature = "parallel"))]
        let (acc_sub, g_sub, d_sub) = subs
            .iter()
            .map(eval_sub)
            .fold((0.0, 0, 0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));

        (acc_empty + acc_sub, g_sub, dots_empty + d_sub)
    }

    #[allow(clippy::too_many_arguments)]
    fn dfs_left_close(
        &self,
        node: usize,
        next_site: usize,
        depth: usize,
        m: usize,
        trie: &PauliTrie,
        right_mats_t: &[Complex64],
        by_left: &[Vec<(u32, f64)>],
        mat_elems: usize,
        scratch: &mut TrieScratch,
        acc: &mut f64,
    ) {
        if next_site == m {
            let lid = trie.nodes[node].leaf;
            if lid != u32::MAX {
                let l_mat = &scratch.envs[depth];
                for &(rid, w) in &by_left[lid as usize] {
                    let base = rid as usize * mat_elems;
                    *acc += w * dot_flat_re(l_mat, &right_mats_t[base..base + mat_elems]);
                    scratch.dot_closes += 1;
                }
            }
            return;
        }
        let children = trie.nodes[node].children;
        let a = &self.sites[next_site];
        let bl = a.bond_left;
        let br = a.bond_right;
        {
            let bra_buf = &mut scratch.bra_half[depth + 1];
            bra_buf.resize(bl * 2 * br, ZERO);
            gemm_tn_seq::<true>(bra_buf, &scratch.envs[depth], &a.data, bl, bl, 2 * br);
            scratch.gemm_steps += 1;
        }
        for (li, &child) in children.iter().enumerate() {
            if child == u32::MAX {
                continue;
            }
            let len = scratch.bra_half[depth + 1].len();
            scratch.folded[depth + 1].resize(len, ZERO);
            fold_left_pauli(
                &scratch.bra_half[depth + 1],
                &mut scratch.folded[depth + 1],
                br,
                li as u8,
            );
            let out_env = &mut scratch.envs[depth + 1];
            out_env.resize(br * br, ZERO);
            gemm_tn_seq::<false>(out_env, &scratch.folded[depth + 1], &a.data, 2 * bl, br, br);
            scratch.gemm_steps += 1;
            self.dfs_left_close(
                child as usize,
                next_site + 1,
                depth + 1,
                m,
                trie,
                right_mats_t,
                by_left,
                mat_elems,
                scratch,
                acc,
            );
        }
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::{k2_chunk_range, transpose_sq_index};

    #[kani::proof]
    fn mitm_contract_indexing_and_chunking_in_bounds() {
        let d: usize = kani::any();
        kani::assume((1..=16).contains(&d));
        let r: usize = kani::any();
        let c: usize = kani::any();
        kani::assume(r < d && c < d);
        let idx = transpose_sq_index(r, c, d);
        assert!(idx < d * d);
        assert_eq!(transpose_sq_index(c, r, d), r * d + c);

        let total: usize = kani::any();
        let cap: usize = kani::any();
        kani::assume((1..=32).contains(&total));
        kani::assume((1..=16).contains(&cap));
        let chunks = total.div_ceil(cap);
        let ci: usize = kani::any();
        kani::assume(ci < chunks);
        let (start, end) = k2_chunk_range(ci, cap, total);
        assert!(start < end);
        assert!(end <= total);
        assert!(end - start <= cap);
        if ci + 1 < chunks {
            let (next_start, _) = k2_chunk_range(ci + 1, cap, total);
            assert_eq!(end, next_start);
        } else {
            assert_eq!(end, total);
        }
    }
}
