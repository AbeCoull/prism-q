//! Exact `O(R^2 n^3)` `rayon`-parallel autoregressive bitstring sampler with
//! packed column-major upper-triangle skew-symmetric Woodbury updates,
//! adaptive shot-parallel / pair-parallel zero-clone DFS prefix-tree batching,
//! per-thread reusable workspaces, and lazy exact singular-pair fallback.

use num_complex::Complex64;
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::compress::{GramCache, upper_idx};
use super::overlap::{OverlapMeta, overlap_and_inverse, overlap_complex};
use super::pfaffian::PfaffianScratch;
use super::ratios::{swap_skew_packed, woodbury_rank2_packed};
use super::state::{BitString, BranchScratch, GaussianBranch};

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
const ONE: Complex64 = Complex64::new(1.0, 0.0);
const SAMPLE_WOODBURY_MIN_RATIO: f64 = 1e-5;
const MAX_DFS_SPLIT_DEPTH: usize = 10;

/// Immutable pair metadata computed ONCE before all shots.
#[derive(Debug, Clone)]
struct PairTemplate {
    r: usize,
    s: usize,
    meta: OverlapMeta,
}

/// Compact per-pair mutable Woodbury state carried down the autoregressive chain.
/// Stores ONLY the strict upper triangle (`0 <= i < j < m_cur`) packed column-major
/// at `w[j * (j - 1) / 2 + i]`.
#[derive(Debug, Clone)]
struct SamplePairState {
    m_cur: usize,
    w: Vec<Complex64>,
    pos_of_orig: Vec<usize>,
    orig_of_pos: Vec<usize>,
    /// For each `j` in `0..d`: `0` = untouched, `1` = r-part zeroed, `2` = s-part zeroed.
    d_status: Vec<u8>,
    ov: Complex64,
    invertible: bool,
}

#[inline]
fn packed_len(m: usize) -> usize {
    m * m.saturating_sub(1) / 2
}

fn pack_upper_from_row_major(inv_w: &[Complex64], m: usize) -> Vec<Complex64> {
    let mut packed = vec![ZERO; packed_len(m)];
    for j in 1..m {
        let col_off = j * (j - 1) / 2;
        for i in 0..j {
            packed[col_off + i] = inv_w[i * m + j];
        }
    }
    packed
}

impl SamplePairState {
    /// Copy active packed prefix `0..m_cur` from `src` reusing existing Vec capacities.
    fn copy_from(&mut self, src: &SamplePairState) {
        self.m_cur = src.m_cur;
        self.ov = src.ov;
        self.invertible = src.invertible;
        if src.invertible && src.m_cur > 0 {
            let need = packed_len(src.m_cur);
            if self.w.len() < need {
                self.w.resize(src.w.len().max(need), ZERO);
            }
            self.w[..need].copy_from_slice(&src.w[..need]);
            self.pos_of_orig.clear();
            self.pos_of_orig.extend_from_slice(&src.pos_of_orig);
            self.orig_of_pos.clear();
            self.orig_of_pos.extend_from_slice(&src.orig_of_pos);
            self.d_status.clear();
            self.d_status.extend_from_slice(&src.d_status);
        }
    }
}

/// Lazily-initialized projected branches (ONLY allocated if a shot encounters a singular pair).
#[derive(Debug, Clone)]
struct LazyProjState {
    depth: usize,
    alive: Vec<bool>,
    branches: Vec<GaussianBranch>,
    scales: Vec<f64>,
}

/// Mutable autoregressive sampling state at qubit prefix `0..depth`.
#[derive(Debug, Clone)]
struct SampleState {
    depth: usize,
    prefix_bits: Vec<bool>,
    prefix_probs: Vec<f64>,
    pairs: Vec<SamplePairState>,
    lazy_proj: Option<LazyProjState>,
}

impl SampleState {
    fn copy_from(&mut self, src: &SampleState) {
        self.depth = src.depth;
        self.prefix_bits.clear();
        self.prefix_bits.extend_from_slice(&src.prefix_bits);
        self.prefix_probs.clear();
        self.prefix_probs.extend_from_slice(&src.prefix_probs);
        if self.pairs.len() != src.pairs.len() {
            self.pairs = src.pairs.clone();
        } else {
            for (dst, s) in self.pairs.iter_mut().zip(&src.pairs) {
                dst.copy_from(s);
            }
        }
        self.lazy_proj = src.lazy_proj.clone();
    }
}

/// Shared read-only sampling problem context precomputed ONCE for all shots.
struct SampleContext<'a> {
    n: usize,
    r_len: usize,
    orig_branches: &'a [GaussianBranch],
    norm_coeffs: Vec<Complex64>,
    templates: Vec<PairTemplate>,
}

/// Reusable per-thread scratch for zero-allocation packed Woodbury loops.
#[derive(Debug, Clone, Default)]
struct SampleScratch {
    col_a: Vec<Complex64>,
    col_b: Vec<Complex64>,
    v_vec: Vec<Complex64>,
    wv_vec: Vec<Complex64>,
    pf: PfaffianScratch,
    branch: BranchScratch,
}

impl SampleScratch {
    fn with_qubits(n: usize) -> Self {
        let m = 2 * n;
        Self {
            col_a: vec![ZERO; m],
            col_b: vec![ZERO; m],
            v_vec: vec![ZERO; m],
            wv_vec: vec![ZERO; m],
            pf: PfaffianScratch::with_capacity(m),
            branch: BranchScratch::with_qubits(n),
        }
    }

    fn ensure(&mut self, n: usize) {
        let m = 2 * n;
        if self.col_a.len() < m {
            self.col_a.resize(m, ZERO);
            self.col_b.resize(m, ZERO);
            self.v_vec.resize(m, ZERO);
            self.wv_vec.resize(m, ZERO);
        }
        self.pf.ensure_size(m);
        self.branch.ensure(n);
    }
}

#[inline]
fn w_packed_get(w: &[Complex64], a: usize, b: usize) -> Complex64 {
    if a < b {
        w[b * (b - 1) / 2 + a]
    } else if a > b {
        -w[a * (a - 1) / 2 + b]
    } else {
        ZERO
    }
}

/// Extract column `p` (`out[i] = W[i, p]`) from packed column-major strict upper triangle.
#[inline]
fn extract_packed_col(w: &[Complex64], m_cur: usize, p: usize, out: &mut [Complex64]) {
    if p > 0 {
        let col_p = p * (p - 1) / 2;
        out[..p].copy_from_slice(&w[col_p..col_p + p]);
    }
    out[p] = ZERO;
    for i in (p + 1)..m_cur {
        out[i] = -w[i * (i - 1) / 2 + p];
    }
}

/// Zero-recompute builder reusing already-inverted `W_{rs}` from `GramCache`.
fn build_sample_context_from_cache<'a>(
    branches: &'a [GaussianBranch],
    coeffs: &[Complex64],
    cache: &GramCache,
) -> (SampleContext<'a>, SampleState) {
    let r_len = branches.len();
    let n = branches[0].n;
    let num_pairs = r_len * (r_len + 1) / 2;
    let mut templates = Vec::with_capacity(num_pairs);
    let mut pairs = Vec::with_capacity(num_pairs);
    let mut norm_sq = 0.0f64;

    for r in 0..r_len {
        for s in r..r_len {
            let ov = cache.gram[r * r_len + s];
            let term = (coeffs[r].conj() * coeffs[s] * ov).re;
            norm_sq += if r == s { term } else { 2.0 * term };

            if let Some(pinv) = &cache.pairs[upper_idx(r, s, r_len)]
                && pinv.invertible
                && pinv.ov.norm() > 1e-13
            {
                let m = pinv.meta.m;
                let d = pinv.meta.d;
                templates.push(PairTemplate {
                    r,
                    s,
                    meta: pinv.meta.clone(),
                });
                pairs.push(SamplePairState {
                    m_cur: m,
                    w: pack_upper_from_row_major(&pinv.inv_w, m),
                    pos_of_orig: (0..m).collect(),
                    orig_of_pos: (0..m).collect(),
                    d_status: vec![0u8; d],
                    ov: pinv.ov,
                    invertible: true,
                });
            } else {
                templates.push(PairTemplate {
                    r,
                    s,
                    meta: OverlapMeta {
                        n,
                        u: 0,
                        d: 0,
                        m: 0,
                        u_modes: Vec::new(),
                        d_modes: Vec::new(),
                        u_pos: vec![None; n],
                        d_pos: vec![None; n],
                        prefactor_sign: 1.0,
                        alpha_prod: super::pfaffian::LogComplex::zero(),
                    },
                });
                pairs.push(SamplePairState {
                    m_cur: 0,
                    w: Vec::new(),
                    pos_of_orig: Vec::new(),
                    orig_of_pos: Vec::new(),
                    d_status: Vec::new(),
                    ov: if ov.re.is_finite() && ov.im.is_finite() {
                        ov
                    } else {
                        ZERO
                    },
                    invertible: false,
                });
            }
        }
    }

    let norm = norm_sq.max(1e-300).sqrt();
    let norm_coeffs: Vec<Complex64> = coeffs.iter().map(|&c| c / norm).collect();

    (
        SampleContext {
            n,
            r_len,
            orig_branches: branches,
            norm_coeffs,
            templates,
        },
        SampleState {
            depth: 0,
            prefix_bits: Vec::with_capacity(n),
            prefix_probs: Vec::with_capacity(n),
            pairs,
            lazy_proj: None,
        },
    )
}

/// Build shared templates and initial `depth = 0` sampling state by computing
/// `W_{rs} = M_tilde_{rs}^{-1}` ONCE across all `R(R+1)/2` pairs in parallel.
fn build_initial_sample_context<'a>(
    branches: &'a [GaussianBranch],
    coeffs: &[Complex64],
) -> (SampleContext<'a>, SampleState) {
    let r_len = branches.len();
    let n = if r_len > 0 { branches[0].n } else { 0 };
    let pair_coords: Vec<(usize, usize)> = (0..r_len)
        .flat_map(|r| (r..r_len).map(move |s| (r, s)))
        .collect();

    let build_pair = |scratch: &mut PfaffianScratch,
                      (r, s): (usize, usize)|
     -> (PairTemplate, SamplePairState) {
        let mut inv_w = Vec::new();
        match overlap_and_inverse(&branches[r], &branches[s], scratch, &mut inv_w) {
            Some((ov_log, meta, invertible)) => {
                let m = meta.m;
                let d = meta.d;
                let ov = ov_log.to_complex();
                let ok = invertible && ov.norm() > 1e-13;
                let packed = if ok {
                    pack_upper_from_row_major(&inv_w, m)
                } else {
                    Vec::new()
                };
                let tmpl = PairTemplate { r, s, meta };
                let state = SamplePairState {
                    m_cur: if ok { m } else { 0 },
                    w: packed,
                    pos_of_orig: if ok { (0..m).collect() } else { Vec::new() },
                    orig_of_pos: if ok { (0..m).collect() } else { Vec::new() },
                    d_status: vec![0u8; d],
                    ov,
                    invertible: ok,
                };
                (tmpl, state)
            }
            None => {
                let tmpl = PairTemplate {
                    r,
                    s,
                    meta: OverlapMeta {
                        n,
                        u: 0,
                        d: 0,
                        m: 0,
                        u_modes: Vec::new(),
                        d_modes: Vec::new(),
                        u_pos: vec![None; n],
                        d_pos: vec![None; n],
                        prefactor_sign: 1.0,
                        alpha_prod: super::pfaffian::LogComplex::zero(),
                    },
                };
                let state = SamplePairState {
                    m_cur: 0,
                    w: Vec::new(),
                    pos_of_orig: Vec::new(),
                    orig_of_pos: Vec::new(),
                    d_status: Vec::new(),
                    ov: ZERO,
                    invertible: false,
                };
                (tmpl, state)
            }
        }
    };

    #[cfg(feature = "parallel")]
    let built: Vec<_> = if pair_coords.len() >= 16 {
        pair_coords
            .into_par_iter()
            .map_init(|| PfaffianScratch::with_capacity(2 * n), build_pair)
            .collect()
    } else {
        let mut scratch = PfaffianScratch::with_capacity(2 * n);
        pair_coords
            .into_iter()
            .map(|p| build_pair(&mut scratch, p))
            .collect()
    };
    #[cfg(not(feature = "parallel"))]
    let built: Vec<_> = {
        let mut scratch = PfaffianScratch::with_capacity(2 * n);
        pair_coords
            .into_iter()
            .map(|p| build_pair(&mut scratch, p))
            .collect()
    };

    let mut templates = Vec::with_capacity(built.len());
    let mut pairs = Vec::with_capacity(built.len());
    let mut norm_sq = 0.0f64;
    for (tmpl, mut st) in built {
        if !st.ov.re.is_finite() || !st.ov.im.is_finite() {
            st.ov = ZERO;
            st.invertible = false;
        }
        let term = (coeffs[tmpl.r].conj() * coeffs[tmpl.s] * st.ov).re;
        norm_sq += if tmpl.r == tmpl.s { term } else { 2.0 * term };
        templates.push(tmpl);
        pairs.push(st);
    }

    let norm = norm_sq.max(1e-300).sqrt();
    let norm_coeffs: Vec<Complex64> = coeffs.iter().map(|&c| c / norm).collect();

    let ctx = SampleContext {
        n,
        r_len,
        orig_branches: branches,
        norm_coeffs,
        templates,
    };
    let init_state = SampleState {
        depth: 0,
        prefix_bits: Vec::with_capacity(n),
        prefix_probs: Vec::with_capacity(n),
        pairs,
        lazy_proj: None,
    };
    (ctx, init_state)
}

/// Ensure `state.lazy_proj` is caught up to `state.depth` (only called when a pair is singular).
fn ensure_lazy_proj(ctx: &SampleContext<'_>, state: &mut SampleState, scratch: &mut SampleScratch) {
    let target_depth = state.depth;
    if state.lazy_proj.is_none() {
        state.lazy_proj = Some(LazyProjState {
            depth: 0,
            alive: vec![true; ctx.r_len],
            branches: ctx.orig_branches.to_vec(),
            scales: vec![1.0; ctx.r_len],
        });
    }
    let lp = state.lazy_proj.as_mut().unwrap();
    while lp.depth < target_depth {
        let k = lp.depth;
        let bit = state.prefix_bits[k];
        let inv_sqrt_prob = (1.0 / state.prefix_probs[k].max(1e-300)).sqrt();
        for r in 0..ctx.r_len {
            if !lp.alive[r] {
                continue;
            }
            if let Some(p_r) = lp.branches[r].apply_projector_1q(k, bit, &mut scratch.branch) {
                lp.scales[r] *= p_r.sqrt() * inv_sqrt_prob;
                if lp.scales[r] < 1e-150 {
                    lp.alive[r] = false;
                    lp.scales[r] = 0.0;
                }
            } else {
                lp.alive[r] = false;
                lp.scales[r] = 0.0;
            }
        }
        lp.depth += 1;
    }
}

/// Fill perturbation vector `v_out[0..m_cur]` in compact coordinates for mode `k in D`.
#[inline]
fn fill_compact_d_vector(
    orig_r: &GaussianBranch,
    orig_s: &GaussianBranch,
    meta: &OverlapMeta,
    pair: &SamplePairState,
    k: usize,
    zero_r: bool,
    v_out: &mut [Complex64],
) {
    let n = meta.n;
    let u = meta.u;
    let u_modes = &meta.u_modes;
    let d_modes = &meta.d_modes;
    let ck = meta.d_index(k).unwrap();
    let row_k = k * n;

    for (pos, v_slot) in v_out.iter_mut().enumerate().take(pair.m_cur) {
        let orig = pair.orig_of_pos[pos];
        if orig == ck {
            *v_slot = ZERO;
        } else if orig < u {
            *v_slot = if zero_r {
                orig_r.z[row_k + u_modes[orig]].conj()
            } else {
                ZERO
            };
        } else if orig < 2 * u {
            *v_slot = if !zero_r {
                -orig_s.z[row_k + u_modes[orig - u]]
            } else {
                ZERO
            };
        } else {
            let j = orig - 2 * u;
            let qj = d_modes[j];
            if zero_r {
                *v_slot = if pair.d_status[j] != 1 {
                    orig_r.z[row_k + qj].conj()
                } else {
                    ZERO
                };
            } else {
                *v_slot = if pair.d_status[j] != 2 {
                    -orig_s.z[row_k + qj]
                } else {
                    ZERO
                };
            }
        }
    }
}

/// Compute exact conditional probability `P(y_k = 0 | y_{<k})` at `k = state.depth`.
fn prob_zero(ctx: &SampleContext<'_>, state: &mut SampleState, scratch: &mut SampleScratch) -> f64 {
    let k = state.depth;
    scratch.ensure(ctx.n);

    let mut has_singular = false;
    for pair in &state.pairs {
        if !pair.invertible {
            has_singular = true;
            break;
        }
    }

    let mut proj0_branches: Vec<Option<(GaussianBranch, f64)>> = Vec::new();
    if has_singular {
        ensure_lazy_proj(ctx, state, scratch);
        let lp = state.lazy_proj.as_ref().unwrap();
        proj0_branches.resize(ctx.r_len, None);
        for (r, slot) in proj0_branches.iter_mut().enumerate().take(ctx.r_len) {
            if !lp.alive[r] {
                continue;
            }
            let mut b0 = lp.branches[r].clone();
            if let Some(p0) = b0.apply_projector_1q(k, false, &mut scratch.branch) {
                *slot = Some((b0, lp.scales[r] * p0.sqrt()));
            }
        }
    }

    let mut p0_sum = 0.0f64;
    for (tmpl, pair) in ctx.templates.iter().zip(&state.pairs) {
        let r = tmpl.r;
        let s = tmpl.s;
        let ov0 = if pair.invertible {
            let ratio0 = if let Some((ak, bk)) = tmpl.meta.u_pair(k) {
                let pa = pair.pos_of_orig[ak];
                let pb = pair.pos_of_orig[bk];
                let xk = ctx.orig_branches[r].pivot.get(k);
                let w_ab = w_packed_get(&pair.w, pa, pb);
                if !xk { -w_ab } else { ONE + w_ab }
            } else {
                let ck = tmpl.meta.d_index(k).unwrap();
                let pc = pair.pos_of_orig[ck];
                let xr = ctx.orig_branches[r].pivot.get(k);
                let zero_r = !xr;
                fill_compact_d_vector(
                    &ctx.orig_branches[r],
                    &ctx.orig_branches[s],
                    &tmpl.meta,
                    pair,
                    k,
                    zero_r,
                    &mut scratch.v_vec,
                );
                // (W v)[pc] = -sum_{j < pc} W[j, pc] v[j] + sum_{j > pc} W[pc, j] v[j].
                let v_s = &scratch.v_vec[..pair.m_cur];
                let mut wv_c = ZERO;
                if pc > 0 {
                    let col_pc = &pair.w[pc * (pc - 1) / 2..pc * (pc + 1) / 2];
                    for j in 0..pc {
                        wv_c -= col_pc[j] * v_s[j];
                    }
                }
                for (j, &vj) in v_s.iter().enumerate().take(pair.m_cur).skip(pc + 1) {
                    wv_c += pair.w[j * (j - 1) / 2 + pc] * vj;
                }
                ONE - wv_c
            };
            pair.ov * ratio0
        } else {
            match (&proj0_branches[r], &proj0_branches[s]) {
                (Some((br, sr)), Some((bs, ss))) => {
                    overlap_complex(br, bs, &mut scratch.pf) * (sr * ss)
                }
                _ => ZERO,
            }
        };

        let term = (ctx.norm_coeffs[r].conj() * ctx.norm_coeffs[s] * ov0).re;
        p0_sum += if r == s { term } else { 2.0 * term };
    }

    p0_sum.clamp(0.0, 1.0)
}

/// Swap index `pos` to `target_pos` in packed column-major `SamplePairState`.
#[inline]
fn swap_compact_pos_packed(
    pair: &mut SamplePairState,
    width: usize,
    pos: usize,
    target_pos: usize,
    col_a: &mut [Complex64],
    col_b: &mut [Complex64],
) {
    if pos == target_pos {
        return;
    }
    swap_skew_packed(&mut pair.w, width, pos, target_pos);
    let orig_p = pair.orig_of_pos[pos];
    let orig_t = pair.orig_of_pos[target_pos];
    pair.orig_of_pos.swap(pos, target_pos);
    pair.pos_of_orig[orig_p] = target_pos;
    pair.pos_of_orig[orig_t] = pos;
    col_a.swap(pos, target_pos);
    col_b.swap(pos, target_pos);
}

/// Lightweight per-worker scratch for `advance_one_pair` (ONLY `4 * 2n` Complex64 =
/// 8 KB for `n = 64`, ZERO Pfaffian/BranchScratch allocations!).
#[cfg(feature = "parallel")]
struct PairAdvanceScratch {
    col_a: Vec<Complex64>,
    col_b: Vec<Complex64>,
    v_vec: Vec<Complex64>,
    wv_vec: Vec<Complex64>,
}

#[cfg(feature = "parallel")]
impl PairAdvanceScratch {
    fn with_qubits(n: usize) -> Self {
        let m = 2 * n;
        Self {
            col_a: vec![ZERO; m],
            col_b: vec![ZERO; m],
            v_vec: vec![ZERO; m],
            wv_vec: vec![ZERO; m],
        }
    }
}

/// Update one `SamplePairState` in-place for qubit `k` projected onto `bit` with `inv_prob`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn advance_one_pair(
    ctx: &SampleContext<'_>,
    tmpl: &PairTemplate,
    pair: &mut SamplePairState,
    k: usize,
    bit: bool,
    inv_prob: f64,
    col_a: &mut [Complex64],
    col_b: &mut [Complex64],
    v_vec: &mut [Complex64],
    wv_vec: &mut [Complex64],
) {
    if !pair.invertible {
        return;
    }
    let r = tmpl.r;
    let s = tmpl.s;
    if let Some((ak, bk)) = tmpl.meta.u_pair(k) {
        let pa = pair.pos_of_orig[ak];
        let pb = pair.pos_of_orig[bk];
        let xk = ctx.orig_branches[r].pivot.get(k);
        let w_ab = w_packed_get(&pair.w, pa, pb);
        let ratio = if bit == xk { -w_ab } else { ONE + w_ab };
        if ratio.norm() < SAMPLE_WOODBURY_MIN_RATIO {
            pair.invertible = false;
        } else {
            let m_cur = pair.m_cur;
            extract_packed_col(&pair.w, m_cur, pa, col_a);
            extract_packed_col(&pair.w, m_cur, pb, col_b);
            if bit == xk {
                let last = m_cur - 1;
                swap_compact_pos_packed(pair, m_cur, pa, last, col_a, col_b);
                let pb_now = pair.pos_of_orig[bk];
                let last2 = m_cur - 2;
                swap_compact_pos_packed(pair, m_cur - 1, pb_now, last2, col_a, col_b);
                pair.pos_of_orig[ak] = usize::MAX;
                pair.pos_of_orig[bk] = usize::MAX;
                pair.m_cur = m_cur - 2;

                if pair.m_cur >= 2 {
                    woodbury_rank2_packed(&mut pair.w, pair.m_cur, col_b, col_a, w_ab);
                }
            } else {
                woodbury_rank2_packed(&mut pair.w, m_cur, col_b, col_a, ONE + w_ab);
            }
            pair.ov = pair.ov * ratio * inv_prob;
        }
    } else {
        let d_pos = tmpl.meta.d_pos[k].unwrap();
        let ck = 2 * tmpl.meta.u + d_pos;
        let pc = pair.pos_of_orig[ck];
        let xr = ctx.orig_branches[r].pivot.get(k);
        let zero_r = bit == xr;
        fill_compact_d_vector(
            &ctx.orig_branches[r],
            &ctx.orig_branches[s],
            &tmpl.meta,
            pair,
            k,
            zero_r,
            v_vec,
        );
        let m_cur = pair.m_cur;
        let v_s = &v_vec[..m_cur];
        // Contiguous column-major skew-symmetric matvec wv = W * v.
        wv_vec[..m_cur].fill(ZERO);
        for j in 1..m_cur {
            let vj = v_s[j];
            let col = &pair.w[j * (j - 1) / 2..j * (j + 1) / 2];
            let mut sum_j = ZERO;
            for i in 0..j {
                let wij = col[i];
                wv_vec[i] += wij * vj;
                sum_j -= wij * v_s[i];
            }
            wv_vec[j] += sum_j;
        }
        let denom = ONE - wv_vec[pc];
        if denom.norm() < SAMPLE_WOODBURY_MIN_RATIO {
            pair.invertible = false;
        } else {
            extract_packed_col(&pair.w, m_cur, pc, col_a);
            woodbury_rank2_packed(&mut pair.w, m_cur, col_a, wv_vec, denom);
            pair.d_status[d_pos] = if zero_r { 1 } else { 2 };
            pair.ov = pair.ov * denom * inv_prob;
        }
    }
}

/// Sync exact overlaps for any pairs that fell back to lazy projected Gaussian branches.
fn sync_singular_pairs(
    ctx: &SampleContext<'_>,
    state: &mut SampleState,
    scratch: &mut SampleScratch,
) {
    if state.pairs.iter().all(|p| p.invertible) {
        return;
    }
    ensure_lazy_proj(ctx, state, scratch);
    let lp = state.lazy_proj.as_ref().unwrap();
    for (tmpl, pair) in ctx.templates.iter().zip(&mut state.pairs) {
        if !pair.invertible {
            let r = tmpl.r;
            let s = tmpl.s;
            if lp.alive[r] && lp.alive[s] {
                pair.ov = overlap_complex(&lp.branches[r], &lp.branches[s], &mut scratch.pf)
                    * (lp.scales[r] * lp.scales[s]);
            } else {
                pair.ov = ZERO;
            }
        }
    }
}

/// Advance `state` in-place sequentially (used inside shot-parallel workers).
fn advance_in_place(
    ctx: &SampleContext<'_>,
    state: &mut SampleState,
    bit: bool,
    prob_bit: f64,
    scratch: &mut SampleScratch,
) {
    let k = state.depth;
    let inv_prob = 1.0 / prob_bit.max(1e-300);
    scratch.ensure(ctx.n);

    state.prefix_bits.push(bit);
    state.prefix_probs.push(prob_bit);
    state.depth += 1;

    for (tmpl, pair) in ctx.templates.iter().zip(&mut state.pairs) {
        advance_one_pair(
            ctx,
            tmpl,
            pair,
            k,
            bit,
            inv_prob,
            &mut scratch.col_a,
            &mut scratch.col_b,
            &mut scratch.v_vec,
            &mut scratch.wv_vec,
        );
    }
    sync_singular_pairs(ctx, state, scratch);
}

/// Advance `state` in-place parallelizing across all `R(R+1)/2` pairs on Rayon cores.
/// Keeps total working-set memory `1x` (shared across cores) with zero heavy scratch allocs.
fn advance_in_place_par(
    ctx: &SampleContext<'_>,
    state: &mut SampleState,
    bit: bool,
    prob_bit: f64,
    main_scratch: &mut SampleScratch,
) {
    let k = state.depth;
    let inv_prob = 1.0 / prob_bit.max(1e-300);
    main_scratch.ensure(ctx.n);

    state.prefix_bits.push(bit);
    state.prefix_probs.push(prob_bit);
    state.depth += 1;

    #[cfg(feature = "parallel")]
    if state.pairs.len() >= 32 {
        let n_q = ctx.n;
        if 2 * n_q <= 256 {
            state
                .pairs
                .par_iter_mut()
                .zip(&ctx.templates)
                .for_each_init(
                    || ([ZERO; 256], [ZERO; 256], [ZERO; 256], [ZERO; 256]),
                    |(col_a, col_b, v_vec, wv_vec), (pair, tmpl)| {
                        advance_one_pair(
                            ctx, tmpl, pair, k, bit, inv_prob, col_a, col_b, v_vec, wv_vec,
                        );
                    },
                );
        } else {
            state
                .pairs
                .par_iter_mut()
                .zip(&ctx.templates)
                .for_each_init(
                    || PairAdvanceScratch::with_qubits(n_q),
                    |s, (pair, tmpl)| {
                        advance_one_pair(
                            ctx,
                            tmpl,
                            pair,
                            k,
                            bit,
                            inv_prob,
                            &mut s.col_a,
                            &mut s.col_b,
                            &mut s.v_vec,
                            &mut s.wv_vec,
                        );
                    },
                );
        }
        sync_singular_pairs(ctx, state, main_scratch);
        return;
    }

    for (tmpl, pair) in ctx.templates.iter().zip(&mut state.pairs) {
        advance_one_pair(
            ctx,
            tmpl,
            pair,
            k,
            bit,
            inv_prob,
            &mut main_scratch.col_a,
            &mut main_scratch.col_b,
            &mut main_scratch.v_vec,
            &mut main_scratch.wv_vec,
        );
    }
    sync_singular_pairs(ctx, state, main_scratch);
}

/// Bucket of shots sharing the same sampled prefix `bits[0..depth]`.
struct PrefixBucket {
    shots: Vec<(usize, ChaCha8Rng)>,
    state: SampleState,
}

/// Per-thread DFS stack workspace (reuses state buffers across shared prefix splits).
struct DfsWorkspace {
    scratch: SampleScratch,
    stack_states: Vec<SampleState>,
}

/// Zero-clone recursive DFS prefix-tree sampler. When `pair_parallel == true`,
/// each `advance_in_place` parallelizes across pairs on Rayon threads so the
/// entire machine shares one active `SampleState` with bounded DFS stack memory.
#[allow(clippy::too_many_arguments)]
fn sample_bucket_dfs(
    ctx: &SampleContext<'_>,
    state: &mut SampleState,
    mut shots: Vec<(usize, ChaCha8Rng)>,
    dfs_depth: usize,
    max_dfs_depth: usize,
    pair_parallel: bool,
    ws: &mut DfsWorkspace,
    out: &mut Vec<(usize, BitString)>,
) {
    if shots.is_empty() {
        return;
    }
    let n = ctx.n;

    // Single-shot fast path: walk straight down to n in-place with ZERO copies!
    if shots.len() == 1 {
        let (sid, mut rng) = shots.pop().unwrap();
        let mut bs = BitString::zeros(n);
        for (k, &b) in state.prefix_bits.iter().enumerate() {
            if b {
                bs.set(k, true);
            }
        }
        for k in state.depth..n {
            let p0 = prob_zero(ctx, state, &mut ws.scratch);
            let u: f64 = rng.random();
            let bit = u >= p0;
            if bit {
                bs.set(k, true);
            }
            if k + 1 < n {
                let pb = if bit { 1.0 - p0 } else { p0 };
                if pair_parallel {
                    advance_in_place_par(ctx, state, bit, pb, &mut ws.scratch);
                } else {
                    advance_in_place(ctx, state, bit, pb, &mut ws.scratch);
                }
            }
        }
        out.push((sid, bs));
        return;
    }

    // Multiple shots at depth < n: compute p0 ONCE for the entire bucket!
    let k = state.depth;
    if k >= n {
        let mut bs = BitString::zeros(n);
        for (idx, &b) in state.prefix_bits.iter().enumerate() {
            if b {
                bs.set(idx, true);
            }
        }
        for (sid, _) in shots {
            out.push((sid, bs.clone()));
        }
        return;
    }

    let p0 = prob_zero(ctx, state, &mut ws.scratch);
    let mut s0 = Vec::new();
    let mut s1 = Vec::new();
    for (sid, mut rng) in shots {
        let u: f64 = rng.random();
        if u < p0 {
            s0.push((sid, rng));
        } else {
            s1.push((sid, rng));
        }
    }

    if k + 1 == n {
        let mut bs0 = BitString::zeros(n);
        for (idx, &b) in state.prefix_bits.iter().enumerate() {
            if b {
                bs0.set(idx, true);
            }
        }
        let mut bs1 = bs0.clone();
        bs1.set(k, true);
        for (sid, _) in s0 {
            out.push((sid, bs0.clone()));
        }
        for (sid, _) in s1 {
            out.push((sid, bs1.clone()));
        }
        return;
    }

    if s0.is_empty() {
        if pair_parallel {
            advance_in_place_par(ctx, state, true, 1.0 - p0, &mut ws.scratch);
        } else {
            advance_in_place(ctx, state, true, 1.0 - p0, &mut ws.scratch);
        }
        sample_bucket_dfs(
            ctx,
            state,
            s1,
            dfs_depth,
            max_dfs_depth,
            pair_parallel,
            ws,
            out,
        );
        return;
    }
    if s1.is_empty() {
        if pair_parallel {
            advance_in_place_par(ctx, state, false, p0, &mut ws.scratch);
        } else {
            advance_in_place(ctx, state, false, p0, &mut ws.scratch);
        }
        sample_bucket_dfs(
            ctx,
            state,
            s0,
            dfs_depth,
            max_dfs_depth,
            pair_parallel,
            ws,
            out,
        );
        return;
    }

    // Both children non-empty!
    if dfs_depth < max_dfs_depth {
        // Save state into preallocated DFS stack slot `dfs_depth` (zero malloc after first visit!).
        if ws.stack_states.len() <= dfs_depth {
            ws.stack_states.push(state.clone());
        } else {
            ws.stack_states[dfs_depth].copy_from(state);
        }
        let (first_bit, first_prob, first_shots, second_bit, second_prob, second_shots) =
            if s0.len() <= s1.len() {
                (false, p0, s0, true, 1.0 - p0, s1)
            } else {
                (true, 1.0 - p0, s1, false, p0, s0)
            };

        if pair_parallel {
            advance_in_place_par(ctx, state, first_bit, first_prob, &mut ws.scratch);
        } else {
            advance_in_place(ctx, state, first_bit, first_prob, &mut ws.scratch);
        }
        sample_bucket_dfs(
            ctx,
            state,
            first_shots,
            dfs_depth + 1,
            max_dfs_depth,
            pair_parallel,
            ws,
            out,
        );

        // Restore saved state in-place (ZERO heap allocation!) for the second child.
        state.copy_from(&ws.stack_states[dfs_depth]);
        if pair_parallel {
            advance_in_place_par(ctx, state, second_bit, second_prob, &mut ws.scratch);
        } else {
            advance_in_place(ctx, state, second_bit, second_prob, &mut ws.scratch);
        }
        sample_bucket_dfs(
            ctx,
            state,
            second_shots,
            dfs_depth + 1,
            max_dfs_depth,
            pair_parallel,
            ws,
            out,
        );
    } else {
        // Depth cap reached: reuse one saved snapshot slot for all remaining shots.
        if ws.stack_states.len() <= dfs_depth {
            ws.stack_states.push(state.clone());
        } else {
            ws.stack_states[dfs_depth].copy_from(state);
        }
        for (bit, prob, group) in [(false, p0, s0), (true, 1.0 - p0, s1)] {
            for (sid, mut rng) in group {
                state.copy_from(&ws.stack_states[dfs_depth]);
                if pair_parallel {
                    advance_in_place_par(ctx, state, bit, prob, &mut ws.scratch);
                } else {
                    advance_in_place(ctx, state, bit, prob, &mut ws.scratch);
                }
                let mut bs = BitString::zeros(n);
                for (idx, &b) in state.prefix_bits.iter().enumerate() {
                    if b {
                        bs.set(idx, true);
                    }
                }
                for q in state.depth..n {
                    let pq0 = prob_zero(ctx, state, &mut ws.scratch);
                    let u: f64 = rng.random();
                    let b_q = u >= pq0;
                    if b_q {
                        bs.set(q, true);
                    }
                    if q + 1 < n {
                        let pb = if b_q { 1.0 - pq0 } else { pq0 };
                        if pair_parallel {
                            advance_in_place_par(ctx, state, b_q, pb, &mut ws.scratch);
                        } else {
                            advance_in_place(ctx, state, b_q, pb, &mut ws.scratch);
                        }
                    }
                }
                out.push((sid, bs));
            }
        }
    }
}

/// Exact `O(R^2 n^3)` `rayon`-parallel autoregressive bitstring sampler with
/// packed column-major upper-triangle Woodbury updates and adaptive prefix-tree batching,
/// reusing precomputed `W_{rs}` from `cache` when available.
pub fn sample_bitstrings_with_cache(
    branches: &[GaussianBranch],
    coeffs: &[Complex64],
    num_shots: usize,
    seed: u64,
    cache: Option<&GramCache>,
) -> Vec<BitString> {
    if num_shots == 0 || branches.is_empty() {
        return Vec::new();
    }
    let n = branches[0].n;
    if n == 0 {
        return vec![BitString::zeros(0); num_shots];
    }

    if branches.len() == 1 {
        return sample_single_branch(&branches[0], num_shots, seed);
    }

    let (ctx, mut init_state) = match cache {
        Some(c) if c.inv_valid && c.r_len == branches.len() => {
            build_sample_context_from_cache(branches, coeffs, c)
        }
        _ => build_initial_sample_context(branches, coeffs),
    };

    let shots_all: Vec<(usize, ChaCha8Rng)> = (0..num_shots)
        .map(|id| {
            (
                id,
                ChaCha8Rng::seed_from_u64(seed ^ (id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            )
        })
        .collect();

    // Actual packed upper-triangle footprint of ONE SampleState in bytes.
    let state_bytes = init_state.pairs.len() * packed_len(2 * n) * 16;

    // Large states (> 8 MB, e.g. n >= 48, R >= 16): run a single pair-parallel DFS tree!
    // Every Rayon core works on disjoint pairs of the SAME SampleState (1x L3 footprint instead
    // of T x DRAM thrashing!) while sharing top prefix qubits within a strict ~500 MB stack cap.
    if state_bytes > 8_000_000 && init_state.pairs.len() >= 32 {
        let max_dfs = if state_bytes > 200_000_000 {
            3 // R=64, n=64 (~270 MB packed): ~800 MB peak stack, 8x sharing on top 3 qubits
        } else if state_bytes > 40_000_000 {
            6 // R=32, n=64 (~69 MB packed): ~410 MB peak stack, full top-6 prefix sharing
        } else {
            8 // R=16, n=64 (~18 MB packed): ~140 MB peak stack, full top-8 prefix sharing
        };
        let mut ws = DfsWorkspace {
            scratch: SampleScratch::with_qubits(n),
            stack_states: Vec::with_capacity(max_dfs + 1),
        };
        let mut collected = Vec::with_capacity(num_shots);
        sample_bucket_dfs(
            &ctx,
            &mut init_state,
            shots_all,
            0,
            max_dfs,
            true,
            &mut ws,
            &mut collected,
        );
        let mut out = vec![BitString::zeros(n); num_shots];
        for (sid, bs) in collected {
            out[sid] = bs;
        }
        return out;
    }

    // Small/medium states (<= 8 MB): parallel BFS + shot-parallel per-worker DFS!
    let bfs_depth = n
        .min(4)
        .min((num_shots as f64).log2().floor().max(0.0) as usize);

    let mut buckets = vec![PrefixBucket {
        shots: shots_all,
        state: init_state,
    }];

    for _level in 0..bfs_depth {
        let expand_one =
            |scratch: &mut SampleScratch, mut bucket: PrefixBucket| -> Vec<PrefixBucket> {
                if bucket.shots.is_empty() {
                    return Vec::new();
                }
                let p0 = prob_zero(&ctx, &mut bucket.state, scratch);
                let mut s0 = Vec::new();
                let mut s1 = Vec::new();
                for (sid, mut rng) in bucket.shots {
                    let u: f64 = rng.random();
                    if u < p0 {
                        s0.push((sid, rng));
                    } else {
                        s1.push((sid, rng));
                    }
                }
                let mut res = Vec::with_capacity(2);
                if !s0.is_empty() && !s1.is_empty() {
                    let mut st0 = bucket.state.clone();
                    let mut st1 = bucket.state;
                    advance_in_place(&ctx, &mut st0, false, p0, scratch);
                    advance_in_place(&ctx, &mut st1, true, 1.0 - p0, scratch);
                    res.push(PrefixBucket {
                        shots: s0,
                        state: st0,
                    });
                    res.push(PrefixBucket {
                        shots: s1,
                        state: st1,
                    });
                } else if !s0.is_empty() {
                    let mut st0 = bucket.state;
                    advance_in_place(&ctx, &mut st0, false, p0, scratch);
                    res.push(PrefixBucket {
                        shots: s0,
                        state: st0,
                    });
                } else {
                    let mut st1 = bucket.state;
                    advance_in_place(&ctx, &mut st1, true, 1.0 - p0, scratch);
                    res.push(PrefixBucket {
                        shots: s1,
                        state: st1,
                    });
                }
                res
            };

        #[cfg(feature = "parallel")]
        let next_nested: Vec<Vec<PrefixBucket>> = if buckets.len() >= 2 {
            buckets
                .into_par_iter()
                .map_init(|| SampleScratch::with_qubits(n), expand_one)
                .collect()
        } else {
            let mut scratch = SampleScratch::with_qubits(n);
            buckets
                .into_iter()
                .map(|b| expand_one(&mut scratch, b))
                .collect()
        };
        #[cfg(not(feature = "parallel"))]
        let next_nested: Vec<Vec<PrefixBucket>> = {
            let mut scratch = SampleScratch::with_qubits(n);
            buckets
                .into_iter()
                .map(|b| expand_one(&mut scratch, b))
                .collect()
        };

        buckets = next_nested.into_iter().flatten().collect();
    }

    // Run each bucket via per-worker zero-clone DFS prefix tree in parallel!
    let run_bucket = |ws: &mut DfsWorkspace, mut bucket: PrefixBucket| -> Vec<(usize, BitString)> {
        let mut local_out = Vec::with_capacity(bucket.shots.len());
        sample_bucket_dfs(
            &ctx,
            &mut bucket.state,
            bucket.shots,
            0,
            MAX_DFS_SPLIT_DEPTH,
            false,
            ws,
            &mut local_out,
        );
        local_out
    };

    #[cfg(feature = "parallel")]
    let nested_results: Vec<Vec<(usize, BitString)>> = if buckets.len() >= 2 {
        buckets
            .into_par_iter()
            .map_init(
                || DfsWorkspace {
                    scratch: SampleScratch::with_qubits(n),
                    stack_states: Vec::with_capacity(MAX_DFS_SPLIT_DEPTH + 1),
                },
                run_bucket,
            )
            .collect()
    } else {
        let mut ws = DfsWorkspace {
            scratch: SampleScratch::with_qubits(n),
            stack_states: Vec::with_capacity(MAX_DFS_SPLIT_DEPTH + 1),
        };
        buckets
            .into_iter()
            .map(|b| run_bucket(&mut ws, b))
            .collect()
    };
    #[cfg(not(feature = "parallel"))]
    let nested_results: Vec<Vec<(usize, BitString)>> = {
        let mut ws = DfsWorkspace {
            scratch: SampleScratch::with_qubits(n),
            stack_states: Vec::with_capacity(MAX_DFS_SPLIT_DEPTH + 1),
        };
        buckets
            .into_iter()
            .map(|b| run_bucket(&mut ws, b))
            .collect()
    };

    let mut out = vec![BitString::zeros(n); num_shots];
    for chunk in nested_results {
        for (sid, bs) in chunk {
            out[sid] = bs;
        }
    }
    out
}

/// Fast exact `O(n^3)` per-shot autoregressive sampler for `R = 1` using only the
/// `2n x 2n` Majorana covariance Schur update.
fn sample_single_branch(branch: &GaussianBranch, num_shots: usize, seed: u64) -> Vec<BitString> {
    let n = branch.n;
    let m = 2 * n;

    let run_one = |sid: usize| -> BitString {
        let mut rng =
            ChaCha8Rng::seed_from_u64(seed ^ (sid as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut gamma = branch.gamma.clone();
        let mut bs = BitString::zeros(n);
        let mut buf0 = vec![0.0f64; m];
        let mut buf1 = vec![0.0f64; m];

        for k in 0..n {
            let i0 = 2 * k;
            let i1 = 2 * k + 1;
            let mk = gamma[i0 * m + i1].clamp(-1.0, 1.0);
            let p0 = (0.5 * (1.0 + mk)).clamp(0.0, 1.0);
            let u: f64 = rng.random();
            let bit = u >= p0;
            if bit {
                bs.set(k, true);
            }
            if k + 1 < n {
                let s = if bit { -1.0 } else { 1.0 };
                let denom = 1.0 + s * mk;
                if denom > 1e-14 {
                    let inv_d = s / denom;
                    let start = 2 * (k + 1);
                    buf0[start..m].copy_from_slice(&gamma[i0 * m + start..i0 * m + m]);
                    buf1[start..m].copy_from_slice(&gamma[i1 * m + start..i1 * m + m]);
                    for a in start..m {
                        let g_a_i0 = -buf0[a];
                        let g_a_i1 = -buf1[a];
                        let row_a = a * m;
                        for b in (a + 1)..m {
                            let g_b_i0 = -buf0[b];
                            let g_b_i1 = -buf1[b];
                            let val =
                                gamma[row_a + b] - inv_d * (g_a_i0 * g_b_i1 - g_a_i1 * g_b_i0);
                            gamma[row_a + b] = val;
                            gamma[b * m + a] = -val;
                        }
                    }
                }
            }
        }
        bs
    };

    #[cfg(feature = "parallel")]
    {
        if num_shots >= 16 {
            (0..num_shots).into_par_iter().map(run_one).collect()
        } else {
            (0..num_shots).map(run_one).collect()
        }
    }
    #[cfg(not(feature = "parallel"))]
    {
        (0..num_shots).map(run_one).collect()
    }
}
