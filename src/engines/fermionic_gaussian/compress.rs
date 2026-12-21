//! Bounded-condition adaptive quartic splitting (Splits A/B/C), incremental
//! rank-4 Woodbury Gram maintenance, residual-pivoted Cholesky / OMP branch
//! selection, `faer` Cholesky solve, and certified fidelity lower bound tracking.

use num_complex::Complex64;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::overlap::{
    OverlapMeta, inverse_only_for_known_overlap, overlap_and_inverse, overlap_complex,
};
use super::pfaffian::PfaffianScratch;
use super::ratios::{diag_2q_ratio_from_inv, woodbury_rank2_compact};
use super::state::{BranchScratch, GaussianBranch};

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
const ONE: Complex64 = Complex64::new(1.0, 0.0);
const OMP_PIVOT_EPS: f64 = 1e-12;
const WOODBURY_DENOM_MIN: f64 = 1e-6;
/// Exact Parlett-Reid Gram refresh & drift-check cadence (every `K_REF` compressions).
pub const K_REF: usize = 8;

/// Adaptive split choice for `exp(-i (theta/2) Z_p Z_q)` on a single branch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuarticSplitKind {
    /// `cos(theta/2) I - i sin(theta/2) Z_p Z_q` (both factors strictly unitary).
    SplitA,
    /// `|0><0|_p (x) Rz(+theta)_q + |1><1|_p (x) Rz(-theta)_q` (strictly orthogonal).
    SplitB,
    /// `Rz(+theta)_p (x) |0><0|_q + Rz(-theta)_p (x) |1><1|_q` (strictly orthogonal).
    SplitC,
}

/// Provenance of one child branch produced by splitting a parent on `(p, q)`.
#[derive(Debug, Clone, Copy)]
struct ChildProv {
    parent: usize,
    /// Diagonal 2x2 operator on qubit `p` applied to parent (before scalar coeff / norm).
    op_p: [Complex64; 2],
    /// Diagonal 2x2 operator on qubit `q` applied to parent (before scalar coeff / norm).
    op_q: [Complex64; 2],
    /// Normalization factor divided out of child (`sqrt(prob)` for Split B/C, `1.0` for Split A).
    norm_scale: f64,
    /// Whether this child came from Split A (`I` or `Z_p Z_q`) without pivot flips.
    is_split_a_zz: Option<bool>,
}

/// Cached parent-pair overlap inverse `W_{rs} = M_tilde_{rs}^{-1}` for incremental
/// 4x4 Pfaffian Matrix Determinant Lemma evaluation and rank-4 Woodbury updates.
#[derive(Debug, Clone)]
pub struct PairInv {
    pub meta: OverlapMeta,
    pub inv_w: Vec<Complex64>,
    pub ov: Complex64,
    pub invertible: bool,
}

/// Incremental Gram & inverse cache across gates.
/// `gram_valid` stays true across ALL unitary Gaussian layers (since `<phi_r|phi_s>`
/// is unitarily invariant!), while `inv_valid` tracks whether `W_{rs} = M_tilde_{rs}^{-1}`
/// is live for consecutive quartic `Rzz` batches.
#[derive(Debug, Clone, Default)]
pub struct GramCache {
    pub gram_valid: bool,
    pub inv_valid: bool,
    pub r_len: usize,
    pub gram: Vec<Complex64>,
    /// Upper triangle `(r, s)` with `r <= s`, indexed by `upper_idx(r, s, r_len)`.
    pub pairs: Vec<Option<PairInv>>,
    pub compressions_since_refresh: usize,
}

#[inline]
pub fn upper_idx(r: usize, s: usize, dim: usize) -> usize {
    debug_assert!(r <= s && s < dim);
    r * dim - (r * (r + 1)) / 2 + s
}

impl GramCache {
    /// Invalidate everything (used when branches change non-unitarily without updating `gram`).
    pub fn invalidate(&mut self) {
        self.gram_valid = false;
        self.inv_valid = false;
    }

    /// Invalidate only `W_{rs}` inverses while preserving unitary-invariant `G_{rs}`
    /// across Gaussian layers (`Diag1q`, `BitFlipX`, `TwoModeGaussian`).
    pub fn invalidate_inv(&mut self) {
        self.inv_valid = false;
    }

    /// Fast rebuild of `W_{rs}` ONLY (skipping all `2n x 2n` Pfaffians!) when
    /// unitary-invariant `G_{rs}` is already live (`self.gram_valid == true`).
    pub fn rebuild_inverses_keeping_gram(&mut self, branches: &[GaussianBranch]) {
        debug_assert!(self.gram_valid && self.r_len == branches.len());
        let r_len = branches.len();
        if r_len == 0 {
            self.inv_valid = true;
            return;
        }
        let max_m = 2 * branches[0].n;
        let num_pairs = r_len * (r_len + 1) / 2;
        let pair_coords: Vec<(usize, usize)> = (0..r_len)
            .flat_map(|r| (r..r_len).map(move |s| (r, s)))
            .collect();
        let gram_ref = &self.gram;

        let compute_inv = |scratch: &mut PfaffianScratch,
                           (r, s): (usize, usize)|
         -> (usize, usize, Option<PairInv>) {
            let ov = gram_ref[r * r_len + s];
            let mut inv_w = Vec::new();
            let pinv = match inverse_only_for_known_overlap(
                &branches[r],
                &branches[s],
                ov,
                scratch,
                &mut inv_w,
            ) {
                Some((meta, true)) => Some(PairInv {
                    meta,
                    inv_w,
                    ov,
                    invertible: true,
                }),
                _ => None,
            };
            (r, s, pinv)
        };

        #[cfg(feature = "parallel")]
        let results: Vec<_> = if num_pairs >= 16 {
            pair_coords
                .into_par_iter()
                .map_init(|| PfaffianScratch::with_capacity(max_m), compute_inv)
                .collect()
        } else {
            let mut scratch = PfaffianScratch::with_capacity(max_m);
            pair_coords
                .into_iter()
                .map(|p| compute_inv(&mut scratch, p))
                .collect()
        };
        #[cfg(not(feature = "parallel"))]
        let results: Vec<_> = {
            let mut scratch = PfaffianScratch::with_capacity(max_m);
            pair_coords
                .into_iter()
                .map(|p| compute_inv(&mut scratch, p))
                .collect()
        };

        self.pairs.clear();
        self.pairs.resize(num_pairs, None);
        for (r, s, pinv) in results {
            self.pairs[upper_idx(r, s, r_len)] = pinv;
        }
        self.inv_valid = true;
    }

    /// Build fresh exact `G_{rs}` and `W_{rs}` for all `r <= s` via Parlett-Reid / `faer`.
    pub fn rebuild_exact(&mut self, branches: &[GaussianBranch]) {
        let r_len = branches.len();
        if r_len == 0 {
            self.r_len = 0;
            self.gram.clear();
            self.pairs.clear();
            self.gram_valid = true;
            self.inv_valid = true;
            return;
        }
        let max_m = 2 * branches[0].n;
        let num_pairs = r_len * (r_len + 1) / 2;
        let pair_coords: Vec<(usize, usize)> = (0..r_len)
            .flat_map(|r| (r..r_len).map(move |s| (r, s)))
            .collect();

        let compute_pair = |scratch: &mut PfaffianScratch,
                            (r, s): (usize, usize)|
         -> (usize, usize, Complex64, Option<PairInv>) {
            let mut inv_w = Vec::new();
            match overlap_and_inverse(&branches[r], &branches[s], scratch, &mut inv_w) {
                Some((ov_log, meta, invertible)) => {
                    let ov = ov_log.to_complex();
                    let pinv = if invertible {
                        Some(PairInv {
                            meta,
                            inv_w,
                            ov,
                            invertible: true,
                        })
                    } else {
                        None
                    };
                    (r, s, ov, pinv)
                }
                None => (r, s, ZERO, None),
            }
        };

        #[cfg(feature = "parallel")]
        let results: Vec<_> = if num_pairs >= 16 {
            pair_coords
                .into_par_iter()
                .map_init(|| PfaffianScratch::with_capacity(max_m), compute_pair)
                .collect()
        } else {
            let mut scratch = PfaffianScratch::with_capacity(max_m);
            pair_coords
                .into_iter()
                .map(|p| compute_pair(&mut scratch, p))
                .collect()
        };
        #[cfg(not(feature = "parallel"))]
        let results: Vec<_> = {
            let mut scratch = PfaffianScratch::with_capacity(max_m);
            pair_coords
                .into_iter()
                .map(|p| compute_pair(&mut scratch, p))
                .collect()
        };

        self.r_len = r_len;
        self.gram.resize(r_len * r_len, ZERO);
        self.pairs.clear();
        self.pairs.resize(num_pairs, None);

        for (r, s, ov, pinv) in results {
            self.gram[r * r_len + s] = ov;
            self.gram[s * r_len + r] = ov.conj();
            self.pairs[upper_idx(r, s, r_len)] = pinv;
        }
        self.gram_valid = true;
        self.inv_valid = true;
    }
}

/// Online self-certifying diagnostics updated on every compression step.
#[derive(Debug, Clone)]
pub struct CompressionStats {
    pub eps_step: f64,
    pub theta_step: f64,
    pub kappa_gram: f64,
    pub kappa_cancel: f64,
    pub refresh_drift: Option<f64>,
}

/// Choose the split on branch `r` with minimum minor weight and operator norm `<= 1`.
#[inline]
pub fn select_quartic_split(
    branch: &GaussianBranch,
    p: usize,
    q: usize,
    theta: f64,
) -> QuarticSplitKind {
    let half = 0.5 * theta;
    let s2 = half.sin().powi(2);
    let c2 = half.cos().powi(2);
    let w_a = s2.min(c2);
    let w_b = 0.5 * (1.0 - branch.magnetization(p).abs()).max(0.0);
    let w_c = 0.5 * (1.0 - branch.magnetization(q).abs()).max(0.0);

    if w_a < w_b && w_a < w_c {
        QuarticSplitKind::SplitA
    } else if w_b <= w_c {
        QuarticSplitKind::SplitB
    } else {
        QuarticSplitKind::SplitC
    }
}

/// Apply `exp(-i (theta/2) Z_p Z_q)` to all branches with bounded-condition
/// adaptive Splits A/B/C and deferred-doubling compression when rank exceeds `r_max`.
/// Accumulates adaptive split counts into `split_counts_acc` on every quartic step
/// (including uncompressed deferred-doubling steps).
#[allow(clippy::too_many_arguments)]
pub fn apply_quartic_rzz(
    branches: &mut Vec<GaussianBranch>,
    coeffs: &mut Vec<Complex64>,
    p: usize,
    q: usize,
    theta: f64,
    r_max: usize,
    cache: &mut GramCache,
    next_is_quartic: bool,
    scratch: &mut BranchScratch,
    split_counts_acc: &mut [usize; 3],
) -> Option<CompressionStats> {
    let r_parent = branches.len();
    if r_parent == 0 {
        return None;
    }

    let half = 0.5 * theta;
    let cos_h = Complex64::new(half.cos(), 0.0);
    let neg_i_sin_h = Complex64::new(0.0, -half.sin());
    let e_neg = Complex64::from_polar(1.0, -half);
    let e_pos = Complex64::from_polar(1.0, half);

    // Ensure parent `W_{rs}` inverses are live before compression so ALL `(2R)(2R+1)/2`
    // child overlaps evaluate in ~10 flops via the 4x4 Pfaffian Matrix Determinant Lemma!
    // When unitary-invariant `G_{rs}` survived a Gaussian layer, `rebuild_inverses_keeping_gram`
    // computes ONLY `n x n` faer AVX2 inverses with ZERO `2n x 2n` Pfaffians!
    let will_likely_compress = 2 * r_parent > r_max;
    if will_likely_compress && !cache.inv_valid {
        if cache.gram_valid && cache.r_len == r_parent {
            cache.rebuild_inverses_keeping_gram(branches);
        } else {
            cache.rebuild_exact(branches);
        }
    }

    let mut children: Vec<GaussianBranch> = Vec::with_capacity(2 * r_parent);
    let mut child_coeffs: Vec<Complex64> = Vec::with_capacity(2 * r_parent);
    let mut provs: Vec<ChildProv> = Vec::with_capacity(2 * r_parent);
    let mut split_counts = [0usize; 3];

    for r in 0..r_parent {
        let c_r = coeffs[r];
        if c_r.norm_sqr() < 1e-32 {
            continue;
        }
        let kind = select_quartic_split(&branches[r], p, q, theta);
        match kind {
            QuarticSplitKind::SplitA => {
                split_counts[0] += 1;
                if cos_h.norm_sqr() > 1e-28 {
                    children.push(branches[r].clone());
                    child_coeffs.push(c_r * cos_h);
                    provs.push(ChildProv {
                        parent: r,
                        op_p: [ONE, ONE],
                        op_q: [ONE, ONE],
                        norm_scale: 1.0,
                        is_split_a_zz: Some(false),
                    });
                }
                if neg_i_sin_h.norm_sqr() > 1e-28 {
                    let mut b1 = branches[r].clone();
                    b1.apply_z(p);
                    b1.apply_z(q);
                    children.push(b1);
                    child_coeffs.push(c_r * neg_i_sin_h);
                    provs.push(ChildProv {
                        parent: r,
                        op_p: [ONE, -ONE],
                        op_q: [ONE, -ONE],
                        norm_scale: 1.0,
                        is_split_a_zz: Some(true),
                    });
                }
            }
            QuarticSplitKind::SplitB => {
                split_counts[1] += 1;
                // Branch 0: |0><0|_p (x) Rz(+theta)_q
                let mut b0 = branches[r].clone();
                if let Some(p0) = b0.apply_projector_1q(p, false, scratch) {
                    b0.apply_rz(q, theta);
                    let s0 = p0.sqrt();
                    children.push(b0);
                    child_coeffs.push(c_r * s0);
                    provs.push(ChildProv {
                        parent: r,
                        op_p: [ONE, ZERO],
                        op_q: [e_neg, e_pos],
                        norm_scale: s0,
                        is_split_a_zz: None,
                    });
                }
                // Branch 1: |1><1|_p (x) Rz(-theta)_q
                let mut b1 = branches[r].clone();
                if let Some(p1) = b1.apply_projector_1q(p, true, scratch) {
                    b1.apply_rz(q, -theta);
                    let s1 = p1.sqrt();
                    children.push(b1);
                    child_coeffs.push(c_r * s1);
                    provs.push(ChildProv {
                        parent: r,
                        op_p: [ZERO, ONE],
                        op_q: [e_pos, e_neg],
                        norm_scale: s1,
                        is_split_a_zz: None,
                    });
                }
            }
            QuarticSplitKind::SplitC => {
                split_counts[2] += 1;
                // Branch 0: Rz(+theta)_p (x) |0><0|_q
                let mut b0 = branches[r].clone();
                if let Some(p0) = b0.apply_projector_1q(q, false, scratch) {
                    b0.apply_rz(p, theta);
                    let s0 = p0.sqrt();
                    children.push(b0);
                    child_coeffs.push(c_r * s0);
                    provs.push(ChildProv {
                        parent: r,
                        op_p: [e_neg, e_pos],
                        op_q: [ONE, ZERO],
                        norm_scale: s0,
                        is_split_a_zz: None,
                    });
                }
                // Branch 1: Rz(-theta)_p (x) |1><1|_q
                let mut b1 = branches[r].clone();
                if let Some(p1) = b1.apply_projector_1q(q, true, scratch) {
                    b1.apply_rz(p, -theta);
                    let s1 = p1.sqrt();
                    children.push(b1);
                    child_coeffs.push(c_r * s1);
                    provs.push(ChildProv {
                        parent: r,
                        op_p: [e_pos, e_neg],
                        op_q: [ZERO, ONE],
                        norm_scale: s1,
                        is_split_a_zz: None,
                    });
                }
            }
        }
    }

    for k in 0..3 {
        split_counts_acc[k] += split_counts[k];
    }

    let m_children = children.len();
    // Deferred doubling: do not compress while rank <= r_max!
    if m_children <= r_max {
        if next_is_quartic && cache.inv_valid {
            update_cache_after_selection(
                branches,
                &children,
                &provs,
                &(0..m_children).collect::<Vec<_>>(),
                p,
                q,
                cache,
                false,
            );
        } else {
            cache.invalidate();
        }
        *branches = children;
        *coeffs = child_coeffs;
        return None;
    }

    // Build M x M child Gram matrix:
    // - If parent `W_{rs}` is live (`cache.inv_valid`): evaluate ALL child pairs via exact
    //   4x4 Pfaffian Matrix Determinant Lemma, verifying drift vs exact Parlett-Reid every K_REF steps.
    // - Else if unitary-invariant `G_{rs}` is live (`cache.gram_valid`): copy identical/orthogonal
    //   pairs in O(1) and compute only the new cross pairs via upper-only (1/6) m^3 Parlett-Reid.
    // - Else: exact Parlett-Reid on all child pairs.
    let do_refresh = cache.compressions_since_refresh + 1 >= K_REF;
    let gram_inc = if cache.inv_valid {
        build_child_gram_incremental(branches, &children, &provs, p, q, cache)
    } else {
        build_gram_exact(&children)
    };

    let (gram, refresh_drift) = if do_refresh && cache.inv_valid {
        let gram_exact = build_gram_exact(&children);
        let mut max_drift = 0.0f64;
        for i in 0..m_children {
            for j in i..m_children {
                let d = (gram_inc[i * m_children + j] - gram_exact[i * m_children + j]).norm();
                if d > max_drift {
                    max_drift = d;
                }
            }
        }
        (gram_exact, Some(max_drift))
    } else {
        (gram_inc, None)
    };

    // Compress M -> |S| <= r_max via OMP + faer Cholesky solve.
    let comp = compress_gram(&gram, &child_coeffs, r_max);

    let kept_branches: Vec<GaussianBranch> = comp
        .selected
        .iter()
        .map(|&idx| children[idx].clone())
        .collect();
    let kept_coeffs = comp.new_coeffs;

    if next_is_quartic {
        if do_refresh || !cache.inv_valid {
            cache.rebuild_exact(&kept_branches);
            cache.compressions_since_refresh = 0;
        } else {
            update_cache_after_selection(
                branches,
                &children,
                &provs,
                &comp.selected,
                p,
                q,
                cache,
                true,
            );
            cache.compressions_since_refresh += 1;
        }
    } else {
        // Store the exact kept sub-Gram G_{SS} so it survives subsequent unitary Gaussian layers!
        let r_kept = comp.selected.len();
        cache.r_len = r_kept;
        cache.gram.resize(r_kept * r_kept, ZERO);
        for (a, &ua) in comp.selected.iter().enumerate() {
            for (b, &ub) in comp.selected.iter().enumerate() {
                cache.gram[a * r_kept + b] = gram[ua * m_children + ub];
            }
        }
        cache.gram_valid = true;
        cache.inv_valid = false;
        if do_refresh {
            cache.compressions_since_refresh = 0;
        } else {
            cache.compressions_since_refresh += 1;
        }
    }

    *branches = kept_branches;
    *coeffs = kept_coeffs;

    Some(CompressionStats {
        eps_step: comp.eps_step,
        theta_step: comp.theta_step,
        kappa_gram: comp.kappa_gram,
        kappa_cancel: comp.kappa_cancel,
        refresh_drift,
    })
}

/// Evaluate the full `M x M` child Gram matrix via the 4x4 Pfaffian Matrix
/// Determinant Lemma on cached parent `W_{rs}`, falling back to exact
/// Parlett-Reid only for singular parent pairs.
fn build_child_gram_incremental(
    parents: &[GaussianBranch],
    children: &[GaussianBranch],
    provs: &[ChildProv],
    p: usize,
    q: usize,
    cache: &GramCache,
) -> Vec<Complex64> {
    let m = children.len();
    let max_m = if m > 0 { 2 * children[0].n } else { 0 };
    let r_len = cache.r_len;
    let pair_coords: Vec<(usize, usize)> =
        (0..m).flat_map(|u| (u..m).map(move |v| (u, v))).collect();

    let eval_pair =
        |scratch: &mut PfaffianScratch, (u, v): (usize, usize)| -> (usize, usize, Complex64) {
            if u == v {
                return (u, v, ONE);
            }
            let pu = &provs[u];
            let pv = &provs[v];

            let dp = [
                pu.op_p[0].conj() * pv.op_p[0],
                pu.op_p[1].conj() * pv.op_p[1],
            ];
            let dq = [
                pu.op_q[0].conj() * pv.op_q[0],
                pu.op_q[1].conj() * pv.op_q[1],
            ];

            if (dp[0] == ZERO && dp[1] == ZERO) || (dq[0] == ZERO && dq[1] == ZERO) {
                return (u, v, ZERO);
            }

            let inv_norm = 1.0 / (pu.norm_scale * pv.norm_scale);
            let rp = pu.parent;
            let sp = pv.parent;

            if (dp[0] - ONE).norm_sqr() < 1e-28
                && (dp[1] - ONE).norm_sqr() < 1e-28
                && (dq[0] - ONE).norm_sqr() < 1e-28
                && (dq[1] - ONE).norm_sqr() < 1e-28
            {
                let ov = cache.gram[rp * r_len + sp];
                return (u, v, ov * inv_norm);
            }

            let (lo, hi, swapped) = if rp <= sp {
                (rp, sp, false)
            } else {
                (sp, rp, true)
            };
            if let Some(pinv) = &cache.pairs[upper_idx(lo, hi, r_len)]
                && pinv.invertible
            {
                let (dp_use, dq_use) = if swapped {
                    ([dp[0].conj(), dp[1].conj()], [dq[0].conj(), dq[1].conj()])
                } else {
                    (dp, dq)
                };
                let ratio = diag_2q_ratio_from_inv(
                    &parents[lo],
                    &parents[hi],
                    &pinv.meta,
                    &pinv.inv_w,
                    p,
                    dp_use,
                    q,
                    dq_use,
                    scratch,
                );
                let val = pinv.ov * ratio * inv_norm;
                return (u, v, if swapped { val.conj() } else { val });
            }

            (u, v, overlap_complex(&children[u], &children[v], scratch))
        };

    #[cfg(feature = "parallel")]
    let entries: Vec<_> = if pair_coords.len() >= 32 {
        pair_coords
            .into_par_iter()
            .map_init(|| PfaffianScratch::with_capacity(max_m), eval_pair)
            .collect()
    } else {
        let mut scratch = PfaffianScratch::with_capacity(max_m);
        pair_coords
            .into_iter()
            .map(|pair| eval_pair(&mut scratch, pair))
            .collect()
    };
    #[cfg(not(feature = "parallel"))]
    let entries: Vec<_> = {
        let mut scratch = PfaffianScratch::with_capacity(max_m);
        pair_coords
            .into_iter()
            .map(|pair| eval_pair(&mut scratch, pair))
            .collect()
    };

    let mut gram = vec![ZERO; m * m];
    for (u, v, val) in entries {
        gram[u * m + v] = val;
        gram[v * m + u] = val.conj();
    }
    gram
}

/// Exact `M x M` Gram matrix computed directly via Parlett-Reid.
pub fn build_gram_exact(branches: &[GaussianBranch]) -> Vec<Complex64> {
    let m = branches.len();
    let max_m = if m > 0 { 2 * branches[0].n } else { 0 };
    let pair_coords: Vec<(usize, usize)> =
        (0..m).flat_map(|u| (u..m).map(move |v| (u, v))).collect();

    let eval_pair =
        |scratch: &mut PfaffianScratch, (u, v): (usize, usize)| -> (usize, usize, Complex64) {
            (u, v, overlap_complex(&branches[u], &branches[v], scratch))
        };

    #[cfg(feature = "parallel")]
    let entries: Vec<_> = if pair_coords.len() >= 16 {
        pair_coords
            .into_par_iter()
            .map_init(|| PfaffianScratch::with_capacity(max_m), eval_pair)
            .collect()
    } else {
        let mut scratch = PfaffianScratch::with_capacity(max_m);
        pair_coords
            .into_iter()
            .map(|pair| eval_pair(&mut scratch, pair))
            .collect()
    };
    #[cfg(not(feature = "parallel"))]
    let entries: Vec<_> = {
        let mut scratch = PfaffianScratch::with_capacity(max_m);
        pair_coords
            .into_iter()
            .map(|pair| eval_pair(&mut scratch, pair))
            .collect()
    };

    let mut gram = vec![ZERO; m * m];
    for (u, v, val) in entries {
        gram[u * m + v] = val;
        gram[v * m + u] = val.conj();
    }
    gram
}

/// Apply rank-4 Woodbury / diagonal-sign updates on kept pairs `(u, v)` from
/// parent `GramCache` so consecutive quartic gates stay `O(R^2 n^2)`.
#[allow(clippy::too_many_arguments)]
fn update_cache_after_selection(
    parents: &[GaussianBranch],
    children: &[GaussianBranch],
    provs: &[ChildProv],
    selected: &[usize],
    p: usize,
    q: usize,
    cache: &mut GramCache,
    _use_woodbury: bool,
) {
    let r_new = selected.len();
    let r_old = cache.r_len;
    let max_m = if r_new > 0 {
        2 * children[selected[0]].n
    } else {
        0
    };
    let num_pairs = r_new * (r_new + 1) / 2;
    let pair_coords: Vec<(usize, usize)> = (0..r_new)
        .flat_map(|a| (a..r_new).map(move |b| (a, b)))
        .collect();

    let update_pair = |scratch: &mut PfaffianScratch,
                       (a, b): (usize, usize)|
     -> (usize, usize, Complex64, Option<PairInv>) {
        let u = selected[a];
        let v = selected[b];
        let pu = &provs[u];
        let pv = &provs[v];

        // Because `selected` is sorted ascending, `pu.parent <= pv.parent` holds for 100% of pairs!
        if let (Some(zz_u), Some(zz_v)) = (pu.is_split_a_zz, pv.is_split_a_zz) {
            let rp = pu.parent;
            let sp = pv.parent;
            if rp <= sp
                && let Some(parent_inv) = &cache.pairs[upper_idx(rp, sp, r_old)]
                && parent_inv.invertible
                && let Some(updated) = woodbury_update_split_a_pair(
                    &parents[rp],
                    &parents[sp],
                    &children[u],
                    &children[v],
                    parent_inv,
                    p,
                    q,
                    zz_u,
                    zz_v,
                    scratch,
                )
            {
                let ov = updated.ov;
                return (a, b, ov, Some(updated));
            }
        }

        let mut inv_w = Vec::new();
        match overlap_and_inverse(&children[u], &children[v], scratch, &mut inv_w) {
            Some((ov_log, meta, invertible)) => {
                let ov = ov_log.to_complex();
                let pinv = if invertible {
                    Some(PairInv {
                        meta,
                        inv_w,
                        ov,
                        invertible: true,
                    })
                } else {
                    None
                };
                (a, b, ov, pinv)
            }
            None => (a, b, ZERO, None),
        }
    };

    #[cfg(feature = "parallel")]
    let results: Vec<_> = if num_pairs >= 16 {
        pair_coords
            .into_par_iter()
            .map_init(|| PfaffianScratch::with_capacity(max_m), update_pair)
            .collect()
    } else {
        let mut scratch = PfaffianScratch::with_capacity(max_m);
        pair_coords
            .into_iter()
            .map(|pair| update_pair(&mut scratch, pair))
            .collect()
    };
    #[cfg(not(feature = "parallel"))]
    let results: Vec<_> = {
        let mut scratch = PfaffianScratch::with_capacity(max_m);
        pair_coords
            .into_iter()
            .map(|pair| update_pair(&mut scratch, pair))
            .collect()
    };

    let mut new_gram = vec![ZERO; r_new * r_new];
    let mut new_pairs = vec![None; num_pairs];
    for (a, b, ov, pinv) in results {
        new_gram[a * r_new + b] = ov;
        new_gram[b * r_new + a] = ov.conj();
        new_pairs[upper_idx(a, b, r_new)] = pinv;
    }

    cache.r_len = r_new;
    cache.gram = new_gram;
    cache.pairs = new_pairs;
    cache.gram_valid = true;
    cache.inv_valid = true;
}

/// Exact `O(m)` / `O(m^2)` rank-4 Woodbury update of `W_{rs}` when child `u` is
/// `(I or Z_p Z_q) |phi_r>` and child `v` is `(I or Z_p Z_q) |phi_s>` (`r <= s`).
#[allow(clippy::too_many_arguments)]
fn woodbury_update_split_a_pair(
    parent_r: &GaussianBranch,
    parent_s: &GaussianBranch,
    child_u: &GaussianBranch,
    child_v: &GaussianBranch,
    parent_inv: &PairInv,
    p: usize,
    q: usize,
    zz_u: bool,
    zz_v: bool,
    scratch: &mut PfaffianScratch,
) -> Option<PairInv> {
    let mut meta = parent_inv.meta.clone();
    let m = meta.m;
    let alpha_u =
        super::pfaffian::LogComplex::from_log_polar(child_u.log_abs_alpha, child_u.phase_alpha)
            .conj();
    let alpha_v =
        super::pfaffian::LogComplex::from_log_polar(child_v.log_abs_alpha, child_v.phase_alpha);
    meta.alpha_prod = alpha_u.mul(alpha_v);

    if !zz_u && !zz_v {
        return Some(PairInv {
            meta,
            inv_w: parent_inv.inv_w.clone(),
            ov: parent_inv.ov,
            invertible: true,
        });
    }

    let mut w = parent_inv.inv_w.clone();

    if zz_u && zz_v {
        let mut flip_idx = [usize::MAX; 4];
        let mut nf = 0usize;
        for &mode in &[p, q] {
            if let Some((ak, bk)) = meta.u_pair(mode) {
                flip_idx[nf] = ak;
                nf += 1;
                flip_idx[nf] = bk;
                nf += 1;
            } else if let Some(ck) = meta.d_index(mode) {
                flip_idx[nf] = ck;
                nf += 1;
            }
        }
        for &idx in &flip_idx[..nf] {
            for col in 0..m {
                w[idx * m + col] = -w[idx * m + col];
            }
            for row in 0..m {
                w[row * m + idx] = -w[row * m + idx];
            }
        }
        return Some(PairInv {
            meta,
            inv_w: w,
            ov: parent_inv.ov,
            invertible: true,
        });
    }

    scratch.ensure_size(m);
    let ratio = diag_2q_ratio_from_inv(
        parent_r,
        parent_s,
        &parent_inv.meta,
        &parent_inv.inv_w,
        p,
        [ONE, -ONE],
        q,
        [ONE, -ONE],
        scratch,
    );
    let new_ov = parent_inv.ov * ratio;
    if ratio.norm() < WOODBURY_DENOM_MIN {
        return None;
    }

    let n = meta.n;
    let u = meta.u;

    for &mode in &[p, q] {
        if let Some((ak, bk)) = meta.u_pair(mode) {
            let flip_i = if zz_u { ak } else { bk };
            for col in 0..m {
                w[flip_i * m + col] = -w[flip_i * m + col];
            }
            for row in 0..m {
                w[row * m + flip_i] = -w[row * m + flip_i];
            }
            let denom = w[ak * m + bk] - Complex64::new(0.5, 0.0);
            if denom.norm() < WOODBURY_DENOM_MIN {
                return None;
            }
            for i in 0..m {
                scratch.tmp_col0[i] = w[i * m + ak];
                scratch.tmp_col1[i] = w[i * m + bk];
            }
            woodbury_rank2_compact(&mut w, m, m, &scratch.tmp_col1, &scratch.tmp_col0, denom);
        }
    }

    for &mode in &[p, q] {
        if let Some(ck) = meta.d_index(mode) {
            scratch.v_buf[..m].fill(ZERO);
            let other = if mode == p { q } else { p };
            if zz_u {
                let row_r = mode * n;
                for (a, &qa) in meta.u_modes.iter().enumerate() {
                    let step1_sign = if qa == other { -1.0 } else { 1.0 };
                    let cur_r_entry = step1_sign * (-parent_r.z[row_r + qa].conj());
                    scratch.v_buf[a] = -2.0 * cur_r_entry;
                }
                for (j, &qj) in meta.d_modes.iter().enumerate() {
                    if qj != mode && qj != other {
                        let cur_r_entry = -parent_r.z[row_r + qj].conj();
                        scratch.v_buf[2 * u + j] = -2.0 * cur_r_entry;
                    }
                }
            } else {
                let row_s = mode * n;
                for (a, &qa) in meta.u_modes.iter().enumerate() {
                    let step1_sign = if qa == other { -1.0 } else { 1.0 };
                    let cur_s_entry = step1_sign * parent_s.z[row_s + qa];
                    scratch.v_buf[u + a] = -2.0 * cur_s_entry;
                }
                for (j, &qj) in meta.d_modes.iter().enumerate() {
                    if qj != mode && qj != other {
                        let cur_s_entry = parent_s.z[row_s + qj];
                        scratch.v_buf[2 * u + j] = -2.0 * cur_s_entry;
                    }
                }
            }

            for i in 0..m {
                scratch.tmp_col0[i] = w[i * m + ck];
                let row_i = &w[i * m..i * m + m];
                let mut sum = ZERO;
                for (&w_ik, &v_k) in row_i.iter().zip(&scratch.v_buf[..m]) {
                    sum += w_ik * v_k;
                }
                scratch.wv_buf[i] = sum;
            }
            let denom = ONE - scratch.wv_buf[ck];
            if denom.norm() < WOODBURY_DENOM_MIN {
                return None;
            }
            woodbury_rank2_compact(&mut w, m, m, &scratch.tmp_col0, &scratch.wv_buf, denom);
        }
    }

    Some(PairInv {
        meta,
        inv_w: w,
        ov: new_ov,
        invertible: true,
    })
}

struct CompressResult {
    selected: Vec<usize>,
    new_coeffs: Vec<Complex64>,
    eps_step: f64,
    theta_step: f64,
    kappa_gram: f64,
    kappa_cancel: f64,
}

/// Residual-pivoted Cholesky / Orthogonal Matching Pursuit (OMP) branch selection,
/// `faer` Cholesky solve `(G_{SS} + lambda_tik I) c_tilde = b_S`, and exact
/// unit-vector Hilbert-space step error `eps_step`.
fn compress_gram(gram: &[Complex64], coeffs: &[Complex64], r_max: usize) -> CompressResult {
    let m = coeffs.len();
    // b = G c, norm_sq = Re(c^dag b).
    let mut b = vec![ZERO; m];
    let mut psi_norm_sq = 0.0f64;
    for r in 0..m {
        let mut sum = ZERO;
        let row = &gram[r * m..r * m + m];
        for s in 0..m {
            sum += row[s] * coeffs[s];
        }
        b[r] = sum;
        psi_norm_sq += (coeffs[r].conj() * sum).re;
    }
    let psi_norm = psi_norm_sq.max(0.0).sqrt();
    if psi_norm <= 1e-30 {
        return CompressResult {
            selected: vec![0],
            new_coeffs: vec![ZERO],
            eps_step: std::f64::consts::SQRT_2,
            theta_step: std::f64::consts::FRAC_PI_2,
            kappa_gram: 1.0,
            kappa_cancel: 1.0,
        };
    }

    // Normalize input state to unit norm for rigorous unit-vector triangle inequality.
    let inv_psi = 1.0 / psi_norm;
    let c_unit: Vec<Complex64> = coeffs.iter().map(|&x| x * inv_psi).collect();
    let b_unit: Vec<Complex64> = b.iter().map(|&x| x * inv_psi).collect();

    // OMP / residual-pivoted Cholesky selection.
    let k_cap = r_max.min(m);
    let mut selected: Vec<usize> = Vec::with_capacity(k_cap);
    let mut chosen = vec![false; m];
    let mut diag: Vec<f64> = (0..m).map(|r| gram[r * m + r].re.max(0.0)).collect();
    let mut res_ip = b_unit.clone();
    // proj[r * k_cap + t] = <q_t | phi_r>
    let mut proj = vec![ZERO; m * k_cap];
    let mut rem_err_sq = 1.0f64;

    for step in 0..k_cap {
        let mut best_r = None;
        let mut best_gain = -1.0f64;
        for r in 0..m {
            if chosen[r] || diag[r] <= OMP_PIVOT_EPS {
                continue;
            }
            let gain = res_ip[r].norm_sqr() / diag[r];
            if gain > best_gain {
                best_gain = gain;
                best_r = Some(r);
            }
        }
        let Some(r_star) = best_r else {
            break;
        };
        if step > 0 && best_gain <= 1e-28 {
            break;
        }
        chosen[r_star] = true;
        selected.push(r_star);

        let inv_sqrt_d = 1.0 / diag[r_star].sqrt();
        let alpha_k = res_ip[r_star] * inv_sqrt_d;

        // Orthonormalize against previous q_0..q_{step-1}.
        let row_star = &gram[r_star * m..r_star * m + m];
        for r in 0..m {
            let mut ip = row_star[r];
            let p_star = &proj[r_star * k_cap..r_star * k_cap + step];
            let p_r = &proj[r * k_cap..r * k_cap + step];
            for t in 0..step {
                ip -= p_star[t].conj() * p_r[t];
            }
            let p_rk = ip * inv_sqrt_d;
            proj[r * k_cap + step] = p_rk;
            diag[r] = (diag[r] - p_rk.norm_sqr()).max(0.0);
            res_ip[r] -= p_rk.conj() * alpha_k;
        }
        rem_err_sq = (rem_err_sq - alpha_k.norm_sqr()).max(0.0);
        if rem_err_sq <= 1e-28 {
            break;
        }
    }

    if selected.is_empty() {
        selected.push(0);
    }
    // Sort selected indices ascending so kept child pairs (a <= b) ALWAYS satisfy
    // parent(selected[a]) <= parent(selected[b]), achieving 100% Woodbury cache hit rate!
    selected.sort_unstable();

    let k = selected.len();
    let mut g_ss = vec![ZERO; k * k];
    let mut b_s = vec![ZERO; k];
    for (i, &ri) in selected.iter().enumerate() {
        b_s[i] = b_unit[ri];
        for (j, &rj) in selected.iter().enumerate() {
            g_ss[i * k + j] = gram[ri * m + rj];
        }
    }
    // Enforce exact Hermiticity on g_ss.
    for i in 0..k {
        g_ss[i * k + i] = Complex64::new(g_ss[i * k + i].re, 0.0);
        for j in (i + 1)..k {
            let avg = 0.5 * (g_ss[i * k + j] + g_ss[j * k + i].conj());
            g_ss[i * k + j] = avg;
            g_ss[j * k + i] = avg.conj();
        }
    }

    let kappa_gram = hermitian_condition_number(&g_ss, k);

    // Solve (G_{SS} + lambda_tik I) c_tilde = b_S via Cholesky (escalate lambda_tik only if needed).
    let mut c_tilde = vec![ZERO; k];
    let mut solved = false;
    for &tik in &[0.0, 1e-14, 1e-12, 1e-10, 1e-8] {
        if let Some(sol) = solve_hermitian_cholesky(&g_ss, &b_s, k, tik) {
            c_tilde = sol;
            solved = true;
            break;
        }
    }
    if !solved {
        // Fallback: single best branch.
        selected.truncate(1);
        c_tilde = vec![ONE];
    }

    let k_final = selected.len();
    // Compute norm of |psi_tilde> = sqrt(Re(c_tilde^dag G_{SS} c_tilde)).
    let mut tilde_norm_sq = 0.0f64;
    for i in 0..k_final {
        let mut s = ZERO;
        for j in 0..k_final {
            s += g_ss[i * k + j] * c_tilde[j];
        }
        tilde_norm_sq += (c_tilde[i].conj() * s).re;
    }

    if tilde_norm_sq <= 1e-28 || !tilde_norm_sq.is_finite() {
        return CompressResult {
            selected: vec![selected[0]],
            new_coeffs: vec![ONE],
            eps_step: std::f64::consts::SQRT_2,
            theta_step: std::f64::consts::FRAC_PI_2,
            kappa_gram,
            kappa_cancel: 1.0,
        };
    }

    // Unit-normalize c_tilde so ||psi_hat_new|| == 1. Note <psi_tilde | psi_unit> =
    // c_tilde^dag (G_{SS} + tik I) c_tilde >= 0 is strictly real non-negative for all tik >= 0,
    // so ||psi_unit - psi_hat_new||_2 = 2 sin(d_FS / 2) exactly with zero cancellation.
    let inv_tilde = 1.0 / tilde_norm_sq.sqrt();
    let c_new_unit: Vec<Complex64> = c_tilde.iter().map(|&x| x * inv_tilde).collect();

    let mut delta_c = c_unit;
    for (i, &ri) in selected.iter().enumerate() {
        delta_c[ri] -= c_new_unit[i];
    }
    let delta_l2_sq: f64 = delta_c.iter().map(|d| d.norm_sqr()).sum();
    let mut err_sq = 0.0f64;
    for r in 0..m {
        let dr = delta_c[r];
        if dr == ZERO {
            continue;
        }
        let mut s = ZERO;
        let row = &gram[r * m..r * m + m];
        for s_idx in 0..m {
            s += row[s_idx] * delta_c[s_idx];
        }
        err_sq += (dr.conj() * s).re;
    }
    // Conservative f64 rounding guard against cancellation in delta_c^dag G delta_c
    // so eps_step and theta_step never under-report true unit-vector chord error.
    let round_guard = (m as f64) * delta_l2_sq * (4.0 * f64::EPSILON);
    let eps_step = (err_sq.max(0.0) + round_guard).sqrt();

    let coeff_l2_sq: f64 = c_new_unit.iter().map(|c| c.norm_sqr()).sum();
    let kappa_cancel = coeff_l2_sq.max(1.0);

    // Exact cancellation-free Fubini-Study geodesic angle theta_step >= d_FS(psi_old, psi_new).
    let sin_half = (0.5 * eps_step).clamp(0.0, 1.0);
    let theta_step = 2.0 * sin_half.asin();

    CompressResult {
        selected,
        new_coeffs: c_new_unit,
        eps_step,
        theta_step,
        kappa_gram,
        kappa_cancel,
    }
}

/// Solve Hermitian positive-definite `(A + tik I) x = b` via `faer` Cholesky
/// (`parallel` feature) or pure-Rust Cholesky fallback.
fn solve_hermitian_cholesky(
    a: &[Complex64],
    b: &[Complex64],
    k: usize,
    tik: f64,
) -> Option<Vec<Complex64>> {
    if k == 0 {
        return Some(Vec::new());
    }
    if k == 1 {
        let d = a[0].re + tik;
        if d <= 0.0 {
            return None;
        }
        return Some(vec![b[0] / d]);
    }

    #[cfg(feature = "parallel")]
    {
        use faer::linalg::solvers::Solve;
        use faer::{Mat, Side};

        let mut mat = Mat::<Complex64>::zeros(k, k);
        for i in 0..k {
            for j in 0..k {
                let mut v = a[i * k + j];
                if i == j {
                    v.re += tik;
                }
                mat[(i, j)] = v;
            }
        }
        let llt = mat.as_ref().llt(Side::Lower).ok()?;
        let mut rhs = Mat::<Complex64>::zeros(k, 1);
        for i in 0..k {
            rhs[(i, 0)] = b[i];
        }
        let sol = llt.solve(rhs.as_ref());
        let out: Vec<Complex64> = (0..k).map(|i| sol[(i, 0)]).collect();
        if out.iter().all(|z| z.re.is_finite() && z.im.is_finite()) {
            Some(out)
        } else {
            None
        }
    }

    #[cfg(not(feature = "parallel"))]
    {
        // Pure-Rust Hermitian LLT factorization A = L L^dag.
        let mut l = vec![ZERO; k * k];
        for i in 0..k {
            for j in 0..=i {
                let mut sum = a[i * k + j];
                if i == j {
                    sum.re += tik;
                }
                for t in 0..j {
                    sum -= l[i * k + t] * l[j * k + t].conj();
                }
                if i == j {
                    if sum.re <= 0.0 || !sum.re.is_finite() {
                        return None;
                    }
                    l[i * k + i] = Complex64::new(sum.re.sqrt(), 0.0);
                } else {
                    l[i * k + j] = sum / l[j * k + j].re;
                }
            }
        }
        // Forward substitution L y = b.
        let mut y = vec![ZERO; k];
        for i in 0..k {
            let mut sum = b[i];
            for j in 0..i {
                sum -= l[i * k + j] * y[j];
            }
            y[i] = sum / l[i * k + i].re;
        }
        // Back substitution L^dag x = y.
        let mut x = vec![ZERO; k];
        for i in (0..k).rev() {
            let mut sum = y[i];
            for j in (i + 1)..k {
                sum -= l[j * k + i].conj() * x[j];
            }
            x[i] = sum / l[i * k + i].re;
        }
        if x.iter().all(|z| z.re.is_finite() && z.im.is_finite()) {
            Some(x)
        } else {
            None
        }
    }
}

/// Exact spectral condition number `kappa(A) = lambda_max / max(lambda_min, 1e-30)`
/// of a small `k x k` Hermitian matrix `A`.
fn hermitian_condition_number(a: &[Complex64], k: usize) -> f64 {
    if k <= 1 {
        return 1.0;
    }

    #[cfg(feature = "parallel")]
    {
        use faer::diag::Diag;
        use faer::dyn_stack::{MemBuffer, MemStack};
        use faer::linalg::evd::{self, ComputeEigenvectors, SelfAdjointEvdParams};
        use faer::{Auto, MatRef, Par};

        let params = <SelfAdjointEvdParams as Auto<Complex64>>::auto();
        let req = evd::self_adjoint_evd_scratch::<Complex64>(
            k,
            ComputeEigenvectors::No,
            Par::Seq,
            params.into(),
        );
        let mut s_diag = Diag::<Complex64>::zeros(k);
        if evd::self_adjoint_evd(
            MatRef::from_column_major_slice(a, k, k),
            s_diag.as_mut(),
            None,
            Par::Seq,
            MemStack::new(&mut MemBuffer::new(req)),
            params.into(),
        )
        .is_ok()
        {
            let s = s_diag.column_vector();
            let mut lmin = f64::INFINITY;
            let mut lmax = f64::NEG_INFINITY;
            for i in 0..k {
                let v = s[i].re;
                if v < lmin {
                    lmin = v;
                }
                if v > lmax {
                    lmax = v;
                }
            }
            if lmax > 0.0 && lmax.is_finite() {
                return lmax / lmin.max(1e-30);
            }
        }
        1.0
    }

    #[cfg(not(feature = "parallel"))]
    {
        // Gershgorin / trace fallback when faer is not compiled in.
        let tr: f64 = (0..k).map(|i| a[i * k + i].re.max(0.0)).sum();
        tr.max(1.0)
    }
}
