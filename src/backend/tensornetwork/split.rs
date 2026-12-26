//! Low-rank operator-Schmidt factorization and branching-topology gating for
//! rank-4 two-qubit gate tensors ahead of HyperCut refinement.

use num_complex::Complex64;

use super::tensor::Tensor;

pub(super) const DIAG_ZERO_SQ_TOL: f64 = 1e-24;
const SCHMIDT_REL_SQ_TOL: f64 = 1e-24;
const JACOBI_MAX_SWEEPS: usize = 15;
const JACOBI_ORTHO_SQ_TOL: f64 = 1e-30;

pub(super) fn is_diagonal_rank4(t: &Tensor) -> bool {
    if t.shape.as_slice() != [2, 2, 2, 2] {
        return false;
    }
    let l = &t.legs;
    if l[0] == l[1] || l[0] == l[2] || l[0] == l[3] || l[1] == l[2] || l[1] == l[3] || l[2] == l[3]
    {
        return false;
    }
    for (idx, val) in t.data.iter().enumerate() {
        if !matches!(idx, 0 | 5 | 10 | 15) && val.norm_sqr() > DIAG_ZERO_SQ_TOL {
            return false;
        }
    }
    true
}

enum Rank4Factor {
    /// Exact rank-1 separable factor: `[2, 2]` on `[l0, l2]` and `[2, 2]` on `[l1, l3]`.
    Rank1([Complex64; 4], [Complex64; 4]),
    /// Exact rank-2 factor: `[2, 2, 2]` on `[l0, l2, bond]` and `[2, 2, 2]` on `[bond, l1, l3]`.
    Rank2([Complex64; 8], [Complex64; 8]),
}

/// Test whether two normalized length-4 complex vectors are collinear within
/// `zero_sq_tol`, returning `([c0, c1], basis)` such that `v0 == c0 * basis`
/// and `v1 == c1 * basis`.
#[inline]
fn try_rank1_two_vecs(
    v0: [Complex64; 4],
    v1: [Complex64; 4],
    zero_sq_tol: f64,
) -> Option<([Complex64; 2], [Complex64; 4])> {
    let n0: f64 = v0.iter().map(Complex64::norm_sqr).sum();
    let n1: f64 = v1.iter().map(Complex64::norm_sqr).sum();
    let one = Complex64::new(1.0, 0.0);
    if n0 >= n1 {
        if n0 == 0.0 {
            return Some(([Complex64::new(0.0, 0.0); 2], v0));
        }
        let dot: Complex64 = v0.iter().zip(&v1).map(|(a, b)| a.conj() * b).sum();
        let coeff = dot / n0;
        let res: f64 = v0
            .iter()
            .zip(&v1)
            .map(|(a, b)| (*b - coeff * *a).norm_sqr())
            .sum();
        if res <= zero_sq_tol {
            return Some(([one, coeff], v0));
        }
    } else {
        let dot: Complex64 = v1.iter().zip(&v0).map(|(a, b)| a.conj() * b).sum();
        let coeff = dot / n1;
        let res: f64 = v1
            .iter()
            .zip(&v0)
            .map(|(a, b)| (*b - coeff * *a).norm_sqr())
            .sum();
        if res <= zero_sq_tol {
            return Some(([coeff, one], v1));
        }
    }
    None
}

/// Test whether a normalized 4x4 matrix (stored column-major as `cols[c][r]`)
/// has exact rank 1 within `zero_sq_tol`, returning `(basis, coeffs)` such that
/// `cols[c][r] == basis[r] * coeffs[c]`.
#[inline]
fn try_rank1_4x4(
    cols: [[Complex64; 4]; 4],
    zero_sq_tol: f64,
) -> Option<([Complex64; 4], [Complex64; 4])> {
    let mut best_c = 0usize;
    let mut best_norm_sq = 0.0;
    for (c, col) in cols.iter().enumerate() {
        let nsq: f64 = col.iter().map(Complex64::norm_sqr).sum();
        if nsq > best_norm_sq {
            best_norm_sq = nsq;
            best_c = c;
        }
    }
    let zero = Complex64::new(0.0, 0.0);
    if best_norm_sq == 0.0 {
        return Some(([zero; 4], [zero; 4]));
    }
    let basis = cols[best_c];
    let mut coeffs = [zero; 4];
    let mut res_sq = 0.0;
    for (c, col) in cols.iter().enumerate() {
        if c == best_c {
            coeffs[c] = Complex64::new(1.0, 0.0);
            continue;
        }
        let dot: Complex64 = basis.iter().zip(col).map(|(a, b)| a.conj() * b).sum();
        let coeff = dot / best_norm_sq;
        coeffs[c] = coeff;
        for (a, b) in basis.iter().zip(col) {
            res_sq += (*b - coeff * *a).norm_sqr();
        }
    }
    if res_sq <= zero_sq_tol {
        Some((basis, coeffs))
    } else {
        None
    }
}

/// Factor a `[2, 2, 2, 2]` tensor `T[o0, o1, i0, i1]` across the bipartition
/// `(o0, i0) | (o1, i1)` when its exact operator-Schmidt rank is 1 or 2.
///
/// When `allow_non_diag_rank2` is false, only computational-basis diagonal
/// tensors and rank-1 separable tensors split, leaving non-diagonal rank-2
/// gates intact on 1D chains where splitting doubles HyperCut's core graph
/// without improving contraction treewidth.
fn factor_low_rank4(t: &Tensor, allow_non_diag_rank2: bool) -> Option<Rank4Factor> {
    if t.shape.as_slice() != [2, 2, 2, 2] {
        return None;
    }
    let l = &t.legs;
    if l[0] == l[1] || l[0] == l[2] || l[0] == l[3] || l[1] == l[2] || l[1] == l[3] || l[2] == l[3]
    {
        return None;
    }

    let d = &t.data;
    let zero = Complex64::new(0.0, 0.0);
    let one = Complex64::new(1.0, 0.0);
    let mut max_abs = 0.0f64;
    for z in d {
        let a = z.re.abs().max(z.im.abs());
        if !a.is_finite() {
            return None;
        }
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs == 0.0 {
        return Some(Rank4Factor::Rank1([zero; 4], [zero; 4]));
    }

    let inv_scale = 1.0 / max_abs;
    let scale_sqrt = max_abs.sqrt();
    let mut sd = [zero; 16];
    let mut norm_sqr = 0.0;
    for (dst, &src) in sd.iter_mut().zip(d) {
        let scaled = src * inv_scale;
        *dst = scaled;
        norm_sqr += scaled.norm_sqr();
    }
    let zero_sq_tol = norm_sqr * SCHMIDT_REL_SQ_TOL;

    // Fast path 1: computational-basis diagonal (CZ, Rzz, CPhase) under relative tolerance.
    let off_diag = sd[1].norm_sqr()
        + sd[2].norm_sqr()
        + sd[3].norm_sqr()
        + sd[4].norm_sqr()
        + sd[6].norm_sqr()
        + sd[7].norm_sqr()
        + sd[8].norm_sqr()
        + sd[9].norm_sqr()
        + sd[11].norm_sqr()
        + sd[12].norm_sqr()
        + sd[13].norm_sqr()
        + sd[14].norm_sqr();
    if off_diag <= zero_sq_tol {
        let row0 = [sd[0], zero, zero, sd[5]];
        let row3 = [sd[10], zero, zero, sd[15]];
        if let Some(([a0, a3], b_row)) = try_rank1_two_vecs(row0, row3, zero_sq_tol) {
            return Some(Rank4Factor::Rank1(
                [a0 * scale_sqrt, zero, zero, a3 * scale_sqrt],
                [b_row[0] * scale_sqrt, zero, zero, b_row[3] * scale_sqrt],
            ));
        }
        return Some(Rank4Factor::Rank2(
            [one, zero, zero, zero, zero, zero, zero, one],
            [d[0], zero, zero, d[5], d[10], zero, zero, d[15]],
        ));
    }

    // Fast path 2: qubit 0 controls qubit 1 (CX, CY, Cu).
    let off_ctrl0 = sd[2].norm_sqr()
        + sd[3].norm_sqr()
        + sd[6].norm_sqr()
        + sd[7].norm_sqr()
        + sd[8].norm_sqr()
        + sd[9].norm_sqr()
        + sd[12].norm_sqr()
        + sd[13].norm_sqr();
    if off_ctrl0 <= zero_sq_tol {
        let row0 = [sd[0], sd[1], sd[4], sd[5]];
        let row3 = [sd[10], sd[11], sd[14], sd[15]];
        if let Some(([a0, a3], b_row)) = try_rank1_two_vecs(row0, row3, zero_sq_tol) {
            return Some(Rank4Factor::Rank1(
                [a0 * scale_sqrt, zero, zero, a3 * scale_sqrt],
                [
                    b_row[0] * scale_sqrt,
                    b_row[1] * scale_sqrt,
                    b_row[2] * scale_sqrt,
                    b_row[3] * scale_sqrt,
                ],
            ));
        }
        if !allow_non_diag_rank2 {
            return None;
        }
        return Some(Rank4Factor::Rank2(
            [one, zero, zero, zero, zero, zero, zero, one],
            [d[0], d[1], d[4], d[5], d[10], d[11], d[14], d[15]],
        ));
    }

    // Fast path 3: qubit 1 controls qubit 0 (reversed CX, CY, Cu).
    let off_ctrl1 = sd[1].norm_sqr()
        + sd[3].norm_sqr()
        + sd[9].norm_sqr()
        + sd[11].norm_sqr()
        + sd[4].norm_sqr()
        + sd[6].norm_sqr()
        + sd[12].norm_sqr()
        + sd[14].norm_sqr();
    if off_ctrl1 <= zero_sq_tol {
        let col0 = [sd[0], sd[2], sd[8], sd[10]];
        let col3 = [sd[5], sd[7], sd[13], sd[15]];
        if let Some(([b0, b3], a_col)) = try_rank1_two_vecs(col0, col3, zero_sq_tol) {
            return Some(Rank4Factor::Rank1(
                [
                    a_col[0] * scale_sqrt,
                    a_col[1] * scale_sqrt,
                    a_col[2] * scale_sqrt,
                    a_col[3] * scale_sqrt,
                ],
                [b0 * scale_sqrt, zero, zero, b3 * scale_sqrt],
            ));
        }
        if !allow_non_diag_rank2 {
            return None;
        }
        return Some(Rank4Factor::Rank2(
            [d[0], d[5], d[2], d[7], d[8], d[13], d[10], d[15]],
            [one, zero, zero, zero, zero, zero, zero, one],
        ));
    }

    // Normalized columns of M[(o0, i0), (o1, i1)].
    let orig_cols = [
        [sd[0], sd[2], sd[8], sd[10]],
        [sd[1], sd[3], sd[9], sd[11]],
        [sd[4], sd[6], sd[12], sd[14]],
        [sd[5], sd[7], sd[13], sd[15]],
    ];

    // Fast path 4: general exact rank-1 separable tensor (e.g. H tensor H, Rx tensor Ry).
    if let Some((l_s, r_s)) = try_rank1_4x4(orig_cols, zero_sq_tol) {
        return Some(Rank4Factor::Rank1(
            [
                l_s[0] * scale_sqrt,
                l_s[1] * scale_sqrt,
                l_s[2] * scale_sqrt,
                l_s[3] * scale_sqrt,
            ],
            [
                r_s[0] * scale_sqrt,
                r_s[1] * scale_sqrt,
                r_s[2] * scale_sqrt,
                r_s[3] * scale_sqrt,
            ],
        ));
    }

    if !allow_non_diag_rank2 {
        return None;
    }

    // General exact 4x4 one-sided Jacobi SVD on normalized M[(o0, i0), (o1, i1)].
    // Columns of `w` store M's columns; `w * v^H == M / max_abs` is invariant across rotations.
    let mut w = orig_cols;
    let mut v = [
        [one, zero, zero, zero],
        [zero, one, zero, zero],
        [zero, zero, one, zero],
        [zero, zero, zero, one],
    ];

    for _ in 0..JACOBI_MAX_SWEEPS {
        let mut rotated = false;
        for p in 0..4 {
            for q in (p + 1)..4 {
                let mut alpha = 0.0;
                let mut beta = 0.0;
                let mut gamma = zero;
                for (&wp, &wq) in w[p].iter().zip(&w[q]) {
                    alpha += wp.norm_sqr();
                    beta += wq.norm_sqr();
                    gamma += wp.conj() * wq;
                }
                let gamma_sq = gamma.norm_sqr();
                if gamma_sq <= JACOBI_ORTHO_SQ_TOL * alpha * beta {
                    continue;
                }
                rotated = true;
                let gamma_abs = gamma_sq.sqrt();
                let z = gamma / gamma_abs;
                let tau = (alpha - beta) / (2.0 * gamma_abs);
                let denom = tau.abs() + tau.hypot(1.0);
                let t_rot = if tau >= 0.0 {
                    1.0 / denom
                } else {
                    -1.0 / denom
                };
                let c = 1.0 / t_rot.hypot(1.0);
                let s = t_rot * c;
                let zs = z * s;
                let z_conj_s = z.conj() * s;
                for r in 0..4 {
                    let wp = w[p][r];
                    let wq = w[q][r];
                    w[p][r] = wp * c + wq * z_conj_s;
                    w[q][r] = wq * c - wp * zs;

                    let vp = v[p][r];
                    let vq = v[q][r];
                    v[p][r] = vp * c + vq * z_conj_s;
                    v[q][r] = vq * c - vp * zs;
                }
            }
        }
        if !rotated {
            break;
        }
    }

    let sig_sq = [
        w[0].iter().map(Complex64::norm_sqr).sum::<f64>(),
        w[1].iter().map(Complex64::norm_sqr).sum::<f64>(),
        w[2].iter().map(Complex64::norm_sqr).sum::<f64>(),
        w[3].iter().map(Complex64::norm_sqr).sum::<f64>(),
    ];
    let mut ord = [0usize, 1, 2, 3];
    for i in 0..3 {
        let mut best = i;
        for j in (i + 1)..4 {
            if sig_sq[ord[j]] > sig_sq[ord[best]] {
                best = j;
            }
        }
        ord.swap(i, best);
    }

    let s0_sq = sig_sq[ord[0]];
    if s0_sq == 0.0 {
        return Some(Rank4Factor::Rank1([zero; 4], [zero; 4]));
    }
    let s1_sq = sig_sq[ord[1]];
    let s2_sq = sig_sq[ord[2]];

    if s1_sq <= s0_sq * SCHMIDT_REL_SQ_TOL {
        let k0 = ord[0];
        let sqrt_s0 = s0_sq.sqrt().sqrt();
        let inv_sqrt_s0 = 1.0 / sqrt_s0;
        let mut l_s = [zero; 4];
        let mut r_s = [zero; 4];
        for i in 0..4 {
            l_s[i] = w[k0][i] * inv_sqrt_s0;
            r_s[i] = v[k0][i].conj() * sqrt_s0;
        }
        let mut err_sq = 0.0;
        for c in 0..4 {
            for r in 0..4 {
                err_sq += (orig_cols[c][r] - l_s[r] * r_s[c]).norm_sqr();
            }
        }
        if err_sq <= norm_sqr * 1e-22 {
            let mut l_data = [zero; 4];
            let mut r_data = [zero; 4];
            for i in 0..4 {
                l_data[i] = l_s[i] * scale_sqrt;
                r_data[i] = r_s[i] * scale_sqrt;
            }
            return Some(Rank4Factor::Rank1(l_data, r_data));
        }
        return None;
    }

    if s2_sq <= s0_sq * SCHMIDT_REL_SQ_TOL {
        let mut l_s = [zero; 8];
        let mut r_s = [zero; 8];
        for b in 0..2 {
            let k = ord[b];
            let sqrt_s = sig_sq[k].sqrt().sqrt();
            let inv_sqrt_s = 1.0 / sqrt_s;
            for r in 0..4 {
                l_s[(r << 1) | b] = w[k][r] * inv_sqrt_s;
            }
            for c in 0..4 {
                r_s[(b << 2) | c] = v[k][c].conj() * sqrt_s;
            }
        }
        let mut err_sq = 0.0;
        for c in 0..4 {
            for r in 0..4 {
                let approx = l_s[r << 1] * r_s[c] + l_s[(r << 1) | 1] * r_s[4 + c];
                err_sq += (orig_cols[c][r] - approx).norm_sqr();
            }
        }
        if err_sq <= norm_sqr * 1e-22 {
            let mut l_data = [zero; 8];
            let mut r_data = [zero; 8];
            for i in 0..8 {
                l_data[i] = l_s[i] * scale_sqrt;
                r_data[i] = r_s[i] * scale_sqrt;
            }
            return Some(Rank4Factor::Rank2(l_data, r_data));
        }
    }

    None
}

/// Return whether the qubit interaction graph implied by gate tensors in
/// `tensors` has any qubit wire touching at least three distinct partner wires
/// (2D grids, heavy-hex, 3-regular QAOA, or general branching graphs, as
/// opposed to 1D chains and rings).
///
/// For doubled open-leg queries (such as reduced density matrices), call this
/// on the single-layer ket cone before doubling so an open qubit's distinct ket
/// and bra legs do not inflate its neighbor's degree.
pub(super) fn has_branching_2q_topology(tensors: &[Tensor]) -> bool {
    let max_leg = tensors
        .iter()
        .flat_map(|t| t.legs.iter().copied())
        .max()
        .map_or(0, |l| l + 1);
    if max_leg == 0 {
        return false;
    }

    let mut parent: Vec<usize> = (0..max_leg).collect();
    let find = |parent: &mut [usize], mut x: usize| -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    };
    let union = |parent: &mut [usize], a: usize, b: usize| {
        let ra = find(parent, a);
        let rb = find(parent, b);
        if ra != rb {
            if ra < rb {
                parent[rb] = ra;
            } else {
                parent[ra] = rb;
            }
        }
    };

    for t in tensors {
        let l = &t.legs;
        let rank = t.shape.len();
        if rank >= 2 && rank.is_multiple_of(2) && t.shape.iter().all(|&d| d == 2) {
            let k = rank / 2;
            let distinct = (0..rank).all(|i| !l[i + 1..].contains(&l[i]));
            if distinct {
                for i in 0..k {
                    union(&mut parent, l[i], l[i + k]);
                }
            }
        }
    }

    let mut edges: Vec<(usize, usize)> = Vec::new();
    for t in tensors {
        if t.shape.as_slice() != [2, 2, 2, 2] {
            continue;
        }
        let l = &t.legs;
        if l[0] == l[1]
            || l[0] == l[2]
            || l[0] == l[3]
            || l[1] == l[2]
            || l[1] == l[3]
            || l[2] == l[3]
        {
            continue;
        }
        let a = find(&mut parent, l[0]);
        let b = find(&mut parent, l[1]);
        if a != b {
            edges.push((a.min(b), a.max(b)));
        }
    }
    edges.sort_unstable();
    edges.dedup();

    let mut deg = vec![0u16; max_leg];
    for (u, v) in edges {
        deg[u] = deg[u].saturating_add(1);
        deg[v] = deg[v].saturating_add(1);
        if deg[u] >= 3 || deg[v] >= 3 {
            return true;
        }
    }
    false
}

/// Split exact low-rank `[2, 2, 2, 2]` tensors into factor pairs, replacing
/// each tensor in place and pushing its partner to the end so existing slot
/// indices stay valid. Returns the number of tensors split.
///
/// When `allow_non_diag_rank2` is false, non-diagonal rank-2 gates remain
/// unsplit while computational-basis diagonal and rank-1 tensors still split.
pub(super) fn split_rank4_with_mode(
    tensors: &mut Vec<Tensor>,
    allow_non_diag_rank2: bool,
) -> usize {
    let rank4_count = tensors
        .iter()
        .filter(|t| t.shape.as_slice() == [2, 2, 2, 2])
        .count();
    if rank4_count == 0 {
        return 0;
    }
    let mut next_leg = tensors
        .iter()
        .flat_map(|t| t.legs.iter().copied())
        .max()
        .map_or(0, |l| l + 1);
    let orig_len = tensors.len();
    tensors.reserve(rank4_count);
    let mut split_count = 0usize;
    for idx in 0..orig_len {
        let Some(factor) = factor_low_rank4(&tensors[idx], allow_non_diag_rank2) else {
            continue;
        };
        let t = &tensors[idx];
        let (l0, l1, l2, l3) = (t.legs[0], t.legs[1], t.legs[2], t.legs[3]);
        match factor {
            Rank4Factor::Rank1(l_data, r_data) => {
                tensors[idx] = Tensor {
                    data: l_data.to_vec(),
                    shape: smallvec::smallvec![2, 2],
                    legs: smallvec::smallvec![l0, l2],
                };
                tensors.push(Tensor {
                    data: r_data.to_vec(),
                    shape: smallvec::smallvec![2, 2],
                    legs: smallvec::smallvec![l1, l3],
                });
            }
            Rank4Factor::Rank2(l_data, r_data) => {
                let bond = next_leg;
                next_leg += 1;
                tensors[idx] = Tensor {
                    data: l_data.to_vec(),
                    shape: smallvec::smallvec![2, 2, 2],
                    legs: smallvec::smallvec![l0, l2, bond],
                };
                tensors.push(Tensor {
                    data: r_data.to_vec(),
                    shape: smallvec::smallvec![2, 2, 2],
                    legs: smallvec::smallvec![bond, l1, l3],
                });
            }
        }
        split_count += 1;
    }
    split_count
}

/// Split exact operator-Schmidt rank-1 and rank-2 `[2, 2, 2, 2]` tensors into
/// factor pairs, replacing each tensor in place and pushing its partner to the
/// end so existing slot indices stay valid.
#[cfg(test)]
pub(super) fn split_low_rank4(tensors: &mut Vec<Tensor>) -> bool {
    split_rank4_with_mode(tensors, true) > 0
}

/// Split rank-4 tensors ahead of HyperCut refinement, enabling non-diagonal
/// rank-2 splitting on branching topologies (max qubit degree >= 3) while
/// keeping 1D chains on diagonal and rank-1 splitting.
pub(super) fn split_for_refinement(tensors: &mut Vec<Tensor>) -> usize {
    let allow_non_diag_rank2 = has_branching_2q_topology(tensors);
    split_rank4_with_mode(tensors, allow_non_diag_rank2)
}

/// Test alias for [`split_low_rank4`] kept for existing diagonal-split tests.
#[cfg(test)]
pub(super) fn split_diagonal_rank4(tensors: &mut Vec<Tensor>) -> usize {
    split_rank4_with_mode(tensors, true)
}
