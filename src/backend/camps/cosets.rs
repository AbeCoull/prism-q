//! Exact 20 right-coset representatives of `(Cl_1 x Cl_1) \ Cl_2` and fast 2-Renyi
//! purity screening via the pre-contracted `T[p, q, r, s]` tensor.

use std::sync::OnceLock;

use num_complex::Complex64;

use super::prefix::SignedCliffordPrefix;
use crate::backend::gemm::{gemm_nh, gemm_tn};
use crate::gates::{Gate, kron_2x2};

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
const ONE: Complex64 = Complex64::new(1.0, 0.0);

/// Number of right cosets of `(Cl_1 x Cl_1)` in `Cl_2 / U(1)`: `11520 / (24 * 24) = 20`.
pub(crate) const NUM_COSETS: usize = 20;

/// Minimum 2-Renyi purity gain required to accept a non-identity coset over identity.
pub(crate) const PURITY_IMPROVE_TOL: f64 = 1e-12;

/// Primitive Clifford op acting on a local 2-qubit pair `(q0, q1)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LocalCliffordOp {
    H0,
    S0,
    Sdg0,
    H1,
    S1,
    Sdg1,
    Cz,
    Swap,
}

impl LocalCliffordOp {
    fn inverse(self) -> Self {
        match self {
            Self::S0 => Self::Sdg0,
            Self::Sdg0 => Self::S0,
            Self::S1 => Self::Sdg1,
            Self::Sdg1 => Self::S1,
            other => other,
        }
    }

    fn matrix_4x4(self) -> [[Complex64; 4]; 4] {
        let id = Gate::Id.matrix_2x2();
        match self {
            Self::H0 => kron_2x2(&Gate::H.matrix_2x2(), &id),
            Self::S0 => kron_2x2(&Gate::S.matrix_2x2(), &id),
            Self::Sdg0 => kron_2x2(&Gate::Sdg.matrix_2x2(), &id),
            Self::H1 => kron_2x2(&id, &Gate::H.matrix_2x2()),
            Self::S1 => kron_2x2(&id, &Gate::S.matrix_2x2()),
            Self::Sdg1 => kron_2x2(&id, &Gate::Sdg.matrix_2x2()),
            Self::Cz => Gate::Cz.matrix_4x4(),
            Self::Swap => Gate::Swap.matrix_4x4(),
        }
    }

    fn fold_right_into(self, prefix: &mut SignedCliffordPrefix, q0: usize, q1: usize) {
        let res = match self {
            Self::H0 => prefix.fold_right_state_gate(&Gate::H, &[q0]),
            Self::S0 => prefix.fold_right_state_gate(&Gate::S, &[q0]),
            Self::Sdg0 => prefix.fold_right_state_gate(&Gate::Sdg, &[q0]),
            Self::H1 => prefix.fold_right_state_gate(&Gate::H, &[q1]),
            Self::S1 => prefix.fold_right_state_gate(&Gate::S, &[q1]),
            Self::Sdg1 => prefix.fold_right_state_gate(&Gate::Sdg, &[q1]),
            Self::Cz => prefix.fold_right_state_gate(&Gate::Cz, &[q0, q1]),
            Self::Swap => prefix.fold_right_state_gate(&Gate::Swap, &[q0, q1]),
        };
        res.expect("coset op is a valid Clifford gate");
    }
}

/// One right-coset representative `U` in `(Cl_1 x Cl_1) \ Cl_2`.
pub(crate) struct CosetRep {
    /// 4x4 unitary matrix `U` applied to the two-site MPS tensor.
    pub(crate) matrix: [[Complex64; 4]; 4],
    /// Gate sequence of `U` in circuit order (applied left-to-right to the ket).
    #[cfg(test)]
    pub(crate) ops: Vec<LocalCliffordOp>,
    /// Gate sequence folded right into `C` (`C <- C · U†`) in forward order.
    fold_inv_ops: Vec<LocalCliffordOp>,
    /// Non-zero `(index, weight)` entries of `W_U[p, q, r, s]` for `index = ((p*4+q)*4+r)*4+s`.
    sparse_weights: Vec<(usize, Complex64)>,
}

impl CosetRep {
    /// Fold `U†` right into `prefix` on logical qubits `(q0, q1)` so `C' U = C`.
    pub(crate) fn fold_inverse_into(
        &self,
        prefix: &mut SignedCliffordPrefix,
        q0: usize,
        q1: usize,
    ) {
        for &op in &self.fold_inv_ops {
            op.fold_right_into(prefix, q0, q1);
        }
    }

    /// Evaluate the unnormalized 2-Renyi purity `Tr(rho_L^2)` from the pre-contracted
    /// `T[p, q, r, s]` tensor.
    #[inline]
    pub(crate) fn purity_from_tensor(&self, t: &[Complex64; 256]) -> f64 {
        let mut acc = 0.0f64;
        for &(idx, w) in &self.sparse_weights {
            let tv = t[idx];
            acc += w.re * tv.re - w.im * tv.im;
        }
        acc
    }
}

/// Reusable scratch buffers for computing `T[p, q, r, s]` without heap allocation per bond.
#[derive(Default)]
pub(crate) struct PurityScratch {
    slices: [Vec<Complex64>; 4],
    grams: [Vec<Complex64>; 16],
}

fn matmul_4x4(a: &[[Complex64; 4]; 4], b: &[[Complex64; 4]; 4]) -> [[Complex64; 4]; 4] {
    let mut out = [[ZERO; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            let mut sum = ZERO;
            for k in 0..4 {
                sum += a[r][k] * b[k][c];
            }
            out[r][c] = sum;
        }
    }
    out
}

fn build_coset(ops: Vec<LocalCliffordOp>) -> CosetRep {
    let mut matrix = [[ZERO; 4]; 4];
    for (i, row) in matrix.iter_mut().enumerate() {
        row[i] = ONE;
    }
    for &op in &ops {
        matrix = matmul_4x4(&op.matrix_4x4(), &matrix);
    }

    let fold_inv_ops: Vec<LocalCliffordOp> = ops.iter().map(|&op| op.inverse()).collect();

    // W_U[p, q, r, s] = sum_{i1,i2,j1,j2} U[2*i1+j1, p] * conj(U[2*i2+j1, q])
    //                                   * U[2*i2+j2, r] * conj(U[2*i1+j2, s])
    let mut sparse_weights = Vec::with_capacity(64);
    for p in 0..4 {
        for q in 0..4 {
            for r in 0..4 {
                for s in 0..4 {
                    let mut w = ZERO;
                    for i1 in 0..2 {
                        for i2 in 0..2 {
                            for j1 in 0..2 {
                                let u_a = matrix[2 * i1 + j1][p];
                                let u_b = matrix[2 * i2 + j1][q].conj();
                                let ab = u_a * u_b;
                                if ab.norm_sqr() < 1e-30 {
                                    continue;
                                }
                                for j2 in 0..2 {
                                    let u_c = matrix[2 * i2 + j2][r];
                                    let u_d = matrix[2 * i1 + j2][s].conj();
                                    w += ab * u_c * u_d;
                                }
                            }
                        }
                    }
                    if w.norm_sqr() > 1e-24 {
                        let idx = ((p * 4 + q) * 4 + r) * 4 + s;
                        sparse_weights.push((idx, w));
                    }
                }
            }
        }
    }

    CosetRep {
        matrix,
        #[cfg(test)]
        ops,
        fold_inv_ops,
        sparse_weights,
    }
}

fn build_all_cosets() -> [CosetRep; NUM_COSETS] {
    let mut reps = Vec::with_capacity(NUM_COSETS);

    // 1 identity coset.
    reps.push(build_coset(Vec::new()));
    // 1 SWAP coset.
    reps.push(build_coset(vec![LocalCliffordOp::Swap]));

    let basis0: [&[LocalCliffordOp]; 3] = [
        &[],
        &[LocalCliffordOp::H0],
        &[LocalCliffordOp::S0, LocalCliffordOp::H0],
    ];
    let basis1: [&[LocalCliffordOp]; 3] = [
        &[],
        &[LocalCliffordOp::H1],
        &[LocalCliffordOp::S1, LocalCliffordOp::H1],
    ];

    // 9 CZ-class cosets: CZ * (R0 x R1).
    for r0 in basis0 {
        for r1 in basis1 {
            let mut ops = Vec::with_capacity(r0.len() + r1.len() + 1);
            ops.extend_from_slice(r0);
            ops.extend_from_slice(r1);
            ops.push(LocalCliffordOp::Cz);
            reps.push(build_coset(ops));
        }
    }

    // 9 iSWAP-class cosets: SWAP * CZ * (R0 x R1).
    for r0 in basis0 {
        for r1 in basis1 {
            let mut ops = Vec::with_capacity(r0.len() + r1.len() + 2);
            ops.extend_from_slice(r0);
            ops.extend_from_slice(r1);
            ops.push(LocalCliffordOp::Cz);
            ops.push(LocalCliffordOp::Swap);
            reps.push(build_coset(ops));
        }
    }

    reps.try_into()
        .unwrap_or_else(|_| unreachable!("built exactly 20 coset representatives"))
}

/// Return the static table of all 20 right-coset representatives of `(Cl_1 x Cl_1) \ Cl_2`.
pub(crate) fn coset_table() -> &'static [CosetRep; NUM_COSETS] {
    static TABLE: OnceLock<[CosetRep; NUM_COSETS]> = OnceLock::new();
    TABLE.get_or_init(build_all_cosets)
}

/// Number of distinct Klein four-group symmetry orbits of `T[p, q, r, s]`: `(256 + 3*16) / 4`.
const NUM_PURITY_ORBITS: usize = 76;

#[derive(Clone, Copy)]
struct PurityOrbit {
    p: u8,
    q: u8,
    r: u8,
    s: u8,
    i0: u8,
    i1: u8,
    i2: u8,
    i3: u8,
}

const fn build_purity_orbits() -> [PurityOrbit; NUM_PURITY_ORBITS] {
    let mut orbits = [PurityOrbit {
        p: 0,
        q: 0,
        r: 0,
        s: 0,
        i0: 0,
        i1: 0,
        i2: 0,
        i3: 0,
    }; NUM_PURITY_ORBITS];
    let mut count = 0usize;
    let mut p = 0u8;
    while p < 4 {
        let mut q = 0u8;
        while q < 4 {
            let mut r = 0u8;
            while r < 4 {
                let mut s = 0u8;
                while s < 4 {
                    let i0 = ((p * 4 + q) * 4 + r) * 4 + s;
                    let i1 = ((r * 4 + s) * 4 + p) * 4 + q;
                    let i2 = ((q * 4 + p) * 4 + s) * 4 + r;
                    let i3 = ((s * 4 + r) * 4 + q) * 4 + p;
                    if i0 <= i1 && i0 <= i2 && i0 <= i3 {
                        orbits[count] = PurityOrbit {
                            p,
                            q,
                            r,
                            s,
                            i0,
                            i1,
                            i2,
                            i3,
                        };
                        count += 1;
                    }
                    s += 1;
                }
                r += 1;
            }
            q += 1;
        }
        p += 1;
    }
    assert!(count == NUM_PURITY_ORBITS);
    orbits
}

const PURITY_ORBITS: [PurityOrbit; NUM_PURITY_ORBITS] = build_purity_orbits();

#[inline(always)]
fn norm_sqr_slice(a: &[Complex64]) -> f64 {
    let mut re = 0.0f64;
    for &x in a {
        re += x.re * x.re + x.im * x.im;
    }
    re
}

#[inline(always)]
fn real_dot_conj_slice(a: &[Complex64], b: &[Complex64]) -> f64 {
    let mut re = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        re += x.re * y.re + x.im * y.im;
    }
    re
}

#[inline(always)]
fn dot_conj_slice(a: &[Complex64], b: &[Complex64]) -> Complex64 {
    let mut re = 0.0f64;
    let mut im = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        re += x.re * y.re + x.im * y.im;
        im += x.im * y.re - x.re * y.im;
    }
    Complex64::new(re, im)
}

/// Compute `T[p, q, r, s] = Tr(Theta_p Theta_q^dag Theta_r Theta_s^dag)` and
/// `norm_sq = ||Theta||_F^2` for a canonical two-site tensor `theta` of shape `(bl, 4, br)`.
pub(crate) fn compute_purity_tensor(
    theta: &[Complex64],
    bl: usize,
    br: usize,
    scratch: &mut PurityScratch,
) -> ([Complex64; 256], f64) {
    debug_assert_eq!(theta.len(), bl * 4 * br);

    // Split Theta[alpha, p, beta] into 4 contiguous (bl x br) slices.
    let slice_len = bl * br;
    for p in 0..4 {
        scratch.slices[p].resize(slice_len, ZERO);
    }
    let chunk = 4 * br;
    for alpha in 0..bl {
        let base = alpha * chunk;
        let dst_off = alpha * br;
        for p in 0..4 {
            scratch.slices[p][dst_off..dst_off + br]
                .copy_from_slice(&theta[base + p * br..base + (p + 1) * br]);
        }
    }

    let mut t = [ZERO; 256];
    if bl <= br {
        // G[p, q] = Theta_p * Theta_q^dag (bl x bl), with G[q, p] = G[p, q]^dag.
        let gram_len = bl * bl;
        for p in 0..4 {
            for q in p..4 {
                scratch.grams[p * 4 + q].resize(gram_len, ZERO);
                gemm_nh(
                    &mut scratch.grams[p * 4 + q],
                    &scratch.slices[p][..slice_len],
                    &scratch.slices[q][..slice_len],
                    bl,
                    br,
                    bl,
                );
                if q != p {
                    scratch.grams[q * 4 + p].resize(gram_len, ZERO);
                    for a in 0..bl {
                        for b in 0..bl {
                            scratch.grams[q * 4 + p][a * bl + b] =
                                scratch.grams[p * 4 + q][b * bl + a].conj();
                        }
                    }
                }
            }
        }

        let mut norm_sq = 0.0f64;
        for p in 0..4 {
            let g = &scratch.grams[p * 4 + p];
            for a in 0..bl {
                norm_sq += g[a * bl + a].re;
            }
        }

        // T[p, q, r, s] = Tr(G[p, q] G[r, s]) = sum_{a, b} G[p, q][a, b] * conj(G[s, r][a, b]),
        // with symmetries T[r, s, p, q] = T[p, q, r, s] and T[q, p, s, r] = T[s, r, q, p] = conj(T).
        for o in &PURITY_ORBITS {
            let g_pq = &scratch.grams[o.p as usize * 4 + o.q as usize][..gram_len];
            let v = if o.i0 == o.i3 {
                Complex64::new(norm_sqr_slice(g_pq), 0.0)
            } else if o.i0 == o.i2 {
                let g_sr = &scratch.grams[o.s as usize * 4 + o.r as usize][..gram_len];
                Complex64::new(real_dot_conj_slice(g_pq, g_sr), 0.0)
            } else {
                let g_sr = &scratch.grams[o.s as usize * 4 + o.r as usize][..gram_len];
                dot_conj_slice(g_pq, g_sr)
            };
            let vc = v.conj();
            t[o.i0 as usize] = v;
            t[o.i1 as usize] = v;
            t[o.i2 as usize] = vc;
            t[o.i3 as usize] = vc;
        }
        (t, norm_sq)
    } else {
        // K[p, q] = Theta_p^T * Theta_q^* = (Theta_p^dag * Theta_q)^* (br x br),
        // with K[q, p] = K[p, q]^dag.
        let gram_len = br * br;
        for p in 0..4 {
            for q in p..4 {
                scratch.grams[p * 4 + q].resize(gram_len, ZERO);
                gemm_tn::<true>(
                    &mut scratch.grams[p * 4 + q],
                    &scratch.slices[p][..slice_len],
                    &scratch.slices[q][..slice_len],
                    bl,
                    br,
                    br,
                );
                if q != p {
                    scratch.grams[q * 4 + p].resize(gram_len, ZERO);
                    for a in 0..br {
                        for b in 0..br {
                            scratch.grams[q * 4 + p][a * br + b] =
                                scratch.grams[p * 4 + q][b * br + a].conj();
                        }
                    }
                }
            }
        }

        let mut norm_sq = 0.0f64;
        for p in 0..4 {
            let k = &scratch.grams[p * 4 + p];
            for a in 0..br {
                norm_sq += k[a * br + a].re;
            }
        }

        // T[p, q, r, s] = Tr((Theta_q^dag Theta_r)(Theta_s^dag Theta_p))
        //               = sum_{a, b} K[p, s][a, b] * conj(K[q, r][a, b]).
        for o in &PURITY_ORBITS {
            let k_ps = &scratch.grams[o.p as usize * 4 + o.s as usize][..gram_len];
            let v = if o.i0 == o.i2 {
                Complex64::new(norm_sqr_slice(k_ps), 0.0)
            } else if o.i0 == o.i3 {
                let k_qr = &scratch.grams[o.q as usize * 4 + o.r as usize][..gram_len];
                Complex64::new(real_dot_conj_slice(k_ps, k_qr), 0.0)
            } else {
                let k_qr = &scratch.grams[o.q as usize * 4 + o.r as usize][..gram_len];
                dot_conj_slice(k_ps, k_qr)
            };
            let vc = v.conj();
            t[o.i0 as usize] = v;
            t[o.i1 as usize] = v;
            t[o.i2 as usize] = vc;
            t[o.i3 as usize] = vc;
        }
        (t, norm_sq)
    }
}

/// Screen all 20 cosets against a canonical two-site tensor `theta` of shape `(bl, 4, br)`,
/// returning `(best_coset_index, identity_purity, best_purity)`.
pub(crate) fn screen_best_coset(
    theta: &[Complex64],
    bl: usize,
    br: usize,
    scratch: &mut PurityScratch,
) -> (usize, f64, f64) {
    let (tensor, norm_sq) = compute_purity_tensor(theta, bl, br, scratch);
    let denom = norm_sq * norm_sq;
    if denom <= 1e-30 {
        return (0, 1.0, 1.0);
    }
    let inv_denom = 1.0 / denom;
    let table = coset_table();
    let base_purity = table[0].purity_from_tensor(&tensor) * inv_denom;
    let mut best_idx = 0usize;
    let mut best_purity = base_purity;
    for (idx, rep) in table.iter().enumerate().skip(1) {
        let p = rep.purity_from_tensor(&tensor) * inv_denom;
        if p > best_purity + PURITY_IMPROVE_TOL {
            best_purity = p;
            best_idx = idx;
        }
    }
    (best_idx, base_purity, best_purity)
}

impl super::CampsBackend {
    pub(crate) fn truncation_angle(&self) -> f64 {
        self.mps.truncation_angle()
    }

    pub(crate) fn current_peak_bond_dim(&self) -> usize {
        self.mps.current_peak_bond_dim()
    }

    /// Evaluate `sum_k coeff_k <psi|P_k|psi>` by conjugating each Hermitian Pauli string
    /// `(x_words, z_words)` through the exact Clifford frame `C` onto the MPS core `|phi>`.
    pub(crate) fn contract_pauli_words(&self, terms: &[(&[u64], &[u64], f64)]) -> f64 {
        use super::prefix::PauliKind;
        use crate::backend::mps::{PAULI_I, PAULI_X, PAULI_Y, PAULI_Z, SitePauliTerm};
        use crate::pauli::{PauliAxis, PauliTerm};

        if terms.is_empty() {
            return 0.0;
        }
        let n = self.num_qubits;
        if n == 0 {
            return terms.iter().map(|(_, _, c)| *c).sum();
        }
        let mut obs_buf = Vec::new();
        let mut site_terms = Vec::with_capacity(terms.len());
        for &(x, z, coeff) in terms {
            if coeff == 0.0 {
                continue;
            }
            obs_buf.clear();
            for (word_idx, (&xw, &zw)) in x.iter().zip(z.iter()).enumerate() {
                let mut active = xw | zw;
                let base_q = word_idx * 64;
                while active != 0 {
                    let bit = active.trailing_zeros() as usize;
                    active &= active - 1;
                    let q = base_q + bit;
                    if q >= n {
                        break;
                    }
                    let xb = ((xw >> bit) & 1) != 0;
                    let zb = ((zw >> bit) & 1) != 0;
                    let axis = match (xb, zb) {
                        (true, false) => PauliAxis::X,
                        (true, true) => PauliAxis::Y,
                        (false, true) => PauliAxis::Z,
                        (false, false) => unreachable!(),
                    };
                    obs_buf.push(PauliTerm::new(q, axis));
                }
            }
            let combined = self.prefix.conjugate_pauli(&obs_buf);
            let sign = if (combined.phase4 & 3) == 0 {
                1.0
            } else {
                debug_assert_eq!(combined.phase4 & 3, 2);
                -1.0
            };
            let mut letters = vec![PAULI_I; n];
            let mut first = usize::MAX;
            let mut last = 0usize;
            for q in 0..n {
                let kind = combined.pauli_at(q);
                if kind != PauliKind::I {
                    let s = self.mps.site_of_logical(q);
                    letters[s] = match kind {
                        PauliKind::X => PAULI_X,
                        PauliKind::Y => PAULI_Y,
                        PauliKind::Z => PAULI_Z,
                        PauliKind::I => unreachable!(),
                    };
                    first = first.min(s);
                    last = last.max(s);
                }
            }
            site_terms.push(SitePauliTerm {
                letters,
                first,
                last,
                weight: sign * coeff,
            });
        }
        self.mps.contract_pauli_sum_default(&site_terms)
    }
}
