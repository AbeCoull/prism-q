//! Optimization-Free Disentangling (OFD), 20-coset local-Clifford 2-Renyi sweeps,
//! and Clifford-frame Pauli rotations and measurements for [`CampsBackend`].

use std::f64::consts::{FRAC_PI_2, PI, TAU};

use num_complex::Complex64;
use rand::RngExt;
use rand_chacha::ChaCha8Rng;

use super::prefix::{PauliKind, SignedCliffordPrefix, SignedPauli, build_xy_anchor_cascade};
use crate::backend::Backend;
use crate::backend::mps::{MpsBackend, MpsPauliAxis};
use crate::circuit::{Instruction, SmallVec};
use crate::error::Result;
use crate::gates::Gate;
use crate::pauli::{PauliAxis, PauliTerm};

use super::CampsBackend;
use super::cosets::{coset_table, screen_best_coset};

/// Squared-weight tolerance for treating an MPS site as strictly in `|0>`.
pub(super) const ZERO_SITE_TOL_SQ: f64 = 1e-24;

/// Tighter squared-weight tolerance (`|a1| <= 1e-14`) for expectation and probability
/// shortcuts on `|0>` sites.
const EXPECTATION_ZERO_TOL_SQ: f64 = 1e-28;

/// Squared-magnitude tolerance for recognizing diagonal, anti-diagonal, or scalar 2x2 ops.
pub(super) const DIAG_ZERO_TOL_SQ: f64 = 1e-30;

/// Tolerance for snapping a rotation angle to a Clifford multiple of `pi / 2`.
const CLIFFORD_ANGLE_TOL: f64 = 1e-13;

/// Maximum back-and-forth 20-coset sweeps after an uncompressed Pauli rotation.
const MAX_DISENTANGLE_SWEEPS: usize = 3;

/// Tolerance for recognizing a product-state site as one of the 6 single-qubit
/// stabilizer states.
const STAB_STATE_TOL: f64 = 1e-12;

/// Fold the inverse of an OFD cascade `D` right into `prefix` (`C <- C · D†`).
fn fold_cascade_inverse(prefix: &mut SignedCliffordPrefix, cascade: &[(Gate, Vec<usize>)]) {
    for (gate, targets) in cascade {
        let inv = clifford_inverse(gate);
        prefix
            .fold_right_state_gate(&inv, targets)
            .expect("OFD cascade contains only Clifford gates");
    }
}

#[inline]
pub(super) fn clifford_inverse(gate: &Gate) -> Gate {
    match gate {
        Gate::S => Gate::Sdg,
        Gate::Sdg => Gate::S,
        Gate::SX => Gate::SXdg,
        Gate::SXdg => Gate::SX,
        other => other.clone(),
    }
}

/// Build the 2x2 matrix `c0 * I + c_p * P` for `P in {I, X, Y, Z}`.
fn single_qubit_pauli_linear_matrix(
    kind: PauliKind,
    c0: Complex64,
    c_p: Complex64,
) -> [[Complex64; 2]; 2] {
    let zero = Complex64::new(0.0, 0.0);
    match kind {
        PauliKind::I => [[c0 + c_p, zero], [zero, c0 + c_p]],
        PauliKind::Z => [[c0 + c_p, zero], [zero, c0 - c_p]],
        PauliKind::X => [[c0, c_p], [c_p, c0]],
        PauliKind::Y => {
            let ic = Complex64::new(-c_p.im, c_p.re);
            [[c0, -ic], [ic, c0]]
        }
    }
}

/// Build the 2x2 unitary `exp(-i theta/2 * sign * P)` for `P in {X, Y, Z}`.
fn single_qubit_pauli_rotation_matrix(
    kind: PauliKind,
    neg_sign: bool,
    theta: f64,
) -> [[Complex64; 2]; 2] {
    let signed_theta = if neg_sign { -theta } else { theta };
    match kind {
        PauliKind::X => Gate::Rx(signed_theta).matrix_2x2(),
        PauliKind::Y => Gate::Ry(signed_theta).matrix_2x2(),
        PauliKind::Z => Gate::Rz(signed_theta).matrix_2x2(),
        PauliKind::I => Gate::Id.matrix_2x2(),
    }
}

/// If `theta` is an integer multiple of `pi / 2` within [`CLIFFORD_ANGLE_TOL`], return
/// `k mod 4` in `0..4`.
fn clifford_quarter_turn(theta: f64) -> Option<u8> {
    let wrapped = theta.rem_euclid(TAU);
    let q = (wrapped / FRAC_PI_2).round();
    if (wrapped - q * FRAC_PI_2).abs() <= CLIFFORD_ANGLE_TOL
        || (wrapped - TAU).abs() <= CLIFFORD_ANGLE_TOL
    {
        Some((q as i64).rem_euclid(4) as u8)
    } else {
        None
    }
}

impl CampsBackend {
    /// Try to absorb `exp(-i theta/2 * prod terms)` directly into `self.prefix` when
    /// `theta` is a multiple of `pi / 2`. Returns `true` if absorbed.
    fn try_absorb_clifford_rotation(&mut self, terms: &[PauliTerm], theta: f64) -> bool {
        let Some(k) = clifford_quarter_turn(theta) else {
            return false;
        };
        if k == 0 {
            return true;
        }
        // exp(-i (pi/2) * P) = -i P (Clifford for any Pauli string P).
        if k == 2 {
            for term in terms {
                let gate = match term.axis {
                    PauliAxis::X => Gate::X,
                    PauliAxis::Y => Gate::Y,
                    PauliAxis::Z => Gate::Z,
                };
                self.prefix
                    .apply_state_gate(&gate, &[term.qubit])
                    .expect("Pauli gate is Clifford");
            }
            return true;
        }
        // Quarter turns (+pi/2 or -pi/2) on 1-qubit or ZZ rotations.
        if terms.len() == 1 {
            let q = terms[0].qubit;
            match (terms[0].axis, k) {
                (PauliAxis::Z, 1) => self.apply_clifford(&Gate::S, &[q]),
                (PauliAxis::Z, 3) => self.apply_clifford(&Gate::Sdg, &[q]),
                (PauliAxis::X, 1) => self.apply_clifford(&Gate::SX, &[q]),
                (PauliAxis::X, 3) => self.apply_clifford(&Gate::SXdg, &[q]),
                (PauliAxis::Y, 1) => {
                    // Ry(pi/2) = H * Z (apply Z then H).
                    self.apply_clifford(&Gate::Z, &[q]);
                    self.apply_clifford(&Gate::H, &[q]);
                }
                (PauliAxis::Y, 3) => {
                    // Ry(-pi/2) = Z * H (apply H then Z).
                    self.apply_clifford(&Gate::H, &[q]);
                    self.apply_clifford(&Gate::Z, &[q]);
                }
                _ => return false,
            }
            return true;
        }
        if terms.len() == 2 && terms[0].axis == PauliAxis::Z && terms[1].axis == PauliAxis::Z {
            let (q0, q1) = (terms[0].qubit, terms[1].qubit);
            self.apply_clifford(&Gate::Cx, &[q0, q1]);
            if k == 1 {
                self.apply_clifford(&Gate::S, &[q1]);
            } else {
                self.apply_clifford(&Gate::Sdg, &[q1]);
            }
            self.apply_clifford(&Gate::Cx, &[q0, q1]);
            return true;
        }
        false
    }

    #[inline]
    pub(super) fn apply_clifford(&mut self, gate: &Gate, targets: &[usize]) {
        self.prefix
            .apply_state_gate(gate, targets)
            .expect("Clifford gate absorbed into SignedCliffordPrefix");
    }

    /// Apply `exp(-i theta/2 * prod terms)` to `|psi> = C |phi>` using OFD when a free
    /// `|0>` anchor exists, or exact bond-2 MPO + 20-coset local-Clifford compression
    /// otherwise.
    pub(super) fn apply_pauli_rotation(&mut self, terms: &[PauliTerm], theta: f64) -> Result<()> {
        if terms.is_empty() || self.try_absorb_clifford_rotation(terms, theta) {
            return Ok(());
        }

        let twisted = self.prefix.conjugate_pauli(terms);
        let n = self.num_qubits;
        let support: Vec<usize> = (0..n)
            .filter(|&q| !matches!(twisted.pauli_at(q), PauliKind::I))
            .collect();

        if support.is_empty() {
            return Ok(());
        }

        if support.len() == 1 {
            let q = support[0];
            let neg = (twisted.phase4 & 3) == 2;
            let mat = single_qubit_pauli_rotation_matrix(twisted.pauli_at(q), neg, theta);
            self.mps.apply_single_qubit_unitary(q, &mat);
            self.normalize_product_stabilizer_site(q);
            return Ok(());
        }

        // 1. Try Optimization-Free Disentangling (OFD): find a free |0> qubit with X/Y.
        if let Some(&anchor) = support.iter().find(|&&q| {
            matches!(twisted.pauli_at(q), PauliKind::X | PauliKind::Y) && self.is_free_zero_site(q)
        }) {
            let cascade = build_xy_anchor_cascade(&twisted, anchor, n);
            // Control `anchor` is in |0>, so every controlled gate in `cascade` acts as
            // the exact identity on |phi>; only C updates as C <- C · D†.
            fold_cascade_inverse(&mut self.prefix, &cascade);
            self.ofd_count += 1;

            let reduced = self.prefix.conjugate_pauli(terms);
            debug_assert!(
                (0..n).all(|q| q == anchor || matches!(reduced.pauli_at(q), PauliKind::I)),
                "OFD did not concentrate twisted Pauli onto anchor {anchor}"
            );
            let neg = (reduced.phase4 & 3) == 2;
            let mat = single_qubit_pauli_rotation_matrix(reduced.pauli_at(anchor), neg, theta);
            self.mps.apply_single_qubit_unitary(anchor, &mat);
            self.normalize_product_stabilizer_site(anchor);
            return Ok(());
        }

        // 2. Drop any |0> qubits with Z in `twisted` since Z|0> = +|0>.
        let eff_support: Vec<usize> = support
            .into_iter()
            .filter(|&q| {
                !(matches!(twisted.pauli_at(q), PauliKind::Z) && self.is_free_zero_site(q))
            })
            .collect();

        if eff_support.is_empty() {
            return Ok(());
        }

        if eff_support.len() == 1 {
            let q = eff_support[0];
            let neg = (twisted.phase4 & 3) == 2;
            let mat = single_qubit_pauli_rotation_matrix(twisted.pauli_at(q), neg, theta);
            self.mps.apply_single_qubit_unitary(q, &mat);
            self.normalize_product_stabilizer_site(q);
            return Ok(());
        }

        // 3. Apply exact bond-2 MPO across the effective support span, then compress with
        //    20-coset local-Clifford 2-Renyi screening at every bond.
        let mut site_paulis: Vec<(usize, MpsPauliAxis)> = eff_support
            .iter()
            .map(|&q| {
                let axis = twisted
                    .pauli_at(q)
                    .to_mps_axis()
                    .expect("effective support has non-identity Pauli");
                (self.mps.site_for_qubit(q), axis)
            })
            .collect();
        site_paulis.sort_unstable_by_key(|&(site, _)| site);

        let sign = if (twisted.phase4 & 3) == 2 { -1.0 } else { 1.0 };
        let half = theta * 0.5;
        let cos_half = half.cos();
        let neg_i_sin_half = Complex64::new(0.0, -sign * half.sin());

        let (first, last) = self.mps.apply_pauli_rotation_mpo_uncompressed(
            &site_paulis,
            cos_half,
            neg_i_sin_half,
        )?;

        self.compress_and_disentangle_span(first, last)
    }

    /// Scale the MPS core by `factor` on a single site, preserving the orthogonality center.
    fn scale_state(&mut self, factor: Complex64) -> Result<()> {
        let one = Complex64::new(1.0, 0.0);
        if self.num_qubits == 0 || (factor - one).norm_sqr() <= DIAG_ZERO_TOL_SQ {
            return Ok(());
        }
        let site = self.mps.center_site().unwrap_or(0);
        let q = self.mps.logical_at_site(site);
        let zero = Complex64::new(0.0, 0.0);
        let mat = [[factor, zero], [zero, factor]];
        if (factor.norm_sqr() - 1.0).abs() <= 1e-14 {
            self.mps.apply_single_qubit_unitary(q, &mat);
            Ok(())
        } else {
            self.mps.apply_1q_matrix(q, &mat)
        }
    }

    /// Apply a diagonal 1q operator `diag(a, b) = c0*I + c1*Z_q` directly in the Clifford
    /// frame without localizing `qubit`.
    pub(super) fn apply_diagonal_1q_clifford(
        &mut self,
        qubit: usize,
        a: Complex64,
        b: Complex64,
    ) -> Result<()> {
        let c0 = (a + b) * 0.5;
        let c1 = (a - b) * 0.5;
        if c1.norm_sqr() <= DIAG_ZERO_TOL_SQ {
            return self.scale_state(c0);
        }
        if c0.norm_sqr() <= DIAG_ZERO_TOL_SQ {
            self.apply_clifford(&Gate::Z, &[qubit]);
            return self.scale_state(c1);
        }
        let twisted = self.prefix.conjugate_z(qubit);
        self.apply_diagonal_1q_twisted(qubit, &twisted, c0, c1)
    }

    fn apply_diagonal_1q_twisted(
        &mut self,
        qubit: usize,
        twisted: &SignedPauli,
        c0: Complex64,
        c1: Complex64,
    ) -> Result<()> {
        let n = self.num_qubits;
        let c_p = if (twisted.phase4 & 3) == 2 { -c1 } else { c1 };
        let support: Vec<usize> = (0..n)
            .filter(|&q| !matches!(twisted.pauli_at(q), PauliKind::I))
            .collect();

        if support.is_empty() {
            return self.scale_state(c0 + c_p);
        }

        if support.len() == 1 {
            let q = support[0];
            let mat = single_qubit_pauli_linear_matrix(twisted.pauli_at(q), c0, c_p);
            self.mps.apply_1q_matrix(q, &mat)?;
            self.normalize_product_stabilizer_site(q);
            return Ok(());
        }

        // OFD works for any linear combination c0*I + c_p*P whenever a free |0> anchor
        // carries X or Y, keeping bond dimension unchanged.
        if let Some(&anchor) = support.iter().find(|&&q| {
            matches!(twisted.pauli_at(q), PauliKind::X | PauliKind::Y) && self.is_free_zero_site(q)
        }) {
            return self.apply_diagonal_1q_ofd(qubit, twisted, anchor, c0, c1);
        }

        let eff_support: Vec<usize> = support
            .into_iter()
            .filter(|&q| {
                !(matches!(twisted.pauli_at(q), PauliKind::Z) && self.is_free_zero_site(q))
            })
            .collect();
        self.apply_diagonal_1q_on_eff(twisted, &eff_support, c0, c_p)
    }

    fn apply_diagonal_1q_ofd(
        &mut self,
        qubit: usize,
        twisted: &SignedPauli,
        anchor: usize,
        c0: Complex64,
        c1: Complex64,
    ) -> Result<()> {
        let n = self.num_qubits;
        let cascade = build_xy_anchor_cascade(twisted, anchor, n);
        fold_cascade_inverse(&mut self.prefix, &cascade);

        let reduced = self.prefix.conjugate_z(qubit);
        debug_assert!(
            (0..n).all(|q| q == anchor || matches!(reduced.pauli_at(q), PauliKind::I)),
            "OFD did not concentrate twisted Pauli onto anchor {anchor}"
        );
        let c_p_red = if (reduced.phase4 & 3) == 2 { -c1 } else { c1 };
        let mat = single_qubit_pauli_linear_matrix(reduced.pauli_at(anchor), c0, c_p_red);
        self.mps.apply_1q_matrix(anchor, &mat)?;
        self.normalize_product_stabilizer_site(anchor);
        Ok(())
    }

    fn apply_diagonal_1q_on_eff(
        &mut self,
        twisted: &SignedPauli,
        eff_support: &[usize],
        c0: Complex64,
        c_p: Complex64,
    ) -> Result<()> {
        if eff_support.is_empty() {
            return self.scale_state(c0 + c_p);
        }
        if eff_support.len() == 1 {
            let q = eff_support[0];
            let mat = single_qubit_pauli_linear_matrix(twisted.pauli_at(q), c0, c_p);
            self.mps.apply_1q_matrix(q, &mat)?;
            self.normalize_product_stabilizer_site(q);
            return Ok(());
        }

        let mut site_paulis: Vec<(usize, MpsPauliAxis)> = eff_support
            .iter()
            .map(|&q| {
                let axis = twisted
                    .pauli_at(q)
                    .to_mps_axis()
                    .expect("effective support has non-identity Pauli");
                (self.mps.site_for_qubit(q), axis)
            })
            .collect();
        site_paulis.sort_unstable_by_key(|&(site, _)| site);

        // Factor c0 = r * phase so the real coefficient r fits apply_pauli_rotation_mpo_uncompressed.
        let r = c0.norm();
        let phase = c0 / r;
        let (first, last) =
            self.mps
                .apply_pauli_rotation_mpo_uncompressed(&site_paulis, r, c_p * phase.conj())?;
        let one = Complex64::new(1.0, 0.0);
        if (phase - one).norm_sqr() > DIAG_ZERO_TOL_SQ {
            let q_first = self.mps.logical_at_site(first);
            let zero = Complex64::new(0.0, 0.0);
            self.mps
                .apply_single_qubit_unitary(q_first, &[[phase, zero], [zero, phase]]);
        }
        self.compress_and_disentangle_span(first, last)
    }

    #[inline]
    pub(super) fn is_free_zero_site(&self, q: usize) -> bool {
        is_trusted_zero_site_mps(&self.mps, q, ZERO_SITE_TOL_SQ)
    }

    #[inline]
    fn is_trusted_zero_site(&self, q: usize) -> bool {
        is_trusted_zero_site_mps(&self.mps, q, EXPECTATION_ZERO_TOL_SQ)
    }

    /// Exact `<Z_q>` evaluated in the Clifford frame, short-circuiting on `|0>` sites.
    pub(super) fn qubit_z_expectation(&self, qubit: usize) -> Result<f64> {
        let twisted = self.prefix.conjugate_z(qubit);
        let n = self.num_qubits;
        let mut factors = Vec::new();
        for q in 0..n {
            match twisted.pauli_at(q) {
                PauliKind::I => {}
                PauliKind::X | PauliKind::Y => {
                    if self.is_trusted_zero_site(q) {
                        return Ok(0.0);
                    }
                    factors.push((
                        q,
                        twisted
                            .pauli_at(q)
                            .to_mps_axis()
                            .expect("non-identity Pauli"),
                    ));
                }
                PauliKind::Z => {
                    if !self.is_trusted_zero_site(q) {
                        factors.push((q, MpsPauliAxis::Z));
                    }
                }
            }
        }
        let sign = if (twisted.phase4 & 3) == 2 { -1.0 } else { 1.0 };
        if factors.is_empty() {
            return Ok(sign);
        }
        let norm = self.mps.pauli_expectation(&[])?.re;
        if norm == 0.0 {
            return Ok(0.0);
        }
        let val = self.mps.pauli_expectation(&factors)?.re;
        Ok((sign * val / norm).clamp(-1.0, 1.0))
    }

    /// Read `P(qubit = |1>)` in the Clifford frame while positioning the MPS center when
    /// the conjugated `Z` reduces to a single MPS `Z` site.
    pub(super) fn damping_probability_clifford(&mut self, qubit: usize) -> Result<f64> {
        let twisted = self.prefix.conjugate_z(qubit);
        let neg = (twisted.phase4 & 3) == 2;
        let n = self.num_qubits;
        let mut eff = Vec::new();
        for q in 0..n {
            match twisted.pauli_at(q) {
                PauliKind::I => {}
                PauliKind::X | PauliKind::Y => {
                    if self.is_trusted_zero_site(q) {
                        return Ok(0.5);
                    }
                    eff.push(q);
                }
                PauliKind::Z => {
                    if !self.is_trusted_zero_site(q) {
                        eff.push(q);
                    }
                }
            }
        }
        if eff.is_empty() {
            return Ok(if neg { 1.0 } else { 0.0 });
        }
        if eff.len() == 1 && matches!(twisted.pauli_at(eff[0]), PauliKind::Z) {
            let p1_mps = crate::backend::sealed::Sealed::damping_probability(&mut self.mps, eff[0])
                .expect("MpsBackend implements damping_probability")?;
            return Ok((if neg { 1.0 - p1_mps } else { p1_mps }).clamp(0.0, 1.0));
        }
        let factors: Vec<(usize, MpsPauliAxis)> = eff
            .iter()
            .map(|&q| {
                (
                    q,
                    twisted
                        .pauli_at(q)
                        .to_mps_axis()
                        .expect("effective support has non-identity Pauli"),
                )
            })
            .collect();
        let norm = self.mps.pauli_expectation(&[])?.re;
        let z = if norm == 0.0 {
            0.0
        } else {
            let sign = if neg { -1.0 } else { 1.0 };
            (sign * self.mps.pauli_expectation(&factors)?.re / norm).clamp(-1.0, 1.0)
        };
        Ok((0.5 * (1.0 - z)).clamp(0.0, 1.0))
    }

    /// Read `p1 = P(qubit = |1>)` and apply the damping no-jump operator
    /// `diag(1, keep) / sqrt(1 - gamma * p1)` in one Clifford-frame pass.
    pub(super) fn damp_no_jump_clifford(
        &mut self,
        qubit: usize,
        gamma: f64,
        keep: f64,
    ) -> Option<f64> {
        let twisted = self.prefix.conjugate_z(qubit);
        let neg = (twisted.phase4 & 3) == 2;
        let n = self.num_qubits;

        let mut ofd_anchor = None;
        let mut eff = Vec::new();
        for q in 0..n {
            match twisted.pauli_at(q) {
                PauliKind::I => {}
                PauliKind::X | PauliKind::Y => {
                    if self.is_trusted_zero_site(q) {
                        ofd_anchor = Some(q);
                        break;
                    }
                    eff.push(q);
                }
                PauliKind::Z => {
                    if !self.is_trusted_zero_site(q) {
                        eff.push(q);
                    }
                }
            }
        }

        if let Some(anchor) = ofd_anchor {
            let p1 = 0.5;
            let denom = 1.0 - gamma * p1;
            if denom <= crate::circuit::noise::JUMP_EPSILON {
                return Some(p1);
            }
            let inv = 1.0 / denom.sqrt();
            let a = Complex64::new(inv, 0.0);
            let b = Complex64::new(keep * inv, 0.0);
            let c0 = (a + b) * 0.5;
            let c1 = (a - b) * 0.5;
            if c1.norm_sqr() <= DIAG_ZERO_TOL_SQ {
                self.scale_state(c0).ok()?;
            } else {
                self.apply_diagonal_1q_ofd(qubit, &twisted, anchor, c0, c1)
                    .ok()?;
            }
            return Some(p1);
        }

        if eff.is_empty() {
            let p1 = if neg { 1.0 } else { 0.0 };
            let denom = 1.0 - gamma * p1;
            if denom <= crate::circuit::noise::JUMP_EPSILON {
                return Some(p1);
            }
            if neg {
                self.scale_state(Complex64::new(keep / denom.sqrt(), 0.0))
                    .ok()?;
            }
            return Some(p1);
        }

        if eff.len() == 1 && matches!(twisted.pauli_at(eff[0]), PauliKind::Z) {
            let p1_mps =
                crate::backend::sealed::Sealed::damping_probability(&mut self.mps, eff[0])?.ok()?;
            let p1 = (if neg { 1.0 - p1_mps } else { p1_mps }).clamp(0.0, 1.0);
            let denom = 1.0 - gamma * p1;
            if denom <= crate::circuit::noise::JUMP_EPSILON {
                return Some(p1);
            }
            let inv = 1.0 / denom.sqrt();
            let (d0, d1) = if neg {
                (keep * inv, inv)
            } else {
                (inv, keep * inv)
            };
            let zero = Complex64::new(0.0, 0.0);
            self.mps
                .apply_1q_matrix(
                    eff[0],
                    &[
                        [Complex64::new(d0, 0.0), zero],
                        [zero, Complex64::new(d1, 0.0)],
                    ],
                )
                .ok()?;
            self.normalize_product_stabilizer_site(eff[0]);
            return Some(p1);
        }

        let factors: Vec<(usize, MpsPauliAxis)> = eff
            .iter()
            .map(|&q| {
                (
                    q,
                    twisted
                        .pauli_at(q)
                        .to_mps_axis()
                        .expect("effective support has non-identity Pauli"),
                )
            })
            .collect();
        let norm = self.mps.pauli_expectation(&[]).ok()?.re;
        let z = if norm == 0.0 {
            0.0
        } else {
            let sign = if neg { -1.0 } else { 1.0 };
            (sign * self.mps.pauli_expectation(&factors).ok()?.re / norm).clamp(-1.0, 1.0)
        };
        let p1 = (0.5 * (1.0 - z)).clamp(0.0, 1.0);
        let denom = 1.0 - gamma * p1;
        if denom <= crate::circuit::noise::JUMP_EPSILON {
            return Some(p1);
        }
        let inv = 1.0 / denom.sqrt();
        let a = Complex64::new(inv, 0.0);
        let b = Complex64::new(keep * inv, 0.0);
        let c0 = (a + b) * 0.5;
        let c1 = (a - b) * 0.5;
        if c1.norm_sqr() <= DIAG_ZERO_TOL_SQ {
            self.scale_state(c0).ok()?;
            return Some(p1);
        }
        let c_p = if neg { -c1 } else { c1 };
        self.apply_diagonal_1q_on_eff(&twisted, &eff, c0, c_p)
            .ok()?;
        Some(p1)
    }

    /// Compress an uncompressed MPO span `[first..=last]` losslessly before 20-coset
    /// screening, then run scoped disentangling sweeps and normalize touched product sites.
    fn compress_and_disentangle_span(&mut self, first: usize, last: usize) -> Result<()> {
        self.mps.compress_span_exact(first, last)?;
        let (touched_lo, touched_hi) = self.disentangle_site_range(first, last)?;
        for site in touched_lo..=touched_hi {
            let q = self.mps.logical_at_site(site);
            self.normalize_product_stabilizer_site(q);
        }
        Ok(())
    }

    /// Screen all 20 cosets at MPS bond `(bond, bond + 1)` and apply the best one directly
    /// from the already-contracted two-site tensor without re-contracting.
    ///
    /// When `force_svd` is true (over-cap bond), applies identity if coset 0 wins so the
    /// bond is SVD-truncated down to `max_bond_dim`. Returns `true` when a non-identity
    /// coset strictly improved 2-Renyi purity.
    fn screen_and_apply_coset(&mut self, bond: usize, force_svd: bool) -> Result<bool> {
        if !force_svd && self.mps.bond_dim(bond) <= 1 {
            return Ok(false);
        }
        let (theta, bl, br) = self.mps.contract_two_site_for_disentangle(bond);
        let (best_idx, _, _) = screen_best_coset(theta, bl, br, &mut self.purity_scratch);
        let table = coset_table();
        if best_idx != 0 {
            let rep = &table[best_idx];
            self.mps
                .apply_adjacent_two_qubit_from_contracted_theta(Some(&rep.matrix), bond)?;
            let q0 = self.mps.logical_at_site(bond);
            let q1 = self.mps.logical_at_site(bond + 1);
            rep.fold_inverse_into(&mut self.prefix, q0, q1);
            self.coset_disentangle_count += 1;
            Ok(true)
        } else if force_svd {
            self.mps
                .apply_adjacent_two_qubit_from_contracted_theta(None, bond)?;
            Ok(false)
        } else {
            Ok(false)
        }
    }

    /// Alternate right-to-left and left-to-right 20-coset 2-Renyi disentangling sweeps
    /// scoped to bonds touching `[site_lo..=site_hi]` (and any neighbors dirtied by a
    /// coset update), returning the inclusive site span touched.
    pub(super) fn disentangle_site_range(
        &mut self,
        site_lo: usize,
        site_hi: usize,
    ) -> Result<(usize, usize)> {
        if self.num_qubits < 2 {
            return Ok((site_lo, site_hi));
        }
        let num_bonds = self.num_qubits - 1;
        let mut cur_lo = site_lo.saturating_sub(1).min(num_bonds);
        let mut cur_hi = (site_hi + 1).min(num_bonds);
        let mut touched_lo = site_lo;
        let mut touched_hi = site_hi;

        for sweep in 0..MAX_DISENTANGLE_SWEEPS {
            if cur_lo >= cur_hi {
                break;
            }
            let mut changed_lo = usize::MAX;
            let mut changed_hi = 0usize;
            if sweep % 2 == 0 {
                for bond in (cur_lo..cur_hi).rev() {
                    let force_svd = self.mps.bond_dim(bond) > self.max_bond_dim;
                    if self.screen_and_apply_coset(bond, force_svd)? {
                        changed_lo = changed_lo.min(bond);
                        changed_hi = changed_hi.max(bond);
                    }
                }
            } else {
                for bond in cur_lo..cur_hi {
                    let force_svd = self.mps.bond_dim(bond) > self.max_bond_dim;
                    if self.screen_and_apply_coset(bond, force_svd)? {
                        changed_lo = changed_lo.min(bond);
                        changed_hi = changed_hi.max(bond);
                    }
                }
            }
            if changed_lo == usize::MAX {
                break;
            }
            touched_lo = touched_lo.min(changed_lo);
            touched_hi = touched_hi.max(changed_hi + 1);
            cur_lo = changed_lo.saturating_sub(1);
            cur_hi = (changed_hi + 2).min(num_bonds);
        }
        Ok((touched_lo, touched_hi))
    }

    /// If `qubit`'s MPS site is unentangled (`bond_left == bond_right == 1`) and holds a
    /// single-qubit stabilizer state (`|1>`, `|+>`, `|->`, `|+i>`, `|-i>`), fold a local
    /// Clifford into `self.prefix` so the site returns to `|0>` as a free OFD anchor.
    pub(super) fn normalize_product_stabilizer_site(&mut self, qubit: usize) {
        let Some([a0, a1]) = self.mps.site_product_vector(qubit) else {
            return;
        };
        let n0 = a0.norm_sqr();
        let n1 = a1.norm_sqr();
        let total = n0 + n1;
        if total <= 1e-30 || n1 <= ZERO_SITE_TOL_SQ * total {
            return;
        }
        if n0 <= ZERO_SITE_TOL_SQ * total {
            // |1> -> X|1> = |0>; fold X right into C.
            self.mps
                .apply_single_qubit_unitary(qubit, &Gate::X.matrix_2x2());
            self.prefix
                .fold_right_state_gate(&Gate::X, &[qubit])
                .expect("X is Clifford");
            return;
        }
        if (n0 - n1).abs() > STAB_STATE_TOL * total {
            return;
        }
        let ratio = a1 / a0;
        let gates: &[Gate] = if (ratio - Complex64::new(1.0, 0.0)).norm() < STAB_STATE_TOL {
            // |+>: H|+> = |0>
            &[Gate::H]
        } else if (ratio - Complex64::new(-1.0, 0.0)).norm() < STAB_STATE_TOL {
            // |->: X H |-> = |0>
            &[Gate::H, Gate::X]
        } else if (ratio - Complex64::new(0.0, 1.0)).norm() < STAB_STATE_TOL {
            // |+i>: H Sdg |+i> = |0>
            &[Gate::Sdg, Gate::H]
        } else if (ratio - Complex64::new(0.0, -1.0)).norm() < STAB_STATE_TOL {
            // |-i>: H S |-i> = |0>
            &[Gate::S, Gate::H]
        } else {
            return;
        };
        for g in gates {
            self.mps.apply_single_qubit_unitary(qubit, &g.matrix_2x2());
            let inv = clifford_inverse(g);
            self.prefix
                .fold_right_state_gate(&inv, &[qubit])
                .expect("local stabilizer normalization gate is Clifford");
        }
    }

    /// Measure logical `qubit` in the Z basis using `rng`, updating `(prefix, mps)` to
    /// the exact collapsed post-measurement state.
    pub(super) fn measure_z_with_rng(
        &mut self,
        qubit: usize,
        rng: &mut ChaCha8Rng,
    ) -> Result<bool> {
        let twisted = self.prefix.conjugate_z(qubit);
        let n = self.num_qubits;
        let support: Vec<usize> = (0..n)
            .filter(|&q| !matches!(twisted.pauli_at(q), PauliKind::I))
            .collect();

        // 1. Free-qubit OFD measurement: zero MPS operations and zero bond growth.
        if let Some(&anchor) = support.iter().find(|&&q| {
            matches!(twisted.pauli_at(q), PauliKind::X | PauliKind::Y) && self.is_free_zero_site(q)
        }) {
            let cascade = build_xy_anchor_cascade(&twisted, anchor, n);
            fold_cascade_inverse(&mut self.prefix, &cascade);

            let reduced = self.prefix.conjugate_z(qubit);
            let axis = reduced.pauli_at(anchor);
            let neg = (reduced.phase4 & 3) == 2;
            let outcome: bool = rng.random();
            let eig_neg = outcome ^ neg;

            // Fold the single-qubit Clifford preparing the collapsed eigenstate from |0>
            // right into C so `anchor` stays in |0>.
            match (axis, eig_neg) {
                (PauliKind::X, false) => {
                    self.prefix
                        .fold_right_state_gate(&Gate::H, &[anchor])
                        .expect("H is Clifford");
                }
                (PauliKind::X, true) => {
                    self.prefix
                        .fold_right_state_gate(&Gate::H, &[anchor])
                        .expect("H is Clifford");
                    self.prefix
                        .fold_right_state_gate(&Gate::X, &[anchor])
                        .expect("X is Clifford");
                }
                (PauliKind::Y, false) => {
                    self.prefix
                        .fold_right_state_gate(&Gate::S, &[anchor])
                        .expect("S is Clifford");
                    self.prefix
                        .fold_right_state_gate(&Gate::H, &[anchor])
                        .expect("H is Clifford");
                }
                (PauliKind::Y, true) => {
                    self.prefix
                        .fold_right_state_gate(&Gate::S, &[anchor])
                        .expect("S is Clifford");
                    self.prefix
                        .fold_right_state_gate(&Gate::H, &[anchor])
                        .expect("H is Clifford");
                    self.prefix
                        .fold_right_state_gate(&Gate::X, &[anchor])
                        .expect("X is Clifford");
                }
                _ => unreachable!("OFD anchor carries X or Y"),
            }
            return Ok(outcome);
        }

        // 2. Drop any |0> qubits with Z in `twisted`.
        let mut eff: Vec<usize> = support
            .into_iter()
            .filter(|&q| {
                !(matches!(twisted.pauli_at(q), PauliKind::Z) && self.is_free_zero_site(q))
            })
            .collect();

        if eff.is_empty() {
            return Ok((twisted.phase4 & 3) == 2);
        }

        // 3. Concentrate `eff` onto its median site with local Clifford + nearest-neighbor
        //    CNOT ladder, then project and collapse back to |0>.
        eff.sort_unstable_by_key(|&q| self.mps.site_for_qubit(q));
        let mut site_lo = self.mps.site_for_qubit(eff[0]);
        let mut site_hi = self.mps.site_for_qubit(*eff.last().unwrap());
        let anchor_pos = eff.len() / 2;
        let anchor = eff[anchor_pos];

        let mut cascade: Vec<(Gate, SmallVec<[usize; 4]>)> = Vec::with_capacity(eff.len() * 2);
        for &q in &eff {
            match twisted.pauli_at(q) {
                PauliKind::X => cascade.push((Gate::H, SmallVec::from_slice(&[q]))),
                PauliKind::Y => {
                    cascade.push((Gate::Sdg, SmallVec::from_slice(&[q])));
                    cascade.push((Gate::H, SmallVec::from_slice(&[q])));
                }
                PauliKind::Z | PauliKind::I => {}
            }
        }
        for i in 0..anchor_pos {
            cascade.push((Gate::Cx, SmallVec::from_slice(&[eff[i], eff[i + 1]])));
        }
        for i in (anchor_pos + 1..eff.len()).rev() {
            cascade.push((Gate::Cx, SmallVec::from_slice(&[eff[i], eff[i - 1]])));
        }

        for (gate, targets) in &cascade {
            self.mps.apply(&Instruction::Gate {
                gate: gate.clone(),
                targets: targets.clone(),
            })?;
            let inv = clifford_inverse(gate);
            self.prefix
                .fold_right_state_gate(&inv, targets)
                .expect("measurement ladder contains only Clifford gates");
        }

        let invert_sign = (twisted.phase4 & 3) == 2;
        let (outcome, mps_was_one) =
            self.mps
                .sample_and_collapse_to_zero(anchor, rng, invert_sign)?;
        if mps_was_one {
            self.prefix
                .fold_right_state_gate(&Gate::X, &[anchor])
                .expect("X is Clifford");
        }

        if eff.len() >= 2 && self.mps.current_max_bond_dim() > 1 {
            for &q in &eff {
                let s = self.mps.site_for_qubit(q);
                site_lo = site_lo.min(s);
                site_hi = site_hi.max(s);
            }
            let (touched_lo, touched_hi) = self.disentangle_site_range(site_lo, site_hi)?;
            for site in touched_lo..=touched_hi {
                let q = self.mps.logical_at_site(site);
                self.normalize_product_stabilizer_site(q);
            }
        }
        Ok(outcome)
    }

    /// ZYZ Euler decomposition of any single-qubit unitary `U = e^{i alpha} Rz(phi) Ry(theta) Rz(lam)`,
    /// applied through the CAMPS Pauli-rotation path.
    pub(super) fn apply_1q_unitary_zyz(
        &mut self,
        qubit: usize,
        u: &[[Complex64; 2]; 2],
    ) -> Result<()> {
        let (_, phi, theta, lam) = zyz_angles(u);
        if lam.abs() > 1e-15 {
            self.apply_pauli_rotation(&[PauliTerm::z(qubit)], lam)?;
        }
        if theta.abs() > 1e-15 {
            self.apply_pauli_rotation(&[PauliTerm::y(qubit)], theta)?;
        }
        if phi.abs() > 1e-15 {
            self.apply_pauli_rotation(&[PauliTerm::z(qubit)], phi)?;
        }
        Ok(())
    }

    /// Barenco ABC decomposition of controlled-`U` on `(ctrl, tgt)` into two CNOTs and
    /// single-qubit rotations, preserving the Clifford frame.
    pub(super) fn apply_cu_abc(
        &mut self,
        ctrl: usize,
        tgt: usize,
        u: &[[Complex64; 2]; 2],
    ) -> Result<()> {
        let (alpha, phi, theta, lam) = zyz_angles(u);
        let c_angle = 0.5 * (lam - phi);
        if c_angle.abs() > 1e-15 {
            self.apply_pauli_rotation(&[PauliTerm::z(tgt)], c_angle)?;
        }
        self.apply_clifford(&Gate::Cx, &[ctrl, tgt]);
        let b_z = -0.5 * (phi + lam);
        if b_z.abs() > 1e-15 {
            self.apply_pauli_rotation(&[PauliTerm::z(tgt)], b_z)?;
        }
        let b_y = -0.5 * theta;
        if b_y.abs() > 1e-15 {
            self.apply_pauli_rotation(&[PauliTerm::y(tgt)], b_y)?;
        }
        self.apply_clifford(&Gate::Cx, &[ctrl, tgt]);
        let a_y = 0.5 * theta;
        if a_y.abs() > 1e-15 {
            self.apply_pauli_rotation(&[PauliTerm::y(tgt)], a_y)?;
        }
        if phi.abs() > 1e-15 {
            self.apply_pauli_rotation(&[PauliTerm::z(tgt)], phi)?;
        }
        if alpha.abs() > 1e-15 {
            self.apply_pauli_rotation(&[PauliTerm::z(ctrl)], alpha)?;
        }
        Ok(())
    }

    /// Localize `targets` in `self.prefix` onto the same MPS qubits and apply `gate`
    /// directly to `self.mps`, followed by scoped 20-coset disentangling.
    pub(super) fn apply_localized_on_mps(&mut self, gate: &Gate, targets: &[usize]) -> Result<()> {
        let localize_ops = self.prefix.localize_qubits(targets);
        let mut site_lo = usize::MAX;
        let mut site_hi = 0usize;
        for (g, t) in localize_ops {
            for &q in &t {
                let s = self.mps.site_for_qubit(q);
                site_lo = site_lo.min(s);
                site_hi = site_hi.max(s);
            }
            self.mps.apply(&Instruction::Gate {
                gate: g,
                targets: t.clone(),
            })?;
            for &q in &t {
                let s = self.mps.site_for_qubit(q);
                site_lo = site_lo.min(s);
                site_hi = site_hi.max(s);
            }
        }
        for &q in targets {
            let s = self.mps.site_for_qubit(q);
            site_lo = site_lo.min(s);
            site_hi = site_hi.max(s);
        }
        self.mps.apply(&Instruction::Gate {
            gate: gate.clone(),
            targets: SmallVec::from_slice(targets),
        })?;
        for &q in targets {
            let s = self.mps.site_for_qubit(q);
            site_lo = site_lo.min(s);
            site_hi = site_hi.max(s);
        }
        if site_lo <= site_hi {
            let (touched_lo, touched_hi) = if self.mps.current_max_bond_dim() > 1 {
                self.disentangle_site_range(site_lo, site_hi)?
            } else {
                (site_lo, site_hi)
            };
            for site in touched_lo..=touched_hi {
                let q = self.mps.logical_at_site(site);
                self.normalize_product_stabilizer_site(q);
            }
        }
        Ok(())
    }

    /// Localize `qubit` and apply a general non-diagonal 2x2 Kraus matrix directly on the
    /// MPS, followed by scoped 20-coset disentangling.
    pub(super) fn apply_localized_1q_matrix(
        &mut self,
        qubit: usize,
        matrix: &[[Complex64; 2]; 2],
    ) -> Result<()> {
        let localize_ops = self.prefix.localize_qubits(&[qubit]);
        let mut site_lo = self.mps.site_for_qubit(qubit);
        let mut site_hi = site_lo;
        for (g, t) in localize_ops {
            for &q in &t {
                let s = self.mps.site_for_qubit(q);
                site_lo = site_lo.min(s);
                site_hi = site_hi.max(s);
            }
            self.mps.apply(&Instruction::Gate {
                gate: g,
                targets: t.clone(),
            })?;
            for &q in &t {
                let s = self.mps.site_for_qubit(q);
                site_lo = site_lo.min(s);
                site_hi = site_hi.max(s);
            }
        }
        let s = self.mps.site_for_qubit(qubit);
        site_lo = site_lo.min(s);
        site_hi = site_hi.max(s);
        self.mps.apply_1q_matrix(qubit, matrix)?;
        let (touched_lo, touched_hi) = if self.mps.current_max_bond_dim() > 1 {
            self.disentangle_site_range(site_lo, site_hi)?
        } else {
            (site_lo, site_hi)
        };
        for site in touched_lo..=touched_hi {
            let q = self.mps.logical_at_site(site);
            self.normalize_product_stabilizer_site(q);
        }
        Ok(())
    }

    /// Sample one computational-basis shot into `shot_words` using reusable per-worker
    /// `ws`, updating only the remaining `inv_z` rows and skipping disentangling sweeps
    /// on the throwaway shot state.
    pub(super) fn sample_one_shot(
        &self,
        initial_zero_sites: &[bool],
        ws: &mut SamplingWorkspace,
        rng: &mut ChaCha8Rng,
        shot_words: &mut [u64],
    ) -> Result<()> {
        let n = self.num_qubits;
        for (dst, src) in ws.z_rows.iter_mut().zip(&self.prefix.inv_z) {
            dst.copy_from(src);
        }
        let mut mps_dirty = false;

        for q in 0..n {
            let is_last = q + 1 == n;
            ws.support.clear();
            for j in 0..n {
                if !matches!(ws.z_rows[q].pauli_at(j), PauliKind::I) {
                    ws.support.push(j);
                }
            }

            let is_zero = |j: usize, mps_dirty: bool, mps: &Option<MpsBackend>| -> bool {
                if mps_dirty {
                    is_trusted_zero_site_mps(
                        mps.as_ref().expect("mps initialized when dirty"),
                        j,
                        ZERO_SITE_TOL_SQ,
                    )
                } else {
                    initial_zero_sites[j]
                }
            };

            // 1. Free-qubit OFD measurement: zero MPS ops and zero bond growth.
            if let Some(&anchor) = ws.support.iter().find(|&&j| {
                matches!(ws.z_rows[q].pauli_at(j), PauliKind::X | PauliKind::Y)
                    && is_zero(j, mps_dirty, &ws.mps)
            }) {
                let outcome: bool = if is_last {
                    rng.random()
                } else {
                    let cascade = build_xy_anchor_cascade(&ws.z_rows[q], anchor, n);
                    for row in &mut ws.z_rows[q..] {
                        for (gate, targets) in &cascade {
                            let inv = clifford_inverse(gate);
                            row.fold_right_state_gate(&inv, targets)
                                .expect("OFD cascade contains only Clifford gates");
                        }
                    }
                    let axis = ws.z_rows[q].pauli_at(anchor);
                    let neg = (ws.z_rows[q].phase4 & 3) == 2;
                    let outcome: bool = rng.random();
                    let eig_neg = outcome ^ neg;
                    let post_gates: &[Gate] = match (axis, eig_neg) {
                        (PauliKind::X, false) => &[Gate::H],
                        (PauliKind::X, true) => &[Gate::H, Gate::X],
                        (PauliKind::Y, false) => &[Gate::S, Gate::H],
                        (PauliKind::Y, true) => &[Gate::S, Gate::H, Gate::X],
                        _ => unreachable!("OFD anchor carries X or Y"),
                    };
                    for row in &mut ws.z_rows[q + 1..] {
                        for gate in post_gates {
                            row.fold_right_state_gate(gate, &[anchor])
                                .expect("OFD post-measurement gate is Clifford");
                        }
                    }
                    outcome
                };
                if outcome {
                    shot_words[q / 64] |= 1u64 << (q % 64);
                }
                continue;
            }

            // 2. Drop any |0> qubits with Z in `z_rows[q]`.
            ws.eff.clear();
            for &j in &ws.support {
                if !(matches!(ws.z_rows[q].pauli_at(j), PauliKind::Z)
                    && is_zero(j, mps_dirty, &ws.mps))
                {
                    ws.eff.push(j);
                }
            }

            if ws.eff.is_empty() {
                if (ws.z_rows[q].phase4 & 3) == 2 {
                    shot_words[q / 64] |= 1u64 << (q % 64);
                }
                continue;
            }

            if is_last {
                ws.factors.clear();
                for &j in &ws.eff {
                    let axis = ws.z_rows[q]
                        .pauli_at(j)
                        .to_mps_axis()
                        .expect("effective support has non-identity Pauli");
                    ws.factors.push((j, axis));
                }
                let mps_ref = if mps_dirty {
                    ws.mps.as_ref().expect("mps initialized when dirty")
                } else {
                    &self.mps
                };
                let norm = mps_ref.pauli_expectation(&[])?.re;
                let val = mps_ref.pauli_expectation(&ws.factors)?.re;
                let sign = if (ws.z_rows[q].phase4 & 3) == 2 {
                    -1.0
                } else {
                    1.0
                };
                let z_exp = if norm == 0.0 {
                    0.0
                } else {
                    (sign * val / norm).clamp(-1.0, 1.0)
                };
                let p1 = (0.5 * (1.0 - z_exp)).clamp(0.0, 1.0);
                if rng.random::<f64>() < p1 {
                    shot_words[q / 64] |= 1u64 << (q % 64);
                }
                continue;
            }

            // 3. Lazily copy MPS state for this shot and collapse onto |0> without
            //    disentangling sweeps on the throwaway state.
            let mps = if mps_dirty {
                ws.mps.as_mut().expect("mps initialized when dirty")
            } else {
                mps_dirty = true;
                match ws.mps.as_mut() {
                    Some(existing) => {
                        existing.copy_state_from(&self.mps);
                        existing
                    }
                    None => ws.mps.insert(self.mps.clone()),
                }
            };

            ws.eff.sort_unstable_by_key(|&j| mps.site_for_qubit(j));
            let anchor_pos = ws.eff.len() / 2;
            let anchor = ws.eff[anchor_pos];

            ws.cascade.clear();
            for &j in &ws.eff {
                match ws.z_rows[q].pauli_at(j) {
                    PauliKind::X => ws.cascade.push((Gate::H, SmallVec::from_slice(&[j]))),
                    PauliKind::Y => {
                        ws.cascade.push((Gate::Sdg, SmallVec::from_slice(&[j])));
                        ws.cascade.push((Gate::H, SmallVec::from_slice(&[j])));
                    }
                    PauliKind::Z | PauliKind::I => {}
                }
            }
            for i in 0..anchor_pos {
                ws.cascade
                    .push((Gate::Cx, SmallVec::from_slice(&[ws.eff[i], ws.eff[i + 1]])));
            }
            for i in (anchor_pos + 1..ws.eff.len()).rev() {
                ws.cascade
                    .push((Gate::Cx, SmallVec::from_slice(&[ws.eff[i], ws.eff[i - 1]])));
            }

            for (gate, targets) in &ws.cascade {
                mps.apply(&Instruction::Gate {
                    gate: gate.clone(),
                    targets: targets.clone(),
                })?;
            }
            for row in &mut ws.z_rows[q + 1..] {
                for (gate, targets) in &ws.cascade {
                    let inv = clifford_inverse(gate);
                    row.fold_right_state_gate(&inv, targets)
                        .expect("measurement ladder contains only Clifford gates");
                }
            }

            let invert_sign = (ws.z_rows[q].phase4 & 3) == 2;
            let (outcome, mps_was_one) =
                mps.sample_and_collapse_to_zero(anchor, rng, invert_sign)?;
            if mps_was_one {
                for row in &mut ws.z_rows[q + 1..] {
                    row.fold_right_x(anchor);
                }
            }
            if outcome {
                shot_words[q / 64] |= 1u64 << (q % 64);
            }
        }
        Ok(())
    }
}

/// Reusable per-worker scratch state for [`CampsBackend::sample_basis_states_sequential`].
pub(super) struct SamplingWorkspace {
    z_rows: Vec<SignedPauli>,
    mps: Option<MpsBackend>,
    support: Vec<usize>,
    eff: Vec<usize>,
    cascade: Vec<(Gate, SmallVec<[usize; 4]>)>,
    factors: Vec<(usize, MpsPauliAxis)>,
}

impl SamplingWorkspace {
    pub(super) fn new(backend: &CampsBackend) -> Self {
        let n = backend.num_qubits;
        Self {
            z_rows: backend.prefix.inv_z.clone(),
            mps: None,
            support: Vec::with_capacity(n),
            eff: Vec::with_capacity(n),
            cascade: Vec::with_capacity(n * 2),
            factors: Vec::with_capacity(n),
        }
    }
}

/// Return `true` only when `mps` has a valid orthogonality center or `q` is an
/// unentangled product site, and `q`'s `|1>` slice vanishes within `tol_sq`.
/// Without canonical gauge or trivial bonds, an un-reorthogonalized `apply_1q_matrix`
/// on another site can leave skewed bond norms that mask non-zero `|1>` weight.
#[inline]
pub(super) fn is_trusted_zero_site_mps(mps: &MpsBackend, q: usize, tol_sq: f64) -> bool {
    (mps.center_site().is_some() || mps.site_product_vector(q).is_some())
        && mps.is_site_strictly_zero(q, tol_sq)
}

/// Decompose a 2x2 unitary `U` into `(alpha, phi, theta, lam)` such that
/// `U = e^{i alpha} Rz(phi) Ry(theta) Rz(lam)` with exact global phase.
pub(super) fn zyz_angles(u: &[[Complex64; 2]; 2]) -> (f64, f64, f64, f64) {
    let det = u[0][0] * u[1][1] - u[0][1] * u[1][0];
    let alpha = 0.5 * det.arg();
    let inv_phase = Complex64::from_polar(1.0, -alpha);
    let a = u[0][0] * inv_phase;
    let b = u[1][0] * inv_phase;
    let abs_a = a.norm();
    let abs_b = b.norm();
    let theta = 2.0 * abs_b.atan2(abs_a);
    let (phi, lam) = if abs_b < 1e-14 {
        (-2.0 * a.arg(), 0.0)
    } else if abs_a < 1e-14 {
        (2.0 * b.arg(), 0.0)
    } else {
        let arg_a = a.arg();
        let arg_b = b.arg();
        (arg_b - arg_a, -arg_b - arg_a)
    };
    // Wrap into (-pi, pi] and track full 2*pi turns removed. Because
    // Rz(x - 2*pi*k) = (-1)^k Rz(x), an odd total turn count flips the sign of
    // Rz(phi) Ry(theta) Rz(lam) and must shift alpha by pi.
    let wrap_angle = |x: f64| -> (f64, i64) {
        let mut turns = (x / TAU).round() as i64;
        let mut w = x - (turns as f64) * TAU;
        if w <= -PI {
            w += TAU;
            turns -= 1;
        } else if w > PI {
            w -= TAU;
            turns += 1;
        }
        (w, turns)
    };
    let (phi_w, phi_turns) = wrap_angle(phi);
    let (lam_w, lam_turns) = wrap_angle(lam);
    let alpha_shifted = if ((phi_turns + lam_turns) & 1) != 0 {
        alpha + PI
    } else {
        alpha
    };
    let (alpha_w, _) = wrap_angle(alpha_shifted);
    (alpha_w, phi_w, theta, lam_w)
}
