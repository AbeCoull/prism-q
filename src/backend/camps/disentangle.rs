//! Optimization-Free Disentangling (OFD), 20-coset local-Clifford 2-Renyi sweeps,
//! and Clifford-frame Pauli rotations and measurements for [`CampsBackend`].

use std::f64::consts::{FRAC_PI_2, PI, TAU};

use num_complex::Complex64;
use rand::RngExt;
use rand_chacha::ChaCha8Rng;

use crate::backend::Backend;
use crate::backend::mps::MpsPauliAxis;
use crate::circuit::{Instruction, SmallVec};
use crate::error::Result;
use crate::gates::Gate;
use crate::qec::camps_prefix::{PauliKind, SignedCliffordPrefix, build_xy_anchor_cascade};
use crate::sim::unified_pauli::{PauliAxis, PauliTerm};

use super::CampsBackend;
use super::cosets::{coset_table, screen_best_coset};

/// Squared-weight tolerance for treating an MPS site as strictly in `|0>`.
pub(super) const ZERO_SITE_TOL_SQ: f64 = 1e-24;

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
            matches!(twisted.pauli_at(q), PauliKind::X | PauliKind::Y)
                && self.mps.is_site_strictly_zero(q, ZERO_SITE_TOL_SQ)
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
                !(matches!(twisted.pauli_at(q), PauliKind::Z)
                    && self.mps.is_site_strictly_zero(q, ZERO_SITE_TOL_SQ))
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

        // Left-to-right compression sweep: screen all 20 cosets before SVD truncation.
        for bond in first..last {
            self.screen_and_apply_coset(bond, true)?;
        }

        // Post-compression 20-coset disentangling sweeps across all entangled bonds.
        self.disentangle_entangled_bonds()?;
        for site in 0..n {
            let q = self.mps.logical_at_site(site);
            self.normalize_product_stabilizer_site(q);
        }
        Ok(())
    }

    /// Screen all 20 cosets at MPS bond `(bond, bond + 1)` and apply the best one.
    ///
    /// When `force_svd` is true (uncompressed MPO sweep), applies identity if coset 0
    /// wins so the bond is still SVD-truncated down to `max_bond_dim`. Returns `true`
    /// when a non-identity coset strictly improved 2-Renyi purity.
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
                .apply_adjacent_two_qubit_unitary(&rep.matrix, bond)?;
            let q0 = self.mps.logical_at_site(bond);
            let q1 = self.mps.logical_at_site(bond + 1);
            rep.fold_inverse_into(&mut self.prefix, q0, q1);
            self.coset_disentangle_count += 1;
            Ok(true)
        } else if force_svd {
            self.mps
                .apply_adjacent_two_qubit_unitary(&table[0].matrix, bond)?;
            Ok(false)
        } else {
            Ok(false)
        }
    }

    /// Alternate right-to-left and left-to-right 20-coset 2-Renyi disentangling sweeps
    /// over all bonds with `bond_dim > 1`, stopping once a pass finds no improvement.
    pub(super) fn disentangle_entangled_bonds(&mut self) -> Result<()> {
        if self.num_qubits < 2 {
            return Ok(());
        }
        let num_bonds = self.num_qubits - 1;
        for sweep in 0..MAX_DISENTANGLE_SWEEPS {
            let mut improved = false;
            if sweep % 2 == 0 {
                for bond in (0..num_bonds).rev() {
                    improved |= self.screen_and_apply_coset(bond, false)?;
                }
            } else {
                for bond in 0..num_bonds {
                    improved |= self.screen_and_apply_coset(bond, false)?;
                }
            }
            if !improved {
                break;
            }
        }
        Ok(())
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
            matches!(twisted.pauli_at(q), PauliKind::X | PauliKind::Y)
                && self.mps.is_site_strictly_zero(q, ZERO_SITE_TOL_SQ)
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
                !(matches!(twisted.pauli_at(q), PauliKind::Z)
                    && self.mps.is_site_strictly_zero(q, ZERO_SITE_TOL_SQ))
            })
            .collect();

        if eff.is_empty() {
            return Ok((twisted.phase4 & 3) == 2);
        }

        // 3. Concentrate `eff` onto its median site with local Clifford + nearest-neighbor
        //    CNOT ladder, then project and collapse back to |0>.
        eff.sort_unstable_by_key(|&q| self.mps.site_for_qubit(q));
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
            self.disentangle_entangled_bonds()?;
            for site in 0..n {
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
    /// directly to `self.mps`, followed by 20-coset disentangling.
    pub(super) fn apply_localized_on_mps(&mut self, gate: &Gate, targets: &[usize]) -> Result<()> {
        let localize_ops = self.prefix.localize_qubits(targets);
        for (g, t) in localize_ops {
            self.mps.apply(&Instruction::Gate {
                gate: g,
                targets: t,
            })?;
        }
        self.mps.apply(&Instruction::Gate {
            gate: gate.clone(),
            targets: SmallVec::from_slice(targets),
        })?;
        if self.mps.current_max_bond_dim() > 1 {
            self.disentangle_entangled_bonds()?;
        }
        for site in 0..self.num_qubits {
            let q = self.mps.logical_at_site(site);
            self.normalize_product_stabilizer_site(q);
        }
        Ok(())
    }
}

/// Decompose a 2x2 unitary `U` into `(alpha, phi, theta, lam)` such that
/// `U = e^{i alpha} Rz(phi) Ry(theta) Rz(lam)`.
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
    let wrap = |x: f64| {
        let w = x.rem_euclid(TAU);
        if w > PI { w - TAU } else { w }
    };
    (wrap(alpha), wrap(phi), theta, wrap(lam))
}
