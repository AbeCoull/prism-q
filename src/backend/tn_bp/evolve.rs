//! Gate evolution, reduced-QR two-site updates, and measurement collapse for TN-BP.

use num_complex::Complex64;
use rand::RngExt;

use super::bp::refresh_local_messages;
use super::linalg::{
    ONE, ZERO, apply_leg_matrix, hermitian_psd_sqrt_and_inv, move_last_to_leg, move_leg_to_last,
    unitary_2x2_sqrt,
};
use super::{BondEdge, NeighborLeg, TensorNetworkBpBackend};
use crate::backend::gemm::gemm_tn;
use crate::backend::mps::{scratch_slice, svd_with_workspace, truncated_svd_rank};
use crate::backend::{Backend, NORM_CLAMP_MIN, measurement_inv_norm, workspace_allocation_error};
use crate::circuit::{QftTextbookStep, pauli_rotation_lowering, qft_textbook_steps};
use crate::error::{PrismError, Result};
use crate::gates::{Gate, adjoint_2x2, cu_matrix_4x4, swap_qubit_order_4x4};

/// Relative eigenvalue regularization floor for `R = sqrt(M)` / `R^{-1}` during
/// truncating two-site updates (`cond(R) <= 1e6`).
const ENV_SQRT_REG: f64 = 1e-12;

impl TensorNetworkBpBackend {
    pub(super) fn dispatch_gate(&mut self, gate: &Gate, targets: &[usize]) -> Result<()> {
        match gate {
            Gate::Id => Ok(()),
            Gate::X
            | Gate::Y
            | Gate::Z
            | Gate::H
            | Gate::S
            | Gate::Sdg
            | Gate::T
            | Gate::Tdg
            | Gate::SX
            | Gate::SXdg
            | Gate::Rx(_)
            | Gate::Ry(_)
            | Gate::Rz(_)
            | Gate::P(_)
            | Gate::Fused(_) => {
                let mat = gate.matrix_2x2();
                self.apply_1q_inner(targets[0], &mat, true);
                Ok(())
            }
            Gate::Cx | Gate::Cz | Gate::Swap | Gate::Rzz(_) | Gate::Cu(_) | Gate::Fused2q(_) => {
                let mat = gate.matrix_4x4();
                self.apply_2q_inner(targets[0], targets[1], &mat)
            }
            Gate::MultiFused(data) => {
                for &(qubit, mat) in data.gates() {
                    self.apply_1q_inner(qubit, &mat, true);
                }
                Ok(())
            }
            Gate::Multi2q(data) => {
                for &(q0, q1, mat) in data.gates() {
                    self.apply_2q_inner(q0, q1, &mat)?;
                }
                Ok(())
            }
            Gate::BatchRzz(data) => {
                for &(q0, q1, theta) in data.edges() {
                    let mat = Gate::Rzz(theta).matrix_4x4();
                    self.apply_2q_inner(q0, q1, &mat)?;
                }
                Ok(())
            }
            Gate::BatchPhase(data) => {
                let ctrl = targets[0];
                for &(targ, phase) in data.phases() {
                    let u = [[ONE, ZERO], [ZERO, phase]];
                    let mat = cu_matrix_4x4(&u);
                    self.apply_2q_inner(ctrl, targ, &mat)?;
                }
                Ok(())
            }
            Gate::DiagonalBatch(data) => {
                for entry in data.entries() {
                    if let Some((q, mat)) = entry.as_1q_matrix() {
                        self.apply_1q_inner(q, &mat, true);
                    } else if let Some((q0, q1, mat)) = entry.as_2q_matrix() {
                        self.apply_2q_inner(q0, q1, &mat)?;
                    }
                }
                Ok(())
            }
            Gate::Mcu(data) => {
                if targets.len() == 3 {
                    let c0 = targets[0];
                    let c1 = targets[1];
                    let t = targets[2];
                    let v = unitary_2x2_sqrt(data.mat());
                    let v_dag = adjoint_2x2(&v);
                    let cv = cu_matrix_4x4(&v);
                    let cv_dag = cu_matrix_4x4(&v_dag);
                    let cx = Gate::Cx.matrix_4x4();
                    self.apply_2q_inner(c1, t, &cv)?;
                    self.apply_2q_inner(c0, c1, &cx)?;
                    self.apply_2q_inner(c1, t, &cv_dag)?;
                    self.apply_2q_inner(c0, c1, &cx)?;
                    self.apply_2q_inner(c0, t, &cv)?;
                    Ok(())
                } else {
                    Err(PrismError::BackendUnsupported {
                        backend: self.name().into(),
                        operation: format!("{}-qubit multi-controlled gate", targets.len()),
                    })
                }
            }
            Gate::Unitary(data) => match data.num_qubits() {
                1 => {
                    let m = data.matrix();
                    let mat = [[m[0], m[1]], [m[2], m[3]]];
                    self.apply_1q_inner(targets[0], &mat, true);
                    Ok(())
                }
                2 => {
                    let m = data.matrix();
                    let mut mat = [[ZERO; 4]; 4];
                    for (r, row) in mat.iter_mut().enumerate() {
                        row.copy_from_slice(&m[r * 4..(r + 1) * 4]);
                    }
                    self.apply_2q_inner(targets[0], targets[1], &mat)
                }
                k => Err(PrismError::BackendUnsupported {
                    backend: self.name().into(),
                    operation: format!("{k}-qubit dense unitary gate"),
                }),
            },
            Gate::QftBlock {
                start,
                num,
                inverse,
                swaps,
                big_endian,
            } => {
                for step in qft_textbook_steps(
                    usize::from(*start),
                    usize::from(*num),
                    *inverse,
                    *swaps,
                    *big_endian,
                ) {
                    match step {
                        QftTextbookStep::Hadamard(q) => {
                            let h = Gate::H.matrix_2x2();
                            self.apply_1q_inner(q, &h, true);
                        }
                        QftTextbookStep::CPhase {
                            control,
                            target,
                            theta,
                        } => {
                            let phase = Complex64::from_polar(1.0, theta);
                            let mat = cu_matrix_4x4(&[[ONE, ZERO], [ZERO, phase]]);
                            self.apply_2q_inner(control, target, &mat)?;
                        }
                        QftTextbookStep::Swap(a, b) => {
                            let sw = Gate::Swap.matrix_4x4();
                            self.apply_2q_inner(a, b, &sw)?;
                        }
                    }
                }
                Ok(())
            }
            Gate::PauliRot(data) => {
                let mut status = Ok(());
                pauli_rotation_lowering(data.theta(), targets, data.axes(), |g, t| {
                    if status.is_ok() {
                        status = self.dispatch_gate(&g, t);
                    }
                });
                status
            }
            Gate::MultiPauliRot(data) => {
                let mut rot_targets = smallvec::SmallVec::<[usize; 8]>::new();
                let mut rot_axes =
                    smallvec::SmallVec::<[crate::sim::unified_pauli::PauliAxis; 8]>::new();
                for &(xmask, zmask, theta) in data.rotations() {
                    rot_targets.clear();
                    rot_axes.clear();
                    let mut rest = xmask | zmask;
                    while rest != 0 {
                        let q = rest.trailing_zeros() as usize;
                        rest &= rest - 1;
                        rot_targets.push(q);
                        rot_axes.push(match ((xmask >> q) & 1, (zmask >> q) & 1) {
                            (1, 1) => crate::sim::unified_pauli::PauliAxis::Y,
                            (1, _) => crate::sim::unified_pauli::PauliAxis::X,
                            _ => crate::sim::unified_pauli::PauliAxis::Z,
                        });
                    }
                    let mut status = Ok(());
                    pauli_rotation_lowering(theta, &rot_targets, &rot_axes, |g, t| {
                        if status.is_ok() {
                            status = self.dispatch_gate(&g, t);
                        }
                    });
                    status?;
                }
                Ok(())
            }
        }
    }

    /// Apply a 2x2 operator directly to the physical index of `qubit`.
    ///
    /// Unitary 1q operators leave all incoming and outgoing BP messages invariant.
    /// Non-unitary operators (Kraus branches, projectors) mark BP state dirty.
    pub(super) fn apply_1q_inner(
        &mut self,
        qubit: usize,
        mat: &[[Complex64; 2]; 2],
        unitary: bool,
    ) {
        let site = &mut self.sites[qubit];
        let bond_prod = site.bond_prod();
        let (s0, s1) = site.data.split_at_mut(bond_prod);
        let u00 = mat[0][0];
        let u01 = mat[0][1];
        let u10 = mat[1][0];
        let u11 = mat[1][1];
        for (a, b) in s0.iter_mut().zip(s1.iter_mut()) {
            let v0 = *a;
            let v1 = *b;
            *a = u00 * v0 + u01 * v1;
            *b = u10 * v0 + u11 * v1;
        }
        if !unitary {
            let mut bp = self.bp.borrow_mut();
            bp.dirty = true;
            if !site.neighbors.is_empty() {
                refresh_local_messages(&self.sites, &mut bp, &[qubit], &mut self.bp_scratch);
            }
        }
    }

    fn ensure_edge(&mut self, q0: usize, q1: usize) -> usize {
        let key = if q0 < q1 { (q0, q1) } else { (q1, q0) };
        if let Some(&edge_id) = self.edge_map.get(&key) {
            return edge_id;
        }
        let (u, v) = key;
        let edge_id = self.edges.len();
        let slot_u = self.sites[u].neighbors.len();
        let slot_v = self.sites[v].neighbors.len();
        self.sites[u].neighbors.push(NeighborLeg {
            edge: edge_id,
            side: 0,
        });
        self.sites[u].dims.push(1);
        self.sites[v].neighbors.push(NeighborLeg {
            edge: edge_id,
            side: 1,
        });
        self.sites[v].dims.push(1);
        self.edges.push(BondEdge {
            endpoints: [u, v],
            slots: [slot_u, slot_v],
            dim: 1,
        });
        self.edge_map.insert(key, edge_id);
        self.bp.borrow_mut().msgs.push([vec![ONE], vec![ONE]]);
        edge_id
    }

    fn check_site_workspace(&self, elems: u128) -> Result<()> {
        if elems > self.workspace_cap {
            return Err(workspace_allocation_error(
                "tn_bp",
                "two-qubit gate contraction",
                elems,
                &self.limits,
            ));
        }
        Ok(())
    }

    pub(super) fn apply_2q_inner(
        &mut self,
        q0: usize,
        q1: usize,
        mat: &[[Complex64; 4]; 4],
    ) -> Result<()> {
        assert_ne!(q0, q1, "two-qubit gate requires distinct qubits");

        // Layer-boundary BP refresh (LocalPlusLayer): when a gate overlaps the current
        // layer and any bond has reached the truncation regime, run a full BP sweep.
        if (self.layer_touched[q0] || self.layer_touched[q1]) && self.layer_2q_count > 0 {
            if self.bond_high_water * 4 > self.max_bond_dim && self.bp.borrow().dirty {
                self.run_bp_inner();
            }
            self.layer_touched.fill(false);
            self.layer_2q_count = 0;
        }
        self.layer_touched[q0] = true;
        self.layer_touched[q1] = true;
        self.layer_2q_count += 1;

        let edge_id = self.ensure_edge(q0, q1);
        let edge = self.edges[edge_id];
        let u = edge.endpoints[0];
        let v = edge.endpoints[1];
        let slot_u = edge.slots[0];
        let slot_v = edge.slots[1];
        let chi_old = edge.dim;

        let gate_mat = if q0 == u && q1 == v {
            *mat
        } else {
            swap_qubit_order_4x4(mat)
        };

        let d_u = self.sites[u].bond_prod() / chi_old;
        let d_v = self.sites[v].bond_prod() / chi_old;
        let r_u_bound = d_u.min(2 * chi_old);
        let r_v_bound = d_v.min(2 * chi_old);
        let may_truncate = (2 * r_u_bound).min(2 * r_v_bound) > self.max_bond_dim;

        // Before the very first truncating gate, run a full BP sweep so external
        // environments are converged rather than carrying unsaturated initial values.
        if may_truncate && !self.bp_swept_for_truncation && self.bp.borrow().dirty {
            self.run_bp_inner();
            self.bp_swept_for_truncation = true;
        }

        // Compute regularized environment square roots on external legs when truncating.
        let mut env_u: Vec<(usize, Vec<Complex64>, Vec<Complex64>)> = Vec::new();
        let mut env_v: Vec<(usize, Vec<Complex64>, Vec<Complex64>)> = Vec::new();
        if may_truncate {
            let bp = self.bp.borrow();
            for (j, leg) in self.sites[u].neighbors.iter().enumerate() {
                if j == slot_u || self.sites[u].dims[j] == 1 {
                    continue;
                }
                let d_j = self.sites[u].dims[j];
                let (r_m, r_inv) =
                    hermitian_psd_sqrt_and_inv(&bp.msgs[leg.edge][1 - leg.side], d_j, ENV_SQRT_REG);
                env_u.push((j, r_m, r_inv));
            }
            for (j, leg) in self.sites[v].neighbors.iter().enumerate() {
                if j == slot_v || self.sites[v].dims[j] == 1 {
                    continue;
                }
                let d_j = self.sites[v].dims[j];
                let (r_m, r_inv) =
                    hermitian_psd_sqrt_and_inv(&bp.msgs[leg.edge][1 - leg.side], d_j, ENV_SQRT_REG);
                env_v.push((j, r_m, r_inv));
            }
        }

        let len_u = self.sites[u].data.len();
        let len_v = self.sites[v].data.len();
        let cols_u = 2 * chi_old;
        let cols_v = 2 * chi_old;

        // Absorb environment weights onto site u (if truncating) and permute slot_u last.
        let work_u = scratch_slice(&mut self.scratch_u, len_u);
        work_u.copy_from_slice(&self.sites[u].data);
        if !env_u.is_empty() {
            let tmp = scratch_slice(&mut self.scratch_tmp, len_u);
            for (j, r_m, _) in &env_u {
                let d_j = self.sites[u].dims[*j];
                let outer_bonds: usize = self.sites[u].dims[..*j].iter().product();
                let inner: usize = self.sites[u].dims[*j + 1..].iter().product();
                apply_leg_matrix(tmp, work_u, 2 * outer_bonds, d_j, inner, r_m);
                work_u.copy_from_slice(tmp);
            }
        }
        let perm_u = scratch_slice(&mut self.scratch_perm_u, len_u);
        move_leg_to_last(perm_u, work_u, &self.sites[u].dims, slot_u);

        // Pack A_u as column-major (d_u x 2*chi_old): col = s_u * chi_old + alpha.
        let a_u = scratch_slice(&mut self.scratch_a_u, d_u * cols_u);
        for su in 0..2 {
            let src_s = &perm_u[su * d_u * chi_old..(su + 1) * d_u * chi_old];
            for alpha in 0..chi_old {
                let col = su * chi_old + alpha;
                let dst_col = &mut a_u[col * d_u..(col + 1) * d_u];
                for (ext, dst) in dst_col.iter_mut().enumerate() {
                    *dst = src_s[ext * chi_old + alpha];
                }
            }
        }
        self.qr_u.factorize(a_u, d_u, cols_u);
        let r_u = self.qr_u.rank;

        // Absorb environment weights onto site v (if truncating) and permute slot_v last.
        let work_v = scratch_slice(&mut self.scratch_v, len_v);
        work_v.copy_from_slice(&self.sites[v].data);
        if !env_v.is_empty() {
            let tmp = scratch_slice(&mut self.scratch_tmp, len_v);
            for (j, r_m, _) in &env_v {
                let d_j = self.sites[v].dims[*j];
                let outer_bonds: usize = self.sites[v].dims[..*j].iter().product();
                let inner: usize = self.sites[v].dims[*j + 1..].iter().product();
                apply_leg_matrix(tmp, work_v, 2 * outer_bonds, d_j, inner, r_m);
                work_v.copy_from_slice(tmp);
            }
        }
        let perm_v = scratch_slice(&mut self.scratch_perm_v, len_v);
        move_leg_to_last(perm_v, work_v, &self.sites[v].dims, slot_v);

        // Pack A_v^H as column-major (d_v x 2*chi_old): col = s_v * chi_old + alpha.
        let a_v = scratch_slice(&mut self.scratch_a_v, d_v * cols_v);
        for sv in 0..2 {
            let src_s = &perm_v[sv * d_v * chi_old..(sv + 1) * d_v * chi_old];
            for alpha in 0..chi_old {
                let col = sv * chi_old + alpha;
                let dst_col = &mut a_v[col * d_v..(col + 1) * d_v];
                for (ext, dst) in dst_col.iter_mut().enumerate() {
                    *dst = src_s[ext * chi_old + alpha].conj();
                }
            }
        }
        self.qr_v.factorize(a_v, d_v, cols_v);
        let r_v = self.qr_v.rank;

        // Contract X_u and Y_v = R_v^H over alpha and apply the 4x4 gate into
        // column-major Theta of shape (2 * r_u) x (2 * r_v).
        let m_svd = 2 * r_u;
        let n_svd = 2 * r_v;
        let theta = scratch_slice(&mut self.scratch_theta, m_svd * n_svd);
        let x_u = &self.qr_u.r;
        let r_v_mat = &self.qr_v.r;

        for ru in 0..r_u {
            let xu0 = &x_u[ru * cols_u..ru * cols_u + chi_old];
            let xu1 = &x_u[ru * cols_u + chi_old..ru * cols_u + cols_u];
            for rv in 0..r_v {
                let rv0 = &r_v_mat[rv * cols_v..rv * cols_v + chi_old];
                let rv1 = &r_v_mat[rv * cols_v + chi_old..rv * cols_v + cols_v];
                let mut c00 = ZERO;
                let mut c01 = ZERO;
                let mut c10 = ZERO;
                let mut c11 = ZERO;
                for alpha in 0..chi_old {
                    let a0 = xu0[alpha];
                    let a1 = xu1[alpha];
                    let b0 = rv0[alpha].conj();
                    let b1 = rv1[alpha].conj();
                    c00 += a0 * b0;
                    c01 += a0 * b1;
                    c10 += a1 * b0;
                    c11 += a1 * b1;
                }
                let c = [c00, c01, c10, c11];
                for (out_idx, g_row) in gate_mat.iter().enumerate() {
                    let mut val = ZERO;
                    for (&g, &cv) in g_row.iter().zip(&c) {
                        val += g * cv;
                    }
                    let su = out_idx >> 1;
                    let sv = out_idx & 1;
                    let row = ru * 2 + su;
                    let col = sv * r_v + rv;
                    theta[col * m_svd + row] = val;
                }
            }
        }

        svd_with_workspace(&mut self.svd, theta, m_svd, n_svd);
        let chi_new = truncated_svd_rank(&self.svd.result.s, self.svd_epsilon, self.max_bond_dim);

        // Guard memory budget before resizing site tensors.
        let new_len_u = (2u128)
            .saturating_mul(d_u as u128)
            .saturating_mul(chi_new as u128);
        let new_len_v = (2u128)
            .saturating_mul(d_v as u128)
            .saturating_mul(chi_new as u128);
        self.check_site_workspace(new_len_u.max(new_len_v))?;

        let s_vals = &self.svd.result.s;
        let total_sq: f64 = s_vals.iter().map(|s| s * s).sum();
        let kept_sq: f64 = s_vals[..chi_new].iter().map(|s| s * s).sum();
        if total_sq > NORM_CLAMP_MIN && chi_new < s_vals.len() {
            let discarded_rel = ((total_sq - kept_sq) / total_sq).max(0.0);
            if discarded_rel > 0.0 {
                self.total_discarded += discarded_rel;
            }
        }

        let s_norm = kept_sq.sqrt();
        let mut sqrt_s = [0.0f64; 64];
        let mut sqrt_s_vec = Vec::new();
        let sqrt_s_slice: &mut [f64] = if chi_new <= sqrt_s.len() {
            &mut sqrt_s[..chi_new]
        } else {
            sqrt_s_vec.resize(chi_new, 0.0);
            &mut sqrt_s_vec
        };
        let mut s_sum = 0.0f64;
        if s_norm > NORM_CLAMP_MIN {
            let inv_norm = 1.0 / s_norm;
            for (g, dst) in sqrt_s_slice.iter_mut().enumerate() {
                let s_rel = s_vals[g] * inv_norm;
                *dst = s_rel.sqrt();
                s_sum += s_rel;
            }
        }

        // Reconstruct updated site u: perm_u'[su] = Q_u * (U[su] * diag(sqrt_s)).
        let new_len_u = 2 * d_u * chi_new;
        let out_perm_u = scratch_slice(&mut self.scratch_perm_u, new_len_u);
        let m_u = scratch_slice(&mut self.scratch_m_u, r_u * chi_new);
        let u_mat = &self.svd.result.u;
        let q_u = &self.qr_u.q[..d_u * r_u];
        for su in 0..2 {
            for ru in 0..r_u {
                let row = ru * 2 + su;
                for (g, &ss) in sqrt_s_slice.iter().enumerate() {
                    m_u[ru * chi_new + g] = u_mat[g * m_svd + row] * ss;
                }
            }
            let dst_su = &mut out_perm_u[su * d_u * chi_new..(su + 1) * d_u * chi_new];
            gemm_tn::<false>(dst_su, q_u, m_u, r_u, d_u, chi_new);
        }

        // Unpermute slot_u back and unabsorb R_j^{-1} if environment weights were used.
        {
            let site_u = &mut self.sites[u];
            site_u.dims[slot_u] = chi_new;
            site_u.data.resize(new_len_u, ZERO);
            move_last_to_leg(&mut site_u.data, out_perm_u, &site_u.dims, slot_u);
        }
        if !env_u.is_empty() {
            let tmp = scratch_slice(&mut self.scratch_tmp, new_len_u);
            for (j, _, r_inv) in &env_u {
                let d_j = self.sites[u].dims[*j];
                let outer_bonds: usize = self.sites[u].dims[..*j].iter().product();
                let inner: usize = self.sites[u].dims[*j + 1..].iter().product();
                apply_leg_matrix(tmp, &self.sites[u].data, 2 * outer_bonds, d_j, inner, r_inv);
                self.sites[u].data.copy_from_slice(tmp);
            }
        }

        // Reconstruct updated site v: perm_v'[sv] = conj(Q_v_dag * conj(M_v[sv])).
        let new_len_v = 2 * d_v * chi_new;
        let out_perm_v = scratch_slice(&mut self.scratch_perm_v, new_len_v);
        let m_v = scratch_slice(&mut self.scratch_m_v, r_v * chi_new);
        let vt_mat = &self.svd.result.vt;
        let q_v_dag = &self.qr_v.q[..d_v * r_v];
        for sv in 0..2 {
            for rv in 0..r_v {
                let col = sv * r_v + rv;
                for (g, &ss) in sqrt_s_slice.iter().enumerate() {
                    m_v[rv * chi_new + g] = vt_mat[g * n_svd + col] * ss;
                }
            }
            let dst_sv = &mut out_perm_v[sv * d_v * chi_new..(sv + 1) * d_v * chi_new];
            gemm_tn::<true>(dst_sv, q_v_dag, m_v, r_v, d_v, chi_new);
            for entry in dst_sv.iter_mut() {
                *entry = entry.conj();
            }
        }

        {
            let site_v = &mut self.sites[v];
            site_v.dims[slot_v] = chi_new;
            site_v.data.resize(new_len_v, ZERO);
            move_last_to_leg(&mut site_v.data, out_perm_v, &site_v.dims, slot_v);
        }
        if !env_v.is_empty() {
            let tmp = scratch_slice(&mut self.scratch_tmp, new_len_v);
            for (j, _, r_inv) in &env_v {
                let d_j = self.sites[v].dims[*j];
                let outer_bonds: usize = self.sites[v].dims[..*j].iter().product();
                let inner: usize = self.sites[v].dims[*j + 1..].iter().product();
                apply_leg_matrix(tmp, &self.sites[v].data, 2 * outer_bonds, d_j, inner, r_inv);
                self.sites[v].data.copy_from_slice(tmp);
            }
        }

        self.edges[edge_id].dim = chi_new;
        if chi_new > self.bond_high_water {
            self.bond_high_water = chi_new;
        }

        // Update messages on edge (u, v) directly from the SVD spectrum and run 1-hop
        // local refresh when in the truncating regime.
        let mut new_msg = vec![ZERO; chi_new * chi_new];
        if s_sum > NORM_CLAMP_MIN {
            let inv_sum = 1.0 / s_sum;
            for (g, &ss) in sqrt_s_slice.iter().enumerate() {
                new_msg[g * chi_new + g] = Complex64::new((ss * ss) * inv_sum, 0.0);
            }
        } else {
            let inv_chi = 1.0 / chi_new as f64;
            for g in 0..chi_new {
                new_msg[g * chi_new + g] = Complex64::new(inv_chi, 0.0);
            }
        }
        {
            let mut bp = self.bp.borrow_mut();
            bp.msgs[edge_id][0] = new_msg.clone();
            bp.msgs[edge_id][1] = new_msg;
            if may_truncate {
                refresh_local_messages(&self.sites, &mut bp, &[u, v], &mut self.bp_scratch);
            }
            bp.dirty = true;
        }
        Ok(())
    }

    pub(super) fn apply_measure(&mut self, qubit: usize, classical_bit: usize) -> Result<()> {
        let outcome = self.measure_and_collapse(qubit);
        self.classical_bits[classical_bit] = outcome;
        Ok(())
    }

    pub(super) fn apply_reset(&mut self, qubit: usize) -> Result<()> {
        let outcome = self.measure_and_collapse(qubit);
        if outcome {
            let x_mat = Gate::X.matrix_2x2();
            self.apply_1q_inner(qubit, &x_mat, true);
        }
        Ok(())
    }

    fn measure_and_collapse(&mut self, qubit: usize) -> bool {
        if self.bp.borrow().dirty {
            self.run_bp_inner();
        }
        let rho = self.site_rdm_1q_converged(qubit);
        let p1 = rho[1][1].re.clamp(0.0, 1.0);
        let outcome = self.rng.random::<f64>() < p1;
        let inv_norm = measurement_inv_norm(outcome, p1);
        let site = &mut self.sites[qubit];
        let bond_prod = site.bond_prod();
        let (s0, s1) = site.data.split_at_mut(bond_prod);
        if outcome {
            s0.fill(ZERO);
            for a in s1.iter_mut() {
                *a *= inv_norm;
            }
        } else {
            s1.fill(ZERO);
            for a in s0.iter_mut() {
                *a *= inv_norm;
            }
        }
        let has_neighbors = !self.sites[qubit].neighbors.is_empty();
        {
            let mut bp = self.bp.borrow_mut();
            bp.dirty = true;
            if has_neighbors {
                refresh_local_messages(&self.sites, &mut bp, &[qubit], &mut self.bp_scratch);
            }
        }
        outcome
    }
}
