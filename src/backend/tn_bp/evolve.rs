//! Gate evolution, edge-colored layer scheduling, reduced-QR two-site updates,
//! and measurement collapse for TN-BP.

use num_complex::Complex64;
use rand::RngExt;

use super::bp::{refresh_local_messages, refresh_neighborhood_messages};
use super::linalg::{
    ONE, ZERO, apply_leg_matrix, hermitian_psd_sqrt_and_inv_into, move_last_to_leg,
    move_leg_to_last, unitary_2x2_sqrt,
};
use super::{BondEdge, EnvLegScratch, NeighborLeg, TensorNetworkBpBackend};
use crate::backend::gemm::gemm_tn;
use crate::backend::mps::{scratch_slice, svd_with_workspace, truncated_svd_rank};
use crate::backend::{Backend, NORM_CLAMP_MIN, measurement_inv_norm, workspace_allocation_error};
use crate::circuit::{Instruction, QftTextbookStep, pauli_rotation_lowering, qft_textbook_steps};
use crate::error::{PrismError, Result};
use crate::gates::{Gate, adjoint_2x2, cu_matrix_4x4, swap_qubit_order_4x4};
use crate::hash::FxHashMap;

/// Relative eigenvalue regularization floor for `R = sqrt(M)` / `R^{-1}` during
/// truncating two-site updates (`cond(R) <= 1e6`).
const ENV_SQRT_REG: f64 = 1e-12;

/// Hop radius for constant-time local BP refreshes between global sweeps on overlapping
/// two-qubit gates.
const LOCAL_BP_RADIUS: usize = 2;

type Gate2qOp = (usize, usize, [[Complex64; 4]; 4]);

#[inline]
fn is_diagonal_2x2(m: &[[Complex64; 2]; 2]) -> bool {
    m[0][1].norm_sqr() <= 1e-30 && m[1][0].norm_sqr() <= 1e-30
}

#[inline]
fn is_diagonal_4x4(m: &[[Complex64; 4]; 4]) -> bool {
    for (r, row) in m.iter().enumerate() {
        for (c, &val) in row.iter().enumerate() {
            if r != c && val.norm_sqr() > 1e-30 {
                return false;
            }
        }
    }
    true
}

#[inline]
fn canonical_diag_2q(q0: usize, q1: usize, diag: [Complex64; 4]) -> (usize, usize, [Complex64; 4]) {
    if q0 < q1 {
        (q0, q1, diag)
    } else {
        (q1, q0, [diag[0], diag[2], diag[1], diag[3]])
    }
}

#[inline]
fn rzz_diag(theta: f64) -> [Complex64; 4] {
    let half = 0.5 * theta;
    let e_neg = Complex64::from_polar(1.0, -half);
    let e_pos = Complex64::from_polar(1.0, half);
    [e_neg, e_pos, e_pos, e_neg]
}

#[inline]
fn diag_4x4_matrix(diag: [Complex64; 4]) -> [[Complex64; 4]; 4] {
    [
        [diag[0], ZERO, ZERO, ZERO],
        [ZERO, diag[1], ZERO, ZERO],
        [ZERO, ZERO, diag[2], ZERO],
        [ZERO, ZERO, ZERO, diag[3]],
    ]
}

impl TensorNetworkBpBackend {
    /// Execute a slice of instructions, edge-coloring commuting diagonal 2q runs and
    /// DAG-layering general 2q runs so disjoint gates share one BP pass per layer.
    pub(super) fn apply_instructions_batched(
        &mut self,
        instructions: &[Instruction],
    ) -> Result<()> {
        let mut diag_run: Vec<(usize, usize, [Complex64; 4])> = Vec::new();
        let mut gen_run: Vec<(usize, usize, [[Complex64; 4]; 4])> = Vec::new();

        for inst in instructions {
            match inst {
                Instruction::Barrier { .. } => continue,
                Instruction::Gate { gate: Gate::Id, .. } => continue,
                Instruction::Gate {
                    gate:
                        gate @ (Gate::Z
                        | Gate::S
                        | Gate::Sdg
                        | Gate::T
                        | Gate::Tdg
                        | Gate::Rz(_)
                        | Gate::P(_)),
                    targets,
                } => {
                    // Diagonal 1q gates commute with pending diagonal 2q gates; only flush
                    // non-diagonal 2q runs.
                    if !gen_run.is_empty() {
                        self.apply_general_2q_layered(&mut gen_run)?;
                    }
                    let mat = gate.matrix_2x2();
                    self.apply_1q_inner(targets[0], &mat, true);
                    continue;
                }
                Instruction::Gate {
                    gate: Gate::Fused(mat),
                    targets,
                } if is_diagonal_2x2(mat) => {
                    if !gen_run.is_empty() {
                        self.apply_general_2q_layered(&mut gen_run)?;
                    }
                    self.apply_1q_inner(targets[0], mat, true);
                    continue;
                }
                Instruction::Gate {
                    gate: Gate::Rzz(theta),
                    targets,
                } => {
                    if !gen_run.is_empty() {
                        self.apply_general_2q_layered(&mut gen_run)?;
                    }
                    diag_run.push(canonical_diag_2q(targets[0], targets[1], rzz_diag(*theta)));
                    continue;
                }
                Instruction::Gate {
                    gate: Gate::Cz,
                    targets,
                } => {
                    if !gen_run.is_empty() {
                        self.apply_general_2q_layered(&mut gen_run)?;
                    }
                    diag_run.push(canonical_diag_2q(
                        targets[0],
                        targets[1],
                        [ONE, ONE, ONE, -ONE],
                    ));
                    continue;
                }
                Instruction::Gate {
                    gate: Gate::BatchRzz(data),
                    ..
                } => {
                    if !gen_run.is_empty() {
                        self.apply_general_2q_layered(&mut gen_run)?;
                    }
                    for &(q0, q1, theta) in data.edges() {
                        diag_run.push(canonical_diag_2q(q0, q1, rzz_diag(theta)));
                    }
                    continue;
                }
                Instruction::Gate {
                    gate: Gate::BatchPhase(data),
                    targets,
                } => {
                    if !gen_run.is_empty() {
                        self.apply_general_2q_layered(&mut gen_run)?;
                    }
                    let ctrl = targets[0];
                    for &(targ, phase) in data.phases() {
                        diag_run.push(canonical_diag_2q(ctrl, targ, [ONE, ONE, ONE, phase]));
                    }
                    continue;
                }
                Instruction::Gate {
                    gate: Gate::DiagonalBatch(data),
                    ..
                } => {
                    if !gen_run.is_empty() {
                        self.apply_general_2q_layered(&mut gen_run)?;
                    }
                    for entry in data.entries() {
                        if let Some((q, mat)) = entry.as_1q_matrix() {
                            self.apply_1q_inner(q, &mat, true);
                        } else if let Some((q0, q1, mat)) = entry.as_2q_matrix() {
                            diag_run.push(canonical_diag_2q(
                                q0,
                                q1,
                                [mat[0][0], mat[1][1], mat[2][2], mat[3][3]],
                            ));
                        }
                    }
                    continue;
                }
                Instruction::Gate {
                    gate: Gate::Cu(u),
                    targets,
                } if is_diagonal_2x2(u) => {
                    if !gen_run.is_empty() {
                        self.apply_general_2q_layered(&mut gen_run)?;
                    }
                    diag_run.push(canonical_diag_2q(
                        targets[0],
                        targets[1],
                        [ONE, ONE, u[0][0], u[1][1]],
                    ));
                    continue;
                }
                Instruction::Gate {
                    gate: Gate::Fused2q(mat),
                    targets,
                } if is_diagonal_4x4(mat) => {
                    if !gen_run.is_empty() {
                        self.apply_general_2q_layered(&mut gen_run)?;
                    }
                    diag_run.push(canonical_diag_2q(
                        targets[0],
                        targets[1],
                        [mat[0][0], mat[1][1], mat[2][2], mat[3][3]],
                    ));
                    continue;
                }
                Instruction::Gate {
                    gate: gate @ (Gate::Cx | Gate::Swap | Gate::Cu(_) | Gate::Fused2q(_)),
                    targets,
                } => {
                    if !diag_run.is_empty() {
                        self.apply_diagonal_2q_colored(&mut diag_run)?;
                    }
                    gen_run.push((targets[0], targets[1], gate.matrix_4x4()));
                    continue;
                }
                Instruction::Gate {
                    gate: Gate::Multi2q(data),
                    ..
                } => {
                    if !diag_run.is_empty() {
                        self.apply_diagonal_2q_colored(&mut diag_run)?;
                    }
                    for &(q0, q1, mat) in data.gates() {
                        gen_run.push((q0, q1, mat));
                    }
                    continue;
                }
                Instruction::Gate {
                    gate: Gate::Unitary(data),
                    targets,
                } if data.num_qubits() == 2 => {
                    let m = data.matrix();
                    let mut mat = [[ZERO; 4]; 4];
                    for (r, row) in mat.iter_mut().enumerate() {
                        row.copy_from_slice(&m[r * 4..(r + 1) * 4]);
                    }
                    if is_diagonal_4x4(&mat) {
                        if !gen_run.is_empty() {
                            self.apply_general_2q_layered(&mut gen_run)?;
                        }
                        diag_run.push(canonical_diag_2q(
                            targets[0],
                            targets[1],
                            [mat[0][0], mat[1][1], mat[2][2], mat[3][3]],
                        ));
                    } else {
                        if !diag_run.is_empty() {
                            self.apply_diagonal_2q_colored(&mut diag_run)?;
                        }
                        gen_run.push((targets[0], targets[1], mat));
                    }
                    continue;
                }
                _ => {}
            }

            if !diag_run.is_empty() {
                self.apply_diagonal_2q_colored(&mut diag_run)?;
            }
            if !gen_run.is_empty() {
                self.apply_general_2q_layered(&mut gen_run)?;
            }
            self.apply(inst)?;
        }

        if !diag_run.is_empty() {
            self.apply_diagonal_2q_colored(&mut diag_run)?;
        }
        if !gen_run.is_empty() {
            self.apply_general_2q_layered(&mut gen_run)?;
        }
        if self.bp.borrow().dirty && !self.edges.is_empty() {
            self.run_bp_inner();
        }
        Ok(())
    }

    /// Merge duplicate pairs and greedily edge-color a run of mutually commuting diagonal
    /// 2q gates into disjoint matching layers.
    fn apply_diagonal_2q_colored(
        &mut self,
        run: &mut Vec<(usize, usize, [Complex64; 4])>,
    ) -> Result<()> {
        if run.len() <= 1 {
            if let Some((u, v, diag)) = run.pop() {
                let mat = diag_4x4_matrix(diag);
                self.apply_2q_inner(u, v, &mat)?;
            }
            return Ok(());
        }

        // Merge duplicate unordered pairs (diagonal matrices commute and multiply elementwise).
        let mut merged: Vec<(usize, usize, [Complex64; 4])> = Vec::with_capacity(run.len());
        let mut pair_idx: FxHashMap<(usize, usize), usize> = FxHashMap::default();
        for (u, v, diag) in run.drain(..) {
            if let Some(&idx) = pair_idx.get(&(u, v)) {
                for (dst, &src) in merged[idx].2.iter_mut().zip(&diag) {
                    *dst *= src;
                }
            } else {
                pair_idx.insert((u, v), merged.len());
                merged.push((u, v, diag));
            }
        }

        let n = self.num_qubits;
        let mut qubit_mask = vec![0u64; n];
        let mut overflow_used: Vec<Vec<bool>> = Vec::new();
        let mut colors: Vec<Vec<(usize, usize, [Complex64; 4])>> = Vec::new();

        for (u, v, diag) in merged {
            let used = qubit_mask[u] | qubit_mask[v];
            let color = if used != u64::MAX {
                let c = (!used).trailing_zeros() as usize;
                qubit_mask[u] |= 1u64 << c;
                qubit_mask[v] |= 1u64 << c;
                c
            } else {
                let mut found = None;
                for (extra_i, flags) in overflow_used.iter_mut().enumerate() {
                    if !flags[u] && !flags[v] {
                        flags[u] = true;
                        flags[v] = true;
                        found = Some(64 + extra_i);
                        break;
                    }
                }
                match found {
                    Some(c) => c,
                    None => {
                        let mut flags = vec![false; n];
                        flags[u] = true;
                        flags[v] = true;
                        overflow_used.push(flags);
                        64 + overflow_used.len() - 1
                    }
                }
            };
            if color >= colors.len() {
                colors.resize_with(color + 1, Vec::new);
            }
            colors[color].push((u, v, diag));
        }

        for layer in colors {
            for (u, v, diag) in layer {
                let mat = diag_4x4_matrix(diag);
                self.apply_2q_inner(u, v, &mat)?;
            }
        }
        Ok(())
    }

    /// Pack a run of general (possibly non-commuting) 2q gates into maximal disjoint
    /// matching layers while preserving exact relative order on every shared qubit.
    fn apply_general_2q_layered(&mut self, run: &mut Vec<Gate2qOp>) -> Result<()> {
        if run.len() <= 1 {
            if let Some((q0, q1, mat)) = run.pop() {
                self.apply_2q_inner(q0, q1, &mat)?;
            }
            return Ok(());
        }

        let mut qubit_layer = vec![0usize; self.num_qubits];
        let mut layers: Vec<Vec<Gate2qOp>> = Vec::new();
        for (q0, q1, mat) in run.drain(..) {
            let layer = qubit_layer[q0].max(qubit_layer[q1]);
            if layer >= layers.len() {
                layers.resize_with(layer + 1, Vec::new);
            }
            layers[layer].push((q0, q1, mat));
            qubit_layer[q0] = layer + 1;
            qubit_layer[q1] = layer + 1;
        }

        for layer in layers {
            for (q0, q1, mat) in layer {
                self.apply_2q_inner(q0, q1, &mat)?;
            }
        }
        Ok(())
    }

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
                if data.gates().len() >= 2 {
                    let mut run = data.gates().to_vec();
                    self.apply_general_2q_layered(&mut run)
                } else {
                    for &(q0, q1, mat) in data.gates() {
                        self.apply_2q_inner(q0, q1, &mat)?;
                    }
                    Ok(())
                }
            }
            Gate::BatchRzz(data) => {
                if data.edges().len() >= 2 {
                    let mut run: Vec<_> = data
                        .edges()
                        .iter()
                        .map(|&(q0, q1, theta)| canonical_diag_2q(q0, q1, rzz_diag(theta)))
                        .collect();
                    self.apply_diagonal_2q_colored(&mut run)
                } else {
                    for &(q0, q1, theta) in data.edges() {
                        let mat = Gate::Rzz(theta).matrix_4x4();
                        self.apply_2q_inner(q0, q1, &mat)?;
                    }
                    Ok(())
                }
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
                let mut run = Vec::new();
                for entry in data.entries() {
                    if let Some((q, mat)) = entry.as_1q_matrix() {
                        self.apply_1q_inner(q, &mat, true);
                    } else if let Some((q0, q1, mat)) = entry.as_2q_matrix() {
                        run.push(canonical_diag_2q(
                            q0,
                            q1,
                            [mat[0][0], mat[1][1], mat[2][2], mat[3][3]],
                        ));
                    }
                }
                self.apply_diagonal_2q_colored(&mut run)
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
                let mut rot_axes = smallvec::SmallVec::<[crate::pauli::PauliAxis; 8]>::new();
                for &(xmask, zmask, theta) in data.rotations() {
                    rot_targets.clear();
                    rot_axes.clear();
                    let mut rest = xmask | zmask;
                    while rest != 0 {
                        let q = rest.trailing_zeros() as usize;
                        rest &= rest - 1;
                        rot_targets.push(q);
                        rot_axes.push(match ((xmask >> q) & 1, (zmask >> q) & 1) {
                            (1, 1) => crate::pauli::PauliAxis::Y,
                            (1, _) => crate::pauli::PauliAxis::X,
                            _ => crate::pauli::PauliAxis::Z,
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
        self.state_epoch = self.state_epoch.wrapping_add(1);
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
        self.state_epoch = self.state_epoch.wrapping_add(1);

        // Layer-boundary BP refresh: run a full sweep once a matching layer's worth of
        // gates has accumulated, or a bounded-radius O(1) local refresh when consecutive
        // non-commuting gates overlap quickly (preventing O(N^2) global sweeps).
        if (self.layer_touched[q0] || self.layer_touched[q1]) && self.layer_2q_count > 0 {
            if self.bond_high_water * 4 > self.max_bond_dim && self.bp.borrow().dirty {
                let cadence = (self.edges.len().max(self.num_qubits) / 4).max(1);
                if self.gates_since_global_bp >= cadence {
                    self.run_bp_inner();
                } else {
                    let mut bp = self.bp.borrow_mut();
                    refresh_neighborhood_messages(
                        &self.sites,
                        &self.edges,
                        &mut bp,
                        &[q0, q1],
                        LOCAL_BP_RADIUS,
                        &mut self.bp_scratch,
                    );
                }
            }
            self.layer_touched.fill(false);
            self.layer_2q_count = 0;
        }
        self.layer_touched[q0] = true;
        self.layer_touched[q1] = true;
        self.layer_2q_count += 1;
        self.gates_since_global_bp += 1;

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

        // Compute regularized environment square roots into reusable scratch buffers.
        let mut env_u_len = 0usize;
        let mut env_v_len = 0usize;
        if may_truncate {
            let bp = self.bp.borrow();
            for (j, leg) in self.sites[u].neighbors.iter().enumerate() {
                if j == slot_u || self.sites[u].dims[j] == 1 {
                    continue;
                }
                let d_j = self.sites[u].dims[j];
                let n2 = d_j * d_j;
                if env_u_len == self.env_u.len() {
                    self.env_u.push(EnvLegScratch::default());
                }
                let entry = &mut self.env_u[env_u_len];
                entry.slot = j;
                entry.r_mat.resize(n2, ZERO);
                entry.r_inv.resize(n2, ZERO);
                hermitian_psd_sqrt_and_inv_into(
                    &bp.msgs[leg.edge][1 - leg.side],
                    d_j,
                    ENV_SQRT_REG,
                    &mut self.jacobi,
                    &mut entry.r_mat[..n2],
                    &mut entry.r_inv[..n2],
                );
                env_u_len += 1;
            }
            for (j, leg) in self.sites[v].neighbors.iter().enumerate() {
                if j == slot_v || self.sites[v].dims[j] == 1 {
                    continue;
                }
                let d_j = self.sites[v].dims[j];
                let n2 = d_j * d_j;
                if env_v_len == self.env_v.len() {
                    self.env_v.push(EnvLegScratch::default());
                }
                let entry = &mut self.env_v[env_v_len];
                entry.slot = j;
                entry.r_mat.resize(n2, ZERO);
                entry.r_inv.resize(n2, ZERO);
                hermitian_psd_sqrt_and_inv_into(
                    &bp.msgs[leg.edge][1 - leg.side],
                    d_j,
                    ENV_SQRT_REG,
                    &mut self.jacobi,
                    &mut entry.r_mat[..n2],
                    &mut entry.r_inv[..n2],
                );
                env_v_len += 1;
            }
        }

        let len_u = self.sites[u].data.len();
        let len_v = self.sites[v].data.len();
        let cols_u = 2 * chi_old;
        let cols_v = 2 * chi_old;

        // Absorb environment weights onto site u (if truncating) and permute slot_u last.
        let work_u = scratch_slice(&mut self.scratch_u, len_u);
        work_u.copy_from_slice(&self.sites[u].data);
        if env_u_len > 0 {
            let tmp = scratch_slice(&mut self.scratch_tmp, len_u);
            for entry in &self.env_u[..env_u_len] {
                let j = entry.slot;
                let d_j = self.sites[u].dims[j];
                let outer_bonds: usize = self.sites[u].dims[..j].iter().product();
                let inner: usize = self.sites[u].dims[j + 1..].iter().product();
                apply_leg_matrix(
                    tmp,
                    work_u,
                    2 * outer_bonds,
                    d_j,
                    inner,
                    &entry.r_mat[..d_j * d_j],
                );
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
        if env_v_len > 0 {
            let tmp = scratch_slice(&mut self.scratch_tmp, len_v);
            for entry in &self.env_v[..env_v_len] {
                let j = entry.slot;
                let d_j = self.sites[v].dims[j];
                let outer_bonds: usize = self.sites[v].dims[..j].iter().product();
                let inner: usize = self.sites[v].dims[j + 1..].iter().product();
                apply_leg_matrix(
                    tmp,
                    work_v,
                    2 * outer_bonds,
                    d_j,
                    inner,
                    &entry.r_mat[..d_j * d_j],
                );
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
        if env_u_len > 0 {
            let tmp = scratch_slice(&mut self.scratch_tmp, new_len_u);
            for entry in &self.env_u[..env_u_len] {
                let j = entry.slot;
                let d_j = self.sites[u].dims[j];
                let outer_bonds: usize = self.sites[u].dims[..j].iter().product();
                let inner: usize = self.sites[u].dims[j + 1..].iter().product();
                apply_leg_matrix(
                    tmp,
                    &self.sites[u].data,
                    2 * outer_bonds,
                    d_j,
                    inner,
                    &entry.r_inv[..d_j * d_j],
                );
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
        if env_v_len > 0 {
            let tmp = scratch_slice(&mut self.scratch_tmp, new_len_v);
            for entry in &self.env_v[..env_v_len] {
                let j = entry.slot;
                let d_j = self.sites[v].dims[j];
                let outer_bonds: usize = self.sites[v].dims[..j].iter().product();
                let inner: usize = self.sites[v].dims[j + 1..].iter().product();
                apply_leg_matrix(
                    tmp,
                    &self.sites[v].data,
                    2 * outer_bonds,
                    d_j,
                    inner,
                    &entry.r_inv[..d_j * d_j],
                );
                self.sites[v].data.copy_from_slice(tmp);
            }
        }

        self.edges[edge_id].dim = chi_new;
        if chi_new > self.bond_high_water {
            self.bond_high_water = chi_new;
        }

        // Update messages on edge (u, v) in place from the SVD spectrum and run 1-hop
        // local refresh when in the truncating regime.
        let n2 = chi_new * chi_new;
        {
            let mut bp = self.bp.borrow_mut();
            let [m0, m1] = &mut bp.msgs[edge_id];
            m0.resize(n2, ZERO);
            m0.fill(ZERO);
            if s_sum > NORM_CLAMP_MIN {
                let inv_sum = 1.0 / s_sum;
                for (g, &ss) in sqrt_s_slice.iter().enumerate() {
                    m0[g * chi_new + g] = Complex64::new((ss * ss) * inv_sum, 0.0);
                }
            } else {
                let inv_chi = 1.0 / chi_new as f64;
                for g in 0..chi_new {
                    m0[g * chi_new + g] = Complex64::new(inv_chi, 0.0);
                }
            }
            m1.resize(n2, ZERO);
            m1.copy_from_slice(m0);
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
        self.state_epoch = self.state_epoch.wrapping_add(1);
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
