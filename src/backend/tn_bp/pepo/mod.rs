//! Mixed-state Pauli transfer tensor network belief propagation (PEPO BP).
//!
//! Represents an `n`-qubit density operator in the orthonormal Pauli basis
//! `{I, X, Y, Z} / sqrt(2)` directly on the circuit's interaction graph. Each qubit holds
//! a real tensor of shape `[4, d_0, ..., d_{deg-1}]`, each edge carries Gram
//! Hilbert-Schmidt PSD belief-propagation messages for truncation gauging and single-layer
//! trace vector messages for readout, and truncating two-site updates pin the exact rank-1
//! trace leg via Wedderburn deflation before SVD truncation of the remaining `D - 1` modes.

use std::collections::VecDeque;
use std::f64::consts::FRAC_1_SQRT_2;
#[cfg(test)]
use std::f64::consts::SQRT_2;

use num_complex::Complex64;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use smallvec::SmallVec;

mod kernels;

use self::kernels::*;
use super::linalg::unitary_2x2_sqrt;
use super::{BondEdge, EXACT_DISCARD_BOUND, NeighborLeg};
use crate::backend::mpo::ptm::{
    IDENTITY_PTM_1Q, RESET_PTM_1Q, fold_1q_channel_into_1q_ptm, fold_2q_channel_into_2q_ptm,
    identity_ptm_2q, permute_ptm_2q_qubits, ptm_1q_from_unitary, ptm_2q_from_unitary,
    swap_ptm_2q_gate,
};
#[cfg(feature = "parallel")]
use crate::backend::with_serial_kernels;
use crate::backend::{NORM_CLAMP_MIN, workspace_allocation_error};
use crate::circuit::noise::{NoiseChannel, NoiseEvent, NoiseModel};
use crate::circuit::{
    Circuit, Instruction, QftTextbookStep, pauli_rotation_lowering, qft_textbook_steps,
};
use crate::error::{PrismError, Result};
use crate::gates::{Gate, adjoint_2x2, cu_matrix_4x4};
use crate::hash::FxHashMap;
use crate::limits::ResolvedLimits;
use crate::metadata::{BondReport, Exactness, Placement, ResolvedBackend, RouteRule, RunMetadata};
use crate::pauli::{PauliAxis, PauliTerm};

const DEFAULT_SVD_EPSILON: f64 = 1e-12;
const DEFAULT_BP_TOLERANCE: f64 = 1e-10;
const DEFAULT_BP_MAX_ITERS: usize = 60;
pub(super) const ENV_SQRT_REG: f64 = 1e-12;
pub(super) const EIGEN_PAIR_TOL: f64 = 1e-15;
pub(super) const MAX_EIGEN_SWEEPS: usize = 60;
pub(super) const PIN_DENOM_FLOOR: f64 = 1e-14;
pub(super) const PIN_COND_LIMIT: f64 = 1e6;

#[derive(Clone, Default)]
pub(super) struct PepoSite {
    pub(super) neighbors: SmallVec<[NeighborLeg; 6]>,
    pub(super) dims: SmallVec<[usize; 6]>,
    pub(super) data: Vec<f64>,
}

impl PepoSite {
    fn new_zero_state() -> Self {
        Self {
            neighbors: SmallVec::new(),
            dims: SmallVec::new(),
            data: vec![FRAC_1_SQRT_2, 0.0, 0.0, FRAC_1_SQRT_2],
        }
    }

    #[inline(always)]
    pub(super) fn bond_prod(&self) -> usize {
        self.dims.iter().product()
    }
}

pub(super) struct EdgeUpdateOutput {
    pub(super) edge_id: usize,
    pub(super) u: usize,
    pub(super) v: usize,
    pub(super) site_u: PepoSite,
    pub(super) site_v: PepoSite,
    pub(super) d_new: usize,
    pub(super) discarded: f64,
    pub(super) hs_msg: Vec<f64>,
    pub(super) hs_sqrt: Vec<f64>,
    pub(super) hs_inv_sqrt: Vec<f64>,
}

type Pending2qOp = (usize, usize, [[f64; 16]; 16]);

/// Graph-native mixed-state PEPO BP engine in the orthonormal real Pauli basis.
pub(crate) struct PepoBp {
    num_qubits: usize,
    max_bond_dim: usize,
    svd_epsilon: f64,
    bp_tolerance: f64,
    bp_max_iters: usize,
    sites: Vec<PepoSite>,
    edges: Vec<BondEdge>,
    edge_map: FxHashMap<(usize, usize), usize>,
    msgs_hs: Vec<[Vec<f64>; 2]>,
    msgs_hs_sqrt: Vec<[Vec<f64>; 2]>,
    msgs_hs_inv_sqrt: Vec<[Vec<f64>; 2]>,
    msgs_tr: Vec<[Vec<f64>; 2]>,
    hs_dirty: bool,
    tr_dirty: bool,
    trunc_since_hs: usize,
    trunc_since_tr: usize,
    total_discarded: f64,
    bond_high_water: usize,
    workspace_cap: u128,
    limits: ResolvedLimits,
    pending_waves: Vec<Vec<Pending2qOp>>,
    qubit_wave: Vec<usize>,
}

impl PepoBp {
    pub(crate) fn with_limits(max_bond_dim: usize, limits: &ResolvedLimits) -> Self {
        Self {
            num_qubits: 0,
            max_bond_dim: max_bond_dim.max(1),
            svd_epsilon: DEFAULT_SVD_EPSILON,
            bp_tolerance: DEFAULT_BP_TOLERANCE,
            bp_max_iters: DEFAULT_BP_MAX_ITERS,
            sites: Vec::new(),
            edges: Vec::new(),
            edge_map: FxHashMap::default(),
            msgs_hs: Vec::new(),
            msgs_hs_sqrt: Vec::new(),
            msgs_hs_inv_sqrt: Vec::new(),
            msgs_tr: Vec::new(),
            hs_dirty: false,
            tr_dirty: false,
            trunc_since_hs: 0,
            trunc_since_tr: 0,
            total_discarded: 0.0,
            bond_high_water: 1,
            workspace_cap: limits.mps_workspace_elements(),
            limits: *limits,
            pending_waves: Vec::new(),
            qubit_wave: Vec::new(),
        }
    }

    pub(crate) fn evolve_with_noise(
        &mut self,
        circuit: &Circuit,
        noise: &NoiseModel,
    ) -> Result<()> {
        if !circuit.has_terminal_measurements_under_reset_channel() {
            return Err(PrismError::IncompatibleBackend {
                backend: "TensorNetworkBp".into(),
                reason: "mixed-state TensorNetworkBp evolution holds every branch at once; move \
                         measurements to the end of the circuit without classical conditionals"
                    .into(),
            });
        }
        noise.validate_for(circuit)?;
        noise.ensure_memoryless("tn_bp")?;

        self.init(circuit.num_qubits)?;
        for (inst, events) in circuit.instructions.iter().zip(&noise.after_gate) {
            self.apply_instruction_with_noise(inst, events)?;
        }
        self.flush_2q_waves()?;
        self.ensure_trace_bp();
        Ok(())
    }

    fn init(&mut self, num_qubits: usize) -> Result<()> {
        self.limits.validate()?;
        self.num_qubits = num_qubits;
        self.sites = (0..num_qubits)
            .map(|_| PepoSite::new_zero_state())
            .collect();
        self.edges.clear();
        self.edge_map.clear();
        self.msgs_hs.clear();
        self.msgs_hs_sqrt.clear();
        self.msgs_hs_inv_sqrt.clear();
        self.msgs_tr.clear();
        self.hs_dirty = false;
        self.tr_dirty = false;
        self.trunc_since_hs = 0;
        self.trunc_since_tr = 0;
        self.total_discarded = 0.0;
        self.bond_high_water = 1;
        self.pending_waves.clear();
        self.qubit_wave.clear();
        self.qubit_wave.resize(num_qubits, 0);
        Ok(())
    }

    pub(crate) fn metadata(&self) -> RunMetadata {
        let exactness =
            if !self.has_entangled_cycles() && self.total_discarded <= EXACT_DISCARD_BOUND {
                Exactness::Exact
            } else {
                Exactness::Approximate {
                    fidelity_lower_bound: None,
                }
            };
        let mut meta =
            RunMetadata::new(ResolvedBackend::TensorNetworkBp, exactness, Placement::Host)
                .with_reason(RouteRule::ExplicitBackend);
        meta.bond = Some(BondReport {
            peak: self.bond_high_water,
            cap: self.max_bond_dim,
        });
        meta
    }

    pub(crate) fn marginals(&mut self) -> Vec<(f64, f64)> {
        self.ensure_trace_bp();
        (0..self.num_qubits)
            .map(|q| {
                let ez = self.expectation_1q(q, 3);
                let p0 = ((1.0 + ez) * 0.5).clamp(0.0, 1.0);
                (p0, 1.0 - p0)
            })
            .collect()
    }

    pub(crate) fn pauli_expectations(
        &mut self,
        observables: &[Vec<PauliTerm>],
    ) -> Result<Vec<f64>> {
        self.ensure_trace_bp();
        let mut out = Vec::with_capacity(observables.len());
        for obs in observables {
            out.push(self.expectation_pauli(obs)?);
        }
        Ok(out)
    }

    #[cfg(test)]
    pub(crate) fn bethe_trace(&mut self) -> f64 {
        self.ensure_trace_bp();
        if self.num_qubits == 0 {
            return 1.0;
        }
        let mut log_mag = 0.0f64;
        let mut sign = 1.0f64;
        for site in &self.sites {
            let z = SQRT_2 * contract_site_tr_all(site, 0, &self.msgs_tr);
            if z.abs() <= 1e-300 {
                return 0.0;
            }
            if z < 0.0 {
                sign = -sign;
            }
            log_mag += z.abs().ln();
        }
        for e in 0..self.edges.len() {
            let dot = dot_slice(&self.msgs_tr[e][0], &self.msgs_tr[e][1]);
            if dot.abs() <= 1e-300 {
                return 0.0;
            }
            if dot < 0.0 {
                sign = -sign;
            }
            log_mag -= dot.abs().ln();
        }
        sign * log_mag.exp()
    }

    fn apply_instruction_with_noise(
        &mut self,
        inst: &Instruction,
        events: &[NoiseEvent],
    ) -> Result<()> {
        match inst {
            Instruction::Measure { .. } | Instruction::Barrier { .. } => {
                self.apply_noise_events(events)
            }
            Instruction::Reset { qubit } => {
                let mut ptm = RESET_PTM_1Q;
                let mut consumed_mask = 0u64;
                fold_trailing_into_1q_ptm(&mut ptm, *qubit, events, 0, &mut consumed_mask)?;
                self.apply_1q_ptm(*qubit, &ptm, true)?;
                self.apply_noise_events_skipping(events, consumed_mask)
            }
            Instruction::Gate { gate, targets } => {
                self.apply_gate_with_noise(gate, targets, events)
            }
            Instruction::Conditional { .. } | Instruction::Region(_) => {
                Err(PrismError::IncompatibleBackend {
                    backend: "TensorNetworkBp".into(),
                    reason: "mixed-state TensorNetworkBp does not support classical conditionals \
                             or guarded regions"
                        .into(),
                })
            }
            Instruction::Save { .. } => Ok(()),
        }
    }

    fn apply_gate_with_noise(
        &mut self,
        gate: &Gate,
        targets: &[usize],
        events: &[NoiseEvent],
    ) -> Result<()> {
        match gate {
            Gate::Id => self.apply_noise_events(events),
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
                let mut ptm = ptm_1q_from_unitary(&gate.matrix_2x2());
                let mut consumed_mask = 0u64;
                let folded =
                    fold_trailing_into_1q_ptm(&mut ptm, targets[0], events, 0, &mut consumed_mask)?;
                self.apply_1q_ptm(targets[0], &ptm, folded)?;
                self.apply_noise_events_skipping(events, consumed_mask)
            }
            Gate::Swap => {
                let ptm = swap_ptm_2q_gate();
                self.apply_2q_ptm_with_noise(ptm, targets[0], targets[1], events)
            }
            Gate::Cx | Gate::Cz | Gate::Rzz(_) | Gate::Cu(_) | Gate::Fused2q(_) => {
                let ptm = ptm_2q_from_unitary(&gate.matrix_4x4());
                self.apply_2q_ptm_with_noise(ptm, targets[0], targets[1], events)
            }
            Gate::Mcu(data) => match targets.len() {
                1 => {
                    let mut ptm = ptm_1q_from_unitary(&data.mat);
                    let mut consumed_mask = 0u64;
                    let folded = fold_trailing_into_1q_ptm(
                        &mut ptm,
                        targets[0],
                        events,
                        0,
                        &mut consumed_mask,
                    )?;
                    self.apply_1q_ptm(targets[0], &ptm, folded)?;
                    self.apply_noise_events_skipping(events, consumed_mask)
                }
                2 => {
                    let ptm = ptm_2q_from_unitary(&cu_matrix_4x4(&data.mat));
                    self.apply_2q_ptm_with_noise(ptm, targets[0], targets[1], events)
                }
                3 => {
                    let c0 = targets[0];
                    let c1 = targets[1];
                    let t = targets[2];
                    let v = unitary_2x2_sqrt(&data.mat);
                    let v_dag = adjoint_2x2(&v);
                    let cv = ptm_2q_from_unitary(&cu_matrix_4x4(&v));
                    let cv_dag = ptm_2q_from_unitary(&cu_matrix_4x4(&v_dag));
                    let cx = ptm_2q_from_unitary(&Gate::Cx.matrix_4x4());
                    self.enqueue_2q_ptm(c1, t, cv)?;
                    self.enqueue_2q_ptm(c0, c1, cx)?;
                    self.enqueue_2q_ptm(c1, t, cv_dag)?;
                    self.enqueue_2q_ptm(c0, c1, cx)?;
                    self.enqueue_2q_ptm(c0, t, cv)?;
                    self.apply_noise_events(events)
                }
                k => Err(PrismError::BackendUnsupported {
                    backend: "tn_bp".into(),
                    operation: format!("{k}-qubit multi-controlled gate"),
                }),
            },
            Gate::MultiFused(data) => {
                for &(q, mat) in data.gates() {
                    let ptm = ptm_1q_from_unitary(&mat);
                    self.apply_1q_ptm(q, &ptm, false)?;
                }
                self.apply_noise_events(events)
            }
            Gate::Multi2q(data) => {
                for &(q0, q1, mat) in data.gates() {
                    let ptm = ptm_2q_from_unitary(&mat);
                    self.enqueue_2q_ptm(q0, q1, ptm)?;
                }
                self.apply_noise_events(events)
            }
            Gate::BatchRzz(data) => {
                for &(q0, q1, theta) in data.edges() {
                    let ptm = ptm_2q_from_unitary(&Gate::Rzz(theta).matrix_4x4());
                    self.enqueue_2q_ptm(q0, q1, ptm)?;
                }
                self.apply_noise_events(events)
            }
            Gate::BatchPhase(data) => {
                let ctrl = targets[0];
                for &(targ, phase) in data.phases() {
                    let u = [
                        [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
                        [Complex64::new(0.0, 0.0), phase],
                    ];
                    let ptm = ptm_2q_from_unitary(&cu_matrix_4x4(&u));
                    self.enqueue_2q_ptm(ctrl, targ, ptm)?;
                }
                self.apply_noise_events(events)
            }
            Gate::DiagonalBatch(data) => {
                for entry in data.entries() {
                    if let Some((q, mat)) = entry.as_1q_matrix() {
                        let ptm = ptm_1q_from_unitary(&mat);
                        self.apply_1q_ptm(q, &ptm, false)?;
                    } else if let Some((q0, q1, mat)) = entry.as_2q_matrix() {
                        let ptm = ptm_2q_from_unitary(&mat);
                        self.enqueue_2q_ptm(q0, q1, ptm)?;
                    }
                }
                self.apply_noise_events(events)
            }
            Gate::Unitary(data) => match data.num_qubits() {
                1 => {
                    let m = data.matrix();
                    let mat = [[m[0], m[1]], [m[2], m[3]]];
                    let mut ptm = ptm_1q_from_unitary(&mat);
                    let mut consumed_mask = 0u64;
                    let folded = fold_trailing_into_1q_ptm(
                        &mut ptm,
                        targets[0],
                        events,
                        0,
                        &mut consumed_mask,
                    )?;
                    self.apply_1q_ptm(targets[0], &ptm, folded)?;
                    self.apply_noise_events_skipping(events, consumed_mask)
                }
                2 => {
                    let m = data.matrix();
                    let mut mat = [[Complex64::new(0.0, 0.0); 4]; 4];
                    for (r, row) in mat.iter_mut().enumerate() {
                        row.copy_from_slice(&m[r * 4..(r + 1) * 4]);
                    }
                    let ptm = ptm_2q_from_unitary(&mat);
                    self.apply_2q_ptm_with_noise(ptm, targets[0], targets[1], events)
                }
                k => Err(PrismError::BackendUnsupported {
                    backend: "tn_bp".into(),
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
                let h_ptm = ptm_1q_from_unitary(&Gate::H.matrix_2x2());
                let sw_ptm = swap_ptm_2q_gate();
                for step in qft_textbook_steps(
                    usize::from(*start),
                    usize::from(*num),
                    *inverse,
                    *swaps,
                    *big_endian,
                ) {
                    match step {
                        QftTextbookStep::Hadamard(q) => self.apply_1q_ptm(q, &h_ptm, false)?,
                        QftTextbookStep::CPhase {
                            control,
                            target,
                            theta,
                        } => {
                            let phase = Complex64::from_polar(1.0, theta);
                            let mat = cu_matrix_4x4(&[
                                [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
                                [Complex64::new(0.0, 0.0), phase],
                            ]);
                            self.enqueue_2q_ptm(control, target, ptm_2q_from_unitary(&mat))?;
                        }
                        QftTextbookStep::Swap(a, b) => self.enqueue_2q_ptm(a, b, sw_ptm)?,
                    }
                }
                self.apply_noise_events(events)
            }
            Gate::PauliRot(data) => {
                let mut status = Ok(());
                pauli_rotation_lowering(data.theta(), targets, data.axes(), |g, t| {
                    if status.is_ok() {
                        status = self.apply_gate_with_noise(&g, t, &[]);
                    }
                });
                status?;
                self.apply_noise_events(events)
            }
            Gate::MultiPauliRot(data) => {
                let mut rot_targets = SmallVec::<[usize; 8]>::new();
                let mut rot_axes = SmallVec::<[PauliAxis; 8]>::new();
                for &(xmask, zmask, theta) in data.rotations() {
                    rot_targets.clear();
                    rot_axes.clear();
                    let mut rest = xmask | zmask;
                    while rest != 0 {
                        let q = rest.trailing_zeros() as usize;
                        rest &= rest - 1;
                        rot_targets.push(q);
                        rot_axes.push(match ((xmask >> q) & 1, (zmask >> q) & 1) {
                            (1, 1) => PauliAxis::Y,
                            (1, _) => PauliAxis::X,
                            _ => PauliAxis::Z,
                        });
                    }
                    let mut status = Ok(());
                    pauli_rotation_lowering(theta, &rot_targets, &rot_axes, |g, t| {
                        if status.is_ok() {
                            status = self.apply_gate_with_noise(&g, t, &[]);
                        }
                    });
                    status?;
                }
                self.apply_noise_events(events)
            }
        }
    }

    fn apply_2q_ptm_with_noise(
        &mut self,
        mut ptm: [[f64; 16]; 16],
        q0: usize,
        q1: usize,
        events: &[NoiseEvent],
    ) -> Result<()> {
        let mut consumed_mask = 0u64;
        fold_trailing_into_2q_ptm(&mut ptm, q0, q1, events, 0, &mut consumed_mask)?;
        self.enqueue_2q_ptm(q0, q1, ptm)?;
        self.apply_noise_events_skipping(events, consumed_mask)
    }

    fn apply_noise_events(&mut self, events: &[NoiseEvent]) -> Result<()> {
        self.apply_noise_events_skipping(events, 0)
    }

    fn apply_noise_events_skipping(
        &mut self,
        events: &[NoiseEvent],
        mut consumed_mask: u64,
    ) -> Result<()> {
        for (idx, event) in events.iter().enumerate() {
            if idx < 64 && (consumed_mask & (1u64 << idx)) != 0 {
                continue;
            }
            match *event.qubits.as_slice() {
                [q0] => {
                    let mut ptm = IDENTITY_PTM_1Q;
                    fold_1q_channel_into_1q_ptm(&mut ptm, &event.channel)?;
                    if idx < 64 {
                        consumed_mask |= 1u64 << idx;
                        fold_trailing_into_1q_ptm(
                            &mut ptm,
                            q0,
                            events,
                            idx + 1,
                            &mut consumed_mask,
                        )?;
                    }
                    self.apply_1q_ptm(q0, &ptm, true)?;
                }
                [q0, q1] => {
                    let mut ptm = identity_ptm_2q();
                    fold_2q_channel_into_2q_ptm(&mut ptm, &event.channel, false)?;
                    if idx < 64 {
                        consumed_mask |= 1u64 << idx;
                        fold_trailing_into_2q_ptm(
                            &mut ptm,
                            q0,
                            q1,
                            events,
                            idx + 1,
                            &mut consumed_mask,
                        )?;
                    }
                    self.enqueue_2q_ptm(q0, q1, ptm)?;
                }
                _ => self.apply_noise_channel(&event.channel, &event.qubits)?,
            }
        }
        Ok(())
    }

    fn apply_noise_channel(&mut self, channel: &NoiseChannel, qubits: &[usize]) -> Result<()> {
        match qubits {
            [q0] => {
                let mut ptm = IDENTITY_PTM_1Q;
                fold_1q_channel_into_1q_ptm(&mut ptm, channel)?;
                self.apply_1q_ptm(*q0, &ptm, true)
            }
            [q0, q1] => {
                let mut ptm = identity_ptm_2q();
                fold_2q_channel_into_2q_ptm(&mut ptm, channel, false)?;
                self.enqueue_2q_ptm(*q0, *q1, ptm)
            }
            _ => Err(PrismError::IncompatibleBackend {
                backend: "TensorNetworkBp".into(),
                reason: "mixed-state TensorNetworkBp supports 1-qubit and 2-qubit channels only"
                    .into(),
            }),
        }
    }

    fn apply_1q_ptm(&mut self, qubit: usize, ptm: &[[f64; 4]; 4], non_unitary: bool) -> Result<()> {
        if self.qubit_wave[qubit] > 0 {
            self.flush_2q_waves()?;
        }
        let site = &mut self.sites[qubit];
        let bp = site.bond_prod();
        let (p0, rest) = site.data.split_at_mut(bp);
        let (p1, rest) = rest.split_at_mut(bp);
        let (p2, p3) = rest.split_at_mut(bp);
        for i in 0..bp {
            let v0 = p0[i];
            let v1 = p1[i];
            let v2 = p2[i];
            let v3 = p3[i];
            p0[i] = ptm[0][0] * v0 + ptm[0][1] * v1 + ptm[0][2] * v2 + ptm[0][3] * v3;
            p1[i] = ptm[1][0] * v0 + ptm[1][1] * v1 + ptm[1][2] * v2 + ptm[1][3] * v3;
            p2[i] = ptm[2][0] * v0 + ptm[2][1] * v1 + ptm[2][2] * v2 + ptm[2][3] * v3;
            p3[i] = ptm[3][0] * v0 + ptm[3][1] * v1 + ptm[3][2] * v2 + ptm[3][3] * v3;
        }
        if non_unitary && !site.neighbors.is_empty() {
            self.hs_dirty = true;
            self.tr_dirty = true;
        }
        Ok(())
    }

    fn enqueue_2q_ptm(&mut self, q0: usize, q1: usize, ptm: [[f64; 16]; 16]) -> Result<()> {
        assert_ne!(q0, q1, "two-qubit gate requires distinct qubits");
        let w = self.qubit_wave[q0].max(self.qubit_wave[q1]);
        if w == self.pending_waves.len() {
            self.pending_waves.push(Vec::new());
        }
        self.pending_waves[w].push((q0, q1, ptm));
        self.qubit_wave[q0] = w + 1;
        self.qubit_wave[q1] = w + 1;
        Ok(())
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
        self.msgs_hs.push([vec![1.0], vec![1.0]]);
        self.msgs_hs_sqrt.push([vec![1.0], vec![1.0]]);
        self.msgs_hs_inv_sqrt.push([vec![1.0], vec![1.0]]);
        self.msgs_tr.push([vec![1.0], vec![1.0]]);
        edge_id
    }

    fn flush_2q_waves(&mut self) -> Result<()> {
        if self.pending_waves.is_empty() {
            return Ok(());
        }
        let waves = std::mem::take(&mut self.pending_waves);
        self.qubit_wave.fill(0);
        for batch in waves {
            self.execute_disjoint_2q_wave(batch)?;
        }
        Ok(())
    }

    fn execute_disjoint_2q_wave(&mut self, batch: Vec<Pending2qOp>) -> Result<()> {
        if batch.is_empty() {
            return Ok(());
        }

        let mut layer_ops: Vec<(usize, usize, usize, [[f64; 16]; 16])> =
            Vec::with_capacity(batch.len());
        let mut truncating_count = 0usize;
        for (q0, q1, ptm) in batch {
            let edge_id = self.ensure_edge(q0, q1);
            let [u, v] = self.edges[edge_id].endpoints;
            let ptm_uv = if q0 == u {
                ptm
            } else {
                permute_ptm_2q_qubits(&ptm)
            };
            let d_old = self.edges[edge_id].dim;
            let d_u_ext = self.sites[u].bond_prod() / d_old;
            let d_v_ext = self.sites[v].bond_prod() / d_old;
            let r_u = d_u_ext.min(4 * d_old);
            let r_v = d_v_ext.min(4 * d_old);
            if (4 * r_u).min(4 * r_v) > self.max_bond_dim {
                truncating_count += 1;
            }
            layer_ops.push((edge_id, u, v, ptm_uv));
        }

        if truncating_count > 0 {
            let edge_count = self.edges.len().max(1);
            if self.tr_dirty
                && (self.trunc_since_tr == 0 || self.trunc_since_tr >= (edge_count / 3).max(1))
            {
                self.run_trace_bp();
                self.trunc_since_tr = 0;
            }
            if self.hs_dirty && (self.trunc_since_hs == 0 || self.trunc_since_hs >= edge_count) {
                self.run_hs_bp();
                self.trunc_since_hs = 0;
            }
            self.trunc_since_tr += truncating_count;
            self.trunc_since_hs += truncating_count;
        }

        // Workspace guard before parallel evolution.
        for &(edge_id, u, v, _) in &layer_ops {
            let d_old = self.edges[edge_id].dim;
            let d_u_ext = self.sites[u].bond_prod() / d_old;
            let d_v_ext = self.sites[v].bond_prod() / d_old;
            let r_u = d_u_ext.min(4 * d_old);
            let r_v = d_v_ext.min(4 * d_old);
            let needed = (4 * r_u as u128) * (4 * r_v as u128);
            if needed > self.workspace_cap {
                return Err(workspace_allocation_error(
                    "tn_bp",
                    "two-qubit mixed-state gate contraction",
                    needed,
                    &self.limits,
                ));
            }
        }

        let mut jobs = Vec::with_capacity(layer_ops.len());
        for (edge_id, u, v, ptm_uv) in layer_ops {
            let slot_u = self.edges[edge_id].slots[0];
            let slot_v = self.edges[edge_id].slots[1];
            let site_u = std::mem::take(&mut self.sites[u]);
            let site_v = std::mem::take(&mut self.sites[v]);
            jobs.push((edge_id, u, v, slot_u, slot_v, ptm_uv, site_u, site_v));
        }

        let max_bond_dim = self.max_bond_dim;
        let svd_epsilon = self.svd_epsilon;
        let msgs_hs_sqrt = &self.msgs_hs_sqrt;
        let msgs_hs_inv_sqrt = &self.msgs_hs_inv_sqrt;
        let msgs_tr = &self.msgs_tr;

        #[cfg(feature = "parallel")]
        let results: Vec<EdgeUpdateOutput> = if jobs.len() >= 2 && rayon::current_num_threads() > 1
        {
            jobs.into_par_iter()
                .map_init(
                    EdgeScratch::default,
                    |scratch, (edge_id, u, v, slot_u, slot_v, ptm_uv, site_u, site_v)| {
                        with_serial_kernels(|| {
                            evolve_edge_pair(
                                edge_id,
                                u,
                                v,
                                slot_u,
                                slot_v,
                                &ptm_uv,
                                site_u,
                                site_v,
                                msgs_hs_sqrt,
                                msgs_hs_inv_sqrt,
                                msgs_tr,
                                max_bond_dim,
                                svd_epsilon,
                                scratch,
                            )
                        })
                    },
                )
                .collect()
        } else {
            let mut scratch = EdgeScratch::default();
            jobs.into_iter()
                .map(|(edge_id, u, v, slot_u, slot_v, ptm_uv, site_u, site_v)| {
                    evolve_edge_pair(
                        edge_id,
                        u,
                        v,
                        slot_u,
                        slot_v,
                        &ptm_uv,
                        site_u,
                        site_v,
                        msgs_hs_sqrt,
                        msgs_hs_inv_sqrt,
                        msgs_tr,
                        max_bond_dim,
                        svd_epsilon,
                        &mut scratch,
                    )
                })
                .collect()
        };

        #[cfg(not(feature = "parallel"))]
        let results: Vec<EdgeUpdateOutput> = {
            let mut scratch = EdgeScratch::default();
            jobs.into_iter()
                .map(|(edge_id, u, v, slot_u, slot_v, ptm_uv, site_u, site_v)| {
                    evolve_edge_pair(
                        edge_id,
                        u,
                        v,
                        slot_u,
                        slot_v,
                        &ptm_uv,
                        site_u,
                        site_v,
                        msgs_hs_sqrt,
                        msgs_hs_inv_sqrt,
                        msgs_tr,
                        max_bond_dim,
                        svd_epsilon,
                        &mut scratch,
                    )
                })
                .collect()
        };

        let mut touched_edges = Vec::with_capacity(results.len());
        for out in results {
            self.sites[out.u] = out.site_u;
            self.sites[out.v] = out.site_v;
            self.edges[out.edge_id].dim = out.d_new;
            self.total_discarded += out.discarded;
            self.bond_high_water = self.bond_high_water.max(out.d_new);
            self.msgs_hs[out.edge_id] = [out.hs_msg.clone(), out.hs_msg];
            self.msgs_hs_sqrt[out.edge_id] = [out.hs_sqrt.clone(), out.hs_sqrt];
            self.msgs_hs_inv_sqrt[out.edge_id] = [out.hs_inv_sqrt.clone(), out.hs_inv_sqrt];
            self.msgs_tr[out.edge_id] = [vec![0.0; out.d_new], vec![0.0; out.d_new]];
            self.msgs_tr[out.edge_id][0][0] = 1.0;
            self.msgs_tr[out.edge_id][1][0] = 1.0;
            touched_edges.push((out.edge_id, out.u, out.v));
        }

        // 1-hop local trace vector refresh on touched edges so consecutive waves stay warm.
        for &(edge_id, u, v) in &touched_edges {
            let slot_u = self.edges[edge_id].slots[0];
            let slot_v = self.edges[edge_id].slots[1];
            let c_uv = compute_tr_outgoing(&self.sites[u], slot_u, &self.msgs_tr);
            let c_vu = compute_tr_outgoing(&self.sites[v], slot_v, &self.msgs_tr);
            self.msgs_tr[edge_id][0] = c_uv;
            self.msgs_tr[edge_id][1] = c_vu;
        }

        self.hs_dirty = true;
        self.tr_dirty = true;
        Ok(())
    }

    fn ensure_trace_bp(&mut self) {
        if self.tr_dirty {
            self.run_trace_bp();
        }
    }

    fn run_trace_bp(&mut self) {
        if self.edges.is_empty() {
            self.tr_dirty = false;
            return;
        }
        if is_acyclic(&self.sites, &self.edges) {
            run_exact_tree_tr_bp(&self.sites, &self.edges, &mut self.msgs_tr);
            self.tr_dirty = false;
            return;
        }

        let n = self.sites.len();
        let mut damping = 0.0f64;
        let mut prev_diff = f64::INFINITY;
        for iter in 0..self.bp_max_iters {
            let mut max_diff = 0.0f64;
            let forward = iter % 2 == 0;
            for idx in 0..n {
                let u = if forward { idx } else { n - 1 - idx };
                let deg = self.sites[u].neighbors.len();
                for slot in 0..deg {
                    let leg = self.sites[u].neighbors[slot];
                    let cand = compute_tr_outgoing(&self.sites[u], slot, &self.msgs_tr);
                    let cur = &mut self.msgs_tr[leg.edge][leg.side];
                    let aligned = align_unit_vec_sign(cur, &cand);
                    let diff = if damping > 0.0 {
                        let mut blended: Vec<f64> = cur
                            .iter()
                            .zip(&aligned)
                            .map(|(&o, &c)| damping * o + (1.0 - damping) * c)
                            .collect();
                        normalize_vec(&mut blended);
                        let d = l2_diff(cur, &blended);
                        cur.copy_from_slice(&blended);
                        d
                    } else {
                        let d = l2_diff(cur, &aligned);
                        cur.copy_from_slice(&aligned);
                        d
                    };
                    if diff > max_diff {
                        max_diff = diff;
                    }
                }
            }
            if max_diff < self.bp_tolerance {
                break;
            }
            if max_diff > prev_diff * 0.95 && iter >= 4 {
                damping = (damping + 0.25).min(0.75);
            }
            prev_diff = max_diff;
        }
        self.tr_dirty = false;
    }

    fn run_hs_bp(&mut self) {
        if self.edges.is_empty() {
            self.hs_dirty = false;
            return;
        }
        let n = self.sites.len();
        let colors = greedy_vertex_coloring(&self.sites, &self.edges);
        let max_iters = if is_acyclic(&self.sites, &self.edges) {
            self.bp_max_iters.min(20)
        } else {
            self.bp_max_iters.min(25)
        };

        let mut damping = 0.0f64;
        let mut prev_diff = f64::INFINITY;
        for iter in 0..max_iters {
            let mut max_diff = 0.0f64;
            for group in &colors {
                let updates: Vec<(usize, usize, Vec<f64>)> = {
                    let sites = &self.sites;
                    let msgs_sqrt = &self.msgs_hs_sqrt;
                    #[cfg(feature = "parallel")]
                    {
                        if group.len() >= 2 && rayon::current_num_threads() > 1 {
                            group
                                .par_iter()
                                .flat_map_iter(|&u| {
                                    with_serial_kernels(|| {
                                        let site = &sites[u];
                                        let mut out = Vec::with_capacity(site.neighbors.len());
                                        for (slot, leg) in site.neighbors.iter().enumerate() {
                                            let g = compute_gram_hs_outgoing(site, slot, msgs_sqrt);
                                            out.push((leg.edge, leg.side, g));
                                        }
                                        out
                                    })
                                })
                                .collect()
                        } else {
                            let mut out = Vec::new();
                            for &u in group {
                                let site = &sites[u];
                                for (slot, leg) in site.neighbors.iter().enumerate() {
                                    let g = compute_gram_hs_outgoing(site, slot, msgs_sqrt);
                                    out.push((leg.edge, leg.side, g));
                                }
                            }
                            out
                        }
                    }
                    #[cfg(not(feature = "parallel"))]
                    {
                        let mut out = Vec::new();
                        for &u in group {
                            let site = &sites[u];
                            for (slot, leg) in site.neighbors.iter().enumerate() {
                                let g = compute_gram_hs_outgoing(site, slot, msgs_sqrt);
                                out.push((leg.edge, leg.side, g));
                            }
                        }
                        out
                    }
                };

                for (edge, side, mut cand) in updates {
                    let d = self.edges[edge].dim;
                    let cur = &mut self.msgs_hs[edge][side];
                    let diff = if damping > 0.0 {
                        for (c, &o) in cand.iter_mut().zip(cur.iter()) {
                            *c = damping * o + (1.0 - damping) * *c;
                        }
                        symmetrize_and_normalize_trace_real(&mut cand, d);
                        let df = frob_diff(cur, &cand);
                        cur.copy_from_slice(&cand);
                        df
                    } else {
                        let df = frob_diff(cur, &cand);
                        cur.copy_from_slice(&cand);
                        df
                    };
                    if diff > max_diff {
                        max_diff = diff;
                    }
                    let (r, r_inv) = symmetric_psd_sqrt_and_inv(cur, d);
                    self.msgs_hs_sqrt[edge][side] = r;
                    self.msgs_hs_inv_sqrt[edge][side] = r_inv;
                }
            }
            if max_diff < self.bp_tolerance || n == 0 {
                break;
            }
            if max_diff > prev_diff * 0.95 && iter >= 3 {
                damping = (damping + 0.25).min(0.75);
            }
            prev_diff = max_diff;
        }
        self.hs_dirty = false;
    }

    fn has_entangled_cycles(&self) -> bool {
        let n = self.sites.len();
        let entangled_edges = self.edges.iter().filter(|e| e.dim > 1).count();
        if entangled_edges == 0 {
            return false;
        }
        let mut visited = vec![false; n];
        let mut stack = Vec::with_capacity(n);
        let mut components = 0usize;
        for start in 0..n {
            if visited[start] {
                continue;
            }
            components += 1;
            visited[start] = true;
            stack.push(start);
            while let Some(u) = stack.pop() {
                for leg in &self.sites[u].neighbors {
                    let edge = self.edges[leg.edge];
                    if edge.dim <= 1 {
                        continue;
                    }
                    let v = edge.endpoints[1 - leg.side];
                    if !visited[v] {
                        visited[v] = true;
                        stack.push(v);
                    }
                }
            }
        }
        entangled_edges + components != n
    }

    fn expectation_1q(&self, qubit: usize, pauli_idx: usize) -> f64 {
        let site = &self.sites[qubit];
        let num = contract_site_tr_all(site, pauli_idx, &self.msgs_tr);
        let den = contract_site_tr_all(site, 0, &self.msgs_tr);
        if den.abs() <= NORM_CLAMP_MIN || !den.is_finite() {
            0.0
        } else {
            (num / den).clamp(-1.0, 1.0)
        }
    }

    fn expectation_pauli(&self, terms: &[PauliTerm]) -> Result<f64> {
        if terms.is_empty() {
            return Ok(1.0);
        }
        let mut op_map: FxHashMap<usize, usize> = FxHashMap::default();
        for term in terms {
            if term.qubit >= self.num_qubits {
                return Err(PrismError::InvalidQubit {
                    index: term.qubit,
                    register_size: self.num_qubits,
                });
            }
            let p_idx = match term.axis {
                PauliAxis::X => 1,
                PauliAxis::Y => 2,
                PauliAxis::Z => 3,
            };
            op_map.insert(term.qubit, p_idx);
        }
        if op_map.len() == 1 {
            let (&q, &p) = op_map.iter().next().unwrap();
            return Ok(self.expectation_1q(q, p));
        }

        // Partition support qubits by graph connected components.
        let support: Vec<usize> = op_map.keys().copied().collect();
        let mut assigned = vec![false; support.len()];
        let mut product = 1.0f64;

        for start_i in 0..support.len() {
            if assigned[start_i] {
                continue;
            }
            let start_q = support[start_i];
            // BFS to find all reachable support qubits from start_q.
            let mut parent: Vec<Option<(usize, usize)>> = vec![None; self.num_qubits];
            let mut visited = vec![false; self.num_qubits];
            let mut queue = VecDeque::new();
            visited[start_q] = true;
            queue.push_back(start_q);
            while let Some(u) = queue.pop_front() {
                for leg in &self.sites[u].neighbors {
                    let v = self.edges[leg.edge].endpoints[1 - leg.side];
                    if !visited[v] {
                        visited[v] = true;
                        parent[v] = Some((u, leg.edge));
                        queue.push_back(v);
                    }
                }
            }
            let mut comp = Vec::new();
            for (i, &q) in support.iter().enumerate() {
                if !assigned[i] && visited[q] {
                    assigned[i] = true;
                    comp.push(q);
                }
            }

            let val = if comp.len() == 1 {
                self.expectation_1q(comp[0], op_map[&comp[0]])
            } else if comp.len() == 2 {
                let (qa, qb) = (comp[0], comp[1]);
                let key = if qa < qb { (qa, qb) } else { (qb, qa) };
                if let Some(&edge_id) = self.edge_map.get(&key) {
                    let [u, v] = self.edges[edge_id].endpoints;
                    let slot_u = self.edges[edge_id].slots[0];
                    let slot_v = self.edges[edge_id].slots[1];
                    let vu_op =
                        contract_site_tr_except(&self.sites[u], op_map[&u], slot_u, &self.msgs_tr);
                    let vu_id = contract_site_tr_except(&self.sites[u], 0, slot_u, &self.msgs_tr);
                    let vv_op =
                        contract_site_tr_except(&self.sites[v], op_map[&v], slot_v, &self.msgs_tr);
                    let vv_id = contract_site_tr_except(&self.sites[v], 0, slot_v, &self.msgs_tr);
                    let num = dot_slice(&vu_op, &vv_op);
                    let den = dot_slice(&vu_id, &vv_id);
                    if den.abs() <= NORM_CLAMP_MIN || !den.is_finite() {
                        0.0
                    } else {
                        (num / den).clamp(-1.0, 1.0)
                    }
                } else {
                    self.contract_steiner_tree(start_q, &comp, &parent, &op_map)
                }
            } else {
                self.contract_steiner_tree(start_q, &comp, &parent, &op_map)
            };
            product *= val;
        }
        Ok(product.clamp(-1.0, 1.0))
    }

    fn contract_steiner_tree(
        &self,
        root: usize,
        comp: &[usize],
        parent: &[Option<(usize, usize)>],
        op_map: &FxHashMap<usize, usize>,
    ) -> f64 {
        let mut in_tree = vec![false; self.num_qubits];
        let mut children: Vec<Vec<(usize, usize)>> = vec![Vec::new(); self.num_qubits];
        in_tree[root] = true;
        for &q in comp {
            let mut cur = q;
            while !in_tree[cur] {
                in_tree[cur] = true;
                if let Some((p, edge_id)) = parent[cur] {
                    children[p].push((cur, edge_id));
                    cur = p;
                } else {
                    break;
                }
            }
        }
        // Build post-order traversal of the Steiner tree.
        let mut order = Vec::new();
        let mut stack = vec![root];
        while let Some(u) = stack.pop() {
            order.push(u);
            for &(c, _) in &children[u] {
                stack.push(c);
            }
        }
        order.reverse();

        let mut up_num: FxHashMap<usize, Vec<f64>> = FxHashMap::default();
        let mut up_den: FxHashMap<usize, Vec<f64>> = FxHashMap::default();

        for &u in &order {
            let site = &self.sites[u];
            let p_op = op_map.get(&u).copied().unwrap_or(0);
            let mut overrides_num: SmallVec<[(usize, &[f64]); 6]> = SmallVec::new();
            let mut overrides_den: SmallVec<[(usize, &[f64]); 6]> = SmallVec::new();
            for &(c, edge_id) in &children[u] {
                let slot = site
                    .neighbors
                    .iter()
                    .position(|l| l.edge == edge_id)
                    .expect("Steiner child edge must exist on parent");
                overrides_num.push((slot, &up_num[&c]));
                overrides_den.push((slot, &up_den[&c]));
            }
            if u == root {
                let num = contract_site_tr_all_with(site, p_op, &self.msgs_tr, &overrides_num);
                let den = contract_site_tr_all_with(site, 0, &self.msgs_tr, &overrides_den);
                return if den.abs() <= NORM_CLAMP_MIN || !den.is_finite() {
                    0.0
                } else {
                    (num / den).clamp(-1.0, 1.0)
                };
            }
            let (_, par_edge) = parent[u].expect("non-root Steiner node has parent");
            let par_slot = site
                .neighbors
                .iter()
                .position(|l| l.edge == par_edge)
                .expect("Steiner parent edge must exist on node");
            let mut v_num =
                contract_site_tr_except_with(site, p_op, par_slot, &self.msgs_tr, &overrides_num);
            let mut v_den =
                contract_site_tr_except_with(site, 0, par_slot, &self.msgs_tr, &overrides_den);
            drop(overrides_num);
            drop(overrides_den);
            // Rescale both numerator and denominator by the same factor to prevent underflow/overflow.
            let scale = l2_norm_slice(&v_den).max(l2_norm_slice(&v_num));
            if scale > 1e-300 && scale.is_finite() {
                let inv = 1.0 / scale;
                for x in &mut v_num {
                    *x *= inv;
                }
                for x in &mut v_den {
                    *x *= inv;
                }
            }
            up_num.insert(u, v_num);
            up_den.insert(u, v_den);
        }
        0.0
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::FRAC_PI_4;

    use super::*;
    use crate::{BackendKind, GateFilter, NoiseBuilder, NoiseChannel, sim};

    fn ring_heavy_hex_12q(depth: usize) -> Circuit {
        let mut c = Circuit::new(12, 0);
        let edges = [
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 4),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 8),
            (8, 9),
            (9, 10),
            (10, 11),
            (11, 0),
        ];
        for _ in 0..depth {
            for q in 0..12 {
                c.add_gate(Gate::Rx(0.45), &[q]);
            }
            for &(u, v) in &edges {
                c.add_gate(Gate::Rzz(-2.0 * FRAC_PI_4), &[u, v]);
            }
        }
        c
    }

    #[test]
    fn pepo_bp_matches_density_matrix_on_12q_non_unital_ring_and_preserves_trace() {
        let circuit = ring_heavy_hex_12q(4);
        let noise = NoiseBuilder::new()
            .after_gates(
                GateFilter::all().arity(1),
                NoiseChannel::Depolarizing { p: 0.008 },
            )
            .after_gates(
                GateFilter::all().arity(1),
                NoiseChannel::AmplitudeDamping { gamma: 0.02 },
            )
            .after_gates_joint(
                GateFilter::all().arity(2),
                NoiseChannel::TwoQubitDepolarizing { p: 0.015 },
            )
            .build(&circuit)
            .unwrap();

        let mut observables: Vec<Vec<PauliTerm>> = (0..12).map(|q| vec![PauliTerm::z(q)]).collect();
        for q in 0..12 {
            observables.push(vec![PauliTerm::z(q), PauliTerm::z((q + 1) % 12)]);
        }
        // Include a non-adjacent 2q pair and a weight-3 Pauli string to exercise Steiner readout.
        observables.push(vec![PauliTerm::z(0), PauliTerm::z(2)]);
        observables.push(vec![PauliTerm::x(0), PauliTerm::y(1), PauliTerm::z(2)]);

        let dm_vals = sim::simulate(&circuit)
            .backend(BackendKind::DensityMatrix)
            .noise(&noise)
            .seed(42)
            .expectation_values(&observables)
            .unwrap();

        let limits = ResolvedLimits::process_default();
        let mut pepo = PepoBp::with_limits(12, &limits);
        pepo.evolve_with_noise(&circuit, &noise).unwrap();
        let tr = pepo.bethe_trace();
        assert!(
            (tr - 1.0).abs() < 1e-10,
            "Wedderburn trace-leg pinning must hold |Tr - 1| < 1e-10, got {tr}"
        );
        let pepo_vals = pepo.pauli_expectations(&observables).unwrap();

        let mut max_err = 0.0f64;
        let mut sum_err = 0.0f64;
        for (a, b) in dm_vals.iter().zip(&pepo_vals) {
            let err = (a - b).abs();
            max_err = max_err.max(err);
            sum_err += err;
        }
        let mean_err = sum_err / dm_vals.len() as f64;
        assert!(
            mean_err < 1.5e-3 && max_err < 5e-3,
            "PEPO BP 12q non-unital ring error too large: mean={mean_err:.3e}, max={max_err:.3e}"
        );
    }

    #[test]
    fn pepo_bp_exact_on_noisy_tree_with_reset_and_marginals() {
        let mut circuit = Circuit::new(6, 0);
        for q in 0..6 {
            circuit.add_gate(Gate::Ry(0.6 + 0.1 * q as f64), &[q]);
        }
        for &(u, v) in &[(0, 1), (1, 2), (1, 3), (3, 4), (3, 5)] {
            circuit.add_gate(Gate::Cx, &[u, v]);
        }
        circuit.add_reset(2);
        circuit.add_gate(Gate::H, &[2]);
        circuit.add_gate(Gate::Cx, &[2, 1]);

        let noise = NoiseBuilder::new()
            .after_gates(
                GateFilter::all().arity(1),
                NoiseChannel::AmplitudeDamping { gamma: 0.05 },
            )
            .after_gates_joint(
                GateFilter::all().arity(2),
                NoiseChannel::TwoQubitDepolarizing { p: 0.04 },
            )
            .build(&circuit)
            .unwrap();

        let observables = vec![
            vec![PauliTerm::z(0)],
            vec![PauliTerm::x(1)],
            vec![PauliTerm::y(2)],
            vec![PauliTerm::z(0), PauliTerm::z(5)],
            vec![PauliTerm::x(0), PauliTerm::z(1), PauliTerm::z(4)],
        ];

        let dm_exp = sim::simulate(&circuit)
            .backend(BackendKind::DensityMatrix)
            .noise(&noise)
            .seed(42)
            .expectation_values(&observables)
            .unwrap();
        let dm_marg = sim::simulate(&circuit)
            .backend(BackendKind::DensityMatrix)
            .noise(&noise)
            .seed(42)
            .marginals()
            .unwrap();

        let pepo_exp = sim::simulate(&circuit)
            .backend(BackendKind::TensorNetworkBp { max_bond_dim: 16 })
            .noise(&noise)
            .seed(42)
            .expectation_values_reported(&observables)
            .unwrap();
        let pepo_marg = sim::simulate(&circuit)
            .backend(BackendKind::TensorNetworkBp { max_bond_dim: 16 })
            .noise(&noise)
            .seed(42)
            .marginals()
            .unwrap();

        assert_eq!(pepo_exp.metadata.backend, ResolvedBackend::TensorNetworkBp);
        assert!(pepo_exp.metadata.is_exact());
        for (i, (&a, &b)) in dm_exp.iter().zip(&pepo_exp.values).enumerate() {
            assert!(
                (a - b).abs() < 1e-10,
                "noisy tree observable {i}: dm={a}, pepo={b}"
            );
        }
        for (q, (&(a0, a1), &(b0, b1))) in dm_marg
            .marginals
            .iter()
            .zip(&pepo_marg.marginals)
            .enumerate()
        {
            assert!(
                (a0 - b0).abs() < 1e-10 && (a1 - b1).abs() < 1e-10,
                "noisy tree marginal q{q}: dm=({a0},{a1}), pepo=({b0},{b1})"
            );
        }
    }

    #[test]
    fn pepo_bp_plan_observable_and_rejection_contracts() {
        use crate::{PauliObservable, Query};

        let mut circuit = Circuit::new(4, 0);
        for q in 0..4 {
            circuit.add_gate(Gate::Rx(0.4), &[q]);
        }
        circuit.add_gate(Gate::Rzz(-0.5), &[0, 1]);
        circuit.add_gate(Gate::Rzz(-0.5), &[1, 2]);
        circuit.add_gate(Gate::Rzz(-0.5), &[2, 3]);

        let noise = NoiseBuilder::new()
            .after_gates(
                GateFilter::all().arity(1),
                NoiseChannel::Depolarizing { p: 0.01 },
            )
            .after_gates_joint(
                GateFilter::all().arity(2),
                NoiseChannel::TwoQubitDepolarizing { p: 0.02 },
            )
            .build(&circuit)
            .unwrap();

        let obs = PauliObservable::from_terms([
            (0.5, vec![PauliTerm::z(0), PauliTerm::z(1)]),
            (-0.25, vec![PauliTerm::z(2)]),
        ])
        .unwrap();

        let plan = sim::simulate(&circuit)
            .backend(BackendKind::TensorNetworkBp { max_bond_dim: 16 })
            .noise(&noise)
            .plan(Query::Observable(&obs))
            .unwrap();
        assert_eq!(plan.backend, ResolvedBackend::TensorNetworkBp);
        assert!(plan.would_fail.is_none());

        let dm_obs = sim::simulate(&circuit)
            .backend(BackendKind::DensityMatrix)
            .noise(&noise)
            .seed(42)
            .observable_expectation(&obs)
            .unwrap();
        let pepo_obs = sim::simulate(&circuit)
            .backend(BackendKind::TensorNetworkBp { max_bond_dim: 16 })
            .noise(&noise)
            .seed(42)
            .observable_expectation(&obs)
            .unwrap();
        assert!((dm_obs.mean - pepo_obs.mean).abs() < 1e-10);
        assert_eq!(pepo_obs.metadata.backend, ResolvedBackend::TensorNetworkBp);

        // require_exact rejects noisy TensorNetworkBp on non-basis-preserving circuits.
        let exact_err = sim::simulate(&circuit)
            .backend(BackendKind::TensorNetworkBp { max_bond_dim: 16 })
            .noise(&noise)
            .require_exact()
            .seed(42)
            .marginals();
        assert!(exact_err.is_err());

        // Start state is rejected on noisy TensorNetworkBp.
        let mut init = vec![Complex64::new(0.0, 0.0); 16];
        init[0] = Complex64::new(1.0, 0.0);
        let init_err = sim::simulate(&circuit)
            .backend(BackendKind::TensorNetworkBp { max_bond_dim: 16 })
            .noise(&noise)
            .initial_state(&init)
            .seed(42)
            .marginals();
        assert!(init_err.is_err());
    }
}
