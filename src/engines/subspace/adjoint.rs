//! Exact reverse-mode adjoint gradient on factorized `U(1)` subspace statevectors.

use num_complex::Complex64;
use smallvec::SmallVec;

use crate::circuit::parameter::{ParamLink, Parameters};
use crate::circuit::{Circuit, Instruction};
use crate::engines::adjoint_gradient::{ExpectationGradient, generator_masks};
use crate::engines::unified_pauli::PauliTerm;
use crate::error::Result;
use crate::gates::IDENTITY_EPS;
use crate::hash::FxHashMap;
use crate::limits::ResolvedLimits;
use crate::observable::{i_pow, pauli_masks};

use super::SubspaceState;
use super::detect::{SubspaceOp, SubspacePlan, detect_subspace_plan, recompile_subspace_ops};

type PauliGroupTerms = SmallVec<[(f64, u64, u32); 8]>;

/// True when a weighted sum of Pauli strings maps the conserved subspace back into itself
/// (zero leakage out of any active or fixed sector).
pub(super) fn terms_preserve_subspace(
    terms: &[(f64, u64, u64, u32)],
    fixed_mask: u64,
    sector_masks: &[u64],
) -> bool {
    let mut groups: FxHashMap<(u64, u64), PauliGroupTerms> = FxHashMap::default();
    for &(coeff, xm, zm, ny) in terms {
        if coeff.abs() <= 1e-15 || xm == 0 {
            continue;
        }
        if (xm & fixed_mask) != 0 {
            return false;
        }
        let z_outer = zm & !xm;
        groups
            .entry((xm, z_outer))
            .or_default()
            .push((coeff, zm, ny));
    }

    for ((xmask, _), group) in groups {
        let w = xmask.count_ones();
        if w != 2 && w != 4 {
            return false;
        }
        if sector_masks
            .iter()
            .any(|&sm| !(xmask & sm).count_ones().is_multiple_of(2))
        {
            return false;
        }

        let mut qubits = [0usize; 4];
        let mut rest = xmask;
        for slot in qubits.iter_mut().take(w as usize) {
            let q = rest.trailing_zeros() as usize;
            *slot = q;
            rest &= rest - 1;
        }

        let mut local_terms: SmallVec<[(u8, Complex64); 8]> = SmallVec::with_capacity(group.len());
        for &(coeff, zm, ny) in &group {
            let mut lz = 0u8;
            for (bit, &q) in qubits.iter().take(w as usize).enumerate() {
                if (zm >> q) & 1 == 1 {
                    lz |= 1u8 << bit;
                }
            }
            local_terms.push((lz, i_pow(ny) * coeff));
        }

        // Precompute which local bits belong to each active sector.
        let mut sec_local_masks: SmallVec<[u8; 4]> = SmallVec::new();
        for &sm in sector_masks {
            let mut lmask = 0u8;
            for (bit, &q) in qubits.iter().take(w as usize).enumerate() {
                if (sm >> q) & 1 == 1 {
                    lmask |= 1u8 << bit;
                }
            }
            if lmask != 0 {
                sec_local_masks.push(lmask);
            }
        }

        let num_states = 1usize << w;
        for s in 0..num_states {
            let s_u8 = s as u8;
            // Transition s -> s ^ all_ones preserves all sectors iff every intersecting
            // sector has half its bits set in s.
            let preserves = sec_local_masks
                .iter()
                .all(|&lm| (s_u8 & lm).count_ones() * 2 == lm.count_ones());
            if preserves {
                continue;
            }
            let mut acc = Complex64::new(0.0, 0.0);
            for &(lz, phase) in &local_terms {
                let sign = if (s_u8 & lz).count_ones() & 1 == 1 {
                    -1.0
                } else {
                    1.0
                };
                acc += phase * sign;
            }
            if acc.norm() > IDENTITY_EPS {
                return false;
            }
        }
    }
    true
}

fn check_adjoint_subspace_soundness(
    circuit: &Circuit,
    plan: &SubspacePlan,
    masked_ham: &[(f64, u64, u64, u32)],
    params: &Parameters,
) -> bool {
    let sector_masks: SmallVec<[u64; 8]> = plan
        .sectors
        .iter()
        .map(|s| s.qubits.iter().fold(0u64, |acc, &q| acc | (1u64 << q)))
        .collect();

    if terms_preserve_subspace(masked_ham, plan.fixed_mask, &sector_masks) {
        return true;
    }

    // Hamiltonian leaks out of the subspace: adjoint remains exact iff every non-diagonal
    // trainable op's per-slot generator combination preserves the subspace.
    let mut links_by_inst: FxHashMap<usize, SmallVec<[ParamLink; 2]>> = FxHashMap::default();
    for &link in params.links() {
        links_by_inst
            .entry(link.instruction)
            .or_default()
            .push(link);
    }

    for (op, sources) in plan.ops.iter().zip(&plan.op_sources) {
        if matches!(op, SubspaceOp::DiagLayer(_)) {
            continue;
        }
        let mut by_slot: FxHashMap<usize, Vec<(f64, u64, u64, u32)>> = FxHashMap::default();
        for &inst_idx in sources {
            let Some(inst_links) = links_by_inst.get(&inst_idx) else {
                continue;
            };
            let Instruction::Gate { gate, targets } = &circuit.instructions[inst_idx] else {
                return false;
            };
            let Some(kind) = gate.pauli_generator() else {
                return false;
            };
            let (xm, zm, ny) = generator_masks(kind, targets);
            for link in inst_links {
                by_slot
                    .entry(link.slot)
                    .or_default()
                    .push((link.scale, xm as u64, zm as u64, ny));
            }
        }
        for terms in by_slot.values() {
            if !terms_preserve_subspace(terms, plan.fixed_mask, &sector_masks) {
                return false;
            }
        }
    }
    true
}

#[derive(Clone)]
enum SubspaceEvalStep {
    None,
    Diag {
        zmasks: Vec<u64>,
        links: Vec<(usize, f64)>,
    },
    Mix(Vec<(u64, u64, u32, usize, f64)>),
}

/// Cached subspace adjoint plan, pre-parsed observable masks, generator schedule, and
/// reusable `phi`/`lambda` workspace buffers across repeated `PreparedAdjoint::evaluate`
/// calls.
#[derive(Clone)]
pub(crate) struct PreparedSubspaceAdjoint {
    initial_mask: u64,
    masked_ham: Vec<(f64, u64, u64, u32)>,
    steps: Vec<SubspaceEvalStep>,
    earliest_op: Option<usize>,
    phi: SubspaceState,
    lambda: SubspaceState,
}

impl PreparedSubspaceAdjoint {
    /// Detect the `U(1)` subspace, verify adjoint soundness, precompute generator masks,
    /// and allocate reusable `phi`/`lambda` subspace states once at prepare time.
    pub(crate) fn build(
        circuit: &Circuit,
        hamiltonian: &[(f64, Vec<PauliTerm>)],
        params: &Parameters,
        limits: &ResolvedLimits,
    ) -> Result<Option<Self>> {
        let Some(plan) = detect_subspace_plan(circuit, limits, true) else {
            return Ok(None);
        };
        let mut masked_ham = Vec::with_capacity(hamiltonian.len());
        for (coeff, terms) in hamiltonian {
            let (xm, zm, ny) = pauli_masks(terms, circuit.num_qubits)?;
            masked_ham.push((*coeff, xm as u64, zm as u64, ny));
        }
        if !check_adjoint_subspace_soundness(circuit, &plan, &masked_ham, params) {
            return Ok(None);
        }

        let phi = SubspaceState::new(&plan)?;
        let lambda = SubspaceState::new_zero(&plan)?;

        let mut inst_to_op: FxHashMap<usize, usize> = FxHashMap::default();
        for (op_idx, sources) in plan.op_sources.iter().enumerate() {
            for &inst_idx in sources {
                inst_to_op.insert(inst_idx, op_idx);
            }
        }

        let mut links_per_op: Vec<SmallVec<[ParamLink; 2]>> = vec![SmallVec::new(); plan.ops.len()];
        let mut earliest_op: Option<usize> = None;
        for &link in params.links() {
            if let Some(&op_idx) = inst_to_op.get(&link.instruction) {
                links_per_op[op_idx].push(link);
                earliest_op = Some(earliest_op.map_or(op_idx, |e| e.min(op_idx)));
            }
        }

        let mut steps = Vec::with_capacity(plan.ops.len());
        for (op, op_links) in plan.ops.iter().zip(&links_per_op) {
            if op_links.is_empty() {
                steps.push(SubspaceEvalStep::None);
                continue;
            }
            match op {
                SubspaceOp::DiagLayer(_) => {
                    let mut zmasks = Vec::with_capacity(op_links.len());
                    let mut links = Vec::with_capacity(op_links.len());
                    for link in op_links {
                        let Instruction::Gate { gate, targets } =
                            &circuit.instructions[link.instruction]
                        else {
                            unreachable!("validated parameter link points to a gate");
                        };
                        let kind = gate
                            .pauli_generator()
                            .expect("validated parameter link is differentiable");
                        let (_xm, zm, _ny) = generator_masks(kind, targets);
                        debug_assert_eq!(_xm, 0);
                        debug_assert_eq!(_ny, 0);
                        zmasks.push(zm as u64);
                        links.push((link.slot, link.scale));
                    }
                    steps.push(SubspaceEvalStep::Diag { zmasks, links });
                }
                SubspaceOp::Mix2q(_) | SubspaceOp::Mix4q(_) => {
                    let mut entries = Vec::with_capacity(op_links.len());
                    for link in op_links {
                        let Instruction::Gate { gate, targets } =
                            &circuit.instructions[link.instruction]
                        else {
                            unreachable!("validated parameter link points to a gate");
                        };
                        let kind = gate
                            .pauli_generator()
                            .expect("validated parameter link is differentiable");
                        let (xm, zm, ny) = generator_masks(kind, targets);
                        entries.push((xm as u64, zm as u64, ny, link.slot, link.scale));
                    }
                    steps.push(SubspaceEvalStep::Mix(entries));
                }
            }
        }

        Ok(Some(Self {
            initial_mask: plan.initial_mask,
            masked_ham,
            steps,
            earliest_op,
            phi,
            lambda,
        }))
    }

    /// Evaluate `<H>` and write its exact gradient into `grad_out` (assumed zeroed) for a
    /// newly bound `circuit`, returning `None` if this parameter binding breaks the cached
    /// subspace op structure.
    pub(crate) fn evaluate_into(&mut self, circuit: &Circuit, grad_out: &mut [f64]) -> Option<f64> {
        let (initial_mask, initial_phase, ops) = recompile_subspace_ops(circuit)?;
        if initial_mask != self.initial_mask || ops.len() != self.steps.len() {
            return None;
        }
        for (op, step) in ops.iter().zip(&self.steps) {
            let compatible = match step {
                SubspaceEvalStep::None => true,
                SubspaceEvalStep::Diag { .. } => matches!(op, SubspaceOp::DiagLayer(_)),
                SubspaceEvalStep::Mix(_) => {
                    matches!(op, SubspaceOp::Mix2q(_) | SubspaceOp::Mix4q(_))
                }
            };
            if !compatible {
                return None;
            }
        }

        self.phi.reset_to_initial(initial_mask, initial_phase);
        for op in &ops {
            self.phi.apply_op(op);
        }

        let value = self
            .phi
            .apply_hamiltonian_projected(&self.masked_ham, &mut self.lambda);

        let Some(earliest) = self.earliest_op else {
            return Some(value);
        };

        for op_idx in (earliest..ops.len()).rev() {
            match &self.steps[op_idx] {
                SubspaceEvalStep::None => {}
                SubspaceEvalStep::Diag { zmasks, links } => {
                    let im_vals = self.phi.diag_sandwiches_im(&self.lambda, zmasks);
                    for (&(slot, scale), im_val) in links.iter().zip(im_vals) {
                        grad_out[slot] += scale * im_val;
                    }
                }
                SubspaceEvalStep::Mix(entries) => {
                    for &(xm, zm, ny, slot, scale) in entries {
                        let im_val = self.phi.pauli_sandwich(&self.lambda, xm, zm, ny).im;
                        grad_out[slot] += scale * im_val;
                    }
                }
            }
            if op_idx > earliest {
                self.phi.apply_op_inverse(&ops[op_idx]);
                self.lambda.apply_op_inverse(&ops[op_idx]);
            }
        }

        Some(value)
    }
}

/// True when `try_subspace_adjoint_gradient` will accept this gradient request.
pub(crate) fn can_run_subspace_adjoint(
    circuit: &Circuit,
    hamiltonian: &[(f64, Vec<PauliTerm>)],
    params: &Parameters,
    limits: &ResolvedLimits,
) -> bool {
    let Some(plan) = detect_subspace_plan(circuit, limits, true) else {
        return false;
    };
    let mut masked = Vec::with_capacity(hamiltonian.len());
    for (coeff, terms) in hamiltonian {
        let Ok((xm, zm, ny)) = pauli_masks(terms, circuit.num_qubits) else {
            return false;
        };
        masked.push((*coeff, xm as u64, zm as u64, ny));
    }
    check_adjoint_subspace_soundness(circuit, &plan, &masked, params)
}

/// Compute `<H>` and its exact gradient inside the detected `U(1)` subspace, returning
/// `Ok(None)` when the circuit or observable falls outside the subspace fast path.
pub(crate) fn try_subspace_adjoint_gradient(
    circuit: &Circuit,
    hamiltonian: &[(f64, Vec<PauliTerm>)],
    params: &Parameters,
    limits: &ResolvedLimits,
) -> Result<Option<ExpectationGradient>> {
    let Some(plan) = detect_subspace_plan(circuit, limits, true) else {
        return Ok(None);
    };
    run_subspace_adjoint_with_plan(circuit, &plan, hamiltonian, params)
}

#[cfg(test)]
pub(crate) fn run_subspace_adjoint_unconstrained(
    circuit: &Circuit,
    hamiltonian: &[(f64, Vec<PauliTerm>)],
    params: &Parameters,
) -> Result<Option<ExpectationGradient>> {
    let Some(plan) = super::detect::detect_subspace_plan_unconstrained(circuit, true) else {
        return Ok(None);
    };
    run_subspace_adjoint_with_plan(circuit, &plan, hamiltonian, params)
}

fn run_subspace_adjoint_with_plan(
    circuit: &Circuit,
    plan: &SubspacePlan,
    hamiltonian: &[(f64, Vec<PauliTerm>)],
    params: &Parameters,
) -> Result<Option<ExpectationGradient>> {
    let mut masked = Vec::with_capacity(hamiltonian.len());
    for (coeff, terms) in hamiltonian {
        let (xm, zm, ny) = pauli_masks(terms, circuit.num_qubits)?;
        masked.push((*coeff, xm as u64, zm as u64, ny));
    }

    if !check_adjoint_subspace_soundness(circuit, plan, &masked, params) {
        return Ok(None);
    }

    let mut phi = SubspaceState::new(plan)?;
    for op in &plan.ops {
        phi.apply_op(op);
    }

    let mut lambda = SubspaceState::new_zero(plan)?;
    let value = phi.apply_hamiltonian_projected(&masked, &mut lambda);
    let mut gradient = vec![0.0f64; params.num_slots()];

    // Map each instruction index to its compiled op position.
    let mut inst_to_op: FxHashMap<usize, usize> = FxHashMap::default();
    for (op_idx, sources) in plan.op_sources.iter().enumerate() {
        for &inst_idx in sources {
            inst_to_op.insert(inst_idx, op_idx);
        }
    }

    let mut links_per_op: Vec<SmallVec<[ParamLink; 2]>> = vec![SmallVec::new(); plan.ops.len()];
    let mut earliest_op: Option<usize> = None;
    for &link in params.links() {
        if let Some(&op_idx) = inst_to_op.get(&link.instruction) {
            links_per_op[op_idx].push(link);
            earliest_op = Some(earliest_op.map_or(op_idx, |e| e.min(op_idx)));
        }
        // Links on leading basis-state prefix diagonal gates have provably zero gradient.
    }

    let Some(earliest) = earliest_op else {
        return Ok(Some(ExpectationGradient { value, gradient }));
    };

    for op_idx in (earliest..plan.ops.len()).rev() {
        let op_links = &links_per_op[op_idx];
        if !op_links.is_empty() {
            match &plan.ops[op_idx] {
                SubspaceOp::DiagLayer(_) => {
                    let mut zmasks: Vec<u64> = Vec::with_capacity(op_links.len());
                    for link in op_links {
                        let Instruction::Gate { gate, targets } =
                            &circuit.instructions[link.instruction]
                        else {
                            unreachable!("validated parameter link points to a gate");
                        };
                        let kind = gate
                            .pauli_generator()
                            .expect("validated parameter link is differentiable");
                        let (_xm, zm, _ny) = generator_masks(kind, targets);
                        debug_assert_eq!(_xm, 0);
                        debug_assert_eq!(_ny, 0);
                        zmasks.push(zm as u64);
                    }
                    let im_vals = phi.diag_sandwiches_im(&lambda, &zmasks);
                    for (link, im_val) in op_links.iter().zip(im_vals) {
                        gradient[link.slot] += link.scale * im_val;
                    }
                }
                SubspaceOp::Mix2q(_) | SubspaceOp::Mix4q(_) => {
                    for link in op_links {
                        let Instruction::Gate { gate, targets } =
                            &circuit.instructions[link.instruction]
                        else {
                            unreachable!("validated parameter link points to a gate");
                        };
                        let kind = gate
                            .pauli_generator()
                            .expect("validated parameter link is differentiable");
                        let (xm, zm, ny) = generator_masks(kind, targets);
                        let im_val = phi.pauli_sandwich(&lambda, xm as u64, zm as u64, ny).im;
                        gradient[link.slot] += link.scale * im_val;
                    }
                }
            }
        }

        if op_idx > earliest {
            phi.apply_op_inverse(&plan.ops[op_idx]);
            lambda.apply_op_inverse(&plan.ops[op_idx]);
        }
    }

    Ok(Some(ExpectationGradient { value, gradient }))
}
