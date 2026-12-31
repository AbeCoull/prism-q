//! Scalar expectation networks and the gate tensors both networks append.

use std::borrow::Cow;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use num_complex::Complex64;
use smallvec::SmallVec;

use crate::backend::tensor_peak_error;
use crate::circuit::prepass::cone::ObservableCone;
use crate::circuit::{Circuit, Instruction};
use crate::error::{PrismError, Result};
use crate::gates::{Gate, mcu_matrix};
#[cfg(feature = "bench-internal")]
use crate::limits::LimitSource;
use crate::limits::ResolvedLimits;
use crate::pauli::{PauliAxis, PauliTerm};

use super::LegId;
use super::plan::{
    CompetingWinner, ContractionPlan, TensorMeta, greedy_plan, needs_refinement, plan_pairs,
    refine_competing_networks, refine_network,
};
use super::slice::{
    ContractionLimits, LAST_DISCARDED, LAST_SLICE_COUNT, SlicePlan, choose_slices, contract_slices,
    contract_within_with_pool,
};
use super::tensor::{BufferPool, Tensor};
use crate::hash::FxHashMap;

type PauliSlotList = SmallVec<[(usize, usize); 8]>;
type Support = SmallVec<[usize; 8]>;
type PlannedSupport = (ScalarExpectationNetwork, PauliSlotList, ContractionPlan);
type PlannedScalar = (ScalarExpectationNetwork, ContractionPlan, Option<SlicePlan>);

/// Positions of the observables on each support, supports in order of first use. They
/// share one network, so its cone has to hold for every axis the batch asks of that
/// support.
fn support_groups(observables: &[Vec<PauliTerm>]) -> Vec<Vec<usize>> {
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut by_support: FxHashMap<Support, usize> = FxHashMap::default();
    for (index, observable) in observables.iter().enumerate() {
        let group = *by_support
            .entry(sorted_support(observable))
            .or_insert_with(|| {
                groups.push(Vec::new());
                groups.len() - 1
            });
        groups[group].push(index);
    }
    groups
}

/// Supports times instructions from which a batch is planned across workers. Every
/// support walks the whole circuit for its cone. `tn/observable_set/few_2_d8` sits just
/// past it.
#[cfg(feature = "parallel")]
pub(super) const MIN_PAR_PLAN_WORK: usize = 1 << 12;

/// Map `items` in order, across workers from [`MIN_PAR_PLAN_WORK`] of `work`.
#[cfg(feature = "parallel")]
fn map_batch<T: Send, R: Send>(
    items: Vec<T>,
    work: usize,
    f: impl Fn(T) -> R + Sync + Send,
) -> Vec<R> {
    if items.len() < 2 || work < MIN_PAR_PLAN_WORK || crate::backend::serial_kernels() {
        return items.into_iter().map(f).collect();
    }
    map_across_workers(items, f)
}

#[cfg(not(feature = "parallel"))]
fn map_batch<T, R>(items: Vec<T>, _work: usize, f: impl Fn(T) -> R) -> Vec<R> {
    items.into_iter().map(f).collect()
}

/// Map `items` in order, each one a task with serial kernels.
#[cfg(feature = "parallel")]
fn map_across_workers<T: Send, R: Send>(items: Vec<T>, f: impl Fn(T) -> R + Sync + Send) -> Vec<R> {
    use rayon::prelude::*;
    items
        .into_par_iter()
        .with_max_len(1)
        .map(|item| crate::backend::with_serial_kernels(|| f(item)))
        .collect()
}

/// Lay the network and plan of each group out per observable. The first member of a group
/// takes its network, the rest a copy with their own Paulis.
fn expand_groups(
    observables: &[Vec<PauliTerm>],
    groups: &[Vec<usize>],
    bases: Vec<PlannedSupport>,
    work: usize,
) -> Vec<PlannedScalar> {
    let copies: Vec<(usize, usize)> = groups
        .iter()
        .enumerate()
        .flat_map(|(group, members)| members[1..].iter().map(move |&index| (index, group)))
        .collect();
    let mut planned: Vec<Option<PlannedScalar>> = observables.iter().map(|_| None).collect();
    let copied = map_batch(copies, work, |(index, group)| {
        let (network, slots, plan) = &bases[group];
        let network = network.clone_with_pauli(slots, &observables[index]);
        (index, (network, plan.clone(), None))
    });
    for (index, copy) in copied {
        planned[index] = Some(copy);
    }
    for (members, (network, _, plan)) in groups.iter().zip(bases) {
        planned[members[0]] = Some((network, plan, None));
    }
    planned
        .into_iter()
        .map(|entry| entry.expect("every observable is in one group"))
        .collect()
}

/// Rank-`2k` tensor of a `k`-qubit gate on legs `[out.., in..]`, conjugated for
/// the bra copy when `conjugate` is set.
///
/// A row-major `2^k` by `2^k` matrix is already the tensor's data in that leg
/// order, the first target the most significant bit on each side.
fn gate_tensor(
    mut data: Vec<Complex64>,
    out_legs: &[LegId],
    in_legs: &[LegId],
    conjugate: bool,
) -> Tensor {
    if conjugate {
        data.iter_mut().for_each(|value| *value = value.conj());
    }
    Tensor {
        data,
        shape: SmallVec::from_elem(2, out_legs.len() + in_legs.len()),
        legs: out_legs.iter().chain(in_legs).copied().collect(),
    }
}

/// Push the gate tensor for `data` on `qubits`, reading each qubit's input leg
/// from `legs` and replacing it with an output leg minted from `next_leg`.
pub(super) fn append_gate_tensor(
    tensors: &mut Vec<Tensor>,
    legs: &mut [LegId],
    next_leg: &mut LegId,
    qubits: &[usize],
    data: Vec<Complex64>,
    conjugate: bool,
) {
    let in_legs: SmallVec<[LegId; 6]> = qubits.iter().map(|&q| legs[q]).collect();
    let out_legs: SmallVec<[LegId; 6]> = (*next_leg..*next_leg + qubits.len()).collect();
    *next_leg += qubits.len();
    tensors.push(gate_tensor(data, &out_legs, &in_legs, conjugate));
    for (&q, &leg) in qubits.iter().zip(&out_legs) {
        legs[q] = leg;
    }
}

/// Row-major 2x2 data of the Pauli on `axis`, identity for `None`.
pub(super) fn pauli_matrix_data(axis: Option<PauliAxis>) -> Vec<Complex64> {
    let gate = match axis {
        None => Gate::Id,
        Some(PauliAxis::X) => Gate::X,
        Some(PauliAxis::Y) => Gate::Y,
        Some(PauliAxis::Z) => Gate::Z,
    };
    gate.matrix_2x2().as_flattened().to_vec()
}

/// The Pauli on `axis` as a tensor on legs `[bra, ket]`, identity for `None`.
pub(super) fn pauli_tensor(axis: Option<PauliAxis>, bra_leg: LegId, ket_leg: LegId) -> Tensor {
    gate_tensor(pauli_matrix_data(axis), &[bra_leg], &[ket_leg], false)
}

/// Reject any non-unitary instruction, save point, or gate whose targets do not fit it or
/// the register, once per batch. The cone walk indexes targets without checking them.
fn validate_scalar_circuit(circuit: &Circuit) -> Result<()> {
    for instruction in &circuit.instructions {
        match instruction {
            Instruction::Gate { gate, targets } => {
                let lists_own_qubits = matches!(
                    gate,
                    Gate::BatchRzz(_)
                        | Gate::DiagonalBatch(_)
                        | Gate::MultiFused(_)
                        | Gate::Multi2q(_)
                ) || (matches!(gate, Gate::BatchPhase(_))
                    && !targets.is_empty());
                if !lists_own_qubits && targets.len() != gate.num_qubits() {
                    return Err(PrismError::GateArity {
                        gate: gate.name().to_string(),
                        expected: gate.num_qubits(),
                        got: targets.len(),
                    });
                }
                for_each_gate_tensor_qubit(gate, targets, |q| {
                    if q >= circuit.num_qubits {
                        return Err(PrismError::InvalidQubit {
                            index: q,
                            register_size: circuit.num_qubits,
                        });
                    }
                    Ok(())
                })?;
            }
            Instruction::Barrier { .. } => {}
            Instruction::Save { label, .. } => {
                return Err(crate::backend::save_not_applied("TensorNetwork", label));
            }
            Instruction::Measure { .. }
            | Instruction::Reset { .. }
            | Instruction::Conditional { .. }
            | Instruction::Region(_) => {
                return Err(PrismError::BackendUnsupported {
                    backend: "tensor_network_scalar".to_string(),
                    operation: format!("non-unitary instruction {instruction:?}"),
                });
            }
        }
    }
    Ok(())
}

/// Sorted support qubits of `terms` (caller already validated uniqueness).
pub(super) fn sorted_support(terms: &[PauliTerm]) -> SmallVec<[usize; 8]> {
    let mut support: SmallVec<[usize; 8]> = terms.iter().map(|t| t.qubit).collect();
    support.sort_unstable();
    support
}

/// Reset `axes`, one slot per qubit, and fill it from a joint Pauli observable.
///
/// The checks match [`crate::observable::validate_observable`]; `owner` leads the
/// duplicate-factor message.
pub(super) fn observable_axes(
    terms: &[PauliTerm],
    axes: &mut [Option<PauliAxis>],
    owner: &str,
) -> Result<()> {
    axes.fill(None);
    for term in terms {
        if term.qubit >= axes.len() {
            return Err(PrismError::InvalidQubit {
                index: term.qubit,
                register_size: axes.len(),
            });
        }
        if axes[term.qubit].is_some() {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "{owner} observable has duplicate factor on qubit {}",
                    term.qubit
                ),
            });
        }
        axes[term.qubit] = Some(term.axis);
    }
    Ok(())
}

/// Gates of a validated `circuit` that can change any of `observables`.
fn observable_cone<'a>(
    circuit: &Circuit,
    observables: impl IntoIterator<Item = &'a [PauliTerm]>,
) -> Result<ObservableCone> {
    ObservableCone::new(circuit, observables).ok_or_else(|| PrismError::BackendUnsupported {
        backend: "tensor_network_scalar".to_string(),
        operation: "QFT block scalar contraction without prior expansion".to_string(),
    })
}

pub(super) struct ScalarExpectationNetwork {
    pub(super) tensors: Vec<Tensor>,
    pub(super) ket_legs: Vec<LegId>,
    pub(super) bra_legs: Vec<LegId>,
    pub(super) next_leg: LegId,
}

impl ScalarExpectationNetwork {
    /// Network over `num_qubits` with a `|0>` ket and bra only for the qubits
    /// `in_cone` marks; the others never receive a tensor.
    pub(super) fn new(num_qubits: usize, in_cone: &[bool]) -> Self {
        let mut network = Self {
            tensors: Vec::new(),
            ket_legs: vec![LegId::MAX; num_qubits],
            bra_legs: vec![LegId::MAX; num_qubits],
            next_leg: 0,
        };
        let zero_state = vec![Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)];
        for q in (0..num_qubits).filter(|&q| in_cone[q]) {
            let ket_leg = network.fresh_leg();
            network.ket_legs[q] = ket_leg;
            network.tensors.push(Tensor {
                data: zero_state.clone(),
                shape: smallvec::smallvec![2],
                legs: smallvec::smallvec![ket_leg],
            });

            let bra_leg = network.fresh_leg();
            network.bra_legs[q] = bra_leg;
            network.tensors.push(Tensor {
                data: zero_state.clone(),
                shape: smallvec::smallvec![2],
                legs: smallvec::smallvec![bra_leg],
            });
        }
        network
    }

    fn fresh_leg(&mut self) -> LegId {
        let leg = self.next_leg;
        self.next_leg += 1;
        leg
    }

    /// Append the gate tensor for `data` on `qubits` to the ket side, or to the
    /// conjugated bra side when `conjugate` is set.
    fn append_matrix(&mut self, qubits: &[usize], data: Vec<Complex64>, conjugate: bool) {
        let legs = if conjugate {
            &mut self.bra_legs
        } else {
            &mut self.ket_legs
        };
        append_gate_tensor(
            &mut self.tensors,
            legs,
            &mut self.next_leg,
            qubits,
            data,
            conjugate,
        );
    }

    /// `<0| U^dag P U |0>` over the backward light cone of `terms`, rejecting any
    /// instruction that is not a unitary gate or a barrier. A gate outside the cone,
    /// or one the observable commutes with when it is reached, cancels against its
    /// adjoint, and a qubit no kept gate touches closes to `<0|0> = 1`, so neither
    /// enters the network. Gates are screened before any matrix is built, so the
    /// build costs the cone rather than the circuit.
    pub(super) fn for_observable(circuit: &Circuit, terms: &[PauliTerm]) -> Result<Self> {
        Self::for_observable_bounded(circuit, terms, None)?.ok_or_else(|| {
            PrismError::InvalidParameter {
                message: "unbounded observable network unexpectedly exceeded gate bound".into(),
            }
        })
    }

    pub(super) fn for_observable_bounded(
        circuit: &Circuit,
        terms: &[PauliTerm],
        max_gate_elements: Option<usize>,
    ) -> Result<Option<Self>> {
        let num_qubits = circuit.num_qubits;
        let mut axes = vec![None; num_qubits];
        observable_axes(terms, &mut axes, "tensor-network scalar")?;
        validate_scalar_circuit(circuit)?;
        let cone = observable_cone(circuit, [terms])?;
        Self::for_observable_validated(circuit, &axes, &cone, max_gate_elements)
            .map(|opt| opt.map(|(network, _)| network))
    }

    /// Build the backward-cone network for a pre-validated unitary `circuit`
    /// from the gates `cone` keeps. Also returns `(qubit, tensor_slot)` for every
    /// non-identity Pauli tensor so later observables with identical support can
    /// clone and patch in place.
    fn for_observable_validated(
        circuit: &Circuit,
        axes: &[Option<PauliAxis>],
        cone: &ObservableCone,
        max_gate_elements: Option<usize>,
    ) -> Result<Option<(Self, PauliSlotList)>> {
        let num_qubits = circuit.num_qubits;
        let mut ops = Vec::new();
        for (index, instruction) in circuit.instructions.iter().enumerate() {
            let Instruction::Gate { gate, targets } = instruction else {
                continue;
            };
            if !cone.keeps(index) {
                continue;
            }
            if let Some(edges) = cone.kept_edges(index) {
                ops.extend(edges.iter().map(|&(q0, q1, theta)| {
                    GateTensorOp::TwoQ(q0, q1, Gate::Rzz(theta).matrix_4x4())
                }));
                continue;
            }
            if let Some(bound) = max_gate_elements
                && gate_tensor_exceeds_bound(gate, bound)
            {
                return Ok(None);
            }
            for_each_gate_tensor(gate, targets, num_qubits, |op| {
                ops.push(op);
                Ok(())
            })?;
        }

        // The cone keeps a batched gate whole; screen its members by the qubits they touch.
        let mut in_cone: Vec<bool> = axes.iter().map(Option::is_some).collect();
        let mut keep = vec![false; ops.len()];
        for (kept, op) in keep.iter_mut().zip(&ops).rev() {
            let qubits = op.qubits();
            if qubits.iter().any(|&q| in_cone[q]) {
                *kept = true;
                for q in qubits {
                    in_cone[q] = true;
                }
            }
        }

        let mut network = Self::new(num_qubits, &in_cone);
        for (op, kept) in ops.into_iter().zip(keep) {
            if kept {
                network.append_op(op);
            }
        }
        let mut support_slots: SmallVec<[(usize, usize); 8]> = SmallVec::new();
        for (qubit, &axis) in axes.iter().enumerate() {
            if in_cone[qubit] {
                let slot = network.tensors.len();
                if axis.is_some() {
                    support_slots.push((qubit, slot));
                }
                network.tensors.push(pauli_tensor(
                    axis,
                    network.bra_legs[qubit],
                    network.ket_legs[qubit],
                ));
            }
        }
        Ok(Some((network, support_slots)))
    }

    fn clone_with_pauli(&self, support_slots: &[(usize, usize)], terms: &[PauliTerm]) -> Self {
        let mut tensors = self.tensors.clone();
        for term in terms {
            let (_, slot) = support_slots
                .iter()
                .find(|&&(q, _)| q == term.qubit)
                .expect("cloned support template covers every observable qubit");
            tensors[*slot].data = pauli_matrix_data(Some(term.axis));
        }
        Self {
            tensors,
            ket_legs: Vec::new(),
            bra_legs: Vec::new(),
            next_leg: self.next_leg,
        }
    }

    pub(super) fn append_op(&mut self, op: GateTensorOp<'_>) {
        match op {
            GateTensorOp::OneQ(q, mat) => {
                self.append_matrix(&[q], mat.as_flattened().to_vec(), false);
                self.append_matrix(&[q], mat.as_flattened().to_vec(), true);
            }
            GateTensorOp::TwoQ(q0, q1, mat) => {
                self.append_matrix(&[q0, q1], mat.as_flattened().to_vec(), false);
                self.append_matrix(&[q0, q1], mat.as_flattened().to_vec(), true);
            }
            GateTensorOp::NQ(qubits, matrix) => {
                self.append_matrix(qubits, matrix.clone(), false);
                self.append_matrix(qubits, matrix, true);
            }
        }
    }

    fn contract_on(self, plan: &ContractionPlan, limits: ContractionLimits) -> Result<f64> {
        let mut pool = BufferPool::default();
        self.contract_prepared_with_pool(plan, None, limits, &mut pool)
    }

    fn contract_prepared_with_pool(
        mut self,
        plan: &ContractionPlan,
        slice: Option<&SlicePlan>,
        limits: ContractionLimits,
        pool: &mut BufferPool,
    ) -> Result<f64> {
        if self.tensors.is_empty() {
            return Ok(1.0);
        }
        let result = if let Some(slice) = slice {
            LAST_DISCARDED.with(|weight| weight.set(0.0));
            LAST_SLICE_COUNT.with(|count| count.set(slice.count));
            contract_slices(&self.tensors, plan, slice, limits.peak_cap)
        } else {
            contract_within_with_pool(
                &mut self.tensors,
                plan,
                limits,
                "tensor_network_scalar",
                "scalar expectation",
                pool,
            )?
        };
        if result.data.len() != 1 || !result.legs.is_empty() {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "tensor-network scalar contraction left {} amplitudes and {} open legs",
                    result.data.len(),
                    result.legs.len()
                ),
            });
        }
        Ok(result.data[0].re)
    }
}

/// Plan total, in elements, from which the fused circuit's network competes
/// with the unfused one.
///
/// Fusion trades tensor count for tensor size, and which side contracts faster
/// follows the plan total: on a 4-row grid with `Z` on every qubit the fused
/// plan totals 573k elements against 3.1M at 16 qubits and runs 3x faster,
/// while at 20 qubits it totals 5.6M against 4.0M and runs 1.4x slower.
/// Fusing and planning the second network costs about 0.3 ms, under 5% of a
/// contraction this size; a local observable's cone stays far below it.
pub(super) const FUSED_PLAN_TOTAL: usize = 1 << 18;

/// Contract `<0| U^dag P U |0>` without materializing a full statevector.
pub(crate) fn expectation_zero_state(
    circuit: &Circuit,
    pauli_terms: &[PauliTerm],
    limits: &ResolvedLimits,
) -> Result<f64> {
    limits.validate()?;
    contract_scalar(circuit, pauli_terms, ContractionLimits::new(limits, None))
}

/// Contract the observable's network, or the fused circuit's when its plan is
/// lower by peak then total.
fn contract_scalar(
    circuit: &Circuit,
    pauli_terms: &[PauliTerm],
    limits: ContractionLimits,
) -> Result<f64> {
    let (network, plan) = plan_scalar(circuit, pauli_terms)?;
    network.contract_on(&plan, limits)
}

fn expand_multi_pauli_rotations(circuit: &Circuit) -> Cow<'_, Circuit> {
    let has_multi = circuit.instructions.iter().any(|inst| {
        matches!(
            inst,
            Instruction::Gate {
                gate: Gate::MultiPauliRot(_),
                ..
            }
        )
    });
    if !has_multi {
        return Cow::Borrowed(circuit);
    }
    let mut out = Vec::with_capacity(circuit.instructions.len() * 2);
    for inst in &circuit.instructions {
        if let Instruction::Gate {
            gate: Gate::MultiPauliRot(data),
            ..
        } = inst
        {
            data.for_each_rotation(|theta, targets, axes| {
                if !targets.is_empty() {
                    crate::circuit::pauli_rotation_lowering(theta, targets, axes, |gate, tgts| {
                        out.push(Instruction::Gate {
                            gate,
                            targets: SmallVec::from_slice(tgts),
                        });
                    });
                }
            });
        } else {
            out.push(inst.clone());
        }
    }
    Cow::Owned(circuit.with_instructions(out))
}

fn expand_scalar_circuit(circuit: &Circuit) -> Cow<'_, Circuit> {
    let circuit = match crate::circuit::expand_qft_blocks(circuit) {
        Cow::Borrowed(c) => crate::circuit::expand_pauli_rotations(c),
        Cow::Owned(c) => match crate::circuit::expand_pauli_rotations(&c) {
            Cow::Borrowed(_) => Cow::Owned(c),
            Cow::Owned(expanded) => Cow::Owned(expanded),
        },
    };
    match circuit {
        Cow::Borrowed(c) => expand_multi_pauli_rotations(c),
        Cow::Owned(c) => match expand_multi_pauli_rotations(&c) {
            Cow::Borrowed(_) => Cow::Owned(c),
            Cow::Owned(expanded) => Cow::Owned(expanded),
        },
    }
}

fn plan_scalar(
    circuit: &Circuit,
    pauli_terms: &[PauliTerm],
) -> Result<(ScalarExpectationNetwork, ContractionPlan)> {
    let circuit = expand_scalar_circuit(circuit);
    let network = ScalarExpectationNetwork::for_observable(&circuit, pauli_terms)?;
    let (network, (), plan) = plan_against_fused(network, (), || {
        match crate::circuit::fusion::fuse_circuit(&circuit, true) {
            Cow::Owned(fused) => {
                let network = ScalarExpectationNetwork::for_observable(&fused, pauli_terms)?;
                Ok(Some((network, ())))
            }
            Cow::Borrowed(_) => Ok(None),
        }
    })?;
    Ok((network, plan))
}

/// A network with its greedy plan. `slots` travels with whichever network is kept.
pub(super) struct Candidate<S> {
    network: ScalarExpectationNetwork,
    slots: S,
    greedy: ContractionPlan,
}

/// Outcome of the greedy pass over a network and its fused competitor.
pub(super) enum Draft<S> {
    Settled(ScalarExpectationNetwork, S, ContractionPlan),
    /// Past the refinement thresholds, where settling costs more than every pass before it.
    Contested(Candidate<S>, Option<Candidate<S>>),
}

impl<S> Draft<S> {
    /// Plan `network` greedily against the fused circuit's network from `fused`.
    ///
    /// The two greedy plans are compared before either is refined: refinement costs
    /// more than contracting a plan under its thresholds, and one network often
    /// stays under them when the other does not.
    pub(super) fn new(
        mut network: ScalarExpectationNetwork,
        slots: S,
        fused: impl FnOnce() -> Result<Option<(ScalarExpectationNetwork, S)>>,
    ) -> Result<Self> {
        if network.tensors.is_empty() {
            let plan = ContractionPlan {
                pairs: Vec::new(),
                peak: 1,
                total: 0,
            };
            return Ok(Self::Settled(network, slots, plan));
        }
        let greedy = greedy_plan(&network.tensors);
        let fused = if greedy.total < FUSED_PLAN_TOTAL {
            None
        } else {
            fused()?
        };
        let Some((fused_network, fused_slots)) = fused else {
            if needs_refinement(&greedy) {
                let own = Candidate {
                    network,
                    slots,
                    greedy,
                };
                return Ok(Self::Contested(own, None));
            }
            let plan = refine_network(&mut network.tensors, greedy);
            return Ok(Self::Settled(network, slots, plan));
        };
        let fused_greedy = greedy_plan(&fused_network.tensors);
        if (fused_greedy.peak, fused_greedy.total) < (greedy.peak, greedy.total) {
            if !needs_refinement(&fused_greedy) {
                return Ok(Self::Settled(fused_network, fused_slots, fused_greedy));
            }
        } else if !needs_refinement(&greedy) {
            return Ok(Self::Settled(network, slots, greedy));
        }
        Ok(Self::Contested(
            Candidate {
                network,
                slots,
                greedy,
            },
            Some(Candidate {
                network: fused_network,
                slots: fused_slots,
                greedy: fused_greedy,
            }),
        ))
    }

    /// Refine what is still contested and keep the better plan by peak (breaking ties by
    /// multiply-add count above the HyperCut peak threshold and by total element count at
    /// or below it).
    fn settle(self) -> (ScalarExpectationNetwork, S, ContractionPlan) {
        match self {
            Self::Settled(network, slots, plan) => (network, slots, plan),
            Self::Contested(mut own, None) => {
                let plan = refine_network(&mut own.network.tensors, own.greedy);
                (own.network, own.slots, plan)
            }
            Self::Contested(mut own, Some(mut fused)) => {
                match refine_competing_networks(
                    &mut own.network.tensors,
                    own.greedy,
                    None,
                    &mut fused.network.tensors,
                    fused.greedy,
                    false,
                    Some(FUSED_PLAN_TOTAL),
                    false,
                ) {
                    CompetingWinner::First(plan) => (own.network, own.slots, plan),
                    CompetingWinner::Second(plan) => (fused.network, fused.slots, plan),
                }
            }
        }
    }
}

/// Settle `drafts` in order. One refinement splits across workers by itself, so they run
/// side by side only when there is one for every worker.
pub(super) fn settle_drafts<S: Send>(
    drafts: Vec<Draft<S>>,
) -> Vec<(ScalarExpectationNetwork, S, ContractionPlan)> {
    #[cfg(feature = "parallel")]
    {
        let contested = drafts
            .iter()
            .filter(|draft| matches!(draft, Draft::Contested(..)))
            .count();
        if contested >= rayon::current_num_threads() && !crate::backend::serial_kernels() {
            return map_across_workers(drafts, Draft::settle);
        }
    }
    drafts.into_iter().map(Draft::settle).collect()
}

/// Plan `network`, or the fused circuit's network from `fused` when its plan is better.
pub(super) fn plan_against_fused<S>(
    network: ScalarExpectationNetwork,
    slots: S,
    fused: impl FnOnce() -> Result<Option<(ScalarExpectationNetwork, S)>>,
) -> Result<(ScalarExpectationNetwork, S, ContractionPlan)> {
    Draft::new(network, slots, fused).map(Draft::settle)
}

/// Largest greedy-tree intermediate, in elements, under which the `Auto`
/// expectation route below the statevector cap takes the scalar path. Measured
/// over 24 circuits: every family the scalar path beat the statevector on stayed
/// under it for every observable, every family it lost to crossed it, and the
/// bounded pass that decides costs 1 to 22 ms.
pub(crate) const AUTO_EXPECTATION_PEAK_BOUND: usize = 1 << 12;

/// Scalar networks with carried contraction trees and optional slice plans.
pub(crate) struct BoundedExpectations {
    planned: Vec<PlannedScalar>,
    failure: Option<PrismError>,
}

impl BoundedExpectations {
    pub(crate) fn with_limits(mut self, limits: &ResolvedLimits) -> Self {
        let limits = ContractionLimits::new(limits, None);
        for (network, plan, slice) in &mut self.planned {
            if plan.peak > limits.peak_cap {
                let metas: Vec<_> = network.tensors.iter().map(TensorMeta::of).collect();
                *slice = choose_slices(&metas, plan, limits);
                if slice.is_none() {
                    self.failure = Some(tensor_peak_error(
                        "tensor_network_scalar",
                        "scalar expectation",
                        plan.peak,
                        limits.peak_cap,
                        limits.peak_source,
                    ));
                    break;
                }
            }
        }
        self
    }

    pub(crate) fn failure(&self) -> Option<&PrismError> {
        self.failure.as_ref()
    }

    pub(crate) fn contract(self, limits: &ResolvedLimits) -> Result<Vec<f64>> {
        if let Some(error) = self.failure {
            return Err(error);
        }
        let limits = ContractionLimits::new(limits, None);
        #[cfg(feature = "parallel")]
        if self.planned.len() >= 2
            && self.planned.iter().all(|(_, plan, slice)| {
                slice.is_none() && plan.peak < crate::backend::gemm::MIN_FAER_GEMM_WORK
            })
        {
            let max_peak = self
                .planned
                .iter()
                .map(|(_, plan, _)| plan.peak)
                .max()
                .unwrap_or(0);
            let workers = rayon::current_num_threads().min(self.planned.len());
            if max_peak.saturating_mul(workers) <= limits.peak_cap {
                use rayon::prelude::*;
                return self
                    .planned
                    .into_par_iter()
                    .map_init(BufferPool::default, |pool, (network, plan, slice)| {
                        crate::backend::with_serial_kernels(|| {
                            network.contract_prepared_with_pool(&plan, slice.as_ref(), limits, pool)
                        })
                    })
                    .collect();
            }
        }
        let mut pool = BufferPool::default();
        self.planned
            .into_iter()
            .map(|(network, plan, slice)| {
                network.contract_prepared_with_pool(&plan, slice.as_ref(), limits, &mut pool)
            })
            .collect()
    }
}

#[cfg(test)]
thread_local! {
    pub(super) static SCALAR_PLAN_CALLS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

/// Plan `<0| U^dag P U |0>` for every observable with no intermediate over
/// `peak_bound` elements and at most `budget` elements summed over every tree.
/// `None` when a tree crosses either, or the circuit holds an instruction the
/// network cannot append, so the caller falls back to another route.
pub(crate) fn plan_bounded_expectations(
    circuit: &Circuit,
    observables: &[Vec<PauliTerm>],
    peak_bound: usize,
    budget: usize,
) -> Option<Result<BoundedExpectations>> {
    let circuit = expand_scalar_circuit(circuit);
    let num_qubits = circuit.num_qubits;
    let mut axes = vec![None; num_qubits];
    // An invalid observable is an error on every route, an unsupported circuit declines this one.
    for observable in observables {
        if let Err(e) = observable_axes(observable, &mut axes, "tensor-network scalar") {
            return Some(Err(e));
        }
    }
    validate_scalar_circuit(&circuit).ok()?;

    let groups = support_groups(observables);
    let work = groups.len().saturating_mul(circuit.instructions.len());
    let spent = AtomicUsize::new(0);
    let declined = AtomicBool::new(false);
    let plan_group = |members: &Vec<usize>| {
        let mut axes = vec![None; num_qubits];
        observable_axes(&observables[members[0]], &mut axes, "tensor-network scalar").ok()?;
        let cone =
            observable_cone(&circuit, members.iter().map(|&i| observables[i].as_slice())).ok()?;
        let (network, slots) = ScalarExpectationNetwork::for_observable_validated(
            &circuit,
            &axes,
            &cone,
            Some(peak_bound),
        )
        .ok()??;
        let left = budget.checked_sub(spent.load(Ordering::Relaxed))?;
        let metas: Vec<TensorMeta> = network.tensors.iter().map(TensorMeta::of).collect();
        #[cfg(test)]
        SCALAR_PLAN_CALLS.with(|c| c.set(c.get() + 1));
        let plan = plan_pairs(metas, None, peak_bound, left)?;
        let cost = plan.total.saturating_mul(members.len());
        let before = spent.fetch_add(cost, Ordering::Relaxed);
        (before.checked_add(cost)? <= budget).then_some((network, slots, plan))
    };
    let bases: Option<Vec<_>> = map_batch(groups.iter().collect(), work, |members| {
        if declined.load(Ordering::Relaxed) {
            return None;
        }
        let base = plan_group(members);
        if base.is_none() {
            declined.store(true, Ordering::Relaxed);
        }
        base
    })
    .into_iter()
    .collect();
    Some(Ok(BoundedExpectations {
        planned: expand_groups(observables, &groups, bases?, work),
        failure: None,
    }))
}

/// Gates on two or more qubits in the inverse light cones of `observables`,
/// summed over the observables; stops counting once the sum passes `limit`.
/// Observable qubits must lie in the register.
pub(crate) fn cone_entangling_gates(
    circuit: &Circuit,
    observables: &[Vec<PauliTerm>],
    limit: usize,
) -> usize {
    let mut in_cone = vec![false; circuit.num_qubits];
    let mut count = 0;
    for observable in observables {
        in_cone.fill(false);
        for term in observable {
            in_cone[term.qubit] = true;
        }
        for instruction in circuit.instructions.iter().rev() {
            let Instruction::Gate { gate, targets } = instruction else {
                continue;
            };
            let mut touches = false;
            let mut width = 0;
            for_each_gate_tensor_qubit(gate, targets, |q| {
                touches |= in_cone[q];
                width += 1;
                Ok(())
            })
            .expect("the visitor never fails");
            if !touches {
                continue;
            }
            for_each_gate_tensor_qubit(gate, targets, |q| {
                in_cone[q] = true;
                Ok(())
            })
            .expect("the visitor never fails");
            if width > 1 {
                count += 1;
                if count > limit {
                    return count;
                }
            }
        }
    }
    count
}

pub(crate) fn plan_expectations(
    circuit: &Circuit,
    observables: &[Vec<PauliTerm>],
    limits: &ResolvedLimits,
) -> Result<BoundedExpectations> {
    let circuit = expand_scalar_circuit(circuit);
    let num_qubits = circuit.num_qubits;
    let mut axes = vec![None; num_qubits];
    for observable in observables {
        observable_axes(observable, &mut axes, "tensor-network scalar")?;
    }
    if !observables.is_empty() {
        validate_scalar_circuit(&circuit)?;
    }

    let groups = support_groups(observables);
    let work = groups.len().saturating_mul(circuit.instructions.len());
    // Fusion never enters Rayon, so a worker waiting here waits on running code.
    let fused_circuit: OnceLock<Option<Circuit>> = OnceLock::new();
    let draft_group = |group: &Vec<usize>| {
        let members = || group.iter().map(|&i| observables[i].as_slice());
        let mut axes = vec![None; num_qubits];
        observable_axes(&observables[group[0]], &mut axes, "tensor-network scalar")?;
        let cone = observable_cone(&circuit, members())?;
        let (network, slots) =
            ScalarExpectationNetwork::for_observable_validated(&circuit, &axes, &cone, None)?
                .ok_or_else(|| PrismError::InvalidParameter {
                    message: "unbounded observable network unexpectedly exceeded gate bound".into(),
                })?;
        #[cfg(test)]
        if !network.tensors.is_empty() {
            SCALAR_PLAN_CALLS.with(|c| c.set(c.get() + 1));
        }
        Draft::new(network, slots, || {
            let fused = fused_circuit.get_or_init(|| {
                match crate::circuit::fusion::fuse_circuit(&circuit, true) {
                    Cow::Owned(fused) => Some(fused),
                    Cow::Borrowed(_) => None,
                }
            });
            match fused {
                Some(fused) => ScalarExpectationNetwork::for_observable_validated(
                    fused,
                    &axes,
                    &observable_cone(fused, members())?,
                    None,
                ),
                None => Ok(None),
            }
        })
    };
    let drafts = map_batch(groups.iter().collect(), work, draft_group)
        .into_iter()
        .collect::<Result<Vec<_>>>()?;
    Ok(BoundedExpectations {
        planned: expand_groups(observables, &groups, settle_drafts(drafts), work),
        failure: None,
    }
    .with_limits(limits))
}

/// Bench-visible wrapper over `expectation_zero_state`; not stable API.
#[cfg(feature = "bench-internal")]
pub(crate) fn scalar_expectation(circuit: &Circuit, pauli_terms: &[PauliTerm]) -> Result<f64> {
    expectation_zero_state(circuit, pauli_terms, &ResolvedLimits::process_default())
}

/// [`scalar_expectation`] with the peak cap, slice budget and truncation
/// tolerance supplied rather than read from the environment, so one process
/// can hold rows on both sides of the ceiling; not stable API.
#[cfg(feature = "bench-internal")]
pub(crate) fn scalar_expectation_capped(
    circuit: &Circuit,
    pauli_terms: &[PauliTerm],
    peak_cap: usize,
    slice_budget: usize,
    tolerance: Option<f64>,
) -> Result<f64> {
    contract_scalar(
        circuit,
        pauli_terms,
        ContractionLimits {
            peak_cap,
            peak_source: LimitSource::Request,
            slice_budget,
            tolerance,
        },
    )
}

/// Elementary tensor operation a gate decomposes into when appended to a
/// tensor network. `NQ` carries the full row-major `2^k × 2^k` matrix for
/// multi-controlled unitaries.
pub(super) enum GateTensorOp<'a> {
    OneQ(usize, [[Complex64; 2]; 2]),
    TwoQ(usize, usize, [[Complex64; 4]; 4]),
    NQ(&'a [usize], Vec<Complex64>),
}

impl GateTensorOp<'_> {
    pub(super) fn qubits(&self) -> SmallVec<[usize; 4]> {
        match self {
            GateTensorOp::OneQ(q, _) => smallvec::smallvec![*q],
            GateTensorOp::TwoQ(q0, q1, _) => smallvec::smallvec![*q0, *q1],
            GateTensorOp::NQ(qubits, _) => SmallVec::from_slice(qubits),
        }
    }
}

/// Call `visit` with every qubit an operation of [`for_each_gate_tensor`] on
/// `gate` touches, without building a matrix. `BatchPhase` lists only its control
/// in `targets`, so its phase targets are visited from the data.
fn for_each_gate_tensor_qubit<F>(gate: &Gate, targets: &[usize], mut visit: F) -> Result<()>
where
    F: FnMut(usize) -> Result<()>,
{
    for &q in targets {
        visit(q)?;
    }
    if let Gate::BatchPhase(data) = gate {
        for &(q, _) in &data.phases {
            visit(q)?;
        }
    }
    Ok(())
}

fn gate_tensor_exceeds_bound(gate: &Gate, peak_bound: usize) -> bool {
    if let Gate::Mcu(data) = gate {
        let legs = (data.num_controls as usize + 1).saturating_mul(2);
        return u32::try_from(legs)
            .ok()
            .and_then(|shift| 1usize.checked_shl(shift))
            .is_none_or(|elements| elements > peak_bound);
    }
    if let Gate::Unitary(data) = gate {
        return data.matrix().len() > peak_bound;
    }
    false
}

/// Decompose `gate` into the elementary 1q/2q/nq matrix operations a tensor
/// network applies, invoking `emit` once per operation in application order.
///
/// Shared by the deferred-contraction backend
/// ([`TensorNetworkBackend`](super::TensorNetworkBackend), which appends ket tensors
/// only) and the scalar-expectation network
/// ([`ScalarExpectationNetwork`], which appends a conjugated ket+bra pair). The
/// two differ only in their sink, so routing both through this keeps their gate
/// coverage and matrices identical.
pub(super) fn for_each_gate_tensor<'a, F>(
    gate: &Gate,
    targets: &'a [usize],
    num_qubits: usize,
    mut emit: F,
) -> Result<()>
where
    F: FnMut(GateTensorOp<'a>) -> Result<()>,
{
    let check_qubit = |q: usize| -> Result<()> {
        if q >= num_qubits {
            return Err(PrismError::InvalidQubit {
                index: q,
                register_size: num_qubits,
            });
        }
        Ok(())
    };
    let check_arity = |expected: usize| -> Result<()> {
        if targets.len() != expected {
            return Err(PrismError::GateArity {
                gate: gate.name().to_string(),
                expected,
                got: targets.len(),
            });
        }
        for &t in targets {
            check_qubit(t)?;
        }
        Ok(())
    };

    match gate {
        Gate::Rzz(_) | Gate::Cx | Gate::Cz | Gate::Swap | Gate::Cu(_) | Gate::Fused2q(_) => {
            check_arity(2)?;
            emit(GateTensorOp::TwoQ(
                targets[0],
                targets[1],
                gate.matrix_4x4(),
            ))
        }
        Gate::Mcu(data) => {
            check_arity(data.num_controls as usize + 1)?;
            let full = mcu_matrix(data.num_controls as usize, &data.mat);
            emit(GateTensorOp::NQ(targets, full))
        }
        Gate::Unitary(data) => {
            check_arity(data.num_qubits())?;
            emit(GateTensorOp::NQ(targets, data.matrix().to_vec()))
        }
        Gate::BatchPhase(data) => {
            if targets.is_empty() {
                return Err(PrismError::GateArity {
                    gate: gate.name().to_string(),
                    expected: 1,
                    got: 0,
                });
            }
            check_qubit(targets[0])?;
            let one = Complex64::new(1.0, 0.0);
            let zero = Complex64::new(0.0, 0.0);
            for &(target_qubit, phase) in &data.phases {
                let mat = [
                    [one, zero, zero, zero],
                    [zero, one, zero, zero],
                    [zero, zero, one, zero],
                    [zero, zero, zero, phase],
                ];
                emit(GateTensorOp::TwoQ(targets[0], target_qubit, mat))?;
            }
            Ok(())
        }
        Gate::BatchRzz(data) => {
            for &(q0, q1, theta) in &data.edges {
                emit(GateTensorOp::TwoQ(q0, q1, Gate::Rzz(theta).matrix_4x4()))?;
            }
            Ok(())
        }
        Gate::DiagonalBatch(data) => {
            for entry in &data.entries {
                if let Some((q, mat)) = entry.as_1q_matrix() {
                    emit(GateTensorOp::OneQ(q, mat))?;
                } else if let Some((q0, q1, mat)) = entry.as_2q_matrix() {
                    emit(GateTensorOp::TwoQ(q0, q1, mat))?;
                }
            }
            Ok(())
        }
        Gate::MultiFused(data) => {
            for &(target, ref mat) in &data.gates {
                emit(GateTensorOp::OneQ(target, *mat))?;
            }
            Ok(())
        }
        Gate::Multi2q(data) => {
            for &(q0, q1, ref mat) in &data.gates {
                emit(GateTensorOp::TwoQ(q0, q1, *mat))?;
            }
            Ok(())
        }
        Gate::QftBlock { .. } => Err(PrismError::BackendUnsupported {
            backend: "tensor_network".to_string(),
            operation: "QFT block scalar contraction without prior expansion".to_string(),
        }),
        _ => {
            check_arity(1)?;
            emit(GateTensorOp::OneQ(targets[0], gate.matrix_2x2()))
        }
    }
}

#[cfg(test)]
mod batch_tests {
    use super::*;
    use crate::backend::Backend;
    use crate::backend::statevector::StatevectorBackend;
    use crate::backend::tensornetwork::TensorNetworkBackend;

    #[test]
    fn identical_support_observables_reuse_contraction_plan_and_match_sv() {
        let circuit = crate::circuits::brickwork_circuit(12, 4, 42);
        let observables = vec![
            vec![PauliTerm::x(4)],
            vec![PauliTerm::y(4)],
            vec![PauliTerm::z(4)],
            vec![PauliTerm::x(4), PauliTerm::z(5)],
            vec![PauliTerm::y(4), PauliTerm::y(5)],
            vec![PauliTerm::z(4), PauliTerm::x(5)],
        ];
        let limits = ResolvedLimits::process_default();

        let mut sv = StatevectorBackend::new(42);
        sv.init(circuit.num_qubits, 0).unwrap();
        sv.apply_instructions(&circuit.instructions).unwrap();
        let expected = sv.pauli_expectations(&observables).unwrap();

        SCALAR_PLAN_CALLS.with(|c| c.set(0));
        let bounded = plan_bounded_expectations(&circuit, &observables, 1 << 16, usize::MAX)
            .unwrap()
            .unwrap();
        assert_eq!(
            SCALAR_PLAN_CALLS.with(|c| c.get()),
            2,
            "6 observables over 2 unique supports should plan only twice"
        );
        let got_bounded = bounded.contract(&limits).unwrap();

        SCALAR_PLAN_CALLS.with(|c| c.set(0));
        let explicit = plan_expectations(&circuit, &observables, &limits).unwrap();
        assert_eq!(
            SCALAR_PLAN_CALLS.with(|c| c.get()),
            2,
            "plan_expectations should plan only once per unique support"
        );
        let got_explicit = explicit.contract(&limits).unwrap();

        let mut tn = TensorNetworkBackend::new(42);
        tn.init(circuit.num_qubits, 0).unwrap();
        tn.apply_instructions(&circuit.instructions).unwrap();
        let got_backend = tn.pauli_expectations(&observables).unwrap();

        for i in 0..observables.len() {
            assert!(
                (got_bounded[i] - expected[i]).abs() < 1e-11,
                "bounded[{i}]: got {} vs {}",
                got_bounded[i],
                expected[i]
            );
            assert!(
                (got_explicit[i] - expected[i]).abs() < 1e-11,
                "explicit[{i}]: got {} vs {}",
                got_explicit[i],
                expected[i]
            );
            assert!(
                (got_backend[i] - expected[i]).abs() < 1e-11,
                "backend[{i}]: got {} vs {}",
                got_backend[i],
                expected[i]
            );
        }
    }
}
