//! Linear structural analysis of a circuit and its execution constraints.

use std::collections::BTreeMap;

use crate::backend::real_statevector::gate_is_structurally_real;
use crate::circuit::clifford_t::clifford_t_count;
use crate::circuit::{Circuit, Instruction, SaveSpec};
use crate::gates::{DiagEntry, Gate, IDENTITY_EPS, is_diagonal_2x2, is_diagonal_4x4};
use crate::limits::ResolvedLimits;
use crate::pauli::PauliAxis;

use super::super::decomposed::should_decompose;
use super::super::fingerprint::CircuitFingerprint;
use super::super::noise::NoiseModel;
use super::super::thresholds::MIN_DECOMPOSITION_QUBITS;
use super::super::{Query, StartState};

/// Reason why static quantum interaction components cannot be decomposed into
/// independently simulated subcircuits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum IndependenceBlocker {
    /// All qubits already belong to a single connected interaction component.
    SingleComponent,
    /// Classical feedback couples separate quantum components through conditionals or regions.
    ClassicalFeedbackCoupling,
    /// Separate components write to the same classical bit.
    SharedClassicalBitWriter,
    /// Save points observe the full register and block subsystem partitioning.
    SavePointsPresent,
    /// Initial states supplied by the caller can be entangled across qubits.
    InitialStateAttached,
    /// Attached noise models couple or synchronize execution across the full circuit.
    NoiseModelAttached,
    /// Circuit width sits below the automatic decomposition threshold.
    BelowDecompositionThreshold,
    /// Largest independent component is too close to total width to gain from splitting.
    DominantComponentTooLarge,
}

impl IndependenceBlocker {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SingleComponent => "single_component",
            Self::ClassicalFeedbackCoupling => "classical_feedback_coupling",
            Self::SharedClassicalBitWriter => "shared_classical_bit_writer",
            Self::SavePointsPresent => "save_points_present",
            Self::InitialStateAttached => "initial_state_attached",
            Self::NoiseModelAttached => "noise_model_attached",
            Self::BelowDecompositionThreshold => "below_decomposition_threshold",
            Self::DominantComponentTooLarge => "dominant_component_too_large",
        }
    }
}

/// Structural statistics and routing properties of a circuit.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct CircuitStructure {
    pub num_qubits: usize,
    pub num_classical_bits: usize,
    pub instruction_count: usize,
    pub gate_count: usize,
    pub depth: usize,
    pub single_qubit_gates: usize,
    pub two_qubit_gates: usize,
    pub multi_qubit_gates: usize,
    pub gate_histogram: BTreeMap<String, usize>,
    pub measurement_count: usize,
    pub reset_count: usize,
    pub conditional_count: usize,
    pub guarded_region_count: usize,
    pub save_point_count: usize,
    /// Count of gate operations carrying continuous angle parameters.
    pub parameterized_gate_count: usize,
    /// Number of parameter links when supplied via a gradient query, else `None`.
    pub linked_parameter_count: Option<usize>,
    pub max_gate_width: usize,
    pub is_clifford_only: bool,
    pub clifford_gate_count: usize,
    pub non_clifford_gate_count: usize,
    pub clifford_gate_fraction: f64,
    pub t_gate_count: usize,
    pub tdg_gate_count: usize,
    /// Total T count after Clifford+T lowering (includes pi/4 rotations), or `None` if
    /// the circuit contains gates outside the Clifford+T subset.
    pub lowered_t_count: Option<usize>,
    pub is_clifford_plus_t: bool,
    pub is_real_eligible: bool,
    pub diagonal_gate_count: usize,
    pub diagonal_gate_fraction: f64,
    pub is_sparse_friendly: bool,
    pub is_product_state_eligible: bool,
    pub has_entangling_gates: bool,
    pub has_dynamic_ops: bool,
    pub has_mid_circuit_measurements: bool,
    pub has_terminal_measurements_only: bool,
    pub has_noise: bool,
    pub has_initial_state: bool,
    pub max_interaction_distance: usize,
    pub is_nearest_neighbor: bool,
    /// True when the two-qubit interaction graph admits a 1D nearest-neighbor qubit order.
    pub is_1d_reorderable: bool,
    /// Connected components of the static quantum gate interaction graph (ignoring classical
    /// dependencies, noise, and initial states).
    pub interaction_component_count: usize,
    pub interaction_largest_component: usize,
    /// Descending size distribution of static quantum gate interaction components.
    pub interaction_component_sizes: Vec<usize>,
    /// Components that are safe to simulate independently after accounting for classical
    /// dependencies, shared measurement writers, noise, initial states, and save points.
    pub independent_component_count: usize,
    pub independent_largest_component: usize,
    /// Descending size distribution of components safe to simulate independently.
    pub independent_component_sizes: Vec<usize>,
    pub can_decompose_independently: bool,
    pub independence_blockers: Vec<IndependenceBlocker>,
    /// Conservative upper bound on `log2` of computational-basis support from `|0...0>`, or
    /// `None` when an initial state supplied by the caller invalidates the `|0...0>` bound.
    pub log2_support_bound: Option<usize>,
    /// Exact upper bound on 1D nearest-neighbor MPS bond dimension within the configured
    /// auto MPS bond cap, or `None` when no static bound was established.
    pub exact_1d_mps_bond: Option<usize>,
}

struct UnionFind {
    parent: Vec<usize>,
    rank: Vec<u8>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            rank: vec![0; n],
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return;
        }
        if self.rank[ra] < self.rank[rb] {
            self.parent[ra] = rb;
        } else if self.rank[ra] > self.rank[rb] {
            self.parent[rb] = ra;
        } else {
            self.parent[rb] = ra;
            self.rank[ra] += 1;
        }
    }

    fn component_sizes(&mut self) -> Vec<usize> {
        let n = self.parent.len();
        if n == 0 {
            return Vec::new();
        }
        let mut counts = vec![0usize; n];
        for q in 0..n {
            let root = self.find(q);
            counts[root] += 1;
        }
        let mut sizes: Vec<usize> = counts.into_iter().filter(|&c| c > 0).collect();
        sizes.sort_unstable_by(|a, b| b.cmp(a));
        sizes
    }
}

fn gate_is_diagonal(gate: &Gate) -> bool {
    match gate {
        Gate::Id
        | Gate::Z
        | Gate::S
        | Gate::Sdg
        | Gate::T
        | Gate::Tdg
        | Gate::Rz(_)
        | Gate::P(_)
        | Gate::Rzz(_)
        | Gate::Cz
        | Gate::BatchPhase(_)
        | Gate::BatchRzz(_)
        | Gate::DiagonalBatch(_) => true,
        Gate::Fused(mat) | Gate::Cu(mat) => is_diagonal_2x2(mat),
        Gate::Mcu(data) => is_diagonal_2x2(data.mat()),
        Gate::Fused2q(mat) => is_diagonal_4x4(mat),
        Gate::MultiFused(data) => data.all_diagonal(),
        Gate::Multi2q(data) => data.gates().iter().all(|(_, _, mat)| is_diagonal_4x4(mat)),
        Gate::PauliRot(data) => data.axes().iter().all(|a| *a == PauliAxis::Z),
        Gate::MultiPauliRot(data) => data.rotations().iter().all(|&(x, _, _)| x == 0),
        Gate::Unitary(data) => {
            let dim = 1usize << data.num_qubits();
            let mat = data.matrix();
            for row in 0..dim {
                for col in 0..dim {
                    if row != col && mat[row * dim + col].norm_sqr() > IDENTITY_EPS * IDENTITY_EPS {
                        return false;
                    }
                }
            }
            true
        }
        Gate::X
        | Gate::Y
        | Gate::H
        | Gate::SX
        | Gate::SXdg
        | Gate::Rx(_)
        | Gate::Ry(_)
        | Gate::Cx
        | Gate::Swap
        | Gate::QftBlock { .. } => false,
    }
}

fn gate_is_parameterized(gate: &Gate) -> bool {
    match gate {
        Gate::Rx(_)
        | Gate::Ry(_)
        | Gate::Rz(_)
        | Gate::P(_)
        | Gate::Rzz(_)
        | Gate::PauliRot(_)
        | Gate::MultiPauliRot(_)
        | Gate::BatchRzz(_) => true,
        Gate::Id
        | Gate::X
        | Gate::Y
        | Gate::Z
        | Gate::H
        | Gate::S
        | Gate::Sdg
        | Gate::T
        | Gate::Tdg
        | Gate::SX
        | Gate::SXdg
        | Gate::Cx
        | Gate::Cz
        | Gate::Swap
        | Gate::Cu(_)
        | Gate::Mcu(_)
        | Gate::Fused(_)
        | Gate::BatchPhase(_)
        | Gate::DiagonalBatch(_)
        | Gate::MultiFused(_)
        | Gate::Fused2q(_)
        | Gate::Multi2q(_)
        | Gate::QftBlock { .. }
        | Gate::Unitary(_) => false,
    }
}

struct ScanAcc {
    instruction_count: usize,
    gate_count: usize,
    single_qubit_gates: usize,
    two_qubit_gates: usize,
    multi_qubit_gates: usize,
    histogram: BTreeMap<&'static str, usize>,
    measurement_count: usize,
    reset_count: usize,
    conditional_count: usize,
    guarded_region_count: usize,
    save_point_count: usize,
    parameterized_gate_count: usize,
    max_gate_width: usize,
    clifford_gate_count: usize,
    non_clifford_gate_count: usize,
    t_gate_count: usize,
    tdg_gate_count: usize,
    lowered_t_sum: usize,
    is_clifford_plus_t: bool,
    is_real_eligible: bool,
    diagonal_gate_count: usize,
    is_sparse_friendly: bool,
    has_entangling_gates: bool,
    max_interaction_distance: usize,
    seen_measurement: bool,
    has_mid_circuit_measurements: bool,
    quantum_uf: UnionFind,
    non_clifford_qubits: Vec<bool>,
}

impl ScanAcc {
    fn new(num_qubits: usize) -> Self {
        Self {
            instruction_count: 0,
            gate_count: 0,
            single_qubit_gates: 0,
            two_qubit_gates: 0,
            multi_qubit_gates: 0,
            histogram: BTreeMap::new(),
            measurement_count: 0,
            reset_count: 0,
            conditional_count: 0,
            guarded_region_count: 0,
            save_point_count: 0,
            parameterized_gate_count: 0,
            max_gate_width: 0,
            clifford_gate_count: 0,
            non_clifford_gate_count: 0,
            t_gate_count: 0,
            tdg_gate_count: 0,
            lowered_t_sum: 0,
            is_clifford_plus_t: true,
            is_real_eligible: true,
            diagonal_gate_count: 0,
            is_sparse_friendly: true,
            has_entangling_gates: false,
            max_interaction_distance: 0,
            seen_measurement: false,
            has_mid_circuit_measurements: false,
            quantum_uf: UnionFind::new(num_qubits),
            non_clifford_qubits: vec![false; num_qubits],
        }
    }

    fn record_edge(&mut self, a: usize, b: usize) {
        if a != b {
            self.quantum_uf.union(a, b);
            self.max_interaction_distance = self.max_interaction_distance.max(a.abs_diff(b));
        }
    }

    fn record_clique(&mut self, qubits: &[usize]) {
        if qubits.len() >= 2 {
            let mut lo = qubits[0];
            let mut hi = qubits[0];
            for &q in &qubits[1..] {
                self.quantum_uf.union(qubits[0], q);
                lo = lo.min(q);
                hi = hi.max(q);
            }
            self.max_interaction_distance = self.max_interaction_distance.max(hi - lo);
        }
    }

    fn mark_non_clifford_qubit(&mut self, q: usize) {
        if let Some(slot) = self.non_clifford_qubits.get_mut(q) {
            *slot = true;
        }
    }

    fn visit_gate(&mut self, gate: &Gate, targets: &[usize]) {
        self.gate_count += 1;
        *self.histogram.entry(gate.name()).or_insert(0) += 1;

        let width = match gate {
            Gate::MultiFused(_) => 1,
            Gate::BatchRzz(_) | Gate::Multi2q(_) => 2,
            Gate::DiagonalBatch(data) => {
                if data.entries().iter().any(|entry| {
                    matches!(
                        entry,
                        DiagEntry::Phase2q { .. } | DiagEntry::Parity2q { .. }
                    )
                }) {
                    2
                } else {
                    1
                }
            }
            Gate::BatchPhase(data) => {
                if data.phases().is_empty() {
                    1
                } else {
                    2
                }
            }
            Gate::QftBlock { num, .. } => usize::from(*num),
            Gate::Id
            | Gate::X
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
            | Gate::Rzz(_)
            | Gate::Cx
            | Gate::Cz
            | Gate::Swap
            | Gate::Cu(_)
            | Gate::Mcu(_)
            | Gate::Fused(_)
            | Gate::Fused2q(_)
            | Gate::PauliRot(_)
            | Gate::MultiPauliRot(_)
            | Gate::Unitary(_) => targets.len().max(gate.num_qubits()),
        };
        self.max_gate_width = self.max_gate_width.max(width);
        match width {
            0 | 1 => self.single_qubit_gates += 1,
            2 => {
                self.two_qubit_gates += 1;
                self.has_entangling_gates = true;
            }
            _ => {
                self.multi_qubit_gates += 1;
                self.has_entangling_gates = true;
            }
        }

        let is_clifford = gate.is_clifford();
        if is_clifford {
            self.clifford_gate_count += 1;
        } else {
            self.non_clifford_gate_count += 1;
            for &q in targets {
                self.mark_non_clifford_qubit(q);
            }
        }
        match gate {
            Gate::T => self.t_gate_count += 1,
            Gate::Tdg => self.tdg_gate_count += 1,
            Gate::Id
            | Gate::X
            | Gate::Y
            | Gate::Z
            | Gate::H
            | Gate::S
            | Gate::Sdg
            | Gate::SX
            | Gate::SXdg
            | Gate::Rx(_)
            | Gate::Ry(_)
            | Gate::Rz(_)
            | Gate::P(_)
            | Gate::Rzz(_)
            | Gate::Cx
            | Gate::Cz
            | Gate::Swap
            | Gate::Cu(_)
            | Gate::Mcu(_)
            | Gate::Fused(_)
            | Gate::BatchPhase(_)
            | Gate::BatchRzz(_)
            | Gate::DiagonalBatch(_)
            | Gate::MultiFused(_)
            | Gate::Fused2q(_)
            | Gate::Multi2q(_)
            | Gate::QftBlock { .. }
            | Gate::PauliRot(_)
            | Gate::MultiPauliRot(_)
            | Gate::Unitary(_) => {}
        }

        if self.is_clifford_plus_t {
            match clifford_t_count(gate) {
                Some(t) => self.lowered_t_sum = self.lowered_t_sum.saturating_add(t),
                None => self.is_clifford_plus_t = false,
            }
        }
        if self.is_real_eligible && !gate_is_structurally_real(gate) {
            self.is_real_eligible = false;
        }
        if gate_is_diagonal(gate) {
            self.diagonal_gate_count += 1;
        }
        if self.is_sparse_friendly && !gate.preserves_sparsity() {
            self.is_sparse_friendly = false;
        }
        if gate_is_parameterized(gate) {
            self.parameterized_gate_count += 1;
        }

        match gate {
            Gate::BatchPhase(data) => {
                if let Some(&ctrl) = targets.first() {
                    for &(t, _) in data.phases() {
                        self.record_edge(ctrl, t);
                        if !is_clifford {
                            self.mark_non_clifford_qubit(t);
                        }
                    }
                }
            }
            Gate::BatchRzz(data) => {
                for &(q0, q1, _) in data.edges() {
                    self.record_edge(q0, q1);
                    if !is_clifford {
                        self.mark_non_clifford_qubit(q0);
                        self.mark_non_clifford_qubit(q1);
                    }
                }
            }
            Gate::DiagonalBatch(data) => {
                for entry in data.entries() {
                    match *entry {
                        DiagEntry::Phase1q { qubit, .. } => {
                            if !is_clifford {
                                self.mark_non_clifford_qubit(qubit);
                            }
                        }
                        DiagEntry::Phase2q { q0, q1, .. } | DiagEntry::Parity2q { q0, q1, .. } => {
                            self.record_edge(q0, q1);
                            if !is_clifford {
                                self.mark_non_clifford_qubit(q0);
                                self.mark_non_clifford_qubit(q1);
                            }
                        }
                    }
                }
            }
            Gate::MultiFused(data) => {
                if !is_clifford {
                    for &(q, _) in data.gates() {
                        self.mark_non_clifford_qubit(q);
                    }
                }
            }
            Gate::Multi2q(data) => {
                for &(q0, q1, _) in data.gates() {
                    self.record_edge(q0, q1);
                    if !is_clifford {
                        self.mark_non_clifford_qubit(q0);
                        self.mark_non_clifford_qubit(q1);
                    }
                }
            }
            Gate::MultiPauliRot(data) => {
                let mut rot_qubits = Vec::new();
                for &(xmask, zmask, _) in data.rotations() {
                    rot_qubits.clear();
                    let mut mask = xmask | zmask;
                    while mask != 0 {
                        let q = mask.trailing_zeros() as usize;
                        mask &= mask - 1;
                        rot_qubits.push(q);
                        if !is_clifford {
                            self.mark_non_clifford_qubit(q);
                        }
                    }
                    self.record_clique(&rot_qubits);
                }
            }
            Gate::QftBlock { start, num, .. } => {
                let s = usize::from(*start);
                let count = usize::from(*num);
                if count >= 2 {
                    for q in (s + 1)..(s + count) {
                        self.quantum_uf.union(s, q);
                    }
                    self.max_interaction_distance = self.max_interaction_distance.max(count - 1);
                }
                if !is_clifford {
                    for q in s..(s + count) {
                        self.mark_non_clifford_qubit(q);
                    }
                }
            }
            Gate::Id
            | Gate::X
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
            | Gate::Rzz(_)
            | Gate::Cx
            | Gate::Cz
            | Gate::Swap
            | Gate::Cu(_)
            | Gate::Mcu(_)
            | Gate::Fused(_)
            | Gate::Fused2q(_)
            | Gate::PauliRot(_)
            | Gate::Unitary(_) => {
                self.record_clique(targets);
            }
        }
    }

    fn scan(&mut self, instructions: &[Instruction], top_level: bool) {
        for inst in instructions {
            if top_level {
                self.instruction_count += 1;
            }
            match inst {
                Instruction::Gate { gate, targets } => {
                    if self.seen_measurement {
                        self.has_mid_circuit_measurements = true;
                    }
                    self.visit_gate(gate, targets);
                }
                Instruction::Measure { .. } => {
                    self.measurement_count += 1;
                    self.seen_measurement = true;
                }
                Instruction::Reset { .. } => {
                    self.reset_count += 1;
                    if self.seen_measurement {
                        self.has_mid_circuit_measurements = true;
                    }
                }
                Instruction::Barrier { .. } => {}
                Instruction::Conditional { gate, targets, .. } => {
                    self.conditional_count += 1;
                    if self.seen_measurement {
                        self.has_mid_circuit_measurements = true;
                    }
                    self.visit_gate(gate, targets);
                }
                Instruction::Region(region) => {
                    self.guarded_region_count += 1;
                    if self.seen_measurement {
                        self.has_mid_circuit_measurements = true;
                    }
                    self.scan(region.body(), false);
                }
                Instruction::Save { spec, .. } => {
                    self.save_point_count += 1;
                    if matches!(spec, SaveSpec::DensityMatrix) {
                        self.is_real_eligible = false;
                    }
                }
            }
        }
    }
}

fn initial_state_is_real(start: Option<StartState<'_>>) -> bool {
    match start {
        None => true,
        Some(StartState::Amplitudes(amps)) => amps.iter().all(|c| c.im.abs() <= IDENTITY_EPS),
        Some(StartState::DensityMatrix(_)) => false,
    }
}

fn noise_has_multi_qubit_channel(model: Option<&NoiseModel>) -> bool {
    let Some(model) = model else {
        return false;
    };
    model
        .after_gate
        .iter()
        .flatten()
        .any(|event| event.qubits.len() >= 2 || event.channel.num_qubits() >= 2)
}

pub(super) struct IndependentPartition {
    pub(super) components: Vec<Vec<usize>>,
    pub(super) component_clifford: Vec<bool>,
}

pub(super) fn analyze_structure(
    circuit: &Circuit,
    query: Query<'_>,
    noise_model: Option<&NoiseModel>,
    has_shadow_noise: bool,
    initial_state: Option<StartState<'_>>,
    limits: &ResolvedLimits,
) -> (CircuitStructure, IndependentPartition) {
    let n = circuit.num_qubits;
    let mut acc = ScanAcc::new(n);
    acc.scan(&circuit.instructions, true);

    let has_noise = noise_model.is_some_and(NoiseModel::has_noise) || has_shadow_noise;
    let has_initial_state = initial_state.is_some();
    let is_real_eligible = acc.is_real_eligible && initial_state_is_real(initial_state);
    let is_product_state_eligible = !acc.has_entangling_gates
        && !has_initial_state
        && !noise_has_multi_qubit_channel(noise_model);
    let has_terminal_measurements_only = circuit.has_terminal_measurements_only();
    let has_dynamic_ops = acc.has_mid_circuit_measurements
        || acc.reset_count > 0
        || acc.conditional_count > 0
        || acc.guarded_region_count > 0
        || !has_terminal_measurements_only;

    let linked_parameter_count = match query {
        Query::Gradient { parameters, .. } | Query::GradientShift { parameters, .. } => {
            Some(parameters.num_slots())
        }
        _ => None,
    };

    let interaction_sizes = acc.quantum_uf.component_sizes();
    let interaction_component_count = interaction_sizes.len();
    let interaction_largest_component = interaction_sizes.first().copied().unwrap_or(0);

    // Reuse Circuit::subsystems_and_clifford for classical feedback and shared writer closure.
    let subsystems = circuit.subsystems_and_clifford();
    let feedback_component_count = subsystems.interaction.len();
    let closed_components = subsystems.closed.unwrap_or(subsystems.interaction);

    let mut independence_blockers = Vec::new();
    let independent_components: Vec<Vec<usize>> = if n == 0 {
        Vec::new()
    } else if has_initial_state || has_noise || acc.save_point_count > 0 {
        if has_initial_state {
            independence_blockers.push(IndependenceBlocker::InitialStateAttached);
        }
        if has_noise {
            independence_blockers.push(IndependenceBlocker::NoiseModelAttached);
        }
        if acc.save_point_count > 0 {
            independence_blockers.push(IndependenceBlocker::SavePointsPresent);
        }
        vec![(0..n).collect()]
    } else {
        if closed_components.len() < feedback_component_count {
            independence_blockers.push(IndependenceBlocker::SharedClassicalBitWriter);
        }
        if feedback_component_count < interaction_component_count
            && (acc.conditional_count > 0 || acc.guarded_region_count > 0)
        {
            independence_blockers.push(IndependenceBlocker::ClassicalFeedbackCoupling);
        }
        closed_components
    };

    let component_clifford: Vec<bool> = independent_components
        .iter()
        .map(|comp| comp.iter().all(|&q| !acc.non_clifford_qubits[q]))
        .collect();

    let mut independent_sizes: Vec<usize> = independent_components.iter().map(Vec::len).collect();
    independent_sizes.sort_unstable_by(|a, b| b.cmp(a));
    let independent_component_count = independent_sizes.len();
    let independent_largest_component = independent_sizes.first().copied().unwrap_or(0);

    let can_decompose_independently = independent_component_count > 1
        && n >= MIN_DECOMPOSITION_QUBITS
        && should_decompose(&independent_components, n);

    if !can_decompose_independently {
        if independent_component_count <= 1 {
            if independence_blockers.is_empty() && n > 0 {
                independence_blockers.push(IndependenceBlocker::SingleComponent);
            }
        } else if n < MIN_DECOMPOSITION_QUBITS {
            independence_blockers.push(IndependenceBlocker::BelowDecompositionThreshold);
        } else if !should_decompose(&independent_components, n) {
            independence_blockers.push(IndependenceBlocker::DominantComponentTooLarge);
        }
    }

    let exact_mps_cap = limits.auto_mps_bond_dim.value;
    let fp = CircuitFingerprint::analyze(circuit, exact_mps_cap);
    let log2_support_bound = (!has_initial_state).then_some(fp.log2_support_bound);
    let exact_1d_mps_bond = (!has_initial_state && !has_noise)
        .then_some(fp.exact_1d_mps_bond)
        .flatten();

    let is_nearest_neighbor = acc.max_interaction_distance <= 1;
    let is_1d_reorderable = if is_nearest_neighbor {
        true
    } else if acc.max_gate_width <= 2 {
        crate::circuit::reorder::recover_1d_order(n, &circuit.instructions, None).is_some()
    } else {
        false
    };

    let clifford_gate_fraction = if acc.gate_count == 0 {
        0.0
    } else {
        acc.clifford_gate_count as f64 / acc.gate_count as f64
    };
    let diagonal_gate_fraction = if acc.gate_count == 0 {
        0.0
    } else {
        acc.diagonal_gate_count as f64 / acc.gate_count as f64
    };

    let gate_histogram = acc
        .histogram
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();

    let structure = CircuitStructure {
        num_qubits: n,
        num_classical_bits: circuit.num_classical_bits,
        instruction_count: acc.instruction_count,
        gate_count: acc.gate_count,
        depth: circuit.depth(),
        single_qubit_gates: acc.single_qubit_gates,
        two_qubit_gates: acc.two_qubit_gates,
        multi_qubit_gates: acc.multi_qubit_gates,
        gate_histogram,
        measurement_count: acc.measurement_count,
        reset_count: acc.reset_count,
        conditional_count: acc.conditional_count,
        guarded_region_count: acc.guarded_region_count,
        save_point_count: acc.save_point_count,
        parameterized_gate_count: acc.parameterized_gate_count,
        linked_parameter_count,
        max_gate_width: acc.max_gate_width,
        is_clifford_only: acc.non_clifford_gate_count == 0,
        clifford_gate_count: acc.clifford_gate_count,
        non_clifford_gate_count: acc.non_clifford_gate_count,
        clifford_gate_fraction,
        t_gate_count: acc.t_gate_count,
        tdg_gate_count: acc.tdg_gate_count,
        lowered_t_count: acc.is_clifford_plus_t.then_some(acc.lowered_t_sum),
        is_clifford_plus_t: acc.is_clifford_plus_t,
        is_real_eligible,
        diagonal_gate_count: acc.diagonal_gate_count,
        diagonal_gate_fraction,
        is_sparse_friendly: acc.is_sparse_friendly,
        is_product_state_eligible,
        has_entangling_gates: acc.has_entangling_gates,
        has_dynamic_ops,
        has_mid_circuit_measurements: acc.has_mid_circuit_measurements,
        has_terminal_measurements_only,
        has_noise,
        has_initial_state,
        max_interaction_distance: acc.max_interaction_distance,
        is_nearest_neighbor,
        is_1d_reorderable,
        interaction_component_count,
        interaction_largest_component,
        interaction_component_sizes: interaction_sizes,
        independent_component_count,
        independent_largest_component,
        independent_component_sizes: independent_sizes,
        can_decompose_independently,
        independence_blockers,
        log2_support_bound,
        exact_1d_mps_bond,
    };

    (
        structure,
        IndependentPartition {
            components: independent_components,
            component_clifford,
        },
    )
}
