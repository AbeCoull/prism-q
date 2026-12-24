//! Pauli letter backward causal cone compaction and clustering.

use crate::circuit::noise::{NoiseChannel, NoiseEvent, NoiseModel};
use crate::circuit::region::remap_instruction;
use crate::circuit::{Circuit, Instruction};
use crate::gates::{BatchRzzData, DiagEntry, Gate, is_diagonal_2x2, is_diagonal_4x4};
use crate::pauli::{PauliAxis, PauliTerm};

use super::peel::{PeelPlan, peel_trailing};
use super::{
    LETTER_ALL, LETTER_I, LETTER_X, LETTER_Y, LETTER_Z, axis_bit, axis_code,
    circuit_supports_compaction, noise_supports_compaction, swap_letter_bits,
};

struct ConeAnalysis {
    keep_inst: Vec<bool>,
    keep_noise: Vec<Vec<bool>>,
    active_qubits: Vec<usize>,
    filtered_rzz: Vec<Option<Vec<(usize, usize, f64)>>>,
}

/// Gates of a unitary circuit that can change any of a set of Pauli observables. A gate
/// they all commute with when it is reached cancels against its adjoint and is left out.
pub(crate) struct ObservableCone(ConeAnalysis);

impl ObservableCone {
    /// `None` when `circuit` holds a measurement, a classically controlled instruction or
    /// a save point, or when an observable reaches an unexpanded QFT block. Every gate and
    /// observable must name qubits inside the register.
    pub(crate) fn new<'a>(
        circuit: &Circuit,
        observables: impl IntoIterator<Item = &'a [PauliTerm]>,
    ) -> Option<Self> {
        let mut init_bwd = vec![LETTER_I; circuit.num_qubits];
        for term in observables.into_iter().flatten() {
            init_bwd[term.qubit] |= axis_bit(term.axis);
        }
        analyze_causal_cone(circuit, None, &init_bwd, None, None).map(Self)
    }

    pub(crate) fn keeps(&self, instruction: usize) -> bool {
        self.0.keep_inst[instruction]
    }

    /// Edges left of a kept `BatchRzz` when the cone drops some of them.
    pub(crate) fn kept_edges(&self, instruction: usize) -> Option<&[(usize, usize, f64)]> {
        self.0.filtered_rzz[instruction].as_deref()
    }
}

/// Compacted subcircuit for an expectation query (`1B` peeling + `1A` qubit compaction).
pub(crate) struct CompactedExpectation {
    /// `None` when every observable reduced to a constant identity term (`k == 0`).
    pub(crate) subcircuit: Option<(Circuit, Option<NoiseModel>)>,
    /// Remapped `(scale, terms)` aligned 1-to-1 with the caller's observables.
    pub(crate) observables: Vec<(f64, Vec<PauliTerm>)>,
    pub(crate) active_qubits: usize,
}

/// One compacted cluster inside a [`ClusteredExpectationPlan`].
pub(crate) struct ExpectationCluster {
    pub(crate) member_indices: Vec<usize>,
    pub(crate) compacted: CompactedExpectation,
}

/// Independent compacted cones covering a query with multiple observables.
pub(crate) struct ClusteredExpectationPlan {
    pub(crate) clusters: Vec<ExpectationCluster>,
    #[cfg(feature = "parallel")]
    pub(crate) max_cluster_width: usize,
}

/// Compacted subcircuit for a reduced density matrix query.
pub(crate) struct CompactedRdm {
    pub(crate) circuit: Circuit,
    pub(crate) noise: Option<NoiseModel>,
    pub(crate) mapped_qubits: Vec<usize>,
}

#[inline]
fn mul_pauli_code(a: u8, b: u8) -> u8 {
    if a == 0 {
        b
    } else if b == 0 {
        a
    } else if a == b {
        0
    } else {
        a ^ b
    }
}

fn analyze_causal_cone(
    circuit: &Circuit,
    noise: Option<&NoiseModel>,
    init_bwd: &[u8],
    skip_inst: Option<&[bool]>,
    skip_noise: Option<&[Vec<bool>]>,
) -> Option<ConeAnalysis> {
    if !circuit_supports_compaction(circuit)
        || noise.is_some_and(|nm| !noise_supports_compaction(nm))
    {
        return None;
    }

    let n = circuit.num_qubits;
    let m = circuit.instructions.len();
    let mut bwd = init_bwd.to_vec();
    let mut used = vec![false; n];
    for q in 0..n {
        if bwd[q] != LETTER_I {
            used[q] = true;
        }
    }
    let mut keep_inst = vec![false; m];
    let mut keep_noise: Vec<Vec<bool>> = match noise {
        Some(nm) => nm
            .after_gate
            .iter()
            .take(m)
            .map(|evs| vec![false; evs.len()])
            .collect(),
        None => Vec::new(),
    };
    let mut filtered_rzz: Vec<Option<Vec<(usize, usize, f64)>>> = vec![None; m];

    for idx in (0..m).rev() {
        if let Some(nm) = noise
            && let Some(events) = nm.after_gate.get(idx)
        {
            for (ei, ev) in events.iter().enumerate().rev() {
                if skip_noise.is_some_and(|sn| sn[idx][ei]) {
                    continue;
                }
                if ev.qubits.iter().all(|&q| bwd[q] == LETTER_I) {
                    continue;
                }
                keep_noise[idx][ei] = true;
                for &q in &ev.qubits {
                    used[q] = true;
                }
                match &ev.channel {
                    NoiseChannel::Pauli { .. }
                    | NoiseChannel::Depolarizing { .. }
                    | NoiseChannel::PhaseDamping { .. }
                    | NoiseChannel::TwoQubitDepolarizing { .. } => {}
                    NoiseChannel::AmplitudeDamping { .. }
                    | NoiseChannel::ThermalRelaxation { .. } => {
                        for &q in &ev.qubits {
                            if (bwd[q] & LETTER_Z) != 0 {
                                bwd[q] |= LETTER_I;
                            }
                        }
                    }
                    NoiseChannel::Custom { .. }
                    | NoiseChannel::Kraus2q { .. }
                    | NoiseChannel::Kraus { .. } => {
                        for &q in &ev.qubits {
                            bwd[q] = LETTER_ALL;
                            used[q] = true;
                        }
                    }
                    NoiseChannel::Leakage { .. }
                    | NoiseChannel::Seepage { .. }
                    | NoiseChannel::LeakageTransport { .. }
                    | NoiseChannel::QuasiStatic { .. } => return None,
                }
            }
        }

        if skip_inst.is_some_and(|si| si[idx]) {
            continue;
        }

        match &circuit.instructions[idx] {
            Instruction::Barrier { .. } => {}
            Instruction::Reset { qubit } => {
                let q = *qubit;
                if bwd[q] != LETTER_I {
                    keep_inst[idx] = true;
                    used[q] = true;
                    bwd[q] = LETTER_I;
                }
            }
            Instruction::Gate { gate, targets } => match gate {
                Gate::Id => {}
                Gate::QftBlock { .. } => {
                    if targets.iter().any(|&q| bwd[q] != LETTER_I) {
                        return None;
                    }
                }
                Gate::X => {
                    let q = targets[0];
                    if (bwd[q] & (LETTER_Z | LETTER_Y)) != 0 {
                        keep_inst[idx] = true;
                        used[q] = true;
                    }
                }
                Gate::Y => {
                    let q = targets[0];
                    if (bwd[q] & (LETTER_X | LETTER_Z)) != 0 {
                        keep_inst[idx] = true;
                        used[q] = true;
                    }
                }
                Gate::Z => {
                    let q = targets[0];
                    if (bwd[q] & (LETTER_X | LETTER_Y)) != 0 {
                        keep_inst[idx] = true;
                        used[q] = true;
                    }
                }
                Gate::H => {
                    let q = targets[0];
                    if bwd[q] != LETTER_I {
                        keep_inst[idx] = true;
                        used[q] = true;
                        bwd[q] = swap_letter_bits(bwd[q], 1, 2);
                    }
                }
                Gate::S | Gate::Sdg => {
                    let q = targets[0];
                    if (bwd[q] & (LETTER_X | LETTER_Y)) != 0 {
                        keep_inst[idx] = true;
                        used[q] = true;
                        bwd[q] = swap_letter_bits(bwd[q], 2, 3);
                    }
                }
                Gate::SX | Gate::SXdg => {
                    let q = targets[0];
                    if (bwd[q] & (LETTER_Z | LETTER_Y)) != 0 {
                        keep_inst[idx] = true;
                        used[q] = true;
                        bwd[q] = swap_letter_bits(bwd[q], 1, 3);
                    }
                }
                Gate::T | Gate::Tdg | Gate::Rz(_) | Gate::P(_) => {
                    let q = targets[0];
                    if (bwd[q] & (LETTER_X | LETTER_Y)) != 0 {
                        keep_inst[idx] = true;
                        used[q] = true;
                        bwd[q] |= LETTER_X | LETTER_Y;
                    }
                }
                Gate::Rx(_) => {
                    let q = targets[0];
                    if (bwd[q] & (LETTER_Z | LETTER_Y)) != 0 {
                        keep_inst[idx] = true;
                        used[q] = true;
                        bwd[q] |= LETTER_Z | LETTER_Y;
                    }
                }
                Gate::Ry(_) => {
                    let q = targets[0];
                    if (bwd[q] & (LETTER_Z | LETTER_X)) != 0 {
                        keep_inst[idx] = true;
                        used[q] = true;
                        bwd[q] |= LETTER_Z | LETTER_X;
                    }
                }
                Gate::Swap => {
                    let (a, b) = (targets[0], targets[1]);
                    if bwd[a] != LETTER_I || bwd[b] != LETTER_I {
                        keep_inst[idx] = true;
                        used[a] = true;
                        used[b] = true;
                        bwd.swap(a, b);
                    }
                }
                Gate::Cx => {
                    let (c, t) = (targets[0], targets[1]);
                    let (mc, mt) = (bwd[c], bwd[t]);
                    if (mc & (LETTER_X | LETTER_Y)) == 0 && (mt & (LETTER_Z | LETTER_Y)) == 0 {
                        continue;
                    }
                    let (mut nc, mut nt) = (0u8, 0u8);
                    for ca in 0..4u8 {
                        if ((mc >> ca) & 1) == 0 {
                            continue;
                        }
                        for cb in 0..4u8 {
                            if ((mt >> cb) & 1) == 0 {
                                continue;
                            }
                            nc |= 1 << (ca ^ (cb & 1));
                            nt |= 1 << (cb ^ (ca & 2));
                        }
                    }
                    keep_inst[idx] = true;
                    used[c] = true;
                    used[t] = true;
                    bwd[c] = nc;
                    bwd[t] = nt;
                }
                Gate::Cz => {
                    let (a, b) = (targets[0], targets[1]);
                    if (bwd[a] & (LETTER_X | LETTER_Y)) != 0
                        || (bwd[b] & (LETTER_X | LETTER_Y)) != 0
                    {
                        let (ma, mb) = (bwd[a], bwd[b]);
                        let (mut na, mut nb) = (0u8, 0u8);
                        for ca in 0..4u8 {
                            if ((ma >> ca) & 1) == 0 {
                                continue;
                            }
                            for cb in 0..4u8 {
                                if ((mb >> cb) & 1) == 0 {
                                    continue;
                                }
                                na |= 1 << (ca ^ ((cb >> 1) & 1));
                                nb |= 1 << (cb ^ ((ca >> 1) & 1));
                            }
                        }
                        keep_inst[idx] = true;
                        used[a] = true;
                        used[b] = true;
                        bwd[a] = na;
                        bwd[b] = nb;
                    }
                }
                Gate::Rzz(_) => {
                    let (a, b) = (targets[0], targets[1]);
                    let (ma, mb) = (bwd[a], bwd[b]);
                    let mut anticommutes = false;
                    let (mut na, mut nb) = (ma, mb);
                    for ca in 0..4u8 {
                        if ((ma >> ca) & 1) == 0 {
                            continue;
                        }
                        for cb in 0..4u8 {
                            if ((mb >> cb) & 1) == 0 {
                                continue;
                            }
                            if ((ca >> 1) ^ (cb >> 1)) != 0 {
                                anticommutes = true;
                                na |= 1 << (ca ^ 1);
                                nb |= 1 << (cb ^ 1);
                            }
                        }
                    }
                    if anticommutes {
                        keep_inst[idx] = true;
                        used[a] = true;
                        used[b] = true;
                        bwd[a] = na;
                        bwd[b] = nb;
                    }
                }
                Gate::BatchRzz(data) => {
                    let mut kept_edges = Vec::new();
                    for &(a, b, th) in data.edges() {
                        if (bwd[a] & (LETTER_X | LETTER_Y)) != 0
                            || (bwd[b] & (LETTER_X | LETTER_Y)) != 0
                        {
                            kept_edges.push((a, b, th));
                            used[a] = true;
                            used[b] = true;
                            let (ma, mb) = (bwd[a], bwd[b]);
                            let (mut na, mut nb) = (ma, mb);
                            for ca in 0..4u8 {
                                if ((ma >> ca) & 1) == 0 {
                                    continue;
                                }
                                for cb in 0..4u8 {
                                    if ((mb >> cb) & 1) == 0 {
                                        continue;
                                    }
                                    if ((ca >> 1) ^ (cb >> 1)) != 0 {
                                        na |= 1 << (ca ^ 1);
                                        nb |= 1 << (cb ^ 1);
                                    }
                                }
                            }
                            bwd[a] = na;
                            bwd[b] = nb;
                        }
                    }
                    if !kept_edges.is_empty() {
                        keep_inst[idx] = true;
                        if kept_edges.len() < data.edges().len() {
                            filtered_rzz[idx] = Some(kept_edges);
                        }
                    }
                }
                Gate::BatchPhase(data) => {
                    let ctrl = targets[0];
                    let active = (bwd[ctrl] & (LETTER_X | LETTER_Y)) != 0
                        || data
                            .phases()
                            .iter()
                            .any(|&(q, _)| (bwd[q] & (LETTER_X | LETTER_Y)) != 0);
                    if active {
                        keep_inst[idx] = true;
                        used[ctrl] = true;
                        bwd[ctrl] = LETTER_ALL;
                        for &(q, _) in data.phases() {
                            used[q] = true;
                            bwd[q] = LETTER_ALL;
                        }
                    }
                }
                Gate::PauliRot(data) => {
                    let anticommutes = targets.iter().zip(data.axes()).any(|(&q, &ax)| {
                        let allowed = LETTER_I | axis_bit(ax);
                        (bwd[q] & !allowed) != 0
                    });
                    if anticommutes {
                        keep_inst[idx] = true;
                        for (&q, &ax) in targets.iter().zip(data.axes()) {
                            used[q] = true;
                            let gc = axis_code(ax);
                            let mut next = bwd[q];
                            for c in 0..4u8 {
                                if ((bwd[q] >> c) & 1) != 0 {
                                    next |= 1 << mul_pauli_code(gc, c);
                                }
                            }
                            bwd[q] = next;
                        }
                    }
                }
                Gate::MultiPauliRot(data) => {
                    let support = data.support();
                    let mut touched = false;
                    let mut rest = support;
                    while rest != 0 {
                        let q = rest.trailing_zeros() as usize;
                        rest &= rest - 1;
                        if bwd[q] != LETTER_I {
                            touched = true;
                            break;
                        }
                    }
                    if touched {
                        keep_inst[idx] = true;
                        let mut rest = support;
                        while rest != 0 {
                            let q = rest.trailing_zeros() as usize;
                            rest &= rest - 1;
                            used[q] = true;
                            bwd[q] = LETTER_ALL;
                        }
                    }
                }
                Gate::Cu(u) => {
                    let (c, t) = (targets[0], targets[1]);
                    let skip = if is_diagonal_2x2(u) {
                        (bwd[c] & (LETTER_X | LETTER_Y)) == 0
                            && (bwd[t] & (LETTER_X | LETTER_Y)) == 0
                    } else {
                        bwd[t] == LETTER_I && (bwd[c] & (LETTER_X | LETTER_Y)) == 0
                    };
                    if !skip {
                        keep_inst[idx] = true;
                        used[c] = true;
                        used[t] = true;
                        bwd[c] = LETTER_ALL;
                        bwd[t] = LETTER_ALL;
                    }
                }
                Gate::Mcu(data) => {
                    let tgt = *targets.last().expect("Mcu has target");
                    let ctrls = &targets[..targets.len() - 1];
                    let skip = if is_diagonal_2x2(data.mat()) {
                        targets
                            .iter()
                            .all(|&q| (bwd[q] & (LETTER_X | LETTER_Y)) == 0)
                    } else {
                        bwd[tgt] == LETTER_I
                            && ctrls.iter().all(|&q| (bwd[q] & (LETTER_X | LETTER_Y)) == 0)
                    };
                    if !skip {
                        keep_inst[idx] = true;
                        for &q in targets {
                            used[q] = true;
                            bwd[q] = LETTER_ALL;
                        }
                    }
                }
                Gate::Fused(u) => {
                    let q = targets[0];
                    let skip = if is_diagonal_2x2(u) {
                        (bwd[q] & (LETTER_X | LETTER_Y)) == 0
                    } else {
                        bwd[q] == LETTER_I
                    };
                    if !skip {
                        keep_inst[idx] = true;
                        used[q] = true;
                        bwd[q] = LETTER_ALL;
                    }
                }
                Gate::Fused2q(u) => {
                    let skip = if is_diagonal_4x4(u) {
                        targets
                            .iter()
                            .all(|&q| (bwd[q] & (LETTER_X | LETTER_Y)) == 0)
                    } else {
                        targets.iter().all(|&q| bwd[q] == LETTER_I)
                    };
                    if !skip {
                        keep_inst[idx] = true;
                        for &q in targets {
                            used[q] = true;
                            bwd[q] = LETTER_ALL;
                        }
                    }
                }
                Gate::DiagonalBatch(data) => {
                    let active = data.entries().iter().any(|e| match *e {
                        DiagEntry::Phase1q { qubit, .. } => {
                            (bwd[qubit] & (LETTER_X | LETTER_Y)) != 0
                        }
                        DiagEntry::Phase2q { q0, q1, .. } | DiagEntry::Parity2q { q0, q1, .. } => {
                            (bwd[q0] & (LETTER_X | LETTER_Y)) != 0
                                || (bwd[q1] & (LETTER_X | LETTER_Y)) != 0
                        }
                    });
                    if active {
                        keep_inst[idx] = true;
                        for e in data.entries() {
                            match *e {
                                DiagEntry::Phase1q { qubit, .. } => {
                                    used[qubit] = true;
                                    bwd[qubit] = LETTER_ALL;
                                }
                                DiagEntry::Phase2q { q0, q1, .. }
                                | DiagEntry::Parity2q { q0, q1, .. } => {
                                    used[q0] = true;
                                    used[q1] = true;
                                    bwd[q0] = LETTER_ALL;
                                    bwd[q1] = LETTER_ALL;
                                }
                            }
                        }
                    }
                }
                Gate::MultiFused(data) => {
                    if data.gates().iter().any(|&(q, _)| bwd[q] != LETTER_I) {
                        keep_inst[idx] = true;
                        for &(q, _) in data.gates() {
                            used[q] = true;
                            bwd[q] = LETTER_ALL;
                        }
                    }
                }
                Gate::Multi2q(data) => {
                    if data
                        .gates()
                        .iter()
                        .any(|&(a, b, _)| bwd[a] != LETTER_I || bwd[b] != LETTER_I)
                    {
                        keep_inst[idx] = true;
                        for &(a, b, _) in data.gates() {
                            used[a] = true;
                            used[b] = true;
                            bwd[a] = LETTER_ALL;
                            bwd[b] = LETTER_ALL;
                        }
                    }
                }
                Gate::Unitary(_) => {
                    if targets.iter().any(|&q| bwd[q] != LETTER_I) {
                        keep_inst[idx] = true;
                        for &q in targets {
                            used[q] = true;
                            bwd[q] = LETTER_ALL;
                        }
                    }
                }
            },
            Instruction::Measure { .. }
            | Instruction::Conditional { .. }
            | Instruction::Region(_)
            | Instruction::Save { .. } => return None,
        }
    }

    let active_qubits: Vec<usize> = (0..n).filter(|&q| used[q]).collect();
    Some(ConeAnalysis {
        keep_inst,
        keep_noise,
        active_qubits,
        filtered_rzz,
    })
}

fn build_compacted_circuit(
    circuit: &Circuit,
    noise: Option<&NoiseModel>,
    cone: &ConeAnalysis,
) -> (Circuit, Option<NoiseModel>, Vec<Option<usize>>) {
    let n = circuit.num_qubits;
    let k = cone.active_qubits.len();
    let mut old_to_new = vec![None; n];
    for (new_q, &old_q) in cone.active_qubits.iter().enumerate() {
        old_to_new[old_q] = Some(new_q);
    }
    let map_q = |q: usize| old_to_new[q].expect("active qubit in cone");
    let map_c = |c: usize| c;

    let mut new_c = Circuit::new(k, 0);
    let mut new_after: Vec<Vec<NoiseEvent>> = Vec::new();
    let m = circuit.instructions.len();
    for idx in 0..m {
        let kept_evs: Vec<NoiseEvent> = match noise {
            Some(nm) => nm.after_gate[idx]
                .iter()
                .enumerate()
                .filter(|&(ei, _)| cone.keep_noise[idx][ei])
                .map(|(_, ev)| NoiseEvent {
                    channel: ev.channel.clone(),
                    qubits: ev.qubits.iter().map(|&q| map_q(q)).collect(),
                })
                .collect(),
            None => Vec::new(),
        };

        if cone.keep_inst[idx] {
            if let Some(ref edges) = cone.filtered_rzz[idx] {
                if edges.len() == 1 {
                    let (a, b, th) = edges[0];
                    new_c.add_gate(Gate::Rzz(th), &[map_q(a), map_q(b)]);
                } else {
                    let mapped_edges: Vec<(usize, usize, f64)> = edges
                        .iter()
                        .map(|&(a, b, th)| (map_q(a), map_q(b), th))
                        .collect();
                    let mut targets: Vec<usize> =
                        mapped_edges.iter().flat_map(|&(a, b, _)| [a, b]).collect();
                    targets.sort_unstable();
                    targets.dedup();
                    new_c.add_gate(
                        Gate::BatchRzz(Box::new(BatchRzzData::new(mapped_edges))),
                        &targets,
                    );
                }
            } else {
                new_c.instructions.push(remap_instruction(
                    &circuit.instructions[idx],
                    &map_q,
                    &map_c,
                ));
            }
            if noise.is_some() {
                new_after.push(kept_evs);
            }
        } else if !kept_evs.is_empty() {
            new_c.add_gate(Gate::Id, &[kept_evs[0].qubits[0]]);
            new_after.push(kept_evs);
        }
    }

    let new_noise = noise.map(|_| NoiseModel {
        after_gate: new_after,
        readout: Vec::new(),
    });
    (new_c, new_noise, old_to_new)
}

fn remap_pauli_string(terms: &[PauliTerm], old_to_new: &[Option<usize>]) -> Vec<PauliTerm> {
    let mut mapped: Vec<PauliTerm> = terms
        .iter()
        .map(|t| {
            PauliTerm::new(
                old_to_new[t.qubit].expect("observable qubit in cone"),
                t.axis,
            )
        })
        .collect();
    mapped.sort_unstable_by_key(|t| t.qubit);
    mapped
}

fn build_init_bwd(n: usize, observables: &[(f64, Vec<PauliTerm>)]) -> Vec<u8> {
    let mut init_bwd = vec![LETTER_I; n];
    for (_, ts) in observables {
        for t in ts {
            init_bwd[t.qubit] |= axis_bit(t.axis);
        }
    }
    init_bwd
}

/// Compact a circuit and optional CPTP noise model to the causal cone of `observables`,
/// optionally applying trailing Heisenberg peeling first.
///
/// Returns `None` when the circuit cannot be compacted or when compaction saves neither
/// qubits nor meaningful gate work.
pub(crate) fn compact_expectation_query(
    circuit: &Circuit,
    noise: Option<&NoiseModel>,
    observables: &[Vec<PauliTerm>],
    allow_peel: bool,
) -> Option<CompactedExpectation> {
    if observables.is_empty()
        || !circuit_supports_compaction(circuit)
        || noise.is_some_and(|nm| !noise_supports_compaction(nm))
    {
        return None;
    }

    let n = circuit.num_qubits;
    let peel: Option<PeelPlan> = if allow_peel {
        peel_trailing(circuit, noise, observables)
    } else {
        None
    };

    let init_bwd = match &peel {
        Some(p) => build_init_bwd(n, &p.observables),
        None => {
            let mut bwd = vec![LETTER_I; n];
            for obs in observables {
                for t in obs {
                    bwd[t.qubit] |= axis_bit(t.axis);
                }
            }
            bwd
        }
    };

    let cone = analyze_causal_cone(
        circuit,
        noise,
        &init_bwd,
        peel.as_ref().map(|p| p.peeled_inst.as_slice()),
        peel.as_ref().map(|p| p.peeled_noise.as_slice()),
    )?;

    let k = cone.active_qubits.len();
    let kept_gates = cone.keep_inst.iter().filter(|&&b| b).count();
    let peeled_gates = peel.as_ref().map_or(0, |p| p.peeled_gates);
    let peeled_noise = peel.as_ref().map_or(0, |p| p.peeled_noise_events);

    if k == 0 {
        let obs_out = match peel {
            Some(p) => p.observables,
            None => observables.iter().map(|o| (1.0, o.clone())).collect(),
        };
        return Some(CompactedExpectation {
            subcircuit: None,
            observables: obs_out,
            active_qubits: 0,
        });
    }

    // Abort when no qubit was dropped unless peeling or cone pruning dropped a substantial
    // fraction of gates (at least 15% and 8 gates).
    let dropped_gates = circuit.instructions.len().saturating_sub(kept_gates);
    let gate_win = (peeled_gates > 0 || peeled_noise > 0 || dropped_gates > 0)
        && dropped_gates >= 8
        && dropped_gates * 100 >= circuit.instructions.len() * 15;
    if k == n && !gate_win {
        return None;
    }

    let (new_c, new_noise, old_to_new) = build_compacted_circuit(circuit, noise, &cone);
    let mapped_obs: Vec<(f64, Vec<PauliTerm>)> = match peel {
        Some(p) => p
            .observables
            .into_iter()
            .map(|(s, ts)| (s, remap_pauli_string(&ts, &old_to_new)))
            .collect(),
        None => observables
            .iter()
            .map(|ts| (1.0, remap_pauli_string(ts, &old_to_new)))
            .collect(),
    };

    Some(CompactedExpectation {
        subcircuit: Some((new_c, new_noise)),
        observables: mapped_obs,
        active_qubits: k,
    })
}

/// Fast upper check on one observable's gate graph causal cone width.
fn quick_cone_width_exceeds(
    circuit: &Circuit,
    noise: Option<&NoiseModel>,
    obs: &[PauliTerm],
    limit: usize,
) -> bool {
    let n = circuit.num_qubits;
    let m = circuit.instructions.len();
    let mut active = vec![false; n];
    let mut count = 0usize;
    for t in obs {
        if !active[t.qubit] {
            active[t.qubit] = true;
            count += 1;
        }
    }
    if count > limit {
        return true;
    }
    for idx in (0..m).rev() {
        if let Some(nm) = noise
            && let Some(evs) = nm.after_gate.get(idx)
        {
            for ev in evs {
                if ev.qubits.len() >= 2 && ev.qubits.iter().any(|&q| active[q]) {
                    for &q in &ev.qubits {
                        if !active[q] {
                            active[q] = true;
                            count += 1;
                        }
                    }
                    if count > limit {
                        return true;
                    }
                }
            }
        }
        match &circuit.instructions[idx] {
            Instruction::Reset { qubit } => {
                if active[*qubit] {
                    active[*qubit] = false;
                    count -= 1;
                }
            }
            Instruction::Gate { gate, targets } => match gate {
                Gate::BatchRzz(data) => {
                    for &(a, b, _) in data.edges() {
                        if active[a] || active[b] {
                            if !active[a] {
                                active[a] = true;
                                count += 1;
                            }
                            if !active[b] {
                                active[b] = true;
                                count += 1;
                            }
                            if count > limit {
                                return true;
                            }
                        }
                    }
                }
                Gate::BatchPhase(data) => {
                    let ctrl = targets[0];
                    if active[ctrl] || data.phases().iter().any(|&(q, _)| active[q]) {
                        if !active[ctrl] {
                            active[ctrl] = true;
                            count += 1;
                        }
                        for &(q, _) in data.phases() {
                            if !active[q] {
                                active[q] = true;
                                count += 1;
                            }
                        }
                        if count > limit {
                            return true;
                        }
                    }
                }
                Gate::DiagonalBatch(data) => {
                    for entry in data.entries() {
                        if let DiagEntry::Phase2q { q0, q1, .. }
                        | DiagEntry::Parity2q { q0, q1, .. } = *entry
                            && (active[q0] || active[q1])
                        {
                            if !active[q0] {
                                active[q0] = true;
                                count += 1;
                            }
                            if !active[q1] {
                                active[q1] = true;
                                count += 1;
                            }
                            if count > limit {
                                return true;
                            }
                        }
                    }
                }
                Gate::Multi2q(data) => {
                    for &(a, b, _) in data.gates() {
                        if active[a] || active[b] {
                            if !active[a] {
                                active[a] = true;
                                count += 1;
                            }
                            if !active[b] {
                                active[b] = true;
                                count += 1;
                            }
                            if count > limit {
                                return true;
                            }
                        }
                    }
                }
                Gate::MultiPauliRot(data) => {
                    let support = data.support();
                    let mut touched = false;
                    let mut rest = support;
                    while rest != 0 {
                        let q = rest.trailing_zeros() as usize;
                        rest &= rest - 1;
                        if active[q] {
                            touched = true;
                            break;
                        }
                    }
                    if touched {
                        let mut rest = support;
                        while rest != 0 {
                            let q = rest.trailing_zeros() as usize;
                            rest &= rest - 1;
                            if !active[q] {
                                active[q] = true;
                                count += 1;
                            }
                        }
                        if count > limit {
                            return true;
                        }
                    }
                }
                Gate::Cx
                | Gate::Cz
                | Gate::Swap
                | Gate::Rzz(_)
                | Gate::Cu(_)
                | Gate::Mcu(_)
                | Gate::Fused2q(_)
                | Gate::QftBlock { .. }
                | Gate::PauliRot(_)
                | Gate::Unitary(_) => {
                    if targets.len() >= 2 && targets.iter().any(|&q| active[q]) {
                        for &q in targets {
                            if !active[q] {
                                active[q] = true;
                                count += 1;
                            }
                        }
                        if count > limit {
                            return true;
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
                | Gate::Fused(_)
                | Gate::MultiFused(_) => {}
            },
            Instruction::Barrier { .. }
            | Instruction::Measure { .. }
            | Instruction::Conditional { .. }
            | Instruction::Region(_)
            | Instruction::Save { .. } => {}
        }
    }
    false
}

/// Partition `observables` into independent compacted clusters of width `<= k_cluster_cap`.
///
/// Uses a middle-register probe to abort in microseconds on full cone circuits, and
/// enforces a state size cost guard whenever a single full width exact run fits
/// `full_exact_cap`.
pub(crate) fn plan_clustered_expectations(
    circuit: &Circuit,
    noise: Option<&NoiseModel>,
    observables: &[Vec<PauliTerm>],
    k_cluster_cap: usize,
    full_exact_cap: usize,
    allow_peel: bool,
) -> Option<ClusteredExpectationPlan> {
    let n = circuit.num_qubits;
    let num_obs = observables.len();
    if num_obs < 2
        || !circuit_supports_compaction(circuit)
        || noise.is_some_and(|nm| !noise_supports_compaction(nm))
    {
        return None;
    }

    let full_is_exact = n <= full_exact_cap;
    let probe_limit = if full_is_exact {
        k_cluster_cap.min(n.saturating_sub(2))
    } else {
        k_cluster_cap
    };
    if probe_limit == 0 {
        return None;
    }

    // Probe the middle of the register first so 1D chains abort quickly.
    for &pi in &[num_obs / 2, 0] {
        if quick_cone_width_exceeds(circuit, noise, &observables[pi], probe_limit) {
            let peel = allow_peel
                .then(|| peel_trailing(circuit, noise, &observables[pi..=pi]))
                .flatten();
            let init_bwd = match &peel {
                Some(p) => build_init_bwd(n, &p.observables),
                None => {
                    let mut bwd = vec![LETTER_I; n];
                    for t in &observables[pi] {
                        bwd[t.qubit] |= axis_bit(t.axis);
                    }
                    bwd
                }
            };
            let cone = analyze_causal_cone(
                circuit,
                noise,
                &init_bwd,
                peel.as_ref().map(|p| p.peeled_inst.as_slice()),
                peel.as_ref().map(|p| p.peeled_noise.as_slice()),
            )?;
            if cone.active_qubits.len() > probe_limit {
                return None;
            }
        }
    }

    let n_words = n.div_ceil(64);
    let mut obs_cones: Vec<(usize, Vec<u64>, usize)> = Vec::with_capacity(num_obs);
    for (oi, obs) in observables.iter().enumerate() {
        let peel = allow_peel
            .then(|| peel_trailing(circuit, noise, std::slice::from_ref(obs)))
            .flatten();
        let init_bwd = match &peel {
            Some(p) => build_init_bwd(n, &p.observables),
            None => {
                let mut bwd = vec![LETTER_I; n];
                for t in obs {
                    bwd[t.qubit] |= axis_bit(t.axis);
                }
                bwd
            }
        };
        let cone = analyze_causal_cone(
            circuit,
            noise,
            &init_bwd,
            peel.as_ref().map(|p| p.peeled_inst.as_slice()),
            peel.as_ref().map(|p| p.peeled_noise.as_slice()),
        )?;
        let w = cone.active_qubits.len();
        if w > probe_limit {
            return None;
        }
        let mut bits = vec![0u64; n_words];
        for &q in &cone.active_qubits {
            bits[q / 64] |= 1u64 << (q % 64);
        }
        obs_cones.push((oi, bits, w));
    }

    obs_cones.sort_unstable_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));

    let is_noisy = noise.is_some();
    let state_cost = |w: usize| -> u64 {
        let shift = if is_noisy { 2 * w } else { w };
        let base = crate::limits::checked_pow2_u64(shift).unwrap_or(u64::MAX / 4);
        base.saturating_add(256)
    };

    struct RawCluster {
        bits: Vec<u64>,
        width: usize,
        members: Vec<usize>,
    }

    let mut raw_clusters: Vec<RawCluster> = Vec::new();
    for (oi, bits, w) in &obs_cones {
        let mut best: Option<(usize, usize, u64)> = None;
        for (ci, cl) in raw_clusters.iter().enumerate() {
            let uw: usize = cl
                .bits
                .iter()
                .zip(bits.iter())
                .map(|(&a, &b)| (a | b).count_ones() as usize)
                .sum();
            if uw > k_cluster_cap {
                continue;
            }
            let merged_cost = state_cost(uw);
            let sep_cost = state_cost(cl.width).saturating_add(state_cost(*w));
            if merged_cost <= sep_cost {
                let delta = merged_cost.saturating_sub(state_cost(cl.width));
                if best.is_none_or(|(_, bw, bd)| (delta, uw) < (bd, bw)) {
                    best = Some((ci, uw, delta));
                }
            }
        }
        if let Some((ci, uw, _)) = best {
            for (dst, &src) in raw_clusters[ci].bits.iter_mut().zip(bits.iter()) {
                *dst |= src;
            }
            raw_clusters[ci].width = uw;
            raw_clusters[ci].members.push(*oi);
        } else {
            raw_clusters.push(RawCluster {
                bits: bits.clone(),
                width: *w,
                members: vec![*oi],
            });
        }
    }

    if full_is_exact {
        let total_cluster_cost: u64 = raw_clusters
            .iter()
            .map(|c| state_cost(c.width))
            .fold(0u64, u64::saturating_add);
        let full_cost = state_cost(n);
        if total_cluster_cost.saturating_mul(10) >= full_cost.saturating_mul(6) {
            return None;
        }
    }

    let mut clusters = Vec::with_capacity(raw_clusters.len());
    #[cfg(feature = "parallel")]
    let mut max_cluster_width = 0usize;
    for cl in raw_clusters {
        let member_obs: Vec<Vec<PauliTerm>> = cl
            .members
            .iter()
            .map(|&oi| observables[oi].clone())
            .collect();
        let compacted = compact_cluster_members(circuit, noise, &member_obs, allow_peel)?;
        #[cfg(feature = "parallel")]
        {
            max_cluster_width = max_cluster_width.max(compacted.active_qubits);
        }
        if compacted.active_qubits > k_cluster_cap {
            return None;
        }
        clusters.push(ExpectationCluster {
            member_indices: cl.members,
            compacted,
        });
    }

    Some(ClusteredExpectationPlan {
        clusters,
        #[cfg(feature = "parallel")]
        max_cluster_width,
    })
}

fn compact_cluster_members(
    circuit: &Circuit,
    noise: Option<&NoiseModel>,
    member_obs: &[Vec<PauliTerm>],
    allow_peel: bool,
) -> Option<CompactedExpectation> {
    let n = circuit.num_qubits;
    let peel = allow_peel
        .then(|| peel_trailing(circuit, noise, member_obs))
        .flatten();
    let init_bwd = match &peel {
        Some(p) => build_init_bwd(n, &p.observables),
        None => {
            let mut bwd = vec![LETTER_I; n];
            for obs in member_obs {
                for t in obs {
                    bwd[t.qubit] |= axis_bit(t.axis);
                }
            }
            bwd
        }
    };
    let cone = analyze_causal_cone(
        circuit,
        noise,
        &init_bwd,
        peel.as_ref().map(|p| p.peeled_inst.as_slice()),
        peel.as_ref().map(|p| p.peeled_noise.as_slice()),
    )?;
    let k = cone.active_qubits.len();
    if k == 0 {
        let obs_out = match peel {
            Some(p) => p.observables,
            None => member_obs.iter().map(|o| (1.0, o.clone())).collect(),
        };
        return Some(CompactedExpectation {
            subcircuit: None,
            observables: obs_out,
            active_qubits: 0,
        });
    }
    let (new_c, new_noise, old_to_new) = build_compacted_circuit(circuit, noise, &cone);
    let mapped_obs: Vec<(f64, Vec<PauliTerm>)> = match peel {
        Some(p) => p
            .observables
            .into_iter()
            .map(|(s, ts)| (s, remap_pauli_string(&ts, &old_to_new)))
            .collect(),
        None => member_obs
            .iter()
            .map(|ts| (1.0, remap_pauli_string(ts, &old_to_new)))
            .collect(),
    };
    Some(CompactedExpectation {
        subcircuit: Some((new_c, new_noise)),
        observables: mapped_obs,
        active_qubits: k,
    })
}

/// Compact a circuit and optional CPTP noise model to the causal cone of `subset` for
/// reduced density matrix extraction.
pub(crate) fn compact_rdm_query(
    circuit: &Circuit,
    noise: Option<&NoiseModel>,
    subset: &[usize],
) -> Option<CompactedRdm> {
    if subset.is_empty()
        || !circuit_supports_compaction(circuit)
        || noise.is_some_and(|nm| !noise_supports_compaction(nm))
    {
        return None;
    }
    let n = circuit.num_qubits;
    let mut init_bwd = vec![LETTER_I; n];
    for &q in subset {
        init_bwd[q] = LETTER_ALL;
    }
    let cone = analyze_causal_cone(circuit, noise, &init_bwd, None, None)?;
    let k = cone.active_qubits.len();
    if k == 0 || k == n {
        return None;
    }
    let (new_c, new_noise, old_to_new) = build_compacted_circuit(circuit, noise, &cone);
    let mapped_qubits: Vec<usize> = subset
        .iter()
        .map(|&q| old_to_new[q].expect("RDM subset qubit in cone"))
        .collect();
    Some(CompactedRdm {
        circuit: new_c,
        noise: new_noise,
        mapped_qubits,
    })
}

/// Helper for building single-qubit Z observables `Z_0 .. Z_{n-1}` for `marginals()`.
pub(crate) fn marginal_z_observables(num_qubits: usize) -> Vec<Vec<PauliTerm>> {
    (0..num_qubits)
        .map(|q| vec![PauliTerm::new(q, PauliAxis::Z)])
        .collect()
}
