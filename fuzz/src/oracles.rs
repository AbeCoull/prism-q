//! Stage 3 simulation oracles: wide cheap circuits (60 to 70 qubits) and parametric
//! gradient cross-checks (adjoint, parameter shift, and central finite differences).

use std::f64::consts::{FRAC_PI_4, PI};

use prism_q::backend::Backend;
use prism_q::backend::statevector::StatevectorBackend;
use prism_q::circuit::{Circuit, expand_pauli_rotations};
use prism_q::gates::Gate;
use prism_q::{
    BackendKind, Exactness, Instruction, LimitKnob, Limits, ParamLink, Parameters, PauliObservable,
    PauliTerm, Placement, Plan, PlannedExactness, PrismError, Probabilities, Query, RouteRule,
    RunMetadata, simulate,
};

use super::{
    Bytes, FuzzQuery, SIMULATE_EPS, add_1q_rot, one_qubit_named, pauli_terms_from_bytes,
    push_unitary_op, u3,
};

const MIN_WIDE_QUBITS: usize = 60;
const MAX_WIDE_QUBITS: usize = 70;
const MAX_WIDE_OPS: usize = 48;

const GRAD_SHIFT_EPS: f64 = 1e-8;
const GRAD_FD_H: f64 = 1e-6;
const GRAD_FD_EPS: f64 = 1e-5;

/// Circuit family exercised at 60 to 70 qubits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WideFamily {
    Clifford,
    Product,
    General,
}

/// Decoded wide-register test case spanning the 64-bit word boundary.
#[derive(Debug)]
pub struct WideSimulateCase {
    pub family: WideFamily,
    pub circuit: Circuit,
    pub kind: BackendKind,
    pub query: FuzzQuery,
    pub limits: Limits,
    pub require_exact: bool,
}

fn decode_wide_backend(idx: usize) -> BackendKind {
    match idx % 9 {
        0 => BackendKind::Auto,
        1 => BackendKind::Stabilizer,
        2 => BackendKind::FactoredStabilizer,
        3 => BackendKind::ProductState,
        4 => BackendKind::Factored,
        5 => BackendKind::Mps { max_bond_dim: 2 },
        6 => BackendKind::Sparse,
        7 => BackendKind::Statevector,
        _ => BackendKind::DensityMatrix,
    }
}

fn decode_wide_limits(tag: usize, val: u8) -> Limits {
    let v = val as usize;
    let l = Limits::new();
    match tag % 6 {
        0..=2 => l,
        3 => l.max_probability_qubits(1 + (v % 4)),
        4 => l.max_factored_merge_qubits(2 + (v % 3)),
        _ => l.max_stabilizer_cluster_qubits(2 + (v % 3)),
    }
}

/// Decode a 60 to 70 qubit cheap circuit, backend selection, limits, and query.
pub fn wide_case_from_bytes(data: &[u8]) -> WideSimulateCase {
    let mut b = Bytes::new(data);
    let flags = b.byte();
    let width = MIN_WIDE_QUBITS + b.below(MAX_WIDE_QUBITS - MIN_WIDE_QUBITS + 1);
    let family = match flags % 3 {
        0 => WideFamily::Clifford,
        1 => WideFamily::Product,
        _ => WideFamily::General,
    };
    let require_exact = (flags & 0x80) != 0;
    let kind_raw = b.byte() as usize;
    let kind = if (flags & 0x40) != 0 {
        decode_wide_backend(kind_raw)
    } else {
        // Bias toward backends that execute at 60..70 qubits while still probing refusals.
        match (family, kind_raw % 6) {
            (WideFamily::Clifford, 0 | 1) => BackendKind::Auto,
            (WideFamily::Clifford, 2) => BackendKind::Stabilizer,
            (WideFamily::Clifford, 3) => BackendKind::FactoredStabilizer,
            (WideFamily::Clifford, 4) => BackendKind::Statevector,
            (WideFamily::Clifford, _) => BackendKind::DensityMatrix,
            (WideFamily::Product, 0 | 1) => BackendKind::Auto,
            (WideFamily::Product, 2) => BackendKind::ProductState,
            (WideFamily::Product, 3) => BackendKind::Factored,
            (WideFamily::Product, 4) => BackendKind::Mps { max_bond_dim: 2 },
            (WideFamily::Product, _) => BackendKind::Statevector,
            (WideFamily::General, _) => decode_wide_backend(kind_raw),
        }
    };
    let query_tag = b.below(5);
    let shots_byte = b.byte();
    let limits = decode_wide_limits(b.below(6), b.byte());

    let num_cbits = 1 + b.below(8);
    let mut circuit = Circuit::new(width, num_cbits);
    let op_count = 4 + b.below(MAX_WIDE_OPS - 3);

    // Ensure high qubit indices (>= 60, including >= 64 when width > 64) are always active.
    let hi = width - 1;
    let mid = 63.min(width - 1);
    match family {
        WideFamily::Clifford => {
            circuit.add_gate(Gate::H, &[0]);
            circuit.add_gate(Gate::H, &[mid]);
            if hi != mid {
                circuit.add_gate(Gate::Cx, &[mid, hi]);
            }
            while !b.exhausted() && circuit.instructions.len() < op_count {
                push_unitary_op(&mut circuit, &mut b, 0);
            }
        }
        WideFamily::Product => {
            circuit.add_gate(Gate::Ry(b.angle()), &[0]);
            circuit.add_gate(Gate::Rx(b.angle()), &[mid]);
            if hi != mid {
                circuit.add_gate(Gate::Rz(b.angle()), &[hi]);
            }
            while !b.exhausted() && circuit.instructions.len() < op_count {
                let op = b.below(15);
                if op <= 10 {
                    let q = b.below(width);
                    circuit.add_gate(one_qubit_named(op), &[q]);
                } else {
                    add_1q_rot(&mut circuit, &mut b, op - 11);
                }
            }
        }
        WideFamily::General => {
            circuit.add_gate(Gate::H, &[hi]);
            let limited_ops = op_count.min(20);
            while !b.exhausted() && circuit.instructions.len() < limited_ops {
                if b.below(4) == 0 {
                    let pair = b.distinct(width, 2);
                    let g = [Gate::Cx, Gate::Cz, Gate::Swap][b.below(3)].clone();
                    circuit.add_gate(g, &pair);
                } else {
                    let op = b.below(15);
                    if op <= 10 {
                        let q = b.below(width);
                        circuit.add_gate(one_qubit_named(op), &[q]);
                    } else {
                        add_1q_rot(&mut circuit, &mut b, op - 11);
                    }
                }
            }
        }
    }

    if (flags & 0x20) != 0 {
        let meas_qubits = [0, 1, mid, hi];
        for (bit, &q) in meas_qubits.iter().take(num_cbits).enumerate() {
            circuit.add_measure(q, bit);
        }
    }

    let query = match query_tag {
        0 => FuzzQuery::Run,
        1 => FuzzQuery::Shots(4 + (shots_byte as usize % 5)),
        2 => FuzzQuery::Counts(4 + (shots_byte as usize % 5)),
        3 => FuzzQuery::Marginals,
        _ => {
            let count = 1 + b.below(2);
            let obs = (0..count)
                .map(|_| {
                    let w = 1 + b.below(3);
                    pauli_terms_from_bytes(&mut b, width, w, true)
                })
                .collect();
            FuzzQuery::Expectation(obs)
        }
    };

    WideSimulateCase {
        family,
        circuit,
        kind,
        query,
        limits,
        require_exact,
    }
}

fn wide_plan_parity<T>(
    case: &WideSimulateCase,
    name: &str,
    plan: &prism_q::Result<Plan>,
    res: &prism_q::Result<T>,
) {
    let planned_fail = plan.as_ref().map_or(true, |p| p.would_fail.is_some());
    let runtime_limit = matches!(
        res,
        Err(PrismError::ResourceLimit(rl)) if matches!(
            rl.knob,
            Some(
                LimitKnob::TnPeakQubits
                    | LimitKnob::SparseQubits
                    | LimitKnob::FactoredMergeQubits
                    | LimitKnob::StabilizerClusterQubits
                    | LimitKnob::MpsWorkspaceQubits
            )
        )
    );
    if !planned_fail && runtime_limit {
        return;
    }
    assert_eq!(
        planned_fail,
        res.is_err(),
        "wide({}q): plan and {name} disagree\nplan: {:?}\nres: {:?}\n{case:#?}",
        case.circuit.num_qubits,
        plan.as_ref().map(|p| &p.would_fail),
        res.as_ref().map(|_| ()),
    );
}

fn wide_check_meta(case: &WideSimulateCase, plan: &Plan, meta: &RunMetadata) {
    let ok = (meta.backend == plan.backend
        && meta.placement == plan.placement
        && meta.reason == plan.rule)
        || plan.fallbacks.iter().any(|fb| {
            fb.would_fail.is_none()
                && meta.backend == fb.backend
                && meta.placement == fb.placement
                && meta.reason == fb.rule
        })
        || (meta.reason == RouteRule::DeviceInitializationFallback
            && meta.placement == Placement::Host
            && meta.backend == plan.backend);
    assert!(
        ok,
        "wide({}q): plan/metadata mismatch\nplan: {plan:#?}\nmeta: {meta:#?}\n{case:#?}",
        case.circuit.num_qubits
    );
    let exact_ok = match plan.exactness {
        PlannedExactness::Exact => meta.exactness == Exactness::Exact,
        PlannedExactness::Approximate { .. } => {
            matches!(
                meta.exactness,
                Exactness::Exact | Exactness::Approximate { .. }
            )
        }
        PlannedExactness::Estimated { samples } => {
            assert_eq!(meta.shots, Some(samples), "wide: shot count mismatch");
            meta.exactness
                == Exactness::Approximate {
                    fidelity_lower_bound: None,
                }
        }
        _ => true,
    };
    assert!(
        exact_ok,
        "wide({}q): planned {:?}, got {:?}\n{case:#?}",
        case.circuit.num_qubits, plan.exactness, meta.exactness
    );
}

/// Run a 60 to 70 qubit case, checking no panic, no shift overflow, plan parity, and
/// basic output invariants.
pub fn check_wide_simulate_case(case: &WideSimulateCase) {
    let mut req = simulate(&case.circuit)
        .backend(case.kind.clone())
        .limits(case.limits);
    if case.require_exact {
        req = req.require_exact();
    }
    let query = match &case.query {
        FuzzQuery::Run => Query::Run,
        FuzzQuery::Shots(s) => Query::Shots(*s),
        FuzzQuery::Counts(s) => Query::Counts(*s),
        FuzzQuery::Marginals => Query::Marginals,
        FuzzQuery::Expectation(obs) => Query::Expectation(obs),
    };
    let plan = req.plan(query);
    let req = req.seed(42);
    let n = case.circuit.num_qubits;

    match &case.query {
        FuzzQuery::Run => {
            let res = req.run();
            wide_plan_parity(case, "run", &plan, &res);
            if let Ok(outcome) = res {
                if let Ok(plan) = &plan {
                    wide_check_meta(case, plan, &outcome.metadata);
                }
                assert!(
                    !matches!(outcome.probabilities, Some(Probabilities::Dense(_))),
                    "wide({n}q): returned Dense probabilities\n{case:#?}"
                );
                assert_eq!(
                    outcome.classical_bits.len(),
                    case.circuit.num_classical_bits
                );
            }
        }
        FuzzQuery::Shots(n_shots) => {
            let res = req.shots(*n_shots);
            wide_plan_parity(case, "shots", &plan, &res);
            if let Ok(shots) = res {
                if let Ok(plan) = &plan {
                    wide_check_meta(case, plan, &shots.metadata);
                }
                assert_eq!(shots.shots.len(), *n_shots);
                for row in &shots.shots {
                    assert_eq!(row.len(), case.circuit.num_classical_bits);
                }
            }
        }
        FuzzQuery::Counts(n_shots) => {
            let res = req.sample_counts(*n_shots);
            wide_plan_parity(case, "sample_counts", &plan, &res);
            if let Ok(counts) = res {
                if let Ok(plan) = &plan {
                    wide_check_meta(case, plan, &counts.metadata);
                }
                assert_eq!(counts.num_classical_bits, case.circuit.num_classical_bits);
                assert_eq!(counts.counts.values().sum::<u64>(), *n_shots as u64);
            }
        }
        FuzzQuery::Marginals => {
            let res = req.marginals();
            wide_plan_parity(case, "marginals", &plan, &res);
            if let Ok(m) = res {
                if let Ok(plan) = &plan {
                    wide_check_meta(case, plan, &m.metadata);
                }
                assert_eq!(m.marginals.len(), n);
                for &(p0, p1) in &m.marginals {
                    assert!(
                        p0.is_finite() && p1.is_finite() && (p0 + p1 - 1.0).abs() <= 1e-6,
                        "wide({n}q): invalid marginal ({p0}, {p1})"
                    );
                }
                let has_measure = case
                    .circuit
                    .instructions
                    .iter()
                    .any(|i| matches!(i, Instruction::Measure { .. }));
                if case.family == WideFamily::Product
                    && m.metadata.exactness == Exactness::Exact
                    && !has_measure
                    && !matches!(case.kind, BackendKind::ProductState)
                    && let Ok(prod) = simulate(&case.circuit)
                        .backend(BackendKind::ProductState)
                        .seed(42)
                        .marginals()
                {
                    for (q, (&(g0, g1), &(w0, w1))) in
                        m.marginals.iter().zip(&prod.marginals).enumerate()
                    {
                        assert!(
                            (g0 - w0).abs() <= SIMULATE_EPS && (g1 - w1).abs() <= SIMULATE_EPS,
                            "wide({n}q): product marginal q{q} ({g0}, {g1}) vs ({w0}, {w1})"
                        );
                    }
                }
            }
        }
        FuzzQuery::Expectation(obs) => {
            let res = req.expectation_values_reported(obs);
            wide_plan_parity(case, "expectation_values", &plan, &res);
            if let Ok(e) = res {
                if let Ok(plan) = &plan {
                    wide_check_meta(case, plan, &e.metadata);
                }
                assert_eq!(e.values.len(), obs.len());
                for &v in &e.values {
                    assert!(
                        v.is_finite() && v.abs() <= 1.0 + 1e-6,
                        "wide({n}q): invalid expectation {v}"
                    );
                }
                let has_measure = case
                    .circuit
                    .instructions
                    .iter()
                    .any(|i| matches!(i, Instruction::Measure { .. }));
                if case.family == WideFamily::Product
                    && e.metadata.exactness == Exactness::Exact
                    && !has_measure
                    && !matches!(case.kind, BackendKind::ProductState)
                    && let Ok(prod) = simulate(&case.circuit)
                        .backend(BackendKind::ProductState)
                        .seed(42)
                        .expectation_values_reported(obs)
                {
                    for (i, (&g, &w)) in e.values.iter().zip(&prod.values).enumerate() {
                        assert!(
                            (g - w).abs() <= SIMULATE_EPS,
                            "wide({n}q): product expectation[{i}] {g} vs {w}"
                        );
                    }
                }
            }
        }
    }
}

/// Decode and check one wide-circuit input.
pub fn check_wide_simulate(data: &[u8]) {
    check_wide_simulate_case(&wide_case_from_bytes(data));
}

/// Decoded parametric unitary circuit for gradient cross-checking.
#[derive(Debug)]
pub struct GradientCase {
    pub template: Circuit,
    pub params: Parameters,
    pub values: Vec<f64>,
    pub hamiltonian: PauliObservable,
    pub shift_backend: BackendKind,
}

fn push_grad_gate(c: &mut Circuit, b: &mut Bytes<'_>) {
    let n = c.num_qubits;
    let op = b.below(20);
    match op {
        0..=5 => {
            let kind = op % 4;
            add_1q_rot(c, b, kind);
        }
        6 if n >= 2 => {
            let t = b.distinct(n, 2);
            c.add_gate(Gate::Rzz(b.angle()), &t);
        }
        7 => {
            let weight = (1 + b.below(3)).min(n);
            let theta = b.angle();
            let factors = pauli_terms_from_bytes(b, n, weight, false);
            c.add_pauli_rotation(theta, &factors);
        }
        8..=13 => {
            let q = b.below(n);
            c.add_gate(one_qubit_named(b.below(11)), &[q]);
        }
        14..=16 if n >= 2 => {
            let gate = [Gate::Cx, Gate::Cz, Gate::Swap][b.below(3)].clone();
            let t = b.distinct(n, 2);
            c.add_gate(gate, &t);
        }
        17 if n >= 2 => {
            let t = b.distinct(n, 2);
            c.add_gate(Gate::cphase(b.angle()), &t);
        }
        18 if n >= 2 => {
            let t = b.distinct(n, 2);
            c.add_gate(Gate::cu(u3(b.angle(), b.angle(), b.angle())), &t);
        }
        _ => {
            let k = 1 + b.below(n);
            c.add_barrier(&b.distinct(n, k));
        }
    }
}

/// Decode a small parametric unitary circuit, parameter binding, Hamiltonian, and
/// exact shift backend.
pub fn gradient_case_from_bytes(data: &[u8]) -> GradientCase {
    let mut b = Bytes::new(data);
    let flags = b.byte();
    let n = 1 + b.below(4);
    let num_ops = 2 + b.below(11);

    let mut template = Circuit::new(n, 0);
    for _ in 0..num_ops {
        push_grad_gate(&mut template, &mut b);
    }

    let bindable: Vec<usize> = template
        .instructions
        .iter()
        .enumerate()
        .filter_map(|(i, inst)| match inst {
            Instruction::Gate { gate, .. } if gate.pauli_generator().is_some() => Some(i),
            _ => None,
        })
        .collect();

    let empty_params = (flags & 0x07) == 0;
    let params = if empty_params {
        let trailing = b.below(3);
        Parameters::new(trailing)
    } else {
        let mut indices = bindable;
        if indices.is_empty() {
            let idx = template.instructions.len();
            template.add_gate(Gate::Ry(b.angle()), &[b.below(n)]);
            indices.push(idx);
        }
        if (flags & 0x08) == 0 {
            Parameters::all_rotations(&template)
        } else {
            let used_slots = 1 + b.below(indices.len().min(5));
            let trailing = b.below(2);
            let num_slots = used_slots + trailing;
            const SCALES: [f64; 6] = [1.0, -1.0, 0.5, 2.0, -0.5, 1.5];
            const OFFSETS: [f64; 4] = [0.0, FRAC_PI_4, -0.3, 0.7];
            let mut links = Vec::with_capacity(indices.len());
            for (k, &inst_idx) in indices.iter().enumerate() {
                if (flags & 0x10) != 0 && k > 0 && b.byte().is_multiple_of(4) {
                    continue;
                }
                let slot = if k < used_slots {
                    k
                } else {
                    b.below(used_slots)
                };
                links.push(ParamLink {
                    instruction: inst_idx,
                    slot,
                    scale: SCALES[b.below(SCALES.len())],
                    offset: OFFSETS[b.below(OFFSETS.len())],
                });
            }
            Parameters::from_links(links, num_slots)
        }
    };

    let values: Vec<f64> = (0..params.num_slots())
        .map(|_| {
            let raw = u16::from_le_bytes([b.byte(), b.byte()]);
            (f64::from(raw) / 65536.0) * 4.0 * PI - 2.0 * PI
        })
        .collect();

    let term_count = 1 + b.below(4);
    let mut terms: Vec<(f64, Vec<PauliTerm>)> = Vec::with_capacity(term_count);
    for t in 0..term_count {
        let coeff = (f64::from(b.byte()) - 128.0) / 64.0;
        let coeff = if coeff == 0.0 { 0.5 } else { coeff };
        let paulis = if t > 0 && b.byte().is_multiple_of(8) {
            Vec::new()
        } else {
            let w = 1 + b.below(n.min(3));
            pauli_terms_from_bytes(&mut b, n, w, true)
        };
        terms.push((coeff, paulis));
    }
    let hamiltonian = PauliObservable::from_terms(terms).expect("valid PauliObservable");

    let shift_backend = match b.below(6) {
        0 => BackendKind::Auto,
        1 => BackendKind::Statevector,
        2 if n <= 3 => BackendKind::DensityMatrix,
        3 => BackendKind::Mps { max_bond_dim: 16 },
        4 if n <= 3 => BackendKind::Mpo { max_bond_dim: 16 },
        _ => BackendKind::Factored,
    };

    GradientCase {
        template,
        params,
        values,
        hamiltonian,
        shift_backend,
    }
}

fn statevector_hamiltonian_expectation(circuit: &Circuit, hamiltonian: &PauliObservable) -> f64 {
    let mut backend = StatevectorBackend::new(42);
    backend
        .init(circuit.num_qubits, circuit.num_classical_bits)
        .expect("fd reference init");
    let expanded = expand_pauli_rotations(circuit);
    for inst in &expanded.instructions {
        backend.apply(inst).expect("fd reference apply");
    }
    let terms = hamiltonian.terms();
    let paulis: Vec<Vec<PauliTerm>> = terms.iter().map(|(_, p)| p.clone()).collect();
    let expectations = backend
        .pauli_expectations(&paulis)
        .expect("fd reference pauli_expectations");
    terms
        .iter()
        .zip(&expectations)
        .map(|((coeff, _), &exp)| coeff * exp)
        .sum()
}

/// Compare adjoint `expectation_gradient`, `expectation_gradient_shift`, and central
/// finite differences on a parametric unitary circuit.
pub fn check_gradient_case(case: &GradientCase) {
    let bound = case
        .params
        .bind(&case.template, &case.values)
        .expect("gradient case bind");

    let adjoint = simulate(&bound)
        .seed(42)
        .expectation_gradient(&case.hamiltonian, &case.params)
        .expect("adjoint gradient");
    let shift = simulate(&bound)
        .backend(case.shift_backend.clone())
        .seed(42)
        .expectation_gradient_shift(&case.hamiltonian, &case.params)
        .expect("parameter-shift gradient");
    let ref_val = statevector_hamiltonian_expectation(&bound, &case.hamiltonian);

    assert!(
        (adjoint.value - ref_val).abs() <= GRAD_SHIFT_EPS,
        "adjoint value {} vs reference {ref_val}\n{case:#?}",
        adjoint.value
    );
    assert!(
        (shift.value - ref_val).abs() <= GRAD_SHIFT_EPS,
        "shift value {} vs reference {ref_val}\n{case:#?}",
        shift.value
    );
    assert_eq!(adjoint.gradient.len(), case.params.num_slots());
    assert_eq!(shift.gradient.len(), case.params.num_slots());

    let mut perturbed = case.values.clone();
    for slot in 0..case.params.num_slots() {
        let base = case.values[slot];
        perturbed[slot] = base + GRAD_FD_H;
        let c_plus = case
            .params
            .bind(&case.template, &perturbed)
            .expect("fd bind +h");
        let e_plus = statevector_hamiltonian_expectation(&c_plus, &case.hamiltonian);

        perturbed[slot] = base - GRAD_FD_H;
        let c_minus = case
            .params
            .bind(&case.template, &perturbed)
            .expect("fd bind -h");
        let e_minus = statevector_hamiltonian_expectation(&c_minus, &case.hamiltonian);
        perturbed[slot] = base;

        let fd = (e_plus - e_minus) / (2.0 * GRAD_FD_H);
        let g_adj = adjoint.gradient[slot];
        let g_shift = shift.gradient[slot];

        assert!(
            (g_adj - g_shift).abs() <= GRAD_SHIFT_EPS,
            "gradient[{slot}]: adjoint {g_adj} vs shift {g_shift} (fd {fd})\n{case:#?}"
        );
        assert!(
            (g_adj - fd).abs() <= GRAD_FD_EPS,
            "gradient[{slot}]: adjoint {g_adj} vs fd {fd} (shift {g_shift})\n{case:#?}"
        );
    }
}

/// Decode and check one parametric gradient input.
pub fn check_gradient(data: &[u8]) {
    check_gradient_case(&gradient_case_from_bytes(data));
}
