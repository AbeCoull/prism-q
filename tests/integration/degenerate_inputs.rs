//! Degenerate inputs driven through every backend kind and terminal: an identity
//! or empty observable, a constant-only observable, a circuit with no gates, zero
//! shots, a single qubit, repeated measurement of one qubit, and noise rates of
//! exactly 0, exactly 1, and below the resolution of `1 - p`. Each case returns the
//! correct value or a clean `PrismError`; a panic fails the test.

use crate::common;

use common::SEED;
use prism_q::backend::Backend;
use prism_q::backend::camps::CampsBackend;
use prism_q::backend::mpo::MpoBackend;
use prism_q::backend::real_statevector::RealStatevectorBackend;
use prism_q::backend::stabilizer::StabilizerBackend;
use prism_q::backend::tn_bp::TensorNetworkBpBackend;
use prism_q::circuit::dynamic::{
    ClassicalExpr, ClassicalValue, DynamicProgram, DynamicProgramBuilder,
};
use prism_q::circuit::{ClassicalCondition, Instruction, SmallVec, guarded};
use prism_q::engines::spectral_dm::{SpectralDmOptions, SpectralDmState};
use prism_q::engines::unified_pauli::SpdTruncation;
use prism_q::sim::noise::{NoiseChannel, NoiseEvent, NoiseModel};
use prism_q::{
    BackendKind, Circuit, Gate, Limits, PauliObservable, PauliTerm, PrismError, Result, sim,
    simulate, simulate_program,
};

const EPS: f64 = 1e-10;

fn kinds() -> Vec<BackendKind> {
    vec![
        BackendKind::Auto,
        BackendKind::Statevector,
        BackendKind::Stabilizer,
        BackendKind::Sparse,
        BackendKind::Mps { max_bond_dim: 8 },
        BackendKind::Camps { max_bond_dim: 8 },
        BackendKind::Mpo { max_bond_dim: 8 },
        BackendKind::TensorNetworkBp { max_bond_dim: 8 },
        BackendKind::ProductState,
        BackendKind::TensorNetwork,
        BackendKind::TensorNetworkBounded { tolerance: 1e-9 },
        BackendKind::Factored,
        BackendKind::FactoredStabilizer,
        BackendKind::DensityMatrix,
        BackendKind::StabilizerRank,
        BackendKind::StochasticPauli { num_samples: 256 },
        BackendKind::DeterministicPauli {
            truncation: SpdTruncation::Threshold {
                epsilon: 0.0,
                max_terms: 0,
            },
        },
        BackendKind::PauliPath {
            epsilon: 0.0,
            max_terms: 0,
        },
    ]
}

/// A kind that resolves to an exact engine: its values must match the closed form
/// whenever it answers at all.
fn is_exact(kind: &BackendKind) -> bool {
    !matches!(
        kind,
        BackendKind::StochasticPauli { .. } | BackendKind::TensorNetworkBounded { .. }
    )
}

/// A result or a clean error. A panic inside `f` propagates and fails the test.
fn answered<T>(result: Result<T>) -> Option<T> {
    result.ok()
}

fn assert_near(label: &str, got: f64, want: f64, exact: bool) {
    let tol = if exact { EPS } else { 0.2 };
    assert!(
        (got - want).abs() <= tol,
        "{label}: {got} vs closed form {want}"
    );
}

fn empty(n: usize) -> Circuit {
    Circuit::new(n, 0)
}

fn one_gate(n: usize) -> Circuit {
    let mut circuit = Circuit::new(n, 0);
    circuit.add_gate(Gate::X, &[0]);
    circuit
}

#[test]
fn circuits_without_gates_read_the_zero_state() {
    for n in [1, 3] {
        let circuit = empty(n);
        for kind in kinds() {
            let label = format!("{kind:?} on {n} idle qubits");
            if let Some(run) = answered(simulate(&circuit).backend(kind.clone()).seed(SEED).run())
                && let Some(probs) = run.probabilities
            {
                let probs = probs.to_vec();
                assert_near(&label, probs[0], 1.0, true);
                assert_near(&label, probs.iter().sum(), 1.0, true);
            }
            if let Some(marginals) = answered(
                simulate(&circuit)
                    .backend(kind.clone())
                    .seed(SEED)
                    .marginals(),
            ) {
                for &(p0, _) in &marginals.marginals {
                    assert_near(&label, p0, 1.0, is_exact(&kind));
                }
            }
            if let Some(values) = answered(
                simulate(&circuit)
                    .backend(kind.clone())
                    .seed(SEED)
                    .expectation_values(&[vec![PauliTerm::z(n - 1)], vec![PauliTerm::x(0)]]),
            ) {
                assert_near(&label, values[0], 1.0, is_exact(&kind));
                assert_near(&label, values[1], 0.0, is_exact(&kind));
            }
            if let Some(state) = answered(
                simulate(&circuit)
                    .backend(kind.clone())
                    .seed(SEED)
                    .state_vector(),
            ) {
                assert_near(&label, state[0].norm_sqr(), 1.0, true);
            }
        }
    }
}

#[test]
fn single_qubit_terminals_answer_or_decline_cleanly() {
    let circuit = one_gate(1);
    for kind in kinds() {
        let label = format!("{kind:?}");
        if let Some(run) = answered(simulate(&circuit).backend(kind.clone()).seed(SEED).run())
            && let Some(probs) = run.probabilities
        {
            assert_near(&label, probs.to_vec()[1], 1.0, true);
        }
        if let Some(values) = answered(
            simulate(&circuit)
                .backend(kind.clone())
                .seed(SEED)
                .expectation_values(&[vec![PauliTerm::z(0)]]),
        ) {
            assert_near(&label, values[0], -1.0, is_exact(&kind));
        }
        if let Some(rho) = answered(
            simulate(&circuit)
                .backend(kind.clone())
                .seed(SEED)
                .reduced_density_matrix(&[0]),
        ) {
            assert_near(&label, rho.data[3].re, 1.0, true);
        }
        let mut measured = circuit.clone();
        measured.num_classical_bits = 1;
        measured.add_measure(0, 0);
        if let Some(shots) = answered(
            simulate(&measured)
                .backend(kind.clone())
                .seed(SEED)
                .shots(16),
        ) {
            assert!(shots.shots.iter().all(|shot| shot == &[true]), "{label}");
        }
    }
}

fn identity_cases(n: usize) -> Vec<Circuit> {
    let mut entangled = Circuit::new(n, 0);
    entangled.add_gate(Gate::H, &[0]);
    for q in 0..n - 1 {
        entangled.add_gate(Gate::Cx, &[q, q + 1]);
    }
    let mut rotated = entangled.clone();
    for q in 0..n {
        rotated.add_gate(Gate::Ry(0.3 + 0.1 * q as f64), &[q]);
    }
    vec![empty(n), entangled, rotated]
}

// Three qubits stays under the tensor expectation route's floor in either build; the
// route itself has its own test below.
#[test]
fn an_identity_term_reads_one_on_every_kind() {
    for n in [1, 3] {
        for circuit in identity_cases(n) {
            for kind in kinds() {
                let label = format!("{kind:?} on {n} qubits");
                if let Some(values) = answered(
                    simulate(&circuit)
                        .backend(kind.clone())
                        .seed(SEED)
                        .expectation_values(&[Vec::new(), vec![PauliTerm::z(0)]]),
                ) {
                    assert_eq!(values.len(), 2, "{label}");
                    assert_near(&label, values[0], 1.0, true);
                }
            }
        }
    }
}

#[cfg(not(prism_lowered_thresholds))]
const TENSOR_ROUTE_WIDTH: usize = 18;
#[cfg(prism_lowered_thresholds)]
const TENSOR_ROUTE_WIDTH: usize = 4;

#[test]
fn an_identity_term_reads_one_on_the_auto_tensor_route() {
    let circuit = identity_cases(TENSOR_ROUTE_WIDTH).remove(2);
    let values = simulate(&circuit)
        .seed(SEED)
        .expectation_values(&[Vec::new(), vec![PauliTerm::z(0)]])
        .unwrap();
    assert_near("auto tensor route", values[0], 1.0, true);
}

#[test]
fn an_empty_observable_list_returns_no_values() {
    for circuit in identity_cases(3) {
        for kind in kinds() {
            if let Some(values) = answered(
                simulate(&circuit)
                    .backend(kind.clone())
                    .seed(SEED)
                    .expectation_values(&[]),
            ) {
                assert!(values.is_empty(), "{kind:?}");
            }
        }
    }
}

#[test]
fn a_constant_observable_reads_its_constant_with_zero_variance() {
    let constant = PauliObservable::from_terms([(2.5, Vec::new())]).unwrap();
    let nothing = PauliObservable::from_terms(Vec::<(f64, Vec<PauliTerm>)>::new()).unwrap();
    for circuit in identity_cases(3) {
        for kind in kinds() {
            let label = format!("{kind:?}");
            if let Some(result) = answered(
                simulate(&circuit)
                    .backend(kind.clone())
                    .seed(SEED)
                    .observable_expectation(&constant),
            ) {
                assert_near(&label, result.mean, 2.5, true);
                if let Some(variance) = result.variance {
                    assert_near(&label, variance, 0.0, true);
                }
            }
            if let Some(result) = answered(
                simulate(&circuit)
                    .backend(kind.clone())
                    .seed(SEED)
                    .observable_variance(&constant),
            ) {
                assert_near(&label, result.mean, 2.5, true);
                assert_near(&label, result.variance, 0.0, true);
            }
            if let Some(result) = answered(
                simulate(&circuit)
                    .backend(kind.clone())
                    .seed(SEED)
                    .observable_expectation(&nothing),
            ) {
                assert_near(&label, result.mean, 0.0, true);
            }
        }
    }
}

#[test]
fn zero_shots_return_no_rows() {
    let mut measured = Circuit::new(3, 3);
    measured.add_gate(Gate::H, &[0]);
    measured.add_gate(Gate::Cx, &[0, 1]);
    for q in 0..3 {
        measured.add_measure(q, q);
    }
    let noise = NoiseModel::uniform_depolarizing(&measured, 0.1);
    for kind in kinds() {
        let label = format!("{kind:?}");
        if let Some(shots) = answered(
            simulate(&measured)
                .backend(kind.clone())
                .seed(SEED)
                .shots(0),
        ) {
            assert!(shots.shots.is_empty(), "{label}");
        }
        if let Some(counts) = answered(
            simulate(&measured)
                .backend(kind.clone())
                .seed(SEED)
                .sample_counts(0),
        ) {
            assert!(counts.counts.is_empty(), "{label}");
        }
        if let Some(shots) = answered(
            simulate(&measured)
                .backend(kind.clone())
                .noise(&noise)
                .seed(SEED)
                .shots(0),
        ) {
            assert!(shots.shots.is_empty(), "{label} with noise");
        }
    }
}

#[test]
fn repeated_measurement_of_one_qubit_agrees_with_itself() {
    let mut circuit = Circuit::new(2, 3);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    for bit in 0..3 {
        circuit.add_measure(0, bit);
    }
    let mut rotated = Circuit::new(2, 3);
    rotated.add_gate(Gate::Ry(0.7), &[0]);
    rotated.add_gate(Gate::Cx, &[0, 1]);
    for bit in 0..3 {
        rotated.add_measure(0, bit);
    }
    for circuit in [circuit, rotated] {
        for kind in kinds() {
            let label = format!("{kind:?}");
            if let Some(shots) = answered(
                simulate(&circuit)
                    .backend(kind.clone())
                    .seed(SEED)
                    .shots(64),
            ) {
                assert_eq!(shots.shots.len(), 64, "{label}");
                for shot in &shots.shots {
                    assert!(
                        shot[0] == shot[1] && shot[1] == shot[2],
                        "{label}: {shot:?}"
                    );
                }
            }
            if let Some(counts) = answered(
                simulate(&circuit)
                    .backend(kind.clone())
                    .seed(SEED)
                    .sample_counts(64),
            ) {
                for key in counts.counts.keys() {
                    let bits = key.first().copied().unwrap_or(0);
                    assert!(bits == 0 || bits == 0b111, "{label}: {bits:03b}");
                }
            }
        }
    }
}

/// X on qubit 0, Z on qubit 1, then a CX, measured: the ideal record is `11`. Every
/// gate fires one event per target, so a channel that fires on every event leaves
/// qubit 1 with an odd number of flips and the record off `11`.
fn flip_circuit(clifford: bool) -> Circuit {
    let mut circuit = Circuit::new(2, 2);
    circuit.add_gate(Gate::X, &[0]);
    circuit.add_gate(Gate::Z, &[1]);
    if !clifford {
        circuit.add_gate(Gate::T, &[0]);
    }
    circuit.add_gate(Gate::Cx, &[0, 1]);
    circuit.add_measure(0, 0);
    circuit.add_measure(1, 1);
    circuit
}

fn on_every_gate(circuit: &Circuit, channel: NoiseChannel) -> NoiseModel {
    let mut model = NoiseModel::uniform_depolarizing(circuit, 0.0);
    for event in model.after_gate.iter_mut().flatten() {
        *event = NoiseEvent {
            channel: channel.clone(),
            qubits: event.qubits.clone(),
        };
    }
    model
}

/// Kinds that sample a noise model per trajectory or from the exact mixture. `Auto`
/// and `Stabilizer` on a Clifford circuit take the Clifford samplers instead.
fn trajectory_kinds() -> Vec<BackendKind> {
    vec![
        BackendKind::Statevector,
        BackendKind::Sparse,
        BackendKind::Mps { max_bond_dim: 8 },
        BackendKind::Camps { max_bond_dim: 8 },
        BackendKind::Mpo { max_bond_dim: 8 },
        BackendKind::TensorNetworkBp { max_bond_dim: 8 },
        BackendKind::DensityMatrix,
    ]
}

fn clifford_sampler_kinds() -> Vec<BackendKind> {
    vec![BackendKind::Auto, BackendKind::Stabilizer]
}

fn all_noise_kinds() -> Vec<BackendKind> {
    let mut kinds = clifford_sampler_kinds();
    kinds.extend(trajectory_kinds());
    kinds
}

/// Shots of `circuit` under `noise` on each kind; each answer must put the ideal
/// record `11` at the frequency `p11`.
fn assert_flip_rate(
    kinds: &[BackendKind],
    circuit: &Circuit,
    noise: &NoiseModel,
    p11: f64,
    label: &str,
) {
    let shots = 2000;
    for kind in kinds {
        if let Some(result) = answered(
            simulate(circuit)
                .backend(kind.clone())
                .noise(noise)
                .seed(SEED)
                .shots(shots),
        ) {
            let hits = result
                .shots
                .iter()
                .filter(|shot| shot[0] && shot[1])
                .count() as f64
                / shots as f64;
            assert_eq!(hits, p11, "{label} on {kind:?}: P(11)");
        }
    }
}

fn pauli_x(p: f64) -> NoiseChannel {
    NoiseChannel::Pauli {
        px: p,
        py: 0.0,
        pz: 0.0,
    }
}

fn tiny_channels() -> Vec<NoiseChannel> {
    [1e-300, 5e-17]
        .into_iter()
        .flat_map(|p| {
            [
                pauli_x(p),
                NoiseChannel::Pauli {
                    px: p,
                    py: p,
                    pz: p,
                },
                NoiseChannel::Depolarizing { p },
                NoiseChannel::AmplitudeDamping { gamma: p },
            ]
        })
        .collect()
}

#[test]
fn a_zero_rate_leaves_the_ideal_record() {
    for clifford in [true, false] {
        let circuit = flip_circuit(clifford);
        for channel in [
            pauli_x(0.0),
            NoiseChannel::Depolarizing { p: 0.0 },
            NoiseChannel::AmplitudeDamping { gamma: 0.0 },
        ] {
            let noise = on_every_gate(&circuit, channel.clone());
            assert_flip_rate(
                &all_noise_kinds(),
                &circuit,
                &noise,
                1.0,
                &format!("{channel:?}"),
            );
        }
    }
}

#[test]
fn a_unit_rate_applies_the_channel_every_time() {
    // A certain X after every gate target: qubit 1 takes one flip before the CX and
    // one after, so it reads the copy of qubit 0, which ends flipped: never `11`.
    // Full damping drains qubit 0 before the CX and leaves `00`.
    for clifford in [true, false] {
        let circuit = flip_circuit(clifford);
        for channel in [pauli_x(1.0), NoiseChannel::AmplitudeDamping { gamma: 1.0 }] {
            let noise = on_every_gate(&circuit, channel.clone());
            assert_flip_rate(
                &all_noise_kinds(),
                &circuit,
                &noise,
                0.0,
                &format!("{channel:?}"),
            );
        }
    }
}

#[test]
fn tiny_rates_leave_the_ideal_record_on_trajectory_routes() {
    for clifford in [true, false] {
        let circuit = flip_circuit(clifford);
        let kinds = if clifford {
            trajectory_kinds()
        } else {
            all_noise_kinds()
        };
        for channel in tiny_channels() {
            let noise = on_every_gate(&circuit, channel.clone());
            assert_flip_rate(&kinds, &circuit, &noise, 1.0, &format!("{channel:?}"));
        }
    }
}

#[test]
fn tiny_rates_leave_the_ideal_record_on_the_clifford_samplers() {
    let circuit = flip_circuit(true);
    for channel in tiny_channels() {
        let noise = on_every_gate(&circuit, channel.clone());
        assert_flip_rate(
            &clifford_sampler_kinds(),
            &circuit,
            &noise,
            1.0,
            &format!("{channel:?}"),
        );
    }
}

#[test]
fn zero_qubit_circuits_answer_or_decline_cleanly() {
    let circuit = Circuit::new(0, 0);
    let constant = PauliObservable::from_terms([(2.5, Vec::new())]).unwrap();
    for kind in kinds() {
        let label = format!("{kind:?} on 0 qubits");
        if let Some(run) = answered(simulate(&circuit).backend(kind.clone()).seed(SEED).run())
            && let Some(probs) = run.probabilities
        {
            let probs = probs.to_vec();
            assert_eq!(probs.len(), 1, "{label}");
            assert_near(&label, probs[0], 1.0, true);
        }
        if let Some(marginals) = answered(
            simulate(&circuit)
                .backend(kind.clone())
                .seed(SEED)
                .marginals(),
        ) {
            assert!(marginals.marginals.is_empty(), "{label}");
        }
        if let Some(values) = answered(
            simulate(&circuit)
                .backend(kind.clone())
                .seed(SEED)
                .expectation_values(&[]),
        ) {
            assert!(values.is_empty(), "{label}");
        }
        if let Some(values) = answered(
            simulate(&circuit)
                .backend(kind.clone())
                .seed(SEED)
                .expectation_values(&[Vec::new()]),
        ) {
            assert_eq!(values.len(), 1, "{label}");
            assert_near(&label, values[0], 1.0, true);
        }
        if let Some(result) = answered(
            simulate(&circuit)
                .backend(kind.clone())
                .seed(SEED)
                .observable_expectation(&constant),
        ) {
            assert_near(&label, result.mean, 2.5, true);
        }
        if let Some(shots) = answered(simulate(&circuit).backend(kind.clone()).seed(SEED).shots(0))
        {
            assert!(shots.shots.is_empty(), "{label}");
        }
        if let Some(shots) = answered(simulate(&circuit).backend(kind.clone()).seed(SEED).shots(8))
        {
            assert_eq!(shots.shots.len(), 8, "{label}");
            assert!(shots.shots.iter().all(Vec::is_empty), "{label}");
        }
    }

    let direct: [Box<dyn Backend>; 4] = [
        Box::new(RealStatevectorBackend::new(SEED)),
        Box::new(CampsBackend::new(SEED, 8)),
        Box::new(MpoBackend::new(SEED, 8)),
        Box::new(TensorNetworkBpBackend::new(SEED, 8)),
    ];
    for mut backend in direct {
        let name = backend.name().to_string();
        if answered(sim::run_on(backend.as_mut(), &circuit)).is_some()
            && let Some(probs) = answered(backend.probabilities())
        {
            assert_eq!(probs.len(), 1, "{name} on 0 qubits");
            assert_near(&name, probs[0], 1.0, true);
        }
    }

    let spectral_zero = SpectralDmState::new(0, SpectralDmOptions::default());
    if let Ok(mut state) = spectral_zero {
        state.evolve(&circuit, None).unwrap();
        let probs = state.probabilities().unwrap();
        assert_eq!(probs.len(), 1);
        assert_near("spectral_dm on 0 qubits", probs[0], 1.0, true);
    }
}

#[test]
fn zero_angle_and_identity_noop_circuits_leave_the_zero_state() {
    let mut general_noop = Circuit::new(3, 0);
    general_noop.add_gate(Gate::Id, &[0]);
    general_noop.add_gate(Gate::Rx(0.0), &[0]);
    general_noop.add_gate(Gate::Ry(0.0), &[1]);
    general_noop.add_gate(Gate::Rz(0.0), &[2]);
    general_noop.add_gate(Gate::P(0.0), &[1]);
    general_noop.add_gate(Gate::Rzz(0.0), &[0, 1]);

    let mut real_noop = Circuit::new(3, 0);
    real_noop.add_gate(Gate::Id, &[0]);
    real_noop.add_gate(Gate::Ry(0.0), &[0]);
    real_noop.add_gate(Gate::Ry(0.0), &[1]);
    real_noop.add_gate(Gate::Ry(0.0), &[2]);
    real_noop.add_gate(Gate::X, &[1]);
    real_noop.add_gate(Gate::X, &[1]);
    real_noop.add_gate(Gate::Cz, &[0, 1]);
    real_noop.add_gate(Gate::Cz, &[0, 1]);

    for (tag, circuit) in [("general_noop", &general_noop), ("real_noop", &real_noop)] {
        for kind in kinds() {
            let label = format!("{kind:?} on {tag}");
            if let Some(run) = answered(simulate(circuit).backend(kind.clone()).seed(SEED).run())
                && let Some(probs) = run.probabilities
            {
                let probs = probs.to_vec();
                assert!(probs.iter().all(|p| p.is_finite()), "{label}");
                assert_near(&label, probs[0], 1.0, true);
            }
            if let Some(values) = answered(
                simulate(circuit)
                    .backend(kind.clone())
                    .seed(SEED)
                    .expectation_values(&[vec![PauliTerm::z(0)], vec![PauliTerm::x(0)]]),
            ) {
                assert_near(&label, values[0], 1.0, is_exact(&kind));
                assert_near(&label, values[1], 0.0, is_exact(&kind));
            }
        }
    }

    let mut real = RealStatevectorBackend::new(SEED);
    sim::run_on(&mut real, &real_noop).unwrap();
    let probs = real.probabilities().unwrap();
    assert_near("real_statevector noop", probs[0], 1.0, true);
    let exp = real
        .pauli_expectations(&[vec![PauliTerm::z(0)], vec![PauliTerm::x(0)]])
        .unwrap();
    assert_near("real_statevector noop Z", exp[0], 1.0, true);
    assert_near("real_statevector noop X", exp[1], 0.0, true);
}

#[test]
fn real_statevector_degenerate_inputs_answer_or_decline_cleanly() {
    for n in [1usize, 3] {
        let circuit = empty(n);
        let mut backend = RealStatevectorBackend::new(SEED);
        sim::run_on(&mut backend, &circuit).unwrap();
        let probs = backend.probabilities().unwrap();
        assert_near("real_statevector empty", probs[0], 1.0, true);
        let sv = backend.export_statevector().unwrap();
        assert_near("real_statevector empty amp", sv[0].norm_sqr(), 1.0, true);
        let rdm = backend.reduced_density_matrix_1q(0).unwrap();
        assert_near("real_statevector empty rdm", rdm[0][0].re, 1.0, true);
        assert!(backend.pauli_expectations(&[]).unwrap().is_empty());
        let exp = backend
            .pauli_expectations(&[Vec::new(), vec![PauliTerm::z(0)], vec![PauliTerm::y(0)]])
            .unwrap();
        assert_near("real_statevector empty I", exp[0], 1.0, true);
        assert_near("real_statevector empty Z", exp[1], 1.0, true);
        assert_near("real_statevector empty Y", exp[2], 0.0, true);
        assert_eq!(backend.sample_basis_states(0, SEED).unwrap().num_shots(), 0);
        let samples = backend.sample_basis_states(16, SEED).unwrap();
        assert_eq!(samples.num_shots(), 16);
        for shot in 0..16 {
            for q in 0..n {
                assert!(!samples.bit(shot, q));
            }
        }
    }

    // Single-qubit X and repeated measurement of one qubit.
    let mut single_x = one_gate(1);
    single_x.num_classical_bits = 1;
    single_x.add_measure(0, 0);
    let mut backend = RealStatevectorBackend::new(SEED);
    sim::run_on(&mut backend, &single_x).unwrap();
    assert_eq!(backend.classical_results(), &[true]);
    assert_near(
        "real_statevector 1q X",
        backend.probabilities().unwrap()[1],
        1.0,
        true,
    );

    let mut repeated = Circuit::new(2, 3);
    repeated.add_gate(Gate::Ry(0.7), &[0]);
    repeated.add_gate(Gate::Cx, &[0, 1]);
    for bit in 0..3 {
        repeated.add_measure(0, bit);
    }
    for seed_offset in 0..16u64 {
        let mut backend = RealStatevectorBackend::new(SEED + seed_offset);
        sim::run_on(&mut backend, &repeated).unwrap();
        let bits = backend.classical_results();
        assert!(bits[0] == bits[1] && bits[1] == bits[2], "{bits:?}");
    }

    // Complex gates must decline cleanly with BackendUnsupported.
    for gate in [Gate::S, Gate::Rx(0.3), Gate::Rz(0.5)] {
        let mut complex = Circuit::new(1, 0);
        complex.add_gate(gate, &[0]);
        let mut backend = RealStatevectorBackend::new(SEED);
        let err = sim::run_on(&mut backend, &complex).unwrap_err();
        assert!(
            matches!(err, PrismError::BackendUnsupported { .. }),
            "unexpected error for complex gate on real_statevector: {err:?}"
        );
    }

    // 4-qubit real no-op exercises Auto -> RealStatevector routing under lowered thresholds.
    let mut auto_real_noop = Circuit::new(4, 0);
    auto_real_noop.add_gate(Gate::Ry(0.0), &[0]);
    auto_real_noop.add_gate(Gate::Cx, &[0, 1]);
    auto_real_noop.add_gate(Gate::Cx, &[0, 1]);
    let exp = simulate(&auto_real_noop)
        .seed(SEED)
        .expectation_values(&[Vec::new(), vec![PauliTerm::z(0)]])
        .unwrap();
    assert_near("auto real noop I", exp[0], 1.0, true);
    assert_near("auto real noop Z", exp[1], 1.0, true);
}

#[test]
fn spectral_dm_degenerate_inputs_answer_or_decline_cleanly() {
    for bad in [
        SpectralDmOptions {
            max_rank: 0,
            ..SpectralDmOptions::default()
        },
        SpectralDmOptions {
            eigen_cutoff: -1e-6,
            ..SpectralDmOptions::default()
        },
        SpectralDmOptions {
            eigen_cutoff: f64::NAN,
            ..SpectralDmOptions::default()
        },
        SpectralDmOptions {
            eigen_cutoff: f64::INFINITY,
            ..SpectralDmOptions::default()
        },
    ] {
        let err = SpectralDmState::new(2, bad).err().unwrap();
        assert!(
            matches!(err, PrismError::InvalidParameter { .. }),
            "expected InvalidParameter for {bad:?}, got {err:?}"
        );
    }

    let constant = PauliObservable::from_terms([(2.5, Vec::new())]).unwrap();
    let nothing = PauliObservable::from_terms(Vec::<(f64, Vec<PauliTerm>)>::new()).unwrap();
    for n in [1usize, 3] {
        let mut state = SpectralDmState::new(n, SpectralDmOptions::default()).unwrap();
        state.evolve(&empty(n), None).unwrap();
        assert_near("spectral_dm empty trace", state.trace(), 1.0, true);
        assert_near("spectral_dm empty purity", state.purity(), 1.0, true);
        let probs = state.probabilities().unwrap();
        assert_near("spectral_dm empty prob0", probs[0], 1.0, true);
        assert!(state.pauli_expectations(&[]).unwrap().is_empty());
        let exp = state
            .pauli_expectations(&[Vec::new(), vec![PauliTerm::z(n - 1)], vec![PauliTerm::x(0)]])
            .unwrap();
        assert_near("spectral_dm empty I", exp[0], 1.0, true);
        assert_near("spectral_dm empty Z", exp[1], 1.0, true);
        assert_near("spectral_dm empty X", exp[2], 0.0, true);
        assert_near(
            "spectral_dm constant",
            state.observable_expectation(&constant).unwrap(),
            2.5,
            true,
        );
        assert_near(
            "spectral_dm empty obs",
            state.observable_expectation(&nothing).unwrap(),
            0.0,
            true,
        );
        let dm = state.export_density_matrix().unwrap();
        assert!(dm.iter().all(|c| c.re.is_finite() && c.im.is_finite()));
        assert_near("spectral_dm empty dm[0]", dm[0].re, 1.0, true);
    }

    // Zero, unit, and tiny noise rates on unmeasured flip circuit.
    let mut flip = Circuit::new(2, 0);
    flip.add_gate(Gate::X, &[0]);
    flip.add_gate(Gate::Z, &[1]);
    flip.add_gate(Gate::T, &[0]);
    flip.add_gate(Gate::Cx, &[0, 1]);

    for (expected_p11, channel) in [
        (1.0, pauli_x(0.0)),
        (1.0, NoiseChannel::Depolarizing { p: 0.0 }),
        (1.0, NoiseChannel::AmplitudeDamping { gamma: 0.0 }),
        (0.0, pauli_x(1.0)),
        (0.0, NoiseChannel::AmplitudeDamping { gamma: 1.0 }),
    ]
    .into_iter()
    .chain(tiny_channels().into_iter().map(|ch| (1.0, ch)))
    {
        let noise = on_every_gate(&flip, channel.clone());
        let mut state = SpectralDmState::new(
            2,
            SpectralDmOptions {
                max_rank: 16,
                eigen_cutoff: 0.0,
                fuse_unitary_runs: true,
            },
        )
        .unwrap();
        state.evolve(&flip, Some(&noise)).unwrap();
        let probs = state.probabilities().unwrap();
        assert!(probs.iter().all(|p| p.is_finite()), "{channel:?}");
        assert_near(
            &format!("spectral_dm {channel:?}"),
            probs[0b11],
            expected_p11,
            true,
        );
    }

    // Measurement and classical conditioning must decline cleanly.
    let mut measured = Circuit::new(1, 1);
    measured.add_gate(Gate::H, &[0]);
    measured.add_measure(0, 0);
    let mut state = SpectralDmState::new(1, SpectralDmOptions::default()).unwrap();
    assert!(state.evolve(&measured, None).is_err());

    let mut cond = Circuit::new(1, 1);
    cond.instructions.push(Instruction::Conditional {
        condition: ClassicalCondition::BitIsOne(0),
        gate: Gate::X,
        targets: SmallVec::from_slice(&[0]),
    });
    let mut state = SpectralDmState::new(1, SpectralDmOptions::default()).unwrap();
    assert!(state.evolve(&cond, None).is_err());
}

#[test]
fn ptm_density_matrix_degenerate_inputs_at_route_floor() {
    let n = 8;
    let constant = PauliObservable::from_terms([(2.5, Vec::new())]).unwrap();
    let nothing = PauliObservable::from_terms(Vec::<(f64, Vec<PauliTerm>)>::new()).unwrap();

    let mut noop = Circuit::new(n, 0);
    noop.add_gate(Gate::Id, &[0]);
    noop.add_gate(Gate::Ry(0.0), &[1]);
    noop.add_gate(Gate::Rzz(0.0), &[2, 3]);

    for (tag, circuit) in [("empty_8q", empty(n)), ("noop_8q", noop)] {
        let zero_noise = NoiseModel::uniform_depolarizing(&circuit, 0.0);
        let run = simulate(&circuit)
            .backend(BackendKind::DensityMatrix)
            .noise(&zero_noise)
            .seed(SEED)
            .run()
            .unwrap();
        let probs = run.probabilities.unwrap().to_vec();
        assert!(probs.iter().all(|p| p.is_finite()), "{tag}");
        assert_near(tag, probs[0], 1.0, true);

        let marginals = simulate(&circuit)
            .backend(BackendKind::DensityMatrix)
            .noise(&zero_noise)
            .seed(SEED)
            .marginals()
            .unwrap();
        for &(p0, _) in &marginals.marginals {
            assert_near(tag, p0, 1.0, true);
        }

        assert!(
            simulate(&circuit)
                .backend(BackendKind::DensityMatrix)
                .noise(&zero_noise)
                .seed(SEED)
                .expectation_values(&[])
                .unwrap()
                .is_empty()
        );
        let exp = simulate(&circuit)
            .backend(BackendKind::DensityMatrix)
            .noise(&zero_noise)
            .seed(SEED)
            .expectation_values(&[Vec::new(), vec![PauliTerm::z(0)], vec![PauliTerm::x(7)]])
            .unwrap();
        assert_near(tag, exp[0], 1.0, true);
        assert_near(tag, exp[1], 1.0, true);
        assert_near(tag, exp[2], 0.0, true);

        let c_res = simulate(&circuit)
            .backend(BackendKind::DensityMatrix)
            .noise(&zero_noise)
            .seed(SEED)
            .observable_variance(&constant)
            .unwrap();
        assert_near(tag, c_res.mean, 2.5, true);
        assert_near(tag, c_res.variance, 0.0, true);

        let n_res = simulate(&circuit)
            .backend(BackendKind::DensityMatrix)
            .noise(&zero_noise)
            .seed(SEED)
            .observable_expectation(&nothing)
            .unwrap();
        assert_near(tag, n_res.mean, 0.0, true);

        let zero_shots = simulate(&circuit)
            .backend(BackendKind::DensityMatrix)
            .noise(&zero_noise)
            .seed(SEED)
            .shots(0)
            .unwrap();
        assert!(zero_shots.shots.is_empty(), "{tag}");
    }

    // Zero, unit, and tiny noise rates on an 8-qubit flip circuit at the PTM floor.
    let mut flip8 = Circuit::new(n, 2);
    flip8.add_gate(Gate::X, &[0]);
    flip8.add_gate(Gate::Z, &[1]);
    flip8.add_gate(Gate::T, &[0]);
    flip8.add_gate(Gate::Cx, &[0, 1]);
    flip8.add_measure(0, 0);
    flip8.add_measure(1, 1);

    for (expected_p11, channel) in [
        (1.0, pauli_x(0.0)),
        (1.0, NoiseChannel::Depolarizing { p: 0.0 }),
        (1.0, NoiseChannel::AmplitudeDamping { gamma: 0.0 }),
        (0.0, pauli_x(1.0)),
        (0.0, NoiseChannel::AmplitudeDamping { gamma: 1.0 }),
    ]
    .into_iter()
    .chain(tiny_channels().into_iter().map(|ch| (1.0, ch)))
    {
        let noise = on_every_gate(&flip8, channel.clone());
        let shots = simulate(&flip8)
            .backend(BackendKind::DensityMatrix)
            .noise(&noise)
            .seed(SEED)
            .shots(64)
            .unwrap();
        let hits = shots.shots.iter().filter(|s| s[0] && s[1]).count() as f64 / 64.0;
        assert_eq!(hits, expected_p11, "ptm 8q {channel:?}: P(11)");
    }

    // Mid-circuit measurement + conditional must decline cleanly on noisy DensityMatrix / PTM.
    let mut mid = Circuit::new(n, 1);
    mid.add_gate(Gate::H, &[0]);
    mid.add_measure(0, 0);
    mid.instructions.push(Instruction::Conditional {
        condition: ClassicalCondition::BitIsOne(0),
        gate: Gate::X,
        targets: SmallVec::from_slice(&[1]),
    });
    let noise = NoiseModel::uniform_depolarizing(&mid, 0.01);
    let err = simulate(&mid)
        .backend(BackendKind::DensityMatrix)
        .noise(&noise)
        .seed(SEED)
        .run()
        .unwrap_err();
    assert!(
        matches!(err, PrismError::IncompatibleBackend { .. }),
        "expected IncompatibleBackend on PTM mid-circuit conditional, got {err:?}"
    );
}

#[test]
fn subspace_degenerate_inputs_answer_or_decline_cleanly() {
    let n = 6;
    let limits = Limits::new().max_statevector_qubits(4);
    let constant = PauliObservable::from_terms([(2.5, Vec::new())]).unwrap();
    let nothing = PauliObservable::from_terms(Vec::<(f64, Vec<PauliTerm>)>::new()).unwrap();

    // U(1) conserving zero angle no-op starting from |100100>.
    let mut noop = Circuit::new(n, 0);
    noop.add_gate(Gate::X, &[0]);
    noop.add_gate(Gate::X, &[3]);
    noop.add_gate(Gate::Id, &[1]);
    noop.add_gate(Gate::Rz(0.0), &[0]);
    noop.add_gate(Gate::Rzz(0.0), &[0, 1]);
    noop.add_pauli_rotation(0.0, &[PauliTerm::x(0), PauliTerm::x(1)]);
    noop.add_pauli_rotation(0.0, &[PauliTerm::y(0), PauliTerm::y(1)]);

    assert!(
        simulate(&noop)
            .limits(limits)
            .require_exact()
            .seed(SEED)
            .expectation_values(&[])
            .unwrap()
            .is_empty()
    );
    let exp = simulate(&noop)
        .limits(limits)
        .require_exact()
        .seed(SEED)
        .expectation_values(&[
            Vec::new(),
            vec![PauliTerm::z(0)],
            vec![PauliTerm::z(1)],
            vec![PauliTerm::x(0)],
        ])
        .unwrap();
    assert_near("subspace noop I", exp[0], 1.0, true);
    assert_near("subspace noop Z0", exp[1], -1.0, true);
    assert_near("subspace noop Z1", exp[2], 1.0, true);
    assert_near("subspace noop X0", exp[3], 0.0, true);

    let marg = simulate(&noop)
        .limits(limits)
        .require_exact()
        .seed(SEED)
        .marginals()
        .unwrap();
    assert_near("subspace noop marg[0]", marg.marginals[0].1, 1.0, true);
    assert_near("subspace noop marg[1]", marg.marginals[1].0, 1.0, true);
    assert_near("subspace noop marg[3]", marg.marginals[3].1, 1.0, true);

    let c_var = simulate(&noop)
        .limits(limits)
        .require_exact()
        .seed(SEED)
        .observable_variance(&constant)
        .unwrap();
    assert_near("subspace constant mean", c_var.mean, 2.5, true);
    assert_near("subspace constant var", c_var.variance, 0.0, true);
    let empty_obs = simulate(&noop)
        .limits(limits)
        .require_exact()
        .seed(SEED)
        .observable_expectation(&nothing)
        .unwrap();
    assert_near("subspace empty obs", empty_obs.mean, 0.0, true);

    // Zero shots, unmeasured shots, terminal shots, and repeated measurements.
    assert!(
        simulate(&noop)
            .limits(limits)
            .require_exact()
            .seed(SEED)
            .shots(0)
            .unwrap()
            .shots
            .is_empty()
    );
    assert!(
        simulate(&noop)
            .limits(limits)
            .require_exact()
            .seed(SEED)
            .sample_counts(0)
            .unwrap()
            .counts
            .is_empty()
    );
    let unmeasured = simulate(&noop)
        .limits(limits)
        .require_exact()
        .seed(SEED)
        .shots(16)
        .unwrap();
    assert_eq!(unmeasured.shots.len(), 16);
    assert!(unmeasured.shots.iter().all(Vec::is_empty));

    let mut measured = Circuit::new(n, n);
    measured.instructions = noop.instructions.clone();
    for q in 0..n {
        measured.add_measure(q, q);
    }
    let shots = simulate(&measured)
        .limits(limits)
        .require_exact()
        .seed(SEED)
        .shots(16)
        .unwrap();
    assert_eq!(shots.shots.len(), 16);
    for shot in &shots.shots {
        assert_eq!(shot, &[true, false, false, true, false, false]);
    }

    let mut repeated = Circuit::new(n, 3);
    repeated.add_gate(Gate::X, &[0]);
    repeated.add_gate(Gate::X, &[3]);
    repeated.add_pauli_rotation(0.4, &[PauliTerm::x(0), PauliTerm::x(1)]);
    repeated.add_pauli_rotation(0.4, &[PauliTerm::y(0), PauliTerm::y(1)]);
    for bit in 0..3 {
        repeated.add_measure(0, bit);
    }
    if let Some(shots) = answered(
        simulate(&repeated)
            .limits(limits)
            .require_exact()
            .seed(SEED)
            .shots(32),
    ) {
        for shot in &shots.shots {
            assert!(shot[0] == shot[1] && shot[1] == shot[2], "{shot:?}");
        }
    }
}

fn non_static_program(circuit: &Circuit) -> DynamicProgram {
    let mut builder = DynamicProgramBuilder::new(circuit.num_qubits, circuit.num_classical_bits);
    builder.begin_if(ClassicalExpr::Const(ClassicalValue::Bool(true)));
    builder.append(circuit);
    builder.end().unwrap();
    let program = builder.build().unwrap();
    debug_assert!(program.static_circuit().is_none());
    program
}

#[test]
fn hyper_tableau_degenerate_inputs_match_stabilizer() {
    // 1. Empty 1q and 3q unmeasured circuits.
    for n in [1usize, 3] {
        let program = non_static_program(&empty(n));
        for num_shots in [0usize, 15, 16, 65] {
            let res = simulate_program(&program)
                .backend(BackendKind::Stabilizer)
                .seed(SEED)
                .shots(num_shots)
                .unwrap();
            assert_eq!(res.shots.len(), num_shots);
            assert!(res.shots.iter().all(Vec::is_empty));
        }
    }

    // 2. Single-qubit X + Id no-op measured deterministically.
    let mut single_x = Circuit::new(1, 1);
    single_x.add_gate(Gate::Id, &[0]);
    single_x.add_gate(Gate::X, &[0]);
    single_x.add_measure(0, 0);
    let single_x_prog = non_static_program(&single_x);
    for num_shots in [0usize, 16, 65] {
        let res = simulate_program(&single_x_prog)
            .backend(BackendKind::Stabilizer)
            .seed(SEED)
            .shots(num_shots)
            .unwrap();
        assert_eq!(res.shots.len(), num_shots);
        assert!(res.shots.iter().all(|s| s == &[true]));
    }

    // 3. Repeated measurement of one entangled qubit across shot boundaries.
    let mut repeated = Circuit::new(2, 3);
    repeated.add_gate(Gate::H, &[0]);
    repeated.add_gate(Gate::Cx, &[0, 1]);
    for bit in 0..3 {
        repeated.add_measure(0, bit);
    }
    let repeated_prog = non_static_program(&repeated);
    for num_shots in [0usize, 15, 16, 64, 65] {
        let res = simulate_program(&repeated_prog)
            .backend(BackendKind::Stabilizer)
            .seed(SEED)
            .shots(num_shots)
            .unwrap();
        assert_eq!(res.shots.len(), num_shots);
        for shot in &res.shots {
            assert!(shot[0] == shot[1] && shot[1] == shot[2], "{shot:?}");
        }
        if num_shots >= 16 {
            let mut expected = Vec::with_capacity(num_shots);
            for shot in 0..num_shots {
                let mut stab = StabilizerBackend::new(common::mix_seed(SEED, shot));
                sim::run_on(&mut stab, &repeated).unwrap();
                expected.push(stab.classical_results().to_vec());
            }
            assert_eq!(res.shots, expected, "repeated shots={num_shots}");
        }
    }

    // 4. Guarded region no-op on static circuit PerShot route.
    let mut guarded_noop = Circuit::new(2, 2);
    guarded_noop.add_measure(0, 0);
    guarded_noop.instructions.push(
        guarded(
            ClassicalCondition::BitIsOne(0),
            vec![Instruction::Gate {
                gate: Gate::Id,
                targets: SmallVec::from_slice(&[1]),
            }],
        )
        .unwrap(),
    );
    guarded_noop.add_measure(1, 1);
    for num_shots in [0usize, 16, 65] {
        let res = simulate(&guarded_noop)
            .backend(BackendKind::Stabilizer)
            .seed(SEED)
            .shots(num_shots)
            .unwrap();
        assert_eq!(res.shots.len(), num_shots);
        assert!(res.shots.iter().all(|s| s == &[false, false]));
    }
}
