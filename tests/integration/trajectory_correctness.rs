//! Trajectory sampling of the noise channels through the public shot routes:
//! analytic single-qubit rates, agreement with the density matrix and the
//! compiled sampler, and the seed contract across backends.

use prism_q::circuit::SmallVec;
use prism_q::*;

fn run_shots_with(
    kind: BackendKind,
    circuit: &Circuit,
    num_shots: usize,
    seed: u64,
) -> Result<ShotsResult> {
    simulate(circuit).backend(kind).seed(seed).shots(num_shots)
}

fn run_shots_with_noise(
    kind: BackendKind,
    circuit: &Circuit,
    noise: &NoiseModel,
    num_shots: usize,
    seed: u64,
) -> Result<ShotsResult> {
    simulate(circuit)
        .backend(kind)
        .noise(noise)
        .seed(seed)
        .shots(num_shots)
}

#[test]
fn depolarizing_trajectory_cross_check_with_compiled() {
    let n = 6;
    let mut circuit = Circuit::new(n, n);
    circuit.add_gate(Gate::H, &[0]);
    for i in 0..n - 1 {
        circuit.add_gate(Gate::Cx, &[i, i + 1]);
    }
    for i in 0..n {
        circuit.add_measure(i, i);
    }

    let noise = NoiseModel::uniform_depolarizing(&circuit, 0.01);
    let num_shots = 2000;

    let compiled =
        run_shots_with_noise(BackendKind::Stabilizer, &circuit, &noise, num_shots, 42).unwrap();
    let trajectory =
        run_shots_with_noise(BackendKind::Statevector, &circuit, &noise, num_shots, 42).unwrap();

    let all_zero: Vec<bool> = vec![false; n];
    let all_one: Vec<bool> = vec![true; n];

    let c_00 = compiled.shots.iter().filter(|s| **s == all_zero).count();
    let c_11 = compiled.shots.iter().filter(|s| **s == all_one).count();
    let t_00 = trajectory.shots.iter().filter(|s| **s == all_zero).count();
    let t_11 = trajectory.shots.iter().filter(|s| **s == all_one).count();

    assert!(c_00 > 500, "compiled: too few |0...0⟩: {c_00}");
    assert!(c_11 > 500, "compiled: too few |1...1⟩: {c_11}");
    assert!(t_00 > 500, "trajectory: too few |0...0⟩: {t_00}");
    assert!(t_11 > 500, "trajectory: too few |1...1⟩: {t_11}");

    let c_other = num_shots - c_00 - c_11;
    let t_other = num_shots - t_00 - t_11;
    assert!(c_other > 0, "compiled should produce noise errors");
    assert!(t_other > 0, "trajectory should produce noise errors");
}

#[test]
fn amplitude_damping_analytic_single_qubit() {
    let gamma = 0.8;
    let mut circuit = Circuit::new(1, 1);
    circuit.add_gate(Gate::X, &[0]);
    circuit.add_measure(0, 0);

    let noise = NoiseModel::with_amplitude_damping(&circuit, gamma);
    let result =
        run_shots_with_noise(BackendKind::Statevector, &circuit, &noise, 5000, 42).unwrap();

    let num_zero = result.shots.iter().filter(|s| !s[0]).count();
    let p_zero = num_zero as f64 / 5000.0;
    assert!(
        (p_zero - gamma).abs() < 0.05,
        "P(0) should be ~gamma={gamma}, got {p_zero}"
    );
}

// Each damping event reads the target's reduced density matrix, which the
// tensor network answers by contracting against its conjugate with the other
// qubit traced out.
#[test]
fn tensor_network_amplitude_damping_analytic() {
    let gamma = 0.8;
    let mut circuit = Circuit::new(2, 2);
    circuit.add_gate(Gate::X, &[0]);
    circuit.add_gate(Gate::X, &[1]);
    circuit.add_measure(0, 0);
    circuit.add_measure(1, 1);

    let noise = NoiseModel::with_amplitude_damping(&circuit, gamma);
    let result =
        run_shots_with_noise(BackendKind::TensorNetwork, &circuit, &noise, 5000, 42).unwrap();

    for q in 0..2 {
        let p_zero = result.shots.iter().filter(|s| !s[q]).count() as f64 / 5000.0;
        assert!(
            (p_zero - gamma).abs() < 0.05,
            "q{q}: P(0) should be ~gamma={gamma}, got {p_zero}"
        );
    }
}

#[test]
fn amplitude_damping_ground_state_unchanged() {
    let mut circuit = Circuit::new(1, 1);
    circuit.add_measure(0, 0);

    let noise = NoiseModel::with_amplitude_damping(&circuit, 0.9);
    let result =
        run_shots_with_noise(BackendKind::Statevector, &circuit, &noise, 1000, 42).unwrap();

    let num_one = result.shots.iter().filter(|s| s[0]).count();
    assert_eq!(num_one, 0, "AD on |0⟩ should never produce |1⟩");
}

#[test]
fn phase_damping_no_population_change() {
    let mut circuit = Circuit::new(1, 1);
    circuit.add_gate(Gate::X, &[0]);
    circuit.add_measure(0, 0);

    let mut noise = NoiseModel::uniform_depolarizing(&circuit, 0.0);
    for events in &mut noise.after_gate {
        *events = events
            .iter()
            .map(|e| NoiseEvent {
                channel: NoiseChannel::PhaseDamping { gamma: 0.95 },
                qubits: e.qubits.clone(),
            })
            .collect();
    }

    let result =
        run_shots_with_noise(BackendKind::Statevector, &circuit, &noise, 1000, 42).unwrap();

    let num_one = result.shots.iter().filter(|s| s[0]).count();
    assert_eq!(num_one, 1000, "PD should not flip |1⟩ to |0⟩");
}

#[test]
fn readout_error_through_public_api() {
    let mut circuit = Circuit::new(1, 1);
    circuit.add_measure(0, 0);

    let mut noise = NoiseModel::uniform_depolarizing(&circuit, 0.0);
    noise.with_readout_error(0.2, 0.0);

    let result =
        run_shots_with_noise(BackendKind::Statevector, &circuit, &noise, 5000, 42).unwrap();

    let num_one = result.shots.iter().filter(|s| s[0]).count();
    let p_one = num_one as f64 / 5000.0;
    assert!(
        (p_one - 0.2).abs() < 0.05,
        "readout p01=0.2 should flip ~20% of |0⟩, got {p_one}"
    );
}

// A bit no measurement writes holds no outcome, so readout error cannot reach
// it: bits 1 and 2 stay at their unwritten zero while bit 0 flips every shot.
#[test]
fn readout_error_skips_unmeasured_bits() {
    let mut circuit = Circuit::new(1, 3);
    circuit.add_measure(0, 0);

    let mut noise = NoiseModel::uniform_depolarizing(&circuit, 0.0);
    noise.with_readout_error(1.0, 0.0);

    let result = run_shots_with_noise(BackendKind::Statevector, &circuit, &noise, 500, 42).unwrap();
    for shot in &result.shots {
        assert_eq!(shot, &vec![true, false, false]);
    }
}

#[test]
fn two_qubit_depolarizing_through_public_api() {
    let mut circuit = Circuit::new(2, 2);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    circuit.add_measure(0, 0);
    circuit.add_measure(1, 1);

    let mut noise = NoiseModel::uniform_depolarizing(&circuit, 0.0);
    noise.after_gate[1] = vec![NoiseEvent {
        channel: NoiseChannel::TwoQubitDepolarizing { p: 0.3 },
        qubits: SmallVec::from_slice(&[0, 1]),
    }];

    let result =
        run_shots_with_noise(BackendKind::Statevector, &circuit, &noise, 2000, 42).unwrap();

    let bell_00 = result.shots.iter().filter(|s| !s[0] && !s[1]).count();
    let bell_11 = result.shots.iter().filter(|s| s[0] && s[1]).count();
    let other = 2000 - bell_00 - bell_11;

    assert!(
        other > 100,
        "2q depolarizing p=0.3 should produce non-Bell outcomes, got {other} errors"
    );
}

#[test]
fn zero_noise_deterministic_across_backends() {
    let n = 4;
    let mut circuit = Circuit::new(n, n);
    circuit.add_gate(Gate::H, &[0]);
    for i in 0..n - 1 {
        circuit.add_gate(Gate::Cx, &[i, i + 1]);
    }
    for i in 0..n {
        circuit.add_measure(i, i);
    }

    let noise = NoiseModel::uniform_depolarizing(&circuit, 0.0);

    let r1 = run_shots_with_noise(BackendKind::Statevector, &circuit, &noise, 100, 42).unwrap();
    let r2 = run_shots_with_noise(BackendKind::Statevector, &circuit, &noise, 100, 42).unwrap();

    assert_eq!(r1.shots, r2.shots, "same seed must produce same results");

    for shot in &r1.shots {
        let all_same = shot.iter().all(|&b| b == shot[0]);
        assert!(
            all_same,
            "zero noise GHZ must be all-0 or all-1: {:?}",
            shot
        );
    }
}

#[test]
fn thermal_relaxation_preserves_superposition_statistics() {
    // With a very short gate_time (p_reset ≈ 0, p_dephase ≈ 0), thermal
    // relaxation is nearly identity and the measurement distribution stays
    // ~50/50. Guards against the old X-then-project bug which would
    // incorrectly collapse |+⟩.
    let mut circuit = Circuit::new(1, 1);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_measure(0, 0);

    let mut noise = NoiseModel::uniform_depolarizing(&circuit, 0.0);
    noise.after_gate[0] = vec![NoiseEvent {
        channel: NoiseChannel::ThermalRelaxation {
            t1: 1.0,
            t2: 1.0,
            gate_time: 1e-6,
            excited_population: 0.0,
        },
        qubits: SmallVec::from_slice(&[0]),
    }];

    let result =
        run_shots_with_noise(BackendKind::Statevector, &circuit, &noise, 2000, 42).unwrap();
    let num_one = result.shots.iter().filter(|s| s[0]).count();
    let p_one = num_one as f64 / 2000.0;
    assert!(
        (p_one - 0.5).abs() < 0.05,
        "|+⟩ with near-zero thermal relaxation should measure ~50/50, got {p_one}"
    );
}

// A Ramsey sequence reads the coherence decay that the population tests above
// are blind to. `H; TR(1, 1, 1); H` leaves `P(1) = (1 - exp(-1)) / 2`, so a
// dephasing rate off by a factor of two is visible where `<Z>` alone is not.
#[test]
fn thermal_relaxation_ramsey_matches_exact_t2() {
    let mut circuit = Circuit::new(1, 1);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_measure(0, 0);

    let mut noise = NoiseModel::uniform_depolarizing(&circuit, 0.0);
    noise.after_gate[0] = vec![NoiseEvent {
        channel: NoiseChannel::ThermalRelaxation {
            t1: 1.0,
            t2: 1.0,
            gate_time: 1.0,
            excited_population: 0.0,
        },
        qubits: SmallVec::from_slice(&[0]),
    }];

    let num_shots = 20_000;
    let result =
        run_shots_with_noise(BackendKind::Statevector, &circuit, &noise, num_shots, 42).unwrap();
    let p_one = result.shots.iter().filter(|s| s[0]).count() as f64 / num_shots as f64;

    let exact = (1.0 - (-1.0f64).exp()) / 2.0;
    let sigma = (exact * (1.0 - exact) / num_shots as f64).sqrt();
    assert!(
        (p_one - exact).abs() <= 5.0 * sigma,
        "ramsey P(1) = {p_one}, exact {exact} (5 sigma = {})",
        5.0 * sigma
    );
}

// At `t2 = 2*t1` the channel is pure amplitude damping, the boundary of the
// domain `validate` admits and the case a reset-plus-Z mixture reaches only
// through a negative dephasing probability.
#[test]
fn thermal_relaxation_amplitude_damping_limit_matches_density_matrix() {
    let channel = NoiseChannel::ThermalRelaxation {
        t1: 1.0,
        t2: 2.0,
        gate_time: 0.5,
        excited_population: 0.0,
    };

    let mut unitary = Circuit::new(1, 0);
    unitary.add_gate(Gate::H, &[0]);
    unitary.add_gate(Gate::H, &[0]);
    let mut unitary_noise = NoiseModel::uniform_depolarizing(&unitary, 0.0);
    unitary_noise.after_gate[0] = vec![NoiseEvent {
        channel: channel.clone(),
        qubits: SmallVec::from_slice(&[0]),
    }];
    let exact_z = density_matrix_expectation_values(
        &unitary,
        &[vec![PauliTerm::z(0)]],
        Some(&unitary_noise),
        42,
    )
    .unwrap()[0];

    let mut circuit = Circuit::new(1, 1);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_measure(0, 0);
    let mut noise = NoiseModel::uniform_depolarizing(&circuit, 0.0);
    noise.after_gate[0] = vec![NoiseEvent {
        channel,
        qubits: SmallVec::from_slice(&[0]),
    }];

    let num_shots = 20_000;
    let result =
        run_shots_with_noise(BackendKind::Statevector, &circuit, &noise, num_shots, 42).unwrap();
    let p_one = result.shots.iter().filter(|s| s[0]).count() as f64 / num_shots as f64;

    let exact = (1.0 - exact_z) / 2.0;
    let sigma = (exact * (1.0 - exact) / num_shots as f64).sqrt();
    assert!(
        (p_one - exact).abs() <= 5.0 * sigma,
        "t2 = 2*t1 P(1) = {p_one}, density matrix {exact} (5 sigma = {})",
        5.0 * sigma
    );
}

#[test]
fn thermal_relaxation_strong_reset_to_ground() {
    let mut circuit = Circuit::new(1, 1);
    circuit.add_gate(Gate::X, &[0]);
    circuit.add_measure(0, 0);

    let mut noise = NoiseModel::uniform_depolarizing(&circuit, 0.0);
    noise.after_gate[0] = vec![NoiseEvent {
        channel: NoiseChannel::ThermalRelaxation {
            t1: 1.0,
            t2: 1.0,
            gate_time: 2.3,
            excited_population: 0.0,
        },
        qubits: SmallVec::from_slice(&[0]),
    }];

    let result =
        run_shots_with_noise(BackendKind::Statevector, &circuit, &noise, 2000, 42).unwrap();
    let num_zero = result.shots.iter().filter(|s| !s[0]).count();
    let p_zero = num_zero as f64 / 2000.0;
    // p_reset = 1 - exp(-2.3) ≈ 0.9
    assert!(
        p_zero > 0.80,
        "strong thermal relaxation on |1⟩ should decay to |0⟩ ~90%, got {p_zero}"
    );
}

#[test]
fn reset_after_superposition() {
    let mut circuit = Circuit::new(1, 1);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_reset(0);
    circuit.add_measure(0, 0);

    let noise = NoiseModel::uniform_depolarizing(&circuit, 0.0);
    let result = run_shots_with_noise(BackendKind::Statevector, &circuit, &noise, 200, 42).unwrap();
    let num_one = result.shots.iter().filter(|s| s[0]).count();
    assert_eq!(num_one, 0, "reset after H should always measure 0");
}

#[test]
fn reset_from_excited_state_stabilizer() {
    let mut circuit = Circuit::new(1, 1);
    circuit.add_gate(Gate::X, &[0]);
    circuit.add_reset(0);
    circuit.add_measure(0, 0);

    let result = run_shots_with(BackendKind::Stabilizer, &circuit, 100, 42).unwrap();
    let num_one = result.shots.iter().filter(|s| s[0]).count();
    assert_eq!(num_one, 0, "reset must clear |1⟩ to |0⟩");
}

#[test]
fn stabilizer_rejects_amplitude_damping() {
    let mut circuit = Circuit::new(1, 1);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_measure(0, 0);

    let noise = NoiseModel::with_amplitude_damping(&circuit, 0.5);
    let err = run_shots_with_noise(BackendKind::Stabilizer, &circuit, &noise, 10, 42);
    assert!(
        err.is_err(),
        "stabilizer backend must reject non-Pauli noise, got {err:?}"
    );
}

#[test]
fn openqasm_reset_statement_parses() {
    let qasm = "\
        OPENQASM 3.0;\n\
        qubit[2] q;\n\
        bit[2] c;\n\
        x q[0];\n\
        reset q[0];\n\
        c[0] = measure q[0];\n\
        c[1] = measure q[1];\n\
    ";
    let circuit = prism_q::circuit::openqasm::parse(qasm).expect("reset should parse");
    assert!(circuit.has_resets(), "circuit should contain a reset");

    let result = run_shots_with(BackendKind::Statevector, &circuit, 50, 42).unwrap();
    for shot in &result.shots {
        assert!(
            !shot[0],
            "reset of q[0] should always measure 0, got {:?}",
            shot
        );
    }
}

#[test]
fn openqasm_reset_broadcast_parses() {
    let qasm = "\
        OPENQASM 3.0;\n\
        qubit[3] q;\n\
        bit[3] c;\n\
        x q[0];\n\
        x q[1];\n\
        x q[2];\n\
        reset q;\n\
        c[0] = measure q[0];\n\
        c[1] = measure q[1];\n\
        c[2] = measure q[2];\n\
    ";
    let circuit = prism_q::circuit::openqasm::parse(qasm).expect("broadcast reset should parse");
    let result = run_shots_with(BackendKind::Statevector, &circuit, 50, 42).unwrap();
    for shot in &result.shots {
        assert!(
            !shot[0] && !shot[1] && !shot[2],
            "broadcast reset should zero all qubits, got {:?}",
            shot
        );
    }
}

#[test]
fn custom_kraus_bit_flip_channel() {
    use num_complex::Complex64;

    let gamma: f64 = 0.4;
    let sg = gamma.sqrt();
    let s0 = (1.0 - gamma).sqrt();
    let zero = Complex64::new(0.0, 0.0);

    let k0 = [
        [Complex64::new(s0, 0.0), zero],
        [zero, Complex64::new(s0, 0.0)],
    ];
    let k1 = [
        [zero, Complex64::new(sg, 0.0)],
        [Complex64::new(sg, 0.0), zero],
    ];

    let mut circuit = Circuit::new(1, 1);
    circuit.add_gate(Gate::Id, &[0]);
    circuit.add_measure(0, 0);

    let mut noise = NoiseModel::uniform_depolarizing(&circuit, 0.0);
    noise.after_gate[0] = vec![NoiseEvent {
        channel: NoiseChannel::Custom {
            kraus: vec![k0, k1],
        },
        qubits: SmallVec::from_slice(&[0]),
    }];

    let result =
        run_shots_with_noise(BackendKind::Statevector, &circuit, &noise, 5000, 42).unwrap();

    let num_one = result.shots.iter().filter(|s| s[0]).count();
    let p_one = num_one as f64 / 5000.0;
    assert!(
        (p_one - gamma).abs() < 0.05,
        "custom bit-flip kraus gamma={gamma} should flip ~40%, got {p_one}"
    );
}

#[test]
fn custom_kraus_dense_channel_uses_coherence() {
    use num_complex::Complex64;

    let inv_sqrt2 = 1.0 / 2.0_f64.sqrt();
    let zero = Complex64::new(0.0, 0.0);
    let plus = Complex64::new(inv_sqrt2, 0.0);
    let minus = Complex64::new(-inv_sqrt2, 0.0);

    let k0 = [[plus, plus], [zero, zero]];
    let k1 = [[zero, zero], [plus, minus]];

    let mut circuit = Circuit::new(1, 1);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_measure(0, 0);

    let mut noise = NoiseModel::uniform_depolarizing(&circuit, 0.0);
    noise.after_gate[0] = vec![NoiseEvent {
        channel: NoiseChannel::Custom {
            kraus: vec![k0, k1],
        },
        qubits: SmallVec::from_slice(&[0]),
    }];

    let backends = vec![
        BackendKind::Statevector,
        BackendKind::Sparse,
        BackendKind::Mps { max_bond_dim: 64 },
        BackendKind::ProductState,
        BackendKind::Factored,
    ];

    for backend in backends {
        let result = run_shots_with_noise(backend.clone(), &circuit, &noise, 200, 42).unwrap();

        let num_one = result.shots.iter().filter(|s| s[0]).count();
        assert_eq!(
            num_one, 0,
            "dense custom Kraus should project |+> through the K0 branch deterministically on {backend:?}"
        );
    }
}

// `H|0>` damped at `gamma` has exact `P(1) = (1 - gamma) / 2`. With the noise
// sampler and the backend sharing a ChaCha stream, the jump fired on exactly the
// shots that would have measured `|0>` anyway and this read 0.384 against 0.425,
// 37 standard errors out. The tight bound is what holds the two streams apart.
#[test]
fn noise_and_measurement_draws_are_independent() {
    let gamma = 0.15;
    let num_shots = 100_000;
    let exact = (1.0 - gamma) / 2.0;

    let mut circuit = Circuit::new(1, 1);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_measure(0, 0);
    let noise = NoiseModel::with_amplitude_damping(&circuit, gamma);

    for kind in [BackendKind::Statevector, BackendKind::Factored] {
        let result = run_shots_with_noise(kind.clone(), &circuit, &noise, num_shots, 42).unwrap();
        let ones = result.shots.iter().filter(|shot| shot[0]).count();
        let p_one = ones as f64 / num_shots as f64;
        let sigma = (exact * (1.0 - exact) / num_shots as f64).sqrt();

        assert!(
            (p_one - exact).abs() <= 5.0 * sigma,
            "{kind:?}: P(1) = {p_one}, exact = {exact}, off by {} standard errors",
            (p_one - exact).abs() / sigma
        );
    }
}

/// Two independent two-qubit blocks with no gate bridging them, so the factored
/// backend holds a product of sub-states rather than one dense block.
fn damped_two_block_circuit(num_classical: usize) -> Circuit {
    let mut circuit = Circuit::new(4, num_classical);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    circuit.add_gate(Gate::H, &[2]);
    circuit.add_gate(Gate::Cx, &[2, 3]);
    circuit.add_gate(Gate::T, &[1]);
    circuit.add_gate(Gate::Ry(0.7), &[3]);
    circuit
}

// The non-Pauli trajectory path on the factored backend: the engine reads
// `qubit_probability`, samples a branch, and applies that branch's Kraus operator
// through `Backend::apply_1q_matrix`. The density matrix evolves the same channel
// exactly with no sampling, so it is the reference here, not a second opinion.
#[test]
fn factored_amplitude_damping_matches_density_matrix() {
    let gamma = 0.15;
    let num_shots = 8000;

    let unitary = damped_two_block_circuit(0);
    let mut measured = damped_two_block_circuit(4);
    for q in 0..4 {
        measured.add_measure(q, q);
    }

    // `with_amplitude_damping` attaches events only after gate instructions, so
    // the two models agree on every index the gates occupy.
    let reference_noise = NoiseModel::with_amplitude_damping(&unitary, gamma);
    let observables: Vec<Vec<PauliTerm>> = (0..4).map(|q| vec![PauliTerm::z(q)]).collect();
    let exact =
        density_matrix_expectation_values(&unitary, &observables, Some(&reference_noise), 42)
            .unwrap();

    let noise = NoiseModel::with_amplitude_damping(&measured, gamma);
    let result =
        run_shots_with_noise(BackendKind::Factored, &measured, &noise, num_shots, 42).unwrap();

    for q in 0..4 {
        let ones = result.shots.iter().filter(|shot| shot[q]).count();
        let p_one = ones as f64 / num_shots as f64;
        let measured_z = 1.0 - 2.0 * p_one;

        let p_exact = (1.0 - exact[q]) / 2.0;
        // Standard error of <Z> from `num_shots` Bernoulli draws, floored so a
        // near-deterministic qubit still admits the last few bits of rounding.
        let sigma = (2.0 * (p_exact * (1.0 - p_exact) / num_shots as f64).sqrt()).max(1e-9);

        assert!(
            (measured_z - exact[q]).abs() <= 5.0 * sigma,
            "factored trajectory <Z_{q}> = {measured_z}, density matrix = {}, \
             difference {} exceeds 5 sigma ({})",
            exact[q],
            (measured_z - exact[q]).abs(),
            5.0 * sigma
        );
    }
}

// The same channel through the density matrix and the statevector, so a
// disagreement above names the factored backend rather than the reference.
#[test]
fn statevector_amplitude_damping_matches_density_matrix() {
    let gamma = 0.15;
    let num_shots = 8000;

    let unitary = damped_two_block_circuit(0);
    let mut measured = damped_two_block_circuit(4);
    for q in 0..4 {
        measured.add_measure(q, q);
    }

    let reference_noise = NoiseModel::with_amplitude_damping(&unitary, gamma);
    let observables: Vec<Vec<PauliTerm>> = (0..4).map(|q| vec![PauliTerm::z(q)]).collect();
    let exact =
        density_matrix_expectation_values(&unitary, &observables, Some(&reference_noise), 42)
            .unwrap();

    let noise = NoiseModel::with_amplitude_damping(&measured, gamma);
    let result =
        run_shots_with_noise(BackendKind::Statevector, &measured, &noise, num_shots, 42).unwrap();

    for q in 0..4 {
        let ones = result.shots.iter().filter(|shot| shot[q]).count();
        let measured_z = 1.0 - 2.0 * (ones as f64 / num_shots as f64);
        let p_exact = (1.0 - exact[q]) / 2.0;
        let sigma = (2.0 * (p_exact * (1.0 - p_exact) / num_shots as f64).sqrt()).max(1e-9);

        assert!(
            (measured_z - exact[q]).abs() <= 5.0 * sigma,
            "statevector trajectory <Z_{q}> = {measured_z}, density matrix = {}",
            exact[q]
        );
    }
}

// A qubit driven by nothing but thermal relaxation walks to its configured
// steady state from either end, so starting from |0> and from |1> must meet.
#[test]
fn thermal_relaxation_settles_at_the_configured_excited_population() {
    let excited = 0.3;
    let steps = 60;

    let settle = |start_excited: bool| {
        let mut circuit = Circuit::new(1, 0);
        if start_excited {
            circuit.add_gate(Gate::X, &[0]);
        }
        for _ in 0..steps {
            circuit.add_gate(Gate::Id, &[0]);
        }
        let mut model = NoiseModel::uniform_depolarizing(&circuit, 0.0);
        for (index, instruction) in circuit.instructions.iter().enumerate() {
            if matches!(instruction, Instruction::Gate { gate: Gate::Id, .. }) {
                model.after_gate[index] = vec![NoiseEvent {
                    channel: NoiseChannel::ThermalRelaxation {
                        t1: 100.0,
                        t2: 80.0,
                        gate_time: 25.0,
                        excited_population: excited,
                    },
                    qubits: SmallVec::from_slice(&[0]),
                }];
            }
        }
        let z =
            density_matrix_expectation_values(&circuit, &[vec![PauliTerm::z(0)]], Some(&model), 42)
                .unwrap()[0];
        (1.0 - z) / 2.0
    };

    let from_ground = settle(false);
    let from_excited = settle(true);
    assert!(
        (from_ground - excited).abs() < 1e-6,
        "from |0> settled at {from_ground}, wanted {excited}"
    );
    assert!(
        (from_excited - excited).abs() < 1e-6,
        "from |1> settled at {from_excited}, wanted {excited}"
    );
}

// A zero excited population is the channel this had before it grew the field,
// so the Kraus set must come back byte for byte rather than merely close.
#[test]
fn a_cold_thermal_channel_keeps_its_old_steady_state() {
    let mut circuit = Circuit::new(1, 0);
    circuit.add_gate(Gate::X, &[0]);
    for _ in 0..40 {
        circuit.add_gate(Gate::Id, &[0]);
    }
    let mut model = NoiseModel::uniform_depolarizing(&circuit, 0.0);
    for (index, instruction) in circuit.instructions.iter().enumerate() {
        if matches!(instruction, Instruction::Gate { gate: Gate::Id, .. }) {
            model.after_gate[index] = vec![NoiseEvent {
                channel: NoiseChannel::ThermalRelaxation {
                    t1: 100.0,
                    t2: 80.0,
                    gate_time: 25.0,
                    excited_population: 0.0,
                },
                qubits: SmallVec::from_slice(&[0]),
            }];
        }
    }
    // Residual excited weight after n intervals is exp(-n * gate_time / t1),
    // so 40 steps at a quarter of t1 leaves about 4.5e-5.
    let z = density_matrix_expectation_values(&circuit, &[vec![PauliTerm::z(0)]], Some(&model), 42)
        .unwrap()[0];
    assert!(z > 0.9999, "cold qubit settled at <Z> = {z}");
}

// Trajectory sampling and the exact mixture must agree on a hot channel, which
// is the branch pair that carries no weight at zero temperature.
#[test]
fn hot_thermal_relaxation_trajectories_match_the_density_matrix() {
    let num_shots = 20000;

    let build = |measure: bool| {
        let mut circuit = Circuit::new(2, if measure { 2 } else { 0 });
        circuit.add_gate(Gate::H, &[0]);
        circuit.add_gate(Gate::Cx, &[0, 1]);
        for _ in 0..4 {
            circuit.add_gate(Gate::Id, &[0]);
            circuit.add_gate(Gate::Id, &[1]);
        }
        if measure {
            circuit.add_measure(0, 0);
            circuit.add_measure(1, 1);
        }
        circuit
    };
    let thermal_model = |circuit: &Circuit| {
        let mut model = NoiseModel::uniform_depolarizing(circuit, 0.0);
        for (index, instruction) in circuit.instructions.iter().enumerate() {
            if let Instruction::Gate {
                gate: Gate::Id,
                targets,
            } = instruction
            {
                model.after_gate[index] = vec![NoiseEvent {
                    channel: NoiseChannel::ThermalRelaxation {
                        t1: 60.0,
                        t2: 45.0,
                        gate_time: 20.0,
                        excited_population: 0.35,
                    },
                    qubits: SmallVec::from_slice(&[targets[0]]),
                }];
            }
        }
        model
    };

    let unitary = build(false);
    let observables: Vec<Vec<PauliTerm>> = (0..2).map(|q| vec![PauliTerm::z(q)]).collect();
    let exact = density_matrix_expectation_values(
        &unitary,
        &observables,
        Some(&thermal_model(&unitary)),
        42,
    )
    .unwrap();

    let measured = build(true);
    let shots = run_shots_with_noise(
        BackendKind::Statevector,
        &measured,
        &thermal_model(&measured),
        num_shots,
        42,
    )
    .unwrap();

    let sigma = 1.0 / (num_shots as f64).sqrt();
    for q in 0..2 {
        let ones = shots.shots.iter().filter(|record| record[q]).count() as f64;
        let measured_z = 1.0 - 2.0 * ones / num_shots as f64;
        assert!(
            (measured_z - exact[q]).abs() <= 5.0 * sigma,
            "qubit {q}: trajectory <Z> = {measured_z}, density matrix = {}",
            exact[q]
        );
    }
}

// Thermal relaxation composes two damping channels into a three-branch sampler,
// so it exercises a wider branch set than the single-channel tests on the same
// two-block state.
#[test]
fn factored_thermal_relaxation_matches_density_matrix() {
    let num_shots = 8000;
    let channel = NoiseChannel::ThermalRelaxation {
        t1: 100.0,
        t2: 80.0,
        gate_time: 20.0,
        excited_population: 0.0,
    };

    let unitary = damped_two_block_circuit(0);
    let mut measured = damped_two_block_circuit(4);
    for q in 0..4 {
        measured.add_measure(q, q);
    }

    let thermal_model = |circuit: &Circuit| {
        let mut model = NoiseModel::uniform_depolarizing(circuit, 0.0);
        for (index, instruction) in circuit.instructions.iter().enumerate() {
            if let Instruction::Gate { targets, .. } = instruction {
                model.after_gate[index] = targets
                    .iter()
                    .map(|&q| NoiseEvent {
                        channel: channel.clone(),
                        qubits: SmallVec::from_slice(&[q]),
                    })
                    .collect();
            }
        }
        model
    };

    let observables: Vec<Vec<PauliTerm>> = (0..4).map(|q| vec![PauliTerm::z(q)]).collect();
    let exact = density_matrix_expectation_values(
        &unitary,
        &observables,
        Some(&thermal_model(&unitary)),
        42,
    )
    .unwrap();

    let result = run_shots_with_noise(
        BackendKind::Factored,
        &measured,
        &thermal_model(&measured),
        num_shots,
        42,
    )
    .unwrap();

    for q in 0..4 {
        let ones = result.shots.iter().filter(|shot| shot[q]).count();
        let measured_z = 1.0 - 2.0 * (ones as f64 / num_shots as f64);
        let p_exact = (1.0 - exact[q]) / 2.0;
        let sigma = (2.0 * (p_exact * (1.0 - p_exact) / num_shots as f64).sqrt()).max(1e-9);

        assert!(
            (measured_z - exact[q]).abs() <= 5.0 * sigma,
            "factored thermal <Z_{q}> = {measured_z}, density matrix = {}",
            exact[q]
        );
    }
}

#[test]
fn noise_model_validate_catches_invalid_custom_channel() {
    use num_complex::Complex64;

    let mut circuit = Circuit::new(1, 1);
    circuit.add_gate(Gate::Id, &[0]);
    circuit.add_measure(0, 0);

    let mut noise = NoiseModel::uniform_depolarizing(&circuit, 0.0);
    noise.after_gate[0] = vec![NoiseEvent {
        channel: NoiseChannel::Custom { kraus: Vec::new() },
        qubits: SmallVec::from_slice(&[0]),
    }];

    assert!(noise.validate().is_err());
    assert!(!noise.after_gate[0][0].channel.is_exactly_samplable());

    let one = Complex64::new(1.0, 0.0);
    let zero = Complex64::new(0.0, 0.0);
    noise.after_gate[0][0].channel = NoiseChannel::Custom {
        kraus: vec![[[one, zero], [zero, one]]],
    };

    assert!(noise.validate().is_ok());
    assert!(noise.after_gate[0][0].channel.is_exactly_samplable());
}

fn measured(mut circuit: Circuit) -> Circuit {
    circuit.num_classical_bits = circuit.num_qubits;
    for q in 0..circuit.num_qubits {
        circuit.add_measure(q, q);
    }
    circuit
}

// Trajectories apply the stream as the noise model indexes it, so a gate only the
// statevector has a kernel for is declined by name on every other route, and the
// lowering the error names is one those routes accept.
#[test]
fn trajectories_decline_a_gate_only_the_statevector_applies_and_name_the_lowering() {
    let mut rotation = Circuit::new(3, 0);
    rotation.add_gate(Gate::H, &[1]);
    rotation.add_pauli_rotation(0.7, &[PauliTerm::x(0), PauliTerm::y(1), PauliTerm::z(2)]);
    let cases = [
        (measured(circuits::qft_circuit(3)), "expand_qft_blocks"),
        (measured(rotation), "expand_pauli_rotations"),
    ];
    for (wide, remedy) in cases {
        let noise = NoiseModel::uniform_depolarizing(&wide, 0.01);
        let native = run_shots_with_noise(BackendKind::Statevector, &wide, &noise, 4, 42).unwrap();
        assert_eq!(native.shots.len(), 4, "{remedy}");
        let mixture =
            run_shots_with_noise(BackendKind::DensityMatrix, &wide, &noise, 4, 42).unwrap();
        assert_eq!(mixture.shots.len(), 4, "{remedy}");

        let lowered = circuit::expand_qft_blocks(&wide);
        let lowered = circuit::expand_pauli_rotations(&lowered).into_owned();
        assert!(
            lowered.instructions.len() > wide.instructions.len(),
            "{remedy}"
        );
        let lowered_noise = NoiseModel::uniform_depolarizing(&lowered, 0.01);
        for kind in [
            BackendKind::Sparse,
            BackendKind::Mps { max_bond_dim: 8 },
            BackendKind::Factored,
            BackendKind::TensorNetwork,
        ] {
            match run_shots_with_noise(kind.clone(), &wide, &noise, 4, 42) {
                Err(PrismError::IncompatibleBackend { reason, .. }) => {
                    assert!(reason.contains(remedy), "{kind:?}: {reason}")
                }
                other => panic!("{kind:?} under {remedy}: {other:?}"),
            }
            let shots = run_shots_with_noise(kind.clone(), &lowered, &lowered_noise, 4, 42)
                .unwrap_or_else(|err| panic!("{kind:?} on the lowered circuit: {err}"));
            assert_eq!(shots.shots.len(), 4, "{kind:?}");
        }
    }
}

#[test]
fn the_named_lowering_clears_a_guarded_wide_gate_under_noise() {
    let mut circuit = Circuit::new(5, 5);
    circuit.add_gate(Gate::X, &[0]);
    circuit.add_measure(0, 0);
    circuit.instructions.push(Instruction::Conditional {
        condition: ClassicalCondition::BitIsOne(0),
        gate: Gate::QftBlock {
            start: 2,
            num: 3,
            inverse: false,
            swaps: true,
            big_endian: false,
        },
        targets: SmallVec::from_slice(&[2, 3, 4]),
    });
    circuit.add_pauli_rotation(0.7, &[PauliTerm::x(1), PauliTerm::y(2), PauliTerm::z(3)]);
    for q in 1..5 {
        circuit.add_measure(q, q);
    }
    let noise = NoiseModel::uniform_depolarizing(&circuit, 0.01);
    match run_shots_with_noise(BackendKind::Sparse, &circuit, &noise, 4, 42) {
        Err(PrismError::IncompatibleBackend { reason, .. }) => {
            assert!(reason.contains("expand_qft_blocks"), "{reason}");
            assert!(reason.contains("expand_pauli_rotations"), "{reason}");
        }
        other => panic!("{other:?}"),
    }
    let lowered = circuit::expand_qft_blocks(&circuit);
    let lowered = circuit::expand_pauli_rotations(&lowered).into_owned();
    let lowered_noise = NoiseModel::uniform_depolarizing(&lowered, 0.01);
    for kind in [
        BackendKind::Sparse,
        BackendKind::Mps { max_bond_dim: 8 },
        BackendKind::Factored,
        BackendKind::TensorNetwork,
    ] {
        let shots = run_shots_with_noise(kind.clone(), &lowered, &lowered_noise, 4, 42)
            .unwrap_or_else(|err| panic!("{kind:?}: {err}"));
        assert_eq!(shots.shots.len(), 4, "{kind:?}");
    }
}

#[test]
fn over_rotation_trajectories_match_density_matrix() {
    let mut unitary = Circuit::new(2, 0);
    unitary.add_gate(Gate::Rx(0.7), &[0]);
    unitary.add_gate(Gate::Ry(0.5), &[1]);
    unitary.add_gate(Gate::Cx, &[0, 1]);
    unitary.add_gate(Gate::Rz(0.3), &[0]);
    unitary.add_gate(Gate::P(0.4), &[1]);

    let mut measured = unitary.clone();
    measured.num_classical_bits = 2;
    measured.add_measure(0, 0);
    measured.add_measure(1, 1);

    let builder = NoiseBuilder::new().over_rotation(GateFilter::all(), 0.15);
    let unitary_noise = builder.build(&unitary).unwrap();
    let measured_noise = builder.build(&measured).unwrap();

    let observables = vec![vec![PauliTerm::z(0)], vec![PauliTerm::z(1)]];
    let exact = density_matrix_expectation_values(&unitary, &observables, Some(&unitary_noise), 42)
        .unwrap();

    let num_shots = 4000;
    for kind in [
        BackendKind::Statevector,
        BackendKind::Mps { max_bond_dim: 8 },
    ] {
        let shots =
            run_shots_with_noise(kind.clone(), &measured, &measured_noise, num_shots, 42).unwrap();
        for q in 0..2 {
            let ones = shots.shots.iter().filter(|record| record[q]).count();
            let measured_z = 1.0 - 2.0 * (ones as f64 / num_shots as f64);
            let p_exact = (1.0 - exact[q]) / 2.0;
            let sigma = (2.0 * (p_exact * (1.0 - p_exact) / num_shots as f64).sqrt()).max(1e-9);
            assert!(
                (measured_z - exact[q]).abs() <= 5.0 * sigma,
                "{kind:?} qubit {q}: trajectory <Z> = {measured_z}, exact = {}",
                exact[q]
            );
        }
    }
}

#[test]
fn empty_quasi_static_weights_simulate_without_panic() {
    let mut unitary = Circuit::new(2, 0);
    unitary.add_gate(Gate::H, &[0]);
    unitary.add_gate(Gate::Cx, &[0, 1]);
    let measured = measured(unitary.clone());

    let add_empty_qs = |circuit: &Circuit| {
        let mut model = NoiseModel::uniform_depolarizing(circuit, 0.0);
        model.after_gate[0].push(NoiseEvent {
            channel: NoiseChannel::QuasiStatic {
                axis: PauliAxis::Z,
                weights: Vec::new(),
            },
            qubits: SmallVec::from_slice(&[0]),
        });
        model
    };

    let obs = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::x(0), PauliTerm::x(1)],
    ];
    let exact_empty =
        density_matrix_expectation_values(&unitary, &obs, Some(&add_empty_qs(&unitary)), 42)
            .unwrap();
    let exact_ideal = density_matrix_expectation_values(&unitary, &obs, None, 42).unwrap();
    assert_eq!(exact_empty, exact_ideal);

    let noisy_shots = run_shots_with_noise(
        BackendKind::Statevector,
        &measured,
        &add_empty_qs(&measured),
        32,
        42,
    )
    .unwrap();
    let mut baseline_noise = NoiseModel::uniform_depolarizing(&measured, 0.0);
    baseline_noise.after_gate[0].push(NoiseEvent {
        channel: NoiseChannel::ThermalRelaxation {
            t1: 10.0,
            t2: 10.0,
            gate_time: 0.0,
            excited_population: 0.0,
        },
        qubits: SmallVec::from_slice(&[0]),
    });
    let baseline_shots =
        run_shots_with_noise(BackendKind::Statevector, &measured, &baseline_noise, 32, 42).unwrap();
    assert_eq!(noisy_shots.shots, baseline_shots.shots);
    assert!(noisy_shots.shots.iter().all(|s| s[0] == s[1]));

    let dm_shots = run_shots_with_noise(
        BackendKind::DensityMatrix,
        &measured,
        &add_empty_qs(&measured),
        32,
        42,
    )
    .unwrap();
    assert_eq!(dm_shots.shots.len(), 32);
    assert!(dm_shots.shots.iter().all(|s| s[0] == s[1]));
}

#[test]
fn large_and_max_quasi_static_sources_preserve_correlations_without_oom() {
    let mut circuit = Circuit::new(2, 2);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::H, &[1]);
    circuit.add_measure(0, 0);
    circuit.add_measure(1, 1);

    let model_for = |s0: usize, s1: usize| {
        let mut model = NoiseModel::uniform_depolarizing(&circuit, 0.0);
        model.after_gate[0].push(NoiseEvent {
            channel: NoiseChannel::QuasiStatic {
                axis: PauliAxis::X,
                weights: vec![(s0, 0.25), (s1, 0.15)],
            },
            qubits: SmallVec::from_slice(&[0]),
        });
        model.after_gate[1].push(NoiseEvent {
            channel: NoiseChannel::QuasiStatic {
                axis: PauliAxis::Y,
                weights: vec![(s0, -0.2)],
            },
            qubits: SmallVec::from_slice(&[1]),
        });
        model
    };

    let dense =
        run_shots_with_noise(BackendKind::Statevector, &circuit, &model_for(0, 1), 64, 42).unwrap();
    let huge = run_shots_with_noise(
        BackendKind::Statevector,
        &circuit,
        &model_for(1_000_000_000_000, usize::MAX),
        64,
        42,
    )
    .unwrap();
    assert_eq!(huge.shots, dense.shots);
}

#[test]
fn mps_projective_depolarizing_matches_density_matrix_unbiased() {
    let n = 6;
    let circuit = prism_q::circuits::hardware_efficient_ansatz(n, 4, 42);

    let mut obs: Vec<Vec<PauliTerm>> = Vec::new();
    for q in 0..n {
        obs.push(vec![PauliTerm::z(q)]);
    }
    obs.push(vec![PauliTerm::x(0)]);
    obs.push(vec![PauliTerm::y(2)]);
    obs.push(vec![PauliTerm::x(n - 1)]);
    for q in 0..n - 1 {
        obs.push(vec![PauliTerm::z(q), PauliTerm::z(q + 1)]);
    }

    let models = [
        (
            "depol_1q_and_2q",
            NoiseBuilder::new()
                .after_gates(
                    GateFilter::all().arity(1),
                    NoiseChannel::Depolarizing { p: 0.03 },
                )
                .after_gates_joint(
                    GateFilter::all().arity(2),
                    NoiseChannel::TwoQubitDepolarizing { p: 0.05 },
                )
                .build(&circuit)
                .unwrap(),
        ),
        (
            "uniform_depolarizing",
            NoiseModel::uniform_depolarizing(&circuit, 0.04),
        ),
        (
            "biased_pauli",
            NoiseBuilder::new()
                .after_gates(
                    GateFilter::all(),
                    NoiseChannel::Pauli {
                        px: 0.01,
                        py: 0.01,
                        pz: 0.04,
                    },
                )
                .build(&circuit)
                .unwrap(),
        ),
    ];

    let trajectories = 4_000usize;
    for (label, noise) in models {
        let exact = density_matrix_expectation_values(&circuit, &obs, Some(&noise), 42).unwrap();
        let sampled = sim::simulate(&circuit)
            .backend(BackendKind::Mps { max_bond_dim: 32 })
            .noise(&noise)
            .seed(42)
            .expectation_values_sampled(&obs, trajectories)
            .unwrap();
        let std_errors = sampled.std_errors.as_ref().expect("sampled std_errors");
        for (k, ((&got, &want), &se)) in sampled
            .values
            .iter()
            .zip(&exact)
            .zip(std_errors)
            .enumerate()
        {
            let tol = 3.5 * se.max(1.0 / (trajectories as f64).sqrt());
            assert!(
                (got - want).abs() <= tol,
                "{label} obs {k}: got {got:.5} vs exact {want:.5} (se={se:.5}, tol={tol:.5})"
            );
        }
    }
}

#[test]
fn mps_projective_depolarizing_high_chi_agreement_and_determinism() {
    let n = 12;
    let circuit = prism_q::circuits::hardware_efficient_ansatz(n, 6, 42);
    let noise = NoiseBuilder::new()
        .after_gates(
            GateFilter::all().arity(1),
            NoiseChannel::Depolarizing { p: 0.04 },
        )
        .after_gates_joint(
            GateFilter::all().arity(2),
            NoiseChannel::TwoQubitDepolarizing { p: 0.04 },
        )
        .build(&circuit)
        .unwrap();

    let obs: Vec<Vec<PauliTerm>> = (0..n).map(|q| vec![PauliTerm::z(q)]).collect();
    let low_chi = sim::simulate(&circuit)
        .backend(BackendKind::Mps { max_bond_dim: 32 })
        .noise(&noise)
        .seed(42)
        .expectation_values_sampled(&obs, 200)
        .unwrap();
    let low_chi_repeat = sim::simulate(&circuit)
        .backend(BackendKind::Mps { max_bond_dim: 32 })
        .noise(&noise)
        .seed(42)
        .expectation_values_sampled(&obs, 200)
        .unwrap();
    assert_eq!(
        low_chi.values, low_chi_repeat.values,
        "same seed must produce identical noisy MPS expectation values"
    );

    let high_chi = sim::simulate(&circuit)
        .backend(BackendKind::Mps { max_bond_dim: 128 })
        .noise(&noise)
        .seed(123)
        .expectation_values_sampled(&obs, 200)
        .unwrap();
    let se_lo = low_chi.std_errors.as_ref().unwrap();
    let se_hi = high_chi.std_errors.as_ref().unwrap();
    for (q, ((&a, &b), (&sa, &sb))) in low_chi
        .values
        .iter()
        .zip(&high_chi.values)
        .zip(se_lo.iter().zip(se_hi))
        .enumerate()
    {
        let combined_se = (sa * sa + sb * sb).sqrt().max(0.01);
        assert!(
            (a - b).abs() <= 4.0 * combined_se,
            "qubit {q}: chi=32 ({a:.4}) vs chi=128 ({b:.4}), combined_se={combined_se:.4}"
        );
    }

    let mut measured = circuit.clone();
    measured.measure_all();
    let measured_noise = NoiseBuilder::new()
        .after_gates(
            GateFilter::all().arity(1),
            NoiseChannel::Depolarizing { p: 0.04 },
        )
        .after_gates_joint(
            GateFilter::all().arity(2),
            NoiseChannel::TwoQubitDepolarizing { p: 0.04 },
        )
        .build(&measured)
        .unwrap();
    let s1 = run_shots_with_noise(
        BackendKind::Mps { max_bond_dim: 32 },
        &measured,
        &measured_noise,
        32,
        42,
    )
    .unwrap();
    let s2 = run_shots_with_noise(
        BackendKind::Mps { max_bond_dim: 32 },
        &measured,
        &measured_noise,
        32,
        42,
    )
    .unwrap();
    assert_eq!(
        s1.shots, s2.shots,
        "same seed must produce identical noisy MPS shots"
    );
}

#[test]
fn mps_projective_depolarizing_edge_cases() {
    let circuit = prism_q::circuits::hardware_efficient_ansatz(4, 3, 42);
    let obs = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::x(1)],
        vec![PauliTerm::y(2)],
        vec![PauliTerm::z(3)],
        vec![PauliTerm::z(1), PauliTerm::z(2)],
    ];

    // p = 0.0 must match ideal noiseless values.
    let zero_noise = NoiseModel::uniform_depolarizing(&circuit, 0.0);
    let ideal = density_matrix_expectation_values(&circuit, &obs, None, 42).unwrap();
    let got_zero = sim::simulate(&circuit)
        .backend(BackendKind::Mps { max_bond_dim: 16 })
        .noise(&zero_noise)
        .seed(42)
        .expectation_values_sampled(&obs, 8)
        .unwrap();
    for (k, (&got, &want)) in got_zero.values.iter().zip(&ideal).enumerate() {
        assert!(
            (got - want).abs() < 1e-12,
            "p=0 obs {k}: got {got} vs ideal {want}"
        );
    }

    // p = 0.75 (fully depolarizing 1q) on every qubit at the end of an entangled circuit.
    let mut c_full_1q = circuit.clone();
    for q in 0..4 {
        c_full_1q.add_gate(Gate::Id, &[q]);
    }
    let mut n_full_1q = NoiseModel::uniform_depolarizing(&c_full_1q, 0.0);
    let len = c_full_1q.instructions.len();
    for q in 0..4 {
        n_full_1q.after_gate[len - 4 + q] = vec![NoiseEvent {
            channel: NoiseChannel::Depolarizing { p: 0.75 },
            qubits: SmallVec::from_slice(&[q]),
        }];
    }
    let res_1q = sim::simulate(&c_full_1q)
        .backend(BackendKind::Mps { max_bond_dim: 16 })
        .noise(&n_full_1q)
        .seed(42)
        .expectation_values_sampled(&obs, 2_000)
        .unwrap();
    let sigma = 1.0 / 2_000.0_f64.sqrt();
    for (k, &val) in res_1q.values.iter().enumerate() {
        assert!(
            val.abs() <= 4.0 * sigma,
            "p=0.75 obs {k}: got {val:.4}, expected 0"
        );
    }

    // p = 15/16 (fully depolarizing 2q) on pair (1, 2).
    let mut c_full_2q = circuit.clone();
    c_full_2q.add_gate(Gate::Cx, &[1, 2]);
    let mut n_full_2q = NoiseModel::uniform_depolarizing(&c_full_2q, 0.0);
    let last = c_full_2q.instructions.len() - 1;
    n_full_2q.after_gate[last] = vec![NoiseEvent {
        channel: NoiseChannel::TwoQubitDepolarizing { p: 15.0 / 16.0 },
        qubits: SmallVec::from_slice(&[1, 2]),
    }];
    let obs_pair = vec![
        vec![PauliTerm::z(1)],
        vec![PauliTerm::x(1)],
        vec![PauliTerm::y(2)],
        vec![PauliTerm::z(1), PauliTerm::z(2)],
    ];
    let res_2q = sim::simulate(&c_full_2q)
        .backend(BackendKind::Mps { max_bond_dim: 16 })
        .noise(&n_full_2q)
        .seed(42)
        .expectation_values_sampled(&obs_pair, 2_000)
        .unwrap();
    for (k, &val) in res_2q.values.iter().enumerate() {
        assert!(
            val.abs() <= 4.0 * sigma,
            "p=15/16 obs {k}: got {val:.4}, expected 0"
        );
    }

    // Super-depolarizing regime (p > 0.75 for 1q and p > 15/16 for 2q) must remain unbiased.
    let super_noise = NoiseBuilder::new()
        .after_gates(
            GateFilter::all().arity(1),
            NoiseChannel::Depolarizing { p: 0.9 },
        )
        .after_gates_joint(
            GateFilter::all().arity(2),
            NoiseChannel::TwoQubitDepolarizing { p: 0.98 },
        )
        .build(&circuit)
        .unwrap();
    let exact_super =
        density_matrix_expectation_values(&circuit, &obs, Some(&super_noise), 42).unwrap();
    let got_super = sim::simulate(&circuit)
        .backend(BackendKind::Mps { max_bond_dim: 16 })
        .noise(&super_noise)
        .seed(42)
        .expectation_values_sampled(&obs, 2_000)
        .unwrap();
    for (k, (&got, &want)) in got_super.values.iter().zip(&exact_super).enumerate() {
        assert!(
            (got - want).abs() <= 4.0 * sigma,
            "super-depol obs {k}: got {got:.4} vs exact {want:.4}"
        );
    }

    // Product state (bond dim 1) matches exact DM.
    let mut prod = Circuit::new(4, 0);
    for q in 0..4 {
        prod.add_gate(Gate::Ry(0.4 + 0.2 * q as f64), &[q]);
    }
    let prod_noise = NoiseModel::uniform_depolarizing(&prod, 0.15);
    let exact_prod = density_matrix_expectation_values(&prod, &obs, Some(&prod_noise), 42).unwrap();
    let got_prod = sim::simulate(&prod)
        .backend(BackendKind::Mps { max_bond_dim: 16 })
        .noise(&prod_noise)
        .seed(42)
        .expectation_values_sampled(&obs, 2_000)
        .unwrap();
    for (k, (&got, &want)) in got_prod.values.iter().zip(&exact_prod).enumerate() {
        assert!(
            (got - want).abs() <= 4.0 * sigma,
            "product state obs {k}: got {got:.4} vs exact {want:.4}"
        );
    }
}

#[test]
fn low_bond_mps_damping_matches_density_matrix() {
    let n = 6;
    let mut unitary = Circuit::new(n, n);
    for layer in 0..3 {
        for q in 0..n {
            unitary.add_gate(Gate::Ry(0.7 + 0.3 * (q + layer) as f64), &[q]);
            unitary.add_gate(Gate::Rz(0.4 + 0.2 * q as f64), &[q]);
        }
        for q in 0..n - 1 {
            unitary.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    let sampled = measured(unitary.clone());
    let shots = 40_000;
    // Every subset parity, so correlations are checked along with marginals.
    let parities: Vec<Vec<PauliTerm>> = (1usize..1 << n)
        .map(|mask| {
            (0..n)
                .filter(|q| mask >> q & 1 == 1)
                .map(PauliTerm::z)
                .collect()
        })
        .collect();
    for channel in [
        NoiseChannel::AmplitudeDamping { gamma: 0.08 },
        NoiseChannel::PhaseDamping { gamma: 0.08 },
        NoiseChannel::ThermalRelaxation {
            t1: 10.0,
            t2: 12.0,
            gate_time: 0.8,
            excited_population: 0.2,
        },
    ] {
        let model = |c: &Circuit| {
            NoiseBuilder::new()
                .after_gates(GateFilter::all(), channel.clone())
                .build(c)
                .unwrap()
        };
        let exact =
            density_matrix_expectation_values(&unitary, &parities, Some(&model(&unitary)), 42)
                .unwrap();
        let result = run_shots_with_noise(
            BackendKind::Mps { max_bond_dim: 8 },
            &sampled,
            &model(&sampled),
            shots,
            42,
        )
        .unwrap();
        for (mask, z) in (1usize..1 << n).zip(&exact) {
            let p = (1.0 - z) / 2.0;
            let hits = result
                .shots
                .iter()
                .filter(|shot| (0..n).filter(|&q| mask >> q & 1 == 1 && shot[q]).count() % 2 == 1)
                .count();
            let sigma = (p * (1.0 - p) / shots as f64).sqrt();
            let observed = hits as f64 / shots as f64;
            assert!(
                (observed - p).abs() < 5.0 * sigma + 1e-9,
                "{channel:?} parity {mask:#b}: {observed} against {p}"
            );
        }
    }
}
