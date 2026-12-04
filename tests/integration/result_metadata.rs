//! Provenance contract: every terminal stamps a result, dispatch onto an
//! approximate backend says so, and `require_exact` rejects that route instead.

use crate::common;

use common::SEED;
use prism_q::circuits::{brickwork_circuit, independent_random_blocks};
use prism_q::{
    BackendKind, Circuit, CircuitBuilder, Engine, Exactness, Gate, Limits, NoiseModel, PauliTerm,
    Placement, PrismError, Query, ResolvedBackend, SpdTruncation, run_shots_compiled, simulate,
};

fn bell() -> Circuit {
    CircuitBuilder::new_with_classical(2, 2)
        .h(0)
        .cx(0, 1)
        .measure(0, 0)
        .measure(1, 1)
        .build()
}

/// Brickwork entangling layers with T gates between them. One CX ladder from a
/// product state leaves every bond at rank 2, which a small cap does not
/// truncate; the offset second layer is what pushes the chain past it.
fn entangling_brickwork(num_qubits: usize, layers: usize) -> Circuit {
    let mut circuit = Circuit::new(num_qubits, 0);
    for q in 0..num_qubits {
        circuit.add_gate(Gate::H, &[q]);
    }
    for layer in 0..layers {
        for q in (layer % 2..num_qubits.saturating_sub(1)).step_by(2) {
            circuit.add_gate(Gate::Cx, &[q, q + 1]);
        }
        for q in 0..num_qubits {
            circuit.add_gate(Gate::T, &[q]);
            circuit.add_gate(Gate::H, &[q]);
        }
    }
    circuit
}

#[test]
fn small_circuit_reports_an_exact_backend() {
    let outcome = simulate(&bell()).seed(SEED).run().unwrap();
    assert!(outcome.metadata.is_exact(), "{:?}", outcome.metadata);
    assert_eq!(outcome.metadata.fidelity_lower_bound(), None);
}

// The MPS reports the run: a bond the circuit never fills discards nothing and
// reports exact, and a cap that cuts reports the bound from what it cut.
#[test]
fn mps_reports_a_fidelity_bound() {
    let mut circuit = Circuit::new(6, 0);
    circuit.add_gate(Gate::H, &[0]);
    for q in 0..5 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }

    let roomy = simulate(&circuit)
        .backend(BackendKind::Mps { max_bond_dim: 64 })
        .seed(SEED)
        .run()
        .unwrap();
    assert!(
        roomy.metadata.is_exact(),
        "a GHZ chain needs bond 2, so bond 64 discards nothing: {:?}",
        roomy.metadata
    );
    assert_eq!(roomy.metadata.fidelity_lower_bound(), None);

    let clamped = simulate(&entangling_brickwork(10, 6))
        .backend(BackendKind::Mps { max_bond_dim: 2 })
        .seed(SEED)
        .run()
        .unwrap();
    assert!(!clamped.metadata.is_exact(), "{:?}", clamped.metadata);
    let bound = clamped.metadata.fidelity_lower_bound().unwrap();
    assert!(
        bound < 1.0,
        "bond 2 on a ladder with T gates on every layer must discard weight, got {bound}"
    );
}

// The bond report tells a cap the chain fills from one it never reaches:
// eleven brickwork layers on 20 qubits carry the inner cuts past a bond of 32
// and nowhere near 4096.
#[test]
fn mps_reports_peak_bond_and_cap_saturation() {
    let circuit = brickwork_circuit(20, 11, SEED);
    let observables = vec![vec![PauliTerm::z(0)]];

    let clamped = simulate(&circuit)
        .backend(BackendKind::Mps { max_bond_dim: 32 })
        .seed(SEED)
        .run()
        .unwrap();
    let bond = clamped.metadata.bond.expect("an MPS run reports its bond");
    assert!(bond.saturated(), "{bond:?}");
    assert_eq!(bond.peak, 32);
    assert_eq!(bond.cap, 32);

    let roomy = simulate(&circuit)
        .backend(BackendKind::Mps { max_bond_dim: 4096 })
        .seed(SEED)
        .run()
        .unwrap();
    let bond = roomy.metadata.bond.expect("an MPS run reports its bond");
    assert!(!bond.saturated(), "{bond:?}");
    assert_eq!(bond.cap, 4096);
    assert!(bond.peak > 32 && bond.peak < 4096, "{bond:?}");

    let expectations = simulate(&circuit)
        .backend(BackendKind::Mps { max_bond_dim: 4096 })
        .seed(SEED)
        .expectation_values_reported(&observables)
        .unwrap();
    assert_eq!(expectations.metadata.bond, Some(bond));

    let statevector = simulate(&circuit)
        .backend(BackendKind::Statevector)
        .seed(SEED)
        .run()
        .unwrap();
    assert_eq!(statevector.metadata.bond, None);
}

#[test]
fn decomposed_mps_reports_peak_bond_over_blocks() {
    let circuit = independent_random_blocks(2, 10, 12, SEED);

    let clamped = simulate(&circuit)
        .backend(BackendKind::Mps { max_bond_dim: 2 })
        .seed(SEED)
        .run()
        .unwrap();
    assert_eq!(clamped.metadata.backend, ResolvedBackend::Decomposed);
    let bond = clamped.metadata.bond.expect("MPS blocks report their bond");
    assert!(bond.saturated(), "{bond:?}");
    assert_eq!(bond.cap, 2);

    let roomy = simulate(&circuit)
        .backend(BackendKind::Mps { max_bond_dim: 4096 })
        .seed(SEED)
        .run()
        .unwrap();
    assert_eq!(roomy.metadata.backend, ResolvedBackend::Decomposed);
    let bond = roomy.metadata.bond.expect("MPS blocks report their bond");
    assert!(!bond.saturated(), "{bond:?}");
    assert_eq!(bond.cap, 4096);
    assert!(bond.peak > 2, "{bond:?}");
}

#[test]
fn decomposed_run_names_each_block_backend() {
    let mut circuit = Circuit::new(10, 0);
    circuit.add_gate(Gate::Rx(0.3), &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    circuit.add_gate(Gate::Cx, &[1, 2]);
    circuit.add_gate(Gate::H, &[3]);
    circuit.add_gate(Gate::Cx, &[3, 4]);
    for q in 5..10 {
        circuit.add_gate(Gate::H, &[q]);
    }

    let auto = simulate(&circuit).seed(SEED).run().unwrap();
    assert_eq!(auto.metadata.backend, ResolvedBackend::Decomposed);
    let mut expected = vec![ResolvedBackend::Statevector, ResolvedBackend::Stabilizer];
    expected.extend([ResolvedBackend::ProductState; 5]);
    assert_eq!(auto.metadata.blocks, expected);

    let explicit = simulate(&circuit)
        .backend(BackendKind::Statevector)
        .seed(SEED)
        .run()
        .unwrap();
    assert_eq!(explicit.metadata.blocks, [ResolvedBackend::Statevector; 7]);

    let whole = simulate(&brickwork_circuit(10, 4, SEED))
        .seed(SEED)
        .run()
        .unwrap();
    assert!(whole.metadata.blocks.is_empty());
}

#[test]
fn require_exact_leaves_an_exact_route_alone() {
    let outcome = simulate(&bell()).seed(SEED).require_exact().run().unwrap();
    assert!(outcome.metadata.is_exact());
}

// A sampled estimate carries a standard error; an evaluated one reports
// exactness instead of an interval of width zero.
#[test]
fn sampled_expectations_carry_a_standard_error() {
    // T branching is what gives the estimator variance, and it only fires when
    // the propagated Pauli anticommutes with Z, so the observable has to reach
    // the T through a basis change.
    let circuit = entangling_brickwork(4, 2);
    let observables = vec![vec![PauliTerm::z(0)]];

    let sampled = simulate(&circuit)
        .backend(BackendKind::StochasticPauli { num_samples: 4000 })
        .seed(SEED)
        .expectation_values_reported(&observables)
        .unwrap();
    let errors = sampled
        .std_errors
        .clone()
        .expect("sampled route reports an error");
    assert_eq!(errors.len(), 1);
    assert!(errors[0] > 0.0, "got {}", errors[0]);
    assert_eq!(sampled.metadata.shots, Some(4000));
    assert!(!sampled.metadata.is_exact());

    let analytic = simulate(&circuit)
        .backend(BackendKind::Statevector)
        .seed(SEED)
        .expectation_values_reported(&observables)
        .unwrap();
    assert!(analytic.std_errors.is_none());
    assert!(analytic.metadata.is_exact());

    let half_width = errors[0] * 5.0;
    assert!(
        (sampled.values[0] - analytic.values[0]).abs() <= half_width.max(0.05),
        "sampled {} vs analytic {}",
        sampled.values[0],
        analytic.values[0]
    );
}

// Placement is readable off the result. Without a device it is `Host`
// everywhere, stated rather than left to a guess about whether a run landed on
// the device.
#[test]
fn placement_is_reported() {
    let outcome = simulate(&bell()).seed(SEED).run().unwrap();
    #[cfg(not(feature = "gpu"))]
    assert_eq!(outcome.metadata.placement, Placement::Host);
    #[cfg(feature = "gpu")]
    assert!(matches!(
        outcome.metadata.placement,
        Placement::Host | Placement::Device
    ));
}

// The placeholder `from_shots` installs must never reach a caller. Every public
// terminal is walked here; a route that forgets to stamp fails this and nothing
// else.
#[test]
fn every_terminal_stamps_metadata() {
    let measured = bell();
    let mut unitary = Circuit::new(2, 0);
    unitary.add_gate(Gate::H, &[0]);
    unitary.add_gate(Gate::Cx, &[0, 1]);

    let kinds = [
        BackendKind::Auto,
        BackendKind::Statevector,
        BackendKind::Stabilizer,
        BackendKind::Sparse,
        BackendKind::Mps { max_bond_dim: 16 },
        BackendKind::Factored,
        BackendKind::TensorNetwork,
        BackendKind::DensityMatrix,
    ];

    for kind in kinds {
        let label = format!("{kind:?}");
        let run = simulate(&measured)
            .backend(kind.clone())
            .seed(SEED)
            .run()
            .unwrap();
        assert_ne!(
            run.metadata.backend,
            ResolvedBackend::Other("unstamped"),
            "run on {label}"
        );

        let shots = simulate(&measured)
            .backend(kind.clone())
            .seed(SEED)
            .shots(8)
            .unwrap();
        assert_ne!(
            shots.metadata.backend,
            ResolvedBackend::Other("unstamped"),
            "shots on {label}"
        );
        assert_eq!(shots.metadata.shots, Some(8), "shots on {label}");
        assert_ne!(
            simulate(&measured)
                .backend(kind.clone())
                .seed(SEED)
                .shots(0)
                .unwrap()
                .metadata
                .backend,
            ResolvedBackend::Other("unstamped"),
            "zero shots on {label}"
        );

        let counts = simulate(&measured)
            .backend(kind.clone())
            .seed(SEED)
            .sample_counts(8)
            .unwrap();
        assert_ne!(
            counts.metadata.backend,
            ResolvedBackend::Other("unstamped"),
            "counts on {label}"
        );

        let marginals = simulate(&measured)
            .backend(kind.clone())
            .seed(SEED)
            .marginals()
            .unwrap();
        assert_ne!(
            marginals.metadata.backend,
            ResolvedBackend::Other("unstamped"),
            "marginals on {label}"
        );

        let expectations = simulate(&unitary)
            .backend(kind.clone())
            .seed(SEED)
            .expectation_values_reported(&[vec![PauliTerm::z(0)]])
            .unwrap();
        assert_ne!(
            expectations.metadata.backend,
            ResolvedBackend::Other("unstamped"),
            "expectations on {label}"
        );
    }
}

// A zero-shot request runs nothing, so there is no backend to read provenance
// off and the route has to supply it.
#[test]
fn zero_shots_still_names_the_route() {
    let mut circuit = Circuit::new(2, 2);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_measure(0, 0);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    circuit.add_measure(1, 1);

    for kind in [BackendKind::Auto, BackendKind::Statevector] {
        let shots = simulate(&circuit)
            .backend(kind.clone())
            .seed(SEED)
            .shots(0)
            .unwrap();
        assert!(shots.shots.is_empty());
        assert_ne!(
            shots.metadata.backend,
            ResolvedBackend::Other("unstamped"),
            "zero shots on {kind:?}"
        );
    }
}

// An entangled chain that cut nothing reports exact, not only a product one.
// One brickwork layer is not enough to entangle: a CX with both legs on |+> is
// the identity, so the first layer leaves a product.
#[test]
fn an_entangled_chain_that_cut_nothing_is_reported_exact() {
    let outcome = simulate(&entangling_brickwork(6, 2))
        .backend(BackendKind::Mps { max_bond_dim: 64 })
        .seed(SEED)
        .run()
        .unwrap();
    let bond = outcome.metadata.bond.expect("an MPS run reports its bond");
    assert!(bond.peak > 1 && !bond.saturated(), "{bond:?}");
    assert!(outcome.metadata.is_exact(), "{:?}", outcome.metadata);
    assert_eq!(outcome.metadata.fidelity_lower_bound(), None);

    let product = simulate(&entangling_brickwork(6, 1))
        .backend(BackendKind::Mps { max_bond_dim: 64 })
        .seed(SEED)
        .run()
        .unwrap();
    assert!(product.metadata.is_exact(), "{:?}", product.metadata);
}

// Mid-circuit measurement forces the per-shot route, where each shot evolves
// its own state and the ensemble keeps the weakest claim. A cap of 1 cuts the
// pair left open on qubits 1 and 2, which is what makes the claim approximate.
#[test]
fn per_shot_route_stamps_metadata() {
    let mut circuit = Circuit::new(3, 1);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_measure(0, 0);
    circuit.add_gate(Gate::H, &[1]);
    circuit.add_gate(Gate::T, &[1]);
    circuit.add_gate(Gate::Cx, &[1, 2]);

    let shots = simulate(&circuit)
        .backend(BackendKind::Mps { max_bond_dim: 1 })
        .seed(SEED)
        .shots(8)
        .unwrap();
    assert_eq!(shots.metadata.backend, ResolvedBackend::Mps);
    assert!(matches!(
        shots.metadata.exactness,
        Exactness::Approximate { .. }
    ));
}

/// A GHZ ladder on three qubits, all measured, with `pad` Z gates on the last
/// qubit. No Z-basis outcome sees the pad; it only raises the gate count per
/// qubit past the ratio of 3 that sends a noisy model to the frame sampler.
fn ghz_ladder(pad: usize) -> Circuit {
    let mut circuit = Circuit::new(3, 3);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    circuit.add_gate(Gate::Cx, &[1, 2]);
    for _ in 0..pad {
        circuit.add_gate(Gate::Z, &[2]);
    }
    circuit.measure_all();
    circuit
}

// Three samplers resolve to `CompiledStabilizer`, and the noisy entry point
// picks between two of them at run time. Each test below drives one route
// through the public terminal by the condition that selects it and reads the
// route off the result, so a stamp removed upstream fails the one assertion
// that reads it and no other.
#[test]
fn noiseless_shots_name_the_compiled_sampler() {
    let circuit = ghz_ladder(0);
    let shots = simulate(&circuit).seed(SEED).shots(8).unwrap();
    assert_eq!(shots.metadata.backend, ResolvedBackend::CompiledStabilizer);
    assert_eq!(shots.metadata.engine, Some(Engine::CompiledSampler));

    let direct = run_shots_compiled(&circuit, 8, SEED).unwrap();
    assert_eq!(direct.metadata.engine, Some(Engine::CompiledSampler));
}

#[test]
fn a_single_noiseless_shot_names_the_compiled_sampler() {
    let circuit = ghz_ladder(0);
    let shots = simulate(&circuit).seed(SEED).shots(1).unwrap();
    assert_eq!(shots.metadata.engine, Some(Engine::CompiledSampler));
}

#[test]
fn fewer_noisy_shots_on_a_shallow_circuit_name_the_frame_sampler() {
    let circuit = ghz_ladder(0);
    let noise = NoiseModel::uniform_depolarizing(&circuit, 0.02);
    let shots = simulate(&circuit)
        .noise(&noise)
        .seed(SEED)
        .shots(999)
        .unwrap();
    assert_eq!(shots.metadata.backend, ResolvedBackend::CompiledStabilizer);
    assert_eq!(shots.metadata.engine, Some(Engine::FrameSampler));
}

#[test]
fn fewer_noisy_shots_on_a_deep_circuit_name_the_noisy_compiled_sampler() {
    let circuit = ghz_ladder(7);
    let noise = NoiseModel::uniform_depolarizing(&circuit, 0.02);
    let shots = simulate(&circuit)
        .noise(&noise)
        .seed(SEED)
        .shots(999)
        .unwrap();
    assert_eq!(shots.metadata.backend, ResolvedBackend::CompiledStabilizer);
    assert_eq!(shots.metadata.engine, Some(Engine::NoisyCompiledSampler));
}

// A backend that is the whole answer leaves the finer field empty.
#[test]
fn a_single_engine_backend_leaves_engine_empty() {
    let outcome = simulate(&bell()).seed(SEED).run().unwrap();
    assert_eq!(outcome.metadata.engine, None);
}

// Truncation-enabled SPD marks the route approximate even when the run
// discarded nothing; epsilon 0 cannot discard and stays exact.
#[test]
fn spd_exactness_marks_the_route_not_the_run() {
    let circuit = entangling_brickwork(3, 1);
    let observables = vec![vec![PauliTerm::z(0)]];

    let exact_route = simulate(&circuit)
        .backend(BackendKind::DeterministicPauli {
            truncation: SpdTruncation::Threshold {
                epsilon: 0.0,
                max_terms: 0,
            },
        })
        .seed(SEED)
        .expectation_values_reported(&observables)
        .unwrap();
    assert!(exact_route.metadata.is_exact());

    // A threshold far below every coefficient discards nothing, and the
    // route still reports approximate.
    let approx_route = simulate(&circuit)
        .backend(BackendKind::DeterministicPauli {
            truncation: SpdTruncation::Threshold {
                epsilon: 1e-300,
                max_terms: 1 << 16,
            },
        })
        .seed(SEED)
        .expectation_values_reported(&observables)
        .unwrap();
    assert!(!approx_route.metadata.is_exact());
    assert!(
        (approx_route.values[0] - exact_route.values[0]).abs() < 1e-12,
        "nothing was discarded, so the values must agree"
    );
}

// A zero threshold drops nothing whatever the term budget, so the route is exact
// and `require_exact` has to accept what the metadata reports.
#[test]
fn require_exact_accepts_a_zero_threshold_pauli_route() {
    let circuit = entangling_brickwork(3, 1);
    let observables = vec![vec![PauliTerm::z(0)]];
    let threshold = |epsilon| BackendKind::DeterministicPauli {
        truncation: SpdTruncation::Threshold {
            epsilon,
            max_terms: 1 << 16,
        },
    };

    let unrestricted = simulate(&circuit)
        .backend(threshold(0.0))
        .seed(SEED)
        .expectation_values_reported(&observables)
        .unwrap();
    assert!(unrestricted.metadata.is_exact());
    let gated = simulate(&circuit)
        .backend(threshold(0.0))
        .seed(SEED)
        .require_exact()
        .expectation_values_reported(&observables)
        .unwrap();
    assert_eq!(gated.values, unrestricted.values);

    let err = simulate(&circuit)
        .backend(threshold(1e-12))
        .seed(SEED)
        .require_exact()
        .expectation_values_reported(&observables)
        .unwrap_err();
    assert!(
        matches!(&err, PrismError::IncompatibleBackend { backend, .. } if backend == "DeterministicPauli"),
        "{err:?}"
    );

    let noise = NoiseModel::uniform_depolarizing(&circuit, 0.01);
    let path = BackendKind::PauliPath {
        epsilon: 0.0,
        max_terms: 1 << 16,
    };
    let gated = simulate(&circuit)
        .backend(path)
        .noise(&noise)
        .seed(SEED)
        .require_exact()
        .expectation_values_reported(&observables)
        .unwrap();
    assert!(gated.metadata.is_exact());
}

/// Every qubit superposed before a CX ladder, so no sparse map holds it and the
/// family tree puts it on an MPS; `t_count` T gates follow, then `measure_all`.
fn wide_clifford_t_chain(num_qubits: usize, t_count: usize) -> Circuit {
    let mut circuit = Circuit::new(num_qubits, 0);
    for q in 0..num_qubits {
        circuit.add_gate(Gate::H, &[q]);
    }
    for q in 1..num_qubits {
        circuit.add_gate(Gate::Cx, &[q - 1, q]);
    }
    for q in 0..t_count {
        circuit.add_gate(Gate::T, &[q]);
    }
    circuit.measure_all();
    circuit
}

// The shot terminals sample a Clifford+T circuit with few T gates through the
// stabilizer-rank expansion before the family tree, so `require_exact` has to
// predict that route rather than the MPS a probability query takes.
#[test]
fn require_exact_predicts_the_stabilizer_rank_shot_route() {
    let circuit = wide_clifford_t_chain(60, 8);
    let unrestricted = simulate(&circuit).seed(SEED).shots(32).unwrap();
    assert_eq!(
        unrestricted.metadata.backend,
        ResolvedBackend::StabilizerRank
    );
    assert!(unrestricted.metadata.is_exact());

    let shots = simulate(&circuit)
        .seed(SEED)
        .require_exact()
        .shots(32)
        .unwrap();
    assert_eq!(shots.metadata.backend, ResolvedBackend::StabilizerRank);
    let counts = simulate(&circuit)
        .seed(SEED)
        .require_exact()
        .sample_counts(32)
        .unwrap();
    assert_eq!(counts.metadata.backend, ResolvedBackend::StabilizerRank);

    let mut mid_circuit = Circuit::new(60, 61);
    mid_circuit.add_gate(Gate::H, &[0]);
    mid_circuit.add_measure(0, 60);
    mid_circuit
        .instructions
        .extend(wide_clifford_t_chain(60, 1).instructions);
    let shots = simulate(&mid_circuit)
        .seed(SEED)
        .require_exact()
        .shots(2)
        .unwrap();
    assert_eq!(shots.metadata.backend, ResolvedBackend::StabilizerRank);

    let err = simulate(&circuit)
        .seed(SEED)
        .require_exact()
        .marginals()
        .unwrap_err();
    assert!(
        matches!(&err, PrismError::IncompatibleBackend { backend, .. } if backend == "Mps"),
        "{err:?}"
    );
}

// Past 64 register qubits the split register declines and the sampler falls through to
// the family tree, and a noise model sends trajectories there too, so both stay rejected.
#[test]
fn require_exact_rejects_shots_the_family_tree_takes() {
    let is_mps = |err: &PrismError| matches!(err, PrismError::IncompatibleBackend { backend, .. } if backend == "Mps");
    let deep = wide_clifford_t_chain(70, 66);
    let err = simulate(&deep)
        .seed(SEED)
        .require_exact()
        .shots(8)
        .unwrap_err();
    assert!(is_mps(&err), "{err:?}");

    let circuit = wide_clifford_t_chain(60, 8);
    let noise = NoiseModel::uniform_depolarizing(&circuit, 0.01);
    let err = simulate(&circuit)
        .noise(&noise)
        .seed(SEED)
        .require_exact()
        .sample_counts(8)
        .unwrap_err();
    assert!(is_mps(&err), "{err:?}");
}

#[test]
fn min_fidelity_estimate_is_opt_in_and_aborts_mps_mid_circuit() {
    let circuit = brickwork_circuit(10, 24, SEED);

    let unfloored = simulate(&circuit)
        .backend(BackendKind::Mps { max_bond_dim: 2 })
        .limits(Limits::default())
        .seed(SEED)
        .run()
        .unwrap();
    let bound = unfloored
        .metadata
        .fidelity_lower_bound()
        .expect("bond-2 brickwork truncates");
    assert!(bound < 0.5, "expected bound < 0.5, got {bound}");

    let err = simulate(&circuit)
        .backend(BackendKind::Mps { max_bond_dim: 2 })
        .limits(Limits::new().min_fidelity_estimate(0.5))
        .seed(SEED)
        .run()
        .unwrap_err();
    assert!(
        matches!(
            &err,
            PrismError::IncompatibleBackend { backend, reason }
                if backend == "Mps" && reason.contains("min_fidelity_estimate")
        ),
        "{err:?}"
    );

    let auto_err = simulate(&circuit)
        .backend(BackendKind::Auto)
        .limits(
            Limits::new()
                .max_statevector_qubits(4)
                .auto_mps_bond_dim(2)
                .min_fidelity_estimate(0.5),
        )
        .seed(SEED)
        .run()
        .unwrap_err();
    assert!(
        matches!(&auto_err, PrismError::IncompatibleBackend { backend, .. } if backend == "Mps"),
        "{auto_err:?}"
    );

    let budget_err = simulate(&circuit)
        .backend(BackendKind::Mps { max_bond_dim: 2 })
        .limits(
            Limits::new()
                .memory_budget_bytes(1 << 30)
                .min_fidelity_estimate(0.5),
        )
        .seed(SEED)
        .run()
        .unwrap_err();
    assert!(
        matches!(&budget_err, PrismError::IncompatibleBackend { backend, .. } if backend == "Mps"),
        "{budget_err:?}"
    );

    let zero_floor = simulate(&circuit)
        .backend(BackendKind::Mps { max_bond_dim: 2 })
        .limits(Limits::new().min_fidelity_estimate(0.0))
        .seed(SEED)
        .run()
        .unwrap();
    assert_eq!(zero_floor.metadata.backend, ResolvedBackend::Mps);

    let mut ghz = Circuit::new(6, 0);
    ghz.add_gate(Gate::H, &[0]);
    for q in 0..5 {
        ghz.add_gate(Gate::Cx, &[q, q + 1]);
    }
    let exact_ok = simulate(&ghz)
        .backend(BackendKind::Mps { max_bond_dim: 4 })
        .limits(Limits::new().min_fidelity_estimate(1.0))
        .seed(SEED)
        .run()
        .unwrap();
    assert!(exact_ok.metadata.is_exact());

    let shallow = brickwork_circuit(6, 4, SEED);
    let passing = simulate(&shallow)
        .backend(BackendKind::Mps { max_bond_dim: 4 })
        .limits(Limits::new().min_fidelity_estimate(0.5))
        .seed(SEED)
        .run()
        .unwrap();
    if let Some(passing_bound) = passing.metadata.fidelity_lower_bound() {
        assert!(passing_bound >= 0.5, "{passing_bound}");
    }
}

#[test]
fn min_fidelity_estimate_propagates_across_shots_decomposed_and_plan() {
    let bw = brickwork_circuit(10, 24, SEED);

    let mut terminal_measured = bw.clone();
    terminal_measured.num_classical_bits = 10;
    for q in 0..10 {
        terminal_measured.add_measure(q, q);
    }
    let native_err = simulate(&terminal_measured)
        .backend(BackendKind::Mps { max_bond_dim: 2 })
        .limits(Limits::new().min_fidelity_estimate(0.5))
        .seed(SEED)
        .shots(4)
        .unwrap_err();
    assert!(
        matches!(&native_err, PrismError::IncompatibleBackend { backend, .. } if backend == "Mps"),
        "{native_err:?}"
    );

    let mut mid_measured = Circuit::new(10, 10);
    mid_measured.add_gate(Gate::H, &[0]);
    mid_measured.add_measure(0, 0);
    mid_measured.instructions.extend(bw.instructions.clone());
    mid_measured.add_measure(1, 1);
    let pershot_err = simulate(&mid_measured)
        .backend(BackendKind::Mps { max_bond_dim: 2 })
        .limits(Limits::new().min_fidelity_estimate(0.5))
        .seed(SEED)
        .shots(4)
        .unwrap_err();
    assert!(
        matches!(&pershot_err, PrismError::IncompatibleBackend { backend, .. } if backend == "Mps"),
        "{pershot_err:?}"
    );

    let decomposed = independent_random_blocks(2, 10, 24, SEED);
    let dec_err = simulate(&decomposed)
        .backend(BackendKind::Mps { max_bond_dim: 2 })
        .limits(Limits::new().min_fidelity_estimate(0.5))
        .seed(SEED)
        .run()
        .unwrap_err();
    assert!(
        matches!(&dec_err, PrismError::IncompatibleBackend { backend, .. } if backend == "Mps"),
        "{dec_err:?}"
    );

    let plan = simulate(&bw)
        .backend(BackendKind::Mps { max_bond_dim: 2 })
        .limits(Limits::new().min_fidelity_estimate(0.5))
        .plan(Query::Run)
        .unwrap();
    assert!(plan.would_fail.is_none(), "{:?}", plan.would_fail);

    let exact_plan = simulate(&bw)
        .backend(BackendKind::Mps { max_bond_dim: 2 })
        .limits(Limits::new().min_fidelity_estimate(0.5))
        .require_exact()
        .plan(Query::Run)
        .unwrap();
    assert!(exact_plan.would_fail.is_some());

    for bad in [-0.1, 1.5, f64::NAN, f64::INFINITY] {
        let mut bad_limits = Limits::new();
        bad_limits.min_fidelity_estimate = Some(bad);
        let run_err = simulate(&bw)
            .limits(bad_limits)
            .seed(SEED)
            .run()
            .unwrap_err();
        assert!(
            matches!(run_err, PrismError::InvalidParameter { .. }),
            "expected InvalidParameter on run for {bad}, got {run_err:?}"
        );
        let plan_err = simulate(&bw)
            .limits(bad_limits)
            .plan(Query::Run)
            .unwrap_err();
        assert!(
            matches!(plan_err, PrismError::InvalidParameter { .. }),
            "expected InvalidParameter on plan for {bad}, got {plan_err:?}"
        );
    }
}

#[test]
fn min_fidelity_estimate_enforces_decomposed_product_floor_and_precision_bounds() {
    use prism_q::circuit::braket::{Observable, ObservableFactor, ResultSpec, Targets};

    let single_block = brickwork_circuit(5, 6, SEED);
    let single_unfloored = simulate(&single_block)
        .backend(BackendKind::Mps { max_bond_dim: 2 })
        .limits(Limits::default())
        .seed(SEED)
        .run()
        .unwrap();
    let single_bound = single_unfloored
        .metadata
        .fidelity_lower_bound()
        .expect("single 5-qubit brickwork block truncates at bond 2");
    assert!(
        single_bound > 0.0 && single_bound < 1.0,
        "expected truncating single block bound in (0, 1), got {single_bound}"
    );
    let floor = 0.5 * (single_bound + single_bound * single_bound);
    let single_outcome = simulate(&single_block)
        .backend(BackendKind::Mps { max_bond_dim: 2 })
        .limits(Limits::new().min_fidelity_estimate(floor))
        .seed(SEED)
        .run()
        .unwrap();
    assert!(
        single_outcome.metadata.fidelity_lower_bound().unwrap() >= floor,
        "expected >= {floor}"
    );

    let mut two_blocks = Circuit::new(10, 0);
    two_blocks
        .instructions
        .extend(single_block.instructions.clone());
    for inst in &single_block.instructions {
        let mut shifted = inst.clone();
        if let prism_q::Instruction::Gate { targets, .. } = &mut shifted {
            for t in targets.iter_mut() {
                *t += 5;
            }
        }
        two_blocks.instructions.push(shifted);
    }
    let unfloored_two = simulate(&two_blocks)
        .backend(BackendKind::Mps { max_bond_dim: 2 })
        .limits(Limits::default())
        .seed(SEED)
        .run()
        .unwrap();
    assert_eq!(unfloored_two.metadata.backend, ResolvedBackend::Decomposed);
    let merged_bound = unfloored_two
        .metadata
        .fidelity_lower_bound()
        .expect("merged decomposed bound");
    assert!(
        merged_bound < floor,
        "expected < {floor}, got {merged_bound}"
    );

    let dec_err = simulate(&two_blocks)
        .backend(BackendKind::Mps { max_bond_dim: 2 })
        .limits(Limits::new().min_fidelity_estimate(floor))
        .seed(SEED)
        .run()
        .unwrap_err();
    assert!(
        matches!(
            &dec_err,
            PrismError::IncompatibleBackend { backend, reason }
                if backend == "Mps" && reason.contains("min_fidelity_estimate")
        ),
        "{dec_err:?}"
    );

    for theta in [2e-10, 2e-7] {
        let mut tiny = Circuit::new(2, 0);
        tiny.add_gate(Gate::H, &[0]);
        tiny.add_gate(Gate::H, &[1]);
        tiny.add_gate(Gate::Rzz(theta), &[0, 1]);

        let unfloored = simulate(&tiny)
            .backend(BackendKind::Mps { max_bond_dim: 1 })
            .seed(SEED)
            .run()
            .unwrap();
        assert!(!unfloored.metadata.is_exact(), "theta={theta}");

        let err = simulate(&tiny)
            .backend(BackendKind::Mps { max_bond_dim: 1 })
            .limits(Limits::new().min_fidelity_estimate(1.0))
            .seed(SEED)
            .run()
            .unwrap_err();
        assert!(
            matches!(
                &err,
                PrismError::IncompatibleBackend { backend, reason }
                    if backend == "Mps"
                        && reason.contains("discarded ")
                        && reason.contains("min_fidelity_estimate floor 1")
            ),
            "theta={theta}: {err:?}"
        );
    }

    let id_spec = ResultSpec::Expectation(Observable {
        factors: vec![ObservableFactor::Identity {
            targets: Targets::All,
        }],
    });
    for bad in [-1e-12, 1.0 + 1e-12, f64::NAN, f64::NEG_INFINITY] {
        let mut bad_limits = Limits::new();
        bad_limits.min_fidelity_estimate = Some(bad);

        let empty_err = simulate(&single_block)
            .limits(bad_limits)
            .seed(SEED)
            .braket_results(&[])
            .unwrap_err();
        assert!(
            matches!(empty_err, PrismError::InvalidParameter { .. }),
            "empty braket_results for {bad}: {empty_err:?}"
        );

        let id_err = simulate(&single_block)
            .limits(bad_limits)
            .seed(SEED)
            .braket_results(std::slice::from_ref(&id_spec))
            .unwrap_err();
        assert!(
            matches!(id_err, PrismError::InvalidParameter { .. }),
            "identity braket_results for {bad}: {id_err:?}"
        );
    }
}
