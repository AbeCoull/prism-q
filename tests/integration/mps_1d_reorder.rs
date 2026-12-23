use num_complex::Complex64;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

use prism_q::circuit::dynamic::{BinaryOp, ClassicalExpr, ClassicalType, DynamicProgramBuilder};
use prism_q::{
    BackendKind, Circuit, Gate, GateFilter, Limits, NoiseBuilder, NoiseChannel, NoiseModel,
    PauliTerm, Query, ResolvedBackend, simulate, simulate_program,
};

const SEED: u64 = 42;

fn shuffled_brickwork(n: usize, depth: usize, seed: u64) -> (Circuit, Circuit, Vec<usize>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut perm: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        let j = rng.random_range(0..=i);
        perm.swap(i, j);
    }
    let mut native = Circuit::new(n, 0);
    let mut shuffled = Circuit::new(n, 0);
    for layer in 0..depth {
        for (q, &pq) in perm.iter().enumerate() {
            let a = rng.random_range(0.1..2.4);
            let b = rng.random_range(0.1..2.4);
            native.add_gate(Gate::Ry(a), &[q]);
            native.add_gate(Gate::Rz(b), &[q]);
            shuffled.add_gate(Gate::Ry(a), &[pq]);
            shuffled.add_gate(Gate::Rz(b), &[pq]);
        }
        let mut q = layer % 2;
        while q + 1 < n {
            native.add_gate(Gate::Cx, &[q, q + 1]);
            shuffled.add_gate(Gate::Cx, &[perm[q], perm[q + 1]]);
            q += 2;
        }
    }
    (native, shuffled, perm)
}

#[test]
fn mps_permuted_1d_brickwork_matches_statevector_and_native_bond() {
    let (native, shuffled, _perm) = shuffled_brickwork(12, 8, 0xDEAD_BEEF);
    let obs = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::x(3), PauliTerm::y(7)],
        vec![PauliTerm::z(11)],
    ];

    let sv = simulate(&shuffled)
        .backend(BackendKind::Statevector)
        .seed(SEED)
        .expectation_values(&obs)
        .unwrap();
    let mps_shuf = simulate(&shuffled)
        .backend(BackendKind::Mps { max_bond_dim: 64 })
        .seed(SEED)
        .expectation_values_reported(&obs)
        .unwrap();
    let mps_nat = simulate(&native)
        .backend(BackendKind::Mps { max_bond_dim: 64 })
        .seed(SEED)
        .expectation_values_reported(&obs)
        .unwrap();

    for (g, w) in mps_shuf.values.iter().zip(&sv) {
        assert!(
            (g - w).abs() < 1e-12,
            "MPS expectation mismatch: {g} vs {w}"
        );
    }
    // Recovered 1D order achieves the same low peak bond dimension as the native 1D chain.
    assert_eq!(mps_shuf.metadata.bond, mps_nat.metadata.bond);

    // Verify probabilities, marginals, and reduced density matrix all unmap logical qubits.
    let sv_p = simulate(&shuffled)
        .backend(BackendKind::Statevector)
        .seed(SEED)
        .run()
        .unwrap()
        .probabilities
        .unwrap()
        .to_vec();
    let mps_p = simulate(&shuffled)
        .backend(BackendKind::Mps { max_bond_dim: 64 })
        .seed(SEED)
        .run()
        .unwrap()
        .probabilities
        .unwrap()
        .to_vec();
    for (g, w) in mps_p.iter().zip(&sv_p) {
        assert!((g - w).abs() < 1e-12);
    }

    let sv_rdm = simulate(&shuffled)
        .backend(BackendKind::Statevector)
        .seed(SEED)
        .reduced_density_matrix(&[2, 9])
        .unwrap();
    let mps_rdm = simulate(&shuffled)
        .backend(BackendKind::Mps { max_bond_dim: 64 })
        .seed(SEED)
        .reduced_density_matrix(&[2, 9])
        .unwrap();
    for (g, w) in mps_rdm.data.iter().zip(&sv_rdm.data) {
        assert!((g - w).norm() < 1e-12);
    }
}

#[test]
fn mpo_permuted_1d_noisy_brickwork_matches_density_matrix() {
    let (_native, shuffled, _perm) = shuffled_brickwork(8, 4, SEED);
    let noise = NoiseModel::uniform_depolarizing(&shuffled, 0.02);
    let obs = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::x(1), PauliTerm::z(5)],
        vec![PauliTerm::y(7)],
    ];

    let dm = simulate(&shuffled)
        .backend(BackendKind::DensityMatrix)
        .noise(&noise)
        .seed(SEED)
        .expectation_values(&obs)
        .unwrap();
    let mpo = simulate(&shuffled)
        .backend(BackendKind::Mpo { max_bond_dim: 64 })
        .noise(&noise)
        .seed(SEED)
        .expectation_values(&obs)
        .unwrap();
    for (g, w) in mpo.iter().zip(&dm) {
        assert!(
            (g - w).abs() < 1e-11,
            "MPO expectation mismatch: {g} vs {w}"
        );
    }

    let dm_m = simulate(&shuffled)
        .backend(BackendKind::DensityMatrix)
        .noise(&noise)
        .seed(SEED)
        .marginals()
        .unwrap();
    let mpo_m = simulate(&shuffled)
        .backend(BackendKind::Mpo { max_bond_dim: 64 })
        .noise(&noise)
        .seed(SEED)
        .marginals()
        .unwrap();
    for (g, w) in mpo_m.marginals.iter().zip(&dm_m.marginals) {
        assert!((g.0 - w.0).abs() < 1e-11 && (g.1 - w.1).abs() < 1e-11);
    }
}

#[test]
fn auto_unlocks_exact_mps_on_permuted_low_bond_1d_chain() {
    // 22q depth-4 brickwork has exact 1D MPS bond <= 4; after permuting qubit indices,
    // 1D order recovery lets Auto recognize the exact low-bond chain for sampling
    // instead of falling back to dense statevector.
    let (_native, shuffled, _perm) = shuffled_brickwork(22, 4, SEED);
    let mut with_meas = shuffled.clone();
    with_meas.num_classical_bits = 22;
    for q in 0..22 {
        with_meas.add_measure(q, q);
    }
    let plan = simulate(&with_meas).plan(Query::Shots(128)).unwrap();
    assert_eq!(plan.backend, ResolvedBackend::Mps);
    assert_eq!(plan.exactness, prism_q::PlannedExactness::Exact);

    // Also verify exact marginal parity on the reordered 22q chain under explicit MPS.
    let mps_res = simulate(&shuffled)
        .backend(BackendKind::Mps { max_bond_dim: 16 })
        .seed(SEED)
        .marginals()
        .unwrap();
    let sv_res = simulate(&shuffled)
        .backend(BackendKind::Statevector)
        .seed(SEED)
        .marginals()
        .unwrap();
    for (g, w) in mps_res.marginals.iter().zip(&sv_res.marginals) {
        assert!((g.0 - w.0).abs() < 1e-11 && (g.1 - w.1).abs() < 1e-11);
    }
    // Exercise shot sampling on Auto too so execution and plan agree.
    let shots = simulate(&with_meas).seed(SEED).shots(32).unwrap();
    assert_eq!(shots.shots.len(), 32);
    assert_eq!(shots.metadata.backend, ResolvedBackend::Mps);
}

fn with_channel(circuit: &Circuit, channel: &NoiseChannel) -> NoiseModel {
    let mut noise = NoiseModel::uniform_depolarizing(circuit, 0.01);
    for event in noise.after_gate.iter_mut().flatten() {
        event.channel = channel.clone();
    }
    noise
}

// No weight on Z keeps the MPS off its projective depolarizing draws, so a trajectory
// takes the branches the statevector takes from the same seed.
fn low_bond_noise() -> [(usize, NoiseChannel); 2] {
    [
        (
            16,
            NoiseChannel::Pauli {
                px: 0.02,
                py: 0.01,
                pz: 0.0,
            },
        ),
        (18, NoiseChannel::AmplitudeDamping { gamma: 0.02 }),
    ]
}

fn chain_observables(perm: &[usize]) -> Vec<Vec<PauliTerm>> {
    let z = perm.iter().map(|&q| vec![PauliTerm::z(q)]);
    let zz = perm
        .windows(2)
        .map(|w| vec![PauliTerm::z(w[0]), PauliTerm::z(w[1])]);
    let xy = perm
        .windows(2)
        .map(|w| vec![PauliTerm::x(w[0]), PauliTerm::y(w[1])]);
    z.chain(zz).chain(xy).collect()
}

fn max_error(got: &[f64], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    got.iter()
        .zip(want)
        .map(|(g, w)| (g - w).abs())
        .fold(0.0, f64::max)
}

#[test]
fn auto_noisy_expectations_on_a_permuted_chain_match_the_statevector() {
    for (n, channel) in low_bond_noise() {
        for perm_seed in [1, 2, 3] {
            let (_, shuffled, perm) = shuffled_brickwork(n, 4, perm_seed);
            let noise = with_channel(&shuffled, &channel);
            let obs = chain_observables(&perm);
            let auto = simulate(&shuffled)
                .noise(&noise)
                .seed(SEED)
                .expectation_values_sampled(&obs, 16)
                .unwrap();
            assert_eq!(auto.metadata.backend, ResolvedBackend::Mps);
            let sv = simulate(&shuffled)
                .backend(BackendKind::Statevector)
                .noise(&noise)
                .seed(SEED)
                .expectation_values_sampled(&obs, 16)
                .unwrap();
            let error = max_error(&auto.values, &sv.values);
            assert!(
                error < 1e-9,
                "{channel:?}, permutation {perm_seed}: error {error}"
            );
        }
    }
}

// The native chain under a wide MPO is the exact mixture. A trailing reset takes the shots
// off the grouped Pauli path.
#[test]
fn auto_noisy_shots_on_a_permuted_chain_match_the_exact_mixture() {
    const SHOTS: usize = 4096;
    for (n, channel) in low_bond_noise() {
        for perm_seed in [1, 2] {
            let (native, shuffled, perm) = shuffled_brickwork(n, 4, perm_seed);
            let native_order: Vec<usize> = (0..n).collect();
            let exact = simulate(&native)
                .backend(BackendKind::Mpo { max_bond_dim: 256 })
                .noise(&with_channel(&native, &channel))
                .seed(SEED)
                .expectation_values(&chain_observables(&native_order)[..2 * n - 1])
                .unwrap();
            for per_shot in [false, true] {
                let mut measured = shuffled.clone();
                measured.num_classical_bits = n;
                for (bit, &q) in perm.iter().enumerate() {
                    measured.add_measure(q, bit);
                }
                if per_shot {
                    measured.add_reset(perm[0]);
                }
                let mut noise = with_channel(&measured, &channel);
                let flip = if per_shot { 0.05 } else { 0.0 };
                noise.with_readout_error(flip, flip);
                let shots = simulate(&measured)
                    .noise(&noise)
                    .seed(SEED)
                    .shots(SHOTS)
                    .unwrap();
                assert_eq!(shots.metadata.backend, ResolvedBackend::Mps);
                let mean = |bits: &[usize]| {
                    let odd = shots
                        .shots
                        .iter()
                        .filter(|shot| bits.iter().filter(|&&b| shot[b]).count() % 2 == 1)
                        .count();
                    (1.0 - 2.0 * odd as f64 / SHOTS as f64)
                        / (1.0 - 2.0 * flip).powi(bits.len() as i32)
                };
                let seen: Vec<f64> = (0..n)
                    .map(|q| mean(&[q]))
                    .chain((1..n).map(|q| mean(&[q - 1, q])))
                    .collect();
                let error = max_error(&seen, &exact);
                let sigma = (1.0 - 2.0 * flip).powi(-2) / (SHOTS as f64).sqrt();
                assert!(
                    error < 5.0 * sigma,
                    "{channel:?}, permutation {perm_seed}, per shot {per_shot}: error {error}"
                );
            }
        }
    }
}

#[test]
fn low_cap_noisy_mps_on_a_permuted_chain_matches_the_density_matrix() {
    const TRAJECTORIES: usize = 16384;
    let channels = [
        NoiseChannel::Depolarizing { p: 0.03 },
        NoiseChannel::AmplitudeDamping { gamma: 0.05 },
    ];
    for channel in channels {
        for perm_seed in 1..=4 {
            let (_, shuffled, perm) = shuffled_brickwork(8, 2, perm_seed);
            let noise = with_channel(&shuffled, &channel);
            let obs = chain_observables(&perm);
            let exact = simulate(&shuffled)
                .backend(BackendKind::DensityMatrix)
                .noise(&noise)
                .seed(SEED)
                .expectation_values(&obs)
                .unwrap();
            let mps = simulate(&shuffled)
                .backend(BackendKind::Mps { max_bond_dim: 2 })
                .noise(&noise)
                .seed(SEED)
                .expectation_values_sampled(&obs, TRAJECTORIES)
                .unwrap();
            let error = max_error(&mps.values, &exact);
            assert!(
                error < 5.0 / (TRAJECTORIES as f64).sqrt(),
                "{channel:?}, permutation {perm_seed}: error {error}"
            );
        }
    }
}

// Each block alone shows only part of the chain.
#[test]
fn noisy_dynamic_program_on_a_permuted_chain_matches_the_statevector() {
    let (n, depth) = (16, 4);
    for perm_seed in [1, 2] {
        let (_, shuffled, perm) = shuffled_brickwork(n, depth, perm_seed);
        let layer = shuffled.instructions.len() / depth;
        let mut builder = DynamicProgramBuilder::new(n, n);
        for (i, chunk) in shuffled.instructions.chunks(layer).enumerate() {
            if i > 0 {
                builder.add_measure(perm[0], 0);
                builder.begin_if(ClassicalExpr::Bit(0));
                builder.add_gate(Gate::X, &[perm[0]]);
                builder.end().unwrap();
            }
            for instruction in chunk {
                builder.add_instruction(instruction.clone());
            }
        }
        for (bit, &q) in perm.iter().enumerate() {
            builder.add_measure(q, bit);
        }
        let program = builder.build().unwrap();
        let rules =
            NoiseBuilder::new().after_gates(GateFilter::all(), low_bond_noise()[0].1.clone());
        let auto = simulate_program(&program)
            .noise(&rules)
            .seed(SEED)
            .shots(256)
            .unwrap();
        assert_eq!(auto.metadata.backend, ResolvedBackend::Mps);
        let sv = simulate_program(&program)
            .backend(BackendKind::Statevector)
            .noise(&rules)
            .seed(SEED)
            .shots(256)
            .unwrap();
        assert_eq!(auto.shots, sv.shots, "permutation {perm_seed}");
    }
}

// Hopping gates conserve charge, which sends the prefix through the symmetric engine.
fn hopping_chain(perm: &[usize]) -> Circuit {
    let mut circuit = Circuit::new(perm.len(), 0);
    for &q in perm.iter().step_by(2) {
        circuit.add_gate(Gate::X, &[q]);
    }
    let (s, c) = 0.7f64.sin_cos();
    let zero = Complex64::new(0.0, 0.0);
    let one = Complex64::new(1.0, 0.0);
    let hop = [
        [one, zero, zero, zero],
        [zero, c.into(), Complex64::new(0.0, s), zero],
        [zero, Complex64::new(0.0, s), c.into(), zero],
        [zero, zero, zero, one],
    ];
    for first in [0, 1] {
        for pair in perm[first..].as_chunks::<2>().0 {
            circuit.add_gate(Gate::Fused2q(Box::new(hop)), pair);
        }
    }
    circuit
}

#[test]
fn charge_conserving_prefix_on_a_permuted_chain_stays_within_the_path_bond() {
    for perm_seed in [1, 2, 3] {
        let (_, _, perm) = shuffled_brickwork(12, 0, perm_seed);
        let circuit = hopping_chain(&perm);
        let obs = chain_observables(&perm);
        let sv = simulate(&circuit)
            .backend(BackendKind::Statevector)
            .seed(SEED)
            .expectation_values(&obs)
            .unwrap();
        let mps = simulate(&circuit)
            .backend(BackendKind::Mps { max_bond_dim: 4 })
            .seed(SEED)
            .expectation_values(&obs)
            .unwrap();
        let error = max_error(&mps, &sv);
        assert!(error < 1e-10, "permutation {perm_seed}: error {error}");
    }
}

#[test]
fn auto_exact_shots_on_a_permuted_charge_conserving_chain_match_the_statevector() {
    const SHOTS: usize = 4096;
    let n = 22;
    for perm_seed in [1, 2] {
        let (_, _, perm) = shuffled_brickwork(n, 0, perm_seed);
        let circuit = hopping_chain(&perm);
        let exact = simulate(&circuit)
            .backend(BackendKind::Statevector)
            .seed(SEED)
            .expectation_values(&chain_observables(&perm)[..n])
            .unwrap();
        let mut measured = circuit;
        measured.num_classical_bits = n;
        for (bit, &q) in perm.iter().enumerate() {
            measured.add_measure(q, bit);
        }
        let plan = simulate(&measured).plan(Query::Shots(SHOTS)).unwrap();
        assert_eq!(plan.backend, ResolvedBackend::Mps);
        assert_eq!(plan.exactness, prism_q::PlannedExactness::Exact);
        let shots = simulate(&measured).seed(SEED).shots(SHOTS).unwrap();
        let seen: Vec<f64> = (0..n)
            .map(|bit| {
                let ones = shots.shots.iter().filter(|shot| shot[bit]).count();
                1.0 - 2.0 * ones as f64 / SHOTS as f64
            })
            .collect();
        let error = max_error(&seen, &exact);
        assert!(
            error < 5.0 / (SHOTS as f64).sqrt(),
            "permutation {perm_seed}: error {error}"
        );
    }
}

#[test]
fn noisy_loop_on_a_low_bond_chain_matches_the_statevector() {
    let n = 16;
    let (native, _, _) = shuffled_brickwork(n, 2, SEED);
    let mut builder = DynamicProgramBuilder::new(n, n);
    let pass = builder.declare("pass", ClassicalType::Uint { width: 4 }, 0i64.into());
    builder.begin_while(
        "layers",
        ClassicalExpr::binary(BinaryOp::Lt, pass.into(), 3i64.into()),
    );
    for instruction in &native.instructions {
        builder.add_instruction(instruction.clone());
    }
    builder.assign(
        pass,
        ClassicalExpr::binary(BinaryOp::Add, pass.into(), 1i64.into()),
    );
    builder.end().unwrap();
    for q in 0..n {
        builder.add_measure(q, q);
    }
    let program = builder.build().unwrap();
    let rules = NoiseBuilder::new().after_gates(GateFilter::all(), low_bond_noise()[0].1.clone());
    let auto = simulate_program(&program)
        .noise(&rules)
        .seed(SEED)
        .shots(64)
        .unwrap();
    let sv = simulate_program(&program)
        .backend(BackendKind::Statevector)
        .noise(&rules)
        .seed(SEED)
        .shots(64)
        .unwrap();
    assert_eq!(auto.shots, sv.shots);
}

// `Rx` inputs mix both X parities while every later gate conserves it.
fn mixed_parity_chain(perm: &[usize], layers: usize) -> Circuit {
    let mut circuit = Circuit::new(perm.len(), 0);
    for (i, &q) in perm.iter().enumerate() {
        circuit.add_gate(Gate::Rx(0.6 + 0.05 * i as f64), &[q]);
    }
    for first in 0..layers {
        for pair in perm[first % 2..].as_chunks::<2>().0 {
            circuit.add_gate(Gate::Rzz(0.9), pair);
        }
        for &q in perm {
            circuit.add_gate(Gate::Rx(0.4), &[q]);
        }
    }
    circuit
}

#[test]
fn auto_exact_shots_on_a_mixed_parity_chain_match_the_statevector() {
    const SHOTS: usize = 4096;
    let n = 20;
    for perm_seed in [0, 1] {
        let perm = match perm_seed {
            0 => (0..n).collect(),
            seed => shuffled_brickwork(n, 0, seed).2,
        };
        for layers in [2, 4] {
            let circuit = mixed_parity_chain(&perm, layers);
            let exact = simulate(&circuit)
                .backend(BackendKind::Statevector)
                .seed(SEED)
                .expectation_values(&chain_observables(&perm)[..n])
                .unwrap();
            let mut measured = circuit;
            measured.num_classical_bits = n;
            for (bit, &q) in perm.iter().enumerate() {
                measured.add_measure(q, bit);
            }
            let shots = simulate(&measured).seed(SEED).shots(SHOTS).unwrap();
            assert_eq!(shots.metadata.backend, ResolvedBackend::Mps);
            assert_eq!(shots.metadata.exactness, prism_q::Exactness::Exact);
            let seen: Vec<f64> = (0..n)
                .map(|bit| {
                    let ones = shots.shots.iter().filter(|shot| shot[bit]).count();
                    1.0 - 2.0 * ones as f64 / SHOTS as f64
                })
                .collect();
            let error = max_error(&seen, &exact);
            assert!(
                error < 5.0 / (SHOTS as f64).sqrt(),
                "permutation {perm_seed} layers {layers}: error {error}"
            );
        }
    }
}

#[test]
fn auto_noisy_expectations_with_a_routed_gate_match_the_statevector() {
    let n = 16;
    let mut circuit = Circuit::new(n, 0);
    for q in 0..n {
        circuit.add_gate(Gate::Ry(1.0 + 0.03 * q as f64), &[q]);
    }
    // Site 4 has three neighbours, so no chain order makes every pair adjacent.
    for (a, b) in [
        (6, 7),
        (10, 11),
        (7, 8),
        (9, 10),
        (3, 4),
        (8, 9),
        (4, 9),
        (9, 10),
        (4, 5),
    ] {
        circuit.add_gate(Gate::Cx, &[a, b]);
        circuit.add_gate(Gate::Ry(0.9), &[a]);
        circuit.add_gate(Gate::Rx(1.0), &[b]);
    }
    let noise = with_channel(
        &circuit,
        &NoiseChannel::Pauli {
            px: 0.0005,
            py: 0.0005,
            pz: 0.0,
        },
    );
    let mut obs = Vec::new();
    for q in 0..n {
        for r in q + 1..n {
            obs.push(vec![PauliTerm::z(q), PauliTerm::z(r)]);
            obs.push(vec![PauliTerm::z(q), PauliTerm::x(r)]);
        }
    }
    let mut measured = circuit.clone();
    measured.num_classical_bits = n;
    for q in 0..n {
        measured.add_measure(q, q);
    }
    let shot_noise = with_channel(
        &measured,
        &NoiseChannel::Pauli {
            px: 0.0005,
            py: 0.0005,
            pz: 0.0,
        },
    );
    let expectations = |kind, limits| {
        simulate(&circuit)
            .backend(kind)
            .limits(limits)
            .noise(&noise)
            .seed(SEED)
            .expectation_values_sampled(&obs, 64)
            .unwrap()
    };
    let shots = |kind, limits| {
        simulate(&measured)
            .backend(kind)
            .limits(limits)
            .noise(&shot_noise)
            .seed(SEED)
            .shots(256)
            .unwrap()
    };
    let exact = expectations(BackendKind::Statevector, Limits::new());
    // A cap of 4 is the bound on the starting order, and routing needs more than that.
    for (limits, backend) in [
        (Limits::new(), ResolvedBackend::Mps),
        (
            Limits::new().auto_mps_bond_dim(4),
            ResolvedBackend::Statevector,
        ),
    ] {
        let auto = expectations(BackendKind::Auto, limits);
        assert_eq!(auto.metadata.backend, backend);
        let error = max_error(&auto.values, &exact.values);
        assert!(error < 1e-10, "{backend:?}: error {error}");

        let auto = shots(BackendKind::Auto, limits);
        assert_eq!(auto.metadata.backend, backend);
        assert_eq!(auto.metadata.exactness, prism_q::Exactness::Exact);
    }
}

// Weak coupling leaves singular values below the MPS threshold, which cuts them.
#[test]
fn auto_noisy_shots_answer_require_exact_when_the_chain_cuts_small_values() {
    let n = 16;
    let mut circuit = Circuit::new(n, n);
    for layer in 0..6 {
        for q in 0..n {
            circuit.add_gate(Gate::Ry(0.7 + 0.05 * q as f64), &[q]);
        }
        for q in (layer % 2..n - 1).step_by(2) {
            circuit.add_gate(Gate::Rzz(1e-3), &[q, q + 1]);
        }
    }
    for q in 0..n {
        circuit.add_measure(q, q);
    }
    let noise = with_channel(
        &circuit,
        &NoiseChannel::Pauli {
            px: 0.0005,
            py: 0.0005,
            pz: 0.0,
        },
    );
    let run = || simulate(&circuit).noise(&noise).seed(SEED);
    let plain = run().shots(64).unwrap();
    assert_eq!(plain.metadata.backend, ResolvedBackend::Mps);
    assert!(!plain.metadata.is_exact());

    let exact = run().require_exact().shots(64).unwrap();
    assert_eq!(exact.metadata.backend, ResolvedBackend::Statevector);
    assert!(exact.metadata.is_exact());
    let counts = run().require_exact().sample_counts(64).unwrap();
    assert!(counts.metadata.is_exact());
}

#[test]
fn noisy_dynamic_program_repeats_on_the_statevector_when_the_chain_truncates() {
    let n = 16;
    let mut builder = DynamicProgramBuilder::new(n, n);
    for q in 0..n {
        builder.add_gate(Gate::Ry(1.0 + 0.03 * q as f64), &[q]);
    }
    for (a, b) in [
        (6, 7),
        (10, 11),
        (7, 8),
        (9, 10),
        (3, 4),
        (8, 9),
        (4, 9),
        (9, 10),
        (4, 5),
    ] {
        builder.add_gate(Gate::Cx, &[a, b]);
        builder.add_gate(Gate::Ry(0.9), &[a]);
        builder.add_gate(Gate::Rx(1.0), &[b]);
    }
    builder.add_measure(3, 0);
    builder.begin_if(ClassicalExpr::Bit(0));
    builder.add_gate(Gate::X, &[4]);
    builder.begin_else().unwrap();
    builder.add_gate(Gate::Ry(0.3), &[9]);
    builder.end().unwrap();
    for q in 0..n {
        builder.add_measure(q, q);
    }
    let program = builder.build().unwrap();
    let rules = NoiseBuilder::new().after_gates(GateFilter::all(), low_bond_noise()[0].1.clone());
    let run = |kind, limits| {
        simulate_program(&program)
            .backend(kind)
            .limits(limits)
            .noise(&rules)
            .seed(SEED)
            .shots(128)
            .unwrap()
    };
    assert_eq!(
        run(BackendKind::Auto, Limits::new()).metadata.backend,
        ResolvedBackend::Mps
    );
    let auto = run(BackendKind::Auto, Limits::new().auto_mps_bond_dim(4));
    let sv = run(BackendKind::Statevector, Limits::new());
    assert_eq!(auto.metadata.backend, ResolvedBackend::Statevector);
    assert_eq!(auto.shots, sv.shots);
}
