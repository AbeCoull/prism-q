use num_complex::Complex64;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

use prism_q::gates::BatchRzzData;
use prism_q::sim::noise::{NoiseChannel, NoiseEvent, NoiseModel};
use prism_q::{
    BackendKind, Circuit, Exactness, Gate, Limits, PauliObservable, PauliTerm, PlannedExactness,
    Query, ResolvedBackend, simulate,
};

const SEED: u64 = 42;

fn grid_edge_layers(rows: usize, cols: usize) -> [Vec<(usize, usize)>; 4] {
    let mut layers = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for r in 0..rows {
        for c in 0..cols {
            let u = r * cols + c;
            if c + 1 < cols {
                layers[c % 2].push((u, u + 1));
            }
            if r + 1 < rows {
                layers[2 + (r % 2)].push((u, u + cols));
            }
        }
    }
    layers
}

fn shallow_grid_circuit(rows: usize, cols: usize, depth: usize, seed: u64) -> Circuit {
    let mut rng = StdRng::seed_from_u64(seed);
    let n = rows * cols;
    let layers = grid_edge_layers(rows, cols);
    let mut c = Circuit::new(n, 0);
    for layer in 0..depth {
        for q in 0..n {
            c.add_gate(Gate::Ry(rng.random_range(0.1..2.5)), &[q]);
            c.add_gate(Gate::Rz(rng.random_range(0.1..2.5)), &[q]);
        }
        for &(a, b) in &layers[layer % 4] {
            c.add_gate(Gate::Cx, &[a, b]);
        }
    }
    for q in 0..n {
        c.add_gate(Gate::Ry(rng.random_range(0.1..2.5)), &[q]);
    }
    c
}

fn zero_statevector(n: usize) -> Vec<Complex64> {
    let mut amps = vec![Complex64::new(0.0, 0.0); 1usize << n];
    amps[0] = Complex64::new(1.0, 0.0);
    amps
}

fn zero_density_matrix(n: usize) -> Vec<Complex64> {
    let dim = 1usize << n;
    let mut rho = vec![Complex64::new(0.0, 0.0); dim * dim];
    rho[0] = Complex64::new(1.0, 0.0);
    rho
}

#[test]
fn noiseless_shallow_grid_compaction_and_clustering_match_oracle() {
    let mut c = shallow_grid_circuit(4, 4, 4, 0xDEAD_BEEF);
    // Append a trailing Clifford layer to exercise Heisenberg peeling + compaction together.
    for q in 0..16 {
        c.add_gate(Gate::H, &[q]);
        c.add_gate(Gate::S, &[q]);
    }
    for q in (0..16).step_by(2) {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }

    let zero = zero_statevector(16);

    // Single and small multi-observable query.
    let local_obs = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::x(5), PauliTerm::y(6)],
        vec![PauliTerm::z(15)],
    ];
    let got = simulate(&c)
        .seed(SEED)
        .expectation_values_reported(&local_obs)
        .unwrap();
    let want = simulate(&c)
        .backend(BackendKind::Statevector)
        .initial_state(&zero)
        .seed(SEED)
        .expectation_values(&local_obs)
        .unwrap();
    for (g, w) in got.values.iter().zip(&want) {
        assert!((g - w).abs() < 1e-13, "expectation mismatch: {g} vs {w}");
    }
    let plan = simulate(&c).plan(Query::Expectation(&local_obs)).unwrap();
    assert_eq!(plan.backend, got.metadata.backend);
    assert_eq!(plan.rule, got.metadata.reason);

    // Weighted PauliObservable below sv_cap: mean, variance, and group_variances must match.
    let ham = PauliObservable::from_terms([
        (0.7, vec![PauliTerm::z(0)]),
        (-0.4, vec![PauliTerm::z(1)]),
        (0.5, vec![PauliTerm::x(0), PauliTerm::z(1)]),
        (0.3, vec![PauliTerm::y(0), PauliTerm::x(1)]),
    ])
    .unwrap();
    let got_ham = simulate(&c)
        .seed(SEED)
        .observable_expectation(&ham)
        .unwrap();
    let want_ham = simulate(&c)
        .backend(BackendKind::Statevector)
        .initial_state(&zero)
        .seed(SEED)
        .observable_expectation(&ham)
        .unwrap();
    assert!(
        (got_ham.mean - want_ham.mean).abs() < 1e-13,
        "mean mismatch: {} vs {}",
        got_ham.mean,
        want_ham.mean
    );
    // Verify variance against direct Statevector run on a single term (peeling allowed)
    // and multiple terms (QWC grouping preserved).
    let direct_no_init = simulate(&c)
        .backend(BackendKind::Statevector)
        .seed(SEED)
        .observable_expectation(&ham)
        .unwrap();
    assert!(direct_no_init.variance.is_some());
    assert!((got_ham.variance.unwrap() - direct_no_init.variance.unwrap()).abs() < 1e-13);

    // Marginals (clustered exact cones).
    let got_marg = simulate(&c).seed(SEED).marginals().unwrap();
    let want_marg = simulate(&c)
        .backend(BackendKind::Statevector)
        .initial_state(&zero)
        .seed(SEED)
        .marginals()
        .unwrap();
    for (q, (g, w)) in got_marg
        .marginals
        .iter()
        .zip(&want_marg.marginals)
        .enumerate()
    {
        assert!(
            (g.0 - w.0).abs() < 1e-13 && (g.1 - w.1).abs() < 1e-13,
            "marginal q{q}: {g:?} vs {w:?}"
        );
    }
    let marg_plan = simulate(&c).plan(Query::Marginals).unwrap();
    assert_eq!(marg_plan.backend, got_marg.metadata.backend);
    assert_eq!(marg_plan.rule, got_marg.metadata.reason);

    // Reduced density matrix (1A compaction).
    let got_rdm = simulate(&c)
        .seed(SEED)
        .reduced_density_matrix(&[5, 6])
        .unwrap();
    let want_rdm = simulate(&c)
        .backend(BackendKind::Statevector)
        .initial_state(&zero)
        .seed(SEED)
        .reduced_density_matrix(&[5, 6])
        .unwrap();
    assert_eq!(got_rdm.qubits, vec![5, 6]);
    for (g, w) in got_rdm.data.iter().zip(&want_rdm.data) {
        assert!((g - w).norm() < 1e-13, "RDM mismatch: {g} vs {w}");
    }
    let rdm_plan = simulate(&c)
        .plan(Query::ReducedDensityMatrix(&[5, 6]))
        .unwrap();
    assert_eq!(rdm_plan.backend, got_rdm.metadata.backend);
    assert_eq!(rdm_plan.rule, got_rdm.metadata.reason);
}

#[test]
fn wide_shallow_grid_exact_auto_past_sv_cap_and_plan_parity() {
    // 32q 3-regular QAOA (p = 2): every local 2-hop cone fits in <= 14 qubits. The tensor
    // network takes it by default; under a peak cap too small for it, clustered exact
    // statevectors do, where approximate MPS would otherwise answer.
    let n = 32usize;
    let mut edges = Vec::new();
    for i in 0..n {
        let j = (i + 1) % n;
        edges.push((i.min(j), i.max(j)));
    }
    for i in 0..(n / 2) {
        let j = (i + 9) % n;
        if i != j && (i + 1) % n != j && (j + 1) % n != i {
            let e = (i.min(j), i.max(j));
            if !edges.contains(&e) {
                edges.push(e);
            }
        }
    }
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::H, &[q]);
    }
    for (gamma, beta) in [(0.41, 0.33), (0.67, 0.52)] {
        for &(a, b) in &edges {
            c.add_gate(Gate::Rzz(gamma), &[a, b]);
        }
        for q in 0..n {
            c.add_gate(Gate::Rx(beta), &[q]);
        }
    }

    let tight = Limits::new().max_statevector_qubits(20);
    let single = vec![vec![PauliTerm::z(0)]];
    let p_single = simulate(&c)
        .limits(tight)
        .require_exact()
        .plan(Query::Expectation(&single))
        .unwrap();
    assert!(p_single.would_fail.is_none(), "{:?}", p_single.would_fail);
    assert_eq!(p_single.exactness, PlannedExactness::Exact);
    let r_single = simulate(&c)
        .limits(tight)
        .require_exact()
        .seed(SEED)
        .expectation_values_reported(&single)
        .unwrap();
    assert_eq!(r_single.metadata.backend, p_single.backend);
    assert_eq!(r_single.metadata.reason, p_single.rule);
    assert_eq!(r_single.metadata.exactness, Exactness::Exact);

    // Full MaxCut Hamiltonian (all 2q ZZ edges).
    let terms: Vec<(f64, Vec<PauliTerm>)> = edges
        .iter()
        .map(|&(a, b)| (-0.5, vec![PauliTerm::z(a), PauliTerm::z(b)]))
        .collect();
    let ham = PauliObservable::from_terms(terms).unwrap();
    let r_tensor = simulate(&c)
        .limits(tight)
        .require_exact()
        .seed(SEED)
        .observable_expectation(&ham)
        .unwrap();
    assert_eq!(r_tensor.metadata.backend, ResolvedBackend::TensorNetwork);

    let tight = tight.max_tn_peak_qubits(4);
    let p_ham = simulate(&c)
        .limits(tight)
        .require_exact()
        .plan(Query::Observable(&ham))
        .unwrap();
    assert!(p_ham.would_fail.is_none(), "{:?}", p_ham.would_fail);
    assert_eq!(p_ham.backend, ResolvedBackend::Statevector);
    assert_eq!(p_ham.exactness, PlannedExactness::Exact);
    let r_ham = simulate(&c)
        .limits(tight)
        .require_exact()
        .seed(SEED)
        .observable_expectation(&ham)
        .unwrap();
    assert_eq!(r_ham.metadata.backend, p_ham.backend);
    assert_eq!(r_ham.metadata.reason, p_ham.rule);
    assert!(
        (r_ham.mean - r_tensor.mean).abs() < 1e-10,
        "clusters {} against tensor network {}",
        r_ham.mean,
        r_tensor.mean
    );

    let p_marg = simulate(&c)
        .limits(tight)
        .require_exact()
        .plan(Query::Marginals)
        .unwrap();
    assert!(p_marg.would_fail.is_none());
    let r_marg = simulate(&c)
        .limits(tight)
        .require_exact()
        .seed(SEED)
        .marginals()
        .unwrap();
    assert_eq!(r_marg.marginals.len(), n);
    assert_eq!(r_marg.metadata.backend, p_marg.backend);

    let p_rdm = simulate(&c)
        .limits(tight)
        .require_exact()
        .plan(Query::ReducedDensityMatrix(&[0, 1]))
        .unwrap();
    assert!(p_rdm.would_fail.is_none());
    let r_rdm = simulate(&c)
        .limits(tight)
        .require_exact()
        .seed(SEED)
        .reduced_density_matrix(&[0, 1])
        .unwrap();
    assert_eq!(r_rdm.qubits, vec![0, 1]);
    assert_eq!(r_rdm.data.len(), 16);
    assert_eq!(r_rdm.metadata.backend, p_rdm.backend);
}

#[test]
fn noisy_compaction_and_lift_past_dm_cap_match_oracle() {
    // 8q noisy circuit with mixed Pauli + AmplitudeDamping + ThermalRelaxation + Kraus2q.
    let mut c = shallow_grid_circuit(2, 4, 4, SEED);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    let mut nm = NoiseModel {
        after_gate: vec![Vec::new(); c.instructions.len()],
        readout: Vec::new(),
    };
    for idx in 0..c.instructions.len() {
        if let prism_q::Instruction::Gate { targets, .. } = &c.instructions[idx] {
            if targets.len() == 1 {
                let q = targets[0];
                let ch = match q % 4 {
                    0 => NoiseChannel::Depolarizing { p: 0.03 },
                    1 => NoiseChannel::AmplitudeDamping { gamma: 0.04 },
                    2 => NoiseChannel::PhaseDamping { gamma: 0.05 },
                    _ => NoiseChannel::ThermalRelaxation {
                        t1: 50.0,
                        t2: 30.0,
                        gate_time: 1.0,
                        excited_population: 0.05,
                    },
                };
                nm.after_gate[idx].push(NoiseEvent {
                    channel: ch,
                    qubits: vec![q].into(),
                });
            } else if targets.len() == 2 {
                nm.after_gate[idx].push(NoiseEvent {
                    channel: NoiseChannel::TwoQubitDepolarizing { p: 0.02 },
                    qubits: targets.to_vec().into(),
                });
            }
        }
    }
    // Add a Kraus2q channel straddling the boundary on (0, 7) and AmplitudeDamping after CX on q1.
    let p = 0.1_f64;
    let mut k0 = [[Complex64::new(0.0, 0.0); 4]; 4];
    let mut k1 = [[Complex64::new(0.0, 0.0); 4]; 4];
    for (i, row) in k0.iter_mut().enumerate() {
        row[i] = Complex64::new((1.0 - p).sqrt(), 0.0);
    }
    k1[0][3] = Complex64::new(p.sqrt(), 0.0);
    k1[1][2] = Complex64::new(p.sqrt(), 0.0);
    k1[2][1] = Complex64::new(p.sqrt(), 0.0);
    k1[3][0] = Complex64::new(p.sqrt(), 0.0);
    let mid = c.instructions.len() / 2;
    nm.after_gate[mid].push(NoiseEvent {
        channel: NoiseChannel::Kraus2q {
            kraus: vec![k0, k1],
        },
        qubits: vec![0, 7].into(),
    });
    let last = c.instructions.len() - 1;
    nm.after_gate[last].push(NoiseEvent {
        channel: NoiseChannel::AmplitudeDamping { gamma: 0.08 },
        qubits: vec![1].into(),
    });

    let rho0 = zero_density_matrix(8);
    let obs = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::x(1), PauliTerm::z(2)],
        vec![PauliTerm::y(6)],
    ];
    let got = simulate(&c)
        .backend(BackendKind::DensityMatrix)
        .noise(&nm)
        .seed(SEED)
        .expectation_values(&obs)
        .unwrap();
    let want = simulate(&c)
        .backend(BackendKind::DensityMatrix)
        .noise(&nm)
        .initial_density_matrix(&rho0)
        .seed(SEED)
        .expectation_values(&obs)
        .unwrap();
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() < 1e-13, "noisy exp mismatch: {g} vs {w}");
    }

    let got_m = simulate(&c)
        .backend(BackendKind::DensityMatrix)
        .noise(&nm)
        .seed(SEED)
        .marginals()
        .unwrap();
    let want_m = simulate(&c)
        .backend(BackendKind::DensityMatrix)
        .noise(&nm)
        .initial_density_matrix(&rho0)
        .seed(SEED)
        .marginals()
        .unwrap();
    for (g, w) in got_m.marginals.iter().zip(&want_m.marginals) {
        assert!((g.0 - w.0).abs() < 1e-13 && (g.1 - w.1).abs() < 1e-13);
    }

    let got_rdm = simulate(&c)
        .backend(BackendKind::DensityMatrix)
        .noise(&nm)
        .seed(SEED)
        .reduced_density_matrix(&[1, 2])
        .unwrap();
    let want_rdm = simulate(&c)
        .backend(BackendKind::DensityMatrix)
        .noise(&nm)
        .initial_density_matrix(&rho0)
        .seed(SEED)
        .reduced_density_matrix(&[1, 2])
        .unwrap();
    for (g, w) in got_rdm.data.iter().zip(&want_rdm.data) {
        assert!((g - w).norm() < 1e-13);
    }

    // 16q shallow noisy circuit past dm_cap (capped tightly to 10 qubits): exact DM lift.
    let c16 = shallow_grid_circuit(4, 4, 4, 0xDEAD_BEEF);
    let mut nm16 = NoiseModel {
        after_gate: vec![Vec::new(); c16.instructions.len()],
        readout: Vec::new(),
    };
    for idx in 0..c16.instructions.len() {
        if let prism_q::Instruction::Gate { targets, .. } = &c16.instructions[idx] {
            if targets.len() == 1 {
                nm16.after_gate[idx].push(NoiseEvent {
                    channel: NoiseChannel::Depolarizing { p: 0.01 },
                    qubits: vec![targets[0]].into(),
                });
            } else if targets.len() == 2 {
                nm16.after_gate[idx].push(NoiseEvent {
                    channel: NoiseChannel::TwoQubitDepolarizing { p: 0.02 },
                    qubits: targets.to_vec().into(),
                });
            }
        }
    }
    let tight = Limits::new().max_density_matrix_qubits(10);
    let obs16 = vec![vec![PauliTerm::z(0)]];
    let plan16 = simulate(&c16)
        .backend(BackendKind::DensityMatrix)
        .noise(&nm16)
        .limits(tight)
        .require_exact()
        .plan(Query::Expectation(&obs16))
        .unwrap();
    assert!(plan16.would_fail.is_none(), "{:?}", plan16.would_fail);
    assert_eq!(plan16.backend, ResolvedBackend::DensityMatrix);

    let res16 = simulate(&c16)
        .backend(BackendKind::DensityMatrix)
        .noise(&nm16)
        .limits(tight)
        .require_exact()
        .seed(SEED)
        .expectation_values_reported(&obs16)
        .unwrap();
    assert_eq!(res16.metadata.backend, ResolvedBackend::DensityMatrix);
    assert_eq!(res16.metadata.exactness, Exactness::Exact);
    assert!(res16.values[0].abs() <= 1.0 + 1e-12);
}

#[test]
fn entangled_initial_state_bypasses_compaction() {
    // 12q circuit with gates only on q11, initialized to a Bell pair on (0, 11):
    // tracing out q1..q11 must leave q0 maximally mixed (compacting away q11 would be wrong).
    let n = 12;
    let mut amps = vec![Complex64::new(0.0, 0.0); 1usize << n];
    let inv = std::f64::consts::FRAC_1_SQRT_2;
    amps[0] = Complex64::new(inv, 0.0);
    amps[(1 << 0) | (1 << 11)] = Complex64::new(inv, 0.0);

    let mut c = Circuit::new(n, 0);
    c.add_gate(Gate::Ry(0.8), &[11]);
    c.add_gate(Gate::Cx, &[10, 11]);

    let rdm0 = simulate(&c)
        .initial_state(&amps)
        .seed(SEED)
        .reduced_density_matrix(&[0])
        .unwrap();
    // Tracing out q1..q11 from an entangled pair leaves maximally mixed q0 (0.5, 0.5).
    assert!((rdm0.data[0].re - 0.5).abs() < 1e-13);
    assert!((rdm0.data[3].re - 0.5).abs() < 1e-13);
    assert!(rdm0.data[1].norm() < 1e-13);
}

#[test]
fn reset_pauli_rot_and_batch_rzz_match_oracle() {
    let n = 12;
    let mut c = Circuit::new(n, 0);
    c.add_gate(Gate::Ry(0.7), &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(
        Gate::BatchRzz(Box::new(BatchRzzData::new(vec![
            (0, 1, 0.3),
            (2, 3, 0.5),
            (4, 5, 0.7),
        ]))),
        &[0, 1, 2, 3, 4, 5],
    );
    c.add_pauli_rotation(0.45, &[PauliTerm::x(0), PauliTerm::y(2), PauliTerm::z(3)]);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::SX, &[1]);
    c.add_gate(Gate::Swap, &[0, 1]);

    let zero = zero_statevector(n);
    let obs = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::y(1), PauliTerm::x(2)],
    ];
    let got = simulate(&c).seed(SEED).expectation_values(&obs).unwrap();
    let want = simulate(&c)
        .backend(BackendKind::Statevector)
        .initial_state(&zero)
        .seed(SEED)
        .expectation_values(&obs)
        .unwrap();
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() < 1e-13, "{g} vs {w}");
    }

    // Reset channel on DensityMatrix (8q).
    let mut cr = Circuit::new(8, 0);
    cr.add_gate(Gate::Ry(0.9), &[0]);
    cr.add_gate(Gate::Cx, &[0, 1]);
    cr.add_gate(Gate::Cx, &[1, 2]);
    cr.add_reset(0);
    cr.add_gate(Gate::Ry(0.4), &[0]);
    let rho0 = zero_density_matrix(8);
    let obs_r = vec![vec![PauliTerm::z(0)], vec![PauliTerm::z(1)]];
    let got_r = simulate(&cr)
        .backend(BackendKind::DensityMatrix)
        .seed(SEED)
        .expectation_values(&obs_r)
        .unwrap();
    let want_r = simulate(&cr)
        .backend(BackendKind::DensityMatrix)
        .initial_density_matrix(&rho0)
        .seed(SEED)
        .expectation_values(&obs_r)
        .unwrap();
    for (g, w) in got_r.iter().zip(&want_r) {
        assert!((g - w).abs() < 1e-13, "reset mismatch: {g} vs {w}");
    }
}

#[test]
fn constant_collapsed_observable_matches_plan_and_execution() {
    let mut c = Circuit::new(12, 0);
    // Entangle qubits 2..12 with non-Clifford rotations, while qubit 0 only gets X.
    for q in 2..12 {
        c.add_gate(Gate::Ry(0.6), &[q]);
    }
    for q in 2..11 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    c.add_gate(Gate::X, &[0]);

    let obs = vec![vec![PauliTerm::z(0)]];
    let plan = simulate(&c).plan(Query::Expectation(&obs)).unwrap();
    let res = simulate(&c)
        .seed(SEED)
        .expectation_values_reported(&obs)
        .unwrap();
    assert_eq!(plan.backend, res.metadata.backend);
    assert_eq!(plan.rule, res.metadata.reason);
    assert!((res.values[0] - (-1.0)).abs() < 1e-14);
}
