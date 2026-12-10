use num_complex::Complex64;

use super::*;
use crate::backend::density_matrix::DensityMatrixBackend;
use crate::circuit::Circuit;
use crate::gates::Gate;
use crate::pauli::PauliTerm;
use crate::sim::noise::{GateFilter, NoiseBuilder, NoiseChannel};
use crate::sim::{BackendKind, PauliObservable, ResolvedBackend, simulate};

fn tfim_brickwork(n: usize, depth: usize) -> Circuit {
    let mut c = Circuit::new(n, n);
    for layer in 0..depth {
        for q in 0..n {
            c.add_gate(Gate::Rx(0.37 + 0.05 * ((q + layer) % 5) as f64), &[q]);
            c.add_gate(Gate::Rz(0.21 + 0.03 * (q % 3) as f64), &[q]);
        }
        let start = layer % 2;
        for q in (start..n - 1).step_by(2) {
            c.add_gate(Gate::Rzz(0.45), &[q, q + 1]);
            c.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    for q in 0..n {
        c.add_measure(q, q);
    }
    c
}

#[test]
fn mpo_noiseless_matches_density_matrix_for_probabilities_expectations_rdm_and_purity() {
    let n = 5;
    let mut c = Circuit::new(n, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Ry(0.6), &[1]);
    c.add_gate(Gate::Cx, &[0, 3]); // non-adjacent SWAP routing
    c.add_gate(Gate::Rzz(0.8), &[1, 4]);
    c.add_gate(Gate::T, &[2]);
    c.add_gate(Gate::Cx, &[2, 0]);
    c.add_gate(Gate::S, &[3]);
    c.add_gate(Gate::Swap, &[1, 2]);
    c.add_gate(
        Gate::Mcu(Box::new(crate::gates::McuData::new(
            Gate::X.matrix_2x2(),
            2,
        ))),
        &[0, 1, 4],
    );

    let mut dm = DensityMatrixBackend::new(42);
    dm.init(n, 0).unwrap();
    dm.apply_instructions(&c.instructions).unwrap();

    let mut mpo = MpoBackend::new(42, 64);
    mpo.init(n, 0).unwrap();
    mpo.apply_instructions(&c.instructions).unwrap();

    assert!((mpo.trace() - 1.0).abs() < 1e-11, "trace {}", mpo.trace());
    assert!(
        (mpo.purity() - 1.0).abs() < 1e-11,
        "purity {}",
        mpo.purity()
    );
    assert_eq!(mpo.exactness(), Exactness::Exact);

    let dm_probs = dm.probabilities().unwrap();
    let mpo_probs = mpo.probabilities().unwrap();
    for (i, (&d, &m)) in dm_probs.iter().zip(&mpo_probs).enumerate() {
        assert!((d - m).abs() < 1e-10, "prob[{i}]: dm {d} vs mpo {m}");
    }

    let obs = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::x(0), PauliTerm::y(3)],
        vec![PauliTerm::z(1), PauliTerm::z(4)],
        vec![PauliTerm::x(0), PauliTerm::y(2), PauliTerm::z(4)],
    ];
    let dm_exp = dm.pauli_expectations(&obs).unwrap();
    let mpo_exp = mpo.pauli_expectations(&obs).unwrap();
    for (i, (&d, &m)) in dm_exp.iter().zip(&mpo_exp).enumerate() {
        assert!((d - m).abs() < 1e-10, "exp[{i}]: dm {d} vs mpo {m}");
    }

    let dm_rdm = dm.reduced_density_matrix(&[3, 1]).unwrap();
    let mpo_rdm = mpo.reduced_density_matrix(&[3, 1]).unwrap();
    for (i, (&d, &m)) in dm_rdm.iter().zip(&mpo_rdm).enumerate() {
        assert!((d - m).norm() < 1e-10, "rdm[{i}]: dm {d} vs mpo {m}");
    }
}

#[test]
fn mpo_noisy_all_memoryless_channels_match_density_matrix_exact() {
    let n = 6;
    let mut c = tfim_brickwork(n, 4);
    // Insert a non-adjacent 2q gate and a reset before terminal measurements.
    let meas_start = c.instructions.len() - n;
    c.instructions.insert(
        meas_start,
        Instruction::Gate {
            gate: Gate::Cx,
            targets: smallvec::smallvec![0, 5],
        },
    );
    c.instructions
        .insert(meas_start + 1, Instruction::Reset { qubit: 2 });

    // Custom 1q Kraus (amplitude + phase damping mix) and custom 2q Kraus (ZZ dephasing).
    let p_k = 0.08_f64;
    let id2 = [
        [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
        [Complex64::new(0.0, 0.0), Complex64::new(1.0, 0.0)],
    ];
    let z2 = [
        [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
        [Complex64::new(0.0, 0.0), Complex64::new(-1.0, 0.0)],
    ];
    let custom_1q = vec![
        [
            [id2[0][0] * (1.0 - p_k).sqrt(), Complex64::new(0.0, 0.0)],
            [Complex64::new(0.0, 0.0), id2[1][1] * (1.0 - p_k).sqrt()],
        ],
        [
            [z2[0][0] * p_k.sqrt(), Complex64::new(0.0, 0.0)],
            [Complex64::new(0.0, 0.0), z2[1][1] * p_k.sqrt()],
        ],
    ];

    let mut k0 = [[Complex64::new(0.0, 0.0); 4]; 4];
    let mut k1 = [[Complex64::new(0.0, 0.0); 4]; 4];
    let a = (1.0_f64 - 0.05).sqrt();
    let b = 0.05_f64.sqrt();
    for i in 0..4 {
        k0[i][i] = Complex64::new(a, 0.0);
        let sign = if i == 0 || i == 3 { 1.0 } else { -1.0 };
        k1[i][i] = Complex64::new(sign * b, 0.0);
    }

    let noise = NoiseBuilder::new()
        .after_gates(
            GateFilter::all().named("rx"),
            NoiseChannel::AmplitudeDamping { gamma: 0.06 },
        )
        .after_gates(
            GateFilter::all().named("rz"),
            NoiseChannel::ThermalRelaxation {
                t1: 50.0,
                t2: 35.0,
                gate_time: 1.5,
                excited_population: 0.12,
            },
        )
        .after_gates_joint(
            GateFilter::all().named("rzz"),
            NoiseChannel::TwoQubitDepolarizing { p: 0.04 },
        )
        .after_gates_joint(
            GateFilter::all().named("cx"),
            NoiseChannel::Kraus2q {
                kraus: vec![k0, k1],
            },
        )
        .after_gates(
            GateFilter::all().named("rx"),
            NoiseChannel::Custom { kraus: custom_1q },
        )
        .build(&c)
        .unwrap();

    // Unitary-only copy for expectation_values (which rejects Measure instructions).
    let mut c_unitary = c.clone();
    c_unitary.instructions.truncate(c.instructions.len() - n);
    let noise_u = NoiseBuilder::new()
        .after_gates(
            GateFilter::all().named("rx"),
            NoiseChannel::AmplitudeDamping { gamma: 0.06 },
        )
        .after_gates(
            GateFilter::all().named("rz"),
            NoiseChannel::ThermalRelaxation {
                t1: 50.0,
                t2: 35.0,
                gate_time: 1.5,
                excited_population: 0.12,
            },
        )
        .after_gates_joint(
            GateFilter::all().named("rzz"),
            NoiseChannel::TwoQubitDepolarizing { p: 0.04 },
        )
        .after_gates_joint(
            GateFilter::all().named("cx"),
            NoiseChannel::Kraus2q {
                kraus: vec![k0, k1],
            },
        )
        .build(&c_unitary)
        .unwrap();

    let obs = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::x(1), PauliTerm::z(2)],
        vec![PauliTerm::y(3), PauliTerm::y(4)],
        vec![PauliTerm::z(0), PauliTerm::z(5)],
    ];

    let dm_res = simulate(&c_unitary)
        .backend(BackendKind::DensityMatrix)
        .noise(&noise_u)
        .seed(42)
        .expectation_values_reported(&obs)
        .unwrap();
    let mpo_res = simulate(&c_unitary)
        .backend(BackendKind::Mpo { max_bond_dim: 256 })
        .noise(&noise_u)
        .seed(42)
        .expectation_values_reported(&obs)
        .unwrap();

    assert_eq!(mpo_res.metadata.backend, ResolvedBackend::Mpo);
    for (i, (&d, &m)) in dm_res.values.iter().zip(&mpo_res.values).enumerate() {
        assert!((d - m).abs() < 1e-10, "noisy exp[{i}]: dm {d} vs mpo {m}");
    }

    // Marginals, probabilities, and RDM on full circuit with Custom + Reset + terminal Measure.
    let dm_marg = simulate(&c)
        .backend(BackendKind::DensityMatrix)
        .noise(&noise)
        .seed(42)
        .marginals()
        .unwrap();
    let mpo_marg = simulate(&c)
        .backend(BackendKind::Mpo { max_bond_dim: 256 })
        .noise(&noise)
        .seed(42)
        .marginals()
        .unwrap();
    assert_eq!(mpo_marg.metadata.backend, ResolvedBackend::Mpo);
    for (q, (&(d0, d1), &(m0, m1))) in dm_marg
        .marginals
        .iter()
        .zip(&mpo_marg.marginals)
        .enumerate()
    {
        assert!(
            (d0 - m0).abs() < 1e-10 && (d1 - m1).abs() < 1e-10,
            "marginal q{q}: dm ({d0},{d1}) vs mpo ({m0},{m1})"
        );
    }

    let dm_run = simulate(&c)
        .backend(BackendKind::DensityMatrix)
        .noise(&noise)
        .seed(42)
        .run()
        .unwrap();
    let mpo_run = simulate(&c)
        .backend(BackendKind::Mpo { max_bond_dim: 256 })
        .noise(&noise)
        .seed(42)
        .run()
        .unwrap();
    let dm_p = dm_run.probabilities.unwrap().to_vec();
    let mpo_p = mpo_run.probabilities.unwrap().to_vec();
    for (i, (&d, &m)) in dm_p.iter().zip(&mpo_p).enumerate() {
        assert!((d - m).abs() < 1e-10, "noisy prob[{i}]: dm {d} vs mpo {m}");
    }

    // Verify purity matches DensityMatrix.
    let mut mpo_direct = MpoBackend::new(42, 256);
    mpo_direct.evolve_with_noise(&c, Some(&noise)).unwrap();
    let dm_direct = crate::sim::noise::evolve_density_matrix(
        &BackendKind::DensityMatrix,
        &c,
        Some(&noise),
        None,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    assert!((mpo_direct.purity() - dm_direct.purity()).abs() < 1e-10);
    assert!(mpo_direct.purity() < 1.0 && mpo_direct.purity() > 0.0);

    // Weighted observable check.
    let mut h = PauliObservable::new();
    h.add_term(0.5, vec![PauliTerm::z(0), PauliTerm::z(5)])
        .unwrap();
    h.add_term(-0.3, vec![PauliTerm::x(1)]).unwrap();
    let dm_h = simulate(&c_unitary)
        .backend(BackendKind::DensityMatrix)
        .noise(&noise_u)
        .seed(42)
        .observable_expectation(&h)
        .unwrap();
    let mpo_h = simulate(&c_unitary)
        .backend(BackendKind::Mpo { max_bond_dim: 256 })
        .noise(&noise_u)
        .seed(42)
        .observable_expectation(&h)
        .unwrap();
    assert!((dm_h.mean - mpo_h.mean).abs() < 1e-10);
}

#[test]
fn mpo_noisy_shots_and_readout_match_density_matrix_distribution() {
    let n = 4;
    let c = tfim_brickwork(n, 3);
    let noise = NoiseBuilder::new()
        .after_gates(
            GateFilter::all().arity(1),
            NoiseChannel::Depolarizing { p: 0.05 },
        )
        .after_gates_joint(
            GateFilter::all().arity(2),
            NoiseChannel::TwoQubitDepolarizing { p: 0.08 },
        )
        .readout_error(0, 0.05, 0.03)
        .build(&c)
        .unwrap();

    let shots = 4000;
    let dm_shots = simulate(&c)
        .backend(BackendKind::DensityMatrix)
        .noise(&noise)
        .seed(42)
        .shots(shots)
        .unwrap();
    let mpo_shots = simulate(&c)
        .backend(BackendKind::Mpo { max_bond_dim: 64 })
        .noise(&noise)
        .seed(42)
        .shots(shots)
        .unwrap();
    assert_eq!(mpo_shots.metadata.backend, ResolvedBackend::Mpo);

    for q in 0..n {
        let f_dm = dm_shots.shots.iter().filter(|s| s[q]).count() as f64 / shots as f64;
        let f_mpo = mpo_shots.shots.iter().filter(|s| s[q]).count() as f64 / shots as f64;
        assert!(
            (f_dm - f_mpo).abs() < 0.04,
            "q{q}: dm freq {f_dm:.3} vs mpo freq {f_mpo:.3}"
        );
    }
}

#[test]
fn mpo_scales_past_density_matrix_ceiling_at_20_qubits_and_matches_pauli_path() {
    let n = 20;
    let mut c = Circuit::new(n, 0);
    for layer in 0..4 {
        for q in 0..n {
            c.add_gate(Gate::Rx(0.35), &[q]);
        }
        let start = layer % 2;
        for q in (start..n - 1).step_by(2) {
            c.add_gate(Gate::Rzz(0.3), &[q, q + 1]);
        }
    }
    let noise = NoiseBuilder::new()
        .after_gates(
            GateFilter::all().arity(1),
            NoiseChannel::AmplitudeDamping { gamma: 0.03 },
        )
        .after_gates_joint(
            GateFilter::all().arity(2),
            NoiseChannel::TwoQubitDepolarizing { p: 0.03 },
        )
        .build(&c)
        .unwrap();

    let obs = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::z(9), PauliTerm::z(10)],
        vec![PauliTerm::x(10)],
    ];

    let mpo_res = simulate(&c)
        .backend(BackendKind::Mpo { max_bond_dim: 48 })
        .noise(&noise)
        .seed(42)
        .expectation_values_reported(&obs)
        .unwrap();
    let pp_res = simulate(&c)
        .backend(BackendKind::PauliPath {
            epsilon: 1e-6,
            max_terms: 65_536,
        })
        .noise(&noise)
        .seed(42)
        .expectation_values_reported(&obs)
        .unwrap();

    assert_eq!(mpo_res.metadata.backend, ResolvedBackend::Mpo);
    let bond = mpo_res.metadata.bond.expect("MPO stamps bond report");
    assert!(bond.peak <= 48 && bond.cap == 48);
    for (i, (&m, &p)) in mpo_res.values.iter().zip(&pp_res.values).enumerate() {
        assert!(
            (m - p).abs() < 1e-4,
            "20q obs[{i}]: mpo {m} vs pauli_path {p}"
        );
    }

    // Marginals and shots also succeed cleanly at 20 qubits without dense 2^20 allocation.
    let marg = simulate(&c)
        .backend(BackendKind::Mpo { max_bond_dim: 48 })
        .noise(&noise)
        .seed(42)
        .marginals()
        .unwrap();
    assert_eq!(marg.marginals.len(), n);
    for (q, &(p0, p1)) in marg.marginals.iter().enumerate() {
        assert!((p0 + p1 - 1.0).abs() < 1e-12, "q{q}: {p0}+{p1}");
    }
}

#[test]
fn mpo_plan_matches_execution_and_rejects_unsupported_inputs() {
    let c = tfim_brickwork(4, 2);
    let noise = NoiseBuilder::new()
        .after_gates(
            GateFilter::all().arity(1),
            NoiseChannel::Depolarizing { p: 0.02 },
        )
        .build(&c)
        .unwrap();

    let plan = simulate(&c)
        .backend(BackendKind::Mpo { max_bond_dim: 32 })
        .noise(&noise)
        .plan(crate::sim::Query::Marginals)
        .unwrap();
    assert_eq!(plan.backend, ResolvedBackend::Mpo);
    assert!(plan.would_fail.is_none());

    // max_bond_dim == 0 rejected.
    assert!(matches!(
        simulate(&c)
            .backend(BackendKind::Mpo { max_bond_dim: 0 })
            .seed(42)
            .marginals(),
        Err(PrismError::InvalidParameter { .. })
    ));

    // Leakage rejected.
    let leaky = NoiseBuilder::new()
        .after_gates(
            GateFilter::all().arity(1),
            NoiseChannel::Leakage { p: 0.01 },
        )
        .build(&c)
        .unwrap();
    assert!(matches!(
        simulate(&c)
            .backend(BackendKind::Mpo { max_bond_dim: 32 })
            .noise(&leaky)
            .seed(42)
            .marginals(),
        Err(PrismError::IncompatibleBackend { .. })
    ));
}

#[test]
fn mpo_high_bond_blas3_qr_and_gram_evd_match_density_matrix_and_svd() {
    // 8-qubit noisy brickwork at depth 8 pushes intermediate bonds above 16-32
    // (4*bl * 4*br >= 4096), exercising CholeskyQR2, shifted-Cholesky full-rank
    // bypass, and one-sided symmetric Gram-EVD.
    let n = 8;
    let c = crate::circuits::brickwork_circuit(n, 8, 0xDEAD_BEEF);
    let noise = NoiseBuilder::new()
        .after_gates(GateFilter::all(), NoiseChannel::Depolarizing { p: 0.015 })
        .after_gates(
            GateFilter::all(),
            NoiseChannel::AmplitudeDamping { gamma: 0.01 },
        )
        .build(&c)
        .unwrap();
    let obs = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::z(3), PauliTerm::z(4)],
        vec![PauliTerm::x(2), PauliTerm::y(5)],
    ];

    let dm_exp = simulate(&c)
        .backend(BackendKind::DensityMatrix)
        .noise(&noise)
        .seed(42)
        .expectation_values(&obs)
        .unwrap();

    // High bond cap (256): exact match against DensityMatrix (exercises CholeskyQR2
    // and full-rank bypass).
    let mpo_exact = simulate(&c)
        .backend(BackendKind::Mpo { max_bond_dim: 256 })
        .noise(&noise)
        .seed(42)
        .expectation_values_reported(&obs)
        .unwrap();
    for (i, (&d, &m)) in dm_exp.iter().zip(&mpo_exact.values).enumerate() {
        assert!((d - m).abs() < 1e-9, "exact obs[{i}]: dm={d} mpo={m}");
    }

    // Truncated bond cap (24): exercises one-sided Gram-EVD on 4*24 x 4*24 = 9216 cuts.
    let mut mpo_trunc = MpoBackend::new(42, 24);
    mpo_trunc.evolve_with_noise(&c, Some(&noise)).unwrap();
    assert!(
        (mpo_trunc.trace() - 1.0).abs() < 1e-2,
        "trace={}",
        mpo_trunc.trace()
    );
    assert!(mpo_trunc.bond_high_water >= 24);
    let trunc_vals = mpo_trunc.pauli_expectations(&obs).unwrap();
    for (i, (&d, &m)) in dm_exp.iter().zip(&trunc_vals).enumerate() {
        assert!(
            (d - m).abs() < 5e-2,
            "truncated obs[{i}]: dm={d} mpo_b24={m}"
        );
    }
}

#[cfg(feature = "parallel")]
#[test]
fn mpo_gram_evd_matches_faer_svd_on_random_real_matrix() {
    use crate::backend::mps::WeightSide;
    use rand::RngExt;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    let mut rng = ChaCha8Rng::seed_from_u64(42);
    // Test square (both WeightSide directions) and rectangular (m > n and m < n)
    // full-rank real matrices so both branches of try_gram_evd_factor_real and
    // write_gram_evd_sites_real are pinned against faer SVD.
    for (m, n, chi, preferred_weight) in [
        (96usize, 96usize, 24usize, WeightSide::Right),
        (96, 96, 24, WeightSide::Left),
        (120, 80, 20, WeightSide::Right),
        (80, 120, 20, WeightSide::Left),
    ] {
        let mut a = vec![0.0f64; m * n];
        for c in 0..n {
            for r in 0..m {
                a[c * m + r] = rng.random_range(-1.0..1.0);
            }
        }

        let mut ws_gram = linalg::RealSvdWorkspace::default();
        let (chi_g, weight_g) = linalg::try_gram_evd_factor_real(
            &mut ws_gram,
            &a,
            (m, n, chi),
            preferred_weight,
            1e-12,
            chi,
        )
        .expect("Gram-EVD should accept well-separated random cut");
        assert_eq!(chi_g, chi);
        let mut left_g = Vec::new();
        let mut right_g = Vec::new();
        linalg::write_gram_evd_sites_real(
            &ws_gram,
            &a,
            m,
            n,
            chi_g,
            weight_g,
            (&mut left_g, &mut right_g),
        );

        let mut ws_svd = linalg::RealSvdWorkspace::default();
        linalg::svd_real_into(&mut ws_svd, &a, m, n);
        let mut left_s = Vec::new();
        let mut right_s = Vec::new();
        match weight_g {
            WeightSide::Right => {
                fill_isometry_left(&mut left_s, &ws_svd.result.u, m, m / 4, chi);
                fill_scaled_vt_right(&mut right_s, &ws_svd.result, chi, n / 4);
            }
            WeightSide::Left => {
                fill_scaled_u_left(&mut left_s, &ws_svd.result, m / 4, chi);
                fill_vt_right(&mut right_s, &ws_svd.result, chi, n / 4);
            }
        }

        let mut rec_g = vec![0.0f64; m * n];
        let mut rec_s = vec![0.0f64; m * n];
        crate::backend::gemm::gemm_nn_f64(&mut rec_g, &left_g, &right_g, m, chi, n);
        crate::backend::gemm::gemm_nn_f64(&mut rec_s, &left_s, &right_s, m, chi, n);
        let max_diff = rec_g
            .iter()
            .zip(&rec_s)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_diff < 1e-10,
            "Gram-EVD vs SVD ({m}x{n}, {preferred_weight:?}->{weight_g:?}) max_diff={max_diff:.3e}"
        );
    }
}

fn kicked_ising_layer(n: usize, j: f64, gx: f64, hz: f64, inverse: bool) -> Circuit {
    let mut cb = crate::circuit::builder::CircuitBuilder::new(n);
    if !inverse {
        for q in 0..n {
            cb.rx(2.0 * gx, q).rz(2.0 * hz, q);
        }
        for q in (0..(n - 1)).step_by(2) {
            cb.rzz(2.0 * j, q, q + 1);
        }
        for q in (1..(n - 1)).step_by(2) {
            cb.rzz(2.0 * j, q, q + 1);
        }
    } else {
        for q in (1..(n - 1)).step_by(2) {
            cb.rzz(-2.0 * j, q, q + 1);
        }
        for q in (0..(n - 1)).step_by(2) {
            cb.rzz(-2.0 * j, q, q + 1);
        }
        for q in 0..n {
            cb.rz(-2.0 * hz, q).rx(-2.0 * gx, q);
        }
    }
    cb.build()
}

fn decode_pauli_terms(n: usize, mut code: usize) -> Vec<PauliTerm> {
    let mut terms = Vec::new();
    for q in 0..n {
        match code & 3 {
            1 => terms.push(PauliTerm::x(q)),
            2 => terms.push(PauliTerm::y(q)),
            3 => terms.push(PauliTerm::z(q)),
            _ => {}
        }
        code >>= 2;
    }
    terms
}

fn exact_inf_temp_czz_small(n: usize, layers: &[Circuit], probe: usize) -> Vec<f64> {
    let dim = 1usize << n;
    let mask = 1usize << probe;
    let mut totals = vec![0.0_f64; layers.len() + 1];
    for basis in 0..dim {
        let z0 = if (basis & mask) != 0 { -1.0 } else { 1.0 };
        let mut init = vec![Complex64::new(0.0, 0.0); dim];
        init[basis] = Complex64::new(1.0, 0.0);
        let mut sv = crate::backend::statevector::StatevectorBackend::new(42);
        sv.init_from_amplitudes(init, 0).unwrap();
        totals[0] += z0 * z0;
        for (t, layer) in layers.iter().enumerate() {
            for inst in &layer.instructions {
                sv.apply(inst).unwrap();
            }
            let amps = sv.export_statevector().unwrap();
            let zt: f64 = amps
                .iter()
                .enumerate()
                .map(|(i, a)| {
                    if (i & mask) != 0 {
                        -a.norm_sqr()
                    } else {
                        a.norm_sqr()
                    }
                })
                .sum();
            totals[t + 1] += zt * z0;
        }
    }
    let scale = 1.0 / (dim as f64);
    totals.into_iter().map(|v| v * scale).collect()
}

#[test]
fn daoe_zipup_automaton_is_exact_across_all_4096_6q_paulis() {
    let n = 6;
    let layer = kicked_ising_layer(n, 0.45, 0.55, 0.30, false);
    let mut base = MpoBackend::new(0, 64);
    base.init_pauli_operator(n, &[PauliTerm::z(2)]);
    for _ in 0..3 {
        for inst in &layer.instructions {
            if let Instruction::Gate { gate, targets } = inst {
                base.dispatch_gate(gate, targets).unwrap();
            }
        }
    }

    let before: Vec<(Vec<PauliTerm>, f64)> = (0..4096usize)
        .map(|code| {
            let terms = decode_pauli_terms(n, code);
            let coeff = base.pauli_operator_coeff(&terms);
            (terms, coeff)
        })
        .collect();

    let gamma = 0.25;
    for l_star in [1usize, 2, 3, 4] {
        let mut damped = base.clone();
        damped.apply_daoe_zipup(l_star, gamma);
        let mut max_err = 0.0_f64;
        for (terms, orig) in &before {
            let got = damped.pauli_operator_coeff(terms);
            let excess = terms.len().saturating_sub(l_star) as f64;
            let want = orig * (-gamma * excess).exp();
            max_err = max_err.max((got - want).abs());
        }
        assert!(
            max_err < 1e-13,
            "zip-up automaton mismatch at l*={l_star}: max_err={max_err:.3e}"
        );
    }
}

#[test]
fn daoe_undamped_and_damped_match_exact_6q_infinite_temp_trace() {
    let n = 6;
    let probe = 2;
    let layer = kicked_ising_layer(n, 0.45, 0.55, 0.30, false);
    let layers = vec![layer; 8];
    let exact = exact_inf_temp_czz_small(n, &layers, probe);

    let undamped = MpoBackend::infinite_temp_autocorrelator_daoe(
        &layers,
        &[PauliTerm::z(probe)],
        &[PauliTerm::z(probe)],
        DaoeOptions {
            max_bond_dim: 64,
            gamma: 0.0,
            check_convergence: false,
            ..Default::default()
        },
    )
    .unwrap();
    let max_err = undamped
        .values
        .iter()
        .zip(&exact)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(max_err < 1e-11, "undamped exactness max_err={max_err:.3e}");

    let mut errs = Vec::new();
    for l_star in [2usize, 3, 4] {
        let rep = MpoBackend::infinite_temp_autocorrelator_daoe(
            &layers,
            &[PauliTerm::z(probe)],
            &[PauliTerm::z(probe)],
            DaoeOptions {
                max_bond_dim: 64,
                l_star,
                gamma: 0.05,
                damping_stride: 2,
                check_convergence: false,
                ..Default::default()
            },
        )
        .unwrap();
        errs.push((rep.values[8] - exact[8]).abs());
    }
    assert!(
        errs[2] < errs[1] && errs[1] < errs[0],
        "expected monotonic convergence in l*: errs={errs:?}"
    );
}

#[test]
fn daoe_convergence_guard_flags_loschmidt_echo_and_passes_chaotic_evolution() {
    let n = 10;
    let probe = 4;
    let fwd = kicked_ising_layer(n, 0.45, 0.55, 0.30, false);
    let rev = kicked_ising_layer(n, 0.45, 0.55, 0.30, true);

    let mut echo_layers = vec![fwd.clone(); 10];
    echo_layers.extend(vec![rev; 10]);
    let chaotic_layers = vec![fwd; 20];

    let opts = DaoeOptions {
        max_bond_dim: 32,
        l_star: 3,
        gamma: 0.15,
        damping_stride: 1,
        check_convergence: true,
        convergence_warn_threshold: 0.10,
        ..Default::default()
    };

    let echo_rep = MpoBackend::infinite_temp_autocorrelator_daoe(
        &echo_layers,
        &[PauliTerm::z(probe)],
        &[PauliTerm::z(probe)],
        opts,
    )
    .unwrap();
    let chaotic_rep = MpoBackend::infinite_temp_autocorrelator_daoe(
        &chaotic_layers,
        &[PauliTerm::z(probe)],
        &[PauliTerm::z(probe)],
        opts,
    )
    .unwrap();

    let echo_diff = echo_rep.final_relative_diff.unwrap();
    let chaotic_diff = chaotic_rep.final_relative_diff.unwrap();
    assert!(
        echo_rep.echo_warning,
        "expected echo warning: echo_diff={echo_diff:.4}"
    );
    assert!(
        !chaotic_rep.echo_warning && echo_diff > 3.0 * chaotic_diff,
        "expected clean echo vs chaotic separation: echo={echo_diff:.4}, chaotic={chaotic_diff:.4}"
    );
}

#[test]
fn daoe_non_adjacent_gates_and_validation_work_cleanly() {
    let mut cb = crate::circuit::builder::CircuitBuilder::new(5);
    cb.rx(0.4, 0).rz(0.3, 4).rzz(0.7, 0, 4).cx(1, 3);
    let layer = cb.build();
    let layers = vec![layer; 4];
    let exact = exact_inf_temp_czz_small(5, &layers, 0);
    let got = MpoBackend::infinite_temp_autocorrelator_daoe(
        &layers,
        &[PauliTerm::z(0)],
        &[PauliTerm::z(0)],
        DaoeOptions {
            max_bond_dim: 64,
            gamma: 0.0,
            check_convergence: false,
            ..Default::default()
        },
    )
    .unwrap();
    for (t, (&g, &e)) in got.values.iter().zip(&exact).enumerate() {
        assert!((g - e).abs() < 1e-11, "t={t}: got={g}, exact={e}");
    }

    assert!(
        MpoBackend::infinite_temp_autocorrelator_daoe(
            &[],
            &[PauliTerm::z(0)],
            &[PauliTerm::z(0)],
            DaoeOptions::default(),
        )
        .is_err()
    );
    assert!(
        MpoBackend::infinite_temp_autocorrelator_daoe(
            &layers,
            &[PauliTerm::z(0)],
            &[PauliTerm::z(0)],
            DaoeOptions {
                damping_stride: 0,
                ..Default::default()
            },
        )
        .is_err()
    );
}

#[cfg(feature = "parallel")]
#[test]
fn real_cholesky_qr_right_and_left_scholqr3_and_fallback() {
    use rand::RngExt;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    let mut rng = ChaCha8Rng::seed_from_u64(0xC401_F64);
    let rows = 128usize;
    let cols = 48usize;

    let make_graded = |rng: &mut ChaCha8Rng, min_scale: f64| -> Vec<f64> {
        let mut a = vec![0.0f64; rows * cols];
        for c in 0..cols {
            let t = c as f64 / (cols - 1) as f64;
            let s = min_scale.powf(t);
            for r in 0..rows {
                a[r * cols + c] = (rng.random::<f64>() - 0.5) * s;
            }
        }
        a
    };

    let mut qr = linalg::RealThinQr::default();
    let rhs: Vec<f64> = (0..cols * 20).map(|_| rng.random::<f64>() - 0.5).collect();
    let lhs: Vec<f64> = (0..20 * cols).map(|_| rng.random::<f64>() - 0.5).collect();

    for min_scale in [0.9, 1e-4, 1e-9, 1e-12] {
        let a_right = make_graded(&mut rng, min_scale);
        assert!(
            qr.try_cholesky_qr_right(&a_right, rows, cols),
            "right min_scale={min_scale} should succeed via CholeskyQR2/sCholQR3"
        );
        // Check Q^T Q = I to 1e-13.
        let mut max_orth = 0.0f64;
        for c1 in 0..cols {
            for c2 in 0..cols {
                let mut sum = 0.0f64;
                for r in 0..rows {
                    sum += qr.q[r * cols + c1] * qr.q[r * cols + c2];
                }
                let target = if c1 == c2 { 1.0 } else { 0.0 };
                max_orth = max_orth.max((sum - target).abs());
            }
        }
        assert!(
            max_orth < 1e-13,
            "right orth err {max_orth:.3e} at min_scale={min_scale}"
        );

        // Check Q * (R * rhs) == A * rhs.
        let mut r_rhs = vec![0.0f64; cols * 20];
        linalg::absorb_upper_right_f64(&mut r_rhs, &qr.r[..cols * cols], &rhs, cols, 20);
        let mut qr_rhs = vec![0.0f64; rows * 20];
        crate::backend::gemm::gemm_nn_f64(
            &mut qr_rhs,
            &qr.q[..rows * cols],
            &r_rhs,
            rows,
            cols,
            20,
        );
        let mut a_rhs = vec![0.0f64; rows * 20];
        crate::backend::gemm::gemm_nn_f64(&mut a_rhs, &a_right, &rhs, rows, cols, 20);
        let diff_r: f64 = qr_rhs
            .iter()
            .zip(&a_rhs)
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f64>()
            .sqrt();
        let ref_r: f64 = a_rhs.iter().map(|y| y * y).sum::<f64>().sqrt();
        assert!(
            diff_r / ref_r < 1e-13,
            "right product err {:.3e} at min_scale={min_scale}",
            diff_r / ref_r
        );

        // Leftward gauge move: A_left = A_right^T (cols x rows row-major).
        let mut a_left = vec![0.0f64; cols * rows];
        for r in 0..rows {
            for c in 0..cols {
                a_left[c * rows + r] = a_right[r * cols + c];
            }
        }
        assert!(
            qr.try_cholesky_qr_left(&a_left, cols, rows),
            "left min_scale={min_scale} should succeed via CholeskyQR2/sCholQR3"
        );
        let mut max_orth_l = 0.0f64;
        for c1 in 0..cols {
            for c2 in 0..cols {
                let mut sum = 0.0f64;
                for r in 0..rows {
                    sum += qr.q[c1 * rows + r] * qr.q[c2 * rows + r];
                }
                let target = if c1 == c2 { 1.0 } else { 0.0 };
                max_orth_l = max_orth_l.max((sum - target).abs());
            }
        }
        assert!(
            max_orth_l < 1e-13,
            "left orth err {max_orth_l:.3e} at min_scale={min_scale}"
        );

        let mut lhs_l = vec![0.0f64; 20 * cols];
        linalg::absorb_lower_left_f64(&mut lhs_l, &lhs, &qr.r[..cols * cols], 20, cols);
        let mut lhs_lq = vec![0.0f64; 20 * rows];
        crate::backend::gemm::gemm_nn_f64(
            &mut lhs_lq,
            &lhs_l,
            &qr.q[..cols * rows],
            20,
            cols,
            rows,
        );
        let mut lhs_a = vec![0.0f64; 20 * rows];
        crate::backend::gemm::gemm_nn_f64(&mut lhs_a, &lhs, &a_left, 20, cols, rows);
        let diff_l: f64 = lhs_lq
            .iter()
            .zip(&lhs_a)
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f64>()
            .sqrt();
        let ref_l: f64 = lhs_a.iter().map(|y| y * y).sum::<f64>().sqrt();
        assert!(
            diff_l / ref_l < 1e-13,
            "left product err {:.3e} at min_scale={min_scale}",
            diff_l / ref_l
        );
    }

    // Adversarial equal-diagonal, strongly off-diagonal matrix (unit-diagonal upper
    // triangular with large off-diagonals, Kahan-style): diag(L1) is nearly flat,
    // so a diagonal-only 1-pass shortcut would lose orthogonality; the scaled Gram
    // Frobenius guard forces Pass 2 / sCholQR3 and preserves O(u) orthogonality.
    let mut kahan_like = vec![0.0f64; rows * cols];
    for c in 0..cols {
        kahan_like[c * cols + c] = 1.0;
        for r in 0..c {
            kahan_like[r * cols + c] = -0.35;
        }
    }
    if qr.try_cholesky_qr_right(&kahan_like, rows, cols) {
        let mut max_orth = 0.0f64;
        for c1 in 0..cols {
            for c2 in 0..cols {
                let mut sum = 0.0f64;
                for r in 0..rows {
                    sum += qr.q[r * cols + c1] * qr.q[r * cols + c2];
                }
                let target = if c1 == c2 { 1.0 } else { 0.0 };
                max_orth = max_orth.max((sum - target).abs());
            }
        }
        assert!(
            max_orth < 1e-13,
            "kahan-like matrix orth err {max_orth:.3e} (1-pass guard failed)"
        );
    }

    // Near-dependent (kappa ~ 1e16), exact rank-deficient, and zero matrices must fall back.
    let mut near_dep = make_graded(&mut rng, 0.5);
    for r in 0..rows {
        near_dep[r * cols + (cols - 1)] = near_dep[r * cols] + near_dep[r * cols + 1] * 1e-16;
    }
    assert!(!qr.try_cholesky_qr_right(&near_dep, rows, cols));
    let mut rank_def = make_graded(&mut rng, 0.5);
    for r in 0..rows {
        rank_def[r * cols + (cols - 1)] = rank_def[r * cols] + rank_def[r * cols + 1];
    }
    assert!(!qr.try_cholesky_qr_right(&rank_def, rows, cols));
    let zero_mat = vec![0.0f64; rows * cols];
    assert!(!qr.try_cholesky_qr_right(&zero_mat, rows, cols));
    assert!(!qr.try_cholesky_qr_left(&zero_mat, cols, rows));
}
