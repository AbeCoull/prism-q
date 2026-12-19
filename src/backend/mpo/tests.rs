use num_complex::Complex64;

use super::*;
use crate::backend::density_matrix::DensityMatrixBackend;
use crate::circuit::Circuit;
use crate::circuit::Instruction;
use crate::error::PrismError;
use crate::gates::Gate;
use crate::metadata::Exactness;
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
    use crate::backend::tensor_linalg::{
        SvdWorkspace, WeightSide, fill_isometry_left, fill_scaled_u_left, fill_scaled_vt_right,
        fill_vt_right, svd_with_workspace, try_gram_evd_factor, write_gram_evd_sites,
    };
    use rand::RngExt;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    let mut rng = ChaCha8Rng::seed_from_u64(42);
    // Test square (both WeightSide directions) and rectangular (m > n and m < n)
    // full-rank real matrices so both branches of try_gram_evd_factor and
    // write_gram_evd_sites are pinned against faer SVD.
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

        let mut ws_gram = SvdWorkspace::<f64>::default();
        let (chi_g, weight_g) = try_gram_evd_factor::<f64, 4>(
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
        write_gram_evd_sites(
            &ws_gram,
            &a,
            m,
            n,
            chi_g,
            weight_g,
            (&mut left_g, &mut right_g),
        );

        let mut ws_svd = SvdWorkspace::<f64>::default();
        svd_with_workspace(&mut ws_svd, &a, m, n);
        let mut left_s = Vec::new();
        let mut right_s = Vec::new();
        match weight_g {
            WeightSide::Right => {
                fill_isometry_left(&mut left_s, &ws_svd.result.u, m, m, chi);
                fill_scaled_vt_right(&mut right_s, &ws_svd.result, chi, n);
            }
            WeightSide::Left => {
                fill_scaled_u_left(&mut left_s, &ws_svd.result, m, chi);
                fill_vt_right(&mut right_s, &ws_svd.result, chi, n);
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

fn assert_canonical_invariants(mpo: &MpoBackend, tol: f64) {
    let (lo, hi) = mpo
        .center_range
        .expect("non-empty MPO should track canonical range");
    assert!(lo <= hi && hi < mpo.sites.len());

    // Left-isometry for every site k < lo: sum_{a, p} W[a, p, b1] * W[a, p, b2] = delta_{b1, b2}.
    for k in 0..lo {
        let site = &mpo.sites[k];
        let rows = site.bond_left * 4;
        let br = site.bond_right;
        for b1 in 0..br {
            for b2 in 0..br {
                let mut dot = 0.0;
                for r in 0..rows {
                    dot += site.data[r * br + b1] * site.data[r * br + b2];
                }
                let want = if b1 == b2 { 1.0 } else { 0.0 };
                assert!(
                    (dot - want).abs() < tol,
                    "site {k} left-isometry ({b1},{b2}): got {dot}, want {want}"
                );
            }
        }
    }

    // Right-isometry for every site k > hi: sum_{p, b} W[a1, p, b] * W[a2, p, b] = delta_{a1, a2}.
    for k in (hi + 1)..mpo.sites.len() {
        let site = &mpo.sites[k];
        let bl = site.bond_left;
        let cols = 4 * site.bond_right;
        for a1 in 0..bl {
            for a2 in 0..bl {
                let mut dot = 0.0;
                for c in 0..cols {
                    dot += site.data[a1 * cols + c] * site.data[a2 * cols + c];
                }
                let want = if a1 == a2 { 1.0 } else { 0.0 };
                assert!(
                    (dot - want).abs() < tol,
                    "site {k} right-isometry ({a1},{a2}): got {dot}, want {want}"
                );
            }
        }
    }
}

fn asymmetric_2q_kraus(gamma: f64, p_deph: f64) -> NoiseChannel {
    // Amplitude damping on first qubit composed with phase damping on second qubit
    // so qubit order (q0, q1) vs (q1, q0) produces distinct channels.
    let s1 = (1.0 - gamma).sqrt();
    let sg = gamma.sqrt();
    let c0 = (1.0 - p_deph).sqrt();
    let c1 = p_deph.sqrt();
    let ad = [
        [
            [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
            [Complex64::new(0.0, 0.0), Complex64::new(s1, 0.0)],
        ],
        [
            [Complex64::new(0.0, 0.0), Complex64::new(sg, 0.0)],
            [Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0)],
        ],
    ];
    let pd = [
        [
            [Complex64::new(c0, 0.0), Complex64::new(0.0, 0.0)],
            [Complex64::new(0.0, 0.0), Complex64::new(c0, 0.0)],
        ],
        [
            [Complex64::new(c1, 0.0), Complex64::new(0.0, 0.0)],
            [Complex64::new(0.0, 0.0), Complex64::new(-c1, 0.0)],
        ],
    ];
    let mut kraus = Vec::with_capacity(4);
    for a in &ad {
        for b in &pd {
            kraus.push(crate::gates::kron_2x2(a, b));
        }
    }
    NoiseChannel::Kraus2q { kraus }
}

#[test]
fn mpo_ptm_folding_matches_density_matrix_and_cuts_svds_and_sweeps() {
    use crate::circuit::noise::{NoiseEvent, NoiseModel};
    use smallvec::smallvec;

    let n = 6;
    let mut c = Circuit::new(n, 0);
    // Mix of 1q gates, adjacent 2q gates, non-adjacent 2q gates, Swap, and Reset.
    for q in 0..n {
        c.add_gate(Gate::Rx(0.41 + 0.07 * q as f64), &[q]);
        c.add_gate(Gate::Rz(0.23 + 0.05 * q as f64), &[q]);
    }
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Rzz(0.65), &[2, 3]);
    c.add_gate(Gate::Cx, &[4, 5]);
    c.add_gate(Gate::Cx, &[1, 2]);
    c.add_gate(Gate::Rzz(0.55), &[3, 4]);
    // Non-adjacent 2q gate and explicit Swap.
    c.add_gate(Gate::Cx, &[0, 4]);
    c.add_gate(Gate::Swap, &[2, 5]);
    c.add_reset(1);
    c.add_gate(Gate::Ry(0.73), &[1]);
    c.add_gate(Gate::Cx, &[1, 3]);

    let asym = asymmetric_2q_kraus(0.11, 0.07);
    let mut after_gate: Vec<Vec<NoiseEvent>> = Vec::with_capacity(c.instructions.len());
    let mut num_2q_gates = 0usize;
    let mut num_2q_noise_events_on_same_pair = 0usize;

    for (idx, inst) in c.instructions.iter().enumerate() {
        let mut events = Vec::new();
        match inst {
            Instruction::Gate { gate, targets } if targets.len() == 1 => {
                let q = targets[0];
                events.push(NoiseEvent {
                    channel: NoiseChannel::Depolarizing { p: 0.03 },
                    qubits: smallvec![q],
                });
                events.push(NoiseEvent {
                    channel: NoiseChannel::AmplitudeDamping { gamma: 0.05 },
                    qubits: smallvec![q],
                });
                let _ = gate;
            }
            Instruction::Gate { targets, .. } if targets.len() == 2 => {
                num_2q_gates += 1;
                let (q0, q1) = (targets[0], targets[1]);
                // Mixed 1q + 2q + reversed-order asymmetric 2q + trailing 1q on same pair.
                events.push(NoiseEvent {
                    channel: NoiseChannel::Depolarizing { p: 0.02 },
                    qubits: smallvec![q0],
                });
                events.push(NoiseEvent {
                    channel: NoiseChannel::TwoQubitDepolarizing { p: 0.04 },
                    qubits: smallvec![q0, q1],
                });
                num_2q_noise_events_on_same_pair += 1;
                if idx % 2 == 0 {
                    // Reversed qubit order (q1, q0) on an asymmetric 2q channel.
                    events.push(NoiseEvent {
                        channel: asym.clone(),
                        qubits: smallvec![q1, q0],
                    });
                    num_2q_noise_events_on_same_pair += 1;
                }
                events.push(NoiseEvent {
                    channel: NoiseChannel::AmplitudeDamping { gamma: 0.04 },
                    qubits: smallvec![q1],
                });
                // Non-commuting crosstalk on one gate to test blocking preservation.
                if idx == c.instructions.len() - 1 {
                    events.push(NoiseEvent {
                        channel: asym.clone(),
                        qubits: smallvec![q0, 0],
                    });
                    events.push(NoiseEvent {
                        channel: NoiseChannel::PhaseDamping { gamma: 0.09 },
                        qubits: smallvec![q0],
                    });
                    events.push(NoiseEvent {
                        channel: NoiseChannel::AmplitudeDamping { gamma: 0.06 },
                        qubits: smallvec![q1],
                    });
                }
            }
            Instruction::Reset { qubit } => {
                events.push(NoiseEvent {
                    channel: NoiseChannel::Depolarizing { p: 0.05 },
                    qubits: smallvec![*qubit],
                });
            }
            _ => {}
        }
        after_gate.push(events);
    }

    let noise = NoiseModel {
        after_gate,
        readout: Vec::new(),
    };

    let dm = crate::sim::noise::evolve_density_matrix(
        &BackendKind::DensityMatrix,
        &c,
        Some(&noise),
        None,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();

    let mut mpo = MpoBackend::new(42, 256);
    mpo.evolve_with_noise(&c, Some(&noise)).unwrap();
    assert_canonical_invariants(&mpo, 1e-11);

    // Exact probabilities and purity agreement with DensityMatrix.
    let dm_probs = dm.probabilities().unwrap();
    let mpo_probs = mpo.probabilities().unwrap();
    for (i, (&d, &m)) in dm_probs.iter().zip(&mpo_probs).enumerate() {
        assert!((d - m).abs() < 1e-10, "folded prob[{i}]: dm={d} mpo={m}");
    }
    assert!(
        (dm.purity() - mpo.purity()).abs() < 1e-10,
        "purity: dm={} mpo={}",
        dm.purity(),
        mpo.purity()
    );

    // Compare full 2q SVD count: folding eliminates every same-pair 2q noise SVD.
    // The 8 2q gates (plus routing SWAPs and 1 crosstalk 2q noise event) should take
    // strictly fewer SVDs than adding `num_2q_noise_events_on_same_pair` extra SVDs.
    assert!(num_2q_noise_events_on_same_pair > num_2q_gates);
    let mut mpo_unfolded = MpoBackend::new(42, 256);
    mpo_unfolded.init(n, 0).unwrap();
    for (inst, events) in c.instructions.iter().zip(&noise.after_gate) {
        mpo_unfolded.apply_circuit_instruction(inst).unwrap();
        for ev in events {
            mpo_unfolded.apply_noise_event(ev).unwrap();
        }
    }
    let mut mpo_folded_in_order = MpoBackend::new(42, 256);
    mpo_folded_in_order.init(n, 0).unwrap();
    for (inst, events) in c.instructions.iter().zip(&noise.after_gate) {
        mpo_folded_in_order
            .apply_circuit_instruction_with_noise(inst, events)
            .unwrap();
    }
    assert_eq!(
        mpo_folded_in_order.svd_count + num_2q_noise_events_on_same_pair,
        mpo_unfolded.svd_count,
        "folding should save one SVD per folded 2q noise event: folded={} unfolded={} saved_expected={}",
        mpo_folded_in_order.svd_count,
        mpo_unfolded.svd_count,
        num_2q_noise_events_on_same_pair
    );
    assert!(
        mpo.svd_count < mpo_unfolded.svd_count,
        "center-ordered folded evolution should use fewer SVDs than unfolded: folded={} unfolded={}",
        mpo.svd_count,
        mpo_unfolded.svd_count
    );
}

#[test]
fn mpo_orthogonality_center_preserves_invariants_and_avoids_full_sweeps() {
    let n = 12;
    let c = crate::circuits::brickwork_circuit(n, 4, 0xDEAD_BEEF);
    let noise = NoiseBuilder::new()
        .after_gates(GateFilter::all(), NoiseChannel::Depolarizing { p: 0.02 })
        .after_gates(
            GateFilter::all(),
            NoiseChannel::AmplitudeDamping { gamma: 0.015 },
        )
        .after_gates_joint(
            GateFilter::all().arity(2),
            NoiseChannel::TwoQubitDepolarizing { p: 0.02 },
        )
        .build(&c)
        .unwrap();

    // Step through the circuit checking canonical invariants after every instruction.
    let mut mpo = MpoBackend::new(42, 32);
    mpo.init(n, 0).unwrap();
    assert_eq!(mpo.center_range, Some((0, 0)));
    assert_canonical_invariants(&mpo, 1e-11);

    let mut two_qubit_gates = 0usize;
    for (inst, events) in c.instructions.iter().zip(&noise.after_gate) {
        if let Instruction::Gate { targets, .. } = inst
            && targets.len() == 2
        {
            two_qubit_gates += 1;
        }
        mpo.apply_circuit_instruction_with_noise(inst, events)
            .unwrap();
        assert_canonical_invariants(&mpo, 1e-11);
        if let Instruction::Gate { targets, .. } = inst
            && targets.len() == 2
        {
            // Every noisy 2q gate folds its local 1q/2q noise and leaves a single center.
            let (lo, hi) = mpo.center_range.unwrap();
            assert_eq!(
                lo, hi,
                "noisy 2q gate should end with a single orthogonality center"
            );
        }
    }

    // Every noisy 2q gate runs a single SVD (no second SVD for TwoQubitDepolarizing).
    assert_eq!(mpo.svd_count, two_qubit_gates);

    // Without canonical preservation, invalidating center after every noisy 2q gate
    // would trigger ~1.25 * n QR steps per 2q gate (> 15 * two_qubit_gates steps).
    // Local range tracking keeps average QR steps per 2q gate small (< 4).
    assert!(
        mpo.center_steps < 4 * two_qubit_gates,
        "expected local center moves, got {} QR steps across {} 2q gates",
        mpo.center_steps,
        two_qubit_gates
    );
}

#[test]
fn mpo_reduced_density_matrix_matches_density_matrix_across_sizes_and_orderings() {
    let n = 6;
    let mut c = tfim_brickwork(n, 3);
    c.instructions.truncate(c.instructions.len() - n);
    // Add non-adjacent gates so `logical_to_site` is a non-trivial permutation.
    c.add_gate(Gate::Cx, &[0, 5]);
    c.add_gate(Gate::Rzz(0.6), &[1, 4]);
    c.add_gate(Gate::Ry(0.45), &[2]);

    let noise = NoiseBuilder::new()
        .after_gates(
            GateFilter::all().arity(1),
            NoiseChannel::AmplitudeDamping { gamma: 0.04 },
        )
        .after_gates_joint(
            GateFilter::all().arity(2),
            NoiseChannel::TwoQubitDepolarizing { p: 0.03 },
        )
        .build(&c)
        .unwrap();

    let mut dm = crate::sim::noise::evolve_density_matrix(
        &BackendKind::DensityMatrix,
        &c,
        Some(&noise),
        None,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let mut mpo = MpoBackend::new(42, 256);
    mpo.evolve_with_noise(&c, Some(&noise)).unwrap();

    let subsystems: &[&[usize]] = &[
        // k = 1: endpoints and middle
        &[0],
        &[3],
        &[5],
        // k = 2: contiguous, reversed, non-contiguous, wide gap
        &[1, 2],
        &[2, 1],
        &[0, 5],
        &[5, 0],
        &[4, 1],
        // k = 3: contiguous, non-contiguous, ascending, reversed, scrambled
        &[0, 1, 2],
        &[2, 1, 0],
        &[0, 2, 5],
        &[5, 2, 0],
        &[4, 0, 2],
    ];

    for &sub in subsystems {
        let dm_rdm = dm.reduced_density_matrix(sub).unwrap();
        let mpo_rdm = mpo.reduced_density_matrix(sub).unwrap();
        assert_eq!(dm_rdm.len(), mpo_rdm.len());
        for (i, (&d, &m)) in dm_rdm.iter().zip(&mpo_rdm).enumerate() {
            assert!((d - m).norm() < 1e-10, "rdm({sub:?})[{i}]: dm={d} mpo={m}");
        }
    }

    // Invalid subsystems rejected.
    assert!(mpo.reduced_density_matrix(&[]).is_err());
    assert!(mpo.reduced_density_matrix(&[2, 2]).is_err());
    assert!(mpo.reduced_density_matrix(&[n]).is_err());
}

#[test]
fn mpo_pauli_expectations_batch_matches_density_matrix() {
    let n = 6;
    let mut c = tfim_brickwork(n, 3);
    c.instructions.truncate(c.instructions.len() - n);
    // Include non-adjacent gates so physical and logical indices differ.
    c.add_gate(Gate::Cx, &[0, 5]);
    c.add_gate(Gate::Cx, &[4, 1]);

    let noise = NoiseBuilder::new()
        .after_gates(
            GateFilter::all().arity(1),
            NoiseChannel::ThermalRelaxation {
                t1: 40.0,
                t2: 30.0,
                gate_time: 1.0,
                excited_population: 0.1,
            },
        )
        .after_gates_joint(
            GateFilter::all().arity(2),
            NoiseChannel::TwoQubitDepolarizing { p: 0.03 },
        )
        .build(&c)
        .unwrap();

    let dm = crate::sim::noise::evolve_density_matrix(
        &BackendKind::DensityMatrix,
        &c,
        Some(&noise),
        None,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let mut mpo = MpoBackend::new(42, 256);
    mpo.evolve_with_noise(&c, Some(&noise)).unwrap();

    // Empty observable batch.
    assert!(mpo.pauli_expectations(&[]).unwrap().is_empty());

    let obs = vec![
        // Identity (empty term list)
        vec![],
        // 1q X, Y, Z across chain
        vec![PauliTerm::x(0)],
        vec![PauliTerm::y(2)],
        vec![PauliTerm::z(5)],
        // 2q adjacent and long-range, ascending and reversed
        vec![PauliTerm::z(1), PauliTerm::z(2)],
        vec![PauliTerm::x(5), PauliTerm::y(0)],
        vec![PauliTerm::y(4), PauliTerm::z(1)],
        // 3q mixed X/Y/Z
        vec![PauliTerm::x(0), PauliTerm::y(3), PauliTerm::z(5)],
        vec![PauliTerm::z(4), PauliTerm::x(2), PauliTerm::y(1)],
        // 4q spanning full chain
        vec![
            PauliTerm::x(5),
            PauliTerm::y(3),
            PauliTerm::z(1),
            PauliTerm::x(0),
        ],
    ];

    let dm_vals = dm.pauli_expectations(&obs).unwrap();
    let mpo_vals = mpo.pauli_expectations(&obs).unwrap();
    assert_eq!(dm_vals.len(), mpo_vals.len());
    assert!((mpo_vals[0] - 1.0).abs() < 1e-12);
    for (i, (&d, &m)) in dm_vals.iter().zip(&mpo_vals).enumerate() {
        assert!((d - m).abs() < 1e-10, "batch obs[{i}]: dm={d} mpo={m}");
    }

    // Single-observable call matches batch.
    for (i, single) in obs.iter().enumerate() {
        let got = mpo
            .pauli_expectations(std::slice::from_ref(single))
            .unwrap();
        assert!((got[0] - mpo_vals[i]).abs() < 1e-12);
    }

    // Invalid observables rejected.
    assert!(
        mpo.pauli_expectations(&[vec![PauliTerm::x(1), PauliTerm::z(1)]])
            .is_err()
    );
    assert!(mpo.pauli_expectations(&[vec![PauliTerm::z(n)]]).is_err());
}

#[cfg(feature = "parallel")]
#[test]
fn real_cholesky_qr_right_and_left_scholqr3_and_fallback() {
    use crate::backend::tensor_linalg::{ThinQr, absorb_lower_left, absorb_upper_right};
    use rand::RngExt;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    let mut rng = ChaCha8Rng::seed_from_u64(0x0C40_1F64);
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

    let mut qr = ThinQr::<f64>::default();
    let rhs: Vec<f64> = (0..cols * 20).map(|_| rng.random::<f64>() - 0.5).collect();
    let lhs: Vec<f64> = (0..20 * cols).map(|_| rng.random::<f64>() - 0.5).collect();

    for min_scale in [0.9, 1e-4, 1e-9, 1e-12] {
        let a_right = make_graded(&mut rng, min_scale);
        assert!(
            qr.try_cholesky_qr_right(&a_right, rows, cols),
            "right min_scale={min_scale} should succeed via CholeskyQR2/sCholQR3"
        );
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

        let mut r_rhs = vec![0.0f64; cols * 20];
        absorb_upper_right(&mut r_rhs, &qr.r[..cols * cols], &rhs, cols, 20);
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
        absorb_lower_left(&mut lhs_l, &lhs, &qr.r[..cols * cols], 20, cols);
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

    // Direct 1-pass CholeskyQR1 test (near-isometry -> ResultInL1 + zero-copy r <-> l1 swap),
    // plus k == 1 edge case (4096 x 1).
    let mut near_iso = vec![0.0f64; rows * cols];
    for c in 0..cols {
        near_iso[c * cols + c] = 2.5;
        for r in 0..rows {
            near_iso[r * cols + c] += (rng.random::<f64>() - 0.5) * 1e-4;
        }
    }
    assert!(qr.try_cholesky_qr_right(&near_iso, rows, cols));
    let mut r_rhs_1p = vec![0.0f64; cols * 20];
    absorb_upper_right(&mut r_rhs_1p, &qr.r[..cols * cols], &rhs, cols, 20);
    let mut qr_rhs_1p = vec![0.0f64; rows * 20];
    crate::backend::gemm::gemm_nn_f64(
        &mut qr_rhs_1p,
        &qr.q[..rows * cols],
        &r_rhs_1p,
        rows,
        cols,
        20,
    );
    let mut a_rhs_1p = vec![0.0f64; rows * 20];
    crate::backend::gemm::gemm_nn_f64(&mut a_rhs_1p, &near_iso, &rhs, rows, cols, 20);
    let diff_1p: f64 = qr_rhs_1p
        .iter()
        .zip(&a_rhs_1p)
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f64>()
        .sqrt();
    let ref_1p: f64 = a_rhs_1p.iter().map(|y| y * y).sum::<f64>().sqrt();
    assert!(
        diff_1p / ref_1p < 1e-13,
        "1-pass product err {:.3e}",
        diff_1p / ref_1p
    );
    let col1: Vec<f64> = (0..4096).map(|i| (i as f64 + 1.0).sin()).collect();
    assert!(qr.try_cholesky_qr_right(&col1, 4096, 1));
    assert_eq!(qr.rank, 1);

    // Adversarial equal-diagonal, strongly off-diagonal matrix (Kahan-style) at both
    // unit scale and tiny scale (1e-85, where unscaled ||G1||_F^2 would underflow to 0).
    for scale in [1.0, 1e-85] {
        let mut kahan_like = vec![0.0f64; rows * cols];
        for c in 0..cols {
            kahan_like[c * cols + c] = scale;
            for r in 0..c {
                kahan_like[r * cols + c] = -0.35 * scale;
            }
        }
        assert!(
            qr.try_cholesky_qr_right(&kahan_like, rows, cols),
            "kahan-like matrix (scale={scale:.0e}) should succeed via Pass 2 / sCholQR3"
        );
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
            "kahan-like matrix (scale={scale:.0e}) orth err {max_orth:.3e}"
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

#[test]
fn analytic_2q_ptms_match_unitary_reference_to_machine_precision() {
    use super::ptm::{CX_PTM_2Q, CZ_PTM_2Q, SWAP_PTM_2Q, ptm_2q_from_unitary, rzz_ptm_2q};

    let cases = [
        ("Cx", CX_PTM_2Q, ptm_2q_from_unitary(&Gate::Cx.matrix_4x4())),
        ("Cz", CZ_PTM_2Q, ptm_2q_from_unitary(&Gate::Cz.matrix_4x4())),
        (
            "Swap",
            SWAP_PTM_2Q,
            ptm_2q_from_unitary(&Gate::Swap.matrix_4x4()),
        ),
        (
            "Rzz(0.73)",
            rzz_ptm_2q(0.73),
            ptm_2q_from_unitary(&Gate::Rzz(0.73).matrix_4x4()),
        ),
        (
            "Rzz(-1.9)",
            rzz_ptm_2q(-1.9),
            ptm_2q_from_unitary(&Gate::Rzz(-1.9).matrix_4x4()),
        ),
    ];

    for (label, got, want) in cases {
        let mut max_err = 0.0f64;
        for r in 0..16 {
            for c in 0..16 {
                max_err = max_err.max((got[r][c] - want[r][c]).abs());
            }
        }
        assert!(max_err < 1e-14, "{label} PTM max_err={max_err:.3e}");
    }
}

#[test]
fn mpo_center_ordered_sweeps_mitm_routing_and_single_site_marginal_match_dm() {
    // 1. Noisy brickwork (monomial + sparse PTM contraction + alternating layer sweeps).
    let n = 8;
    let c = crate::circuits::brickwork_circuit(n, 6, 0xDEAD_BEEF);
    let noise = NoiseBuilder::new()
        .after_gates(GateFilter::all(), NoiseChannel::Depolarizing { p: 0.015 })
        .after_gates(
            GateFilter::all(),
            NoiseChannel::AmplitudeDamping { gamma: 0.012 },
        )
        .build(&c)
        .unwrap();

    let dm = crate::sim::noise::evolve_density_matrix(
        &BackendKind::DensityMatrix,
        &c,
        Some(&noise),
        None,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();

    let mut mpo = MpoBackend::new(42, 256);
    mpo.evolve_with_noise(&c, Some(&noise)).unwrap();

    let dm_probs = dm.probabilities().unwrap();
    let mpo_probs = mpo.probabilities().unwrap();
    for (i, (&d, &m)) in dm_probs.iter().zip(&mpo_probs).enumerate() {
        assert!((d - m).abs() < 1e-10, "brickwork prob[{i}]: dm={d} mpo={m}");
    }
    assert!((dm.purity() - mpo.purity()).abs() < 1e-10);

    // Single-site marginal matches full `marginals()` for every qubit.
    let all_m = mpo.marginals();
    for (q, &(ref_p0, ref_p1)) in all_m.iter().enumerate() {
        let site = mpo.site_for_logical(q);
        let (p0, p1) = mpo.single_site_marginal(site);
        assert!((p0 - ref_p0).abs() < 1e-13, "qubit {q} p0={p0} vs {ref_p0}");
        assert!((p1 - ref_p1).abs() < 1e-13, "qubit {q} p1={p1} vs {ref_p1}");
    }

    // 2. Non-adjacent routed circuit exercising meet-in-the-middle SWAP routing.
    let mut routed = Circuit::new(n, 0);
    for q in 0..n {
        routed.add_gate(Gate::Ry(0.31 * (q + 1) as f64), &[q]);
        routed.add_gate(Gate::Rz(-0.23 * (q + 1) as f64), &[q]);
    }
    routed.add_gate(Gate::Cx, &[0, 7]);
    routed.add_gate(Gate::Rzz(0.65), &[6, 1]);
    routed.add_gate(Gate::Cz, &[2, 5]);
    routed.add_gate(Gate::Swap, &[7, 2]);
    routed.add_gate(Gate::Cx, &[1, 6]);
    let routed_noise = NoiseBuilder::new()
        .after_gates(GateFilter::all(), NoiseChannel::Depolarizing { p: 0.02 })
        .after_gates(
            GateFilter::all(),
            NoiseChannel::AmplitudeDamping { gamma: 0.01 },
        )
        .build(&routed)
        .unwrap();

    let dm_r = crate::sim::noise::evolve_density_matrix(
        &BackendKind::DensityMatrix,
        &routed,
        Some(&routed_noise),
        None,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let mut mpo_r = MpoBackend::new(42, 256);
    mpo_r
        .evolve_with_noise(&routed, Some(&routed_noise))
        .unwrap();

    let dm_rp = dm_r.probabilities().unwrap();
    let mpo_rp = mpo_r.probabilities().unwrap();
    for (i, (&d, &m)) in dm_rp.iter().zip(&mpo_rp).enumerate() {
        assert!((d - m).abs() < 1e-10, "routed prob[{i}]: dm={d} mpo={m}");
    }
}

#[test]
fn mpo_batched_gemm_sampling_matches_dm_and_is_bit_exact_across_thread_counts() {
    let n = 8;
    let c = crate::circuits::brickwork_circuit(n, 4, 0xBEEF_4321);
    let noise = NoiseBuilder::new()
        .after_gates(GateFilter::all(), NoiseChannel::Depolarizing { p: 0.02 })
        .after_gates(
            GateFilter::all(),
            NoiseChannel::AmplitudeDamping { gamma: 0.015 },
        )
        .build(&c)
        .unwrap();

    let dm = crate::sim::noise::evolve_density_matrix(
        &BackendKind::DensityMatrix,
        &c,
        Some(&noise),
        None,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let dm_probs = dm.probabilities().unwrap();

    let mut mpo_par = MpoBackend::new(42, 64);
    mpo_par.evolve_with_noise(&c, Some(&noise)).unwrap();
    let mut mpo_seq = MpoBackend::new(42, 64);
    mpo_seq.evolve_with_noise(&c, Some(&noise)).unwrap();

    let shots = 4096usize;
    let par_samples = mpo_par.sample_basis_states(shots, 321).unwrap();
    #[cfg(feature = "parallel")]
    let seq_samples = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| mpo_seq.sample_basis_states(shots, 321).unwrap());
    #[cfg(not(feature = "parallel"))]
    let seq_samples = mpo_seq.sample_basis_states(shots, 321).unwrap();

    assert_eq!(par_samples.words(), seq_samples.words());

    let mut counts = vec![0usize; 1 << n];
    for s in 0..shots {
        counts[par_samples.words()[s] as usize] += 1;
    }
    let mut max_err = 0.0f64;
    for (idx, &p) in dm_probs.iter().enumerate() {
        let emp = counts[idx] as f64 / shots as f64;
        max_err = max_err.max((emp - p).abs());
    }
    assert!(max_err < 0.03, "MPO batched sampling max_err={max_err:.4}");
}
