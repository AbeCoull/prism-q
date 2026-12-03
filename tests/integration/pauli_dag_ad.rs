//! Correctness, truncation, re-evaluation, and error-path tests for compiled
//! Pauli-DAG reverse-mode automatic differentiation.

use crate::common::SEED;
use num_complex::Complex64;
use prism_q::circuits;
use prism_q::sim::gradient::run_expectation_gradient;
use prism_q::{
    BackendKind, Circuit, CircuitBuilder, ClassicalCondition, Gate, GateFilter, Instruction,
    NoiseBuilder, NoiseChannel, NoiseModel, Parameters, PauliDagAd, PauliDagOptions,
    PauliObservable, PauliTerm, ReadoutError, run_noisy_expectation_gradient, simulate,
};

fn noise_1q_2q(circuit: &Circuit, ch1: NoiseChannel, ch2: NoiseChannel) -> NoiseModel {
    NoiseBuilder::new()
        .after_gates(GateFilter::all().arity(1), ch1)
        .after_gates_joint(GateFilter::all().arity(2), ch2)
        .build(circuit)
        .expect("noise model should build")
}

fn dm_shift_gradient(
    circuit: &Circuit,
    hamiltonian: &PauliObservable,
    params: &Parameters,
    noise: &NoiseModel,
) -> (f64, Vec<f64>) {
    let g = simulate(circuit)
        .backend(BackendKind::DensityMatrix)
        .noise(noise)
        .seed(SEED)
        .expectation_gradient_shift(hamiltonian, params)
        .expect("density-matrix shift gradient should succeed");
    (g.value, g.gradient)
}

fn assert_exact_match_dm(
    circuit: &Circuit,
    hamiltonian: &PauliObservable,
    params: &Parameters,
    noise: &NoiseModel,
) {
    let opts = PauliDagOptions::default().with_max_terms(0);
    let dag_res = run_noisy_expectation_gradient(circuit, hamiltonian, params, noise, &opts)
        .expect("PauliDagAd should succeed");
    let (dm_val, dm_grad) = dm_shift_gradient(circuit, hamiltonian, params, noise);

    assert!(dag_res.exact, "max_terms=0 should report exact=true");
    assert_eq!(dag_res.l1_discarded, 0.0);
    assert_eq!(dag_res.l2_discarded, 0.0);
    assert!(
        (dag_res.value - dm_val).abs() < 1e-12,
        "value mismatch: dag={} dm={dm_val}",
        dag_res.value
    );
    assert_eq!(dag_res.gradient.len(), dm_grad.len());
    for (i, (g, d)) in dag_res.gradient.iter().zip(&dm_grad).enumerate() {
        assert!(
            (g - d).abs() < 1e-12,
            "slot {i} gradient mismatch: dag={g} dm={d} diff={}",
            (g - d).abs()
        );
    }
}

#[test]
fn dag_ad_noisy_hea_4q_to_8q_exact_against_density_matrix() {
    for &(n, layers) in &[(4usize, 2usize), (6usize, 2usize), (8usize, 1usize)] {
        let circuit = circuits::hardware_efficient_ansatz(n, layers, SEED);
        let noise = noise_1q_2q(
            &circuit,
            NoiseChannel::Depolarizing { p: 0.015 },
            NoiseChannel::TwoQubitDepolarizing { p: 0.03 },
        );
        let params = Parameters::all_rotations(&circuit);
        let hamiltonian = PauliObservable::from_terms([
            (0.75, vec![PauliTerm::z(0), PauliTerm::z(1)]),
            (-0.4, vec![PauliTerm::x(n - 1)]),
            (0.3, vec![PauliTerm::y(1), PauliTerm::z(n - 2)]),
            (0.15, vec![]),
        ])
        .unwrap();
        assert_exact_match_dm(&circuit, &hamiltonian, &params, &noise);
    }
}

#[test]
fn dag_ad_noisy_qaoa_rzz_rx_exact_against_density_matrix() {
    let circuit = circuits::qaoa_circuit(6, 2, SEED);
    let noise = noise_1q_2q(
        &circuit,
        NoiseChannel::Depolarizing { p: 0.01 },
        NoiseChannel::TwoQubitDepolarizing { p: 0.025 },
    );
    let params = Parameters::all_rotations(&circuit);
    let hamiltonian = PauliObservable::from_terms([
        (1.0, vec![PauliTerm::z(0), PauliTerm::z(1)]),
        (0.5, vec![PauliTerm::z(2), PauliTerm::z(3)]),
        (-0.6, vec![PauliTerm::z(4), PauliTerm::z(5)]),
    ])
    .unwrap();
    assert_exact_match_dm(&circuit, &hamiltonian, &params, &noise);
}

#[test]
fn dag_ad_non_unital_amplitude_damping_and_thermal_relaxation() {
    let mut b = CircuitBuilder::new(4);
    b.ry(0.42, 0).param(0);
    b.rx(0.71, 1).param(1);
    b.ry(0.28, 2).param(2);
    b.rx(0.55, 3).param(3);
    b.cx(0, 1).cx(2, 3);
    b.rz(0.63, 0).param(4);
    b.ry(0.91, 1).param(5);
    b.cz(1, 2);
    b.rx(0.37, 2).param(6);
    b.ry(0.84, 3).param(7);
    let (circuit, params) = b.build_parametric();

    let hamiltonian = PauliObservable::from_terms([
        (1.0, vec![PauliTerm::z(0)]),
        (0.6, vec![PauliTerm::z(1), PauliTerm::z(2)]),
        (-0.5, vec![PauliTerm::x(3)]),
        (0.35, vec![PauliTerm::y(0), PauliTerm::z(3)]),
    ])
    .unwrap();

    let ad_noise = noise_1q_2q(
        &circuit,
        NoiseChannel::AmplitudeDamping { gamma: 0.08 },
        NoiseChannel::TwoQubitDepolarizing { p: 0.02 },
    );
    assert_exact_match_dm(&circuit, &hamiltonian, &params, &ad_noise);

    let thermal_noise = noise_1q_2q(
        &circuit,
        NoiseChannel::ThermalRelaxation {
            t1: 40.0,
            t2: 30.0,
            gate_time: 2.5,
            excited_population: 0.12,
        },
        NoiseChannel::TwoQubitDepolarizing { p: 0.02 },
    );
    assert_exact_match_dm(&circuit, &hamiltonian, &params, &thermal_noise);
}

#[test]
fn dag_ad_custom_1q_and_kraus2q_channels_exact_against_density_matrix() {
    let mut b = CircuitBuilder::new(3);
    b.ry(0.5, 0).param(0);
    b.rx(0.8, 1).param(1);
    b.cx(0, 1);
    b.rz(0.3, 1).param(2);
    b.ry(0.6, 2).param(3);
    b.cx(1, 2);
    b.rx(0.4, 0).param(4);
    let (circuit, params) = b.build_parametric();

    // Non-unital tilted 1q Kraus channel: rotated amplitude damping (H * K_i * H).
    let gamma = 0.09_f64;
    let s1g = (1.0 - gamma).sqrt();
    let sg = gamma.sqrt();
    let c0 = Complex64::new(0.0, 0.0);
    let k0 = [
        [
            Complex64::new(0.5 * (1.0 + s1g), 0.0),
            Complex64::new(0.5 * (1.0 - s1g), 0.0),
        ],
        [
            Complex64::new(0.5 * (1.0 - s1g), 0.0),
            Complex64::new(0.5 * (1.0 + s1g), 0.0),
        ],
    ];
    let k1 = [
        [
            Complex64::new(0.5 * sg, 0.0),
            Complex64::new(-0.5 * sg, 0.0),
        ],
        [
            Complex64::new(0.5 * sg, 0.0),
            Complex64::new(-0.5 * sg, 0.0),
        ],
    ];
    let custom_1q = NoiseChannel::Custom {
        kraus: vec![k0, k1],
    };

    // Correlated 2q Kraus channel: mix of I, ZZ dephasing, and XY Pauli jump.
    let p_zz = 0.06_f64;
    let p_xy = 0.05_f64;
    let p0 = (1.0 - p_zz - p_xy).sqrt();
    let p1 = p_zz.sqrt();
    let p2 = p_xy.sqrt();
    let mut m_i = [[c0; 4]; 4];
    let mut m_zz = [[c0; 4]; 4];
    let mut m_xy = [[c0; 4]; 4];
    for idx in 0..4 {
        m_i[idx][idx] = Complex64::new(p0, 0.0);
        let sign = if idx == 0 || idx == 3 { 1.0 } else { -1.0 };
        m_zz[idx][idx] = Complex64::new(p1 * sign, 0.0);
    }
    m_xy[0][3] = Complex64::new(0.0, -p2);
    m_xy[1][2] = Complex64::new(0.0, p2);
    m_xy[2][1] = Complex64::new(0.0, -p2);
    m_xy[3][0] = Complex64::new(0.0, p2);

    let kraus_2q = NoiseChannel::Kraus2q {
        kraus: vec![m_i, m_zz, m_xy],
    };

    let noise = noise_1q_2q(&circuit, custom_1q, kraus_2q);
    let hamiltonian = PauliObservable::from_terms([
        (0.9, vec![PauliTerm::z(0), PauliTerm::x(1)]),
        (-0.5, vec![PauliTerm::y(1), PauliTerm::z(2)]),
        (0.4, vec![PauliTerm::z(2)]),
    ])
    .unwrap();

    assert_exact_match_dm(&circuit, &hamiltonian, &params, &noise);
}

#[test]
fn dag_ad_all_six_differentiable_gate_types_exact() {
    let mut circuit = Circuit::new(4, 0);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::H, &[1]);
    circuit.add_gate(Gate::S, &[1]);
    circuit.add_gate(Gate::H, &[2]);
    circuit.add_gate(Gate::H, &[3]);

    // All 6 differentiable gate types: Rx, Ry, Rz, Rzz, P, PauliRot (weights 1, 2, 3).
    circuit.add_gate(Gate::Rx(0.31), &[0]);
    circuit.add_gate(Gate::Ry(0.47), &[1]);
    circuit.add_gate(Gate::Rz(0.59), &[2]);
    circuit.add_gate(Gate::P(0.73), &[3]);
    circuit.add_gate(Gate::Rzz(0.41), &[0, 1]);
    circuit.add_gate(Gate::Cx, &[1, 2]);
    circuit.add_pauli_rotation(0.53, &[PauliTerm::y(2)]);
    circuit.add_pauli_rotation(0.67, &[PauliTerm::x(1), PauliTerm::y(3)]);
    circuit.add_pauli_rotation(0.29, &[PauliTerm::x(0), PauliTerm::y(2), PauliTerm::z(3)]);
    // Trailing Clifford and static T gate to exercise mixed static/trainable folding.
    circuit.add_gate(Gate::T, &[0]);
    circuit.add_gate(Gate::Cz, &[2, 3]);
    circuit.add_gate(Gate::SX, &[1]);

    let params = Parameters::all_rotations(&circuit);
    assert_eq!(params.num_slots(), 8);

    let noise = noise_1q_2q(
        &circuit,
        NoiseChannel::AmplitudeDamping { gamma: 0.03 },
        NoiseChannel::TwoQubitDepolarizing { p: 0.02 },
    );

    let hamiltonian = PauliObservable::from_terms([
        (1.0, vec![PauliTerm::z(0), PauliTerm::z(2)]),
        (0.6, vec![PauliTerm::x(1), PauliTerm::y(3)]),
        (-0.4, vec![PauliTerm::z(3)]),
    ])
    .unwrap();

    assert_exact_match_dm(&circuit, &hamiltonian, &params, &noise);
}

#[test]
fn dag_ad_shared_slots_and_affine_param_links_exact() {
    let mut circuit = Circuit::new(3, 0);
    circuit.add_gate(Gate::Ry(0.0), &[0]);
    circuit.add_gate(Gate::Rx(0.0), &[1]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    circuit.add_gate(Gate::Rzz(0.0), &[1, 2]);
    circuit.add_gate(Gate::P(0.0), &[2]);
    circuit.add_gate(Gate::Rz(0.0), &[0]);

    let mut params = Parameters::new(3);
    params.link_affine(0, 0, 2.0, 0.15);
    params.link_affine(1, 0, -0.5, 0.4);
    params.link_affine(3, 1, 1.5, -0.25);
    params.link_affine(4, 0, 0.75, 0.1);
    params.link_affine(5, 1, -1.25, 0.3);

    let theta = [0.42, -0.31, 9.9];
    let bound = params.bind(&circuit, &theta).unwrap();
    let noise = noise_1q_2q(
        &bound,
        NoiseChannel::Depolarizing { p: 0.02 },
        NoiseChannel::TwoQubitDepolarizing { p: 0.03 },
    );
    let hamiltonian = PauliObservable::from_terms([
        (1.0, vec![PauliTerm::z(0), PauliTerm::z(2)]),
        (-0.7, vec![PauliTerm::y(1)]),
    ])
    .unwrap();

    assert_exact_match_dm(&bound, &hamiltonian, &params, &noise);

    let opts = PauliDagOptions::default().with_max_terms(0);
    let dag = PauliDagAd::compile(&bound, &hamiltonian, &params, Some(&noise), &opts).unwrap();
    let new_theta = [-0.85, 0.64, -2.75];
    let got = dag.evaluate(&new_theta).unwrap();
    let rebound = params.bind(&circuit, &new_theta).unwrap();
    let (dm_val, dm_grad) = dm_shift_gradient(&rebound, &hamiltonian, &params, &noise);

    assert!((got.value - dm_val).abs() < 1e-12);
    assert_eq!(got.gradient[2], 0.0, "unread slot must stay zero");
    for (g, d) in got.gradient.iter().zip(&dm_grad) {
        assert!((g - d).abs() < 1e-12);
    }
}

#[test]
fn dag_ad_zero_angle_initialization_keeps_exact_first_order_gradients() {
    let mut b = CircuitBuilder::new(3);
    b.h(0);
    b.rx(0.0, 0).param(0);
    b.ry(0.0, 1).param(1);
    b.cx(0, 1);
    b.rz(0.0, 1).param(2);
    b.rzz(0.0, 1, 2).param(3);
    let (circuit, params) = b.build_parametric();

    let noise = NoiseModel::uniform_depolarizing(&circuit, 0.02);
    let hamiltonian = PauliObservable::from_terms([
        (1.0, vec![PauliTerm::y(0), PauliTerm::z(1)]),
        (0.5, vec![PauliTerm::x(1), PauliTerm::z(2)]),
    ])
    .unwrap();

    for &max_terms in &[0usize, 256usize] {
        let opts = PauliDagOptions::default().with_max_terms(max_terms);
        let res =
            run_noisy_expectation_gradient(&circuit, &hamiltonian, &params, &noise, &opts).unwrap();
        let (dm_val, dm_grad) = dm_shift_gradient(&circuit, &hamiltonian, &params, &noise);
        assert!((res.value - dm_val).abs() < 1e-12);
        for (i, (g, d)) in res.gradient.iter().zip(&dm_grad).enumerate() {
            assert!(
                (g - d).abs() < 1e-12,
                "max_terms={max_terms} slot {i}: dag={g} dm={d}"
            );
        }
    }
}

#[test]
fn dag_ad_reevaluation_truncated_matches_surrogate_finite_difference() {
    let circuit = circuits::hardware_efficient_ansatz(6, 4, SEED);
    let noise = noise_1q_2q(
        &circuit,
        NoiseChannel::Depolarizing { p: 0.01 },
        NoiseChannel::TwoQubitDepolarizing { p: 0.03 },
    );
    let params = Parameters::all_rotations(&circuit);
    let hamiltonian =
        PauliObservable::from_terms([(1.0, vec![PauliTerm::z(2), PauliTerm::z(3)])]).unwrap();

    let opts = PauliDagOptions::default()
        .with_max_terms(32)
        .with_prune_threshold(1e-12);
    let dag = PauliDagAd::compile(&circuit, &hamiltonian, &params, Some(&noise), &opts).unwrap();
    assert!(!dag.is_exact());
    assert!(dag.peak_terms() <= 32);
    assert!(dag.l1_discarded() > 0.0);
    assert!(dag.l2_discarded() > 0.0);
    assert!(dag.l2_discarded() <= dag.l1_discarded() + 1e-12);

    let mut theta = params.values(&circuit).unwrap();
    for (k, v) in theta.iter_mut().enumerate() {
        *v += 0.13 * ((k % 5) as f64 - 2.0);
    }
    let eval = dag.evaluate(&theta).unwrap();
    assert!(!eval.exact);

    let eps = 1e-6;
    for slot in 0..dag.num_params() {
        let mut plus = theta.clone();
        let mut minus = theta.clone();
        plus[slot] += eps;
        minus[slot] -= eps;
        let fd = (dag.evaluate(&plus).unwrap().value - dag.evaluate(&minus).unwrap().value)
            / (2.0 * eps);
        assert!(
            (eval.gradient[slot] - fd).abs() < 1e-9,
            "slot {slot}: ad={} fd={fd}",
            eval.gradient[slot]
        );
    }
}

#[test]
fn dag_ad_noiseless_matches_statevector_adjoint() {
    let circuit = circuits::hardware_efficient_ansatz(5, 2, SEED);
    let params = Parameters::all_rotations(&circuit);
    let hamiltonian = PauliObservable::from_terms([
        (1.0, vec![PauliTerm::z(0), PauliTerm::z(1)]),
        (-0.5, vec![PauliTerm::x(2), PauliTerm::y(4)]),
    ])
    .unwrap();

    let opts = PauliDagOptions::default().with_max_terms(0);
    let dag = PauliDagAd::compile(&circuit, &hamiltonian, &params, None, &opts).unwrap();
    let res = dag.evaluate_at_template();
    let sv = run_expectation_gradient(&circuit, &hamiltonian, &params, SEED).unwrap();

    assert!(res.exact);
    assert!((res.value - sv.value).abs() < 1e-12);
    for (g, s) in res.gradient.iter().zip(&sv.gradient) {
        assert!((g - s).abs() < 1e-12);
    }
}

#[test]
fn dag_ad_wide_50q_and_70q_noisy_kicked_ising() {
    let n = 50usize;
    let depth = 4usize;
    let mut b = CircuitBuilder::new(n);
    let mut slot = 0usize;
    for _ in 0..depth {
        for q in 0..n {
            b.rx(0.45 + 0.01 * (q % 7) as f64, q).param(slot);
            slot += 1;
        }
        for q in (0..n - 1).step_by(2) {
            b.rzz(0.6, q, q + 1).param(slot);
            slot += 1;
        }
        for q in (1..n - 1).step_by(2) {
            b.rzz(0.6, q, q + 1).param(slot);
            slot += 1;
        }
    }
    let (circuit, params) = b.build_parametric();
    let noise = noise_1q_2q(
        &circuit,
        NoiseChannel::Depolarizing { p: 0.01 },
        NoiseChannel::TwoQubitDepolarizing { p: 0.02 },
    );
    let hamiltonian = PauliObservable::from_terms([(1.0, vec![PauliTerm::z(25)])]).unwrap();

    let dag_small = PauliDagAd::compile(
        &circuit,
        &hamiltonian,
        &params,
        Some(&noise),
        &PauliDagOptions::default().with_max_terms(64),
    )
    .unwrap();
    let dag_large = PauliDagAd::compile(
        &circuit,
        &hamiltonian,
        &params,
        Some(&noise),
        &PauliDagOptions::default().with_max_terms(1024),
    )
    .unwrap();

    assert!(dag_small.peak_terms() <= 64);
    assert!(dag_large.peak_terms() <= 1024);
    assert!(
        dag_large.l2_discarded() <= dag_small.l2_discarded(),
        "expected l2_discarded to decrease with budget: small={} large={}",
        dag_small.l2_discarded(),
        dag_large.l2_discarded()
    );

    let g_large = dag_large.evaluate_at_template();
    assert_eq!(g_large.gradient.len(), params.num_slots());
    assert!(g_large.value.is_finite());

    // 70q (InlinePauli<2>) and 130q (PauliVec) cross-checked against 3q mirror on DensityMatrix.
    let mut b3 = CircuitBuilder::new(3);
    b3.ry(0.4, 0).param(0);
    b3.cx(0, 1);
    b3.rzz(0.5, 1, 2).param(1);
    b3.rx(0.3, 2).param(2);
    let (c3, p3) = b3.build_parametric();
    let n3 = NoiseModel::uniform_depolarizing(&c3, 0.02);
    let h3 = PauliObservable::from_terms([(1.0, vec![PauliTerm::z(2)])]).unwrap();
    let (dm_val, dm_grad) = dm_shift_gradient(&c3, &h3, &p3, &n3);

    for &width in &[70usize, 130usize] {
        let base = width - 3;
        let mut bw = CircuitBuilder::new(width);
        bw.ry(0.4, base).param(0);
        bw.cx(base, base + 1);
        bw.rzz(0.5, base + 1, base + 2).param(1);
        bw.rx(0.3, base + 2).param(2);
        let (cw, pw) = bw.build_parametric();
        let nw = NoiseModel::uniform_depolarizing(&cw, 0.02);
        let hw = PauliObservable::from_terms([(1.0, vec![PauliTerm::z(base + 2)])]).unwrap();
        let dagw = PauliDagAd::compile(
            &cw,
            &hw,
            &pw,
            Some(&nw),
            &PauliDagOptions::default().with_max_terms(0),
        )
        .unwrap();
        assert!(dagw.is_exact());
        let gw = dagw.evaluate_at_template();
        assert!((gw.value - dm_val).abs() < 1e-12);
        for (g, d) in gw.gradient.iter().zip(&dm_grad) {
            assert!((g - d).abs() < 1e-12);
        }
    }
}

#[test]
fn dag_ad_error_paths_are_rejected() {
    let mut base = Circuit::new(2, 1);
    base.add_gate(Gate::Rx(0.4), &[0]);
    let params = Parameters::all_rotations(&base);
    let ham = PauliObservable::from_terms([(1.0, vec![PauliTerm::z(0)])]).unwrap();
    let opts = PauliDagOptions::default();

    let mut with_meas = base.clone();
    with_meas.add_measure(0, 0);
    assert!(PauliDagAd::compile(&with_meas, &ham, &params, None, &opts).is_err());

    let mut with_reset = base.clone();
    with_reset.add_reset(0);
    assert!(PauliDagAd::compile(&with_reset, &ham, &params, None, &opts).is_err());

    let mut with_cond = base.clone();
    with_cond.instructions.push(Instruction::Conditional {
        condition: ClassicalCondition::BitIsOne(0),
        gate: Gate::X,
        targets: vec![1].into(),
    });
    assert!(PauliDagAd::compile(&with_cond, &ham, &params, None, &opts).is_err());

    let mut with_qft = base.clone();
    with_qft.add_gate(
        Gate::QftBlock {
            start: 0,
            num: 2,
            inverse: false,
            swaps: true,
            big_endian: false,
        },
        &[0, 1],
    );
    assert!(PauliDagAd::compile(&with_qft, &ham, &params, None, &opts).is_err());

    for bad in [-1e-6, f64::NAN, f64::INFINITY] {
        let bad_opts = PauliDagOptions::default().with_prune_threshold(bad);
        assert!(PauliDagAd::compile(&base, &ham, &params, None, &bad_opts).is_err());
    }

    let leak_noise = NoiseBuilder::new()
        .after_gates(
            GateFilter::all().arity(1),
            NoiseChannel::Leakage { p: 0.05 },
        )
        .build(&base)
        .unwrap();
    assert!(PauliDagAd::compile(&base, &ham, &params, Some(&leak_noise), &opts).is_err());

    let mut readout_noise = NoiseModel::uniform_depolarizing(&base, 0.01);
    readout_noise.readout = vec![Some(ReadoutError {
        p01: 0.05,
        p10: 0.05,
    })];
    assert!(PauliDagAd::compile(&base, &ham, &params, Some(&readout_noise), &opts).is_err());

    let wide_ham = PauliObservable::from_terms([(1.0, vec![PauliTerm::z(5)])]).unwrap();
    assert!(PauliDagAd::compile(&base, &wide_ham, &params, None, &opts).is_err());

    let mut bad_params = Parameters::new(1);
    bad_params.link(99, 0);
    assert!(PauliDagAd::compile(&base, &ham, &bad_params, None, &opts).is_err());

    let dag = PauliDagAd::compile(&base, &ham, &params, None, &opts).unwrap();
    assert!(dag.evaluate(&[]).is_err());
    assert!(dag.evaluate(&[0.1, 0.2]).is_err());
    assert!(dag.evaluate(&[f64::NAN]).is_err());
    assert!(dag.evaluate(&[f64::INFINITY]).is_err());
}
