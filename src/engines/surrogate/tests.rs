//! Unit tests for the trigonometric TCI surrogate.

use crate::sim::prepared::PreparedCircuit;
use num_complex::Complex64;

use crate::circuit::{Circuit, Instruction, ParamLink, Parameters};
use crate::engines::surrogate::SurrogateOptions;
use crate::gates::{BatchPhaseData, Gate};
use crate::sim::noise::{NoiseChannel, NoiseEvent, NoiseModel};
use crate::{BackendKind, PauliAxis, PauliObservable, PauliTerm, PrismError};

fn build_hea_tfim(n: usize, layers: usize) -> (Circuit, Parameters, PauliObservable) {
    let mut c = Circuit::new(n, 0);
    let mut links = Vec::new();
    let mut slot = 0usize;
    for l in 0..layers {
        for q in 0..n {
            let idx = c.instructions.len();
            c.add_gate(Gate::Ry(0.1), &[q]);
            links.push(ParamLink::new(idx, slot));
            slot += 1;
        }
        for q in (l % 2..n.saturating_sub(1)).step_by(2) {
            c.add_gate(Gate::Cx, &[q, q + 1]);
        }
        for q in ((l + 1) % 2..n.saturating_sub(1)).step_by(2) {
            c.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    let mut terms = Vec::new();
    for q in 0..(n - 1) {
        terms.push((1.0 / (n as f64), vec![PauliTerm::z(q), PauliTerm::z(q + 1)]));
    }
    for q in 0..n {
        terms.push((0.5 / (n as f64), vec![PauliTerm::x(q)]));
    }
    (
        c,
        Parameters::from_links(links, slot),
        PauliObservable::from_terms(terms).unwrap(),
    )
}

fn build_qaoa_ring(n: usize, p: usize) -> (Circuit, Parameters, PauliObservable) {
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::H, &[q]);
    }
    let mut links = Vec::new();
    for layer in 0..p {
        let g_slot = 2 * layer;
        let b_slot = 2 * layer + 1;
        for q in 0..n {
            let idx = c.instructions.len();
            c.add_gate(Gate::Rzz(0.1), &[q, (q + 1) % n]);
            links.push(ParamLink::new(idx, g_slot));
        }
        for q in 0..n {
            let idx = c.instructions.len();
            c.add_gate(Gate::Rx(0.1), &[q]);
            links.push(ParamLink::new(idx, b_slot));
        }
    }
    let terms: Vec<_> = (0..n)
        .map(|q| {
            (
                1.0 / (n as f64),
                vec![PauliTerm::z(q), PauliTerm::z((q + 1) % n)],
            )
        })
        .collect();
    (
        c,
        Parameters::from_links(links, 2 * p),
        PauliObservable::from_terms(terms).unwrap(),
    )
}

#[test]
fn zero_param_one_param_scaled_and_unused_slot_surrogates_are_exact() {
    // d = 0 (constant)
    let mut c0 = Circuit::new(2, 0);
    c0.add_gate(Gate::Ry(0.7), &[0]);
    c0.add_gate(Gate::Cx, &[0, 1]);
    let obs0 = PauliObservable::from_terms(vec![(1.0, vec![PauliTerm::z(1)])]).unwrap();
    let mut p0 =
        PreparedCircuit::with_backend(c0, Parameters::new(0), BackendKind::Statevector).unwrap();
    let s0 = p0
        .compile_surrogate(&obs0, &SurrogateOptions::default(), 42)
        .unwrap();
    assert_eq!(s0.num_params(), 0);
    assert_eq!(s0.report().oracle_calls, 1);
    assert!(s0.report().converged);
    let exact0 = p0.observable_expectation(&[], &obs0, 42).unwrap().mean;
    assert!((s0.eval(&[]).unwrap() - exact0).abs() < 1e-14);
    assert!(s0.eval_many::<&[f64]>(&[]).unwrap().is_empty());
    let (v0, g0) = s0.eval_and_grad(&[]).unwrap();
    assert!((v0 - exact0).abs() < 1e-14);
    assert!(g0.is_empty());

    // d = 1 with integer scale = 2 (degree 2 -> 5 nodes)
    let mut c1 = Circuit::new(1, 0);
    c1.add_gate(Gate::Ry(0.1), &[0]);
    let params1 = Parameters::from_links(
        vec![ParamLink {
            instruction: 0,
            slot: 0,
            scale: 2.0,
            offset: 0.3,
        }],
        1,
    );
    let obs1 = PauliObservable::from_terms(vec![(1.0, vec![PauliTerm::z(0)])]).unwrap();
    let mut p1 = PreparedCircuit::with_backend(c1, params1, BackendKind::Statevector).unwrap();
    let s1 = p1
        .compile_surrogate(&obs1, &SurrogateOptions::default(), 42)
        .unwrap();
    assert_eq!(s1.report().grid_dims, vec![5]);
    for theta in [-1.7, 0.25, 2.41] {
        let exact = p1.expectation_gradient(&[theta], &obs1, 42).unwrap();
        let (val, grad) = s1.eval_and_grad(&[theta]).unwrap();
        assert!((val - exact.value).abs() < 1e-13);
        assert!((grad[0] - exact.gradient[0]).abs() < 1e-13);
    }

    // Large finite angles stay finite after periodic range reduction.
    let (big_val, big_grad) = s1.eval_and_grad(&[1e308]).unwrap();
    assert!(big_val.is_finite() && big_grad[0].is_finite());

    // Unused parameter outside observable causal cone gets grid dim 1 and zero derivative.
    let mut cu = Circuit::new(2, 0);
    cu.add_gate(Gate::Ry(0.1), &[0]);
    cu.add_gate(Gate::Ry(0.1), &[1]);
    let params_u = Parameters::from_links(vec![ParamLink::new(0, 0), ParamLink::new(1, 1)], 2);
    let obs_u = PauliObservable::from_terms(vec![(1.0, vec![PauliTerm::z(0)])]).unwrap();
    let mut pu = PreparedCircuit::with_backend(cu, params_u, BackendKind::Statevector).unwrap();
    let su = pu
        .compile_surrogate(&obs_u, &SurrogateOptions::default(), 42)
        .unwrap();
    assert_eq!(su.report().grid_dims, vec![3, 1]);
    let mut dirty = [f64::NAN, f64::NAN];
    let v = su.eval_and_grad_into(&[0.6, 2.1], &mut dirty).unwrap();
    assert!((v - 0.6f64.cos()).abs() < 1e-13);
    assert!((dirty[0] + 0.6f64.sin()).abs() < 1e-13);
    assert_eq!(dirty[1], 0.0);
}

#[test]
fn hea_l2_automatic_spatial_ordering_matches_statevector_and_adjoint_gradient() {
    let (c, params, obs) = build_hea_tfim(6, 2);
    let mut prepared = PreparedCircuit::with_backend(c, params, BackendKind::Statevector).unwrap();
    let opts = SurrogateOptions::default()
        .with_tolerance(1e-7)
        .with_max_bond_dim(24)
        .with_max_oracle_calls(25_000);
    let surr = prepared.compile_surrogate(&obs, &opts, 42).unwrap();
    assert!(surr.report().converged);
    assert!(surr.report().residual < 1e-7);
    // Slots [0..6, 6..12] reorder spatially by qubit to [0, 6, 1, 7, ...].
    assert_eq!(
        surr.report().param_order,
        vec![0, 6, 1, 7, 2, 8, 3, 9, 4, 10, 5, 11]
    );

    assert!(surr.eval_many::<Vec<f64>>(&[]).unwrap().is_empty());
    let test_points = [
        vec![
            0.1, -0.4, 0.7, 1.2, -0.8, 0.3, -1.1, 0.5, 0.2, -0.9, 1.4, -0.2,
        ],
        vec![
            -1.3, 0.8, -0.2, 0.5, 1.1, -0.6, 0.9, -0.3, 1.7, -1.5, 0.4, 0.8,
        ],
    ];
    let batch_vals = surr.eval_many(&test_points).unwrap();
    for (pt, &bv) in test_points.iter().zip(&batch_vals) {
        let live = prepared.expectation_gradient(pt, &obs, 42).unwrap();
        let (val, grad) = surr.eval_and_grad(pt).unwrap();
        assert!((val - bv).abs() < 1e-13);
        assert!(
            (val - live.value).abs() < 1e-11,
            "val mismatch: {val} vs {}",
            live.value
        );
        for (k, (&gs, &gl)) in grad.iter().zip(&live.gradient).enumerate() {
            assert!((gs - gl).abs() < 1e-11, "grad[{k}] mismatch: {gs} vs {gl}");
        }
    }
}

#[test]
fn qaoa_ring_p2_inferred_light_cone_degrees_match_statevector_and_gradient() {
    let (c, params, obs) = build_qaoa_ring(8, 2);
    let mut prepared = PreparedCircuit::with_backend(c, params, BackendKind::Statevector).unwrap();
    let opts = SurrogateOptions::default()
        .with_tolerance(1e-7)
        .with_max_bond_dim(16);
    let surr = prepared.compile_surrogate(&obs, &opts, 42).unwrap();
    assert!(surr.report().converged);
    // On a ring at p=2, each ZZ edge causal cone hits at most [5, 4, 3, 2] gates per slot.
    assert_eq!(surr.report().grid_dims, vec![11, 9, 7, 5]);

    let pt = [0.37, -0.52, 0.81, 0.19];
    let live = prepared.expectation_gradient(&pt, &obs, 42).unwrap();
    let (val, grad) = surr.eval_and_grad(&pt).unwrap();
    assert!((val - live.value).abs() < 1e-11);
    for (k, (&gs, &gl)) in grad.iter().zip(&live.gradient).enumerate() {
        assert!((gs - gl).abs() < 1e-11, "grad[{k}]: {gs} vs {gl}");
    }
}

#[test]
fn noisy_density_matrix_and_custom_1q_kraus_channels_match_exact_expectation_and_gradient() {
    let (c, params, obs) = build_hea_tfim(5, 1);
    let mut nm = NoiseModel::uniform_depolarizing(&c, 0.02);
    nm.after_gate[0].push(NoiseEvent {
        channel: NoiseChannel::AmplitudeDamping { gamma: 0.05 },
        qubits: [0usize].as_slice().into(),
    });
    nm.after_gate[5].push(NoiseEvent {
        channel: NoiseChannel::TwoQubitDepolarizing { p: 0.03 },
        qubits: [0usize, 1usize].as_slice().into(),
    });
    let mut prepared = PreparedCircuit::with_backend(c, params, BackendKind::DensityMatrix)
        .unwrap()
        .noise(nm)
        .unwrap();
    let surr = prepared
        .compile_surrogate(&obs, &SurrogateOptions::default().with_tolerance(1e-8), 42)
        .unwrap();
    assert!(surr.report().converged);

    let pt = [0.43, -0.71, 1.09, -0.28, 0.65];
    let exact = prepared.observable_expectation(&pt, &obs, 42).unwrap().mean;
    let (val, grad) = surr.eval_and_grad(&pt).unwrap();
    assert!((val - exact).abs() < 1e-12);

    let h = 1e-6;
    for k in 0..pt.len() {
        let mut pp = pt;
        let mut pm = pt;
        pp[k] += h;
        pm[k] -= h;
        let fd = (prepared.observable_expectation(&pp, &obs, 42).unwrap().mean
            - prepared.observable_expectation(&pm, &obs, 42).unwrap().mean)
            / (2.0 * h);
        assert!(
            (grad[k] - fd).abs() < 1e-7,
            "noisy grad[{k}]: {} vs fd {fd}",
            grad[k]
        );
    }

    // 1q Custom Kraus channel rotating Z -> X after Rz(theta) must keep Rz in the causal cone.
    let mut cc = Circuit::new(1, 0);
    cc.add_gate(Gate::H, &[0]);
    cc.add_gate(Gate::Rz(0.0), &[0]);
    let cparams = Parameters::from_links(vec![ParamLink::new(1, 0)], 1);
    let mut cnm = NoiseModel::noiseless_for(&cc);
    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
    let h_mat = [
        [Complex64::new(inv_s2, 0.0), Complex64::new(inv_s2, 0.0)],
        [Complex64::new(inv_s2, 0.0), Complex64::new(-inv_s2, 0.0)],
    ];
    cnm.after_gate[1].push(NoiseEvent {
        channel: NoiseChannel::Custom { kraus: vec![h_mat] },
        qubits: [0usize].as_slice().into(),
    });
    let cobs = PauliObservable::from_terms(vec![(1.0, vec![PauliTerm::z(0)])]).unwrap();
    let mut cprep = PreparedCircuit::with_backend(cc, cparams, BackendKind::DensityMatrix)
        .unwrap()
        .noise(cnm)
        .unwrap();
    let csurr = cprep
        .compile_surrogate(&cobs, &SurrogateOptions::default(), 42)
        .unwrap();
    assert_eq!(csurr.report().grid_dims, vec![3]);
    let (v_pi, g_pi) = csurr.eval_and_grad(&[std::f64::consts::PI]).unwrap();
    assert!((v_pi + 1.0).abs() < 1e-12);
    assert!(g_pi[0].abs() < 1e-12);
}

#[test]
fn fused_batch_phase_and_small_amplitude_and_empty_observables_are_exact() {
    // Fused BatchPhase stores only control in targets and phase qubits in payload.
    let mut bp = Circuit::new(2, 0);
    bp.add_gate(Gate::Ry(0.1), &[0]);
    bp.add_gate(Gate::Ry(0.1), &[1]);
    bp.instructions.push(Instruction::Gate {
        gate: Gate::BatchPhase(Box::new(BatchPhaseData {
            phases: vec![(1, Complex64::from_polar(1.0, 0.9))].into(),
        })),
        targets: [0usize].as_slice().into(),
    });
    let bp_params = Parameters::from_links(vec![ParamLink::new(0, 0), ParamLink::new(1, 1)], 2);
    let bp_obs = PauliObservable::from_terms(vec![(1.0, vec![PauliTerm::x(1)])]).unwrap();
    let mut bp_prep =
        PreparedCircuit::with_backend(bp, bp_params, BackendKind::Statevector).unwrap();
    let bp_surr = bp_prep
        .compile_surrogate(&bp_obs, &SurrogateOptions::default(), 42)
        .unwrap();
    assert_eq!(bp_surr.report().grid_dims, vec![3, 3]);
    let pt = [0.6, -0.4];
    let exact = bp_prep
        .observable_expectation(&pt, &bp_obs, 42)
        .unwrap()
        .mean;
    assert!((bp_surr.eval(&pt).unwrap() - exact).abs() < 1e-12);

    // Small-amplitude observable (1e-14) must not be zeroed by solve_right pivot threshold.
    let (c, params, _) = build_hea_tfim(3, 1);
    let tiny_obs =
        PauliObservable::from_terms(vec![(1e-14, vec![PauliTerm::z(0), PauliTerm::z(2)])]).unwrap();
    let mut tiny_prep =
        PreparedCircuit::with_backend(c.clone(), params.clone(), BackendKind::Statevector).unwrap();
    let tiny_surr = tiny_prep
        .compile_surrogate(
            &tiny_obs,
            &SurrogateOptions::default().with_tolerance(1e-16),
            42,
        )
        .unwrap();
    let tpt = [0.5, -0.8, 1.1];
    let tiny_exact = tiny_prep
        .observable_expectation(&tpt, &tiny_obs, 42)
        .unwrap()
        .mean;
    assert!(tiny_exact.abs() > 1e-16);
    assert!((tiny_surr.eval(&tpt).unwrap() - tiny_exact).abs() < 1e-26);

    // Identity-only and explicit degrees override.
    let id_obs = PauliObservable::from_terms(vec![(2.5, vec![])]).unwrap();
    let mut id_prep =
        PreparedCircuit::with_backend(c.clone(), params.clone(), BackendKind::Statevector).unwrap();
    let id_surr = id_prep
        .compile_surrogate(&id_obs, &SurrogateOptions::default(), 42)
        .unwrap();
    assert_eq!(id_surr.report().grid_dims, vec![1, 1, 1]);
    assert!((id_surr.eval(&tpt).unwrap() - 2.5).abs() < 1e-14);

    let empty_obs = PauliObservable::new();
    let empty_surr = id_prep
        .compile_surrogate(
            &empty_obs,
            &SurrogateOptions::default().with_degrees(vec![1, 1, 1]),
            42,
        )
        .unwrap();
    assert_eq!(empty_surr.eval(&tpt).unwrap(), 0.0);
}

#[test]
fn guards_reject_invalid_options_stochastic_backend_scales_degrees_budget_and_nonconvergence() {
    // Fractional scale rejected.
    let mut c = Circuit::new(1, 0);
    c.add_gate(Gate::Ry(0.1), &[0]);
    let params = Parameters::from_links(
        vec![ParamLink {
            instruction: 0,
            slot: 0,
            scale: 0.5,
            offset: 0.0,
        }],
        1,
    );
    let obs = PauliObservable::from_terms(vec![(1.0, vec![PauliTerm::z(0)])]).unwrap();
    let mut prepared = PreparedCircuit::with_backend(c, params, BackendKind::Statevector).unwrap();
    assert!(matches!(
        prepared.compile_surrogate(&obs, &SurrogateOptions::default(), 42),
        Err(PrismError::InvalidParameter { .. })
    ));

    // StochasticPauli rejected upfront.
    let (sc, sp, so) = build_hea_tfim(3, 1);
    let mut sprep = PreparedCircuit::with_backend(
        sc.clone(),
        sp.clone(),
        BackendKind::StochasticPauli { num_samples: 64 },
    )
    .unwrap();
    assert!(matches!(
        sprep.compile_surrogate(&so, &SurrogateOptions::default(), 42),
        Err(PrismError::IncompatibleBackend { .. })
    ));

    // Invalid option bounds rejected.
    let mut vprep = PreparedCircuit::with_backend(sc, sp, BackendKind::Statevector).unwrap();
    for bad_opts in [
        SurrogateOptions::default().with_tolerance(0.0),
        SurrogateOptions::default().with_tolerance(-1e-6),
        SurrogateOptions::default().with_tolerance(f64::NAN),
        SurrogateOptions::default().with_tolerance(f64::INFINITY),
        SurrogateOptions::default().with_max_bond_dim(0),
        SurrogateOptions::default().with_max_sweeps(0),
        SurrogateOptions::default().with_max_oracle_calls(0),
        SurrogateOptions::default().with_degrees(vec![1]),
        SurrogateOptions::default().with_degrees(vec![40_000, 1, 1]),
    ] {
        assert!(matches!(
            vprep.compile_surrogate(&so, &bad_opts, 42),
            Err(PrismError::InvalidParameter { .. })
        ));
    }

    // Inferred degree overflow rejected unless raised.
    let (qc, qp, qo) = build_qaoa_ring(8, 2);
    let mut qprep = PreparedCircuit::with_backend(qc, qp, BackendKind::Statevector).unwrap();
    assert!(matches!(
        qprep.compile_surrogate(
            &qo,
            &SurrogateOptions::default().with_max_degree_per_param(3),
            42
        ),
        Err(PrismError::InvalidParameter { .. })
    ));

    // Tight oracle call cap aborts cleanly.
    let (hc, hp, ho) = build_hea_tfim(6, 2);
    let mut hprep = PreparedCircuit::with_backend(hc, hp, BackendKind::Statevector).unwrap();
    assert!(matches!(
        hprep.compile_surrogate(
            &ho,
            &SurrogateOptions::default().with_max_oracle_calls(50),
            42
        ),
        Err(PrismError::InvalidParameter { .. })
    ));

    // Deep L=4 circuit with tiny bond cap fails strictly by default, succeeds with flag.
    let (dc, dp, d_obs) = build_hea_tfim(4, 4);
    let mut dprep = PreparedCircuit::with_backend(dc, dp, BackendKind::Statevector).unwrap();
    let strict_opts = SurrogateOptions::default()
        .with_tolerance(1e-6)
        .with_max_bond_dim(2)
        .with_max_sweeps(2)
        .with_max_oracle_calls(2_000);
    assert!(matches!(
        dprep.compile_surrogate(&d_obs, &strict_opts, 42),
        Err(PrismError::InvalidParameter { .. })
    ));
    let approx = dprep
        .compile_surrogate(&d_obs, &strict_opts.with_allow_unconverged(true), 42)
        .unwrap();
    assert!(!approx.report().converged);
    assert!(approx.report().oracle_calls <= 2_000);

    // Eval arity and NaN validation.
    assert!(approx.eval(&[0.0]).is_err());
    let mut bad = vec![0.0; approx.num_params()];
    bad[0] = f64::NAN;
    assert!(approx.eval(&bad).is_err());
    let mut short_grad = vec![0.0; 1];
    assert!(
        approx
            .eval_and_grad_into(&vec![0.0; approx.num_params()], &mut short_grad)
            .is_err()
    );
}

#[test]
fn surrogate_compilation_is_deterministic_for_a_fixed_seed() {
    let (c, params, obs) = build_hea_tfim(5, 1);
    let mut p1 =
        PreparedCircuit::with_backend(c.clone(), params.clone(), BackendKind::Statevector).unwrap();
    let mut p2 = PreparedCircuit::with_backend(c, params, BackendKind::Statevector).unwrap();
    let opts = SurrogateOptions::default().with_tolerance(1e-8);
    let s1 = p1.compile_surrogate(&obs, &opts, 0xDEAD_BEEF).unwrap();
    let s2 = p2.compile_surrogate(&obs, &opts, 0xDEAD_BEEF).unwrap();
    assert_eq!(s1, s2);
    let pt = [0.2, -0.5, 0.9, 1.3, -1.1];
    assert_eq!(
        s1.eval(&pt).unwrap().to_bits(),
        s2.eval(&pt).unwrap().to_bits()
    );
}

#[test]
fn multi_qubit_pauli_rot_and_global_observable_verify_via_holdout_probes() {
    let mut c = Circuit::new(4, 0);
    let mut links = Vec::new();
    for q in 0..4 {
        let idx = c.instructions.len();
        c.add_gate(Gate::Ry(0.1), &[q]);
        links.push(ParamLink::new(idx, q));
    }
    let idx = c.instructions.len();
    c.add_pauli_rotation(
        0.1,
        &[
            PauliTerm::new(0, PauliAxis::X),
            PauliTerm::new(1, PauliAxis::Y),
            PauliTerm::new(2, PauliAxis::Z),
        ],
    );
    links.push(ParamLink::new(idx, 4));
    let params = Parameters::from_links(links, 5);
    let obs = PauliObservable::from_terms(vec![(
        1.0,
        vec![
            PauliTerm::z(0),
            PauliTerm::z(1),
            PauliTerm::z(2),
            PauliTerm::z(3),
        ],
    )])
    .unwrap();
    let mut prepared = PreparedCircuit::with_backend(c, params, BackendKind::Statevector).unwrap();
    let surr = prepared
        .compile_surrogate(&obs, &SurrogateOptions::default().with_tolerance(1e-7), 42)
        .unwrap();
    assert!(surr.report().converged);
    let pt = [0.41, -0.63, 0.87, -0.29, 0.55];
    let live = prepared.expectation_gradient(&pt, &obs, 42).unwrap();
    let (val, grad) = surr.eval_and_grad(&pt).unwrap();
    assert!((val - live.value).abs() < 1e-11);
    for (k, (&gs, &gl)) in grad.iter().zip(&live.gradient).enumerate() {
        assert!((gs - gl).abs() < 1e-11, "grad[{k}]: {gs} vs {gl}");
    }
}
