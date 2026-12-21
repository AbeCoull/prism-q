use num_complex::Complex64;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::*;
use crate::circuit::Circuit;
use crate::circuit::parameter::{ParamLink, Parameters};
use crate::engines::noise::{NoiseEvent, NoiseModel};
use crate::engines::unified_pauli::PauliTerm;
use crate::gates::Gate;
use crate::observable::PauliObservable;
use crate::sim::gradient::run_expectation_gradient;
use crate::sim::noise::{
    GateFilter, NoiseBuilder, NoiseChannel, density_matrix_expectation_values,
};
use crate::sim::{BackendKind, simulate};

fn build_hea(n: usize, layers: usize, seed: u64) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut c = Circuit::new(n, 0);
    let pi = std::f64::consts::PI;
    for l in 0..layers {
        for q in 0..n {
            c.add_gate(Gate::Ry(rng.random_range(-pi..pi)), &[q]);
            c.add_gate(Gate::Rz(rng.random_range(-pi..pi)), &[q]);
        }
        let mut q = l % 2;
        while q + 1 < n {
            c.add_gate(Gate::Cx, &[q, q + 1]);
            q += 2;
        }
    }
    c
}

#[test]
fn spectral_dm_matches_density_matrix_exactly_under_1q_and_2q_channels() {
    let n = 4;
    let mut c = build_hea(n, 2, 42);
    c.add_reset(1);
    c.add_gate(Gate::Ry(0.4), &[1]);
    c.add_gate(Gate::Rzz(0.3), &[0, 2]);

    let zz_p = 0.015_f64;
    let diag = |scale: f64, signs: [f64; 4]| {
        let mut m = [[Complex64::new(0.0, 0.0); 4]; 4];
        for (i, &s) in signs.iter().enumerate() {
            m[i][i] = Complex64::new(scale * s, 0.0);
        }
        m
    };
    let kraus_zz = NoiseChannel::Kraus2q {
        kraus: vec![
            diag((1.0 - zz_p).sqrt(), [1.0, 1.0, 1.0, 1.0]),
            diag(zz_p.sqrt(), [1.0, -1.0, -1.0, 1.0]),
        ],
    };

    let noise = NoiseBuilder::new()
        .after_gates(
            GateFilter::all().named("ry"),
            NoiseChannel::Depolarizing { p: 0.01 },
        )
        .after_gates(
            GateFilter::all().named("rz"),
            NoiseChannel::ThermalRelaxation {
                t1: 50e-6,
                t2: 40e-6,
                gate_time: 100e-9,
                excited_population: 0.05,
            },
        )
        .after_gates_joint(
            GateFilter::all().named("cx"),
            NoiseChannel::TwoQubitDepolarizing { p: 0.02 },
        )
        .after_gates_joint(GateFilter::all().named("rzz"), kraus_zz)
        .build(&c)
        .unwrap();

    let obs: Vec<Vec<PauliTerm>> = (0..n)
        .map(|q| vec![PauliTerm::z(q)])
        .chain((0..n).map(|q| vec![PauliTerm::x(q)]))
        .chain([(vec![PauliTerm::y(0), PauliTerm::z(2)])])
        .collect();
    let exact = density_matrix_expectation_values(&c, &obs, Some(&noise), 42).unwrap();

    let opts = SpectralDmOptions {
        max_rank: 1 << n,
        eigen_cutoff: 1e-15,
        fuse_unitary_runs: true,
    };
    let mut st = SpectralDmState::new(n, opts).unwrap();
    st.evolve(&c, Some(&noise)).unwrap();
    let got = st.pauli_expectations(&obs).unwrap();

    for (g, e) in got.iter().zip(exact.iter()) {
        assert!((g - e).abs() < 1e-11, "got {g}, exact {e}");
    }
    assert!((st.trace() - 1.0).abs() < 1e-11);
    assert!(st.discarded_trace() < 1e-13);

    // Verify full entrywise (real + imag, including off diagonal entries) density matrix
    // export matches DensityMatrixBackend.
    let dm = crate::sim::noise::evolve_density_matrix(
        &BackendKind::DensityMatrix,
        &c,
        Some(&noise),
        None,
        42,
        &ResolvedLimits::process_default(),
    )
    .unwrap();
    let rho_exact = dm.density_matrix().unwrap();
    let rho_spectral = st.export_density_matrix().unwrap();
    assert_eq!(rho_spectral.len(), rho_exact.len());
    let max_entry_err = rho_spectral
        .iter()
        .zip(rho_exact.iter())
        .map(|(a, b)| (a - b).norm())
        .fold(0.0f64, f64::max);
    assert!(max_entry_err < 1e-11, "max DM entry err = {max_entry_err}");
    assert!((st.purity() - dm.purity()).abs() < 1e-11);

    let probs_spectral = st.probabilities().unwrap();
    let exact_probs = simulate(&c)
        .backend(BackendKind::DensityMatrix)
        .noise(&noise)
        .seed(42)
        .run()
        .unwrap()
        .probabilities
        .unwrap()
        .to_vec();
    for (p, ep) in probs_spectral.iter().zip(exact_probs.iter()) {
        assert!((p - ep).abs() < 1e-11, "prob {p} vs {ep}");
    }
}

#[test]
fn spectral_dm_truncation_certificate_bounds_realized_error() {
    let n = 8;
    let c = build_hea(n, 3, 0xDEAD_BEEF);
    let noise = NoiseBuilder::new()
        .after_gates(
            GateFilter::all().arity(1),
            NoiseChannel::Depolarizing { p: 0.002 },
        )
        .build(&c)
        .unwrap();
    let obs: Vec<Vec<PauliTerm>> = (0..n).map(|q| vec![PauliTerm::z(q)]).collect();
    let exact = density_matrix_expectation_values(&c, &obs, Some(&noise), 42).unwrap();

    for &r_max in &[4usize, 8, 16, 32] {
        let mut st = SpectralDmState::new(
            n,
            SpectralDmOptions {
                max_rank: r_max,
                eigen_cutoff: 1e-14,
                fuse_unitary_runs: true,
            },
        )
        .unwrap();
        st.evolve(&c, Some(&noise)).unwrap();
        let got = st.pauli_expectations(&obs).unwrap();
        let max_err = got
            .iter()
            .zip(exact.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_err <= st.discarded_trace() + 1e-11,
            "r_max={r_max}: realized err {max_err} exceeded discarded_trace {}",
            st.discarded_trace()
        );
    }
}

#[test]
fn spectral_dm_gradient_matches_unitary_adjoint_with_shared_params() {
    let n = 5;
    let mut c = Circuit::new(n, 0);
    c.add_gate(Gate::Rx(0.3), &[0]);
    c.add_gate(Gate::Ry(-0.7), &[1]);
    c.add_gate(Gate::Rz(0.5), &[2]);
    c.add_gate(Gate::P(0.4), &[3]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Rzz(0.6), &[1, 2]);
    c.add_gate(Gate::Cx, &[2, 3]);
    c.add_gate(Gate::Ry(0.25), &[4]);
    c.add_gate(Gate::Cx, &[3, 4]);
    c.add_gate(Gate::Rx(0.3), &[4]);

    let links = vec![
        ParamLink::new(0, 0),
        ParamLink::new(1, 1),
        ParamLink::new(2, 2),
        ParamLink::new(3, 3),
        ParamLink::new(5, 4),
        ParamLink::new(7, 5),
        ParamLink {
            instruction: 9,
            slot: 0,
            scale: 1.5,
            offset: 0.0,
        },
    ];
    let params = Parameters::from_links(links, 6);
    let ham = PauliObservable::from_terms([
        (0.7, vec![PauliTerm::z(0), PauliTerm::x(4)]),
        (-0.4, vec![PauliTerm::y(1), PauliTerm::z(3)]),
        (0.3, vec![PauliTerm::z(2)]),
    ])
    .unwrap();

    let ref_grad = run_expectation_gradient(&c, &ham, &params, 42).unwrap();
    let got =
        run_spectral_dm_gradient(&c, None, &ham, &params, SpectralDmOptions::default()).unwrap();

    assert!((got.value - ref_grad.value).abs() < 1e-12);
    for (g, r) in got.gradient.iter().zip(ref_grad.gradient.iter()) {
        assert!((g - r).abs() < 1e-11, "got {g} vs ref {r}");
    }
}

#[test]
fn spectral_dm_noisy_adjoint_gradient_matches_exact_dm_shift() {
    let n = 4;
    let c = build_hea(n, 3, 123);
    let params = Parameters::all_rotations(&c);
    let ham = PauliObservable::from_terms([
        (0.8, vec![PauliTerm::z(0)]),
        (-0.5, vec![PauliTerm::x(1), PauliTerm::z(2)]),
        (0.6, vec![PauliTerm::y(2), PauliTerm::y(3)]),
    ])
    .unwrap();

    let noise = NoiseBuilder::new()
        .after_gates(
            GateFilter::all().named("ry"),
            NoiseChannel::Depolarizing { p: 0.01 },
        )
        .after_gates(
            GateFilter::all().named("rz"),
            NoiseChannel::AmplitudeDamping { gamma: 0.015 },
        )
        .after_gates_joint(
            GateFilter::all().named("cx"),
            NoiseChannel::TwoQubitDepolarizing { p: 0.02 },
        )
        .build(&c)
        .unwrap();

    let dm_shift = simulate(&c)
        .backend(BackendKind::DensityMatrix)
        .noise(&noise)
        .seed(42)
        .expectation_gradient_shift(&ham, &params)
        .unwrap();

    // Untruncated spectral DM gradient must agree with exact DM shift to machine precision.
    let exact_opts = SpectralDmOptions {
        max_rank: 1 << n,
        eigen_cutoff: 1e-15,
        fuse_unitary_runs: false,
    };
    let got = run_spectral_dm_gradient(&c, Some(&noise), &ham, &params, exact_opts).unwrap();
    assert!((got.value - dm_shift.value).abs() < 1e-11);
    for (i, (g, r)) in got
        .gradient
        .iter()
        .zip(dm_shift.gradient.iter())
        .enumerate()
    {
        assert!(
            (g - r).abs() < 1e-10,
            "param {i}: spectral adjoint {g} vs DM shift {r}"
        );
    }

    // Truncated spectral DM gradient at low noise stays tight against exact DM shift.
    let low_noise = NoiseBuilder::new()
        .after_gates(
            GateFilter::all().arity(1),
            NoiseChannel::Depolarizing { p: 5e-4 },
        )
        .build(&c)
        .unwrap();
    let dm_low = simulate(&c)
        .backend(BackendKind::DensityMatrix)
        .noise(&low_noise)
        .seed(42)
        .expectation_gradient_shift(&ham, &params)
        .unwrap();
    let trunc_opts = SpectralDmOptions {
        max_rank: 8,
        eigen_cutoff: 1e-14,
        fuse_unitary_runs: false,
    };
    let got_trunc =
        run_spectral_dm_gradient(&c, Some(&low_noise), &ham, &params, trunc_opts).unwrap();
    assert!((got_trunc.value - dm_low.value).abs() < 5e-3);
    for (i, (g, r)) in got_trunc
        .gradient
        .iter()
        .zip(dm_low.gradient.iter())
        .enumerate()
    {
        assert!(
            (g - r).abs() < 5e-3,
            "truncated param {i}: {g} vs {r} (cert={})",
            got_trunc.report.discarded_trace
        );
    }
}

#[test]
fn spectral_dm_rejects_invalid_options_and_unsupported_channels() {
    assert!(
        SpectralDmState::new(
            2,
            SpectralDmOptions {
                max_rank: 0,
                ..Default::default()
            }
        )
        .is_err()
    );
    assert!(SpectralDmState::new(0, SpectralDmOptions::default()).is_err());

    let mut st = SpectralDmState::new(2, SpectralDmOptions::default()).unwrap();
    assert!(
        st.apply_channel(&[0], &NoiseChannel::Leakage { p: 0.01 })
            .is_err()
    );

    let mut meas = Circuit::new(2, 1);
    meas.add_gate(Gate::H, &[0]);
    meas.add_measure(0, 0);
    let before = st.export_density_matrix().unwrap();
    assert!(st.evolve(&meas, None).is_err());
    // Strong error safety: failed evolve must leave state untouched.
    assert_eq!(st.export_density_matrix().unwrap(), before);
}

#[test]
fn spectral_dm_validation_duplicate_targets_nonfinite_and_keep_zero() {
    // Duplicate targets on 2q channel (both n=1 and n=2, p>0 and p==0).
    let mut st1 = SpectralDmState::new(1, SpectralDmOptions::default()).unwrap();
    assert!(
        st1.apply_channel(&[0, 0], &NoiseChannel::TwoQubitDepolarizing { p: 0.1 })
            .is_err()
    );
    assert!(
        st1.apply_channel(&[0, 0], &NoiseChannel::TwoQubitDepolarizing { p: 0.0 })
            .is_err()
    );
    assert!(st1.apply_2q_kraus(0, 0, &[[[ONE; 4]; 4]]).is_err());

    let mut st2 = SpectralDmState::new(2, SpectralDmOptions::default()).unwrap();
    assert!(
        st2.apply_channel(&[0, 0], &NoiseChannel::TwoQubitDepolarizing { p: 0.1 })
            .is_err()
    );
    // Gate target arity and duplicate target checks.
    assert!(st2.apply_gate(&Gate::Cx, &[0]).is_err());
    assert!(st2.apply_gate(&Gate::Cx, &[0, 0]).is_err());
    assert!(st2.apply_gate(&Gate::H, &[2]).is_err());

    // Invalid Kraus entries must be rejected cleanly.
    let nan_1q = [[[Complex64::new(f64::NAN, 0.0), ZERO], [ZERO, ONE]]];
    assert!(st2.apply_1q_kraus(0, &nan_1q).is_err());
    let mut inf_2q = [[ZERO; 4]; 4];
    inf_2q[0][0] = Complex64::new(f64::INFINITY, 0.0);
    assert!(st2.apply_2q_kraus(0, 1, &[inf_2q]).is_err());

    // keep == 0 truncation edge case: evals = [0.5, 0.5] with eigen_cutoff = 0.6 keeps
    // mode 0 and must NOT count it twice in discarded_trace.
    let mut st_hi_cut = SpectralDmState::new(
        1,
        SpectralDmOptions {
            max_rank: 2,
            eigen_cutoff: 0.6,
            fuse_unitary_runs: false,
        },
    )
    .unwrap();
    st_hi_cut.apply_gate(&Gate::H, &[0]).unwrap();
    st_hi_cut
        .apply_channel(&[0], &NoiseChannel::PhaseDamping { gamma: 1.0 })
        .unwrap();
    assert_eq!(st_hi_cut.rank(), 1);
    assert!(
        (st_hi_cut.trace() + st_hi_cut.discarded_trace() - 1.0).abs() < 1e-12,
        "trace {} + discarded {} != 1.0",
        st_hi_cut.trace(),
        st_hi_cut.discarded_trace()
    );
}

#[test]
fn spectral_dm_asymmetric_2q_reversed_targets_and_fusion_equivalence() {
    // Complex asymmetric 2q Kraus channel on reversed target order q0 > q1 vs DensityMatrix.
    let n = 3;
    let mut c = Circuit::new(n, 0);
    c.add_gate(Gate::Ry(0.6), &[0]);
    c.add_gate(Gate::Rx(0.5), &[1]);
    c.add_gate(Gate::H, &[2]);
    c.add_gate(Gate::Cx, &[0, 2]);

    let p = 0.2f64;
    let mut k0 = [[ZERO; 4]; 4];
    let mut k1 = [[ZERO; 4]; 4];
    let s0 = (1.0 - p).sqrt();
    let s1 = p.sqrt();
    for (i, row) in k0.iter_mut().enumerate() {
        row[i] = Complex64::new(s0, 0.0);
    }
    // Complex asymmetric unitary (S on q0, X on q1) scaled by sqrt(p).
    k1[0][1] = Complex64::new(s1, 0.0);
    k1[1][0] = Complex64::new(s1, 0.0);
    k1[2][3] = Complex64::new(0.0, s1);
    k1[3][2] = Complex64::new(0.0, s1);
    let ch = NoiseChannel::Kraus2q {
        kraus: vec![k0, k1],
    };

    let mut nm_rev = NoiseModel::noiseless_for(&c);
    nm_rev.after_gate[c.instructions.len() - 1].push(NoiseEvent {
        qubits: smallvec::smallvec![2, 0],
        channel: ch.clone(),
    });
    let rdm_rev = simulate(&c)
        .backend(BackendKind::DensityMatrix)
        .noise(&nm_rev)
        .seed(42)
        .reduced_density_matrix(&[0, 1, 2])
        .unwrap();

    let mut st = SpectralDmState::new(
        n,
        SpectralDmOptions {
            max_rank: 8,
            eigen_cutoff: 1e-15,
            fuse_unitary_runs: false,
        },
    )
    .unwrap();
    st.evolve(&c, None).unwrap();
    st.apply_channel(&[2, 0], &ch).unwrap();

    let max_err = st
        .export_density_matrix()
        .unwrap()
        .iter()
        .zip(rdm_rev.data.iter())
        .map(|(a, b)| (a - b).norm())
        .fold(0.0f64, f64::max);
    assert!(
        max_err < 1e-12,
        "reversed asymmetric 2q max_err = {max_err}"
    );

    // Verify fuse_unitary_runs = true matches false at n = 10 (>= MIN_QUBITS_FOR_FUSION).
    let c10 = build_hea(10, 2, 77);
    let noise10 = NoiseBuilder::new()
        .after_gates_joint(
            GateFilter::all().named("cx"),
            NoiseChannel::TwoQubitDepolarizing { p: 0.002 },
        )
        .build(&c10)
        .unwrap();
    let mut fused = SpectralDmState::new(
        10,
        SpectralDmOptions {
            max_rank: 16,
            eigen_cutoff: 1e-14,
            fuse_unitary_runs: true,
        },
    )
    .unwrap();
    let mut unfused = SpectralDmState::new(
        10,
        SpectralDmOptions {
            max_rank: 16,
            eigen_cutoff: 1e-14,
            fuse_unitary_runs: false,
        },
    )
    .unwrap();
    fused.evolve(&c10, Some(&noise10)).unwrap();
    unfused.evolve(&c10, Some(&noise10)).unwrap();
    let z0 = vec![PauliTerm::z(0)];
    let z9 = vec![PauliTerm::z(9)];
    assert!(
        (fused.pauli_expectation(&z0).unwrap() - unfused.pauli_expectation(&z0).unwrap()).abs()
            < 1e-11
    );
    assert!(
        (fused.pauli_expectation(&z9).unwrap() - unfused.pauli_expectation(&z9).unwrap()).abs()
            < 1e-11
    );
}

#[test]
fn spectral_dm_gradient_identity_shift_resets_barriers_and_boundaries() {
    use crate::gates::PauliRotData;
    use crate::sim::unified_pauli::PauliAxis;

    // 1. Constant identity shift c0 * I must contribute exact 0.0 to gradient under truncation.
    let mut c1 = Circuit::new(1, 0);
    c1.add_gate(Gate::Ry(0.4), &[0]);
    let n1 = NoiseBuilder::new()
        .after_gates(
            GateFilter::all().named("ry"),
            NoiseChannel::PhaseDamping { gamma: 0.5 },
        )
        .build(&c1)
        .unwrap();
    let p1 = Parameters::all_rotations(&c1);
    let h_plain = PauliObservable::from_terms([(1.0, vec![PauliTerm::z(0)])]).unwrap();
    let h_shifted =
        PauliObservable::from_terms([(100.0, vec![]), (1.0, vec![PauliTerm::z(0)])]).unwrap();
    let trunc1 = SpectralDmOptions {
        max_rank: 1,
        eigen_cutoff: 1e-14,
        fuse_unitary_runs: false,
    };
    let g_plain = run_spectral_dm_gradient(&c1, Some(&n1), &h_plain, &p1, trunc1).unwrap();
    let g_shift = run_spectral_dm_gradient(&c1, Some(&n1), &h_shifted, &p1, trunc1).unwrap();
    assert!((g_plain.gradient[0] - g_shift.gradient[0]).abs() < 1e-14);
    assert!((g_shift.value - (g_plain.value + 100.0 * g_shift.report.trace)).abs() < 1e-12);

    // 2. Unitary prefix before first checkpoint, Reset, Barrier, P/Rzz/PauliRot, zero rate noise,
    // and suffix trainable gates vs exact DM shift.
    let mut c = Circuit::new(3, 0);
    c.add_gate(Gate::Ry(0.5), &[0]); // idx 0: unitary prefix before first noise
    c.add_gate(Gate::Cx, &[0, 1]); // idx 1: unitary prefix
    c.add_gate(Gate::P(0.3), &[1]); // idx 2: noise attached here (first checkpoint)
    c.add_reset(0); // idx 3: reset
    c.add_gate(Gate::Rzz(0.4), &[0, 2]); // idx 4: Rzz + zero rate noise
    c.add_barrier(&[0, 1, 2]); // idx 5: barrier + noise
    c.add_gate(
        Gate::PauliRot(Box::new(PauliRotData {
            axes: vec![PauliAxis::X, PauliAxis::Y],
            theta: 0.35,
        })),
        &[1, 2],
    ); // idx 6: trailing unitary suffix

    let mut nm = NoiseModel::noiseless_for(&c);
    nm.after_gate[2].push(NoiseEvent {
        qubits: smallvec::smallvec![1],
        channel: NoiseChannel::Depolarizing { p: 0.05 },
    });
    nm.after_gate[4].push(NoiseEvent {
        qubits: smallvec::smallvec![0],
        channel: NoiseChannel::Depolarizing { p: 0.0 },
    });
    nm.after_gate[5].push(NoiseEvent {
        qubits: smallvec::smallvec![2],
        channel: NoiseChannel::AmplitudeDamping { gamma: 0.08 },
    });

    let ham = PauliObservable::from_terms([
        (0.7, vec![PauliTerm::z(0)]),
        (-0.5, vec![PauliTerm::x(1), PauliTerm::z(2)]),
    ])
    .unwrap();
    let opts = SpectralDmOptions {
        max_rank: 8,
        eigen_cutoff: 1e-15,
        fuse_unitary_runs: false,
    };

    // Full parameter set (covers prefix < first_cp_idx, reset, barrier, suffix).
    // Compare against exact DensityMatrixBackend central finite differences.
    let params_all = Parameters::all_rotations(&c);
    let eval_dm_ham = |circ: &Circuit| -> f64 {
        let obs_terms: Vec<Vec<PauliTerm>> = ham.terms().iter().map(|(_, t)| t.clone()).collect();
        let vals = density_matrix_expectation_values(circ, &obs_terms, Some(&nm), 42).unwrap();
        ham.terms()
            .iter()
            .zip(vals.iter())
            .map(|((coeff, _), v)| coeff * v)
            .sum()
    };
    let ref_val = eval_dm_ham(&c);
    let base_vals = params_all.values(&c).unwrap();
    let eps = 1e-6;
    let mut ref_grad = Vec::with_capacity(base_vals.len());
    for slot in 0..base_vals.len() {
        let mut plus = base_vals.clone();
        let mut minus = base_vals.clone();
        plus[slot] += eps;
        minus[slot] -= eps;
        let c_plus = params_all.bind(&c, &plus).unwrap();
        let c_minus = params_all.bind(&c, &minus).unwrap();
        ref_grad.push((eval_dm_ham(&c_plus) - eval_dm_ham(&c_minus)) / (2.0 * eps));
    }

    let got_all = run_spectral_dm_gradient(&c, Some(&nm), &ham, &params_all, opts).unwrap();
    assert!((got_all.value - ref_val).abs() < 1e-11);
    for (g, r) in got_all.gradient.iter().zip(ref_grad.iter()) {
        assert!((g - r).abs() < 1e-7, "got {g} vs dm fd {r}");
    }

    // Trailing suffix only (earliest > last_nonunitary).
    let params_tail = Parameters::from_links(vec![ParamLink::new(6, 0)], 1);
    let got_tail = run_spectral_dm_gradient(&c, Some(&nm), &ham, &params_tail, opts).unwrap();
    assert!((got_tail.gradient[0] - ref_grad[3]).abs() < 1e-7);

    // Empty params.
    let params_empty = Parameters::from_links(vec![], 0);
    let got_empty = run_spectral_dm_gradient(&c, Some(&nm), &ham, &params_empty, opts).unwrap();
    assert!(got_empty.gradient.is_empty());
    assert!((got_empty.value - ref_val).abs() < 1e-11);

    // QftBlock rejection.
    let mut qft = Circuit::new(2, 0);
    qft.add_gate(
        Gate::QftBlock {
            start: 0,
            num: 2,
            inverse: false,
            swaps: true,
            big_endian: true,
        },
        &[0, 1],
    );
    assert!(run_spectral_dm_gradient(&qft, None, &ham, &params_empty, opts).is_err());
}

#[test]
fn spectral_dm_hermitian_jacobi_evd_preserves_signed_and_graded_spectrum() {
    // Construct a Hermitian matrix with eigenvalues spanning 1.0 down to 1e-12 plus a
    // tiny negative numerical noise eigenvalue -5e-16, conjugated by a complex unitary.
    let diag = [1.0, 1e-4, 1e-12, 0.0, -5e-16];
    let dim = diag.len();
    // Deterministic unitary via Householder reflection H = I - 2 u u^H / ||u||^2.
    let u = [
        Complex64::new(0.5, 0.3),
        Complex64::new(-0.4, 0.2),
        Complex64::new(0.1, -0.6),
        Complex64::new(0.7, 0.1),
        Complex64::new(-0.2, 0.5),
    ];
    let norm_sq: f64 = u.iter().map(|z| z.norm_sqr()).sum();
    let mut h = vec![ZERO; dim * dim];
    for c in 0..dim {
        for r in 0..dim {
            let delta = if r == c { ONE } else { ZERO };
            h[c * dim + r] = delta - (u[r] * u[c].conj()) * (2.0 / norm_sq);
        }
    }
    // G = H * diag * H^H.
    let mut g = vec![ZERO; dim * dim];
    for c in 0..dim {
        for r in 0..dim {
            let mut sum = ZERO;
            for k in 0..dim {
                sum += h[k * dim + r] * diag[k] * h[k * dim + c].conj();
            }
            g[c * dim + r] = sum;
        }
    }

    let (evals, evecs) = hermitian_jacobi_evd_descending(&g, dim).unwrap();
    for (got, exact) in evals.iter().zip(diag.iter()) {
        assert!((got - exact).abs() < 1e-13, "ev {got} vs {exact}");
    }
    // Negative rounding noise stays at most zero (not flipped positive by SVD).
    assert!(evals[4] <= 1e-15);

    // Check full unitarity V^H V = I.
    for c in 0..dim {
        for r in 0..dim {
            let mut dot = ZERO;
            for k in 0..dim {
                dot += evecs[r * dim + k].conj() * evecs[c * dim + k];
            }
            let target = if r == c { ONE } else { ZERO };
            assert!((dot - target).norm() < 1e-12, "V^H V[{r},{c}] = {dot}");
        }
    }
}

#[test]
fn spectral_dm_respects_resource_limits() {
    let mut lim = crate::Limits::new();
    lim.max_statevector_qubits = Some(3);
    lim.max_probability_qubits = Some(2);
    let resolved = ResolvedLimits::resolve(Some(&lim));

    // n=3, r=1 fits (2^3 = 8 amplitudes <= 2^3).
    let mut st =
        SpectralDmState::new_with_limits(3, SpectralDmOptions::default(), &resolved).unwrap();
    // Probability export exceeds max_probability_qubits = 2.
    assert!(matches!(
        st.probabilities(),
        Err(PrismError::ResourceLimit(_))
    ));
    // Growing rank past budget (r=2 at n=3 needs 16 > 8 amps) fails with ResourceLimit.
    st.apply_gate(&Gate::H, &[0]).unwrap();
    assert!(matches!(
        st.apply_channel(&[0], &NoiseChannel::Depolarizing { p: 0.1 }),
        Err(PrismError::ResourceLimit(_))
    ));
}

#[test]
fn spectral_dm_ket_pool_respects_max_rank_cap_across_shrink_and_grow() {
    let opts = SpectralDmOptions {
        max_rank: 4,
        eigen_cutoff: 1e-14,
        fuse_unitary_runs: true,
    };
    let mut st = SpectralDmState::new(4, opts).unwrap();
    for q in 0..4 {
        st.apply_gate(&Gate::H, &[q]).unwrap();
        st.apply_channel(&[q], &NoiseChannel::Depolarizing { p: 0.1 })
            .unwrap();
        assert!(st.kets.len() + st.ket_pool.len() <= opts.max_rank);
    }
    assert_eq!(st.rank(), 4);
    for q in 0..4 {
        st.apply_reset(q).unwrap();
        assert!(st.kets.len() + st.ket_pool.len() <= opts.max_rank);
    }
    assert_eq!(st.rank(), 1);
    assert!(st.ket_pool.len() < opts.max_rank);
    for q in 0..3 {
        st.apply_gate(&Gate::Ry(0.6), &[q]).unwrap();
        st.apply_channel(&[q], &NoiseChannel::Depolarizing { p: 0.08 })
            .unwrap();
        assert!(st.kets.len() + st.ket_pool.len() <= opts.max_rank);
    }
    assert!(st.rank() > 1);

    // Checkpoint restore must also preserve kets.len() + ket_pool.len() <= max_rank.
    let snap = st.snapshot_kets().unwrap();
    for q in 0..4 {
        st.apply_reset(q).unwrap();
    }
    assert_eq!(st.rank(), 1);
    st.restore_kets_clone(&snap).unwrap();
    assert!(st.kets.len() + st.ket_pool.len() <= opts.max_rank);
    for q in 0..4 {
        st.apply_reset(q).unwrap();
    }
    st.restore_kets_owned(snap);
    assert!(st.kets.len() + st.ket_pool.len() <= opts.max_rank);
}

#[test]
fn spectral_dm_10q_scratch_reuse_1q_and_2q_kraus_matches_exact() {
    let n = 10;
    let mut circuit = Circuit::new(n, 0);
    for q in 0..n {
        circuit.add_gate(Gate::Ry(0.21 * (q + 1) as f64), &[q]);
    }
    for q in 0..n - 1 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    let mut noise = NoiseModel::uniform_depolarizing(&circuit, 0.01);
    noise.after_gate[n].push(NoiseEvent {
        channel: NoiseChannel::TwoQubitDepolarizing { p: 0.02 },
        qubits: smallvec::smallvec![0, 1],
    });
    let opts = SpectralDmOptions {
        max_rank: 8,
        eigen_cutoff: 1e-14,
        fuse_unitary_runs: true,
    };
    let mut st = SpectralDmState::new(n, opts).unwrap();
    st.evolve(&circuit, Some(&noise)).unwrap();
    assert!(st.kets.len() + st.ket_pool.len() <= opts.max_rank);
    let probs = st.probabilities().unwrap();
    let total_prob: f64 = probs.iter().sum();
    assert!((total_prob + st.discarded_trace() - 1.0).abs() < 1e-10);
    let z0 = st.pauli_expectation(&[PauliTerm::z(0)]).unwrap();
    let exact_z0 = simulate(&circuit)
        .backend(BackendKind::DensityMatrix)
        .noise(&noise)
        .seed(42)
        .expectation_values(&[vec![PauliTerm::z(0)]])
        .unwrap()[0];
    assert!(
        (z0 - exact_z0).abs() <= st.discarded_trace() + 1e-10,
        "z0={z0} vs exact={exact_z0} (discarded={})",
        st.discarded_trace()
    );
}

#[cfg(feature = "gpu")]
#[test]
fn symmetric_jacobi_and_kraus_dephasing_helpers() {
    use super::linalg_real::{dephase_kraus_1q, symmetric_jacobi_evd_descending};

    let mat = [
        4.0, 1.0, 0.5, // col 0
        1.0, 3.0, -0.25, // col 1
        0.5, -0.25, 2.0, // col 2
    ];
    let (evals, evecs) = symmetric_jacobi_evd_descending(&mat, 3).unwrap();
    assert!(evals[0] >= evals[1] && evals[1] >= evals[2]);
    let trace_sum: f64 = evals.iter().sum();
    assert!((trace_sum - 9.0).abs() < 1e-12);
    for col in 0..3 {
        let mut norm2 = 0.0;
        for row in 0..3 {
            let v = evecs[col * 3 + row];
            norm2 += v * v;
        }
        assert!((norm2 - 1.0).abs() < 1e-12);
    }

    // Pauli Y is real up to global factor i; relative phase (I + iX)/sqrt(2) is not.
    let y_op = [
        [Complex64::new(0.0, 0.0), Complex64::new(0.0, -1.0)],
        [Complex64::new(0.0, 1.0), Complex64::new(0.0, 0.0)],
    ];
    assert!(dephase_kraus_1q(&[y_op]).is_some());
    let s = 0.5_f64.sqrt();
    let non_real = [
        [Complex64::new(s, 0.0), Complex64::new(0.0, s)],
        [Complex64::new(0.0, s), Complex64::new(s, 0.0)],
    ];
    assert!(dephase_kraus_1q(&[non_real]).is_none());
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_spectral_real_mode_retention_and_promotion() {
    let Ok(ctx) = crate::gpu::GpuContext::new(0) else {
        return;
    };
    let opts = SpectralDmOptions::default();
    let mut st = SpectralDmState::new_with_gpu(4, opts, ctx.clone()).unwrap();
    assert!(st.gpu.as_ref().unwrap().is_real());

    // Real gates plus depolarizing and amplitude damping keep the state in 8 B/amp real mode.
    let mut c = Circuit::new(4, 0);
    c.add_gate(Gate::Ry(0.42), &[0]);
    c.add_gate(Gate::H, &[1]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Y, &[2]);
    let mut noise = NoiseModel::uniform_depolarizing(&c, 0.01);
    noise.after_gate[2].push(NoiseEvent {
        channel: NoiseChannel::TwoQubitDepolarizing { p: 0.02 },
        qubits: smallvec::smallvec![0, 1],
    });
    st.evolve(&c, Some(&noise)).unwrap();
    assert!(st.gpu.as_ref().unwrap().is_real());

    // A non-real gate promotes to complex mode in place.
    st.apply_gate(&Gate::Rz(0.37), &[0]).unwrap();
    assert!(!st.gpu.as_ref().unwrap().is_real());

    // A Y-asymmetric custom Kraus channel also promotes cleanly from real mode.
    let mut st2 = SpectralDmState::new_with_gpu(3, opts, ctx).unwrap();
    st2.apply_gate(&Gate::Ry(0.5), &[0]).unwrap();
    assert!(st2.gpu.as_ref().unwrap().is_real());
    let s = 0.5_f64.sqrt();
    let k0 = [
        [Complex64::new(0.8_f64.sqrt(), 0.0), ZERO],
        [ZERO, Complex64::new(0.8_f64.sqrt(), 0.0)],
    ];
    let a = 0.2_f64.sqrt() * s;
    let k1 = [
        [Complex64::new(a, 0.0), Complex64::new(0.0, a)],
        [Complex64::new(0.0, a), Complex64::new(a, 0.0)],
    ];
    st2.apply_1q_kraus(0, &[k0, k1]).unwrap();
    assert!(!st2.gpu.as_ref().unwrap().is_real());
}
