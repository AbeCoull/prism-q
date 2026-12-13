use std::f64::consts::FRAC_PI_4;

use num_complex::Complex64;

use super::super::pauli_path::{
    run_pauli_path_marginals, run_pauli_path_observable, run_pauli_path_observable_budgeted,
    run_pauli_path_observable_from_state, run_pauli_path_observable_with,
    run_pauli_path_observables_with, run_pauli_path_subset_probabilities,
};
#[cfg(feature = "parallel")]
use super::super::spd::{InlinePauli, SpdDiscardStats, SpdKey, WeightedPauliSum};
use super::super::spd::{
    SpdTruncation, run_spd, run_spd_observable, run_spd_observable_from_state,
    run_spd_observables_with,
};
use super::super::spp::{
    coalesce_cliffords, run_spp_observable, run_spp_observable_from_state, run_spp_observables,
};
use super::super::{PauliInitialState, PauliTerm};
use crate::backend::Backend;
use crate::backend::statevector::StatevectorBackend;
use crate::circuit::Circuit;
use crate::circuit::noise::{NoiseChannel, NoiseModel};
use crate::gates::Gate;
use crate::sim::{BackendKind, simulate};
use crate::{GateFilter, NoiseBuilder};

fn dm_expectation(circuit: &Circuit, noise: Option<&NoiseModel>, obs: &[PauliTerm]) -> f64 {
    let mut builder = simulate(circuit).backend(BackendKind::DensityMatrix);
    if let Some(model) = noise {
        builder = builder.noise(model);
    }
    builder
        .seed(42)
        .expectation_values(&[obs.to_vec()])
        .unwrap()[0]
}

fn dm_probs(circuit: &Circuit, noise: Option<&NoiseModel>) -> Vec<f64> {
    let mut builder = simulate(circuit).backend(BackendKind::DensityMatrix);
    if let Some(model) = noise {
        builder = builder.noise(model);
    }
    builder
        .seed(42)
        .run()
        .unwrap()
        .probabilities
        .unwrap()
        .to_vec()
}

fn sv_expectation_from_amplitudes(
    circuit: &Circuit,
    amps: Vec<Complex64>,
    obs: &[PauliTerm],
) -> f64 {
    let mut sv = StatevectorBackend::new(42);
    sv.init_from_amplitudes(amps, circuit.num_classical_bits)
        .unwrap();
    for inst in &circuit.instructions {
        sv.apply(inst).unwrap();
    }
    sv.pauli_expectations(&[obs.to_vec()]).unwrap()[0]
}

fn sample_entangling_circuit(n: usize) -> Circuit {
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::Ry(0.31 + 0.17 * q as f64), &[q]);
    }
    for q in 0..n - 1 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    for q in 0..n {
        c.add_gate(Gate::Rz(-0.43 + 0.11 * q as f64), &[q]);
        c.add_gate(Gate::Rx(0.27 + 0.09 * q as f64), &[q]);
    }
    for q in (0..n - 1).rev() {
        c.add_gate(Gate::Cz, &[q, q + 1]);
    }
    c.add_gate(Gate::Rzz(0.35), &[0, n - 1]);
    c
}

#[test]
fn hoisted_parallel_batch_matches_single_observable_and_reference() {
    let c = sample_entangling_circuit(5);
    let noise = NoiseBuilder::new()
        .after_gates(
            GateFilter::all().arity(1),
            NoiseChannel::Depolarizing { p: 0.03 },
        )
        .after_gates_joint(
            GateFilter::all().arity(2),
            NoiseChannel::TwoQubitDepolarizing { p: 0.04 },
        )
        .after_gates(
            GateFilter::all().arity(1),
            NoiseChannel::AmplitudeDamping { gamma: 0.05 },
        )
        .build(&c)
        .unwrap();

    let observables = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::x(1), PauliTerm::y(3)],
        vec![PauliTerm::z(0), PauliTerm::z(2), PauliTerm::x(4)],
        vec![PauliTerm::y(2), PauliTerm::z(4)],
        vec![PauliTerm::x(0), PauliTerm::x(1), PauliTerm::z(3)],
    ];

    let exact = SpdTruncation::Threshold {
        epsilon: 0.0,
        max_terms: 0,
    };

    // SPD hoisted batch vs single-observable and statevector.
    let spd_batch = run_spd_observables_with(&c, &observables, &exact).unwrap();
    for (obs, r_batch) in observables.iter().zip(&spd_batch) {
        let r_single = run_spd_observable(&c, obs, 0.0, 0).unwrap();
        let sv_ref = dm_expectation(&c, None, obs);
        assert!((r_batch.mean - r_single.mean).abs() < 1e-12);
        assert!((r_batch.mean - sv_ref).abs() < 1e-11);
    }

    // PauliPath hoisted batch vs single-observable and density matrix.
    let pp_batch = run_pauli_path_observables_with(&c, &noise, &observables, &exact).unwrap();
    for (obs, r_batch) in observables.iter().zip(&pp_batch) {
        let r_single = run_pauli_path_observable(&c, &noise, obs, 0.0, 0).unwrap();
        let dm_ref = dm_expectation(&c, Some(&noise), obs);
        assert!((r_batch.mean - r_single.mean).abs() < 1e-12);
        assert!((r_batch.mean - dm_ref).abs() < 1e-11);
    }

    // SPP hoisted batch vs single-observable (bitwise exact with identical mixed seeds).
    let spp_batch = run_spp_observables(&c, &observables, 2_000, 777).unwrap();
    for (i, (obs, r_batch)) in observables.iter().zip(&spp_batch).enumerate() {
        let r_single = run_spp_observable(&c, obs, 2_000, crate::rng::mix_seed(777, i)).unwrap();
        assert_eq!(r_batch.mean.to_bits(), r_single.mean.to_bits());
        assert_eq!(r_batch.std_error.to_bits(), r_single.std_error.to_bits());
    }
}

#[test]
fn spp_inverse_light_cone_skips_out_of_cone_rotations_with_zero_variance_inflation() {
    let mut c = Circuit::new(20, 0);
    // Qubits 0..2 carry a simple 1-T circuit.
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::T, &[0]);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    // Qubits 2..20 carry a deep non-Clifford block completely disjoint from {0, 1}.
    for layer in 0..4 {
        for q in 2..20 {
            c.add_gate(Gate::H, &[q]);
            c.add_gate(Gate::Rz(0.37 + 0.05 * layer as f64), &[q]);
        }
        for q in (2..19).step_by(2) {
            c.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }

    let obs = [PauliTerm::z(0), PauliTerm::z(1)];
    let full = run_spp_observable(&c, &obs, 10_000, 123).unwrap();

    // Build the exact in-cone subcircuit and verify bitwise-identical samples and stats.
    let mut cone_only = Circuit::new(20, 0);
    cone_only.add_gate(Gate::H, &[0]);
    cone_only.add_gate(Gate::T, &[0]);
    cone_only.add_gate(Gate::H, &[0]);
    cone_only.add_gate(Gate::Cx, &[0, 1]);
    let pruned = run_spp_observable(&cone_only, &obs, 10_000, 123).unwrap();

    assert_eq!(full.mean.to_bits(), pruned.mean.to_bits());
    assert_eq!(full.variance.to_bits(), pruned.variance.to_bits());
    assert_eq!(full.std_error.to_bits(), pruned.std_error.to_bits());
    // Cx(0, 1) maps Z0 Z1 backward to Z1, untouched by H T H on q0, so <Z0 Z1> = 1.0 exactly.
    assert!((full.mean - 1.0).abs() < 1e-12);
    assert_eq!(full.variance, 0.0);

    // Z1 maps backward through Cx(0, 1) to Z0 Z1, which hits H T H on q0 -> cos(pi/4).
    let z1 = run_spp_observable(&c, &[PauliTerm::z(1)], 10_000, 123).unwrap();
    let z1_cone = run_spp_observable(&cone_only, &[PauliTerm::z(1)], 10_000, 123).unwrap();
    assert_eq!(z1.mean.to_bits(), z1_cone.mean.to_bits());
    assert_eq!(z1.variance.to_bits(), z1_cone.variance.to_bits());
    assert!((z1.mean - FRAC_PI_4.cos()).abs() < 0.05);
    assert!(
        coalesce_cliffords(&c).ops_len_for_test()
            > coalesce_cliffords(&cone_only).ops_len_for_test()
    );
}

#[test]
fn wide_inline_pauli_keys_200q_400q_and_600q_match_6q_reference() {
    let build = |n: usize, map: &[usize; 6]| -> Circuit {
        let mut c = Circuit::new(n, 0);
        for (i, &q) in map.iter().enumerate() {
            c.add_gate(Gate::H, &[q]);
            c.add_gate(Gate::Rz(0.23 + 0.13 * i as f64), &[q]);
        }
        c.add_gate(Gate::Cx, &[map[0], map[1]]);
        c.add_gate(Gate::Cz, &[map[2], map[3]]);
        c.add_gate(Gate::Rzz(0.41), &[map[4], map[5]]);
        c.add_gate(Gate::Ry(-0.33), &[map[1]]);
        c.add_gate(Gate::Rx(0.29), &[map[3]]);
        c.add_gate(Gate::Cx, &[map[1], map[4]]);
        c.add_gate(Gate::H, &[map[0]]);
        c.add_gate(Gate::S, &[map[5]]);
        c
    };

    let ref_map = [0, 1, 2, 3, 4, 5];
    let ref_circuit = build(6, &ref_map);
    let ref_obs = vec![
        PauliTerm::z(ref_map[0]),
        PauliTerm::y(ref_map[1]),
        PauliTerm::x(ref_map[4]),
    ];
    let ref_noise = NoiseModel::uniform_depolarizing(&ref_circuit, 0.04);
    let want_unitary = dm_expectation(&ref_circuit, None, &ref_obs);
    let want_noisy = dm_expectation(&ref_circuit, Some(&ref_noise), &ref_obs);

    // 200q -> InlinePauli<4>, 400q -> InlinePauli<8>, 600q -> PauliVec (heap).
    let cases: [(usize, [usize; 6]); 3] = [
        (200, [0, 63, 64, 127, 130, 199]),
        (400, [1, 128, 192, 256, 320, 399]),
        (600, [2, 129, 257, 385, 513, 599]),
    ];

    for (n, map) in cases {
        let c = build(n, &map);
        let obs = vec![
            PauliTerm::z(map[0]),
            PauliTerm::y(map[1]),
            PauliTerm::x(map[4]),
        ];
        let noise = NoiseModel::uniform_depolarizing(&c, 0.04);

        let spd = run_spd_observable(&c, &obs, 0.0, 0).unwrap();
        assert!(
            (spd.mean - want_unitary).abs() < 1e-11,
            "SPD {n}q: {} vs {want_unitary}",
            spd.mean
        );

        let pp = run_pauli_path_observable(&c, &noise, &obs, 0.0, 0).unwrap();
        assert!(
            (pp.mean - want_noisy).abs() < 1e-11,
            "PauliPath {n}q: {} vs {want_noisy}",
            pp.mean
        );

        // Also check single-qubit SPD marginals on the 200q inline<4> width.
        if n == 200 {
            let marginals = run_spd(&c, 0.0, 0).unwrap();
            let ref_m = run_spd(&ref_circuit, 0.0, 0).unwrap();
            for (i, &q) in map.iter().enumerate() {
                assert!(
                    (marginals.expectations[q] - ref_m.expectations[i]).abs() < 1e-11,
                    "200q marginal qubit {q}"
                );
            }
        }
    }
}

#[test]
fn reset_instruction_matches_density_matrix_noiseless_and_noisy() {
    let mut c = Circuit::new(4, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Ry(0.7), &[1]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Cx, &[1, 2]);
    c.add_gate(Gate::Rz(0.5), &[2]);
    c.add_reset(1);
    c.add_gate(Gate::Rx(0.6), &[1]);
    c.add_gate(Gate::Cx, &[1, 3]);
    c.add_gate(Gate::H, &[0]);
    c.add_reset(0);
    c.add_gate(Gate::Ry(0.9), &[0]);
    c.add_gate(Gate::Cz, &[0, 2]);

    let noiseless = NoiseModel::noiseless_for(&c);
    let noisy = NoiseBuilder::new()
        .after_gates(
            GateFilter::all().arity(1),
            NoiseChannel::Depolarizing { p: 0.05 },
        )
        .after_gates_joint(
            GateFilter::all().arity(2),
            NoiseChannel::TwoQubitDepolarizing { p: 0.06 },
        )
        .after_gates(
            GateFilter::all().arity(1),
            NoiseChannel::AmplitudeDamping { gamma: 0.08 },
        )
        .after_resets(NoiseChannel::Depolarizing { p: 0.03 })
        .build(&c)
        .unwrap();

    let observables = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::z(1)],
        vec![PauliTerm::z(2)],
        vec![PauliTerm::z(3)],
        vec![PauliTerm::x(0), PauliTerm::z(2)],
        vec![PauliTerm::y(1), PauliTerm::x(3)],
        vec![PauliTerm::z(0), PauliTerm::z(1), PauliTerm::z(3)],
    ];

    for (label, model_opt) in [("noiseless", None), ("noisy", Some(&noisy))] {
        let model = model_opt.unwrap_or(&noiseless);
        for obs in &observables {
            let pp = run_pauli_path_observable(&c, model, obs, 0.0, 0).unwrap();
            let dm = dm_expectation(&c, model_opt, obs);
            assert!(
                (pp.mean - dm).abs() < 1e-11,
                "reset {label} obs {obs:?}: pp={} vs dm={dm}",
                pp.mean
            );
        }

        // Also check marginals through PauliPath with mid-circuit resets.
        let m = run_pauli_path_marginals(
            &c,
            model,
            &SpdTruncation::Threshold {
                epsilon: 0.0,
                max_terms: 0,
            },
        )
        .unwrap();
        let probs = dm_probs(&c, model_opt);
        for q in 0..4 {
            let p1: f64 = probs
                .iter()
                .enumerate()
                .filter(|(idx, _)| (idx >> q) & 1 == 1)
                .map(|(_, &p)| p)
                .sum();
            assert!(
                (m.marginals[q].1 - p1).abs() < 1e-11,
                "reset {label} marginal q={q}: {:?} vs {p1}",
                m.marginals[q]
            );
        }
    }
}

#[test]
fn initial_computational_basis_and_product_states_match_statevector() {
    let c = sample_entangling_circuit(4);
    let obs = vec![PauliTerm::x(0), PauliTerm::y(2), PauliTerm::z(3)];
    let exact = SpdTruncation::Threshold {
        epsilon: 0.0,
        max_terms: 0,
    };

    // 1. Computational basis state |1010> (index = 0b0101 = 5: q0=1, q1=0, q2=1, q3=0).
    let basis_index = 0b0101u64;
    let init_basis = PauliInitialState::from_basis_index(4, basis_index);
    let mut amps_basis = vec![Complex64::new(0.0, 0.0); 16];
    amps_basis[basis_index as usize] = Complex64::new(1.0, 0.0);
    let want_basis = sv_expectation_from_amplitudes(&c, amps_basis, &obs);

    let spd_basis = run_spd_observable_from_state(&c, &obs, &init_basis, &exact).unwrap();
    let noiseless = NoiseModel::noiseless_for(&c);
    let pp_basis =
        run_pauli_path_observable_from_state(&c, &noiseless, &obs, &init_basis, &exact).unwrap();
    assert!((spd_basis.mean - want_basis).abs() < 1e-11);
    assert!((pp_basis.mean - want_basis).abs() < 1e-11);

    // 2. Arbitrary tilted pure product state.
    let qubit_states: [[Complex64; 2]; 4] = [
        [Complex64::new(0.6, 0.0), Complex64::new(0.0, 0.8)],
        [Complex64::new(0.5, 0.5), Complex64::new(0.5, -0.5)],
        [
            Complex64::new(0.3_f64.cos(), 0.0),
            Complex64::from_polar(0.3_f64.sin(), 0.7),
        ],
        [
            Complex64::new(1.1_f64.cos(), 0.0),
            Complex64::from_polar(1.1_f64.sin(), -0.4),
        ],
    ];
    let init_prod = PauliInitialState::from_product_qubits(&qubit_states).unwrap();
    let mut amps_prod = vec![Complex64::new(1.0, 0.0); 16];
    for (idx, slot) in amps_prod.iter_mut().enumerate() {
        let mut amp = Complex64::new(1.0, 0.0);
        for (q, qs) in qubit_states.iter().enumerate() {
            amp *= qs[(idx >> q) & 1];
        }
        *slot = amp;
    }
    let want_prod = sv_expectation_from_amplitudes(&c, amps_prod, &obs);

    let spd_prod = run_spd_observable_from_state(&c, &obs, &init_prod, &exact).unwrap();
    let pp_prod =
        run_pauli_path_observable_from_state(&c, &noiseless, &obs, &init_prod, &exact).unwrap();
    assert!(
        (spd_prod.mean - want_prod).abs() < 1e-11,
        "SPD product state: {} vs {want_prod}",
        spd_prod.mean
    );
    assert!(
        (pp_prod.mean - want_prod).abs() < 1e-11,
        "PauliPath product state: {} vs {want_prod}",
        pp_prod.mean
    );

    // 3. SPP on a simpler Clifford+T circuit from computational basis and product states.
    let mut c_spp = Circuit::new(3, 0);
    c_spp.add_gate(Gate::H, &[0]);
    c_spp.add_gate(Gate::T, &[0]);
    c_spp.add_gate(Gate::Cx, &[0, 1]);
    c_spp.add_gate(Gate::H, &[1]);
    c_spp.add_gate(Gate::Cz, &[1, 2]);
    let obs_spp = [PauliTerm::z(0), PauliTerm::x(1), PauliTerm::y(2)];
    let init_3q = PauliInitialState::from_product_qubits(&qubit_states[..3]).unwrap();
    let spd_3q = run_spd_observable_from_state(&c_spp, &obs_spp, &init_3q, &exact).unwrap();
    let spp_3q = run_spp_observable_from_state(&c_spp, &obs_spp, &init_3q, 20_000, 42).unwrap();
    assert!(
        (spp_3q.mean - spd_3q.mean).abs() < 5.0 * spp_3q.std_error.max(0.02),
        "SPP product state: {} +/- {} vs {}",
        spp_3q.mean,
        spp_3q.std_error,
        spd_3q.mean
    );
}

#[test]
fn cu_and_mcu_lowering_matches_statevector_and_density_matrix() {
    let mut c = Circuit::new(4, 0);
    for q in 0..4 {
        c.add_gate(Gate::Ry(0.4 + 0.25 * q as f64), &[q]);
    }
    // General non-diagonal Cu gates: CH, CRx, CRy, and phased Cu.
    c.add_gate(Gate::cu(Gate::H.matrix_2x2()), &[0, 1]);
    c.add_gate(Gate::cu(Gate::Rx(0.63).matrix_2x2()), &[1, 2]);
    c.add_gate(Gate::cu(Gate::Ry(-0.81).matrix_2x2()), &[2, 3]);
    let phase = Complex64::from_polar(1.0, 0.55);
    let mut phased_rx = Gate::Rx(0.47).matrix_2x2();
    for row in &mut phased_rx {
        for cell in row {
            *cell *= phase;
        }
    }
    c.add_gate(Gate::cu(phased_rx), &[3, 0]);

    // 2-control Mcu: CCX (Toffoli), CCZ, CCY, and general CCRy.
    c.add_gate(Gate::mcu(Gate::X.matrix_2x2(), 2), &[0, 1, 2]);
    c.add_gate(Gate::mcu(Gate::Z.matrix_2x2(), 2), &[1, 2, 3]);
    c.add_gate(Gate::mcu(Gate::Y.matrix_2x2(), 2), &[0, 2, 3]);
    c.add_gate(Gate::mcu(Gate::Ry(0.52).matrix_2x2(), 2), &[0, 1, 3]);

    // 3-control Mcu: CCCX and CCCZ.
    c.add_gate(Gate::mcu(Gate::X.matrix_2x2(), 3), &[0, 1, 2, 3]);
    c.add_gate(Gate::mcu(Gate::Z.matrix_2x2(), 3), &[0, 1, 2, 3]);

    let observables = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::x(1), PauliTerm::z(3)],
        vec![PauliTerm::y(2), PauliTerm::z(3)],
        vec![PauliTerm::z(0), PauliTerm::z(1), PauliTerm::z(2)],
    ];

    let noiseless = NoiseModel::noiseless_for(&c);
    for obs in &observables {
        let want = dm_expectation(&c, None, obs);
        let spd = run_spd_observable(&c, obs, 0.0, 0).unwrap();
        let pp = run_pauli_path_observable(&c, &noiseless, obs, 0.0, 0).unwrap();
        assert!(
            (spd.mean - want).abs() < 1e-10,
            "Cu/Mcu SPD obs {obs:?}: {} vs {want}",
            spd.mean
        );
        assert!(
            (pp.mean - want).abs() < 1e-10,
            "Cu/Mcu PauliPath obs {obs:?}: {} vs {want}",
            pp.mean
        );
    }
}

#[test]
fn pauli_path_budget_marginals_and_subset_probabilities_match_density_matrix() {
    let c = sample_entangling_circuit(5);
    let noise = NoiseBuilder::new()
        .after_gates(
            GateFilter::all().arity(1),
            NoiseChannel::Depolarizing { p: 0.04 },
        )
        .after_gates_joint(
            GateFilter::all().arity(2),
            NoiseChannel::TwoQubitDepolarizing { p: 0.05 },
        )
        .build(&c)
        .unwrap();

    // 1. SpdTruncation::Budget on PauliPath: exact L1 bound holds and peak_terms respects cap.
    let obs = vec![PauliTerm::z(0), PauliTerm::x(2), PauliTerm::y(4)];
    let exact = dm_expectation(&c, Some(&noise), &obs);
    let budgeted = run_pauli_path_observable_budgeted(&c, &noise, &obs, 16).unwrap();
    assert!(budgeted.peak_terms <= 16);
    assert!(
        (budgeted.mean - exact).abs() <= budgeted.total_discarded + 1e-12,
        "budget error {} exceeded L1 discard {}",
        (budgeted.mean - exact).abs(),
        budgeted.total_discarded
    );
    let via_with =
        run_pauli_path_observable_with(&c, &noise, &obs, &SpdTruncation::Budget { max_terms: 16 })
            .unwrap();
    assert_eq!(budgeted.mean.to_bits(), via_with.mean.to_bits());

    // 2. Marginals & subset probabilities match DensityMatrix exactly when untruncated.
    let dm_p = dm_probs(&c, Some(&noise));
    let exact_trunc = SpdTruncation::Threshold {
        epsilon: 0.0,
        max_terms: 0,
    };
    let m = run_pauli_path_marginals(&c, &noise, &exact_trunc).unwrap();
    for q in 0..5 {
        let p1: f64 = dm_p
            .iter()
            .enumerate()
            .filter(|(i, _)| (i >> q) & 1 == 1)
            .map(|(_, &p)| p)
            .sum();
        assert!((m.marginals[q].1 - p1).abs() < 1e-11);
    }

    let subset = [1usize, 3, 4];
    let sub = run_pauli_path_subset_probabilities(&c, &noise, &subset, &exact_trunc).unwrap();
    assert_eq!(sub.probabilities.len(), 8);
    let mut dm_sub = vec![0.0f64; 8];
    for (idx, &p) in dm_p.iter().enumerate() {
        let mut o = 0usize;
        for (bit, &q) in subset.iter().enumerate() {
            if (idx >> q) & 1 == 1 {
                o |= 1 << bit;
            }
        }
        dm_sub[o] += p;
    }
    for (o, (&got, &want)) in sub.probabilities.iter().zip(&dm_sub).enumerate() {
        assert!(
            (got - want).abs() < 1e-11,
            "subset outcome {o}: {got} vs {want}"
        );
    }

    // 3. Simulate builder marginals() and probabilities_of() with BackendKind::PauliPath.
    let sim_m = simulate(&c)
        .backend(BackendKind::PauliPath {
            epsilon: 0.0,
            max_terms: 0,
        })
        .noise(&noise)
        .seed(42)
        .marginals()
        .unwrap();
    for (got, want) in sim_m.marginals.iter().zip(&m.marginals) {
        assert!((got.0 - want.0).abs() < 1e-12);
    }

    let sim_sub = simulate(&c)
        .backend(BackendKind::PauliPath {
            epsilon: 0.0,
            max_terms: 0,
        })
        .noise(&noise)
        .seed(42)
        .probabilities_of(&subset)
        .unwrap();
    for (&got, &want) in sim_sub.iter().zip(&dm_sub) {
        assert!((got - want).abs() < 1e-11);
    }
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_branching_and_truncation_are_bitwise_deterministic_across_thread_counts() {
    // Build a 14q circuit whose weighted Pauli sum crosses both PAR_TERMS_THRESHOLD (4096)
    // and PAR_TRUNC_THRESHOLD (16_384) to exercise parallel branching and parallel histogram
    // budget truncation with equal-magnitude ties.
    let n = 14usize;
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::H, &[q]);
    }
    for q in 0..n - 1 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    // Identical pi/4 angles produce exact magnitude ties at the budget cut.
    for q in 0..n {
        c.add_gate(Gate::T, &[q]);
        c.add_gate(Gate::H, &[q]);
    }
    for q in 0..n - 1 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    for q in 0..n {
        c.add_gate(Gate::Rx(0.35), &[q]);
    }

    let obs: Vec<PauliTerm> = (0..n).map(PauliTerm::z).collect();
    let budget = SpdTruncation::Budget { max_terms: 8_000 };

    let run_with_threads = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let r = run_spd_observables_with(&c, std::slice::from_ref(&obs), &budget).unwrap();
            (
                r[0].mean.to_bits(),
                r[0].total_discarded.to_bits(),
                r[0].peak_terms,
            )
        })
    };

    let t1 = run_with_threads(1);
    let t4 = run_with_threads(4);
    assert_eq!(
        t1, t4,
        "parallel SPD must be bitwise identical across thread counts"
    );

    // Directly test parallel truncate_to_budget (> 16_384 terms) with heavy magnitude ties.
    let make_tied_sum = || {
        let mut sum = WeightedPauliSum::<InlinePauli<1>>::new();
        for k in 0..20_000u64 {
            let mag = match k % 4 {
                0 => 0.25,
                1 => 0.5,
                2 => 0.5,
                _ => 1.0,
            };
            let sign = if k & 1 == 0 { 1.0 } else { -1.0 };
            sum.insert(
                InlinePauli::<1>::from_words(&[k], &[k ^ 0x5555]),
                sign * mag,
            );
        }
        sum
    };

    let trunc_with_threads = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let mut sum = make_tied_sum();
            let mut disc = SpdDiscardStats::default();
            sum.truncate_to_budget(10_000, &mut disc);
            let mut keys: Vec<(u64, u64, u64)> = sum
                .terms
                .iter()
                .map(|(k, c)| (k.x()[0], k.z()[0], c.to_bits()))
                .collect();
            keys.sort_unstable();
            (keys, disc.total_discarded.to_bits())
        })
    };

    let r1 = trunc_with_threads(1);
    let r4 = trunc_with_threads(4);
    assert_eq!(r1.0.len(), 10_000);
    assert_eq!(
        r1, r4,
        "budget truncation tie-breaking must be invariant across thread counts"
    );
}
