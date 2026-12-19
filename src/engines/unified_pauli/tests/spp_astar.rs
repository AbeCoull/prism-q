use super::*;

#[test]
fn spp_non_finite_rotation_angles_do_not_panic() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        // Anticommuting Rz(bad)
        let mut rz_circuit = Circuit::new(1, 0);
        rz_circuit.add_gate(Gate::H, &[0]);
        rz_circuit.instructions.push(Instruction::Gate {
            gate: Gate::Rz(bad),
            targets: crate::circuit::SmallVec::from_slice(&[0]),
        });
        rz_circuit.add_gate(Gate::H, &[0]);

        let rz_obs = run_spp_observable(&rz_circuit, &[PauliTerm::z(0)], 16, 42).unwrap();
        assert!(
            rz_obs.mean.is_nan(),
            "Rz({bad}) observable mean={}",
            rz_obs.mean
        );
        let rz_marg = run_spp(&rz_circuit, 16, 42).unwrap();
        assert!(
            rz_marg.expectations[0].is_nan(),
            "Rz({bad}) expectation={}",
            rz_marg.expectations[0]
        );

        // Commuting Rz(bad)
        let mut rz_comm = Circuit::new(1, 0);
        rz_comm.instructions.push(Instruction::Gate {
            gate: Gate::Rz(bad),
            targets: crate::circuit::SmallVec::from_slice(&[0]),
        });
        let comm_obs = run_spp_observable(&rz_comm, &[PauliTerm::z(0)], 16, 42).unwrap();
        assert_eq!(comm_obs.mean, 1.0);
        let comm_marg = run_spp(&rz_comm, 16, 42).unwrap();
        assert_eq!(comm_marg.expectations[0], 1.0);

        // Anticommuting PauliRot(bad)
        let mut pr_circuit = Circuit::new(2, 0);
        let (pr_gate, pr_targets) =
            pauli_string_rotation(bad, &[(0, PauliAxis::X), (1, PauliAxis::Z)]);
        pr_circuit.instructions.push(Instruction::Gate {
            gate: pr_gate,
            targets: crate::circuit::SmallVec::from_slice(&pr_targets),
        });

        let pr_obs = run_spp_observable(&pr_circuit, &[PauliTerm::z(0)], 16, 42).unwrap();
        assert!(
            pr_obs.mean.is_nan(),
            "PauliRot({bad}) observable mean={}",
            pr_obs.mean
        );
        let pr_marg = run_spp(&pr_circuit, 16, 42).unwrap();
        assert!(
            pr_marg.expectations[0].is_nan(),
            "PauliRot({bad}) expectation={}",
            pr_marg.expectations[0]
        );
        assert_eq!(pr_marg.expectations[1], 1.0);

        // Anticommuting Rzz(bad), Rx(bad), Ry(bad), P(bad)
        let mut mixed = Circuit::new(2, 0);
        mixed.add_gate(Gate::H, &[0]);
        mixed.instructions.push(Instruction::Gate {
            gate: Gate::Rzz(bad),
            targets: crate::circuit::SmallVec::from_slice(&[0, 1]),
        });
        mixed.instructions.push(Instruction::Gate {
            gate: Gate::Rx(bad),
            targets: crate::circuit::SmallVec::from_slice(&[1]),
        });
        mixed.instructions.push(Instruction::Gate {
            gate: Gate::Ry(bad),
            targets: crate::circuit::SmallVec::from_slice(&[0]),
        });
        mixed.instructions.push(Instruction::Gate {
            gate: Gate::P(bad),
            targets: crate::circuit::SmallVec::from_slice(&[1]),
        });
        let mixed_obs = run_spp_observable(&mixed, &[PauliTerm::z(0)], 16, 42).unwrap();
        assert!(mixed_obs.mean.is_nan());
        let mixed_marg = run_spp(&mixed, 16, 42).unwrap();
        assert!(mixed_marg.expectations.iter().all(|v| v.is_nan()));
    }
}

fn spp_multi_gate_circuit(n: usize, qubits: &[usize; 5]) -> Circuit {
    let mut c = Circuit::new(n, 0);
    c.add_gate(Gate::H, &[qubits[0]]);
    c.add_gate(Gate::S, &[qubits[1]]);
    c.add_gate(Gate::Cx, &[qubits[0], qubits[2]]);
    c.add_gate(Gate::Cz, &[qubits[1], qubits[3]]);
    c.add_gate(Gate::Rz(0.37), &[qubits[0]]);
    c.add_gate(Gate::Rzz(-0.43), &[qubits[1], qubits[4]]);
    let (p_gate, p_targets) = pauli_string_rotation(
        0.61,
        &[
            (qubits[0], PauliAxis::X),
            (qubits[2], PauliAxis::Y),
            (qubits[4], PauliAxis::Z),
        ],
    );
    c.add_gate(p_gate, &p_targets);
    c.add_gate(Gate::H, &[qubits[2]]);
    c.add_gate(Gate::Rz(-0.29), &[qubits[3]]);
    c.add_gate(Gate::Cx, &[qubits[3], qubits[4]]);
    c
}

#[test]
fn spp_scratch_reuse_matches_fresh_backward_propagation() {
    for (n, qubits, obs_terms) in [
        (
            5usize,
            [0usize, 1, 2, 3, 4],
            vec![PauliTerm::x(0), PauliTerm::y(2), PauliTerm::z(4)],
        ),
        (
            130usize,
            [0usize, 63, 64, 65, 129],
            vec![PauliTerm::x(63), PauliTerm::y(64), PauliTerm::z(129)],
        ),
    ] {
        let circuit = spp_multi_gate_circuit(n, &qubits);
        let ops = coalesce_cliffords(&circuit);
        let (obs, _) = pauli_vec_from_terms(n, &obs_terms).unwrap();
        let mut scratch = PauliVec::new(obs.x.len());
        let mut rng_reuse = ChaCha8Rng::seed_from_u64(42);
        let mut rng_fresh = ChaCha8Rng::seed_from_u64(42);

        for sample in 0..200 {
            let w_reuse =
                backward_propagate_coalesced_into(&ops, &obs, &mut scratch, &mut rng_reuse);
            let (fresh, w_fresh) = backward_propagate_coalesced(&ops, &obs, &mut rng_fresh);
            assert_eq!(scratch.x, fresh.x, "n={n} sample={sample}");
            assert_eq!(scratch.z, fresh.z, "n={n} sample={sample}");
            assert_eq!(w_reuse.re.to_bits(), w_fresh.re.to_bits());
            assert_eq!(w_reuse.im.to_bits(), w_fresh.im.to_bits());
        }
    }
}

#[test]
fn spp_multi_word_reuse_does_not_leak_stale_bits_across_qubits_or_samples() {
    let small_qubits = [0usize, 1, 2, 3, 4];
    let wide_qubits = [0usize, 63, 64, 65, 129];

    let add_rx_ry = |c: &mut Circuit, q: &[usize; 5]| {
        c.add_gate(Gate::Rx(0.51), &[q[0]]);
        c.add_gate(Gate::Ry(-0.33), &[q[2]]);
        c.add_gate(Gate::H, &[q[4]]);
    };

    let mut small = spp_multi_gate_circuit(5, &small_qubits);
    add_rx_ry(&mut small, &small_qubits);
    let mut wide = spp_multi_gate_circuit(130, &wide_qubits);
    add_rx_ry(&mut wide, &wide_qubits);

    let obs_small = [PauliTerm::x(1), PauliTerm::y(2), PauliTerm::z(4)];
    let obs_wide = [PauliTerm::x(63), PauliTerm::y(64), PauliTerm::z(129)];
    let res_small = run_spp_observable(&small, &obs_small, 2000, 42).unwrap();
    let res_wide = run_spp_observable(&wide, &obs_wide, 2000, 42).unwrap();
    assert_eq!(res_small.mean.to_bits(), res_wide.mean.to_bits());
    assert_eq!(res_small.variance.to_bits(), res_wide.variance.to_bits());
    assert_eq!(
        res_small.nonzero_fraction.to_bits(),
        res_wide.nonzero_fraction.to_bits()
    );

    let spp_wide = run_spp(&wide, 8000, 42).unwrap();
    for untouched in [1usize, 62, 66, 128] {
        assert_eq!(spp_wide.expectations[untouched], 1.0);
        assert_eq!(spp_wide.std_errors[untouched], 0.0);
    }
    let spd_small = run_spd(&small, 0.0, 0).unwrap();
    for (i, &q) in wide_qubits.iter().enumerate() {
        let got = spp_wide.expectations[q];
        let want = spd_small.expectations[i];
        let tol = 5.0 * spp_wide.std_errors[q] + 1e-2;
        assert!(
            (got - want).abs() <= tol,
            "qubit {q}: got={got}, want={want}, tol={tol}"
        );
    }
}

#[test]
fn spp_scratch_reuse_preserves_clifford_snapping_and_zero_rng_draws() {
    use std::f64::consts::{FRAC_PI_2, PI, TAU};

    let mut circuit = Circuit::new(70, 0);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::H, &[64]);
    circuit.add_gate(Gate::Rz(PI + 1e-13), &[0]);
    circuit.add_gate(Gate::Rz(FRAC_PI_2 - 1e-13), &[64]);
    circuit.add_gate(Gate::Rzz(-2e-13), &[0, 64]);
    let (p_gate, p_targets) = pauli_string_rotation(
        TAU,
        &[(0, PauliAxis::X), (65, PauliAxis::Y), (69, PauliAxis::Z)],
    );
    circuit.add_gate(p_gate, &p_targets);
    circuit.add_gate(Gate::H, &[0]);

    let ops = coalesce_cliffords(&circuit);
    let (obs, _) = pauli_vec_from_terms(70, &[PauliTerm::z(0), PauliTerm::x(65)]).unwrap();
    let mut scratch = PauliVec::new(obs.x.len());
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    for _ in 0..32 {
        let _ = backward_propagate_coalesced_into(&ops, &obs, &mut scratch, &mut rng);
    }
    assert_eq!(rng.get_word_pos(), 0);

    let obs_res = run_spp_observable(&circuit, &[PauliTerm::z(0)], 64, 42).unwrap();
    assert_eq!(obs_res.variance, 0.0);
    let marg_res = run_spp(&circuit, 64, 42).unwrap();
    assert!(marg_res.std_errors.iter().all(|&se| se == 0.0));
}

#[test]
fn spp_scratch_reuse_isolates_non_finite_angles_across_samples_and_qubits() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut circuit = Circuit::new(70, 0);
        circuit.add_gate(Gate::H, &[0]);
        circuit.add_gate(Gate::H, &[64]);
        circuit.instructions.push(Instruction::Gate {
            gate: Gate::Rz(bad),
            targets: crate::circuit::SmallVec::from_slice(&[0]),
        });
        circuit.instructions.push(Instruction::Gate {
            gate: Gate::Rzz(bad),
            targets: crate::circuit::SmallVec::from_slice(&[0, 64]),
        });
        let (p_gate, p_targets) =
            pauli_string_rotation(bad, &[(0, PauliAxis::X), (64, PauliAxis::Z)]);
        circuit.instructions.push(Instruction::Gate {
            gate: p_gate,
            targets: crate::circuit::SmallVec::from_slice(&p_targets),
        });
        circuit.add_gate(Gate::H, &[0]);
        circuit.add_gate(Gate::H, &[64]);

        let res = run_spp(&circuit, 32, 42).unwrap();
        assert!(res.expectations[0].is_nan());
        assert!(res.expectations[64].is_nan());
        assert_eq!(res.expectations[65], 1.0);
        assert_eq!(res.std_errors[65], 0.0);
    }
}

#[cfg(feature = "parallel")]
#[test]
fn spp_parallel_matches_sequential_thread_counts() {
    let mut circuit = Circuit::new(70, 0);
    for q in [0usize, 1, 31, 63, 64, 69] {
        circuit.add_gate(Gate::H, &[q]);
    }
    circuit.add_gate(Gate::Cx, &[0, 64]);
    circuit.add_gate(Gate::T, &[0]);
    circuit.add_gate(Gate::Rz(0.31), &[63]);
    circuit.add_gate(Gate::Rzz(-0.55), &[1, 69]);
    let (p_gate, p_targets) =
        pauli_string_rotation(0.47, &[(31, PauliAxis::X), (64, PauliAxis::Y)]);
    circuit.add_gate(p_gate, &p_targets);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::H, &[64]);

    let one = crate::ThreadPool::with_threads(1)
        .unwrap()
        .install(|| run_spp(&circuit, 1024, 42).unwrap());
    let four = crate::ThreadPool::with_threads(4)
        .unwrap()
        .install(|| run_spp(&circuit, 1024, 42).unwrap());

    assert_eq!(one.expectations.len(), four.expectations.len());
    for (a, b) in one.expectations.iter().zip(&four.expectations) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    for (a, b) in one.std_errors.iter().zip(&four.std_errors) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert_eq!(
        one.nonzero_fraction.to_bits(),
        four.nonzero_fraction.to_bits()
    );
}

#[test]
fn exact_within_completes_exactly_when_the_whole_run_fits() {
    use super::spd::{EXACT, run_spd_bounded};

    let mut rzz = crate::circuits::clifford_t_circuit(10, 6, 0.2, 5);
    rzz.add_gate(Gate::Rzz(0.4), &[2, 3]);
    rzz.add_gate(Gate::Rz(0.9), &[3]);
    rzz.add_gate(Gate::H, &[2]);
    rzz.add_gate(Gate::Rzz(-1.1), &[2, 7]);
    let circuits = [
        crate::circuits::clifford_t_circuit(12, 10, 0.1, 42),
        crate::circuits::clifford_t_circuit(12, 12, 0.3, 42),
        crate::circuits::clifford_t_circuit(8, 12, 0.3, 3),
        rzz,
    ];
    for circuit in &circuits {
        let (full, work) = run_spd_bounded(circuit, &EXACT, Some(usize::MAX)).unwrap();
        let expected = run_spd(circuit, 0.0, 0).unwrap().expectations;
        assert_eq!(full.unwrap().expectations, expected);
        for budget in [work, work - 1, work / 2] {
            let within = run_spd_exact_within(circuit, budget).unwrap();
            assert_eq!(
                within.is_some(),
                budget >= work,
                "budget {budget} of {work}"
            );
            if let Some(result) = within {
                assert_eq!(result.expectations, expected);
            }
        }
    }
}

#[test]
fn exact_within_abandons_a_run_before_spending_its_budget() {
    use super::spd::{EXACT, run_spd_bounded};

    let circuit = crate::circuits::clifford_t_circuit(12, 24, 0.5, 42);
    let budget = crate::sim::auto_spd_work_budget(&circuit);
    let (result, spent) = run_spd_bounded(&circuit, &EXACT, Some(budget)).unwrap();
    assert!(result.is_none());
    assert!(spent < budget / 2, "spent {spent} of {budget}");
}

#[test]
fn astar_pruning_matches_statevector_and_cuts_dead_branches() {
    // 10q QAOA p=2 with H^n initial prefix and 3-regular Rzz+Rx layers.
    let n = 10;
    let mut qaoa = Circuit::new(n, 0);
    for q in 0..n {
        qaoa.add_gate(Gate::H, &[q]);
    }
    for (gamma, beta) in [(0.31, 0.47), (-0.23, 0.53)] {
        for q in 0..n {
            qaoa.add_gate(Gate::Rzz(gamma), &[q, (q + 1) % n]);
        }
        for q in 0..(n / 2) {
            qaoa.add_gate(Gate::Rzz(gamma), &[q, q + n / 2]);
        }
        for q in 0..n {
            qaoa.add_gate(Gate::Rx(beta), &[q]);
        }
    }
    let obs = vec![PauliTerm::z(0), PauliTerm::z(1)];
    let sv = reference_expectations(
        &qaoa,
        crate::sim::BackendKind::Statevector,
        None,
        std::slice::from_ref(&obs),
    )[0];
    let spd = run_spd_observable(&qaoa, &obs, 0.0, 0).unwrap();
    let lc = run_spd_observable_light_cone(&qaoa, &obs, 0.0, 0).unwrap();
    assert!((spd.mean - sv).abs() < 1e-12);
    assert!((lc.mean - sv).abs() < 1e-12);
    assert!(spd.peak_terms < 1000, "unexpected peak {}", spd.peak_terms);

    // 3x3 2D kicked Ising d=3: exact SPD matches statevector while pruning dead branches.
    let mut ising = Circuit::new(9, 0);
    for d in 0..3 {
        let rx = 0.31 + 0.07 * d as f64;
        for q in 0..9 {
            ising.add_gate(Gate::Rx(rx), &[q]);
        }
        for r in 0..3 {
            for c in 0..3 {
                let u = r * 3 + c;
                if c + 1 < 3 {
                    ising.add_gate(Gate::Rzz(0.41), &[u, u + 1]);
                }
                if r + 1 < 3 {
                    ising.add_gate(Gate::Rzz(0.41), &[u, u + 3]);
                }
            }
        }
    }
    let z4 = vec![PauliTerm::z(4)];
    let sv_ising = reference_expectations(
        &ising,
        crate::sim::BackendKind::Statevector,
        None,
        std::slice::from_ref(&z4),
    )[0];
    let spd_ising = run_spd_observable(&ising, &z4, 0.0, 0).unwrap();
    assert!((spd_ising.mean - sv_ising).abs() < 1e-12);
    assert!(
        spd_ising.peak_terms < 2000,
        "2D Ising d=3 should prune well below unpruned explosion, got {}",
        spd_ising.peak_terms
    );
}

#[test]
fn astar_pruning_matches_density_matrix_under_mixed_and_custom_ptm_noise() {
    use crate::sim::noise::{NoiseChannel, NoiseEvent};
    use num_complex::Complex64;

    let n = 6;
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::H, &[q]);
        c.add_gate(Gate::Ry(0.37 + 0.11 * q as f64), &[q]);
    }
    for l in 0..2 {
        for q in (l % 2..n - 1).step_by(2) {
            c.add_gate(Gate::Cx, &[q, q + 1]);
            c.add_gate(Gate::Rzz(0.29), &[q, q + 1]);
        }
        for q in 0..n {
            c.add_gate(Gate::Rx(0.41 - 0.05 * q as f64), &[q]);
            c.add_gate(Gate::Rz(0.23 + 0.07 * q as f64), &[q]);
        }
    }

    let mut noise = NoiseModel::uniform_depolarizing(&c, 0.02);
    let g = 0.08f64;
    let k0 = [
        [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
        [
            Complex64::new(0.0, 0.0),
            Complex64::new((1.0 - g).sqrt(), 0.0),
        ],
    ];
    let k1 = [
        [Complex64::new(0.0, 0.0), Complex64::new(g.sqrt(), 0.0)],
        [Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0)],
    ];
    noise.after_gate[0].push(NoiseEvent {
        channel: NoiseChannel::Custom {
            kraus: vec![k0, k1],
        },
        qubits: [0usize].as_slice().into(),
    });
    noise.after_gate[n].push(NoiseEvent {
        channel: NoiseChannel::AmplitudeDamping { gamma: 0.05 },
        qubits: [1usize].as_slice().into(),
    });

    let obs = vec![PauliTerm::z(0), PauliTerm::x(2)];
    let dm = reference_expectations(
        &c,
        crate::sim::BackendKind::DensityMatrix,
        Some(&noise),
        std::slice::from_ref(&obs),
    )[0];
    let pp = run_pauli_path_observable(&c, &noise, &obs, 0.0, 0).unwrap();
    assert!(
        (pp.mean - dm).abs() < 1e-11,
        "noisy PauliPath mismatch: {} vs {}",
        pp.mean,
        dm
    );
}

#[test]
fn astar_pruning_scales_across_inline2_and_heap_pauli_keys() {
    for n in [70usize, 135usize] {
        let mut c = Circuit::new(n, 0);
        for d in 0..3 {
            let rx = 0.35 + 0.05 * d as f64;
            for q in (n - 8)..n {
                c.add_gate(Gate::Rx(rx), &[q]);
            }
            for q in (n - 8)..(n - 1) {
                c.add_gate(Gate::Rzz(0.4), &[q, q + 1]);
            }
        }
        let obs = vec![PauliTerm::z(n - 4)];
        let full = run_spd_observable(&c, &obs, 0.0, 0).unwrap();
        let lc = run_spd_observable_light_cone(&c, &obs, 0.0, 0).unwrap();
        assert!((full.mean - lc.mean).abs() < 1e-12);

        // Compare against an isolated 8-qubit copy of the same active block.
        let mut small = Circuit::new(8, 0);
        for d in 0..3 {
            let rx = 0.35 + 0.05 * d as f64;
            for q in 0..8 {
                small.add_gate(Gate::Rx(rx), &[q]);
            }
            for q in 0..7 {
                small.add_gate(Gate::Rzz(0.4), &[q, q + 1]);
            }
        }
        let sv = reference_expectations(
            &small,
            crate::sim::BackendKind::Statevector,
            None,
            &[vec![PauliTerm::z(4)]],
        )[0];
        assert!(
            (full.mean - sv).abs() < 1e-12,
            "n={n}: {} vs {sv}",
            full.mean
        );
        assert!(full.peak_terms >= super::astar::ASTAR_TRIGGER_TERMS);
    }
}

#[test]
fn astar_pruning_handles_y_basis_prefix_swap_barrier_and_empty_exit() {
    let n = 8;
    let mut c = Circuit::new(n, 0);
    // Mixed Z, X, and Y basis prefix with Swap and Barrier instructions.
    for q in 0..n {
        match q % 3 {
            0 => {
                c.add_gate(Gate::H, &[q]);
            }
            1 => {
                c.add_gate(Gate::H, &[q]);
                c.add_gate(Gate::S, &[q]);
            }
            _ => {
                c.add_gate(Gate::SX, &[q]);
            }
        }
    }
    c.add_gate(Gate::Swap, &[0, 1]);
    c.add_barrier(&(0..n).collect::<Vec<_>>());
    for l in 0..2 {
        for q in 0..n {
            c.add_gate(Gate::Rx(0.31 + 0.05 * q as f64), &[q]);
            c.add_gate(Gate::Ry(-0.27 + 0.04 * l as f64), &[q]);
        }
        for q in (l % 2..n - 1).step_by(2) {
            c.add_gate(Gate::Cx, &[q, q + 1]);
            c.add_gate(Gate::Rzz(0.37), &[q, q + 1]);
        }
        c.add_gate(Gate::Swap, &[2, 3]);
    }
    c.add_barrier(&[0, 1]);
    c.add_gate(Gate::Rz(std::f64::consts::FRAC_PI_2), &[0]);
    c.add_gate(Gate::Rx(0.0), &[1]);

    let obs = vec![PauliTerm::z(0), PauliTerm::y(3)];
    let sv = reference_expectations(
        &c,
        crate::sim::BackendKind::Statevector,
        None,
        std::slice::from_ref(&obs),
    )[0];
    let spd = run_spd_observable(&c, &obs, 0.0, 0).unwrap();
    let lc = run_spd_observable_light_cone(&c, &obs, 0.0, 0).unwrap();
    assert!(spd.peak_terms >= super::astar::ASTAR_TRIGGER_TERMS);
    assert!((spd.mean - sv).abs() < 1e-12);
    assert!((lc.mean - sv).abs() < 1e-12);

    // Pure Z-diagonal prefix + Cx + H makes Z_0 provably zero after hitting trigger terms.
    let mut dead = Circuit::new(8, 0);
    for q in 0..8 {
        dead.add_gate(Gate::Rz(0.4), &[q]);
    }
    for q in 1..8 {
        dead.add_gate(Gate::Cx, &[0, q]);
    }
    dead.add_gate(Gate::H, &[0]);
    let dead_res = run_spd_observable(&dead, &[PauliTerm::z(0)], 0.0, 0).unwrap();
    assert_eq!(dead_res.mean, 0.0);
}

#[test]
fn astar_pruning_preserves_nan_angles_and_handles_kraus2q_and_zero_eigenvalue_noise() {
    use super::pauli_path::run_pauli_path_observables_certified;
    use crate::sim::noise::{NoiseChannel, NoiseEvent};
    use num_complex::Complex64;

    // Non-finite rotation angle must propagate NaN even when A* drops dead branches.
    let mut nan_c = Circuit::new(8, 0);
    for q in 0..8 {
        nan_c.add_gate(Gate::Ry(0.4), &[q]);
    }
    for q in 1..8 {
        nan_c.add_gate(Gate::Cx, &[0, q]);
    }
    nan_c.add_gate(Gate::H, &[0]);
    nan_c.instructions.push(Instruction::Gate {
        gate: Gate::Rx(f64::NAN),
        targets: crate::circuit::SmallVec::from_slice(&[0]),
    });
    let nan_res = run_spd_observable(&nan_c, &[PauliTerm::z(0)], 0.0, 0).unwrap();
    assert!(nan_res.mean.is_nan(), "expected NaN, got {}", nan_res.mean);

    // Kraus2q (Ptm2q) + complete dephasing (zero X/Y eigenvalues) + certified PauliPath.
    let n = 6;
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::Ry(0.45), &[q]);
    }
    for l in 0..2 {
        for q in (l % 2..n - 1).step_by(2) {
            c.add_gate(Gate::Cx, &[q, q + 1]);
            c.add_gate(Gate::Rzz(0.35), &[q, q + 1]);
        }
        for q in 0..n {
            c.add_gate(Gate::Rx(0.33), &[q]);
        }
    }
    let mut noise = NoiseModel::uniform_depolarizing(&c, 0.02);
    // Complete phase damping on qubit 0 (lambda_x = lambda_y = 0).
    noise.after_gate[0].push(NoiseEvent {
        channel: NoiseChannel::PhaseDamping { gamma: 1.0 },
        qubits: [0usize].as_slice().into(),
    });
    // Non-diagonal 2q Kraus channel (correlated amplitude damping on q0, q1).
    let g = 0.06f64;
    let s = (1.0 - g).sqrt();
    let r = g.sqrt();
    let k0 = [
        [
            Complex64::new(1.0, 0.0),
            Complex64::ZERO,
            Complex64::ZERO,
            Complex64::ZERO,
        ],
        [
            Complex64::ZERO,
            Complex64::new(1.0, 0.0),
            Complex64::ZERO,
            Complex64::ZERO,
        ],
        [
            Complex64::ZERO,
            Complex64::ZERO,
            Complex64::new(1.0, 0.0),
            Complex64::ZERO,
        ],
        [
            Complex64::ZERO,
            Complex64::ZERO,
            Complex64::ZERO,
            Complex64::new(s, 0.0),
        ],
    ];
    let k1 = [
        [
            Complex64::ZERO,
            Complex64::ZERO,
            Complex64::ZERO,
            Complex64::new(r, 0.0),
        ],
        [
            Complex64::ZERO,
            Complex64::ZERO,
            Complex64::ZERO,
            Complex64::ZERO,
        ],
        [
            Complex64::ZERO,
            Complex64::ZERO,
            Complex64::ZERO,
            Complex64::ZERO,
        ],
        [
            Complex64::ZERO,
            Complex64::ZERO,
            Complex64::ZERO,
            Complex64::ZERO,
        ],
    ];
    noise.after_gate[n].push(NoiseEvent {
        channel: NoiseChannel::Kraus2q {
            kraus: vec![k0, k1],
        },
        qubits: [0usize, 1usize].as_slice().into(),
    });

    let observables = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::z(2), PauliTerm::x(3)],
    ];
    let dm = reference_expectations(
        &c,
        crate::sim::BackendKind::DensityMatrix,
        Some(&noise),
        &observables,
    );
    let cert = run_pauli_path_observables_certified(&c, &noise, &observables, 4096, 1e-6)
        .unwrap()
        .expect("certified PauliPath should succeed");
    for (got, want) in cert.0.iter().zip(&dm) {
        assert!((got - want).abs() < 1e-11, "{got} vs {want}");
    }
}

#[test]
fn prepared_spd_forward_reachability_is_sound_under_concurrent_eval() {
    let mut c = Circuit::new(10, 0);
    for l in 0..3 {
        for q in 0..10 {
            c.add_gate(Gate::Ry(0.37 + 0.03 * (l + q) as f64), &[q]);
        }
        for q in (l % 2..9).step_by(2) {
            c.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    let prepared = super::spd::PreparedSpd::new(&c, "SPD").unwrap();
    let observables: Vec<Vec<PauliTerm>> = (0..10).map(|q| vec![PauliTerm::z(q)]).collect();
    let expected =
        reference_expectations(&c, crate::sim::BackendKind::Statevector, None, &observables);
    std::thread::scope(|s| {
        let handles: Vec<_> = observables
            .iter()
            .zip(&expected)
            .map(|(obs, &want)| {
                let prepared = &prepared;
                s.spawn(move || {
                    let res = prepared.eval_light_cone(obs, 0.0, 0).unwrap();
                    assert!((res.mean - want).abs() < 1e-12);
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
    });
}

#[test]
fn run_spp_zero_samples_and_zero_qubits_do_not_produce_nan() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::T, &[0]);
    let zero_samples = run_spp(&c, 0, 42).unwrap();
    assert!(zero_samples.nonzero_fraction.is_finite());
    assert_eq!(zero_samples.nonzero_fraction, 0.0);

    let empty = Circuit::new(0, 0);
    let zero_qubits = run_spp(&empty, 16, 42).unwrap();
    assert!(zero_qubits.nonzero_fraction.is_finite());
    assert_eq!(zero_qubits.nonzero_fraction, 0.0);
    assert!(zero_qubits.expectations.is_empty());
}
