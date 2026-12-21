use super::*;
use crate::backend::Backend;
use crate::backend::density_matrix::DensityMatrixBackend;
use crate::backend::statevector::StatevectorBackend;
use crate::circuit::Instruction;
use crate::circuit::noise::NoiseEvent;
use crate::circuit::noise::{NoiseChannel, NoiseModel};
use crate::circuit::smallvec;
use crate::gates::Gate;
use crate::pauli::PauliAxis;
use crate::sim::noise::apply_noise_event_dm;
use crate::{CircuitBuilder, PauliTerm};

#[test]
fn exact_on_1d_non_clifford_chain_against_statevector() {
    let n = 8;
    let t_len = 5;
    let edges: Vec<(usize, usize, usize)> = (0..n - 1).map(|i| (i, i + 1, i % 2)).collect();
    let mut comb = CombCircuit::new(n, &edges, t_len).unwrap();
    let mut sv_b = CircuitBuilder::new(n);

    for t in 0..t_len {
        for q in 0..n {
            let rx = 0.35 + 0.04 * (q as f64);
            let rz = 0.15 * if (q + t) % 2 == 0 { 1.0 } else { -1.0 };
            comb.apply_1q_gate(t, q, &Gate::Rx(rx)).unwrap();
            comb.apply_1q_gate(t, q, &Gate::Rz(rz)).unwrap();
            sv_b.rx(rx, q);
            sv_b.rz(rz, q);
        }
        for slot in 0..2 {
            for (eid, &(u, v, s)) in edges.iter().enumerate() {
                if s == slot {
                    let ang = 0.45 + 0.03 * (eid as f64);
                    comb.apply_2q_gate(t, eid, &Gate::Rzz(ang), false).unwrap();
                    sv_b.rzz(ang, u, v);
                }
            }
        }
    }
    let circuit = sv_b.build();
    let mut sv = StatevectorBackend::new(42);
    sv.init(n, 0).unwrap();
    for inst in &circuit.instructions {
        sv.apply(inst).unwrap();
    }
    let obs: Vec<Vec<PauliTerm>> = (0..n).map(|q| vec![PauliTerm::z(q)]).collect();
    let exact = sv.pauli_expectations(&obs).unwrap();

    let opts = CausalCombOptions {
        max_memory_dim: 32,
        svd_epsilon: 1e-12,
        max_bp_iters: 12,
        convergence_tol: 1e-10,
    };
    let state = solve_cavity_combs(&comb, opts).unwrap();
    assert!(state.converged, "1D tree must converge in <= N sweeps");
    for (q, &ex) in exact.iter().enumerate() {
        let got = state
            .expectation_1q(q, PauliAxis::Z, opts)
            .unwrap()
            .expectation;
        assert!(
            (got - ex).abs() < 1e-6,
            "1D qubit {q}: got={got}, exact={ex}, err={}",
            (got - ex).abs()
        );
    }
}

#[test]
fn exact_on_degree3_cayley_tree_with_amplitude_damping_and_mid_circuit_measurements() {
    let n = 10;
    let t_len = 4;
    let edges = vec![
        (0, 1, 0),
        (0, 2, 1),
        (0, 3, 2),
        (1, 4, 1),
        (1, 5, 2),
        (2, 6, 0),
        (2, 7, 2),
        (3, 8, 0),
        (3, 9, 1),
    ];
    let mut comb = CombCircuit::new(n, &edges, t_len).unwrap();

    let mut dm = DensityMatrixBackend::new(42);
    dm.init(n, 0).unwrap();
    let meas_z_channel = NoiseChannel::PhaseDamping { gamma: 1.0 };

    for t in 0..t_len {
        for q in 0..n {
            let rx = 0.42 + 0.02 * (q as f64);
            let rz = 0.11 * ((q + t) as f64).sin();
            comb.apply_1q_gate(t, q, &Gate::Rx(rx)).unwrap();
            comb.apply_1q_gate(t, q, &Gate::Rz(rz)).unwrap();
            comb.apply_1q_noise(t, q, &NoiseChannel::AmplitudeDamping { gamma: 0.04 })
                .unwrap();

            dm.apply(&Instruction::Gate {
                gate: Gate::Rx(rx),
                targets: smallvec![q],
            })
            .unwrap();
            dm.apply(&Instruction::Gate {
                gate: Gate::Rz(rz),
                targets: smallvec![q],
            })
            .unwrap();
            apply_noise_event_dm(
                &mut dm,
                &NoiseEvent {
                    channel: NoiseChannel::AmplitudeDamping { gamma: 0.04 },
                    qubits: smallvec![q],
                },
            );

            if t == 1 && (q == 1 || q == 2) {
                comb.apply_measure_z(t, q).unwrap();
                apply_noise_event_dm(
                    &mut dm,
                    &NoiseEvent {
                        channel: meas_z_channel.clone(),
                        qubits: smallvec![q],
                    },
                );
            }
            if t == 2 && q == 3 {
                comb.apply_measure_z_feedforward_x(t, q).unwrap();
                dm.apply(&Instruction::Reset { qubit: q }).unwrap();
            }
        }
        for slot in 0..3 {
            for (eid, &(u, v, s)) in edges.iter().enumerate() {
                if s == slot {
                    comb.apply_2q_gate(t, eid, &Gate::Rzz(0.55), false).unwrap();
                    dm.apply(&Instruction::Gate {
                        gate: Gate::Rzz(0.55),
                        targets: smallvec![u, v],
                    })
                    .unwrap();
                }
            }
        }
    }

    let exact_z0 = dm.pauli_expectations(&[vec![PauliTerm::z(0)]]).unwrap()[0];
    let exact_x0 = dm.pauli_expectations(&[vec![PauliTerm::x(0)]]).unwrap()[0];
    let exact_z1 = dm.pauli_expectations(&[vec![PauliTerm::z(1)]]).unwrap()[0];

    let opts = CausalCombOptions {
        max_memory_dim: 32,
        svd_epsilon: 1e-11,
        max_bp_iters: 10,
        convergence_tol: 1e-9,
    };
    let state = solve_cavity_combs(&comb, opts).unwrap();
    assert!(state.converged);

    let got_z0 = state
        .expectation_1q(0, PauliAxis::Z, opts)
        .unwrap()
        .expectation;
    let got_x0 = state
        .expectation_1q(0, PauliAxis::X, opts)
        .unwrap()
        .expectation;
    let got_z1 = state
        .expectation_1q(1, PauliAxis::Z, opts)
        .unwrap()
        .expectation;

    assert!(
        (got_z0 - exact_z0).abs() < 1e-5,
        "degree-3 noisy adaptive tree <Z_0>: got={got_z0}, exact={exact_z0}"
    );
    assert!(
        (got_x0 - exact_x0).abs() < 1e-5,
        "degree-3 noisy adaptive tree <X_0>: got={got_x0}, exact={exact_x0}"
    );
    assert!(
        (got_z1 - exact_z1).abs() < 1e-5,
        "degree-3 noisy adaptive tree <Z_1>: got={got_z1}, exact={exact_z1}"
    );
}

#[test]
fn dual_unitary_brickwork_collapses_temporal_memory_to_bond_dim_one() {
    let n = 14;
    let t_len = 6;
    let edges: Vec<(usize, usize, usize)> = (0..n - 1).map(|i| (i, i + 1, i % 2)).collect();
    let mut comb = CombCircuit::new(n, &edges, t_len).unwrap();
    let mut sv_b = CircuitBuilder::new(n);

    for q in (0..n).step_by(2) {
        comb.apply_1q_gate(0, q, &Gate::H).unwrap();
        sv_b.h(q);
    }
    for (eid, &(u, v, s)) in edges.iter().enumerate() {
        if s == 0 {
            comb.apply_2q_gate(0, eid, &Gate::Cx, false).unwrap();
            sv_b.cx(u, v);
        }
    }
    for (eid, &(u, v, s)) in edges.iter().enumerate() {
        if s == 1 {
            comb.apply_2q_gate(0, eid, &Gate::Rzz(0.7), false).unwrap();
            comb.apply_2q_gate(0, eid, &Gate::Swap, false).unwrap();
            sv_b.rzz(0.7, u, v);
            sv_b.swap(u, v);
        }
    }

    for t in 1..t_len {
        for q in 0..n {
            let rx = 0.7 + 0.05 * ((q % 3) as f64);
            let rz = 0.4 - 0.07 * ((t % 3) as f64);
            comb.apply_1q_gate(t, q, &Gate::Rx(rx)).unwrap();
            comb.apply_1q_gate(t, q, &Gate::Rz(rz)).unwrap();
            sv_b.rx(rx, q);
            sv_b.rz(rz, q);
        }
        for slot in 0..2 {
            for (eid, &(u, v, s)) in edges.iter().enumerate() {
                if s == slot {
                    comb.apply_2q_gate(t, eid, &Gate::Rzz(0.7), false).unwrap();
                    comb.apply_2q_gate(t, eid, &Gate::Swap, false).unwrap();
                    sv_b.rzz(0.7, u, v);
                    sv_b.swap(u, v);
                }
            }
        }
    }

    let circuit = sv_b.build();
    let mut sv = StatevectorBackend::new(42);
    sv.init(n, 0).unwrap();
    for inst in &circuit.instructions {
        sv.apply(inst).unwrap();
    }
    let q_mid = 6;
    let exact_mid = sv.pauli_expectations(&[vec![PauliTerm::z(q_mid)]]).unwrap()[0];

    let opts = CausalCombOptions {
        max_memory_dim: 1,
        svd_epsilon: 1e-10,
        max_bp_iters: 14,
        convergence_tol: 1e-10,
    };
    let state = solve_cavity_combs(&comb, opts).unwrap();
    let got_mid = state
        .expectation_1q(q_mid, PauliAxis::Z, opts)
        .unwrap()
        .expectation;

    assert!(
        (got_mid - exact_mid).abs() < 1e-10,
        "dual-unitary brickwork <Z_mid> at D_M=1: got={got_mid}, exact={exact_mid}"
    );
    assert_eq!(state.peak_memory_dim, 1);
}

#[test]
fn causal_pinning_prevents_blowup_under_heavy_swap_truncation() {
    // Previously, truncating 16q T=7 dual-unitary SWAP reflections down to D_M=4 blew up
    // to `-0.71` because unweighted Frobenius SVD corrupted trace preservation. With
    // causal mode pinning, expectations remain strictly bounded and close to exact.
    let n = 16;
    let t_len = 7;
    let edges: Vec<(usize, usize, usize)> = (0..n - 1).map(|i| (i, i + 1, i % 2)).collect();
    let mut comb = CombCircuit::new(n, &edges, t_len).unwrap();
    for q in (0..n).step_by(2) {
        comb.apply_1q_gate(0, q, &Gate::H).unwrap();
    }
    for (eid, &(_, _, s)) in edges.iter().enumerate() {
        if s == 0 {
            comb.apply_2q_gate(0, eid, &Gate::Cx, false).unwrap();
        } else {
            comb.apply_2q_gate(0, eid, &Gate::Rzz(0.7), false).unwrap();
            comb.apply_2q_gate(0, eid, &Gate::Swap, false).unwrap();
        }
    }
    for t in 1..t_len {
        for q in 0..n {
            comb.apply_1q_gate(t, q, &Gate::Rx(0.7 + 0.05 * ((q % 3) as f64)))
                .unwrap();
            comb.apply_1q_gate(t, q, &Gate::Rz(0.4 - 0.07 * ((t % 3) as f64)))
                .unwrap();
        }
        for (eid, _) in edges.iter().enumerate() {
            comb.apply_2q_gate(t, eid, &Gate::Rzz(0.7), false).unwrap();
            comb.apply_2q_gate(t, eid, &Gate::Swap, false).unwrap();
        }
    }

    let opts = CausalCombOptions {
        max_memory_dim: 4,
        svd_epsilon: 1e-10,
        max_bp_iters: 16,
        convergence_tol: 1e-8,
    };
    let state = solve_cavity_combs(&comb, opts).unwrap();
    let res = state.expectation_1q(7, PauliAxis::Z, opts).unwrap();
    assert!(
        res.expectation.abs() < 0.05 && res.trace_norm > 0.0,
        "causal-pinned D_M=4 must stay physical and near 0.0064: got={}, tr={}",
        res.expectation,
        res.trace_norm
    );
}

#[test]
fn deep_t60_chain_has_no_underflow() {
    // At T=60, naive unrescaled propagation underflows 2^{-60} < 1e-15 and silently
    // returns 0.0. At each step rescaling keeps deep noisy chains accurate.
    let n = 4;
    let t_len = 60;
    let edges = vec![(0, 1, 0), (1, 2, 1), (2, 3, 0)];
    let mut comb = CombCircuit::new(n, &edges, t_len).unwrap();
    for t in 0..t_len {
        for q in 0..n {
            comb.apply_1q_gate(t, q, &Gate::Rx(0.1)).unwrap();
            comb.apply_1q_noise(t, q, &NoiseChannel::AmplitudeDamping { gamma: 0.15 })
                .unwrap();
        }
        for (eid, _) in edges.iter().enumerate() {
            comb.apply_2q_gate(t, eid, &Gate::Rzz(0.15), false).unwrap();
        }
    }
    let opts = CausalCombOptions {
        max_memory_dim: 8,
        svd_epsilon: 1e-6,
        max_bp_iters: 6,
        convergence_tol: 1e-6,
    };
    let st = solve_cavity_combs(&comb, opts).unwrap();
    let res = st.expectation_1q(1, PauliAxis::Z, opts).unwrap();
    assert!(
        res.expectation > 0.7 && res.trace_norm > 0.1,
        "deep T=60 amplitude-damped steady state should have <Z> > 0.7, got {} (tr={})",
        res.expectation,
        res.trace_norm
    );
}

#[test]
fn from_circuit_lowers_noisy_circuit_accurately() {
    let mut b = CircuitBuilder::new(6);
    for _ in 0..3 {
        for q in 0..6 {
            b.rx(0.4, q);
            b.rz(0.15, q);
        }
        for q in (0..5).step_by(2) {
            b.cx(q, q + 1);
        }
        for q in (1..5).step_by(2) {
            b.rzz(0.5, q, q + 1);
        }
    }
    let circuit = b.build();
    let noise = NoiseModel::with_amplitude_damping(&circuit, 0.03);

    let mut dm = DensityMatrixBackend::new(42);
    dm.init(6, 0).unwrap();
    for (idx, inst) in circuit.instructions.iter().enumerate() {
        dm.apply(inst).unwrap();
        for ev in noise.after_gate.get(idx).into_iter().flatten() {
            apply_noise_event_dm(&mut dm, ev);
        }
    }
    let exact_z2 = dm.pauli_expectations(&[vec![PauliTerm::z(2)]]).unwrap()[0];
    let exact_x2 = dm.pauli_expectations(&[vec![PauliTerm::x(2)]]).unwrap()[0];

    let comb = CombCircuit::from_circuit(&circuit, Some(&noise)).unwrap();
    let opts = CausalCombOptions {
        max_memory_dim: 24,
        svd_epsilon: 1e-10,
        max_bp_iters: 10,
        convergence_tol: 1e-9,
    };
    let st = solve_cavity_combs(&comb, opts).unwrap();
    let bloch = st.bloch_vector(2, opts).unwrap().bloch;
    assert!(
        (bloch[2] - exact_z2).abs() < 1e-5 && (bloch[0] - exact_x2).abs() < 1e-5,
        "from_circuit mismatch: got=({:.6},{:.6}), exact=({:.6},{:.6})",
        bloch[0],
        bloch[2],
        exact_x2,
        exact_z2
    );
}

#[test]
fn mid_circuit_measurements_shrink_temporal_memory_dimension() {
    let n = 10;
    let t_len = 6;
    let edges: Vec<(usize, usize, usize)> = (0..n - 1).map(|i| (i, i + 1, i % 2)).collect();
    let mut noiseless = CombCircuit::new(n, &edges, t_len).unwrap();
    let mut monitored = CombCircuit::new(n, &edges, t_len).unwrap();

    for t in 0..t_len {
        for q in 0..n {
            for c in [&mut noiseless, &mut monitored] {
                c.apply_1q_gate(t, q, &Gate::Rx(0.65)).unwrap();
                c.apply_1q_gate(t, q, &Gate::Rz(0.3)).unwrap();
            }
            if t % 2 == 1 && q % 2 == 1 {
                monitored.apply_measure_z(t, q).unwrap();
            }
        }
        for (eid, _) in edges.iter().enumerate() {
            noiseless
                .apply_2q_gate(t, eid, &Gate::Rzz(0.75), false)
                .unwrap();
            monitored
                .apply_2q_gate(t, eid, &Gate::Rzz(0.75), false)
                .unwrap();
        }
    }

    let opts = CausalCombOptions {
        max_memory_dim: 32,
        svd_epsilon: 1e-6,
        max_bp_iters: 12,
        convergence_tol: 1e-6,
    };
    let st_unmon = solve_cavity_combs(&noiseless, opts).unwrap();
    let st_mon = solve_cavity_combs(&monitored, opts).unwrap();

    assert!(
        st_mon.mean_memory_dim < st_unmon.mean_memory_dim,
        "non-selective Measure-Z should shrink mean temporal memory without severing Z: \
         monitored={:.2}, unmonitored={:.2}",
        st_mon.mean_memory_dim,
        st_unmon.mean_memory_dim
    );
}

#[test]
fn loop_correction_exact_on_isolated_4_qubit_plaquette() {
    let edges = vec![(0, 1, 0), (1, 2, 1), (2, 3, 0), (3, 0, 1)];
    let t_len = 4;
    let mut comb = CombCircuit::new(4, &edges, t_len).unwrap();
    let mut sv_b = CircuitBuilder::new(4);
    for t in 0..t_len {
        for q in 0..4 {
            comb.apply_1q_gate(t, q, &Gate::Rx(0.45)).unwrap();
            comb.apply_1q_gate(t, q, &Gate::Rz(0.15)).unwrap();
            sv_b.rx(0.45, q);
            sv_b.rz(0.15, q);
        }
        for slot in 0..2 {
            for (eid, &(u, v, s)) in edges.iter().enumerate() {
                if s == slot {
                    comb.apply_2q_gate(t, eid, &Gate::Rzz(0.55), false).unwrap();
                    sv_b.rzz(0.55, u, v);
                }
            }
        }
    }
    let circuit = sv_b.build();
    let mut sv = StatevectorBackend::new(42);
    sv.init(4, 0).unwrap();
    for inst in &circuit.instructions {
        sv.apply(inst).unwrap();
    }
    let exact = sv
        .pauli_expectations(&[
            vec![PauliTerm::x(0)],
            vec![PauliTerm::y(0)],
            vec![PauliTerm::z(0)],
        ])
        .unwrap();

    let bp_opts = CausalCombOptions {
        max_memory_dim: 16,
        svd_epsilon: 1e-10,
        max_bp_iters: 16,
        convergence_tol: 1e-10,
    };
    let state = solve_cavity_combs(&comb, bp_opts).unwrap();
    let loop_opts = LoopCorrectionOptions {
        max_cycle_len: 4,
        max_subspace_dim: 24,
        loop_memory_dim: 16,
        svd_epsilon: 1e-10,
    };
    let res = state
        .bloch_vector_loop_corrected(0, bp_opts, loop_opts)
        .unwrap();
    assert_eq!(res.num_cycles_corrected, 1);
    let bp_err_z = (res.bp_bloch[2] - exact[2]).abs();
    let loop_err_z = (res.bloch[2] - exact[2]).abs();
    let loop_err_x = (res.bloch[0] - exact[0]).abs();
    let loop_err_y = (res.bloch[1] - exact[1]).abs();
    assert!(
        res.loop_partition_shift.abs() < 1e-3,
        "causal CPTP plaquette must have near-zero delta_Z, got {}",
        res.loop_partition_shift
    );
    assert!(
        loop_err_z < bp_err_z * 0.1 && loop_err_z < 5e-4,
        "4-qubit plaquette <Z_0>: exact={:.6}, bp={:.6} (err={:.6}), 1-loop={:.6} (err={:.6})",
        exact[2],
        res.bp_bloch[2],
        bp_err_z,
        res.bloch[2],
        loop_err_z
    );
    assert!(
        loop_err_x < 1e-3 && loop_err_y < 1e-3,
        "4-qubit plaquette <X,Y>: exact=({:.6},{:.6}), 1-loop=({:.6},{:.6})",
        exact[0],
        exact[1],
        res.bloch[0],
        res.bloch[1]
    );
}

#[test]
fn loop_correction_reduces_girth4_grid_error_on_4x4_lattice() {
    let mut grid_edges = Vec::new();
    for r in 0..4 {
        for c in 0..3 {
            grid_edges.push((r * 4 + c, r * 4 + c + 1, c % 2));
        }
    }
    for r in 0..3 {
        for c in 0..4 {
            grid_edges.push((r * 4 + c, (r + 1) * 4 + c, 2 + (r % 2)));
        }
    }
    let t_len = 4;
    let mut comb = CombCircuit::new(16, &grid_edges, t_len).unwrap();
    let mut sv_b = CircuitBuilder::new(16);
    for t in 0..t_len {
        for q in 0..16 {
            comb.apply_1q_gate(t, q, &Gate::Rx(0.45)).unwrap();
            comb.apply_1q_gate(t, q, &Gate::Rz(0.15)).unwrap();
            sv_b.rx(0.45, q);
            sv_b.rz(0.15, q);
        }
        for slot in 0..4 {
            for (eid, &(u, v, s)) in grid_edges.iter().enumerate() {
                if s == slot {
                    comb.apply_2q_gate(t, eid, &Gate::Rzz(0.55), false).unwrap();
                    sv_b.rzz(0.55, u, v);
                }
            }
        }
    }
    let circuit = sv_b.build();
    let mut sv = StatevectorBackend::new(42);
    sv.init(16, 0).unwrap();
    for inst in &circuit.instructions {
        sv.apply(inst).unwrap();
    }
    let exact_z5 = sv.pauli_expectations(&[vec![PauliTerm::z(5)]]).unwrap()[0];

    let bp_opts = CausalCombOptions {
        max_memory_dim: 16,
        svd_epsilon: 1e-8,
        max_bp_iters: 12,
        convergence_tol: 1e-6,
    };
    let state = solve_cavity_combs(&comb, bp_opts).unwrap();
    let loop_opts = LoopCorrectionOptions {
        max_cycle_len: 4,
        max_subspace_dim: 16,
        loop_memory_dim: 16,
        svd_epsilon: 1e-8,
    };
    let res = state
        .bloch_vector_loop_corrected(5, bp_opts, loop_opts)
        .unwrap();
    assert_eq!(res.num_cycles_corrected, 4);

    let bp_err = (res.bp_bloch[2] - exact_z5).abs();
    let loop_err = (res.bloch[2] - exact_z5).abs();
    assert!(
        loop_err < bp_err * 0.25,
        "4x4 girth-4 grid T=4 <Z_5>: exact={:.6}, bp={:.6} (err={:.6}), 1-loop={:.6} (err={:.6})",
        exact_z5,
        res.bp_bloch[2],
        bp_err,
        res.bloch[2],
        loop_err
    );
}

#[test]
fn loop_correction_handles_noisy_plaquette_and_tree_noop() {
    let edges = vec![(0, 1, 0), (1, 2, 1), (2, 3, 0), (3, 0, 1)];
    let t_len = 4;
    let mut comb = CombCircuit::new(4, &edges, t_len).unwrap();
    let mut dm = DensityMatrixBackend::new(42);
    dm.init(4, 0).unwrap();
    for t in 0..t_len {
        for q in 0..4 {
            comb.apply_1q_gate(t, q, &Gate::Rx(0.48)).unwrap();
            comb.apply_1q_gate(t, q, &Gate::Rz(0.2)).unwrap();
            comb.apply_1q_noise(t, q, &NoiseChannel::AmplitudeDamping { gamma: 0.05 })
                .unwrap();
            dm.apply(&Instruction::Gate {
                gate: Gate::Rx(0.48),
                targets: smallvec![q],
            })
            .unwrap();
            dm.apply(&Instruction::Gate {
                gate: Gate::Rz(0.2),
                targets: smallvec![q],
            })
            .unwrap();
            apply_noise_event_dm(
                &mut dm,
                &NoiseEvent {
                    channel: NoiseChannel::AmplitudeDamping { gamma: 0.05 },
                    qubits: smallvec![q],
                },
            );
        }
        for slot in 0..2 {
            for (eid, &(u, v, s)) in edges.iter().enumerate() {
                if s == slot {
                    comb.apply_2q_gate(t, eid, &Gate::Rzz(0.6), false).unwrap();
                    dm.apply(&Instruction::Gate {
                        gate: Gate::Rzz(0.6),
                        targets: smallvec![u, v],
                    })
                    .unwrap();
                }
            }
        }
    }
    let exact_z0 = dm.pauli_expectations(&[vec![PauliTerm::z(0)]]).unwrap()[0];
    let bp_opts = CausalCombOptions {
        max_memory_dim: 16,
        svd_epsilon: 1e-10,
        max_bp_iters: 14,
        convergence_tol: 1e-9,
    };
    let state = solve_cavity_combs(&comb, bp_opts).unwrap();
    let loop_opts = LoopCorrectionOptions::default();
    let res = state
        .bloch_vector_loop_corrected(0, bp_opts, loop_opts)
        .unwrap();
    assert_eq!(res.num_cycles_corrected, 1);
    let bp_err = (res.bp_bloch[2] - exact_z0).abs();
    let loop_err = (res.bloch[2] - exact_z0).abs();
    assert!(
        loop_err < bp_err * 0.2 && loop_err < 1e-3,
        "noisy plaquette <Z_0>: exact={:.6}, bp={:.6} (err={:.6}), 1-loop={:.6} (err={:.6})",
        exact_z0,
        res.bp_bloch[2],
        bp_err,
        res.bloch[2],
        loop_err
    );

    // Tree graph must report zero cycles and return the exact BP Bloch vector unchanged.
    let chain_edges = vec![(0, 1, 0), (1, 2, 1), (2, 3, 0)];
    let mut chain = CombCircuit::new(4, &chain_edges, 3).unwrap();
    for t in 0..3 {
        for q in 0..4 {
            chain.apply_1q_gate(t, q, &Gate::Rx(0.4)).unwrap();
        }
        for eid in 0..3 {
            chain.apply_2q_gate(t, eid, &Gate::Rzz(0.5), false).unwrap();
        }
    }
    let st_chain = solve_cavity_combs(&chain, bp_opts).unwrap();
    let chain_res = st_chain
        .bloch_vector_loop_corrected(1, bp_opts, loop_opts)
        .unwrap();
    assert_eq!(chain_res.num_cycles_corrected, 0);
    assert_eq!(chain_res.bloch, chain_res.bp_bloch);
}
