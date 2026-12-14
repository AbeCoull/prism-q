use super::*;
use crate::circuit::Parameters;
use crate::gpu::GpuContext;
use crate::metadata::Placement;
use crate::observable::PauliObservable;
use crate::sim::{BackendKind, Query};

fn test_gpu_context() -> Option<Arc<GpuContext>> {
    if !GpuContext::is_available() {
        assert!(
            std::env::var_os("PRISM_REQUIRE_GPU").is_none(),
            "PRISM_REQUIRE_GPU is set but no CUDA device is available"
        );
        return None;
    }
    Some(GpuContext::new(0).expect("init CUDA context"))
}

fn boundary_circuit(n: usize) -> Circuit {
    let hi = n - 1;
    let mid = n - 2;
    let mut b = CircuitBuilder::new(n);
    b.h(0).cx(0, 1).cx(1, 2);
    for q in 0..n {
        b.h(q);
    }
    b.rx(0.37, hi).t(hi).rz(-0.6, mid);
    b.cx(0, hi)
        .cx(hi, 0)
        .cz(1, mid)
        .rzz(0.4, 2, hi)
        .swap(0, hi)
        .cphase(0.5, mid, hi);
    for q in 0..n {
        b.ry(0.2 + 0.03 * q as f64, q).rz(0.11, q);
    }
    for q in 0..n - 1 {
        b.cx(q, q + 1);
    }
    for q in 0..n - 1 {
        b.cphase(0.3, q, hi);
    }
    b.build()
}

#[test]
fn gpu_shards_match_cpu_across_ranks_modes_and_chunks() {
    relax_min_local_qubits();
    let Some(gpu) = test_gpu_context() else {
        return;
    };
    let circuit = boundary_circuit(6);
    let expected = reference_probs(&circuit);

    for &size in &[1usize, 2, 4] {
        for &relabel in &[true, false] {
            for &chunk in &[usize::MAX, 4] {
                let probs = run_ranks(size, |ctx| {
                    let mut backend =
                        DistributedStatevectorBackend::new(ctx, SEED).with_gpu(gpu.clone());
                    backend.set_relabel(relabel);
                    backend.set_exchange_chunk(chunk);
                    let out = run_on(&mut backend, &circuit).expect("gpu distributed run");
                    assert!(backend.is_on_gpu(), "shard should stay resident on device");
                    assert_eq!(out.metadata.placement, Placement::Device);
                    out.probabilities.expect("probabilities").to_vec()
                })
                .swap_remove(0);

                assert_eq!(expected.len(), probs.len());
                for (i, (e, a)) in expected.iter().zip(probs.iter()).enumerate() {
                    assert!(
                        (e - a).abs() < 1e-9,
                        "size={size} relabel={relabel} chunk={chunk}: prob[{i}] {e} vs {a}"
                    );
                }
            }
        }
    }
}

#[test]
fn gpu_shards_direct_2q_global_gates_and_batches() {
    relax_min_local_qubits();
    let Some(gpu) = test_gpu_context() else {
        return;
    };
    let mut circuit = Circuit::new(6, 0);
    for q in 0..6 {
        circuit.add_gate(Gate::Ry(0.25 + 0.1 * q as f64), &[q]);
    }
    let m2 = dense_2q();
    circuit.add_gate(Gate::Fused2q(Box::new(m2)), &[0, 5]);
    circuit.add_gate(Gate::Fused2q(Box::new(m2)), &[4, 5]);
    circuit.add_gate(Gate::Swap, &[4, 5]);
    circuit.add_gate(Gate::mcu(Gate::Ry(0.5).matrix_2x2(), 2), &[0, 1, 5]);
    circuit.add_gate(Gate::mcu(Gate::Rz(0.7).matrix_2x2(), 2), &[0, 4, 5]);

    let expected = reference_probs(&circuit);
    for &relabel in &[true, false] {
        let probs = run_ranks(4, |ctx| {
            let mut backend = DistributedStatevectorBackend::new(ctx, SEED).with_gpu(gpu.clone());
            backend.set_relabel(relabel);
            backend.set_exchange_chunk(4);
            let out = run_on(&mut backend, &circuit).expect("gpu direct 2q run");
            assert!(backend.is_on_gpu());
            out.probabilities.expect("probabilities").to_vec()
        })
        .swap_remove(0);

        for (i, (e, a)) in expected.iter().zip(probs.iter()).enumerate() {
            assert!(
                (e - a).abs() < 1e-9,
                "relabel={relabel}: prob[{i}] expected {e}, got {a}"
            );
        }
    }
}

#[test]
fn gpu_shards_simulate_dispatch_plan_and_initial_state() {
    relax_min_local_qubits();
    let Some(gpu) = test_gpu_context() else {
        return;
    };
    let circuit = boundary_circuit(6);
    let expected = reference_probs(&circuit);

    for &size in &[1usize, 2, 4] {
        let probs_kind = run_ranks(size, |ctx| {
            let plan_kind = simulate(&circuit)
                .distributed_gpu(ctx.clone(), gpu.clone())
                .plan(Query::Run)
                .expect("plan distributed_gpu");
            assert_eq!(plan_kind.backend, ResolvedBackend::Distributed);
            assert_eq!(plan_kind.placement, Placement::Device);

            let out_kind = simulate(&circuit)
                .distributed_gpu(ctx, gpu.clone())
                .seed(SEED)
                .run()
                .expect("run distributed_gpu");
            assert_eq!(out_kind.metadata.placement, Placement::Device);

            out_kind.probabilities.expect("probs").to_vec()
        })
        .swap_remove(0);

        for (i, &e) in expected.iter().enumerate() {
            assert!((e - probs_kind[i]).abs() < 1e-9);
        }
    }

    let start = random_state(6, 99);
    let expected_amps = {
        let mut sv = StatevectorBackend::new(SEED);
        run_on_state(&mut sv, &circuit, &start).expect("sv initial state");
        sv.export_statevector().expect("export")
    };
    let gpu_amps = run_ranks(4, |ctx| {
        let mut backend = DistributedStatevectorBackend::new(ctx, SEED).with_gpu(gpu.clone());
        run_on_state(&mut backend, &circuit, &start).expect("gpu initial state");
        assert!(backend.is_on_gpu());
        backend.export_statevector().expect("export")
    })
    .swap_remove(0);
    assert_amplitudes_match(&expected_amps, &gpu_amps, "gpu initial_state");
}

#[test]
fn gpu_shards_measurements_resets_and_shots() {
    relax_min_local_qubits();
    let Some(gpu) = test_gpu_context() else {
        return;
    };
    let mut b = CircuitBuilder::new_with_classical(6, 6);
    b.h(0).cx(0, 5).ry(0.7, 1).cx(1, 4).h(3);
    b.measure(5, 0);
    b.reset(4);
    b.h(4).cx(4, 2);
    for q in 0..6 {
        b.measure(q, q);
    }
    let mid_circuit = b.build();

    let (cpu_probs, cpu_bits) = loopback_run(&mid_circuit, 4);
    let (gpu_probs, gpu_bits) = run_ranks(4, |ctx| {
        let out = simulate(&mid_circuit)
            .distributed_gpu(ctx, gpu.clone())
            .seed(SEED)
            .run()
            .expect("gpu mid-circuit run");
        assert_eq!(out.metadata.placement, Placement::Device);
        (
            out.probabilities.expect("probs").to_vec(),
            out.classical_bits,
        )
    })
    .swap_remove(0);
    assert_eq!(cpu_bits, gpu_bits);
    for (e, a) in cpu_probs.iter().zip(gpu_probs.iter()) {
        assert!((e - a).abs() < 1e-9, "mid-circuit prob {e} vs {a}");
    }

    let mut term = CircuitBuilder::new_with_classical(6, 6);
    term.h(0).ry(0.5, 5);
    for q in 0..5 {
        term.cx(q, q + 1);
    }
    for q in 0..6 {
        term.measure(q, q);
    }
    let term_circuit = term.build();
    let cpu_shots = run_ranks(4, |ctx| {
        simulate(&term_circuit)
            .distributed(ctx)
            .seed(SEED)
            .shots(64)
            .expect("cpu shots")
            .shots
    })
    .swap_remove(0);
    let (gpu_shots, placement) = run_ranks(4, |ctx| {
        let res = simulate(&term_circuit)
            .distributed_gpu(ctx, gpu.clone())
            .seed(SEED)
            .shots(64)
            .expect("gpu shots");
        (res.shots, res.metadata.placement)
    })
    .swap_remove(0);
    assert_eq!(placement, Placement::Device);
    assert_eq!(cpu_shots, gpu_shots);
}

#[test]
fn gpu_shards_observables_variance_adjoint_and_rdm() {
    relax_min_local_qubits();
    let Some(gpu) = test_gpu_context() else {
        return;
    };
    let n = 6;
    let mut b = CircuitBuilder::new(n);
    b.rx(0.35, 0)
        .ry(0.55, 1)
        .rx(-0.45, 4)
        .ry(0.65, 5)
        .cx(0, 5)
        .cz(1, 4)
        .rzz(0.3, 0, 5)
        .swap(1, 5)
        .rz(0.4, 5)
        .ry(-0.25, 4);
    let circuit = b.build();
    let params = Parameters::all_rotations(&circuit);

    let local_only = PauliObservable::from_terms([
        (0.5, vec![PauliTerm::z(0), PauliTerm::z(1)]),
        (-0.3, vec![PauliTerm::z(4), PauliTerm::z(5)]),
        (0.4, vec![PauliTerm::x(0)]),
    ])
    .expect("local_only");

    let mixed = PauliObservable::from_terms([
        (0.7, vec![PauliTerm::z(0), PauliTerm::z(5)]),
        (-0.5, vec![PauliTerm::x(5)]),
        (0.4, vec![PauliTerm::y(4), PauliTerm::x(5)]),
        (0.9, Vec::new()),
    ])
    .expect("mixed");

    let ref_local = simulate(&circuit)
        .backend(BackendKind::Statevector)
        .seed(SEED)
        .observable_expectation(&local_only)
        .expect("ref local");
    let ref_var = simulate(&circuit)
        .backend(BackendKind::Statevector)
        .seed(SEED)
        .observable_variance(&mixed)
        .expect("ref var");
    let ref_grad = simulate(&circuit)
        .backend(BackendKind::Statevector)
        .seed(SEED)
        .expectation_gradient(&mixed, &params)
        .expect("ref grad");

    let (gpu_local, gpu_var, gpu_grad) = run_ranks(4, |ctx| {
        let loc = simulate(&circuit)
            .distributed_gpu(ctx.clone(), gpu.clone())
            .seed(SEED)
            .observable_expectation(&local_only)
            .expect("gpu local exp");
        let var = simulate(&circuit)
            .distributed_gpu(ctx.clone(), gpu.clone())
            .seed(SEED)
            .observable_variance(&mixed)
            .expect("gpu var");
        let grad = simulate(&circuit)
            .distributed_gpu(ctx, gpu.clone())
            .seed(SEED)
            .expectation_gradient(&mixed, &params)
            .expect("gpu grad");
        assert_eq!(loc.metadata.placement, Placement::Device);
        assert_eq!(var.metadata.placement, Placement::Device);
        (loc, var, grad)
    })
    .swap_remove(0);

    assert!((gpu_local.mean - ref_local.mean).abs() < 1e-9);
    assert!((gpu_var.mean - ref_var.mean).abs() < 1e-9);
    assert!((gpu_var.variance - ref_var.variance).abs() < 1e-9);
    assert!((gpu_grad.value - ref_grad.value).abs() < 1e-8);
    for (g, r) in gpu_grad.gradient.iter().zip(ref_grad.gradient.iter()) {
        assert!((g - r).abs() < 1e-8, "gradient mismatch {g} vs {r}");
    }

    let mut sv = StatevectorBackend::new(SEED);
    run_on(&mut sv, &circuit).expect("sv run");
    let ref_rho_local = sv.reduced_density_matrix_1q(0).expect("sv rdm 0");
    let ref_rho_global = sv.reduced_density_matrix_1q(5).expect("sv rdm 5");
    let ref_rho_2q = sv.reduced_density_matrix(&[0, 5]).expect("sv rdm 0,5");

    let (rho_l, rho_g, rho_2q) = run_ranks(4, |ctx| {
        let mut backend = DistributedStatevectorBackend::new(ctx, SEED).with_gpu(gpu.clone());
        run_on(&mut backend, &circuit).expect("gpu rdm run");
        let rl = backend.reduced_density_matrix_1q(0).expect("gpu rdm 0");
        let rg = backend.reduced_density_matrix_1q(5).expect("gpu rdm 5");
        let r2 = backend
            .reduced_density_matrix(&[0, 5])
            .expect("gpu rdm 0,5");
        (rl, rg, r2)
    })
    .swap_remove(0);

    for r in 0..2 {
        for c in 0..2 {
            assert!((rho_l[r][c] - ref_rho_local[r][c]).norm() < 1e-9);
            assert!((rho_g[r][c] - ref_rho_global[r][c]).norm() < 1e-9);
        }
    }
    for (a, b) in rho_2q.iter().zip(ref_rho_2q.iter()) {
        assert!((a - b).norm() < 1e-9);
    }
}

#[test]
fn gpu_shards_noisy_shots_match_cpu() {
    relax_min_local_qubits();
    let Some(gpu) = test_gpu_context() else {
        return;
    };
    let mut b = CircuitBuilder::new_with_classical(6, 6);
    b.h(0).cx(0, 5).ry(0.6, 1).cx(1, 4);
    for q in 0..6 {
        b.measure(q, q);
    }
    let circuit = b.build();

    let mut noise = NoiseModel::with_amplitude_damping(&circuit, 0.05);
    noise.readout = vec![
        Some(ReadoutError {
            p01: 0.02,
            p10: 0.02,
        });
        circuit.num_qubits
    ];

    let cpu_shots = run_ranks(2, |ctx| {
        simulate(&circuit)
            .distributed(ctx)
            .noise(&noise)
            .seed(SEED)
            .shots(24)
            .expect("cpu noisy shots")
            .shots
    })
    .swap_remove(0);

    let (gpu_shots, placement) = run_ranks(2, |ctx| {
        let res = simulate(&circuit)
            .distributed_gpu(ctx, gpu.clone())
            .noise(&noise)
            .seed(SEED)
            .shots(24)
            .expect("gpu noisy shots");
        (res.shots, res.metadata.placement)
    })
    .swap_remove(0);

    assert_eq!(placement, Placement::Device);
    assert_eq!(cpu_shots, gpu_shots);
}

#[test]
fn gpu_shards_tiled_local_windows_match_cpu_at_12_qubits() {
    let Some(gpu) = test_gpu_context() else {
        return;
    };
    let circuit = boundary_circuit(12);
    let expected = reference_probs(&circuit);
    let probs = run_ranks(4, |ctx| {
        let mut backend = DistributedStatevectorBackend::new(ctx, SEED).with_gpu(gpu.clone());
        let out = run_on(&mut backend, &circuit).expect("12q gpu distributed run");
        assert!(backend.is_on_gpu());
        assert_eq!(out.metadata.placement, Placement::Device);
        out.probabilities.expect("probabilities").to_vec()
    })
    .swap_remove(0);
    for (i, (e, a)) in expected.iter().zip(probs.iter()).enumerate() {
        assert!((e - a).abs() < 1e-9, "12q tiled prob[{i}] {e} vs {a}");
    }
}
