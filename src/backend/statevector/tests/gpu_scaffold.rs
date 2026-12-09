use super::*;
use crate::error::PrismError;
use crate::gpu::GpuContext;

use crate::test_support::gpu_context_or_skip as device_or_skip;

// Above the staging threshold a readback cycles through two pinned slots. The
// lengths cover one partial chunk, an exact multiple of the slot, and full chunks
// ending in a partial one. Each length carries its own pattern, so a slot read
// before its copy completes returns the previous readback's words and fails, and
// a destination longer than the buffer keeps its tail.
#[test]
fn staged_readback_matches_the_uploaded_buffer() {
    use crate::gpu::GpuBuffer;
    let Some(ctx) = device_or_skip() else {
        return;
    };
    let device = ctx.device();
    const SLOT_WORDS: usize = (64 << 20) / 8;
    let cases = [
        ((5 << 20) / 8 + 3, 0),
        (2 * SLOT_WORDS, 7),
        ((160 << 20) / 8 + 5, 0),
        ((6 << 20) / 8, 1),
    ];
    for (case, &(len, spare)) in cases.iter().enumerate() {
        let salt = (case as u64 + 1).wrapping_mul(0xD6E8_FEB8_6659_FD93);
        let host: Vec<u64> = (0..len as u64)
            .map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ salt)
            .collect();
        let buffer = GpuBuffer::<u64>::from_host(device, &host).unwrap();
        let mut back = vec![u64::MAX; len + spare];
        #[cfg(feature = "parallel")]
        let chunks_before = device.staged_chunks();
        buffer.copy_to_host(device, &mut back).unwrap();
        #[cfg(feature = "parallel")]
        assert_eq!(
            device.staged_chunks() - chunks_before,
            (len * 8).div_ceil(64 << 20),
            "readback of {len} words skipped the staged path"
        );
        assert!(
            back[..len] == host,
            "staged readback of {len} words differs"
        );
        assert!(
            back[len..].iter().all(|&w| w == u64::MAX),
            "staged readback wrote past {len} words"
        );
    }
}

// An upload from pageable memory is staged and returns without waiting for the
// stream; a readback waits for it. The pass census counts drains on that basis.
#[test]
fn small_uploads_return_before_queued_kernels_and_readbacks_wait() {
    use crate::gpu::GpuBuffer;
    use std::time::Instant;
    let Some(ctx) = device_or_skip() else {
        return;
    };
    let n = 24;
    let mut gpu = StatevectorBackend::new(42).with_gpu(ctx.clone());
    gpu.init(n, 0).unwrap();
    let gates: Vec<Instruction> = (0..200)
        .map(|i| Instruction::Gate {
            gate: Gate::H,
            targets: crate::circuit::smallvec![i % n],
        })
        .collect();
    let device = ctx.device();
    let host = [7u64; 64];
    let mut back = [0u64; 64];
    let mut buffer = GpuBuffer::<u64>::alloc_zeros(device, host.len()).unwrap();
    ctx.synchronize().unwrap();

    gpu.apply_instructions(&gates).unwrap();
    let start = Instant::now();
    buffer.copy_from_host(device, &host).unwrap();
    let upload = start.elapsed();
    ctx.synchronize().unwrap();
    let queue = start.elapsed();

    gpu.apply_instructions(&gates).unwrap();
    let start = Instant::now();
    buffer.copy_to_host(device, &mut back).unwrap();
    let readback = start.elapsed();

    assert_eq!(back, host);
    assert!(
        upload * 10 < queue,
        "upload {upload:?} waited on a queue of {queue:?}"
    );
    assert!(
        readback * 2 > queue,
        "readback {readback:?} returned ahead of a queue of {queue:?}"
    );
}

// Every group of one call queues its moment kernel into its own slice and the
// partials come back in a single readback.
#[cfg(feature = "bench-internal")]
#[test]
fn gpu_group_moments_read_back_once() {
    let Some(ctx) = device_or_skip() else {
        return;
    };
    let n = 10;
    let mut gpu = StatevectorBackend::new(42).with_gpu(ctx.clone());
    sim::run_on(&mut gpu, &crate::circuits::random_circuit(n, 4, 42)).unwrap();
    let requests: Vec<(Vec<u64>, Vec<f64>, u64, u64)> = vec![
        (vec![0b1, 0b11], vec![0.5, -0.25], 0, 0),
        (vec![0b10], vec![1.0], 0b100, 0),
        (vec![0b101, 0b1], vec![0.3, 0.7], 0, 0b1000),
        (vec![0b1111], vec![-1.0], 0, 0),
    ];
    let before = ctx.pass_census();
    gpu.group_moments_on_device(&requests).unwrap().unwrap();
    assert_eq!((ctx.pass_census() - before).drains, 1);
}

#[test]
fn gpu_group_moments_match_host() {
    let Some(ctx) = device_or_skip() else {
        return;
    };
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for n in [5usize, 9, 13] {
        let dim_mask = (1u64 << n) - 1;
        let mut group = |terms: usize, x_bits: u64, y_bits: u64| {
            let zmasks = (0..terms).map(|_| next() & dim_mask).collect();
            let coefficients = (0..terms)
                .map(|_| (next() % 2001) as f64 / 1000.0 - 1.0)
                .collect();
            (zmasks, coefficients, x_bits & dim_mask, y_bits & dim_mask)
        };
        let requests = vec![
            group(40, 0, 0),
            group(40, 0b1011, 0),
            group(12, 0b0001, 1 << (n - 1)),
            group(7, 0, dim_mask),
        ];

        let circuit = crate::circuits::random_circuit(n, 6, 42);
        let mut cpu = StatevectorBackend::new(42);
        sim::run_on(&mut cpu, &circuit).unwrap();
        let mut gpu = StatevectorBackend::new(42).with_gpu(ctx.clone());
        sim::run_on(&mut gpu, &circuit).unwrap();
        let before = gpu.export_statevector().unwrap();

        let state = cpu.state_vector();
        let host = sim::host_group_moments(state, crate::backend::state_norm_sqr(state), &requests);
        let device = gpu.group_moments_on_device(&requests).unwrap().unwrap();
        for (g, (h, d)) in host.iter().zip(&device).enumerate() {
            for (label, a, b) in [("<h>", h.0, d.0), ("<h^2>", h.1, d.1)] {
                assert!(
                    (a - b).abs() < 1e-11 * a.abs().max(1.0),
                    "n={n} group {g} {label}: host {a}, device {b}"
                );
            }
        }
        assert_eq!(gpu.export_statevector().unwrap(), before, "n={n}");
    }
}

#[test]
fn with_gpu_stores_context() {
    let ctx = GpuContext::stub_for_tests();
    let backend = StatevectorBackend::new(42).with_gpu(ctx);
    assert_eq!(backend.name(), "statevector");
}

#[test]
fn init_with_gpu_returns_unsupported_until_kernels_land() {
    let ctx = GpuContext::stub_for_tests();
    let mut backend = StatevectorBackend::new(42).with_gpu(ctx);
    let err = backend.init(4, 0).unwrap_err();
    assert!(matches!(err, PrismError::BackendUnsupported { .. }));
}

#[test]
fn without_gpu_init_still_works() {
    let mut backend = StatevectorBackend::new(42);
    assert!(backend.init(4, 0).is_ok());
    assert_eq!(backend.num_qubits(), 4);
}

// The soft GPU mode used by the Auto path degrades to the host state when
// the device allocation fails, instead of erroring like `with_gpu`. The
// stub context fails `GpuState::new`, so init must succeed on CPU and the
// backend must expose a valid ground state through the host path.
#[test]
fn with_gpu_auto_falls_back_to_cpu_on_alloc_failure() {
    let ctx = GpuContext::stub_for_tests();
    let mut backend = StatevectorBackend::new(42).with_gpu_auto(ctx);
    backend.init(2, 0).unwrap();
    let probs = backend.probabilities().unwrap();
    assert_eq!(probs.len(), 4);
    assert!((probs[0] - 1.0).abs() < 1e-12);
    assert!(probs[1..].iter().all(|&p| p < 1e-12));
}

// Real-device smoke test: |0000⟩ state round-trips correctly through the GPU path.
//
// Fails without a usable GPU unless PRISM_ALLOW_NO_GPU is set, as the golden suites do.
#[test]
fn gpu_init_and_readback_zero_state() {
    let Some(ctx) = device_or_skip() else {
        return;
    };
    let mut backend = StatevectorBackend::new(42).with_gpu(ctx);
    backend.init(4, 0).expect("GPU init failed");

    let probs = backend.probabilities().expect("GPU probabilities failed");
    assert_eq!(probs.len(), 16);
    assert!((probs[0] - 1.0).abs() < 1e-12, "p[0] = {}", probs[0]);
    for (i, &p) in probs.iter().enumerate().skip(1) {
        assert!(p.abs() < 1e-12, "p[{}] = {} should be 0", i, p);
    }

    let sv = backend.export_statevector().expect("GPU export failed");
    assert_eq!(sv.len(), 16);
    assert!((sv[0].re - 1.0).abs() < 1e-12 && sv[0].im.abs() < 1e-12);
    for amp in &sv[1..] {
        assert!(amp.norm() < 1e-12);
    }
}

// Bell state end-to-end on GPU, comparing against CPU. Exercises H (1q) + CX (2q)
// kernels, host↔device transfer, and the full dispatcher.
#[test]
fn gpu_bell_state_matches_cpu() {
    let Some(ctx) = device_or_skip() else {
        return;
    };
    use crate::circuit::{Circuit, Instruction};
    use crate::gates::Gate;

    let mut circuit = Circuit::new(2, 0);
    circuit.instructions.push(Instruction::Gate {
        gate: Gate::H,
        targets: crate::circuit::smallvec![0],
    });
    circuit.instructions.push(Instruction::Gate {
        gate: Gate::Cx,
        targets: crate::circuit::smallvec![0, 1],
    });

    let mut cpu = StatevectorBackend::new(42);
    cpu.init(2, 0).unwrap();
    for inst in &circuit.instructions {
        cpu.apply(inst).unwrap();
    }
    let cpu_probs = cpu.probabilities().unwrap();

    let mut gpu = StatevectorBackend::new(42).with_gpu(ctx);
    gpu.init(2, 0).unwrap();
    for inst in &circuit.instructions {
        gpu.apply(inst).unwrap();
    }
    let gpu_probs = gpu.probabilities().unwrap();

    assert_eq!(cpu_probs.len(), gpu_probs.len());
    for (i, (c, g)) in cpu_probs.iter().zip(gpu_probs.iter()).enumerate() {
        assert!(
            (c - g).abs() < 1e-12,
            "p[{}]: cpu={}, gpu={}, diff={}",
            i,
            c,
            g,
            (c - g).abs()
        );
    }
    // Bell state: p[00] ≈ p[11] ≈ 0.5; p[01] = p[10] = 0.
    assert!((gpu_probs[0] - 0.5).abs() < 1e-12);
    assert!((gpu_probs[3] - 0.5).abs() < 1e-12);
    assert!(gpu_probs[1].abs() < 1e-12);
    assert!(gpu_probs[2].abs() < 1e-12);
}

fn entangling_layer(n: usize) -> Vec<Instruction> {
    let mut gates: Vec<Instruction> = (0..n)
        .map(|q| Instruction::Gate {
            gate: Gate::Ry(0.3 + 0.07 * q as f64),
            targets: crate::circuit::smallvec![q],
        })
        .collect();
    gates.extend((0..n - 1).map(|q| Instruction::Gate {
        gate: Gate::Cx,
        targets: crate::circuit::smallvec![q, q + 1],
    }));
    gates
}

// From 19 qubits the probabilities square chunk by chunk straight into the pinned
// slots. Both lengths run the same kernel arithmetic as the scratch path, so the bits
// must match: one partial chunk at 20 qubits and two full chunks at 24. A pending
// norm other than 1 covers the scaling, and no 2^n scratch may appear.
#[cfg(feature = "parallel")]
#[test]
fn staged_probabilities_match_the_scratch_path_bit_for_bit() {
    use crate::gpu::kernels::dense::{launch_compute_probabilities, probabilities_through_scratch};
    let Some(ctx) = device_or_skip() else {
        return;
    };
    for n in [20usize, 24] {
        let mut gpu = StatevectorBackend::new(42).with_gpu(ctx.clone());
        gpu.init(n, 0).unwrap();
        gpu.apply_instructions(&entangling_layer(n)).unwrap();
        gpu.gpu_state_mut().unwrap().set_pending_norm(1.0 / 1.3);
        let state = gpu.gpu_state().unwrap();
        let chunks_before = ctx.device().staged_chunks();
        let staged = launch_compute_probabilities(&ctx, state).unwrap();
        assert_eq!(
            ctx.device().staged_chunks() - chunks_before,
            (8usize << n).div_ceil(64 << 20),
            "probabilities at {n} qubits skipped the staged path"
        );
        assert!(
            state.probs_scratch().is_none(),
            "a 2^{n} scratch was allocated"
        );
        let reference = probabilities_through_scratch(&ctx, state).unwrap();
        assert_eq!(staged.len(), 1 << n);
        assert!(
            staged
                .iter()
                .zip(&reference)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "staged probabilities at {n} qubits differ from the scratch path"
        );
    }
}

#[cfg(feature = "parallel")]
#[test]
fn staged_readback_falls_back_to_direct_copy_under_contention() {
    use crate::gpu::GpuBuffer;
    let Some(ctx) = device_or_skip() else {
        return;
    };
    let device = ctx.device();
    let len = (5 << 20) / 8 + 3;
    let host_a: Vec<u64> = (0..len as u64)
        .map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A)
        .collect();
    let host_b: Vec<u64> = (0..len as u64)
        .map(|i| i.wrapping_mul(0xD6E8_FEB8_6659_FD93) ^ 0x1234_5678)
        .collect();
    let buf_a = GpuBuffer::<u64>::from_host(device, &host_a).unwrap();
    let buf_b = GpuBuffer::<u64>::from_host(device, &host_b).unwrap();

    let chunks_before = device.staged_chunks();
    let held = device
        .checkout_staging()
        .unwrap()
        .expect("staging slots should be free");
    let mut back = vec![0u64; len];
    buf_a.copy_to_host(device, &mut back).unwrap();
    assert_eq!(back, host_a);
    assert_eq!(
        device.staged_chunks(),
        chunks_before,
        "contended readback must bypass staging and leave staged_chunks unchanged"
    );
    drop(held);
    assert_eq!(device.staged_chunks(), chunks_before);

    let mut back_a = vec![0u64; len];
    let mut back_b = vec![0u64; len];
    let (res_a, res_b) = rayon::join(
        || buf_a.copy_to_host(device, &mut back_a),
        || buf_b.copy_to_host(device, &mut back_b),
    );
    res_a.unwrap();
    res_b.unwrap();
    assert_eq!(back_a, host_a);
    assert_eq!(back_b, host_b);
}

#[test]
fn gpu_probabilities_rejects_above_limit_without_readback() {
    use crate::limits::{Limits, ResolvedLimits};
    let Some(ctx) = device_or_skip() else {
        return;
    };
    let limits = ResolvedLimits::resolve(Some(&Limits::new().max_probability_qubits(3)));
    let mut over = StatevectorBackend::with_limits(42, &limits).with_gpu(ctx.clone());
    over.init(4, 0).unwrap();
    #[cfg(feature = "bench-internal")]
    let before = ctx.pass_census();
    let err = over.probabilities().unwrap_err();
    assert!(matches!(err, PrismError::ResourceLimit(_)));
    #[cfg(feature = "bench-internal")]
    assert_eq!(
        (ctx.pass_census() - before).drains,
        0,
        "limit check must reject before device readback"
    );

    let mut at_cap = StatevectorBackend::with_limits(42, &limits).with_gpu(ctx);
    at_cap.init(3, 0).unwrap();
    assert_eq!(at_cap.probabilities().unwrap().len(), 8);
}

#[test]
fn gpu_export_statevector_rejects_above_limit_without_readback() {
    use crate::limits::{Limits, ResolvedLimits};
    let Some(ctx) = device_or_skip() else {
        return;
    };
    let limits = ResolvedLimits::resolve(Some(&Limits::new().max_export_qubits(3)));
    let mut over = StatevectorBackend::with_limits(42, &limits).with_gpu(ctx.clone());
    over.init(4, 0).unwrap();
    #[cfg(feature = "bench-internal")]
    let before = ctx.pass_census();
    let err = over.export_statevector().unwrap_err();
    assert!(matches!(err, PrismError::ResourceLimit(_)));
    #[cfg(feature = "bench-internal")]
    assert_eq!(
        (ctx.pass_census() - before).drains,
        0,
        "limit check must reject before device readback"
    );

    let mut at_cap = StatevectorBackend::with_limits(42, &limits).with_gpu(ctx);
    at_cap.init(3, 0).unwrap();
    assert_eq!(at_cap.export_statevector().unwrap().len(), 8);
}

#[test]
fn gpu_schmidt_values_rejects_above_limit_without_readback() {
    use crate::limits::{Limits, ResolvedLimits};
    let Some(ctx) = device_or_skip() else {
        return;
    };
    let limits = ResolvedLimits::resolve(Some(&Limits::new().max_export_qubits(4)));
    let mut over = StatevectorBackend::with_limits(42, &limits).with_gpu(ctx.clone());
    over.init(4, 0).unwrap();
    #[cfg(feature = "bench-internal")]
    let before = ctx.pass_census();
    let err = over.schmidt_values(&[0]).unwrap_err();
    assert!(matches!(err, PrismError::ResourceLimit(_)));
    #[cfg(feature = "bench-internal")]
    assert_eq!(
        (ctx.pass_census() - before).drains,
        0,
        "limit check must reject before device readback"
    );

    let mut at_cap = StatevectorBackend::with_limits(42, &limits).with_gpu(ctx);
    at_cap.init(3, 0).unwrap();
    let values = at_cap.schmidt_values(&[0]).unwrap();
    assert_eq!(values.len(), 1);
    assert!((values[0] - 1.0).abs() < 1e-12);
}

#[test]
fn gpu_reduced_density_matrix_rejects_above_export_limit_without_readback() {
    use crate::limits::{Limits, ResolvedLimits};
    let Some(ctx) = device_or_skip() else {
        return;
    };
    let limits = ResolvedLimits::resolve(Some(&Limits::new().max_export_qubits(3)));
    let mut over = StatevectorBackend::with_limits(42, &limits).with_gpu(ctx.clone());
    over.init(4, 0).unwrap();
    #[cfg(feature = "bench-internal")]
    let before = ctx.pass_census();
    let err = over.reduced_density_matrix(&[0]).unwrap_err();
    match err {
        PrismError::ResourceLimit(data) => {
            assert_eq!((data.required, data.limit), (4, 3));
            assert_eq!(data.operation, "reduced density matrix GPU readback");
        }
        other => panic!("unexpected error: {other:?}"),
    }
    #[cfg(feature = "bench-internal")]
    assert_eq!(
        (ctx.pass_census() - before).drains,
        0,
        "limit check must reject before device readback"
    );

    let mut at_cap = StatevectorBackend::with_limits(42, &limits).with_gpu(ctx);
    at_cap.init(3, 0).unwrap();
    let rho = at_cap.reduced_density_matrix(&[0]).unwrap();
    assert_eq!(rho.len(), 4);
    assert!((rho[0].re - 1.0).abs() < 1e-12);
}
