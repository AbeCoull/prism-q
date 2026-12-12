use super::*;
use crate::error::PrismError;

#[test]
fn stub_context_reports_available_false() {
    let ctx = GpuContext::stub_for_tests();
    assert!(ctx.device().is_stub());
}

#[test]
fn state_new_on_stub_returns_unsupported() {
    let ctx = GpuContext::stub_for_tests();
    assert!(matches!(
        GpuState::new(ctx, 4).unwrap_err(),
        PrismError::BackendUnsupported { .. }
    ));
}

#[test]
fn tableau_new_on_stub_returns_unsupported() {
    let ctx = GpuContext::stub_for_tests();
    assert!(matches!(
        GpuTableau::new(ctx, 4).unwrap_err(),
        PrismError::BackendUnsupported { .. }
    ));
}

#[test]
fn min_qubits_default_when_env_unset() {
    // The value is cached per process and the env var may override it, so only
    // plausibility is checked.
    let n = min_qubits();
    assert!(
        (1..=32).contains(&n),
        "implausible gpu crossover threshold: {n}"
    );
    let real_n = real_min_qubits();
    assert!(
        (1..=32).contains(&real_n),
        "implausible real gpu crossover threshold: {real_n}"
    );
}

#[test]
fn gpu_min_qubits_override_resolves_for_complex_and_real_defaults() {
    let resolve = |raw: Option<&str>| {
        let parsed = crate::env_knobs::parse_usize_override(
            "PRISM_GPU_MIN_QUBITS",
            raw.map(str::to_owned),
            0,
        );
        (
            parsed.unwrap_or(MIN_QUBITS_DEFAULT),
            parsed.unwrap_or(tiles::MIN_QUBITS),
        )
    };
    assert_eq!(resolve(None), (MIN_QUBITS_DEFAULT, tiles::MIN_QUBITS));
    assert_eq!(resolve(Some("0")), (0, 0));
    assert_eq!(resolve(Some("16")), (16, 16));
    assert_eq!(resolve(Some("")), (MIN_QUBITS_DEFAULT, tiles::MIN_QUBITS));
    assert_eq!(
        resolve(Some("abc")),
        (MIN_QUBITS_DEFAULT, tiles::MIN_QUBITS)
    );
    assert_eq!(resolve(Some("-1")), (MIN_QUBITS_DEFAULT, tiles::MIN_QUBITS));
}

#[test]
fn stub_vram_available_rejects_cleanly() {
    let ctx = GpuContext::stub_for_tests();
    assert!(matches!(
        ctx.vram_available().unwrap_err(),
        PrismError::BackendUnsupported { .. }
    ));
}

#[test]
fn stub_fits_statevector_rejects_cleanly() {
    let ctx = GpuContext::stub_for_tests();
    assert!(matches!(
        ctx.fits_statevector(4).unwrap_err(),
        PrismError::BackendUnsupported { .. }
    ));
}

#[test]
fn fits_statevector_rejects_overflowing_qubit_counts() {
    let ctx = GpuContext::stub_for_tests();
    // usize::BITS - 4 boundary: `1 << 60` times 16 bytes is already 16 EiB
    // which no GPU has. The function clamps these to `Ok(false)` before
    // touching the device, so even the stub context returns cleanly.
    assert!(!ctx.fits_statevector(128).unwrap());
}

#[test]
fn state_new_rejects_overflowing_qubit_counts() {
    let ctx = GpuContext::stub_for_tests();
    // 63 is the silent case: `2 << 63` wraps to a zero-length buffer that
    // allocates fine and is then written past. 62 already fails at
    // allocation. The bound runs before allocation, so the stub reaches it.
    assert!(matches!(
        GpuState::new(ctx, 63).unwrap_err(),
        PrismError::InvalidParameter { .. }
    ));
}

#[test]
fn fits_statevector_with_scratch_rejects_cleanly_on_stub() {
    let ctx = GpuContext::stub_for_tests();
    assert!(matches!(
        ctx.fits_statevector_with_scratch(4).unwrap_err(),
        PrismError::BackendUnsupported { .. }
    ));
}

#[test]
fn fits_statevector_with_scratch_clamps_overflow_before_device() {
    let ctx = GpuContext::stub_for_tests();
    assert!(!ctx.fits_statevector_with_scratch(128).unwrap());
}

#[test]
fn fits_tableau_rejects_cleanly_on_stub() {
    let ctx = GpuContext::stub_for_tests();
    assert!(matches!(
        ctx.fits_tableau(64).unwrap_err(),
        PrismError::BackendUnsupported { .. }
    ));
}

#[test]
fn fits_tableau_clamps_overflow_before_device() {
    let ctx = GpuContext::stub_for_tests();
    assert!(!ctx.fits_tableau(usize::MAX / 2).unwrap());
}

#[test]
fn alloc_driver_err_maps_cuda_oom_to_resource_limit() {
    let oom = cudarc::driver::DriverError(cudarc::driver::sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY);
    let err = alloc_driver_err(None, "alloc_zeros", 1 << 30, oom);
    assert!(matches!(
        err,
        PrismError::ResourceLimit(limit)
            if limit.resource == crate::error::ResourceKind::DeviceBytes
                && limit.required == (1u128 << 30)
    ));
}

#[test]
fn try_svd_complex_returns_false_on_stub_context() {
    let ctx = GpuContext::stub_for_tests();
    let a = [Complex64::new(1.0, 0.0); 4];
    let (mut u, mut s, mut vt) = (Vec::new(), Vec::new(), Vec::new());
    assert!(
        !ctx.try_svd_complex(&a, 2, 2, &mut u, &mut s, &mut vt)
            .unwrap()
    );
}

#[test]
fn cusolver_svd_matches_cpu_across_square_tall_and_wide_shapes() {
    if !GpuContext::is_available() || !cusolver_available() {
        assert!(
            crate::env_knobs::bool_knob("PRISM_ALLOW_NO_GPU", false),
            "CUDA device or cuSOLVER is unavailable. Set PRISM_ALLOW_NO_GPU=1 to let \
             the GPU suites skip on a host without one."
        );
        eprintln!("SKIP: CUDA device or cuSOLVER is unavailable; PRISM_ALLOW_NO_GPU is set");
        return;
    }
    let ctx = GpuContext::new(0).expect("CUDA device 0 opens");
    for &(m, n) in &[(64usize, 64usize), (96, 48), (48, 96)] {
        let mut a = Vec::with_capacity(m * n);
        for c in 0..n {
            for r in 0..m {
                let phase = ((r * 31 + c * 17) % 97) as f64 * 0.13;
                a.push(Complex64::new(phase.cos(), (phase * 0.7).sin()));
            }
        }
        let cpu = crate::backend::mps::svd(&a, m, n);
        let (mut u, mut s, mut vt) = (Vec::new(), Vec::new(), Vec::new());
        let ok = ctx
            .try_svd_complex(&a, m, n, &mut u, &mut s, &mut vt)
            .expect("cuSOLVER SVD succeeds");
        assert!(ok, "cuSOLVER returned fallback on {m}x{n}");
        let k = m.min(n);
        assert_eq!(s.len(), k);
        for (i, (&got, &want)) in s.iter().zip(&cpu.s).enumerate() {
            assert!(
                (got - want).abs() <= 1e-11 * cpu.s[0],
                "{m}x{n} s[{i}]: got {got} vs {want}"
            );
        }
        let mut err_sq = 0.0;
        let mut norm_sq = 0.0;
        for c in 0..n {
            for r in 0..m {
                let mut sum = Complex64::new(0.0, 0.0);
                for g in 0..k {
                    sum += u[g * m + r] * s[g] * vt[g * n + c];
                }
                let orig = a[c * m + r];
                err_sq += (sum - orig).norm_sqr();
                norm_sq += orig.norm_sqr();
            }
        }
        let rel = (err_sq / norm_sq).sqrt();
        assert!(
            rel < 1e-12,
            "{m}x{n} cuSOLVER reconstruction error {rel:.3e}"
        );
    }
}

#[test]
fn real_state_new_on_stub_returns_unsupported() {
    let ctx = GpuContext::stub_for_tests();
    assert!(matches!(
        real_state::GpuRealState::new(ctx, 4).unwrap_err(),
        PrismError::BackendUnsupported { .. }
    ));
}

#[test]
fn real_state_new_rejects_overflowing_qubit_counts() {
    let ctx = GpuContext::stub_for_tests();
    assert!(matches!(
        real_state::GpuRealState::new(ctx, 61).unwrap_err(),
        PrismError::InvalidParameter { .. }
    ));
}

#[test]
fn stub_fits_real_statevector_rejects_cleanly() {
    let ctx = GpuContext::stub_for_tests();
    assert!(matches!(
        ctx.fits_real_statevector(4).unwrap_err(),
        PrismError::BackendUnsupported { .. }
    ));
    assert!(matches!(
        ctx.fits_real_statevector_with_scratch(4).unwrap_err(),
        PrismError::BackendUnsupported { .. }
    ));
    assert!(matches!(
        ctx.max_qubits_for_real_statevector().unwrap_err(),
        PrismError::BackendUnsupported { .. }
    ));
}

#[test]
fn fits_real_statevector_clamps_overflow_before_device() {
    let ctx = GpuContext::stub_for_tests();
    assert!(!ctx.fits_real_statevector(128).unwrap());
    assert!(!ctx.fits_real_statevector_with_scratch(128).unwrap());
}

#[test]
fn dropped_state_reclaims_vram_before_rejecting_next_check() {
    let Some(ctx) = crate::test_support::gpu_context_or_skip() else {
        return;
    };
    let before = ctx.vram_available().expect("vram_available");
    // Allocate the largest power of two statevector that leaves at least 256 MiB
    // headroom (at least half of free VRAM so a stale read before sync would reject
    // a large check immediately after drop).
    let budget = before.saturating_sub(256 << 20);
    let max_q = (budget / 16).ilog2() as usize;
    if max_q < 20 {
        eprintln!("SKIP: insufficient free VRAM ({before} bytes) for reclaim test");
        return;
    }
    let alloc_bytes = 16usize << max_q;
    let state = GpuState::new(ctx.clone(), max_q).expect("allocate large GpuState");
    let during = ctx.vram_available().expect("vram_available during");
    assert!(
        during + alloc_bytes / 2 <= before,
        "expected allocation of {alloc_bytes} bytes to reduce free VRAM ({before} -> {during})"
    );
    drop(state);

    // Ask for more bytes than remained during allocation, well within `before`.
    let needed = during.saturating_add(alloc_bytes / 2);
    assert!(needed < before.saturating_sub(128 << 20));
    ctx.require_device_bytes("gpu", "reclaim check".to_string(), Some(needed))
        .expect("dropped state VRAM must be reclaimed before rejecting");
    assert!(
        ctx.fits_statevector(max_q).expect("fits_statevector"),
        "max_q={max_q} must still fit immediately after drop"
    );
}

#[test]
fn gpu_state_reset_to_zero_and_backend_init_reuse_matching_buffer() {
    use crate::backend::Backend;
    use crate::backend::statevector::StatevectorBackend;
    use crate::circuit::Instruction;
    use crate::gates::Gate;
    use cudarc::driver::DevicePtr;

    let Some(ctx) = crate::test_support::gpu_context_or_skip() else {
        return;
    };
    let stream = ctx.device().stream().expect("device stream");

    let mut sv = StatevectorBackend::new(42).with_gpu(ctx.clone());
    sv.init(4, 4).expect("initial GPU init");
    let ptr_before = {
        let buf = sv.gpu_buffer().expect("gpu buffer resident");
        let (ptr, _sync) = buf.raw().device_ptr(stream);
        ptr
    };

    // Mutate amplitudes and defer a pending norm away from 1 through measurement collapse.
    sv.apply(&Instruction::Gate {
        gate: Gate::H,
        targets: smallvec::smallvec![0],
    })
    .unwrap();
    sv.apply(&Instruction::Gate {
        gate: Gate::Cx,
        targets: smallvec::smallvec![0, 1],
    })
    .unwrap();
    sv.apply(&Instruction::Measure {
        qubit: 0,
        classical_bit: 0,
    })
    .unwrap();

    // Reinit at the same width resets in place and keeps the exact same device allocation.
    sv.init(4, 2).expect("same width GPU reinit");
    let ptr_after = {
        let buf = sv.gpu_buffer().expect("gpu buffer still resident");
        let (ptr, _sync) = buf.raw().device_ptr(stream);
        ptr
    };
    assert_eq!(
        ptr_before, ptr_after,
        "same width init must reuse the existing GpuState buffer"
    );
    let amps = sv.export_statevector().unwrap();
    assert_eq!(amps.len(), 16);
    assert!((amps[0] - Complex64::new(1.0, 0.0)).norm() < 1e-12);
    for (i, a) in amps.iter().enumerate().skip(1) {
        assert!(a.norm() < 1e-12, "stale amplitude at basis {i}: {a}");
    }
    assert_eq!(sv.classical_results(), &[false, false]);
}

#[test]
fn gpu_statevector_reinit_width_change_drops_prior_buffer_before_budget() {
    use crate::backend::Backend;
    use crate::backend::statevector::StatevectorBackend;
    use crate::error::PrismError;

    let Some(ctx) = crate::test_support::gpu_context_or_skip() else {
        return;
    };

    let mut sv = StatevectorBackend::new(42).with_gpu(ctx);
    sv.init(4, 0).expect("initial GPU init");
    assert!(sv.gpu_buffer().is_some());

    // A mismatched width that exceeds the device budget must drop the prior buffer
    // before failing the budget check, so reinit never transiently holds two buffers.
    let err = sv
        .init(40, 0)
        .expect_err("oversized width must fail device budgeting");
    assert!(
        matches!(err, PrismError::ResourceLimit(_)),
        "expected ResourceLimit, got {err:?}"
    );
    assert!(
        sv.gpu_buffer().is_none(),
        "prior GpuState buffer must be dropped before budgeting a different width"
    );

    // Subsequent reinits across smaller and larger widths allocate clean buffers.
    sv.init(5, 0).expect("reinit at width 5");
    let amps5 = sv.export_statevector().unwrap();
    assert_eq!(amps5.len(), 32);
    assert!((amps5[0] - Complex64::new(1.0, 0.0)).norm() < 1e-12);

    sv.init(3, 0).expect("reinit at width 3");
    let amps3 = sv.export_statevector().unwrap();
    assert_eq!(amps3.len(), 8);
    assert!((amps3[0] - Complex64::new(1.0, 0.0)).norm() < 1e-12);
}
