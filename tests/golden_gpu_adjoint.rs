//! Device against host for GPU complex wave-based adjoint and 11-qubit co-tiled real
//! adjoint expectation-value gradients. Compares values and parameter gradients against
//! CPU `run_expectation_gradient` and parameter-shift.
//! A missing device fails every test unless `PRISM_ALLOW_NO_GPU=1` is set.

#![cfg(feature = "gpu")]

mod gpu_device;

use std::sync::Arc;

use num_complex::Complex64;
use prism_q::circuit::{Circuit, ParamLink, Parameters};
use prism_q::gates::Gate;
use prism_q::gpu::GpuContext;
use prism_q::sim::gradient::run_expectation_gradient;
use prism_q::{
    BackendKind, PauliObservable, PauliTerm, PreparedCircuit, PrismError, circuits, simulate,
};

const EPS_GRAD: f64 = 1e-11;
const SEED: u64 = 42;

fn ctx() -> Option<Arc<GpuContext>> {
    gpu_device::context()
}

fn build_hea_real(n: usize, layers: usize, seed: u64) -> Circuit {
    let mut c = Circuit::new(n, 0);
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut next_angle = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u = ((state >> 11) as f64) / ((1u64 << 53) as f64);
        0.15 + 2.4 * u
    };
    for layer in 0..layers {
        for q in 0..n {
            c.add_gate(Gate::Ry(next_angle()), &[q]);
        }
        let offset = layer % 2;
        for q in (offset..n - 1).step_by(2) {
            if layer % 3 == 0 {
                c.add_gate(Gate::Cx, &[q, q + 1]);
            } else if layer % 3 == 1 {
                c.add_gate(Gate::Cz, &[q, q + 1]);
            } else {
                c.add_gate(Gate::Cx, &[q + 1, q]);
            }
        }
    }
    c
}

#[test]
fn complex_gpu_adjoint_matches_cpu_on_hea_and_qaoa() {
    let Some(ctx) = ctx() else { return };

    // 14q HEA (complex Rx/Ry/Rz/Cx).
    let n = 14;
    let hea = circuits::hardware_efficient_ansatz(n, 3, SEED);
    let params = Parameters::all_rotations(&hea);
    let ham = PauliObservable::from_terms([
        (0.7, vec![PauliTerm::z(0), PauliTerm::z(1)]),
        (-0.5, vec![PauliTerm::x(2), PauliTerm::y(5)]),
        (0.4, vec![PauliTerm::y(3), PauliTerm::y(9)]),
        (-0.3, vec![PauliTerm::x(6), PauliTerm::z(13)]),
    ])
    .unwrap();

    let cpu = run_expectation_gradient(&hea, &ham, &params, SEED).unwrap();
    let gpu_explicit = simulate(&hea)
        .backend(BackendKind::StatevectorGpu {
            context: ctx.clone(),
        })
        .seed(SEED)
        .expectation_gradient(&ham, &params)
        .unwrap();
    let gpu_auto = simulate(&hea)
        .backend(BackendKind::AutoGpu {
            context: ctx.clone(),
        })
        .seed(SEED)
        .expectation_gradient(&ham, &params)
        .unwrap();

    assert!(
        (gpu_explicit.value - cpu.value).abs() < EPS_GRAD,
        "HEA value mismatch: gpu={} cpu={}",
        gpu_explicit.value,
        cpu.value
    );
    assert!((gpu_auto.value - cpu.value).abs() < EPS_GRAD);
    for (k, ((&ge, &ga), &c)) in gpu_explicit
        .gradient
        .iter()
        .zip(&gpu_auto.gradient)
        .zip(&cpu.gradient)
        .enumerate()
    {
        assert!(
            (ge - c).abs() < EPS_GRAD,
            "HEA grad[{k}] explicit mismatch: gpu={ge} cpu={c}"
        );
        assert!(
            (ga - c).abs() < EPS_GRAD,
            "HEA grad[{k}] auto mismatch: gpu={ga} cpu={c}"
        );
    }

    // 14q QAOA with shared parameter links and scales.
    let qaoa = circuits::qaoa_circuit(n, 3, SEED);
    let all_rot = Parameters::all_rotations(&qaoa);
    let shared_links: Vec<ParamLink> = all_rot
        .links()
        .iter()
        .enumerate()
        .map(|(idx, l)| ParamLink {
            instruction: l.instruction,
            slot: idx % 6,
            scale: 1.0 + 0.1 * (idx % 3) as f64,
            offset: 0.0,
        })
        .collect();
    let shared_params = Parameters::from_links(shared_links, 6);
    let qaoa_cpu = run_expectation_gradient(&qaoa, &ham, &shared_params, SEED).unwrap();
    let qaoa_gpu = simulate(&qaoa)
        .backend(BackendKind::StatevectorGpu {
            context: ctx.clone(),
        })
        .seed(SEED)
        .expectation_gradient(&ham, &shared_params)
        .unwrap();

    assert!((qaoa_gpu.value - qaoa_cpu.value).abs() < EPS_GRAD);
    for (k, (&g, &c)) in qaoa_gpu.gradient.iter().zip(&qaoa_cpu.gradient).enumerate() {
        assert!(
            (g - c).abs() < EPS_GRAD,
            "QAOA shared grad[{k}] mismatch: gpu={g} cpu={c}"
        );
    }
}

#[test]
fn real_gpu_cotile_adjoint_matches_cpu_and_shift_on_hea_real() {
    let Some(ctx) = ctx() else { return };
    let n = 16;
    let mut c = build_hea_real(n, 5, SEED);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::X, &[7]);
    c.add_gate(Gate::Z, &[15]);
    c.add_gate(Gate::Swap, &[3, 12]);
    c.add_gate(Gate::Ry(0.61), &[12]);

    let all_rot = Parameters::all_rotations(&c);
    // Test both 1-to-1 slots and a shared scaled slot.
    let mut links = all_rot.links().to_vec();
    let shared_slot = all_rot.num_slots();
    links.push(ParamLink {
        instruction: links[0].instruction,
        slot: shared_slot,
        scale: -0.5,
        offset: 0.0,
    });
    links.push(ParamLink {
        instruction: links.last().unwrap().instruction,
        slot: shared_slot,
        scale: 1.25,
        offset: 0.0,
    });
    let params = Parameters::from_links(links, shared_slot + 1);

    // Real symmetric Hamiltonian (even Y count on every term).
    let ham = PauliObservable::from_terms([
        (1.0, vec![PauliTerm::z(0), PauliTerm::z(1)]),
        (-0.6, vec![PauliTerm::x(4), PauliTerm::x(11)]),
        (0.45, vec![PauliTerm::y(2), PauliTerm::y(14)]),
        (0.3, vec![PauliTerm::z(8)]),
    ])
    .unwrap();

    let cpu = run_expectation_gradient(&c, &ham, &params, SEED).unwrap();
    let gpu = simulate(&c)
        .backend(BackendKind::StatevectorGpu {
            context: ctx.clone(),
        })
        .seed(SEED)
        .expectation_gradient(&ham, &params)
        .unwrap();
    let gpu_auto = simulate(&c)
        .backend(BackendKind::AutoGpu {
            context: ctx.clone(),
        })
        .seed(SEED)
        .expectation_gradient(&ham, &params)
        .unwrap();

    assert!(
        (gpu.value - cpu.value).abs() < EPS_GRAD,
        "hea_real value mismatch: gpu={} cpu={}",
        gpu.value,
        cpu.value
    );
    assert!((gpu_auto.value - cpu.value).abs() < EPS_GRAD);
    for (k, ((&g, &ga), &cpu_g)) in gpu
        .gradient
        .iter()
        .zip(&gpu_auto.gradient)
        .zip(&cpu.gradient)
        .enumerate()
    {
        assert!(
            (g - cpu_g).abs() < EPS_GRAD,
            "hea_real grad[{k}] mismatch: gpu={g} cpu={cpu_g}"
        );
        assert!((ga - cpu_g).abs() < EPS_GRAD);
    }

    // Spot-check first 4 slots against parameter-shift oracle on CPU.
    let spot_params = Parameters::from_links(
        (0..4)
            .map(|i| ParamLink::new(all_rot.links()[i].instruction, i))
            .collect(),
        4,
    );
    let shift = simulate(&c)
        .backend(BackendKind::Statevector)
        .seed(SEED)
        .expectation_gradient_shift(&ham, &spot_params)
        .unwrap();
    let gpu_spot = simulate(&c)
        .backend(BackendKind::StatevectorGpu {
            context: ctx.clone(),
        })
        .seed(SEED)
        .expectation_gradient(&ham, &spot_params)
        .unwrap();
    assert!((gpu_spot.value - shift.value).abs() < EPS_GRAD);
    for k in 0..4 {
        assert!(
            (gpu_spot.gradient[k] - shift.gradient[k]).abs() < 1e-9,
            "hea_real shift spot[{k}] mismatch: gpu={} shift={}",
            gpu_spot.gradient[k],
            shift.gradient[k]
        );
    }
}

#[test]
fn real_gpu_cotile_fused2q_cu_and_wide_pauli_rot_fallback() {
    let Some(ctx) = ctx() else { return };
    let n = 14;
    let mut c = build_hea_real(n, 2, SEED + 7);

    // Add a real 4x4 SO(4) Fused2q gate (rotation in the (|01>, |10>) subspace).
    let (s, cs) = 0.43_f64.sin_cos();
    let mut m4 = [[Complex64::new(0.0, 0.0); 4]; 4];
    m4[0][0] = Complex64::new(1.0, 0.0);
    m4[1][1] = Complex64::new(cs, 0.0);
    m4[1][2] = Complex64::new(-s, 0.0);
    m4[2][1] = Complex64::new(s, 0.0);
    m4[2][2] = Complex64::new(cs, 0.0);
    m4[3][3] = Complex64::new(1.0, 0.0);
    c.add_gate(Gate::Fused2q(Box::new(m4)), &[2, 11]);

    // Add a real Cu (controlled-Ry).
    let (sy, cy) = (0.37_f64 * 0.5).sin_cos();
    c.add_gate(
        Gate::cu([
            [Complex64::new(cy, 0.0), Complex64::new(-sy, 0.0)],
            [Complex64::new(sy, 0.0), Complex64::new(cy, 0.0)],
        ]),
        &[1, 13],
    );

    // Add a trainable 12-qubit odd-Y PauliRot (exceeds 11q co-tile width, forcing global fallback).
    let wide_terms: Vec<PauliTerm> = (0..12)
        .map(|q| {
            if q == 0 {
                PauliTerm::y(q)
            } else if q % 2 == 1 {
                PauliTerm::x(q)
            } else {
                PauliTerm::z(q)
            }
        })
        .collect();
    c.add_pauli_rotation(0.29, &wide_terms);
    c.add_gate(Gate::Ry(0.51), &[0]);
    c.add_gate(Gate::Cx, &[0, 12]);

    let params = Parameters::all_rotations(&c);
    let ham = PauliObservable::from_terms([
        (0.8, vec![PauliTerm::z(0), PauliTerm::z(12)]),
        (-0.4, vec![PauliTerm::x(2), PauliTerm::z(11)]),
    ])
    .unwrap();

    let cpu = run_expectation_gradient(&c, &ham, &params, SEED).unwrap();
    let gpu = simulate(&c)
        .backend(BackendKind::StatevectorGpu {
            context: ctx.clone(),
        })
        .seed(SEED)
        .expectation_gradient(&ham, &params)
        .unwrap();

    assert!(
        (gpu.value - cpu.value).abs() < EPS_GRAD,
        "wide fallback value mismatch: gpu={} cpu={}",
        gpu.value,
        cpu.value
    );
    for (k, (&g, &cg)) in gpu.gradient.iter().zip(&cpu.gradient).enumerate() {
        assert!(
            (g - cg).abs() < EPS_GRAD,
            "wide fallback grad[{k}] mismatch: gpu={g} cpu={cg}"
        );
    }
}

#[test]
fn odd_y_hamiltonian_on_real_circuit_matches_complex_and_shift() {
    let Some(ctx) = ctx() else { return };
    let n = 14;
    let mut c = build_hea_real(n, 2, SEED + 19);
    // Trainable Rx(0.0) has a nonzero derivative on an odd-Y observable like Y_0.
    c.add_gate(Gate::Rx(0.0), &[0]);
    let params = Parameters::all_rotations(&c);
    let ham = PauliObservable::from_terms([
        (1.0, vec![PauliTerm::y(0), PauliTerm::z(1)]),
        (0.5, vec![PauliTerm::z(0)]),
    ])
    .unwrap();

    let cpu = run_expectation_gradient(&c, &ham, &params, SEED).unwrap();
    let gpu = simulate(&c)
        .backend(BackendKind::StatevectorGpu {
            context: ctx.clone(),
        })
        .seed(SEED)
        .expectation_gradient(&ham, &params)
        .unwrap();

    assert!((gpu.value - cpu.value).abs() < EPS_GRAD);
    for (k, (&g, &cg)) in gpu.gradient.iter().zip(&cpu.gradient).enumerate() {
        assert!(
            (g - cg).abs() < EPS_GRAD,
            "odd-Y ham grad[{k}] mismatch: gpu={g} cpu={cg}"
        );
    }
}

#[test]
fn gpu_adjoint_small_fallback_and_vram_limit() {
    let Some(ctx) = ctx() else { return };

    // Below gpu::min_qubits falls back cleanly to host.
    let small = build_hea_real(4, 2, SEED);
    let params = Parameters::all_rotations(&small);
    let ham = PauliObservable::from_terms([(1.0, vec![PauliTerm::z(0), PauliTerm::z(3)])]).unwrap();
    let cpu = run_expectation_gradient(&small, &ham, &params, SEED).unwrap();
    let gpu_small = simulate(&small)
        .backend(BackendKind::StatevectorGpu {
            context: ctx.clone(),
        })
        .seed(SEED)
        .expectation_gradient(&ham, &params)
        .unwrap();
    assert!((gpu_small.value - cpu.value).abs() < EPS_GRAD);
    for (k, (&g, &cg)) in gpu_small.gradient.iter().zip(&cpu.gradient).enumerate() {
        assert!((g - cg).abs() < EPS_GRAD, "small grad[{k}] mismatch");
    }

    // Explicit StatevectorGpu rejects an oversized width upfront with ResourceLimit.
    let mut huge = Circuit::new(36, 0);
    huge.add_gate(Gate::Ry(0.4), &[0]);
    let huge_params = Parameters::all_rotations(&huge);
    let huge_ham = PauliObservable::from_terms([(1.0, vec![PauliTerm::z(0)])]).unwrap();
    let err = simulate(&huge)
        .backend(BackendKind::StatevectorGpu {
            context: ctx.clone(),
        })
        .seed(SEED)
        .expectation_gradient(&huge_ham, &huge_params)
        .unwrap_err();
    assert!(matches!(err, PrismError::ResourceLimit(_)));
}

#[test]
fn complex_gpu_tiled_jw_adjoint_and_variance_match_cpu() {
    let Some(ctx) = ctx() else { return };

    let n = 12;
    let hea = circuits::hardware_efficient_ansatz(n, 2, SEED);
    let params = Parameters::all_rotations(&hea);
    let jw_terms = circuits::jordan_wigner_hamiltonian(n, 300, 0xDEAD_BEEF);
    let ham = PauliObservable::from_terms(jw_terms).unwrap();

    let cpu_grad = run_expectation_gradient(&hea, &ham, &params, SEED).unwrap();
    let gpu_grad = simulate(&hea)
        .backend(BackendKind::StatevectorGpu {
            context: ctx.clone(),
        })
        .seed(SEED)
        .expectation_gradient(&ham, &params)
        .unwrap();

    assert!(
        (gpu_grad.value - cpu_grad.value).abs() < 1e-10,
        "JW adjoint value mismatch: gpu={} cpu={}",
        gpu_grad.value,
        cpu_grad.value
    );
    for (k, (&g, &c)) in gpu_grad.gradient.iter().zip(&cpu_grad.gradient).enumerate() {
        assert!(
            (g - c).abs() < 1e-10,
            "JW adjoint grad[{k}] mismatch: gpu={g} cpu={c}"
        );
    }

    let cpu_var = simulate(&hea).seed(SEED).observable_variance(&ham).unwrap();
    let gpu_var = simulate(&hea)
        .backend(BackendKind::StatevectorGpu {
            context: ctx.clone(),
        })
        .seed(SEED)
        .observable_variance(&ham)
        .unwrap();
    assert!(
        (gpu_var.mean - cpu_var.mean).abs() < 1e-10,
        "JW variance mean mismatch: gpu={} cpu={}",
        gpu_var.mean,
        cpu_var.mean
    );
    assert!(
        (gpu_var.variance - cpu_var.variance).abs() < 1e-9,
        "JW variance mismatch: gpu={} cpu={}",
        gpu_var.variance,
        cpu_var.variance
    );
}

#[test]
fn prepared_adjoint_start_state_vjp_and_jacobian_match_cpu() {
    let Some(ctx) = ctx() else { return };
    let n = 14;

    let complex_circ = circuits::hardware_efficient_ansatz(n, 2, SEED);
    let complex_params = Parameters::all_rotations(&complex_circ);
    let real_circ = build_hea_real(n, 2, SEED + 3);
    let real_params = Parameters::all_rotations(&real_circ);

    let obs_a = PauliObservable::from_terms([
        (0.7, vec![PauliTerm::z(0), PauliTerm::z(1)]),
        (-0.5, vec![PauliTerm::x(2), PauliTerm::x(5)]),
        (0.3, vec![PauliTerm::y(3), PauliTerm::y(9)]),
    ])
    .unwrap();
    let obs_b = PauliObservable::from_terms([
        (-0.4, vec![PauliTerm::z(4), PauliTerm::z(13)]),
        (0.25, vec![]),
    ])
    .unwrap();
    let obs_zero = PauliObservable::from_terms([(0.0, vec![PauliTerm::z(0)])]).unwrap();

    // 1. Reusable PreparedAdjoint on GPU (complex and real) across two parameter sets.
    for (circ, params, label) in [
        (&complex_circ, &complex_params, "complex"),
        (&real_circ, &real_params, "real"),
    ] {
        let mut gpu_prep = PreparedCircuit::with_backend(
            circ.clone(),
            params.clone(),
            BackendKind::StatevectorGpu {
                context: ctx.clone(),
            },
        )
        .unwrap()
        .prepare_adjoint(&obs_a)
        .unwrap();
        let mut cpu_prep =
            PreparedCircuit::with_backend(circ.clone(), params.clone(), BackendKind::Statevector)
                .unwrap()
                .prepare_adjoint(&obs_a)
                .unwrap();

        for step in 0..2 {
            let values: Vec<f64> = (0..params.num_slots())
                .map(|i| 0.17 * (i as f64 + 1.0) + 0.31 * step as f64)
                .collect();
            let g = gpu_prep.evaluate(&values).unwrap();
            let c = cpu_prep.evaluate(&values).unwrap();
            assert!(
                (g.value - c.value).abs() < EPS_GRAD,
                "{label} prepared step {step} value mismatch: gpu={} cpu={}",
                g.value,
                c.value
            );
            for (k, (&gv, &cv)) in g.gradient.iter().zip(&c.gradient).enumerate() {
                assert!(
                    (gv - cv).abs() < EPS_GRAD,
                    "{label} prepared step {step} grad[{k}] mismatch: gpu={gv} cpu={cv}"
                );
            }
        }
    }

    // 2. Pure initial_state adjoint on GPU (real and complex start states).
    let dim = 1usize << n;
    let inv_norm = 1.0 / (dim as f64).sqrt();
    let real_start: Vec<Complex64> = (0..dim)
        .map(|i| {
            let sign = if (i.count_ones() & 1) == 0 { 1.0 } else { -1.0 };
            Complex64::new(sign * inv_norm, 0.0)
        })
        .collect();
    let mut complex_start = vec![Complex64::new(0.0, 0.0); dim];
    for (i, amp) in complex_start.iter_mut().enumerate() {
        let angle = 0.07 * (i % 37) as f64;
        *amp = Complex64::from_polar(inv_norm, angle);
    }

    for (circ, params, start, label) in [
        (&real_circ, &real_params, &real_start, "real_start"),
        (
            &complex_circ,
            &complex_params,
            &complex_start,
            "complex_start",
        ),
    ] {
        let cpu = simulate(circ)
            .backend(BackendKind::Statevector)
            .initial_state(start)
            .seed(SEED)
            .expectation_gradient(&obs_a, params)
            .unwrap();
        let gpu = simulate(circ)
            .backend(BackendKind::StatevectorGpu {
                context: ctx.clone(),
            })
            .initial_state(start)
            .seed(SEED)
            .expectation_gradient(&obs_a, params)
            .unwrap();
        assert!(
            (gpu.value - cpu.value).abs() < EPS_GRAD,
            "{label} value mismatch: gpu={} cpu={}",
            gpu.value,
            cpu.value
        );
        for (k, (&gv, &cv)) in gpu.gradient.iter().zip(&cpu.gradient).enumerate() {
            assert!(
                (gv - cv).abs() < EPS_GRAD,
                "{label} grad[{k}] mismatch: gpu={gv} cpu={cv}"
            );
        }
    }

    // 3. Multi-observable VJP and Jacobian on GPU (complex and real, plus zero edge cases).
    let observables = [obs_a, obs_b, obs_zero];
    let cotangents = [1.5, -0.75, 0.0];
    for (circ, params, label) in [
        (&complex_circ, &complex_params, "complex"),
        (&real_circ, &real_params, "real"),
    ] {
        let cpu_vjp = simulate(circ)
            .backend(BackendKind::Statevector)
            .seed(SEED)
            .expectation_vjp(&observables, &cotangents, params)
            .unwrap();
        let gpu_vjp = simulate(circ)
            .backend(BackendKind::StatevectorGpu {
                context: ctx.clone(),
            })
            .seed(SEED)
            .expectation_vjp(&observables, &cotangents, params)
            .unwrap();
        for (i, (&gv, &cv)) in gpu_vjp.values.iter().zip(&cpu_vjp.values).enumerate() {
            assert!(
                (gv - cv).abs() < EPS_GRAD,
                "{label} vjp val[{i}] mismatch: gpu={gv} cpu={cv}"
            );
        }
        for (k, (&gv, &cv)) in gpu_vjp.gradient.iter().zip(&cpu_vjp.gradient).enumerate() {
            assert!(
                (gv - cv).abs() < EPS_GRAD,
                "{label} vjp grad[{k}] mismatch: gpu={gv} cpu={cv}"
            );
        }

        let cpu_jac = simulate(circ)
            .backend(BackendKind::Statevector)
            .seed(SEED)
            .expectation_jacobian(&observables, params)
            .unwrap();
        let gpu_jac = simulate(circ)
            .backend(BackendKind::StatevectorGpu {
                context: ctx.clone(),
            })
            .seed(SEED)
            .expectation_jacobian(&observables, params)
            .unwrap();
        for (i, (&gv, &cv)) in gpu_jac.values.iter().zip(&cpu_jac.values).enumerate() {
            assert!(
                (gv - cv).abs() < EPS_GRAD,
                "{label} jac val[{i}] mismatch: gpu={gv} cpu={cv}"
            );
        }
        for (row, (gr, cr)) in gpu_jac.jacobian.iter().zip(&cpu_jac.jacobian).enumerate() {
            for (k, (&gv, &cv)) in gr.iter().zip(cr.iter()).enumerate() {
                assert!(
                    (gv - cv).abs() < EPS_GRAD,
                    "{label} jac[{row}][{k}] mismatch: gpu={gv} cpu={cv}"
                );
            }
        }
    }
}

#[test]
fn prepared_adjoint_gpu_tiled_complex_and_real_static_indices_match_cpu() {
    let Some(ctx) = ctx() else { return };
    let n = 14;

    // 1. Complex GPU PreparedAdjoint with 300-term JW Hamiltonian (cached PackedTiledComplexOp).
    let complex_circ = circuits::hardware_efficient_ansatz(n, 2, SEED + 5);
    let complex_params = Parameters::all_rotations(&complex_circ);
    let jw_ham =
        PauliObservable::from_terms(circuits::jordan_wigner_hamiltonian(n, 300, 0xDEAD_BEEF))
            .unwrap();
    let mut complex_prep = PreparedCircuit::with_backend(
        complex_circ.clone(),
        complex_params.clone(),
        BackendKind::StatevectorGpu {
            context: ctx.clone(),
        },
    )
    .unwrap()
    .prepare_adjoint(&jw_ham)
    .unwrap();

    for step in 0..3 {
        let vals: Vec<f64> = (0..complex_params.num_slots())
            .map(|k| 0.17 * (step + 1) as f64 + 0.031 * k as f64)
            .collect();
        let gpu = complex_prep.evaluate(&vals).unwrap();
        let bound = complex_params.bind(&complex_circ, &vals).unwrap();
        let cpu = run_expectation_gradient(&bound, &jw_ham, &complex_params, SEED).unwrap();
        assert!(
            (gpu.value - cpu.value).abs() < 1e-10,
            "tiled complex step {step} val mismatch: gpu={} cpu={}",
            gpu.value,
            cpu.value
        );
        for (k, (&gv, &cv)) in gpu.gradient.iter().zip(&cpu.gradient).enumerate() {
            assert!(
                (gv - cv).abs() < 1e-10,
                "tiled complex step {step} grad[{k}] mismatch: gpu={gv} cpu={cv}"
            );
        }
    }

    // 2. Real GPU PreparedAdjoint with 4 layers (multi-tile static d_op_indices with non-zero offsets).
    let real_circ = build_hea_real(n, 4, SEED + 9);
    let real_params = Parameters::all_rotations(&real_circ);
    let mut ising = PauliObservable::new();
    for q in 0..n {
        ising.add_term(0.4, vec![PauliTerm::z(q)]).unwrap();
    }
    for q in 0..n - 1 {
        ising
            .add_term(-0.7, vec![PauliTerm::z(q), PauliTerm::z(q + 1)])
            .unwrap();
    }
    let mut real_prep = PreparedCircuit::with_backend(
        real_circ.clone(),
        real_params.clone(),
        BackendKind::StatevectorGpu {
            context: ctx.clone(),
        },
    )
    .unwrap()
    .prepare_adjoint(&ising)
    .unwrap();
    assert!(real_prep.is_real());

    for step in 0..3 {
        let vals: Vec<f64> = (0..real_params.num_slots())
            .map(|k| -0.23 * (step + 1) as f64 + 0.029 * k as f64)
            .collect();
        let gpu = real_prep.evaluate(&vals).unwrap();
        let bound = real_params.bind(&real_circ, &vals).unwrap();
        let cpu = run_expectation_gradient(&bound, &ising, &real_params, SEED).unwrap();
        assert!(
            (gpu.value - cpu.value).abs() < EPS_GRAD,
            "real static indices step {step} val mismatch: gpu={} cpu={}",
            gpu.value,
            cpu.value
        );
        for (k, (&gv, &cv)) in gpu.gradient.iter().zip(&cpu.gradient).enumerate() {
            assert!(
                (gv - cv).abs() < EPS_GRAD,
                "real static indices step {step} grad[{k}] mismatch: gpu={gv} cpu={cv}"
            );
        }
    }
}
