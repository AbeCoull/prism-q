//! Launch, pass and drain counters on a real device. A missing device fails every test
//! unless `PRISM_ALLOW_NO_GPU=1` is set.

#![cfg(all(feature = "gpu", feature = "bench-internal"))]

mod gpu_device;

use std::sync::Arc;

use num_complex::Complex64;
use prism_q::__bench::{GpuPassCensus, gpu_pass_census};
use prism_q::backend::Backend;
use prism_q::circuit::{Circuit, Instruction, recognize_qft_blocks, smallvec};
use prism_q::gates::{BatchPhaseData, Gate};
use prism_q::gpu::GpuContext;
use prism_q::{StabilizerBackend, StatevectorBackend};

const NUM_QUBITS: usize = 12;

fn census_of(ctx: &Arc<GpuContext>, circuit: &Circuit) -> GpuPassCensus {
    let mut backend = StatevectorBackend::new(42).with_gpu(ctx.clone());
    backend
        .init(circuit.num_qubits, circuit.num_classical_bits)
        .unwrap();
    let before = gpu_pass_census(ctx);
    backend.apply_instructions(&circuit.instructions).unwrap();
    gpu_pass_census(ctx) - before
}

fn stabilizer_census_of(ctx: &Arc<GpuContext>, circuit: &Circuit) -> GpuPassCensus {
    let mut backend = StabilizerBackend::new(42).with_gpu(ctx.clone());
    let before = gpu_pass_census(ctx);
    backend
        .init(circuit.num_qubits, circuit.num_classical_bits)
        .unwrap();
    backend.apply_instructions(&circuit.instructions).unwrap();
    gpu_pass_census(ctx) - before
}

#[test]
fn each_gate_kernel_is_one_launch_and_one_pass() {
    let Some(ctx) = gpu_device::context() else {
        return;
    };
    let mut circuit = Circuit::new(NUM_QUBITS, 0);
    for q in 0..NUM_QUBITS {
        circuit.add_gate(Gate::H, &[q]);
        circuit.add_gate(Gate::Rz(0.1 * q as f64), &[q]);
    }
    for q in 0..NUM_QUBITS - 1 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    let gates = circuit.instructions.len() as u64;
    assert_eq!(
        census_of(&ctx, &circuit),
        GpuPassCensus {
            launches: gates,
            passes: gates,
            drains: 0,
            uploads: 0,
            dense_2q: 0,
            tiles: 0,
        }
    );
}

#[test]
fn staged_tables_upload_and_measurement_readbacks_drain_the_stream() {
    let Some(ctx) = gpu_device::context() else {
        return;
    };
    let mut circuit = Circuit::new(NUM_QUBITS, 1);
    circuit.add_gate(Gate::H, &[0]);
    let phases = (1..NUM_QUBITS).map(|q| (q, Complex64::from_polar(1.0, 0.3 * q as f64)));
    circuit.instructions.push(Instruction::Gate {
        gate: Gate::BatchPhase(Box::new(BatchPhaseData::new(phases))),
        targets: smallvec![0],
    });
    circuit.add_measure(0, 0);
    // H and the batch phase are one pass each and the batch phase uploads its table. The
    // run uploads the pending norm once; the measurement reduces (pass), decides on the
    // device (launch with no pass) and collapses (pass); the run reads the outcome back
    // once at its end.
    assert_eq!(
        census_of(&ctx, &circuit),
        GpuPassCensus {
            launches: 5,
            passes: 4,
            drains: 1,
            uploads: 2,
            dense_2q: 0,
            tiles: 0,
        }
    );
}

#[test]
fn recognized_qft_runs_as_tiled_passes_with_one_upload() {
    let Some(ctx) = gpu_device::context() else {
        return;
    };
    let expanded =
        prism_q::circuit::expand_qft_blocks(&prism_q::circuits::qft_circuit(20)).into_owned();
    let circuit = recognize_qft_blocks(&expanded).into_owned();
    assert_eq!(circuit.instructions.len(), 1);
    // Stages 11..20 in one gathered pass, 0..11 in the tile pass, then the output
    // bit reversal; the twiddle and phase tables go up once.
    assert_eq!(
        census_of(&ctx, &circuit),
        GpuPassCensus {
            launches: 3,
            passes: 3,
            drains: 0,
            uploads: 1,
            dense_2q: 0,
            tiles: 0,
        }
    );
}

#[test]
fn stabilizer_ghz_measure_all_runs_one_collapse_on_the_device() {
    let Some(ctx) = gpu_device::context() else {
        return;
    };
    let mut circuit = prism_q::circuits::ghz_circuit(1000);
    circuit.measure_all();
    // Init, one Clifford batch for H(0) that uploads 1 packed table, and one launch of the CX
    // chain kernel with no upload. The measure run uploads its state once. The first random mask has every bit set, so qubit 0
    // collapses (pivot, cascade, fixup); the second mask is clear, so every stabilizer
    // is diagonal and the other 999 outcomes come from the sign accumulation and its
    // readout, two launches. Drains: two masks and one readback of the run.
    assert_eq!(
        stabilizer_census_of(&ctx, &circuit),
        GpuPassCensus {
            launches: 1 + 1 + 1 + 2 + 3 + 2,
            passes: 1 + 1 + 1 + 2 + 1 + 1,
            drains: 2 + 1,
            uploads: 1 + 1,
            dense_2q: 0,
            tiles: 0,
        }
    );
}

#[test]
fn stabilizer_h_wall_measure_all_collapses_in_doubling_chunks() {
    let Some(ctx) = gpu_device::context() else {
        return;
    };
    let n = 512;
    let mut circuit = Circuit::new(n, n);
    for q in 0..n {
        circuit.add_gate(Gate::H, &[q]);
    }
    circuit.measure_all();
    // Init and one Clifford batch (1 packed table upload), then the run upload. Every outcome
    // is random: chunks of 1, 2, 4, ..., 256 and a last one of 1 make 10 chunks behind
    // 11 random masks, each mask a launch and a readback. Every qubit collapses
    // (pivot, cascade, fixup). The last mask is clear, so the diagonal finish runs
    // (two launches, nothing left to resolve) before one readback of the run.
    assert_eq!(
        stabilizer_census_of(&ctx, &circuit),
        GpuPassCensus {
            launches: 1 + 1 + 11 + n as u64 * 3 + 2,
            passes: 1 + 1 + 11 + n as u64 + 1,
            drains: 11 + 1,
            uploads: 1 + 1,
            dense_2q: 0,
            tiles: 0,
        }
    );
}

#[test]
fn device_sampling_draws_random_bits_on_the_device() {
    let Some(ctx) = gpu_device::context() else {
        return;
    };
    let n = 128;
    let mut circuit = Circuit::new(n, n);
    for q in 0..12 {
        circuit.add_gate(Gate::H, &[q]);
    }
    circuit.measure_all();
    let mut sampler = prism_q::compile_measurements(&circuit, 42)
        .unwrap()
        .with_gpu(ctx.clone());
    sampler.sample_bulk_packed_device(64).unwrap();
    // Two chunks of 65,536 shots: each fills its random bits on the device and launches
    // one sampling kernel, so nothing goes up and the shots stay on the device. The
    // parity tables went up on the first call.
    let before = gpu_pass_census(&ctx);
    sampler.sample_bulk_packed_device(131_072).unwrap();
    assert_eq!(
        gpu_pass_census(&ctx) - before,
        GpuPassCensus {
            launches: 4,
            passes: 0,
            drains: 0,
            uploads: 0,
            dense_2q: 0,
            tiles: 0,
        }
    );
}

#[test]
fn host_sampling_reads_the_shots_back_once() {
    let Some(ctx) = gpu_device::context() else {
        return;
    };
    let n = 128;
    let mut circuit = Circuit::new(n, n);
    for q in 0..64 {
        circuit.add_gate(Gate::H, &[q]);
    }
    for t in 64..n {
        for k in 0..3 {
            circuit.add_gate(Gate::Cx, &[(t + k) % 64, t]);
        }
    }
    circuit.measure_all();
    let mut sampler = prism_q::compile_measurements(&circuit, 42)
        .unwrap()
        .with_gpu(ctx.clone());
    sampler.sample_bulk_packed_device(64).unwrap();
    // Rank 64 with weight 256 keeps the host path on the device BTS sampler. Two chunks
    // fill and sample into one device matrix, which comes back in one copy.
    let before = gpu_pass_census(&ctx);
    let shots = sampler.sample_bulk_packed(131_072);
    assert_eq!(shots.num_shots(), 131_072);
    assert_eq!(
        gpu_pass_census(&ctx) - before,
        GpuPassCensus {
            launches: 4,
            passes: 0,
            drains: 1,
            uploads: 0,
            dense_2q: 0,
            tiles: 0,
        }
    );
}

#[test]
fn measurements_in_one_run_read_back_once() {
    let Some(ctx) = gpu_device::context() else {
        return;
    };
    let mut circuit = Circuit::new(NUM_QUBITS, 6);
    for q in 0..NUM_QUBITS {
        circuit.add_gate(Gate::H, &[q]);
    }
    for m in 0..6 {
        circuit.add_measure(m, m);
        circuit.add_gate(Gate::Rz(0.2), &[m + 6]);
    }
    let gates = NUM_QUBITS as u64 + 6;
    // Each measurement reduces, decides and collapses on the device; the pending norm
    // goes up once and every outcome comes back in one readback at the end of the run.
    assert_eq!(
        census_of(&ctx, &circuit),
        GpuPassCensus {
            launches: gates + 6 * 3,
            passes: gates + 6 * 2,
            drains: 1,
            uploads: 1,
            dense_2q: 0,
            tiles: 0,
        }
    );
}

// A damping, thermal or one-qubit Kraus site reduces and decides in one launch, then
// applies its branch: two launches, two passes over the state, nothing read back.
#[test]
fn trajectory_noise_sites_decide_on_the_device_without_a_readback() {
    use prism_q::NoiseChannel;
    let Some(ctx) = gpu_device::context() else {
        return;
    };
    let zero = Complex64::new(0.0, 0.0);
    let half = Complex64::new(std::f64::consts::FRAC_1_SQRT_2, 0.0);
    let channels = [
        NoiseChannel::AmplitudeDamping { gamma: 0.2 },
        NoiseChannel::PhaseDamping { gamma: 0.2 },
        NoiseChannel::ThermalRelaxation {
            t1: 50.0,
            t2: 40.0,
            gate_time: 12.0,
            excited_population: 0.2,
        },
        NoiseChannel::Custom {
            kraus: vec![[[half, zero], [zero, half]], [[zero, half], [half, zero]]],
        },
    ];
    for channel in channels {
        let mut backend = StatevectorBackend::new(42).with_gpu(ctx.clone());
        backend.init(NUM_QUBITS, 0).unwrap();
        backend
            .apply_instructions(&[Instruction::Gate {
                gate: Gate::H,
                targets: smallvec![3],
            }])
            .unwrap();
        let before = gpu_pass_census(&ctx);
        prism_q::__bench::apply_noise_sites(&mut backend, &[(3, channel)], 42, false).unwrap();
        assert_eq!(
            gpu_pass_census(&ctx) - before,
            GpuPassCensus {
                launches: 2,
                passes: 2,
                drains: 0,
                uploads: 0,
                dense_2q: 0,
                tiles: 0,
            }
        );
    }
}

// A noisy trajectory shot leaves its measurement outcomes on the device and reads them
// back once at the end, and once more before each conditional gate that reads one.
#[test]
fn noisy_trajectory_shot_reads_outcomes_back_at_guards_and_the_end() {
    use prism_q::circuit::ClassicalCondition;
    use prism_q::{NoiseChannel, NoiseEvent, NoiseModel};
    let Some(ctx) = gpu_device::context() else {
        return;
    };
    let mut circuit = Circuit::new(NUM_QUBITS, NUM_QUBITS);
    for q in 0..NUM_QUBITS {
        circuit.add_gate(Gate::H, &[q]);
        circuit.add_measure(q, q);
    }
    let mut guarded = circuit.clone();
    guarded.instructions.insert(
        NUM_QUBITS,
        Instruction::Conditional {
            condition: ClassicalCondition::BitIsOne(0),
            gate: Gate::X,
            targets: smallvec![NUM_QUBITS - 1],
        },
    );
    for (circuit, drains) in [(circuit, 1), (guarded, 2)] {
        let after_gate = circuit
            .instructions
            .iter()
            .map(|inst| match inst {
                Instruction::Gate { targets, .. } => vec![NoiseEvent {
                    channel: NoiseChannel::AmplitudeDamping { gamma: 0.1 },
                    qubits: std::iter::once(targets[0]).collect(),
                }],
                _ => Vec::new(),
            })
            .collect();
        let noise = NoiseModel {
            after_gate,
            readout: vec![None; NUM_QUBITS],
        };
        let mut backend = StatevectorBackend::new(42).with_gpu(ctx.clone());
        let before = gpu_pass_census(&ctx);
        prism_q::__bench::run_noisy_shot(&mut backend, &circuit, &noise, 42, true).unwrap();
        let census = gpu_pass_census(&ctx) - before;
        assert_eq!((census.drains, census.uploads), (drains, drains));
    }
}

#[test]
fn gated_tile_floor_tiles_ansatz_and_keeps_qaoa_batched_at_14q_16q() {
    use prism_q::circuit::fusion::fuse_circuit_for_profile;

    let Some(ctx) = gpu_device::context() else {
        return;
    };
    let seed = 0xDEAD_BEEF;
    let measure = |circuit: &Circuit| {
        let mut backend = StatevectorBackend::new(42).with_gpu(ctx.clone());
        let profile = backend.fusion_profile(circuit.num_qubits);
        let fused = fuse_circuit_for_profile(circuit, true, circuit.num_qubits, profile);
        backend
            .init(circuit.num_qubits, circuit.num_classical_bits)
            .unwrap();
        let before = gpu_pass_census(&ctx);
        backend.apply_instructions(&fused.instructions).unwrap();
        gpu_pass_census(&ctx) - before
    };

    for n in [14usize, 16] {
        let qaoa = measure(&prism_q::circuits::qaoa_circuit(n, 3, seed));
        assert_eq!(qaoa.tiles, 0, "qaoa_l3/{n} must stay on batched kernels");
        assert!(qaoa.launches <= 12, "qaoa_l3/{n}: {qaoa:?}");

        let hea = measure(&prism_q::circuits::hardware_efficient_ansatz(n, 5, seed));
        assert!(hea.tiles > 0, "hea_l5/{n} must tile: {hea:?}");
        assert_eq!(hea.dense_2q, 0, "hea_l5/{n} must avoid dense_2q launches");
        assert!(hea.launches <= 4, "hea_l5/{n}: {hea:?}");

        let rand = measure(&prism_q::circuits::random_circuit(n, 10, seed));
        assert!(rand.tiles > 0, "random_d10/{n} must tile: {rand:?}");
        assert_eq!(
            rand.dense_2q, 0,
            "random_d10/{n} must avoid dense_2q launches"
        );
        assert!(rand.launches <= 3, "random_d10/{n}: {rand:?}");
    }

    let qaoa_18 = measure(&prism_q::circuits::qaoa_circuit(18, 3, seed));
    assert!(qaoa_18.tiles > 0, "qaoa_l3/18 must tile: {qaoa_18:?}");
}

#[test]
fn statevector_gpu_pauli_rot_tiling_and_device_rdm_census() {
    use prism_q::PauliTerm;
    use prism_q::circuit::fusion::fuse_circuit_for_profile;

    let Some(ctx) = gpu_device::context() else {
        return;
    };
    let n = 16usize;
    let mut circuit = Circuit::new(n, 0);
    for q in 0..n {
        circuit.add_gate(Gate::Ry(0.2 + 0.05 * q as f64), &[q]);
    }
    for layer in 0..2 {
        for q in 0..n - 3 {
            circuit.add_pauli_rotation(
                0.15 + 0.02 * (layer * n + q) as f64,
                &[
                    PauliTerm::x(q),
                    PauliTerm::y(q + 1),
                    PauliTerm::z(q + 2),
                    PauliTerm::x(q + 3),
                ],
            );
        }
    }

    let mut backend = StatevectorBackend::new(42).with_gpu(ctx.clone());
    assert!(backend.supports_pauli_rotation());
    let profile = backend.fusion_profile(n);
    let fused = fuse_circuit_for_profile(&circuit, true, n, profile);
    backend.init(n, 0).unwrap();

    let before = gpu_pass_census(&ctx);
    backend.apply_instructions(&fused.instructions).unwrap();
    let rot_census = gpu_pass_census(&ctx) - before;
    assert!(
        rot_census.tiles > 0,
        "expected tiled PauliRot passes: {rot_census:?}"
    );
    assert!(
        rot_census.launches < 10,
        "expected tiled PauliRot to collapse 26 weight-4 rotations into <10 launches: {rot_census:?}"
    );

    let before_rdm = gpu_pass_census(&ctx);
    let rho = backend.reduced_density_matrix(&[0, 5, 11]).unwrap();
    let rdm_census = gpu_pass_census(&ctx) - before_rdm;
    assert_eq!(rho.len(), 64);
    assert_eq!(
        rdm_census.drains, 1,
        "device RDM should read back only the 8x8 matrix: {rdm_census:?}"
    );

    let before_schmidt = gpu_pass_census(&ctx);
    let sv = backend.schmidt_values(&[0, 5, 11]).unwrap();
    let schmidt_census = gpu_pass_census(&ctx) - before_schmidt;
    assert!(!sv.is_empty());
    assert_eq!(
        schmidt_census.drains, 1,
        "device Schmidt should read back only the smaller-side RDM: {schmidt_census:?}"
    );
}

#[test]
fn stabilizer_gpu_colmajor_single_upload_and_multiblock_det_census() {
    let Some(ctx) = gpu_device::context() else {
        return;
    };
    // 512q depth-10 cross-word heavy Clifford circuit takes GPU column-major with 1 upload.
    let cliff = prism_q::circuits::clifford_heavy_circuit(512, 10, 0xDEAD_BEEF);
    let census = stabilizer_census_of(&ctx, &cliff);
    assert_eq!(
        census.uploads, 1,
        "GPU colmajor batch must upload ops once: {census:?}"
    );

    // Partial deterministic measurement run (qubits 0..64 deterministic while 64..512 stay in X)
    // resolves all 64 outcomes in one multi-block launch and one run readback.
    let mut partial = Circuit::new(512, 64);
    for q in 64..512 {
        partial.add_gate(Gate::H, &[q]);
    }
    for q in 0..64 {
        partial.add_gate(Gate::X, &[q]);
    }
    for q in 0..64 {
        partial.add_measure(q, q);
    }
    let part_census = stabilizer_census_of(&ctx, &partial);
    assert_eq!(
        part_census.drains, 2,
        "partial deterministic run should read only 1 random mask + 1 run buffer: {part_census:?}"
    );
}

#[test]
fn dm_gpu_diagonal_superop_zero_upload_and_device_rdm_census() {
    use num_complex::Complex64;
    use prism_q::backend::density_matrix::DensityMatrixBackend;

    let Some(ctx) = gpu_device::context() else {
        return;
    };
    let n = 8usize;
    let mut dm = DensityMatrixBackend::new(42).with_gpu(ctx.clone());
    dm.init(n, 0).unwrap();
    let circuit = prism_q::circuits::random_circuit(n, 2, 0xDEAD_BEEF);
    dm.apply_instructions(&circuit.instructions).unwrap();

    // Diagonal 2q Kraus (tensor product of 1q phase damping) travels in kernel params: 0 uploads.
    let z = Complex64::new(0.0, 0.0);
    let o = Complex64::new(1.0, 0.0);
    let g = 0.1_f64;
    let k1 = [
        [[o, z], [z, Complex64::new((1.0 - g).sqrt(), 0.0)]],
        [[z, z], [z, Complex64::new(g.sqrt(), 0.0)]],
    ];
    let mut k2 = Vec::new();
    for a in &k1 {
        for b in &k1 {
            let mut m = [[z; 4]; 4];
            for r0 in 0..2 {
                for r1 in 0..2 {
                    for c0 in 0..2 {
                        for c1 in 0..2 {
                            m[r0 * 2 + r1][c0 * 2 + c1] = a[r0][c0] * b[r1][c1];
                        }
                    }
                }
            }
            k2.push(m);
        }
    }
    let before_diag = gpu_pass_census(&ctx);
    dm.apply_2q_kraus(0, 1, &k2);
    let diag_census = gpu_pass_census(&ctx) - before_diag;
    assert_eq!(
        diag_census.uploads, 0,
        "diagonal 2q superop must travel by kernel parameter: {diag_census:?}"
    );

    let before_rdm = gpu_pass_census(&ctx);
    let rho = dm.reduced_density_matrix(&[0, 3, 6]).unwrap();
    let rdm_census = gpu_pass_census(&ctx) - before_rdm;
    assert_eq!(rho.len(), 64);
    assert_eq!(
        (rdm_census.launches, rdm_census.drains),
        (1, 1),
        "device DM partial trace should run 1 launch and 1 tiny drain: {rdm_census:?}"
    );
}
