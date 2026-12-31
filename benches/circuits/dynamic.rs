use super::common::{
    SEED, bench_noisy_shots, bench_run, bench_shots, configure_group, configure_group_at,
};
use super::sampling_noise::{
    assert_guard_reads_flipped_bit, with_readout_witness, witness_readout_noise,
};
use criterion::{BenchmarkId, Criterion};
use prism_q::circuit::dynamic::ClassicalType;
use prism_q::circuit::{Circuit, SmallVec};
use prism_q::gates::Gate;
use prism_q::{
    BackendKind, ClassicalCondition, DynamicProgram, DynamicProgramBuilder, Instruction, circuits,
};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Clifford layers over `n` qubits, emitted either as bare instructions or as
/// one guarded region per layer.
///
/// The guard holds for every layer, so both forms execute the same gates.
fn layered_clifford_body(circuit: &mut Circuit, n: usize, depth: usize, seed: u64) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let cliffords = [Gate::H, Gate::S, Gate::Sdg, Gate::X, Gate::Y, Gate::Z];
    for layer in 0..depth {
        for q in 0..n {
            let pick = rng.random_range(0..cliffords.len());
            circuit.add_gate(cliffords[pick].clone(), &[q]);
        }
        for q in ((layer % 2)..n - 1).step_by(2) {
            circuit.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
}

fn guarded_layers_circuit(n: usize, depth: usize, guard: Option<ClassicalCondition>) -> Circuit {
    let mut circuit = Circuit::new(n, 1);
    circuit.add_measure(0, 0);
    for layer in 0..depth {
        let mut body = Circuit::new(n, 1);
        layered_clifford_body(&mut body, n, 1, SEED ^ layer as u64);
        match &guard {
            Some(condition) => {
                if let Some(region) =
                    prism_q::circuit::guarded(condition.clone(), body.instructions)
                {
                    circuit.instructions.push(region);
                }
            }
            None => circuit.instructions.extend(body.instructions),
        }
    }
    circuit
}

/// What a guard costs: identical Clifford layers, once wrapped in a per-layer
/// guarded region that always holds and once emitted bare.
///
/// The statevector pair is dominated by fusion rather than by the branch, since
/// no pass fuses inside a region body or across its boundary. The `nofuse_`
/// pair on the stabilizer backend, which declines fused gates so the pass is
/// skipped on both sides, is the one that prices the branch alone.
fn bench_dynamic_guarded_region(c: &mut Criterion) {
    let mut group = c.benchmark_group("dynamic/guarded_region");
    configure_group(&mut group);

    for &n in &[16usize, 20] {
        let taken = ClassicalCondition::BitIsZero(0);
        let guarded_circuit = guarded_layers_circuit(n, 20, Some(taken));
        let plain_circuit = guarded_layers_circuit(n, 20, None);

        bench_run(
            &mut group,
            BenchmarkId::from_parameter(format!("{n}")),
            BackendKind::Statevector,
            &guarded_circuit,
            SEED,
        );
        bench_run(
            &mut group,
            BenchmarkId::from_parameter(format!("unguarded_{n}")),
            BackendKind::Statevector,
            &plain_circuit,
            SEED,
        );

        // The stabilizer backend declines fused gates, so the fusion pass is
        // skipped for both forms and the pair prices the branch alone.
        bench_run(
            &mut group,
            BenchmarkId::from_parameter(format!("nofuse_{n}")),
            BackendKind::Stabilizer,
            &guarded_circuit,
            SEED,
        );
        bench_run(
            &mut group,
            BenchmarkId::from_parameter(format!("nofuse_unguarded_{n}")),
            BackendKind::Stabilizer,
            &plain_circuit,
            SEED,
        );
    }

    group.finish();
}

/// A region guarded on a bit no preceding measurement writes, so it can never
/// be taken. Prices the coarse sampling predicate: the `absent` row is the same
/// circuit with the region deleted.
fn dead_region_circuit(n: usize, with_region: bool) -> Circuit {
    let mut circuit = Circuit::new(n, n);
    if with_region {
        let mut body = Circuit::new(n, n);
        body.add_gate(Gate::X, &[0]);
        body.add_gate(Gate::Cx, &[0, 1]);
        if let Some(region) =
            prism_q::circuit::guarded(ClassicalCondition::BitIsOne(n - 1), body.instructions)
        {
            circuit.instructions.push(region);
        }
    }
    layered_clifford_body(&mut circuit, n, 10, SEED);
    circuit.measure_all();
    circuit
}

fn bench_dynamic_dead_region(c: &mut Criterion) {
    let mut group = c.benchmark_group("dynamic/dead_region");
    configure_group(&mut group);

    for &n in &[16usize, 20] {
        let with_region = dead_region_circuit(n, true);
        let without_region = dead_region_circuit(n, false);

        bench_shots(
            &mut group,
            BenchmarkId::from_parameter(format!("{n}")),
            BackendKind::Auto,
            &with_region,
            1_000,
            SEED,
        );
        bench_shots(
            &mut group,
            BenchmarkId::from_parameter(format!("absent_{n}")),
            BackendKind::Auto,
            &without_region,
            1_000,
            SEED,
        );
    }

    group.finish();
}

/// A region that genuinely branches on a measured bit, so the run replays once
/// per shot. The `terminal` row is the same circuit with the region deleted,
/// which samples one evolved distribution.
fn shot_cliff_circuit(n: usize, with_region: bool) -> Circuit {
    let mut circuit = Circuit::new(n, n);
    layered_clifford_body(&mut circuit, n, 6, SEED);
    circuit.add_measure(0, 0);
    if with_region {
        let mut body = Circuit::new(n, n);
        body.add_gate(Gate::X, &[1]);
        body.add_gate(Gate::Cx, &[1, 2]);
        if let Some(region) =
            prism_q::circuit::guarded(ClassicalCondition::BitIsOne(0), body.instructions)
        {
            circuit.instructions.push(region);
        }
    }
    for q in 1..n {
        circuit.add_measure(q, q);
    }
    circuit
}

fn bench_dynamic_shots(c: &mut Criterion) {
    let mut group = c.benchmark_group("dynamic/shots");
    configure_group(&mut group);

    let n = 16;
    let with_region = shot_cliff_circuit(n, true);
    let without_region = shot_cliff_circuit(n, false);

    for &shots in &[1_000usize, 10_000] {
        bench_shots(
            &mut group,
            BenchmarkId::from_parameter(format!("{shots}")),
            BackendKind::Auto,
            &with_region,
            shots,
            SEED,
        );
        bench_shots(
            &mut group,
            BenchmarkId::from_parameter(format!("terminal_{shots}")),
            BackendKind::Auto,
            &without_region,
            shots,
            SEED,
        );
    }

    group.finish();
}

fn add_brickwork_rotations(circuit: &mut Circuit, n: usize, depth: usize, rng: &mut ChaCha8Rng) {
    for layer in 0..depth {
        for q in 0..n {
            circuit.add_gate(Gate::Ry(rng.random::<f64>() * std::f64::consts::TAU), &[q]);
            circuit.add_gate(Gate::Rz(rng.random::<f64>() * std::f64::consts::TAU), &[q]);
        }
        for q in ((layer % 2)..n - 1).step_by(2) {
            circuit.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
}

/// Random Ry/Rz layers with brick CX, a measurement of qubit 0 after `depth`
/// layers, then `depth` more layers and a measurement of the last qubit.
fn mid_circuit_rotation_circuit(n: usize, depth: usize) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    let mut circuit = Circuit::new(n, 2);
    add_brickwork_rotations(&mut circuit, n, depth, &mut rng);
    circuit.add_measure(0, 0);
    add_brickwork_rotations(&mut circuit, n, depth, &mut rng);
    circuit.add_measure(n - 1, 1);
    circuit
}

/// A mid-circuit measurement replays the circuit once per shot. The 16-qubit row
/// runs fewer shots because each one is a full `2^16` evolution.
fn bench_dynamic_mid_circuit_shots(c: &mut Criterion) {
    let mut group = c.benchmark_group("dynamic/mid_circuit_shots");
    configure_group(&mut group);

    for &(n, shots) in &[
        (6usize, 1_000usize),
        (10, 1_000),
        (12, 1_000),
        (14, 200),
        (16, 32),
    ] {
        let circuit = mid_circuit_rotation_circuit(n, 2);
        bench_shots(
            &mut group,
            BenchmarkId::new(format!("{n}q"), shots),
            BackendKind::Auto,
            &circuit,
            shots,
            SEED,
        );
    }

    group.finish();
}

/// Two random Ry/Rz layers with brick CX, qubits 0 and 1 measured into bits `n`
/// and `n + 1`, two more layers, then every qubit measured.
fn mid_circuit_measure_all_circuit(n: usize) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    let mut circuit = Circuit::new(n, n + 2);
    add_brickwork_rotations(&mut circuit, n, 2, &mut rng);
    circuit.add_measure(0, n);
    circuit.add_measure(1, n + 1);
    add_brickwork_rotations(&mut circuit, n, 2, &mut rng);
    circuit.measure_all();
    circuit
}

/// Mid-circuit measurements followed by a full readout: nearly every shot ends
/// on its own record.
fn bench_dynamic_mid_circuit_measure_all(c: &mut Criterion) {
    let shots = 1_000usize;
    let mut group = c.benchmark_group("dynamic/mid_circuit_measure_all");
    configure_group(&mut group);
    for &n in &[12usize, 16] {
        let circuit = mid_circuit_measure_all_circuit(n);
        bench_shots(
            &mut group,
            BenchmarkId::new(format!("{n}q"), shots),
            BackendKind::Auto,
            &circuit,
            shots,
            SEED,
        );
    }
    group.finish();
}

/// `rounds` parity checks on `2n/3` data qubits and `n/3` ancillas: per round random
/// Ry/Rz on the data and a CX brick layer, then each ancilla gathers a data pair's
/// parity, is measured, conditions an X on the pair's first qubit, and is reset.
/// The data qubits are measured at the end.
fn parity_rounds_circuit(n: usize, rounds: usize) -> Circuit {
    let anc = n / 3;
    let data = 2 * anc;
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    let mut circuit = Circuit::new(n, rounds * anc + data);
    for r in 0..rounds {
        for q in 0..data {
            circuit.add_gate(Gate::Ry(rng.random::<f64>() * std::f64::consts::TAU), &[q]);
            circuit.add_gate(Gate::Rz(rng.random::<f64>() * std::f64::consts::TAU), &[q]);
        }
        for q in ((r % 2)..data - 1).step_by(2) {
            circuit.add_gate(Gate::Cx, &[q, q + 1]);
        }
        for j in 0..anc {
            let a = data + j;
            let bit = r * anc + j;
            circuit.add_gate(Gate::Cx, &[2 * j, a]);
            circuit.add_gate(Gate::Cx, &[2 * j + 1, a]);
            circuit.add_measure(a, bit);
            circuit.instructions.push(Instruction::Conditional {
                condition: ClassicalCondition::BitIsOne(bit),
                gate: Gate::X,
                targets: SmallVec::from_slice(&[2 * j]),
            });
            circuit.add_reset(a);
        }
    }
    for q in 0..data {
        circuit.add_measure(q, rounds * anc + q);
    }
    circuit
}

/// Many mid-circuit measurements with feedback and reset: past the first dozen
/// splits nearly every shot follows its own outcome history, so the 18-qubit row
/// prices one `2^18` evolution per shot.
fn bench_dynamic_parity_rounds(c: &mut Criterion) {
    let mut group = c.benchmark_group("dynamic/parity_rounds");
    configure_group_at(&mut group, 10);
    for &(n, shots) in &[(12usize, 1_000usize), (18, 100)] {
        let circuit = parity_rounds_circuit(n, 3);
        bench_shots(
            &mut group,
            BenchmarkId::new(format!("{n}q"), shots),
            BackendKind::Auto,
            &circuit,
            shots,
            SEED,
        );
    }
    group.finish();
}

/// Clifford layers, a measurement of qubit 0 that conditions an X on qubit 1,
/// a reset of qubit 0, more layers, then every qubit measured. The condition and
/// the reset keep it off the compiled sampler, so Auto replays it per shot on a
/// tableau.
fn dynamic_clifford_circuit(n: usize, depth: usize) -> Circuit {
    let mut circuit = Circuit::new(n, n);
    layered_clifford_body(&mut circuit, n, depth, SEED);
    circuit.add_measure(0, 0);
    circuit.instructions.push(Instruction::Conditional {
        condition: ClassicalCondition::BitIsOne(0),
        gate: Gate::X,
        targets: SmallVec::from_slice(&[1]),
    });
    circuit.add_reset(0);
    layered_clifford_body(&mut circuit, n, depth, SEED ^ 1);
    circuit.measure_all();
    circuit
}

/// Per-shot tableau replays, clean and under depolarizing noise, at widths the
/// statevector parallel floor covers but the tableau row loops do not.
fn bench_dynamic_clifford_shots(c: &mut Criterion) {
    let shots = 1_000usize;

    let mut group = c.benchmark_group("dynamic/clifford_shots");
    configure_group(&mut group);
    for &n in &[16usize, 32, 64] {
        let circuit = dynamic_clifford_circuit(n, 4);
        bench_shots(
            &mut group,
            BenchmarkId::new(format!("{n}q"), shots),
            BackendKind::Auto,
            &circuit,
            shots,
            SEED,
        );
    }
    group.finish();

    let mut group = c.benchmark_group("dynamic/noisy_clifford_shots");
    configure_group(&mut group);
    for &n in &[16usize, 64] {
        let circuit = dynamic_clifford_circuit(n, 4);
        let noise = prism_q::NoiseModel::uniform_depolarizing(&circuit, 0.001);
        bench_noisy_shots(
            &mut group,
            BenchmarkId::new(format!("{n}q"), shots),
            BackendKind::Auto,
            &circuit,
            &noise,
            shots,
            SEED,
        );
    }

    // A guard reading a bit under readout error. Symmetric readout stays on the
    // compiled sampler as an X on the measured alias; asymmetric readout lands that X
    // after the compiled sample, at the rate the record's value picks.
    let n = 16;
    let mut body = Circuit::new(n, n + 1);
    layered_clifford_body(&mut body, n, 4, SEED);
    body.add_measure(0, n);
    body.add_reset(0);
    layered_clifford_body(&mut body, n, 4, SEED ^ 1);
    body.measure_all();
    let circuit = with_readout_witness(body, n);
    for (tag, p01, p10, route) in [
        (
            "readout_symmetric",
            0.05,
            0.05,
            prism_q::ResolvedBackend::CompiledStabilizer,
        ),
        (
            "readout_asymmetric",
            0.02,
            0.05,
            prism_q::ResolvedBackend::CompiledStabilizer,
        ),
    ] {
        let noise = witness_readout_noise(&circuit, p01, p10);
        assert_guard_reads_flipped_bit(&circuit, &noise, shots, n, route);
        bench_noisy_shots(
            &mut group,
            BenchmarkId::new(format!("{tag}_{n}q"), shots),
            BackendKind::Auto,
            &circuit,
            &noise,
            shots,
            SEED,
        );
    }
    group.finish();
}

/// Independent blocks opening on a Clifford prefix, with a mid-circuit
/// measurement in each: Auto replays every shot on the decomposed route, each
/// block through its own Clifford prefix.
fn bench_dynamic_temporal_prefix_blocks(c: &mut Criterion) {
    let shots = 1_000usize;

    let mut group = c.benchmark_group("dynamic/temporal_prefix_blocks");
    configure_group(&mut group);
    for &block_size in &[6usize, 8] {
        let circuit = circuits::clifford_prefix_measured_blocks(2, block_size, 4, SEED);
        bench_shots(
            &mut group,
            BenchmarkId::new(format!("{}q", circuit.num_qubits), shots),
            BackendKind::Auto,
            &circuit,
            shots,
            SEED,
        );
    }
    group.finish();
}

/// Random Ry/Rz layers with brick CX over `n` qubits, then a repeat-until-success
/// loop on qubits 0 and 1 that succeeds with probability one half per attempt and
/// counts its attempts, then every other qubit measured.
fn rus_program(n: usize) -> DynamicProgram {
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    let mut b = DynamicProgramBuilder::new(n, n);
    for layer in 0..2 {
        for q in 0..n {
            b.add_gate(Gate::Ry(rng.random::<f64>() * std::f64::consts::TAU), &[q]);
            b.add_gate(Gate::Rz(rng.random::<f64>() * std::f64::consts::TAU), &[q]);
        }
        for q in ((layer % 2)..n - 1).step_by(2) {
            b.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    let tries = b.declare("tries", ClassicalType::Uint { width: 8 }, 0i64.into());
    b.add_measure(0, 0);
    let condition = b.expr("c[0] && tries < 64").unwrap();
    b.begin_while("rus", condition);
    b.add_reset(0)
        .add_gate(Gate::H, &[0])
        .add_gate(Gate::Cx, &[0, 1])
        .add_gate(Gate::Rz(0.7), &[1])
        .add_gate(Gate::Cx, &[0, 1])
        .add_measure(0, 0);
    let next = b.expr("tries + 1").unwrap();
    b.assign(tries, next);
    b.end().unwrap();
    for q in 1..n {
        b.add_measure(q, q);
    }
    b.build().unwrap()
}

/// A brickwork layer, then a loop that runs three more while a fresh measurement of
/// qubit 0 reads one, with probability 0.79 per pass, then every other qubit measured.
/// A few shots run far longer than the rest.
fn deep_retry_program(n: usize) -> DynamicProgram {
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    let mut opening = Circuit::new(n, n);
    add_brickwork_rotations(&mut opening, n, 1, &mut rng);
    let mut body = Circuit::new(n, n);
    add_brickwork_rotations(&mut body, n, 3, &mut rng);
    for circuit in [&mut opening, &mut body] {
        circuit.add_reset(0);
        circuit.add_gate(Gate::Ry(2.2), &[0]);
        circuit.add_measure(0, 0);
    }
    let mut b = DynamicProgramBuilder::new(n, n);
    b.append(&opening);
    let condition = b.expr("c[0]").unwrap();
    b.begin_while("retry", condition);
    b.append(&body);
    b.end().unwrap();
    for q in 1..n {
        b.add_measure(q, q);
    }
    b.build().unwrap()
}

/// A dynamic program: on the host statevector the shots walk the loop together,
/// splitting at each attempt's measurement, then read every other qubit.
fn bench_dynamic_rus(c: &mut Criterion) {
    let shots = 1_000usize;
    let mut group = c.benchmark_group("dynamic/rus");
    configure_group(&mut group);
    for &n in &[10usize, 16] {
        let program = rus_program(n);
        group.bench_with_input(BenchmarkId::from_parameter(n), &program, |b, program| {
            b.iter(|| {
                prism_q::simulate_program(program)
                    .seed(SEED)
                    .shots(shots)
                    .unwrap()
            });
        });
    }
    group.finish();
}

/// The repeat-until-success program under amplitude damping after every gate, which
/// runs one noisy trajectory per shot instead of splitting shots by outcome history,
/// then the same with readout error on the bit the loop reads.
fn bench_dynamic_rus_noisy(c: &mut Criterion) {
    let shots = 1_000usize;
    let n = 10;
    let program = rus_program(n);
    let rules = prism_q::NoiseBuilder::new().after_gates(
        prism_q::GateFilter::all(),
        prism_q::NoiseChannel::AmplitudeDamping { gamma: 0.001 },
    );
    let mut group = c.benchmark_group("dynamic/rus_noisy");
    configure_group(&mut group);
    group.bench_function(BenchmarkId::from_parameter(n), |b| {
        b.iter(|| {
            prism_q::simulate_program(&program)
                .noise(&rules)
                .seed(SEED)
                .shots(shots)
                .unwrap()
        });
    });

    // Widths where one shot's kernels would go parallel but the shots split instead.
    let wide_shots = 64usize;
    for n in [16usize, 18] {
        let wide = rus_program(n);
        group.bench_function(BenchmarkId::new(format!("{n}q"), wide_shots), |b| {
            b.iter(|| {
                prism_q::simulate_program(&wide)
                    .noise(&rules)
                    .seed(SEED)
                    .shots(wide_shots)
                    .unwrap()
            });
        });
    }

    let few_shots = 4usize;
    let retry = deep_retry_program(18);
    group.bench_function(BenchmarkId::new("retry_18q", few_shots), |b| {
        b.iter(|| {
            prism_q::simulate_program(&retry)
                .noise(&rules)
                .seed(SEED)
                .shots(few_shots)
                .unwrap()
        });
    });

    // Readout error on every bit, so the loop condition reads each attempt's flipped
    // bit. The loop leaves only on a read zero, which the record keeps.
    let rules = rules.uniform_readout_error(0.02, 0.05);
    let result = prism_q::simulate_program(&program)
        .noise(&rules)
        .seed(SEED)
        .shots(shots)
        .unwrap();
    assert_eq!(
        result.metadata.backend,
        prism_q::ResolvedBackend::Statevector
    );
    assert!(result.shots.iter().all(|shot| !shot[0]));
    group.bench_function(BenchmarkId::new("readout", n), |b| {
        b.iter(|| {
            prism_q::simulate_program(&program)
                .noise(&rules)
                .seed(SEED)
                .shots(shots)
                .unwrap()
        });
    });
    group.finish();
}

pub(super) fn register(c: &mut Criterion) {
    bench_dynamic_guarded_region(c);
    bench_dynamic_dead_region(c);
    bench_dynamic_shots(c);
    bench_dynamic_mid_circuit_shots(c);
    bench_dynamic_mid_circuit_measure_all(c);
    bench_dynamic_parity_rounds(c);
    bench_dynamic_clifford_shots(c);
    bench_dynamic_temporal_prefix_blocks(c);
    bench_dynamic_rus(c);
    bench_dynamic_rus_noisy(c);
}
