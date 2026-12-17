use super::*;

// The frame and compiled routes answer from the same distribution, so each is
// pinned off the result in the same test that reads the rates.
fn readout_route_circuit(pad: usize) -> Circuit {
    let mut circuit = Circuit::new(3, 3);
    circuit.add_gate(Gate::X, &[0]);
    circuit.add_gate(Gate::X, &[1]);
    for _ in 0..pad {
        circuit.add_gate(Gate::Z, &[2]);
    }
    circuit.add_measure(0, 0);
    circuit.add_measure(1, 1);
    circuit.add_measure(2, 2);
    circuit
}

fn bit_rate(shots: &[Vec<bool>], bit: usize, want: bool) -> f64 {
    shots.iter().filter(|s| s[bit] == want).count() as f64 / shots.len() as f64
}

// Rates far apart in both directions: applied before the reference bits are
// folded in, bit 0 would read p01 = 0.40 where p10 = 0.05 belongs. The bound is
// five sigma on a rate estimated from 20k draws, rounded up.
fn assert_asymmetric_readout_rates(circuit: &Circuit, engine: Engine) {
    let mut noise = NoiseModel::uniform_depolarizing(circuit, 0.0);
    noise.set_bit_readout_error(0, 0.40, 0.05);
    noise.set_bit_readout_error(2, 0.20, 0.60);

    let result = crate::sim::simulate(circuit)
        .noise(&noise)
        .seed(42)
        .shots(20_000)
        .unwrap();
    assert_eq!(result.metadata.engine, Some(engine));

    let flipped_one = bit_rate(&result.shots, 0, false);
    assert!(
        (flipped_one - 0.05).abs() < 0.02,
        "bit 0 measures 1 and takes p10 = 0.05, got {flipped_one}"
    );
    let flipped_zero = bit_rate(&result.shots, 2, true);
    assert!(
        (flipped_zero - 0.20).abs() < 0.02,
        "bit 2 measures 0 and takes p01 = 0.20, got {flipped_zero}"
    );
    assert!(
        result.shots.iter().all(|s| s[1]),
        "bit 1 carries no readout entry and must keep its noiseless value"
    );
}

#[test]
fn readout_rates_hold_on_the_frame_route() {
    assert_asymmetric_readout_rates(&readout_route_circuit(0), Engine::FrameSampler);
}

#[test]
fn readout_rates_hold_on_the_compiled_route() {
    assert_asymmetric_readout_rates(&readout_route_circuit(10), Engine::NoisyCompiledSampler);
}

fn entangled_route_circuit(pad: usize) -> Circuit {
    let mut circuit = Circuit::new(3, 3);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    circuit.add_gate(Gate::Cx, &[1, 2]);
    for _ in 0..pad {
        circuit.add_gate(Gate::Z, &[2]);
    }
    circuit.add_measure(0, 0);
    circuit.add_measure(1, 1);
    circuit.add_measure(2, 2);
    circuit
}

// The trajectory engine draws readout per shot against the unpacked record,
// which shares no code with the packed walk. Per-bit sigma is at most 0.0035 at
// 20k draws and the difference of two such estimates at most 0.005, so 0.03 is
// six sigma on the difference.
fn assert_matches_trajectory_engine(circuit: &Circuit, engine: Engine) {
    let mut noise = NoiseModel::uniform_depolarizing(circuit, 0.02);
    noise.set_bit_readout_error(0, 0.10, 0.30);
    noise.set_bit_readout_error(1, 0.25, 0.05);
    noise.set_bit_readout_error(2, 0.40, 0.10);

    let clifford = crate::sim::simulate(circuit)
        .noise(&noise)
        .seed(42)
        .shots(20_000)
        .unwrap();
    assert_eq!(clifford.metadata.engine, Some(engine));
    let trajectory = crate::sim::simulate(circuit)
        .backend(BackendKind::Statevector)
        .noise(&noise)
        .seed(42)
        .shots(20_000)
        .unwrap();
    assert_eq!(
        trajectory.metadata.backend,
        crate::sim::ResolvedBackend::Statevector
    );

    for bit in 0..3 {
        let c = bit_rate(&clifford.shots, bit, true);
        let t = bit_rate(&trajectory.shots, bit, true);
        assert!(
            (c - t).abs() < 0.03,
            "bit {bit}: clifford {c:.4} vs trajectory {t:.4}"
        );
    }
}

#[test]
fn readout_matches_the_trajectory_engine_on_the_frame_route() {
    assert_matches_trajectory_engine(&entangled_route_circuit(0), Engine::FrameSampler);
}

#[test]
fn readout_matches_the_trajectory_engine_on_the_compiled_route() {
    assert_matches_trajectory_engine(&entangled_route_circuit(7), Engine::NoisyCompiledSampler);
}

#[cfg(feature = "gpu")]
#[test]
fn noisy_gpu_test_circuit_routes_to_gpu_bts() {
    let mut circuit = Circuit::new(32, 32);
    for q in 0..16 {
        circuit.add_gate(Gate::H, &[q]);
    }
    for q in 16..32 {
        for k in 0..4 {
            circuit.add_gate(Gate::Cx, &[(q - 16 + k) % 16, q]);
        }
    }
    circuit.measure_all();
    let noise = NoiseModel::uniform_depolarizing(&circuit, 0.02);

    let gpu = compile_noisy(&circuit, &noise, 42)
        .unwrap()
        .with_gpu(crate::gpu::GpuContext::stub_for_tests());
    assert!(
        gpu.noiseless
            .should_use_gpu_bts(crate::gpu::bts_min_shots()),
        "the golden_gpu noisy reduction test relies on this circuit shape \
         passing the GPU BTS routing gates"
    );
}

#[cfg(feature = "gpu")]
#[test]
fn gpu_readout_bench_fixture_routes_to_gpu_bts() {
    let mut circuit = Circuit::new(100, 100);
    for q in 0..50 {
        circuit.add_gate(Gate::H, &[q]);
    }
    for q in 50..100 {
        for k in 0..4 {
            circuit.add_gate(Gate::Cx, &[(q - 50 + k) % 50, q]);
        }
    }
    circuit.measure_all();
    let mut noise = NoiseModel::uniform_depolarizing(&circuit, 0.001);
    noise.with_readout_error(0.02, 0.05);

    let gpu = compile_noisy(&circuit, &noise, 0xDEAD_BEEF)
        .unwrap()
        .with_gpu(crate::gpu::GpuContext::stub_for_tests());
    assert!(
        !gpu.readout.is_empty() && !gpu.events.has_pairs(),
        "the fixture must carry readout and no pair events"
    );
    assert!(
        gpu.noiseless.should_use_gpu_bts(1_000_000),
        "noisy_sampling/gpu_readout/parity_fan_100q_1m relies on this fixture \
         passing the GPU BTS routing gates"
    );
}

#[cfg(feature = "gpu")]
#[test]
fn compiled_noisy_with_stub_gpu_matches_cpu_below_threshold() {
    let n = 12;
    let mut circuit = circuits::ghz_circuit(n);
    circuit.measure_all();

    let noise = NoiseModel::uniform_depolarizing(&circuit, 0.01);
    let shots = 20_000;

    let mut cpu = compile_noisy(&circuit, &noise, 42).unwrap();
    let cpu_marginals = cpu.sample_marginals(shots);

    let mut gpu = compile_noisy(&circuit, &noise, 42)
        .unwrap()
        .with_gpu(crate::gpu::GpuContext::stub_for_tests());
    let gpu_marginals = gpu.sample_marginals(shots);

    for (idx, (cpu_p1, gpu_p1)) in cpu_marginals.iter().zip(gpu_marginals.iter()).enumerate() {
        assert!(
            (cpu_p1 - gpu_p1).abs() < 0.03,
            "marginal[{idx}] diverged too much: cpu={cpu_p1}, gpu={gpu_p1}"
        );
    }
}

#[cfg(feature = "gpu")]
#[test]
fn compiled_noisy_with_stub_gpu_low_rank_above_threshold_uses_cpu_fallback() {
    let shots = crate::gpu::bts_min_shots().max(1);
    let n = 12;
    let mut circuit = circuits::ghz_circuit(n);
    circuit.measure_all();

    let noise = NoiseModel::uniform_depolarizing(&circuit, 0.01);
    let mut gpu = compile_noisy(&circuit, &noise, 42)
        .unwrap()
        .with_gpu(crate::gpu::GpuContext::stub_for_tests());

    assert!(!gpu.noiseless.should_use_gpu_bts(shots));
    let counts = gpu.sample_counts(shots);
    let total: u64 = counts.values().sum();
    assert_eq!(total, shots as u64);
}

// The identity product is not a branch: an index of 0 would leave 1 firing
// shot in 15 unchanged and cut the effective rate by exactly that much.
#[test]
fn pair_branch_covers_the_fifteen_non_identity_products() {
    let mut seen = [0usize; 16];
    for i in 0..15_000 {
        let (l0, l1) = pair_branch(i as f64 / 15_000.0);
        seen[l0 * 4 + l1] += 1;
    }
    assert_eq!(seen[0], 0, "identity is not a branch");
    assert!(seen[1..].iter().all(|&count| count == 1000), "{seen:?}");
}

fn pair_event(qubits: [usize; 2], p: f64) -> NoiseEvent {
    NoiseEvent {
        channel: NoiseChannel::TwoQubitDepolarizing { p },
        qubits: qubits.into_iter().collect(),
    }
}

pub(super) fn bare_model(circuit: &Circuit) -> NoiseModel {
    NoiseModel {
        after_gate: vec![Vec::new(); circuit.instructions.len()],
        readout: vec![None; circuit.num_classical_bits],
    }
}

/// `X q0` then a CX chain, so the ideal record is all ones and every
/// single-qubit Z moves with the noise. `pad` is a run of Z on qubit 0, which
/// no Z-basis outcome sees and which moves the gate count per qubit across the
/// frame cutoff.
fn pair_chain_circuit(n: usize, pad: usize) -> Circuit {
    let mut circuit = Circuit::new(n, n);
    circuit.add_gate(Gate::X, &[0]);
    for q in 0..n - 1 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    for _ in 0..pad {
        circuit.add_gate(Gate::Z, &[0]);
    }
    for q in 0..n {
        circuit.add_measure(q, q);
    }
    circuit
}

fn pair_after_every_cx(circuit: &Circuit, p: f64) -> NoiseModel {
    let mut model = bare_model(circuit);
    for (slot, inst) in model.after_gate.iter_mut().zip(&circuit.instructions) {
        if let Instruction::Gate {
            gate: Gate::Cx,
            targets,
        } = inst
        {
            slot.push(pair_event([targets[0], targets[1]], p));
        }
    }
    model
}

fn chain_observables(n: usize) -> Vec<Vec<crate::PauliTerm>> {
    let mut observables: Vec<Vec<crate::PauliTerm>> =
        (0..n).map(|q| vec![crate::PauliTerm::z(q)]).collect();
    observables
        .extend((0..n - 1).map(|q| vec![crate::PauliTerm::z(q), crate::PauliTerm::z(q + 1)]));
    observables
}

fn sampled_chain_expectations(shots: &[Vec<bool>], n: usize) -> Vec<f64> {
    let total = shots.len() as f64;
    let mut got: Vec<f64> = (0..n)
        .map(|q| 1.0 - 2.0 * shots.iter().filter(|s| s[q]).count() as f64 / total)
        .collect();
    got.extend(
        (0..n - 1)
            .map(|q| 1.0 - 2.0 * shots.iter().filter(|s| s[q] != s[q + 1]).count() as f64 / total),
    );
    got
}

/// Five sigma on a Z expectation estimated from 20k draws at the worst-case
/// variance, rounded up.
const CHAIN_BAND: f64 = 0.036;

/// `circuit` and `noise` without the terminal measurements and their event
/// slots, the unitary half the density-matrix oracle accepts.
fn unmeasured(circuit: &Circuit, noise: &NoiseModel) -> (Circuit, NoiseModel) {
    let after_gate = circuit
        .instructions
        .iter()
        .zip(&noise.after_gate)
        .filter(|(inst, _)| !matches!(inst, Instruction::Measure { .. }))
        .map(|(_, events)| events.clone())
        .collect();
    let noise = NoiseModel {
        after_gate,
        readout: noise.readout.clone(),
    };
    (circuit.without_measurements(), noise)
}

fn assert_chain_matches_density_matrix(
    circuit: &Circuit,
    noise: &NoiseModel,
    n: usize,
    engine: Engine,
) {
    let result = crate::sim::simulate(circuit)
        .noise(noise)
        .seed(42)
        .shots(20_000)
        .unwrap();
    assert_eq!(result.metadata.engine, Some(engine));
    let (unitary, unitary_noise) = unmeasured(circuit, noise);
    let want = density_matrix_expectation_values(
        &unitary,
        &chain_observables(n),
        Some(&unitary_noise),
        42,
    )
    .unwrap();

    for (i, (g, w)) in sampled_chain_expectations(&result.shots, n)
        .iter()
        .zip(&want)
        .enumerate()
    {
        assert!(
            (g - w).abs() < CHAIN_BAND,
            "observable {i}: sampled {g:.4} against density matrix {w:.4}"
        );
    }
}

// Every qubit accumulates one letter per event that reaches it, so a single
// qubit Z here separates the joint draw from an implementation that resolves
// only the first target. The nearest-neighbour parities cannot: each is fed by
// one letter of each of two events, and dropping the second leaves the same
// marginal.
#[test]
fn pair_channel_matches_the_density_matrix_on_the_frame_route() {
    let circuit = pair_chain_circuit(8, 0);
    assert_chain_matches_density_matrix(
        &circuit,
        &pair_after_every_cx(&circuit, 0.05),
        8,
        Engine::FrameSampler,
    );
}

#[test]
fn pair_channel_matches_the_density_matrix_on_the_compiled_route() {
    let circuit = pair_chain_circuit(8, 18);
    assert_chain_matches_density_matrix(
        &circuit,
        &pair_after_every_cx(&circuit, 0.05),
        8,
        Engine::NoisyCompiledSampler,
    );
}

// The grouped route XORs the single-qubit rows through a flip lookup table
// while the pair table runs as a second pass over the same buffer, so a model
// carrying both is the only thing that exercises the two together.
#[test]
fn a_mixed_model_runs_the_flip_table_and_the_pair_pass() {
    let n = 9;
    let circuit = pair_chain_circuit(n, 18);

    let mut noise = pair_after_every_cx(&circuit, 0.02);
    for (slot, inst) in noise.after_gate.iter_mut().zip(&circuit.instructions) {
        if let Instruction::Gate {
            gate: Gate::X | Gate::Cx,
            targets,
        } = inst
        {
            slot.extend(targets.iter().map(|&q| NoiseEvent {
                channel: NoiseChannel::Depolarizing { p: 0.055 },
                qubits: smallvec![q],
            }));
        }
    }

    let sampler = compile_noisy(&circuit, &noise, 42).unwrap();
    assert!(sampler.z_lut.is_some(), "the flip table must be built");
    assert!(sampler.events.has_pairs());

    assert_chain_matches_density_matrix(&circuit, &noise, n, Engine::NoisyCompiledSampler);
}

/// `|++>` under one two-qubit channel, read back in the X basis. `pad` is an
/// even run of H on qubit 0, which leaves the state alone and moves the gate
/// count per qubit across the frame cutoff.
fn pair_x_basis_circuit(pad: usize) -> Circuit {
    let mut circuit = Circuit::new(2, 2);
    for _ in 0..pad {
        circuit.add_gate(Gate::H, &[0]);
    }
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::H, &[1]);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::H, &[1]);
    circuit.add_measure(0, 0);
    circuit.add_measure(1, 1);
    circuit
}

fn x_basis_pair_model(circuit: &Circuit, pad: usize, p: f64) -> NoiseModel {
    let mut model = bare_model(circuit);
    model.after_gate[pad + 1] = vec![pair_event([0, 1], p)];
    model
}

// In the X basis a bit reads 1 under Y or Z, so the outcome separates the 15
// branches into 3 that leave both bits at 0 and 4 that set both. Running the
// branch index 0 through 15 instead of 1 through 15 swaps identity in for ZZ
// and swaps those two rates. No Z-basis statistic can see that swap, because
// identity and ZZ flip the same measurements, namely none.
fn assert_identity_is_not_a_branch(circuit: &Circuit, pad: usize, engine: Engine) {
    let noise = x_basis_pair_model(circuit, pad, 1.0);
    let result = crate::sim::simulate(circuit)
        .noise(&noise)
        .seed(42)
        .shots(20_000)
        .unwrap();
    assert_eq!(result.metadata.engine, Some(engine));

    let total = result.shots.len() as f64;
    let both_zero = result.shots.iter().filter(|s| !s[0] && !s[1]).count() as f64 / total;
    let both_one = result.shots.iter().filter(|s| s[0] && s[1]).count() as f64 / total;
    assert!(
        (both_zero - 3.0 / 15.0).abs() < 0.02,
        "3 of the 15 branches leave both bits at 0, got {both_zero}"
    );
    assert!(
        (both_one - 4.0 / 15.0).abs() < 0.02,
        "4 of the 15 branches set both bits, got {both_one}"
    );
}

#[test]
fn identity_is_not_a_branch_on_the_frame_route() {
    assert_identity_is_not_a_branch(&pair_x_basis_circuit(0), 0, Engine::FrameSampler);
}

#[test]
fn identity_is_not_a_branch_on_the_compiled_route() {
    assert_identity_is_not_a_branch(&pair_x_basis_circuit(4), 4, Engine::NoisyCompiledSampler);
}

// One branch of 15 decides both letters, so each of the three outcomes that
// moves at least one bit carries `4p/15 = 0.133`. Two independent draws
// matching the per-qubit rate of `8p/15` would put `(8p/15)^2 = 0.071` on the
// corner where both bits move, which is the whole difference between a
// correlated channel and two uncorrelated ones.
fn assert_the_two_letters_are_drawn_jointly(circuit: &Circuit, engine: Engine) {
    let p = 0.5;
    let mut noise = bare_model(circuit);
    noise.after_gate[1] = vec![pair_event([0, 1], p)];

    let result = crate::sim::simulate(circuit)
        .noise(&noise)
        .seed(42)
        .shots(20_000)
        .unwrap();
    assert_eq!(result.metadata.engine, Some(engine));
    let total = result.shots.len() as f64;
    let rate = |want: [bool; 2]| {
        result
            .shots
            .iter()
            .filter(|s| s[0] == want[0] && s[1] == want[1])
            .count() as f64
            / total
    };

    let corner = 4.0 * p / 15.0;
    for (label, want, expected) in [
        ("both bits move", [false, false], corner),
        ("only qubit 0 moves", [false, true], corner),
        ("only qubit 1 moves", [true, false], corner),
        ("neither moves", [true, true], 1.0 - 3.0 * corner),
    ] {
        let got = rate(want);
        assert!(
            (got - expected).abs() < 0.02,
            "{label}: got {got:.4}, expected {expected:.4}"
        );
    }
}

#[test]
fn the_two_letters_are_drawn_jointly_on_the_frame_route() {
    assert_the_two_letters_are_drawn_jointly(&pair_chain_circuit(2, 0), Engine::FrameSampler);
}

#[test]
fn the_two_letters_are_drawn_jointly_on_the_compiled_route() {
    assert_the_two_letters_are_drawn_jointly(
        &pair_chain_circuit(2, 6),
        Engine::NoisyCompiledSampler,
    );
}

// A zero-rate pair flips nothing, so it must not cost the model the device
// path the way a live one does, and must not block the chain complex, which
// otherwise reads the channel variant alone. This is the reading the readout
// table already uses: inert, not absent.
#[test]
fn a_zero_rate_pair_channel_is_inert() {
    let circuit = pair_x_basis_circuit(4);

    let inert = x_basis_pair_model(&circuit, 4, 0.0);
    let sampler = compile_noisy(&circuit, &inert, 42).unwrap();
    assert!(!sampler.events.has_pairs());
    assert!(inert.is_pauli_only());
    assert!(crate::engines::homological::noisy_marginals_analytical(&circuit, &inert, 42).is_ok());

    let live = x_basis_pair_model(&circuit, 4, 0.2);
    let sampler = compile_noisy(&circuit, &live, 42).unwrap();
    assert!(sampler.events.has_pairs());
    assert!(!live.is_pauli_only());
}

// The inert entry must also draw nothing. A pass that draws and never fires
// leaves the record alone, so the draw shows only in what the stream feeds
// next: the readout entry, drawn from the same generator after the pair pass.
// The two runs share one seed and diverge on the first extra draw.
#[test]
fn a_zero_rate_pair_channel_consumes_no_randomness() {
    let mut circuit = Circuit::new(2, 2);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    for _ in 0..6 {
        circuit.add_gate(Gate::Z, &[0]);
    }
    circuit.add_measure(0, 0);
    circuit.add_measure(1, 1);

    let mut singles = NoiseModel::uniform_depolarizing(&circuit, 0.08);
    singles.set_bit_readout_error(0, 0.3, 0.3);
    let mut with_inert_pair = NoiseModel::uniform_depolarizing(&circuit, 0.08);
    with_inert_pair.set_bit_readout_error(0, 0.3, 0.3);
    with_inert_pair.after_gate[1].push(pair_event([0, 1], 0.0));

    let baseline = run_shots_noisy(&circuit, &singles, 999, 42).unwrap();
    let inert = run_shots_noisy(&circuit, &with_inert_pair, 999, 42).unwrap();
    assert_eq!(baseline.metadata.engine, Some(Engine::NoisyCompiledSampler));
    assert_eq!(inert.metadata.engine, Some(Engine::NoisyCompiledSampler));
    assert!(
        baseline.shots.iter().any(|s| s[0]) && baseline.shots.iter().any(|s| !s[0]),
        "the fixture must carry a random outcome for the comparison to mean anything"
    );
    assert_eq!(baseline.shots, inert.shots);
}

/// Two subsystems that no gate couples, over a deterministic all-ones record.
fn two_block_circuit() -> Circuit {
    let mut circuit = Circuit::new(4, 4);
    circuit.add_gate(Gate::X, &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    circuit.add_gate(Gate::X, &[2]);
    circuit.add_gate(Gate::Cx, &[2, 3]);
    for q in 0..4 {
        circuit.add_measure(q, q);
    }
    circuit
}

// A pair whose two qubits land in different subsystem blocks has no single
// block to be propagated in, so the model takes the monolithic compile. A pair
// inside one block keeps the filtered one.
#[test]
fn a_block_straddling_pair_leaves_the_filtered_compile() {
    let circuit = two_block_circuit();
    let blocks = circuit.independent_subsystems();
    assert_eq!(blocks.len(), 2);

    let model = |qubits: [usize; 2], p: f64| {
        let mut noise = bare_model(&circuit);
        noise.after_gate[1] = vec![pair_event(qubits, p)];
        noise
    };

    assert!(pairs_stay_in_one_block(
        &circuit,
        &model([0, 1], 0.2),
        &blocks
    ));
    assert!(!pairs_stay_in_one_block(
        &circuit,
        &model([1, 2], 0.2),
        &blocks
    ));
    assert!(
        pairs_stay_in_one_block(&circuit, &model([1, 2], 0.0), &blocks),
        "a zero-rate pair stores no row and constrains no route"
    );
}

// The filtered compile scatters each block's local masks back into the global
// measurement order, four rows for a pair where a single-qubit event has two.
// Nothing else reaches that scatter carrying a live pair.
#[test]
fn the_filtered_compile_carries_an_in_block_pair() {
    let circuit = two_block_circuit();
    let blocks = circuit.independent_subsystems();
    let mut noise = bare_model(&circuit);
    noise.after_gate[1] = vec![pair_event([0, 1], 0.5)];
    assert!(pairs_stay_in_one_block(&circuit, &noise, &blocks));

    let mut sampler = compile_noisy_filtered(&circuit, &noise, &blocks, 42).unwrap();
    assert!(sampler.events.has_pairs());
    let shots = sampler.sample_bulk_packed(20_000).to_shots();

    let observables: Vec<Vec<crate::PauliTerm>> = (0..4)
        .map(|q| vec![crate::PauliTerm::z(q)])
        .chain(std::iter::once(vec![
            crate::PauliTerm::z(0),
            crate::PauliTerm::z(1),
        ]))
        .collect();
    let (unitary, unitary_noise) = unmeasured(&circuit, &noise);
    let want = density_matrix_expectation_values(&unitary, &observables, Some(&unitary_noise), 42)
        .unwrap();

    let total = shots.len() as f64;
    let mut got: Vec<f64> = (0..4)
        .map(|q| 1.0 - 2.0 * shots.iter().filter(|s| s[q]).count() as f64 / total)
        .collect();
    got.push(1.0 - 2.0 * shots.iter().filter(|s| s[0] != s[1]).count() as f64 / total);

    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!(
            (g - w).abs() < CHAIN_BAND,
            "observable {i}: sampled {g:.4} against density matrix {w:.4}"
        );
    }
}

/// Shots of `circuit` under `noise` from the frame sampler, both compiled
/// sweeps, and statevector trajectories, labelled by route.
fn every_pauli_route(circuit: &Circuit, noise: &NoiseModel) -> Vec<(&'static str, Vec<Vec<bool>>)> {
    const SHOTS: usize = 64;
    let blocks = circuit.independent_subsystems();
    assert!(blocks.len() > 1, "the filtered sweep needs two blocks");
    let mut filtered = compile_noisy_filtered(circuit, noise, &blocks, 42).unwrap();
    let mut monolithic = compile_noisy_monolithic(circuit, noise, 42).unwrap();
    let trajectory = crate::sim::simulate(circuit)
        .backend(BackendKind::Statevector)
        .noise(noise)
        .seed(42)
        .shots(SHOTS)
        .unwrap();
    vec![
        (
            "frame",
            run_shots_noisy_frame(circuit, noise, SHOTS, 42)
                .unwrap()
                .shots,
        ),
        ("filtered", filtered.sample_bulk_packed(SHOTS).to_shots()),
        (
            "monolithic",
            monolithic.sample_bulk_packed(SHOTS).to_shots(),
        ),
        ("trajectory", trajectory.shots),
    ]
}

fn assert_every_route_reads(circuit: &Circuit, noise: &NoiseModel, want: &[bool]) {
    for (route, shots) in every_pauli_route(circuit, noise) {
        assert!(
            shots.iter().all(|shot| shot == want),
            "{route}: {:?} against {want:?}",
            shots.iter().find(|shot| *shot != want)
        );
    }
}

// A certain flip before each measurement of a terminal `measure_all` rides the
// slot of the measurement before it for every qubit but the first.
#[test]
fn a_flip_before_each_measurement_reaches_every_bit() {
    let mut circuit = Circuit::new(4, 4);
    for q in 0..4 {
        circuit.add_gate(Gate::Id, &[q]);
    }
    circuit.measure_all();
    let noise = NoiseBuilder::new()
        .before_measurements(NoiseChannel::Pauli {
            px: 1.0,
            py: 0.0,
            pz: 0.0,
        })
        .build(&circuit)
        .unwrap();
    assert_eq!(
        noise.after_gate[4].len(),
        1,
        "q1's flip sits on a measurement slot"
    );

    assert_every_route_reads(&circuit, &noise, &[true; 4]);
    let auto = crate::sim::simulate(&circuit)
        .noise(&noise)
        .seed(42)
        .shots(64)
        .unwrap();
    assert!(auto.shots.iter().all(|shot| shot == &[true; 4]));
}

// A flip on a measurement's slot lands after that read and before the next:
// q0 reads zero, then q1 and the second read of q0 both read one.
#[test]
fn a_flip_between_measurements_reaches_only_the_later_reads() {
    let mut circuit = Circuit::new(4, 3);
    circuit.add_gate(Gate::Cx, &[2, 3]);
    circuit.add_measure(0, 0);
    circuit.add_measure(1, 1);
    circuit.add_measure(0, 2);
    let flip = |q: usize| NoiseEvent::pauli(q, 1.0, 0.0, 0.0);
    let mut noise = bare_model(&circuit);
    noise.after_gate[1] = vec![flip(0), flip(1)];

    assert_every_route_reads(&circuit, &noise, &[false, true, true]);
}

// Crosstalk puts a flip on a spectator in the slot of a gate from another
// subsystem block: X q3 after CX(0,1) and X q0 after CX(2,3).
#[test]
fn a_spectator_flip_stays_on_its_own_qubit() {
    let mut circuit = Circuit::new(4, 4);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    circuit.add_gate(Gate::Cx, &[2, 3]);
    circuit.measure_all();
    let noise = NoiseBuilder::new()
        .crosstalk(
            GateFilter::all(),
            [(3, 0)],
            NoiseChannel::Pauli {
                px: 1.0,
                py: 0.0,
                pz: 0.0,
            },
        )
        .build(&circuit)
        .unwrap();
    assert_eq!(noise.after_gate[1][0].qubits.as_slice(), &[0]);

    let want = [true, false, false, true];
    assert_every_route_reads(&circuit, &noise, &want);
    let mut public = compile_noisy(&circuit, &noise, 42).unwrap();
    assert!(
        public
            .sample_bulk_packed(64)
            .to_shots()
            .iter()
            .all(|shot| shot == &want)
    );
}
