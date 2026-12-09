use super::super::DistributedStatevectorBackend;
use super::*;

#[test]
fn exchange_counters_track_communication() {
    relax_min_local_qubits();
    // A single rank keeps every qubit local, so no gate exchanges.
    let messages = run_ranks(1, |ctx| {
        let mut dist = DistributedStatevectorBackend::new(ctx, SEED);
        dist.init(4, 0).unwrap();
        dist.apply(&inst_h(3)).unwrap();
        dist.exchange_messages()
    });
    assert_eq!(messages[0], 0, "single rank never exchanges");

    // At 2 ranks qubit 3 is global and the local slice is 8 amplitudes. The
    // diagonal Z and Rz are free. Direct mode exchanges the full slice per H.
    // Relabel mode pays one half-slice exchange for the first H, after which
    // qubit 3 is local and the second H is free.
    let circuit = {
        let mut b = CircuitBuilder::new(4);
        b.z(3).rz(0.3, 3).h(3).h(3);
        b.build()
    };
    let direct = loopback_exchange_stats(&circuit, 2, usize::MAX, false);
    assert_eq!(
        direct,
        (2, 16),
        "two global H gates exchange the slice twice"
    );
    let relabeled = loopback_exchange_stats(&circuit, 2, usize::MAX, true);
    assert_eq!(relabeled, (1, 4), "one relabel moves half the slice once");
}

#[test]
fn relabel_makes_global_swap_free() {
    relax_min_local_qubits();
    let circuit = {
        let mut b = CircuitBuilder::new(5);
        b.x(0).swap(0, 4);
        b.build()
    };
    let direct = loopback_exchange_stats(&circuit, 2, usize::MAX, false);
    let relabeled = loopback_exchange_stats(&circuit, 2, usize::MAX, true);
    assert_eq!(direct.0, 1, "direct boundary swap exchanges once");
    assert_eq!(relabeled, (0, 0), "relabel swap is a map update");
}

#[test]
fn relabel_reduces_phased_exchange_volume() {
    relax_min_local_qubits();
    // Activity shifts from the bottom qubits to the top qubits, as after
    // fusion passes that concentrate work. Direct exchange pays for every
    // layer touching the global qubits; relabeling pays two half-slice moves
    // when the working set shifts and the remaining layers run locally.
    let n = 6;
    let mut b = CircuitBuilder::new(n);
    for q in 0..4 {
        b.ry(0.3 + 0.01 * q as f64, q);
    }
    b.cx(0, 1).cx(2, 3);
    for layer in 0..3 {
        for q in 2..n {
            b.ry(0.2 + 0.01 * (layer * n + q) as f64, q);
        }
        b.cx(2, 3).cx(3, 4).cx(4, 5);
    }
    let circuit = b.build();
    let direct = loopback_exchange_stats(&circuit, 4, usize::MAX, false);
    let relabeled = loopback_exchange_stats(&circuit, 4, usize::MAX, true);
    assert_eq!(
        relabeled,
        (2, 16),
        "two half-slice relabels cover every layer"
    );
    assert!(
        relabeled.1 < direct.1 / 4,
        "relabel volume {} should be far below direct volume {}",
        relabeled.1,
        direct.1
    );
}

#[test]
fn tiled_exchange_splits_messages_not_volume() {
    relax_min_local_qubits();
    let circuit = {
        let mut b = CircuitBuilder::new(5);
        b.h(4);
        b.build()
    };
    let full = loopback_exchange_stats(&circuit, 2, 1 << 20, false);
    let tiled = loopback_exchange_stats(&circuit, 2, 4, false);
    assert_eq!(full.0, 1, "full slice is one message");
    assert_eq!(tiled.0, 4, "16 amplitudes in chunks of 4 is four messages");
    assert_eq!(full.1, tiled.1, "total amplitudes exchanged is unchanged");

    let relabel_full = loopback_exchange_stats(&circuit, 2, 1 << 20, true);
    let relabel_tiled = loopback_exchange_stats(&circuit, 2, 4, true);
    assert_eq!(
        relabel_full,
        (1, 8),
        "relabel moves the half slice in one message"
    );
    assert_eq!(
        relabel_tiled,
        (2, 8),
        "8 amplitudes in chunks of 4 is two messages"
    );
}

#[test]
fn boundary_swap_direct_exchanges_half_the_slice() {
    relax_min_local_qubits();
    let circuit = {
        let mut b = CircuitBuilder::new(5);
        b.x(0).swap(0, 4);
        b.build()
    };
    let full = loopback_exchange_stats(&circuit, 2, usize::MAX, false);
    assert_eq!(
        full,
        (1, 8),
        "only the moving half of the 16-amplitude slice crosses"
    );
    let tiled = loopback_exchange_stats(&circuit, 2, 4, false);
    assert_eq!(tiled, (2, 8), "8 moving amplitudes in chunks of 4");
    assert_loopback_matches(&circuit, &[2, 4]);
}

#[test]
fn local_controls_cut_the_controlled_exchange_volume() {
    relax_min_local_qubits();
    let x_mat = [
        [Complex64::new(0.0, 0.0), Complex64::new(1.0, 0.0)],
        [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
    ];
    // One local control selects half the slice.
    let single = {
        let mut b = CircuitBuilder::new(5);
        b.h(0).cx(0, 4);
        b.build()
    };
    let stats = loopback_exchange_stats(&single, 2, usize::MAX, false);
    assert_eq!(stats, (1, 8), "one control selects len/2 of the slice");

    // Two local controls select a quarter.
    let double = {
        let mut b = CircuitBuilder::new(5);
        b.h(0).h(1).mcu(x_mat, &[0, 1], 4);
        b.build()
    };
    let stats = loopback_exchange_stats(&double, 2, usize::MAX, false);
    assert_eq!(stats, (1, 4), "two controls select len/4 of the slice");
    let tiled = loopback_exchange_stats(&double, 2, 2, false);
    assert_eq!(tiled, (2, 4), "4 sublattice amplitudes in chunks of 2");

    assert_loopback_matches(&single, &[2, 4]);
    assert_loopback_matches(&double, &[2, 4]);
}

#[test]
fn diagonal_cu_with_global_target_is_communication_free() {
    relax_min_local_qubits();
    let diag = [
        [Complex64::cis(0.3), Complex64::new(0.0, 0.0)],
        [Complex64::new(0.0, 0.0), Complex64::cis(0.7)],
    ];
    // The prep pays for x(4); the trailing h(0) makes the phase visible in
    // probabilities. The diagonal cu itself must add no exchange, so the
    // prep-only circuit and the full circuit report identical counters.
    let prep_only = {
        let mut b = CircuitBuilder::new(5);
        b.x(4).h(0).h(0);
        b.build()
    };
    let with_cu = {
        let mut b = CircuitBuilder::new(5);
        b.x(4).h(0).cu(diag, 0, 4).h(0);
        b.build()
    };
    for relabel in [false, true] {
        let base = loopback_exchange_stats(&prep_only, 2, usize::MAX, relabel);
        let full = loopback_exchange_stats(&with_cu, 2, usize::MAX, relabel);
        assert_eq!(
            base, full,
            "diagonal cu on a global target adds no exchange (relabel {relabel})"
        );
    }
    assert_loopback_matches(&with_cu, &[2, 4]);
}

#[test]
fn multi2q_star_shares_one_exchange_per_run() {
    relax_min_local_qubits();
    // Fan-out onto one global qubit, the syndrome-extraction shape: three
    // same-partner entries share a single exchange.
    let c = |re: f64| Complex64::new(re, 0.0);
    let z = c(0.0);
    let cx_mat = [
        [c(1.0), z, z, z],
        [z, c(1.0), z, z],
        [z, z, z, c(1.0)],
        [z, z, c(1.0), z],
    ];
    let cry_mat = |theta: f64| {
        let (sin, cos) = (theta / 2.0).sin_cos();
        [
            [c(1.0), z, z, z],
            [z, c(1.0), z, z],
            [z, z, c(cos), c(-sin)],
            [z, z, c(sin), c(cos)],
        ]
    };
    let mut circuit = Circuit::new(5, 0);
    {
        let gates = vec![(0, 4, cx_mat), (1, 4, cry_mat(0.3)), (2, 4, cry_mat(0.8))];
        for q in 0..3 {
            circuit.add_gate(crate::gates::Gate::H, &[q]);
        }
        circuit.add_gate(
            crate::gates::Gate::Multi2q(Box::new(crate::gates::Multi2qData { gates })),
            &[0, 1, 2, 4],
        );
    }
    let stats = loopback_exchange_stats(&circuit, 2, usize::MAX, false);
    assert_eq!(
        stats,
        (1, 16),
        "the three-entry run exchanges the slice once, not per entry"
    );
    assert_loopback_matches(&circuit, &[2, 4]);
}

#[test]
fn two_global_fused_2q_exchanges_two_slices() {
    use crate::gates::Gate;
    relax_min_local_qubits();
    // Qubits 3 and 4 are the two rank bits at 4 ranks; the slice is 8
    // amplitudes. The butterfly exchanges one slice per rank bit instead of
    // gathering three, and every rank pays the same.
    let mut circuit = Circuit::new(5, 0);
    circuit.add_gate(Gate::Fused2q(Box::new(dense_2q())), &[3, 4]);
    for stats in loopback_exchange_stats_all(&circuit, 4, usize::MAX, false) {
        assert_eq!(stats, (2, 16), "one slice per rank bit");
    }
    let tiled = loopback_exchange_stats(&circuit, 4, 3, false);
    assert_eq!(
        tiled,
        (6, 16),
        "8 amplitudes in tiles of 3 is three messages per step"
    );

    // Against the dense reference at 4 ranks, and at 8 ranks where the group of
    // four shares a third rank bit; tiles of 1, 3, and 4 cover the boundaries.
    let n = 6;
    let mut b = CircuitBuilder::new(n);
    for q in 0..n {
        b.h(q);
    }
    b.ry(0.4, n - 2).rz(0.9, n - 1).cx(0, n - 1);
    let mut circuit = b.build();
    circuit.add_gate(Gate::Fused2q(Box::new(dense_2q())), &[n - 2, n - 1]);
    assert_loopback_matches(&circuit, &[4, 8]);
    let expected = reference_probs(&circuit);
    for chunk in [1usize, 3, 4] {
        let actual = loopback_probs_with(&circuit, 4, chunk, false);
        for (i, (e, a)) in expected.iter().zip(actual.iter()).enumerate() {
            assert!(
                (e - a).abs() < TOL,
                "chunk {chunk}: prob[{i}] expected {e}, got {a}"
            );
        }
    }
}

#[test]
fn tiled_exchange_covers_two_qubit_and_swap_arms() {
    use crate::gates::{Gate, Multi2qData};
    relax_min_local_qubits();

    // Both-global SWAP at 4 ranks: rank 0 (bits 00) is a fixed point; rank 1
    // (bits 01) swaps its 8-amplitude slice with rank 2.
    let mut swap = Circuit::new(5, 0);
    swap.add_gate(Gate::X, &[0]);
    swap.add_gate(Gate::Swap, &[3, 4]);
    let full = loopback_exchange_stats_all(&swap, 4, usize::MAX, false);
    assert_eq!(full[0], (0, 0), "equal rank bits hold fixed points");
    assert_eq!(full[1], (1, 8), "differing rank bits swap the slice once");
    let tiled = loopback_exchange_stats_all(&swap, 4, 3, false);
    assert_eq!(
        tiled[1],
        (3, 8),
        "8 amplitudes in tiles of 3 is three messages"
    );
    assert_eq!(
        loopback_state_with(&swap, 4, usize::MAX, false),
        loopback_state_with(&swap, 4, 3, false),
        "tiling a swap is a pure copy"
    );

    // One global qubit at 2 ranks: the slice is 16 amplitudes and a tile holds
    // whole pair blocks of the local qubit, so the chunk rounds down to the
    // block and never below it.
    let one_global = |q0: usize, q1: usize| {
        let mut c = Circuit::new(5, 0);
        for q in 0..3 {
            c.add_gate(Gate::H, &[q]);
        }
        c.add_gate(Gate::Fused2q(Box::new(dense_2q())), &[q0, q1]);
        c
    };
    let low = one_global(0, 4);
    assert_eq!(loopback_exchange_stats(&low, 2, usize::MAX, false), (1, 16));
    assert_eq!(
        loopback_exchange_stats(&low, 2, 4, false),
        (4, 16),
        "blocks of 2 tile evenly into chunks of 4"
    );
    assert_eq!(
        loopback_exchange_stats(&low, 2, 3, false),
        (8, 16),
        "a chunk of 3 rounds down to one block of 2"
    );
    assert_eq!(
        loopback_exchange_stats(&low, 2, 1, false),
        (8, 16),
        "a chunk below the block is raised to one block"
    );
    let high = one_global(4, 2);
    assert_eq!(
        loopback_exchange_stats(&high, 2, 4, false),
        (2, 16),
        "blocks of 8 raise a chunk of 4 to one block"
    );

    // A same-partner run tiles by the widest entry's block.
    let mut run = Circuit::new(5, 0);
    for q in 0..3 {
        run.add_gate(Gate::H, &[q]);
    }
    let gates = vec![(0, 4, dense_2q()), (2, 4, dense_2q())];
    run.add_gate(Gate::Multi2q(Box::new(Multi2qData { gates })), &[0, 2, 4]);
    assert_eq!(loopback_exchange_stats(&run, 2, usize::MAX, false), (1, 16));
    assert_eq!(
        loopback_exchange_stats(&run, 2, 4, false),
        (2, 16),
        "the widest block of 8 sets the tile"
    );

    // Tiling changes the message shape only: the amplitudes are bit-identical
    // and match the dense reference.
    for circuit in [&low, &high, &run] {
        let whole = loopback_state_with(circuit, 2, usize::MAX, false);
        for chunk in [1usize, 3, 4] {
            assert_eq!(whole, loopback_state_with(circuit, 2, chunk, false));
        }
        assert_loopback_matches(circuit, &[2, 4]);
    }
}

/// Kronecker product of `Ry(0.3)` and `Rx(0.7)`: a unitary whose sixteen
/// entries are all nonzero, so every coefficient of a 2q path is exercised.
pub(super) fn dense_2q() -> [[Complex64; 4]; 4] {
    let (s, c) = (0.15f64).sin_cos();
    let ry = [
        [Complex64::new(c, 0.0), Complex64::new(-s, 0.0)],
        [Complex64::new(s, 0.0), Complex64::new(c, 0.0)],
    ];
    let (s, c) = (0.35f64).sin_cos();
    let rx = [
        [Complex64::new(c, 0.0), Complex64::new(0.0, -s)],
        [Complex64::new(0.0, -s), Complex64::new(c, 0.0)],
    ];
    let mut mat = [[Complex64::new(0.0, 0.0); 4]; 4];
    for (r, row) in mat.iter_mut().enumerate() {
        for (col, entry) in row.iter_mut().enumerate() {
            *entry = ry[r >> 1][col >> 1] * rx[r & 1][col & 1];
        }
    }
    mat
}

fn inst_h(q: usize) -> crate::circuit::Instruction {
    crate::circuit::Instruction::Gate {
        gate: crate::gates::Gate::H,
        targets: crate::circuit::smallvec![q],
    }
}

/// Run `circuit` across `size` ranks with the given exchange chunk and relabel
/// setting; return rank 0's `(message_count, amplitude_count)`.
fn loopback_exchange_stats(
    circuit: &Circuit,
    size: usize,
    chunk: usize,
    relabel: bool,
) -> (u64, u64) {
    loopback_exchange_stats_all(circuit, size, chunk, relabel).swap_remove(0)
}

/// [`loopback_exchange_stats`] for every rank, in rank order.
fn loopback_exchange_stats_all(
    circuit: &Circuit,
    size: usize,
    chunk: usize,
    relabel: bool,
) -> Vec<(u64, u64)> {
    run_ranks(size, |ctx| {
        let mut backend = DistributedStatevectorBackend::new(ctx, SEED);
        backend.set_exchange_chunk(chunk);
        backend.set_relabel(relabel);
        backend
            .init(circuit.num_qubits, circuit.num_classical_bits)
            .unwrap();
        backend.apply_instructions(&circuit.instructions).unwrap();
        (backend.exchange_messages(), backend.exchange_amplitudes())
    })
}

/// Run `circuit` without fusion across `size` ranks and return rank 0's
/// gathered amplitudes, for bit-level comparisons between exchange shapes.
fn loopback_state_with(
    circuit: &Circuit,
    size: usize,
    chunk: usize,
    relabel: bool,
) -> Vec<Complex64> {
    run_ranks(size, |ctx| {
        let mut backend = DistributedStatevectorBackend::new(ctx, SEED);
        backend.set_exchange_chunk(chunk);
        backend.set_relabel(relabel);
        backend
            .init(circuit.num_qubits, circuit.num_classical_bits)
            .unwrap();
        backend.apply_instructions(&circuit.instructions).unwrap();
        backend.export_statevector().unwrap()
    })
    .swap_remove(0)
}

/// The `distributed/cyclic_wall` bench circuit: `layers` rounds of a seeded Rx
/// or Ry on every qubit followed by a nearest neighbour CX ring, so each layer
/// scans the whole register in index order.
fn cyclic_wall(n: usize, layers: usize, seed: u64) -> Circuit {
    use rand::{RngExt, SeedableRng};
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
    let mut circuit = Circuit::new(n, 0);
    for _ in 0..layers {
        for q in 0..n {
            let theta = rng.random_range(0.0..std::f64::consts::TAU);
            let gate = if rng.random_bool(0.5) {
                crate::gates::Gate::Rx(theta)
            } else {
                crate::gates::Gate::Ry(theta)
            };
            circuit.add_gate(gate, &[q]);
        }
        for q in 0..n {
            circuit.add_gate(crate::gates::Gate::Cx, &[q, (q + 1) % n]);
        }
    }
    circuit
}

/// How the wall reaches the backend: `Direct` disables relabeling, `PerGate`
/// feeds one instruction at a time through `apply` (the least recently used
/// relabel path), `Planned` hands `apply_instructions` the whole slice.
#[derive(Clone, Copy, Debug, PartialEq)]
enum WallMode {
    Direct,
    PerGate,
    Planned,
}

/// Run `circuit` across `size` ranks in the given mode and return every rank's
/// `(message_count, amplitude_count)` in rank order.
fn wall_exchange_stats_all(circuit: &Circuit, size: usize, mode: WallMode) -> Vec<(u64, u64)> {
    run_ranks(size, |ctx| {
        let mut backend = DistributedStatevectorBackend::new(ctx, SEED);
        backend.set_relabel(mode != WallMode::Direct);
        backend
            .init(circuit.num_qubits, circuit.num_classical_bits)
            .unwrap();
        match mode {
            WallMode::PerGate => {
                for instruction in &circuit.instructions {
                    backend.apply(instruction).unwrap();
                }
            }
            WallMode::Direct | WallMode::Planned => {
                backend.apply_instructions(&circuit.instructions).unwrap();
            }
        }
        (backend.exchange_messages(), backend.exchange_amplitudes())
    })
}

/// Rank 0's `(message_count, amplitude_count)` for the three layer cyclic wall
/// at 16 qubits across 4 ranks: 14 local positions against a 16 qubit working
/// set, the adverse case for eviction by last use. Relabel exchanges are
/// symmetric, so every rank reports the same pair in the relabel modes.
fn cyclic_wall_exchange_stats(mode: WallMode) -> (u64, u64) {
    let circuit = cyclic_wall(16, 3, 0xDEAD_BEEF);
    let stats = wall_exchange_stats_all(&circuit, 4, mode);
    if mode != WallMode::Direct {
        assert!(
            stats.iter().all(|&s| s == stats[0]),
            "{mode:?}: relabel exchanges differ across ranks: {stats:?}"
        );
    }
    stats[0]
}

#[test]
fn cyclic_wall_pins_the_exchange_counters_per_mode() {
    relax_min_local_qubits();
    // Direct exchange on rank 0: per layer, a full slice for each of the two
    // rank bit rotations and the control half of the slice for the one CX
    // whose target is a rank bit and whose control is local. Per-gate relabel
    // evicts the qubit the ring reaches next, so it pays far more.
    assert_eq!(
        cyclic_wall_exchange_stats(WallMode::Direct),
        (9, 122880),
        "direct exchange"
    );
    assert_eq!(
        cyclic_wall_exchange_stats(WallMode::PerGate),
        (80, 655360),
        "per-gate relabel with least recently used eviction"
    );
    // Planned windows relabel at most the two rank bit positions per window
    // and evict by furthest next use.
    let planned = cyclic_wall_exchange_stats(WallMode::Planned);
    assert_eq!(planned, (12, 98304), "planned relabel");
}

#[test]
fn noisy_cyclic_wall_uses_lookahead_relabeling() {
    relax_min_local_qubits();
    let circuit = cyclic_wall(16, 3, 0xDEAD_BEEF);
    let noise = NoiseModel::uniform_depolarizing(&circuit, 0.01);
    let stats = run_ranks(4, |ctx| {
        let mut backend = DistributedStatevectorBackend::new(ctx, SEED);
        crate::sim::trajectory::run_trajectories_held(
            &mut backend,
            DistributedStatevectorBackend::set_seed,
            &circuit,
            &noise,
            1,
            SEED,
            ResolvedBackend::Distributed,
        )
        .expect("distributed noisy shot");
        (backend.exchange_messages(), backend.exchange_amplitudes())
    });
    assert!(
        stats.iter().all(|&s| s == stats[0]),
        "relabel exchanges differ across ranks: {stats:?}"
    );
    // Matches WallMode::Planned (12 messages, 98,304 amplitudes) rather than
    // WallMode::PerGate (80 messages, 655,360 amplitudes).
    assert_eq!(stats[0], (12, 98304), "noisy lookahead relabel");
}

#[test]
fn rank_bit_kraus_1q_relabels_once_before_reading_rdm() {
    relax_min_local_qubits();
    let mut b = CircuitBuilder::new(6);
    b.rz(0.3, 5);
    let circuit = b.build();
    let gamma = 0.2_f64;
    let keep = (1.0 - gamma).sqrt();
    let r = |re: f64| Complex64::new(re, 0.0);
    let (diag, off, s) = (0.5 * (1.0 + keep), 0.5 * (1.0 - keep), 0.5 * gamma.sqrt());
    let channel = NoiseChannel::Custom {
        kraus: vec![
            [[r(diag), r(off)], [r(off), r(diag)]],
            [[r(s), r(-s)], [r(s), r(-s)]],
        ],
    };
    let noise = NoiseModel {
        after_gate: vec![vec![NoiseEvent {
            channel,
            qubits: smallvec::smallvec![5],
        }]],
        readout: Vec::new(),
    };
    let stats = run_ranks(2, |ctx| {
        let mut backend = DistributedStatevectorBackend::new(ctx, SEED);
        crate::sim::trajectory::run_trajectories_held(
            &mut backend,
            DistributedStatevectorBackend::set_seed,
            &circuit,
            &noise,
            1,
            SEED,
            ResolvedBackend::Distributed,
        )
        .expect("rank-bit custom Kraus");
        (backend.exchange_messages(), backend.exchange_amplitudes())
    });
    // One half-slice relabel exchange (16 amplitudes on a 6q/2-rank shard of 32),
    // shared by both the 1q RDM read and the 1q Kraus branch apply.
    assert_eq!(
        stats[0],
        (1, 16),
        "single relabel exchange for rank-bit 1q Kraus"
    );
}

/// The `distributed/steady_state_batched` bench circuit: fused QAOA behind a
/// SWAP that parks circuit qubit 0 on the rank bit, so every fused Rx layer
/// spans one more qubit than there are local positions.
fn steady_state_circuits(n: usize) -> (Circuit, Circuit) {
    let fused =
        crate::circuit::fusion::fuse_circuit(&crate::circuits::qaoa_circuit(n, 3, SEED), true)
            .into_owned();
    let mut prefix = Circuit::new(n, 0);
    prefix.add_gate(crate::gates::Gate::Swap, &[0, n - 1]);
    (prefix, fused)
}

/// Rank 0's `(message_count, amplitude_count)` and amplitudes for the steady
/// state circuit at `n` qubits across 2 ranks in the given relabel mode.
fn steady_state_run(n: usize, mode: WallMode) -> ((u64, u64), Vec<Complex64>) {
    let (prefix, fused) = steady_state_circuits(n);
    run_ranks(2, |ctx| {
        let mut backend = DistributedStatevectorBackend::new(ctx, SEED);
        backend.set_relabel(mode != WallMode::Direct);
        backend
            .init(fused.num_qubits, fused.num_classical_bits)
            .unwrap();
        match mode {
            WallMode::PerGate => {
                for instruction in prefix.instructions.iter().chain(&fused.instructions) {
                    backend.apply(instruction).unwrap();
                }
            }
            WallMode::Direct | WallMode::Planned => {
                backend.apply_instructions(&prefix.instructions).unwrap();
                backend.apply_instructions(&fused.instructions).unwrap();
            }
        }
        let stats = (backend.exchange_messages(), backend.exchange_amplitudes());
        (stats, backend.export_statevector().unwrap())
    })
    .swap_remove(0)
}

#[test]
fn steady_state_overflowing_layers_do_not_relabel() {
    // At 20 qubits the Rx layers fuse into batches that need all 20 qubits
    // local against 19 local positions, so one target stays on the rank bit
    // whatever the map: each batch costs whole slice exchanges, and a relabel
    // would add a half slice on top. How many batches the layers form depends on
    // the fusion stage floor, which the host's last-level cache sets, so the
    // test pins the absence of a half slice rather than a count. Planned and
    // per-gate relabel must agree. (At 16 qubits the first two layers stay
    // single Rx gates and both modes relabel twice per layer instead.)
    let (per_gate, per_gate_state) = steady_state_run(20, WallMode::PerGate);
    let (planned, planned_state) = steady_state_run(20, WallMode::Planned);
    assert!(per_gate.1 > 0, "per-gate relabel: {per_gate:?}");
    assert_eq!(per_gate.1 % (1 << 19), 0, "per-gate relabel: {per_gate:?}");
    assert_eq!(planned, per_gate, "planned relabel");
    let (_, direct_state) = steady_state_run(20, WallMode::Direct);
    let (prefix, fused) = steady_state_circuits(20);
    let mut sv = StatevectorBackend::new(SEED);
    sv.init(20, 0).unwrap();
    sv.apply_instructions(&prefix.instructions).unwrap();
    sv.apply_instructions(&fused.instructions).unwrap();
    let dense = sv.export_statevector().unwrap();
    for (label, state) in [
        ("planned", &planned_state),
        ("per-gate", &per_gate_state),
        ("direct", &direct_state),
    ] {
        assert_eq!(state.len(), dense.len(), "{label}");
        for (i, (a, b)) in state.iter().zip(&dense).enumerate() {
            assert!((a - b).norm() < 1e-12, "{label}: amplitude {i}: {a} vs {b}");
        }
    }
}

#[test]
fn cyclic_wall_planned_amplitudes_match_direct_and_dense() {
    relax_min_local_qubits();
    let circuit = cyclic_wall(16, 3, 0xDEAD_BEEF);
    let planned = loopback_state_with(&circuit, 4, usize::MAX, true);
    let direct = loopback_state_with(&circuit, 4, usize::MAX, false);
    let mut sv = StatevectorBackend::new(SEED);
    sv.init(16, 0).unwrap();
    sv.apply_instructions(&circuit.instructions).unwrap();
    let dense = sv.export_statevector().unwrap();
    assert_eq!(planned.len(), dense.len());
    assert_eq!(planned, direct, "planned vs direct exchange");
    assert_eq!(planned, dense, "planned vs single-rank statevector");
}

#[test]
fn reports_global_qubit_count_for_single_rank() {
    let ctx = DistributedContext::serial();
    let mut dist = DistributedStatevectorBackend::new(ctx, SEED);
    dist.init(5, 0).unwrap();
    assert_eq!(dist.num_qubits(), 5);
    assert!(dist.supports_fused_gates());
}
