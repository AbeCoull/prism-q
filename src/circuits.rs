//! Benchmark and test circuit builders. Randomized builders use `ChaCha8Rng`, so
//! output is fixed per seed.

use num_complex::Complex64;
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::circuit::{Circuit, ClassicalCondition, Instruction, smallvec};
use crate::gates::Gate;
use crate::graphs::Graph;
use crate::pauli::{PauliAxis, PauliTerm};

/// Build an n-qubit QFT circuit.
///
/// Emits one `Gate::QftBlock` over `0..n`. CPU statevector runs the native
/// FFT path; other backends expand the block before execution.
///
/// # Panics
/// Panics if `n == 0` or `n > 255`.
pub fn qft_circuit(n: usize) -> Circuit {
    assert!(n >= 1, "qft_circuit needs at least 1 qubit");
    assert!(n <= u8::MAX as usize, "QFT block size must fit in u8");
    let mut c = Circuit::new(n, 0);
    let targets: Vec<usize> = (0..n).collect();
    c.add_gate(
        Gate::QftBlock {
            start: 0,
            num: n as u8,
            inverse: false,
            swaps: true,
            big_endian: false,
        },
        &targets,
    );
    c
}

/// Build a random circuit with `n` qubits, `depth` layers of 1q + brick-layer CX.
///
/// The interaction graph is connected at `depth >= 2`: the first two layers lay
/// down both halves of the brick pattern unconditionally, and later layers keep
/// each bond at random. Without that guarantee a dropped bond can split the
/// register into independent blocks, which routes the circuit to the decomposed
/// path instead of the backend a caller selected.
pub fn random_circuit(n: usize, depth: usize, seed: u64) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut c = Circuit::new(n, 0);
    let singles = [Gate::H, Gate::X, Gate::Y, Gate::Z, Gate::S, Gate::T];
    for layer in 0..depth {
        for q in 0..n {
            c.add_gate(singles[rng.random_range(0..singles.len())].clone(), &[q]);
        }
        let offset = layer % 2;
        for q in (offset..n.saturating_sub(1)).step_by(2) {
            let keep = rng.random_bool(0.5);
            if layer < 2 || keep {
                c.add_gate(Gate::Cx, &[q, q + 1]);
            }
        }
    }
    c
}

/// Build a hardware-efficient ansatz: `layers` of random Ry/Rz + linear CX.
pub fn hardware_efficient_ansatz(n: usize, layers: usize, seed: u64) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut c = Circuit::new(n, 0);
    for _ in 0..layers {
        for q in 0..n {
            c.add_gate(Gate::Ry(rng.random::<f64>() * std::f64::consts::TAU), &[q]);
            c.add_gate(Gate::Rz(rng.random::<f64>() * std::f64::consts::TAU), &[q]);
        }
        for q in 0..n.saturating_sub(1) {
            c.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    c
}

/// Build a Clifford-dominated circuit: random {H, S, X, Y, Z} + brick-layer CX.
pub fn clifford_heavy_circuit(n: usize, depth: usize, seed: u64) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut c = Circuit::new(n, 0);
    let cliffords = [Gate::H, Gate::S, Gate::X, Gate::Y, Gate::Z];
    for layer in 0..depth {
        for q in 0..n {
            c.add_gate(
                cliffords[rng.random_range(0..cliffords.len())].clone(),
                &[q],
            );
        }
        let offset = layer % 2;
        for q in (offset..n.saturating_sub(1)).step_by(2) {
            c.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    c
}

/// Build a Clifford circuit with random long-range CX pairings each layer,
/// unlike the brick-layer nearest-neighbor pattern in [`clifford_heavy_circuit`].
pub fn clifford_random_pairs(n: usize, depth: usize, seed: u64) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut c = Circuit::new(n, 0);
    let cliffords = [Gate::H, Gate::S, Gate::X, Gate::Y, Gate::Z];
    for _ in 0..depth {
        for q in 0..n {
            c.add_gate(
                cliffords[rng.random_range(0..cliffords.len())].clone(),
                &[q],
            );
        }
        let num_pairs = n / 2;
        let mut available: Vec<usize> = (0..n).collect();
        for _ in 0..num_pairs {
            if available.len() < 2 {
                break;
            }
            let i = rng.random_range(0..available.len());
            let q0 = available.swap_remove(i);
            let j = rng.random_range(0..available.len());
            let q1 = available.swap_remove(j);
            c.add_gate(Gate::Cx, &[q0, q1]);
        }
    }
    c
}

/// N independent Bell pairs: qubits (0,1), (2,3), ..., (2N-2, 2N-1).
pub fn independent_bell_pairs(n_pairs: usize) -> Circuit {
    let n = n_pairs * 2;
    let mut c = Circuit::new(n, 0);
    for i in 0..n_pairs {
        c.add_gate(Gate::H, &[2 * i]);
        c.add_gate(Gate::Cx, &[2 * i, 2 * i + 1]);
    }
    c
}

/// One connected block spanning `n - 2` qubits plus one independent pair.
///
/// Sized so the decomposition heuristic declines: it needs the largest
/// component to be at least three qubits smaller than the register, which
/// `n - 2` fails. The circuit is therefore partially independent but runs whole
/// on one backend, which is the shape that reaches the factored backend's
/// multi-block probability terminal.
pub fn partially_independent_circuit(n: usize, depth: usize, seed: u64) -> Circuit {
    assert!(
        n >= 4,
        "partially_independent_circuit needs at least 4 qubits"
    );
    let big = n - 2;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut c = Circuit::new(n, 0);
    let singles = [Gate::H, Gate::X, Gate::Y, Gate::Z, Gate::S, Gate::T];

    for layer in 0..depth {
        for q in 0..big {
            c.add_gate(singles[rng.random_range(0..singles.len())].clone(), &[q]);
        }
        for q in (layer % 2..big - 1).step_by(2) {
            c.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    // The chain runs unconditionally so the large block is one component at
    // every seed; group count must not be a seed property.
    for q in 0..big - 1 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }

    for layer in 0..depth {
        c.add_gate(singles[rng.random_range(0..singles.len())].clone(), &[big]);
        c.add_gate(
            singles[rng.random_range(0..singles.len())].clone(),
            &[big + 1],
        );
        if layer == 0 {
            c.add_gate(Gate::Cx, &[big, big + 1]);
        }
    }
    c
}

/// A chain over `n - 2` qubits that a mid-circuit collapse halves, then `layers`
/// of rotations and brick CX on the surviving half, plus one independent pair.
///
/// The chain entangles every qubit once; the odd ones are then measured (even
/// collapse index) or reset (odd), so only the even qubits carry state into the
/// layers. The pair keeps the largest component at `n - 2`, which the
/// decomposition heuristic declines, so the circuit runs whole on one backend.
///
/// # Panics
/// Panics if `n < 8`.
pub fn measure_split_circuit(n: usize, layers: usize, seed: u64) -> Circuit {
    assert!(n >= 8, "measure_split_circuit needs at least 8 qubits");
    let big = n - 2;
    let collapsed: Vec<usize> = (1..big).step_by(2).collect();
    let kept: Vec<usize> = (0..big).step_by(2).collect();
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut c = Circuit::new(n, collapsed.len().div_ceil(2));

    for q in 0..big {
        c.add_gate(Gate::Ry(rng.random::<f64>() * std::f64::consts::TAU), &[q]);
    }
    for q in 0..big - 1 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    for q in 0..big {
        c.add_gate(Gate::Rz(rng.random::<f64>() * std::f64::consts::TAU), &[q]);
    }
    for (index, &q) in collapsed.iter().enumerate() {
        if index % 2 == 0 {
            c.add_measure(q, index / 2);
        } else {
            c.add_reset(q);
        }
    }

    for layer in 0..layers {
        for &q in &kept {
            c.add_gate(Gate::Ry(rng.random::<f64>() * std::f64::consts::TAU), &[q]);
            c.add_gate(Gate::Rz(rng.random::<f64>() * std::f64::consts::TAU), &[q]);
        }
        for pair in kept[layer % 2..].as_chunks::<2>().0 {
            c.add_gate(Gate::Cx, &[pair[0], pair[1]]);
        }
    }

    c.add_gate(
        Gate::Ry(rng.random::<f64>() * std::f64::consts::TAU),
        &[big],
    );
    c.add_gate(Gate::Cx, &[big, big + 1]);
    c
}

/// `num_blocks` random brick-layer blocks of `block_size` qubits, with no gate between
/// blocks.
pub fn independent_random_blocks(
    num_blocks: usize,
    block_size: usize,
    depth: usize,
    seed: u64,
) -> Circuit {
    let n = num_blocks * block_size;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut c = Circuit::new(n, 0);
    let singles = [Gate::H, Gate::X, Gate::Y, Gate::Z, Gate::S, Gate::T];

    for block in 0..num_blocks {
        let base = block * block_size;
        for layer in 0..depth {
            for q in 0..block_size {
                c.add_gate(
                    singles[rng.random_range(0..singles.len())].clone(),
                    &[base + q],
                );
            }
            if block_size >= 2 {
                let offset = layer % 2;
                for q in (offset..block_size - 1).step_by(2) {
                    if rng.random_bool(0.5) {
                        c.add_gate(Gate::Cx, &[base + q, base + q + 1]);
                    }
                }
            }
        }
    }
    c
}

/// Build a GHZ state preparation circuit: H on qubit 0, then CX chain.
///
/// # Panics
/// Panics if `n == 0`.
pub fn ghz_circuit(n: usize) -> Circuit {
    assert!(n >= 1, "ghz_circuit needs at least 1 qubit");
    let mut c = Circuit::new(n, 0);
    c.add_gate(Gate::H, &[0]);
    for q in 0..n - 1 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    c
}

/// Build a QAOA-style circuit: `layers` of nearest-neighbor `Rzz` plus an `Rx` mixer,
/// with seeded random angles.
pub fn qaoa_circuit(n: usize, layers: usize, seed: u64) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut c = Circuit::new(n, 0);
    for _ in 0..layers {
        for q in 0..n.saturating_sub(1) {
            let gamma: f64 = rng.random::<f64>() * std::f64::consts::TAU;
            c.add_gate(Gate::Rzz(gamma), &[q, q + 1]);
        }
        for q in 0..n {
            let beta: f64 = rng.random::<f64>() * std::f64::consts::TAU;
            c.add_gate(Gate::Rx(beta), &[q]);
        }
    }
    c
}

/// Build the MaxCut QAOA state of `graph`: `H` on every qubit, then for each layer
/// `Rzz(-gamma w)` on every edge of weight `w` and `Rx(2 beta)` on every qubit.
///
/// Equals `exp(-i beta sum X) exp(-i gamma C)` per layer up to a global phase, with
/// `C = sum w (1 - Z Z) / 2` the weight of the cut.
///
/// # Panics
/// Panics if `beta` and `gamma` differ in length.
pub fn maxcut_qaoa_circuit(graph: &Graph, beta: &[f64], gamma: &[f64]) -> Circuit {
    assert_eq!(beta.len(), gamma.len(), "one beta and one gamma per layer");
    let n = graph.num_vertices();
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::H, &[q]);
    }
    for (&beta, &gamma) in beta.iter().zip(gamma) {
        for (e, &(u, v)) in graph.edges().iter().enumerate() {
            let weight = graph.weights().map_or(1.0, |w| w[e]);
            c.add_gate(Gate::Rzz(-gamma * weight), &[u as usize, v as usize]);
        }
        for q in 0..n {
            c.add_gate(Gate::Rx(2.0 * beta), &[q]);
        }
    }
    c
}

/// Alternate local rotations with controlled Rx/Ry gates on offset ring matchings.
///
/// # Panics
/// Panics if `n < 2`.
pub fn controlled_rotation_circuit(n: usize, layers: usize, seed: u64) -> Circuit {
    assert!(n >= 2);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut c = Circuit::new(n, 0);
    for layer in 0..layers {
        for q in 0..n {
            c.add_gate(Gate::Ry(rng.random::<f64>() * std::f64::consts::TAU), &[q]);
            c.add_gate(Gate::Rz(rng.random::<f64>() * std::f64::consts::TAU), &[q]);
        }
        for pair in 0..n / 2 {
            let control = (2 * pair + layer % 2) % n;
            let target = (control + 1) % n;
            let angle = rng.random::<f64>() * std::f64::consts::TAU;
            let rotation = if (pair + layer) % 2 == 0 {
                Gate::Rx(angle)
            } else {
                Gate::Ry(angle)
            };
            c.add_gate(Gate::cu(rotation.matrix_2x2()), &[control, target]);
        }
    }
    c
}

/// Disjoint `k`-qubit blocks under `Rx` layers, with an `Rzz` ring inside each
/// block and no gate between blocks.
///
/// The diagonal batch passes collect every ring into one gate whose target list
/// is the whole register, so a backend that merges that list holds one block of
/// `n` qubits where the circuit only ever needs `n / k` blocks of `k`.
///
/// At `k = 2` the split state is four-amplitude blocks, too small to time; pass a
/// larger `k` to price the difference.
///
/// # Panics
/// Panics unless `k` is at least 2 and divides `n`, and `n / k` is at least 2.
pub fn disjoint_block_layers_circuit(n: usize, k: usize, layers: usize, seed: u64) -> Circuit {
    assert!(
        k >= 2 && n.is_multiple_of(k) && n / k >= 2,
        "disjoint_block_layers_circuit needs at least two blocks of at least two qubits"
    );
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut c = Circuit::new(n, 0);
    for _ in 0..layers {
        for q in 0..n {
            c.add_gate(Gate::Rx(rng.random::<f64>() * std::f64::consts::TAU), &[q]);
        }
        for block in 0..n / k {
            let base = block * k;
            for i in 0..k {
                let theta = rng.random::<f64>() * std::f64::consts::TAU;
                c.add_gate(Gate::Rzz(theta), &[base + i, base + (i + 1) % k]);
            }
        }
    }
    c
}

/// Build a mixed diagonal-phase circuit: one H layer, then `layers` of random
/// 1q diagonals (Rz, T, P) plus long-range CZ/CPhase/Rzz pairs at a per-layer
/// stride. The long-range strides keep the pairs out of the same-pair 2q fusion
/// blocks, so the runs collapse into `DiagonalBatch` instructions at 16 qubits
/// and above.
///
/// Pairs wrap modulo `n`, which keeps the interaction graph connected at
/// `layers >= 2` so the decomposed route cannot claim the circuit.
///
/// # Panics
/// Panics if `n < 2`.
pub fn diagonal_mixed_circuit(n: usize, layers: usize, seed: u64) -> Circuit {
    assert!(n >= 2, "diagonal_mixed_circuit needs at least 2 qubits");
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::H, &[q]);
    }
    for layer in 0..layers {
        for q in 0..n {
            let theta = rng.random::<f64>() * std::f64::consts::TAU;
            match rng.random_range(0..3) {
                0 => c.add_gate(Gate::Rz(theta), &[q]),
                1 => c.add_gate(Gate::T, &[q]),
                _ => c.add_gate(Gate::P(theta), &[q]),
            }
        }
        let stride = 1 + layer % (n / 2);
        for q in 0..n / 2 {
            let q0 = 2 * q;
            let q1 = (q0 + stride) % n;
            let theta = rng.random::<f64>() * std::f64::consts::TAU;
            match rng.random_range(0..3) {
                0 => c.add_gate(Gate::Cz, &[q0, q1]),
                1 => c.add_gate(Gate::cphase(theta), &[q0, q1]),
                _ => c.add_gate(Gate::Rzz(theta), &[q0, q1]),
            }
        }
    }
    c
}

/// Build `depth` layers of random Rx/Ry/Rz on every qubit, with no entangling gate.
pub fn single_qubit_rotation_circuit(n: usize, depth: usize, seed: u64) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut c = Circuit::new(n, 0);
    for _ in 0..depth {
        for q in 0..n {
            let choice: usize = rng.random_range(0..3);
            let angle: f64 = rng.random::<f64>() * std::f64::consts::TAU;
            match choice {
                0 => c.add_gate(Gate::Rx(angle), &[q]),
                1 => c.add_gate(Gate::Ry(angle), &[q]),
                _ => c.add_gate(Gate::Rz(angle), &[q]),
            }
        }
    }
    c
}

/// Build `depth` layers of random Clifford 1q gates plus brick-layer CX, with each 1q
/// gate replaced by T or Tdg with probability `t_fraction`.
pub fn clifford_t_circuit(n: usize, depth: usize, t_fraction: f64, seed: u64) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut c = Circuit::new(n, 0);
    let cliffords = [Gate::H, Gate::S, Gate::X, Gate::Y, Gate::Z];
    for layer in 0..depth {
        for q in 0..n {
            if rng.random::<f64>() < t_fraction {
                if rng.random_bool(0.5) {
                    c.add_gate(Gate::T, &[q]);
                } else {
                    c.add_gate(Gate::Tdg, &[q]);
                }
            } else {
                c.add_gate(
                    cliffords[rng.random_range(0..cliffords.len())].clone(),
                    &[q],
                );
            }
        }
        let offset = layer % 2;
        for q in (offset..n.saturating_sub(1)).step_by(2) {
            c.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    c
}

/// Build a W-state preparation circuit.
///
/// Produces the n-qubit W state: (|100...0⟩ + |010...0⟩ + ... + |000...1⟩) / √n.
/// A cascade of controlled rotations, each lowered to two `Ry` and two `Cx`,
/// hands the excitation from qubit `i` to `i + 1` with the weight that leaves
/// `1/n` behind.
///
/// # Panics
/// Panics if `n == 0`.
pub fn w_state_circuit(n: usize) -> Circuit {
    assert!(n >= 1, "w_state_circuit needs at least 1 qubit");
    let mut c = Circuit::new(n, 0);
    c.add_gate(Gate::X, &[0]);
    for i in 0..n - 1 {
        let remaining = (n - i) as f64;
        let theta = 2.0 * (1.0 / remaining).sqrt().acos();
        c.add_gate(Gate::Ry(theta / 2.0), &[i + 1]);
        c.add_gate(Gate::Cx, &[i, i + 1]);
        c.add_gate(Gate::Ry(-theta / 2.0), &[i + 1]);
        c.add_gate(Gate::Cx, &[i, i + 1]);
        c.add_gate(Gate::Cx, &[i + 1, i]);
    }
    c
}

/// Build a quantum volume-style circuit.
///
/// `depth` layers, each applying a random permutation of qubit pairs followed
/// by random SU(4) gates (decomposed into CX + single-qubit rotations).
pub fn quantum_volume_circuit(n: usize, depth: usize, seed: u64) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut c = Circuit::new(n, 0);
    let n_pairs = n / 2;
    for _ in 0..depth {
        let mut perm: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = rng.random_range(0..=i);
            perm.swap(i, j);
        }
        for p in 0..n_pairs {
            let q0 = perm[2 * p];
            let q1 = perm[2 * p + 1];
            let a0: f64 = rng.random::<f64>() * std::f64::consts::TAU;
            let a1: f64 = rng.random::<f64>() * std::f64::consts::TAU;
            let a2: f64 = rng.random::<f64>() * std::f64::consts::TAU;
            c.add_gate(Gate::Ry(a0), &[q0]);
            c.add_gate(Gate::Rz(a1), &[q0]);
            c.add_gate(Gate::Ry(a2), &[q1]);
            c.add_gate(Gate::Cx, &[q0, q1]);
            let b0: f64 = rng.random::<f64>() * std::f64::consts::TAU;
            let b1: f64 = rng.random::<f64>() * std::f64::consts::TAU;
            let b2: f64 = rng.random::<f64>() * std::f64::consts::TAU;
            c.add_gate(Gate::Ry(b0), &[q0]);
            c.add_gate(Gate::Rz(b1), &[q1]);
            c.add_gate(Gate::Cx, &[q0, q1]);
            c.add_gate(Gate::Ry(b2), &[q0]);
        }
    }
    c
}

/// `num_blocks` Clifford brick-layer blocks of `block_size` qubits, with no gate
/// between blocks.
pub fn local_clifford_blocks(
    num_blocks: usize,
    block_size: usize,
    depth: usize,
    seed: u64,
) -> Circuit {
    let n = num_blocks * block_size;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut c = Circuit::new(n, 0);
    let cliffords = [Gate::H, Gate::S, Gate::X, Gate::Y, Gate::Z];

    for block in 0..num_blocks {
        let base = block * block_size;
        for layer in 0..depth {
            for q in 0..block_size {
                c.add_gate(
                    cliffords[rng.random_range(0..cliffords.len())].clone(),
                    &[base + q],
                );
            }
            if block_size >= 2 {
                let offset = layer % 2;
                for q in (offset..block_size - 1).step_by(2) {
                    c.add_gate(Gate::Cx, &[base + q, base + q + 1]);
                }
            }
        }
    }
    c
}

/// `num_blocks` blocks of `block_size` qubits with no gate between blocks: `depth`
/// Clifford brick layers on every block first, then per block a rotation layer, a
/// mid-circuit measurement of its first qubit that conditions an X on its second
/// and resets the first, a second rotation layer, and every qubit measured.
///
/// All Clifford layers precede the first rotation, so the whole circuit and each
/// block open on a Clifford prefix, and the measurement makes every shot replay
/// the rest.
///
/// # Panics
/// Panics if `block_size < 2`.
pub fn clifford_prefix_measured_blocks(
    num_blocks: usize,
    block_size: usize,
    depth: usize,
    seed: u64,
) -> Circuit {
    assert!(
        block_size >= 2,
        "clifford_prefix_measured_blocks needs at least 2 qubits per block"
    );
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut c = Circuit::new(num_blocks * block_size, num_blocks * (block_size + 1));
    let cliffords = [Gate::H, Gate::S, Gate::X, Gate::Y, Gate::Z];

    for block in 0..num_blocks {
        let base = block * block_size;
        for layer in 0..depth {
            for q in 0..block_size {
                c.add_gate(
                    cliffords[rng.random_range(0..cliffords.len())].clone(),
                    &[base + q],
                );
            }
            for q in (layer % 2..block_size - 1).step_by(2) {
                c.add_gate(Gate::Cx, &[base + q, base + q + 1]);
            }
        }
    }

    let mut rotations = |c: &mut Circuit, base: usize| {
        for q in base..base + block_size {
            c.add_gate(Gate::Ry(rng.random::<f64>() * std::f64::consts::TAU), &[q]);
            c.add_gate(Gate::Rz(rng.random::<f64>() * std::f64::consts::TAU), &[q]);
        }
        for q in base..base + block_size - 1 {
            c.add_gate(Gate::Cx, &[q, q + 1]);
        }
    };
    for block in 0..num_blocks {
        let base = block * block_size;
        let mid = block * (block_size + 1);
        rotations(&mut c, base);
        c.add_measure(base, mid);
        c.instructions.push(Instruction::Conditional {
            condition: ClassicalCondition::BitIsOne(mid),
            gate: Gate::X,
            targets: smallvec![base + 1],
        });
        c.add_reset(base);
        rotations(&mut c, base);
        for q in 0..block_size {
            c.add_measure(base + q, mid + 1 + q);
        }
    }
    c
}

/// Build `depth` layers of random {H, S, T, X} plus brick-layer CZ.
pub fn cz_chain_circuit(n: usize, depth: usize, seed: u64) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut c = Circuit::new(n, 0);
    let singles = [Gate::H, Gate::S, Gate::T, Gate::X];
    for layer in 0..depth {
        for q in 0..n {
            c.add_gate(singles[rng.random_range(0..singles.len())].clone(), &[q]);
        }
        let offset = layer % 2;
        for q in (offset..n.saturating_sub(1)).step_by(2) {
            c.add_gate(Gate::Cz, &[q, q + 1]);
        }
    }
    c
}

/// Build a non-Clifford brick-wall circuit: `depth` layers of random Ry/Rz on
/// every qubit, each layer closed by CZ on alternating adjacent pairs.
///
/// No layer resets entanglement, so the Schmidt rank across a cut doubles each
/// time a CZ crosses it (once per two layers) until it saturates at
/// `2^min(c, n - c)` for the cut after qubit `c - 1`. The `mps/brickwork_d24`
/// bench rows rely on that growth to reach their bond caps;
/// `tests/integration/bench_fixture_routing.rs` pins it through the instruction stream.
pub fn brickwork_circuit(n: usize, depth: usize, seed: u64) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut c = Circuit::new(n, 0);
    for layer in 0..depth {
        for q in 0..n {
            c.add_gate(Gate::Ry(rng.random::<f64>() * std::f64::consts::TAU), &[q]);
            c.add_gate(Gate::Rz(rng.random::<f64>() * std::f64::consts::TAU), &[q]);
        }
        let offset = layer % 2;
        for q in (offset..n.saturating_sub(1)).step_by(2) {
            c.add_gate(Gate::Cz, &[q, q + 1]);
        }
    }
    c
}

/// Build a brick-wall circuit whose entangling layer is a fresh random
/// perfect matching: `depth` layers of random Ry/Rz on every qubit, then CZ
/// on each pair of a seeded shuffle of the register.
///
/// Pair distances average about `n / 3` and change every layer, so SWAP routing
/// cannot park pairs adjacent and entanglement grows across every cut. At odd `n`
/// one qubit sits out each layer.
/// `tests/integration/bench_fixture_routing.rs` pins both properties.
pub fn matched_brickwork_circuit(n: usize, depth: usize, seed: u64) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut c = Circuit::new(n, 0);
    for _ in 0..depth {
        for q in 0..n {
            c.add_gate(Gate::Ry(rng.random::<f64>() * std::f64::consts::TAU), &[q]);
            c.add_gate(Gate::Rz(rng.random::<f64>() * std::f64::consts::TAU), &[q]);
        }
        let mut order: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = rng.random_range(0..=i);
            order.swap(i, j);
        }
        for pair in order.as_chunks::<2>().0 {
            c.add_gate(Gate::Cz, &[pair[0], pair[1]]);
        }
    }
    c
}

/// Build a sparse-regime workload: H on the low `k` qubits, then `depth`
/// layers of seeded diagonal phases (Rz, P, T, Rzz) and basis permutations
/// (X, brick-layer Cx, Swap) over the whole register.
///
/// The prefix puts the amplitude map at exactly `2^k` entries and no later
/// gate can grow or drain it: diagonals scale amplitudes in place and
/// permutations remap keys one to one, so the entry count is pinned for the
/// whole walk while the keys spread over all `n` bits. The brick Cx layers
/// keep the interaction graph connected at `depth >= 2`, which keeps the
/// decomposed route from claiming the register.
/// `tests/integration/bench_fixture_routing.rs` pins both properties.
///
/// # Panics
/// Panics if `k > n` or `n < 2`.
pub fn sparse_walk_circuit(n: usize, k: usize, depth: usize, seed: u64) -> Circuit {
    assert!(
        k <= n && n >= 2,
        "sparse_walk_circuit needs k <= n and n >= 2"
    );
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut c = Circuit::new(n, 0);
    for q in 0..k {
        c.add_gate(Gate::H, &[q]);
    }
    for layer in 0..depth {
        for q in 0..n {
            let theta = rng.random::<f64>() * std::f64::consts::TAU;
            match rng.random_range(0..4) {
                0 => c.add_gate(Gate::Rz(theta), &[q]),
                1 => c.add_gate(Gate::P(theta), &[q]),
                2 => c.add_gate(Gate::T, &[q]),
                _ => c.add_gate(Gate::X, &[q]),
            }
        }
        let offset = layer % 2;
        for q in (offset..n - 1).step_by(2) {
            c.add_gate(Gate::Cx, &[q, q + 1]);
        }
        for q in (offset..n - 1).step_by(5) {
            let theta = rng.random::<f64>() * std::f64::consts::TAU;
            c.add_gate(Gate::Rzz(theta), &[q, q + 1]);
        }
        c.add_gate(Gate::Swap, &[layer % (n - 1), layer % (n - 1) + 1]);
    }
    c
}

/// Append an inverse QFT on `n` qubits starting at index `start`.
///
/// Exact inverse of the forward decomposition in `qft_textbook_steps`: reverse
/// the gate order and negate every controlled-phase angle.
pub(crate) fn apply_inverse_qft(c: &mut Circuit, start: usize, n: usize) {
    for i in 0..n / 2 {
        c.add_gate(Gate::Swap, &[start + i, start + n - 1 - i]);
    }
    for q in 0..n {
        for k in (0..q).rev() {
            let theta = i32::try_from(q - k + 1)
                .map_or(0.0, |exp| std::f64::consts::TAU * 0.5f64.powi(exp));
            c.add_gate(Gate::cphase(-theta), &[start + k, start + q]);
        }
        c.add_gate(Gate::H, &[start + q]);
    }
}

/// Build a quantum phase estimation circuit.
///
/// `n` is the total qubit count (n-1 counting qubits + 1 target qubit).
///
/// # Panics
/// Panics if `n < 2` (need at least 1 counting qubit + 1 target qubit).
pub fn phase_estimation_circuit(n: usize) -> Circuit {
    assert!(n >= 2, "phase_estimation_circuit needs at least 2 qubits");
    let n_counting = n - 1;
    let target = n_counting;
    let mut c = Circuit::new(n, 0);
    c.add_gate(Gate::X, &[target]);
    for i in 0..n_counting {
        c.add_gate(Gate::H, &[i]);
    }
    for k in 0..n_counting {
        let theta = if k < 3 {
            std::f64::consts::FRAC_PI_4 * (1u64 << k) as f64
        } else {
            0.0
        };
        c.add_gate(Gate::cphase(theta), &[k, target]);
    }
    apply_inverse_qft(&mut c, 0, n_counting);
    c
}

/// Jordan-Wigner Pauli strings of a seeded random number-conserving two-body
/// fermionic operator on `n` modes, truncated to the `max_terms` largest
/// coefficients.
///
/// One-body terms cover every `p <= q` pair; two-body terms draw `3 * n^2`
/// quadruples `a_dag_p a_dag_q a_r a_s + h.c.` with `p < q`, `r < s`. Ladder
/// operators expand through explicit Pauli-string products, so the output is
/// the exact transform of the sampled operator and Hermitian by construction.
/// Sorted by descending coefficient magnitude; deterministic for a given seed.
pub fn jordan_wigner_hamiltonian(
    n: usize,
    max_terms: usize,
    seed: u64,
) -> Vec<(f64, Vec<PauliTerm>)> {
    if n == 0 || max_terms == 0 {
        return Vec::new();
    }

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut accumulated: std::collections::HashMap<Vec<PauliTerm>, Complex64> =
        std::collections::HashMap::new();

    let mut absorb = |strings: Vec<PauliString>, weight: f64| {
        for string in strings {
            let mut factors: Vec<PauliTerm> = string
                .axes
                .iter()
                .enumerate()
                .filter_map(|(qubit, axis)| axis.map(|axis| PauliTerm::new(qubit, axis)))
                .collect();
            factors.sort_unstable_by_key(|term| term.qubit);
            *accumulated
                .entry(factors)
                .or_insert(Complex64::new(0.0, 0.0)) += string.phase * weight;
        }
    };

    for p in 0..n {
        for q in p..n {
            let t = rng.random::<f64>() * 2.0 - 1.0;
            let hop = ladder_product(n, &[(p, true), (q, false)]);
            if p == q {
                absorb(hop, t);
            } else {
                absorb(hop, t);
                absorb(ladder_product(n, &[(q, true), (p, false)]), t);
            }
        }
    }

    if n >= 2 {
        for _ in 0..3 * n * n {
            let mut pair = || loop {
                let a = rng.random_range(0..n);
                let b = rng.random_range(0..n);
                if a != b {
                    return (a.min(b), a.max(b));
                }
            };
            let (p, q) = pair();
            let (r, s) = pair();
            let v = rng.random::<f64>() * 2.0 - 1.0;
            absorb(
                ladder_product(n, &[(p, true), (q, true), (r, false), (s, false)]),
                v,
            );
            absorb(
                ladder_product(n, &[(s, true), (r, true), (q, false), (p, false)]),
                v,
            );
        }
    }

    let mut terms: Vec<(f64, Vec<PauliTerm>)> = accumulated
        .into_iter()
        .filter(|(_, coefficient)| coefficient.re.abs() > 1e-12)
        .map(|(factors, coefficient)| {
            debug_assert!(coefficient.im.abs() < 1e-9);
            (coefficient.re, factors)
        })
        .collect();
    terms.sort_by(|a, b| b.0.abs().total_cmp(&a.0.abs()).then_with(|| a.1.cmp(&b.1)));
    terms.truncate(max_terms);
    terms
}

/// One Pauli string of a fermionic-operator expansion: a complex phase and an
/// optional axis per mode.
struct PauliString {
    phase: Complex64,
    axes: Vec<Option<PauliAxis>>,
}

/// `a * b` for single-qubit Paulis: the phase and the resulting axis, `None`
/// for identity.
fn pauli_axis_mul(a: PauliAxis, b: PauliAxis) -> (Complex64, Option<PauliAxis>) {
    use PauliAxis::{X, Y, Z};
    let i = Complex64::new(0.0, 1.0);
    match (a, b) {
        (X, X) | (Y, Y) | (Z, Z) => (Complex64::new(1.0, 0.0), None),
        (X, Y) => (i, Some(Z)),
        (Y, X) => (-i, Some(Z)),
        (Y, Z) => (i, Some(X)),
        (Z, Y) => (-i, Some(X)),
        (Z, X) => (i, Some(Y)),
        (X, Z) => (-i, Some(Y)),
    }
}

fn pauli_string_mul(a: &PauliString, b: &PauliString) -> PauliString {
    let mut phase = a.phase * b.phase;
    let axes = a
        .axes
        .iter()
        .zip(&b.axes)
        .map(|(&left, &right)| match (left, right) {
            (None, axis) | (axis, None) => axis,
            (Some(left), Some(right)) => {
                let (factor, axis) = pauli_axis_mul(left, right);
                phase *= factor;
                axis
            }
        })
        .collect();
    PauliString { phase, axes }
}

/// Product of Jordan-Wigner ladder operators, `(mode, is_creation)` in
/// operator order, expanded as a sum of Pauli strings.
///
/// `a_p = Z_0..Z_{p-1} (X_p + i Y_p) / 2`, with `-i` for the creation
/// operator.
fn ladder_product(n: usize, ops: &[(usize, bool)]) -> Vec<PauliString> {
    let mut product = vec![PauliString {
        phase: Complex64::new(1.0, 0.0),
        axes: vec![None; n],
    }];
    for &(mode, is_creation) in ops {
        let mut x_axes = vec![None; n];
        for chain in x_axes.iter_mut().take(mode) {
            *chain = Some(PauliAxis::Z);
        }
        let mut y_axes = x_axes.clone();
        x_axes[mode] = Some(PauliAxis::X);
        y_axes[mode] = Some(PauliAxis::Y);
        let y_phase = Complex64::new(0.0, if is_creation { -0.5 } else { 0.5 });
        let factor = [
            PauliString {
                phase: Complex64::new(0.5, 0.0),
                axes: x_axes,
            },
            PauliString {
                phase: y_phase,
                axes: y_axes,
            },
        ];
        product = product
            .iter()
            .flat_map(|left| factor.iter().map(|right| pauli_string_mul(left, right)))
            .collect();
    }
    product
}

/// Compact Bruhat canonical specification of a Haar-uniform n-qubit Clifford
/// unitary `U = P * F_1(Gamma_1, Delta_1) * S(pi) * H(h) * F_2(Gamma_2, Delta_2)`.
#[derive(Debug, Clone)]
pub(crate) struct CliffordSpec {
    pub(crate) n: usize,
    pub(crate) h: Vec<bool>,
    pub(crate) perm: Vec<usize>,
    pub(crate) gamma1: Vec<bool>,
    pub(crate) gamma2: Vec<bool>,
    pub(crate) delta1: Vec<bool>,
    pub(crate) delta2: Vec<bool>,
    pub(crate) pauli_x: Vec<u64>,
    pub(crate) pauli_z: Vec<u64>,
}

/// Draw `g in 0..upper` with `Pr(g) = 2^{upper - 1 - g} / (2^upper - 1)` using
/// exact leading-zero rejection on uniform random bits.
fn sample_truncated_geometric(upper: usize, rng: &mut impl RngExt) -> usize {
    debug_assert!(upper >= 1);
    loop {
        let mut g = 0usize;
        while g < upper {
            let bits: u64 = rng.random();
            if bits == 0 {
                g += 64;
            } else {
                g += bits.leading_zeros() as usize;
                break;
            }
        }
        if g < upper {
            return g;
        }
    }
}

/// Decompose permutation `perm` (`j -> perm[j]`) into `(a, b)` swaps.
pub(crate) fn permutation_swaps(perm: &[usize]) -> Vec<(usize, usize)> {
    let n = perm.len();
    let mut cur: Vec<usize> = (0..n).collect();
    let mut pos_of: Vec<usize> = (0..n).collect();
    let mut swaps = Vec::new();
    let mut target_at = vec![0usize; n];
    for (j, &dst) in perm.iter().enumerate() {
        target_at[dst] = j;
    }
    for dst in 0..n {
        let want = target_at[dst];
        let src = pos_of[want];
        if src != dst {
            swaps.push((src, dst));
            let displaced = cur[dst];
            cur.swap(src, dst);
            pos_of[want] = dst;
            pos_of[displaced] = src;
        }
    }
    swaps
}

impl CliffordSpec {
    /// Sample an exact Haar-uniform `n`-qubit Clifford unitary in `O(n^2)` time.
    pub(crate) fn sample(n: usize, rng: &mut impl RngExt) -> Self {
        let nw = n.div_ceil(64);
        if n == 0 {
            return Self {
                n: 0,
                h: Vec::new(),
                perm: Vec::new(),
                gamma1: Vec::new(),
                gamma2: Vec::new(),
                delta1: Vec::new(),
                delta2: Vec::new(),
                pauli_x: Vec::new(),
                pauli_z: Vec::new(),
            };
        }

        let mut h = vec![false; n];
        let mut perm = vec![0usize; n];
        let mut available: Vec<usize> = (0..n).collect();
        for j in 0..n {
            let m = n - j;
            let g = sample_truncated_geometric(2 * m, rng);
            let k = if g < m {
                h[j] = true;
                g
            } else {
                h[j] = false;
                2 * m - 1 - g
            };
            perm[j] = available.remove(k);
        }

        let mut gamma1 = vec![false; n * n];
        let mut gamma2 = vec![false; n * n];
        let mut delta1 = vec![false; n * n];
        let mut delta2 = vec![false; n * n];

        for i in 0..n {
            gamma1[i * n + i] = rng.random();
            if h[i] {
                gamma2[i * n + i] = rng.random();
            }
            for j in 0..i {
                gamma1[i * n + j] = rng.random();
                delta1[i * n + j] = rng.random();

                let inv = perm[i] < perm[j];
                let delta2_free = match (h[i], h[j]) {
                    (false, false) => inv,
                    (true, true) => !inv,
                    (true, false) => false,
                    (false, true) => true,
                };
                let gamma2_free = match (h[i], h[j]) {
                    (false, false) => false,
                    (true, true) => true,
                    (true, false) => inv,
                    (false, true) => !inv,
                };
                if delta2_free {
                    delta2[i * n + j] = rng.random();
                }
                if gamma2_free {
                    gamma2[i * n + j] = rng.random();
                }
            }
        }

        let mut pauli_x = vec![0u64; nw];
        let mut pauli_z = vec![0u64; nw];
        let tail_bits = n & 63;
        let tail_mask = if tail_bits == 0 {
            u64::MAX
        } else {
            (1u64 << tail_bits) - 1
        };
        for w in 0..nw {
            pauli_x[w] = rng.random();
            pauli_z[w] = rng.random();
        }
        if nw > 0 {
            pauli_x[nw - 1] &= tail_mask;
            pauli_z[nw - 1] &= tail_mask;
        }

        Self {
            n,
            h,
            perm,
            gamma1,
            gamma2,
            delta1,
            delta2,
            pauli_x,
            pauli_z,
        }
    }

    /// Append a Hadamard-free layer `F(gamma, delta) = U_gamma * U_delta` into `insts`.
    pub(crate) fn push_f_layer(
        n: usize,
        gamma: &[bool],
        delta: &[bool],
        insts: &mut Vec<Instruction>,
    ) {
        for j in (0..n).rev() {
            for i in (j + 1)..n {
                if delta[i * n + j] {
                    insts.push(Instruction::Gate {
                        gate: Gate::Cx,
                        targets: smallvec![j, i],
                    });
                }
            }
        }
        for i in 0..n {
            if gamma[i * n + i] {
                insts.push(Instruction::Gate {
                    gate: Gate::S,
                    targets: smallvec![i],
                });
            }
            for j in 0..i {
                if gamma[i * n + j] {
                    insts.push(Instruction::Gate {
                        gate: Gate::Cz,
                        targets: smallvec![j, i],
                    });
                }
            }
        }
    }

    /// Append `F(gamma, delta)^dagger = U_delta^dagger * U_gamma^dagger` into `insts`.
    pub(crate) fn push_f_layer_inverse(
        n: usize,
        gamma: &[bool],
        delta: &[bool],
        insts: &mut Vec<Instruction>,
    ) {
        for i in 0..n {
            if gamma[i * n + i] {
                insts.push(Instruction::Gate {
                    gate: Gate::Sdg,
                    targets: smallvec![i],
                });
            }
            for j in 0..i {
                if gamma[i * n + j] {
                    insts.push(Instruction::Gate {
                        gate: Gate::Cz,
                        targets: smallvec![j, i],
                    });
                }
            }
        }
        for j in 0..n {
            for i in ((j + 1)..n).rev() {
                if delta[i * n + j] {
                    insts.push(Instruction::Gate {
                        gate: Gate::Cx,
                        targets: smallvec![j, i],
                    });
                }
            }
        }
    }

    /// Emit instructions for `U` omitting the trailing Pauli layer `P`.
    pub(crate) fn push_instructions_without_pauli(&self, insts: &mut Vec<Instruction>) {
        let n = self.n;
        Self::push_f_layer(n, &self.gamma2, &self.delta2, insts);
        for j in 0..n {
            if self.h[j] {
                insts.push(Instruction::Gate {
                    gate: Gate::H,
                    targets: smallvec![j],
                });
            }
        }
        for (a, b) in permutation_swaps(&self.perm) {
            insts.push(Instruction::Gate {
                gate: Gate::Swap,
                targets: smallvec![a, b],
            });
        }
        Self::push_f_layer(n, &self.gamma1, &self.delta1, insts);
    }

    /// Emit the full instruction sequence for `U = P * F_1 * S(pi) * H(h) * F_2`.
    pub(crate) fn push_instructions(&self, insts: &mut Vec<Instruction>) {
        self.push_instructions_without_pauli(insts);
        for q in 0..self.n {
            let word = q >> 6;
            let mask = 1u64 << (q & 63);
            let x = (self.pauli_x[word] & mask) != 0;
            let z = (self.pauli_z[word] & mask) != 0;
            match (x, z) {
                (true, false) => insts.push(Instruction::Gate {
                    gate: Gate::X,
                    targets: smallvec![q],
                }),
                (false, true) => insts.push(Instruction::Gate {
                    gate: Gate::Z,
                    targets: smallvec![q],
                }),
                (true, true) => insts.push(Instruction::Gate {
                    gate: Gate::Y,
                    targets: smallvec![q],
                }),
                (false, false) => {}
            }
        }
    }

    /// Build a [`Circuit`] containing the exact Clifford gates for `U`.
    pub(crate) fn to_circuit(&self) -> Circuit {
        let mut circuit = Circuit::new(self.n, 0);
        self.push_instructions(&mut circuit.instructions);
        circuit
    }
}

/// Sample an exact Haar-uniform `n`-qubit Clifford circuit using the `O(n^2)`
/// Bravyi-Maslov Bruhat-form algorithm.
pub fn random_clifford_circuit(num_qubits: usize, seed: u64) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    CliffordSpec::sample(num_qubits, &mut rng).to_circuit()
}

#[cfg(test)]
#[path = "circuits_tests.rs"]
mod tests;
