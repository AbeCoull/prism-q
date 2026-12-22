//! Accuracy, latency and refusal harness for the amplitude evaluator
//! (`prism_q::engines::amplitude`) against the other routes to a single amplitude.
//!
//! Run with:
//! `cargo run --release --features parallel --example scrutinize_amplitude -- <mode>`, with
//! `cases` for the gate cases against the other routes, `length` for how the time grows
//! with angles and gate count, or `refusals`. No mode runs all three.

use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::HashMap;
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_4, PI};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use num_complex::Complex64;
use prism_q::backend::Backend;
use prism_q::circuit::braket::ResultSpec;
use prism_q::engines::amplitude::AmplitudeEvaluator;
use prism_q::sim::ResultValue;
use prism_q::{BackendKind, Circuit, Gate, Instruction, SparseBackend, simulate};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

const SEED: u64 = 0xDEAD_BEEF;
const STATES: usize = 100;
const REPS: usize = 31;
/// Branching gates past which the routes that hold every ray are left out.
const MAX_REFERENCE_BRANCHES: usize = 16;

struct Counting;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every call forwards to `System` with the caller's arguments unchanged.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let live = LIVE.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
        PEAK.fetch_max(live, Ordering::Relaxed);
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// `body` behind Hadamards on the first `inputs` qubits.
struct Case {
    name: String,
    inputs: usize,
    body: Circuit,
    circuit: Circuit,
    states: Vec<Vec<bool>>,
}

impl Case {
    fn new(name: String, inputs: usize, body: Circuit) -> Self {
        let mut circuit = Circuit::new(body.num_qubits, 0);
        for q in 0..inputs {
            circuit.add_gate(Gate::H, &[q]);
        }
        circuit
            .instructions
            .extend(body.instructions.iter().cloned());
        let mut rng = ChaCha8Rng::seed_from_u64(SEED);
        let states = (0..STATES)
            .map(|_| reachable_state(&body, inputs, &mut rng))
            .collect();
        Self {
            name,
            inputs,
            body,
            circuit,
            states,
        }
    }
}

fn gates(circuit: &Circuit) -> impl DoubleEndedIterator<Item = (&Gate, &[usize])> {
    circuit.instructions.iter().filter_map(|inst| match inst {
        Instruction::Gate { gate, targets } => Some((gate, targets.as_slice())),
        _ => None,
    })
}

/// End of one random path, so ancilla constraints do not make every amplitude zero.
fn reachable_state(body: &Circuit, inputs: usize, rng: &mut ChaCha8Rng) -> Vec<bool> {
    let mut bits: Vec<bool> = (0..body.num_qubits)
        .map(|q| q < inputs && rng.random())
        .collect();
    for (gate, t) in gates(body) {
        match gate {
            Gate::X => bits[t[0]] = !bits[t[0]],
            Gate::Cx => bits[t[1]] ^= bits[t[0]],
            Gate::Mcu(data) if data.mat()[0][0] == Complex64::default() => {
                bits[t[2]] ^= bits[t[0]] && bits[t[1]];
            }
            Gate::H | Gate::Rx(_) => bits[t[0]] = rng.random(),
            _ => {}
        }
    }
    bits
}

/// The same backward walk over a stdlib hash map, one ray at a time.
fn reference_amplitude(case: &Case, bits: &[bool]) -> Complex64 {
    let key = bits
        .iter()
        .enumerate()
        .fold(0u128, |k, (q, &b)| k | (b as u128) << q);
    let mut rays: HashMap<u128, Complex64> = HashMap::from([(key, Complex64::new(1.0, 0.0))]);
    let bit = |k: u128, q: usize| k >> q & 1 == 1;
    for (gate, t) in gates(&case.body).rev() {
        let mut next = HashMap::with_capacity(rays.len());
        for (k, a) in rays {
            let phase = |on: bool, theta: f64| {
                if on {
                    a * Complex64::from_polar(1.0, theta)
                } else {
                    a
                }
            };
            let all = t.iter().all(|&q| bit(k, q));
            let mut put = |k: u128, a: Complex64| *next.entry(k).or_default() += a;
            match gate {
                Gate::X => put(k ^ 1 << t[0], a),
                Gate::Cx => put(k ^ (bit(k, t[0]) as u128) << t[1], a),
                Gate::Mcu(data) if data.mat()[0][0] == Complex64::default() => {
                    put(k ^ ((bit(k, t[0]) && bit(k, t[1])) as u128) << t[2], a);
                }
                Gate::Mcu(_) | Gate::Cz => put(k, phase(all, PI)),
                Gate::S => put(k, phase(all, 0.5 * PI)),
                Gate::T => put(k, phase(all, FRAC_PI_4)),
                Gate::Rzz(theta) => {
                    let odd = bit(k, t[0]) ^ bit(k, t[1]);
                    put(
                        k,
                        a * Complex64::from_polar(1.0, if odd { 0.5 } else { -0.5 } * theta),
                    );
                }
                Gate::H => {
                    let sign = if bit(k, t[0]) {
                        -FRAC_1_SQRT_2
                    } else {
                        FRAC_1_SQRT_2
                    };
                    put(k & !(1 << t[0]), a * FRAC_1_SQRT_2);
                    put(k | 1 << t[0], a * sign);
                }
                Gate::Rx(theta) => {
                    put(k, a * (0.5 * theta).cos());
                    put(k ^ 1 << t[0], a * Complex64::new(0.0, -(0.5 * theta).sin()));
                }
                other => panic!("the harness does not generate `{}`", other.name()),
            }
        }
        rays = next;
    }
    let overlap = 2f64.powf(-0.5 * case.inputs as f64);
    rays.iter()
        .filter(|(k, _)| **k >> case.inputs == 0)
        .map(|(_, a)| a * overlap)
        .sum()
}

fn distinct(rng: &mut ChaCha8Rng, n: usize) -> [usize; 3] {
    loop {
        let q = [0; 3].map(|_| rng.random_range(0..n));
        if q[0] != q[1] && q[1] != q[2] && q[0] != q[2] {
            return q;
        }
    }
}

/// `length` random Toffoli, CNOT, X and Clifford+T phase gates with `branches` Hadamards
/// spread evenly between them.
fn reversible(n: usize, inputs: usize, length: usize, branches: usize) -> Case {
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    let mut body = Circuit::new(n, 0);
    let every = length / branches;
    for i in 0..length {
        if i % every == every / 2 && i / every < branches {
            body.add_gate(Gate::H, &[rng.random_range(0..n)]);
        }
        let q = distinct(&mut rng, n);
        match rng.random_range(0..10) {
            0..4 => body.add_gate(Gate::mcu(Gate::X.matrix_2x2(), 2), &q),
            4..7 => body.add_gate(Gate::Cx, &q[..2]),
            7 => body.add_gate(Gate::X, &q[..1]),
            8 => body.add_gate(Gate::T, &q[..1]),
            _ => body.add_gate(Gate::mcu(Gate::Z.matrix_2x2(), 2), &q),
        }
    }
    let name = format!("reversible n={n} inputs={inputs} gates={length} b={branches}");
    Case::new(name, inputs, body)
}

/// [`reversible`] with random `Rzz` angles for its phase gates and its branches, `Rx` by
/// random angles, just ahead of the last 20 gates, where the walk meets them first.
fn late_rotations(n: usize, length: usize, branches: usize, seed: u64) -> Case {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut body = Circuit::new(n, 0);
    let first = length - 20 - branches;
    for i in 0..length {
        if (first..first + branches).contains(&i) {
            let q = rng.random_range(0..n);
            body.add_gate(Gate::Rx(rng.random::<f64>() * PI), &[q]);
        }
        let q = distinct(&mut rng, n);
        match rng.random_range(0..10) {
            0..4 => body.add_gate(Gate::mcu(Gate::X.matrix_2x2(), 2), &q),
            4..7 => body.add_gate(Gate::Cx, &q[..2]),
            7 => body.add_gate(Gate::X, &q[..1]),
            _ => body.add_gate(Gate::Rzz(rng.random::<f64>() * PI), &q[..2]),
        }
    }
    let name = format!("late rotations n={n} gates={length} b={branches} seed={seed}");
    Case::new(name, n, body)
}

/// One QAOA round with every pair coupled, whose mixer acts on `mixed` qubits.
fn sparse_mixer_qaoa(n: usize, mixed: usize) -> Case {
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    let mut body = Circuit::new(n, 0);
    let mut layer = |body: &mut Circuit| {
        for a in 0..n {
            for b in a + 1..n {
                body.add_gate(Gate::Rzz(rng.random::<f64>() * PI), &[a, b]);
            }
        }
    };
    layer(&mut body);
    for q in 0..mixed {
        body.add_gate(Gate::Rx(0.3 + 0.1 * q as f64), &[q * (n / mixed)]);
    }
    layer(&mut body);
    Case::new(format!("qaoa n={n} every pair b={mixed}"), n, body)
}

/// Ripple-carry adder over superposed addends, phased and uncomputed, with `branches`
/// Hadamards on the sum before the uncompute.
fn adder(width: usize, branches: usize) -> Case {
    let (a, b, carry) = (0, width, 2 * width);
    let n = 3 * width + 1;
    let mut body = Circuit::new(n, 0);
    let ccx = Gate::mcu(Gate::X.matrix_2x2(), 2);
    for i in 0..width {
        body.add_gate(ccx.clone(), &[a + i, b + i, carry + i + 1]);
        body.add_gate(Gate::Cx, &[a + i, b + i]);
        body.add_gate(ccx.clone(), &[carry + i, b + i, carry + i + 1]);
        body.add_gate(Gate::Cx, &[carry + i, b + i]);
    }
    for i in 0..width {
        body.add_gate(Gate::T, &[b + i]);
    }
    for i in 0..branches {
        body.add_gate(Gate::H, &[b + i]);
    }
    for i in (0..width).rev() {
        body.add_gate(Gate::Cx, &[carry + i, b + i]);
        body.add_gate(ccx.clone(), &[carry + i, b + i, carry + i + 1]);
        body.add_gate(Gate::Cx, &[a + i, b + i]);
        body.add_gate(ccx.clone(), &[a + i, b + i, carry + i + 1]);
    }
    Case::new(format!("adder n={n} b={branches}"), 2 * width, body)
}

fn mixer(n: usize, depth: usize) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    let mut circuit = Circuit::new(n, 0);
    for layer in 0..depth {
        for q in 0..n {
            circuit.add_gate(Gate::Ry(rng.random::<f64>() * PI), &[q]);
            circuit.add_gate(Gate::Rz(rng.random::<f64>() * PI), &[q]);
        }
        for q in (layer % 2..n - 1).step_by(2) {
            circuit.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    circuit
}

fn summary(mut times: Vec<Duration>) -> String {
    times.sort();
    let ms = |d: Duration| 1e3 * d.as_secs_f64();
    format!(
        "median {:.4} ms, min {:.4}, max {:.4}",
        ms(times[times.len() / 2]),
        ms(times[0]),
        ms(times[times.len() - 1])
    )
}

fn timed<T>(reps: usize, mut f: impl FnMut() -> T) -> Vec<Duration> {
    (0..reps)
        .map(|_| {
            let start = Instant::now();
            black_box(f());
            start.elapsed()
        })
        .collect()
}

fn run_references(case: &Case, got: &[Complex64], scale: f64) {
    let checked = 4;
    let start = Instant::now();
    let worst = case.states[..checked]
        .iter()
        .zip(got)
        .map(|(bits, a)| (reference_amplitude(case, bits) - a).norm() / scale)
        .fold(0.0, f64::max);
    let nonzero = got.iter().filter(|a| a.norm() > 0.0).count();
    println!(
        "  worst error / 2^(-inputs/2) against a hash-map walk, {checked} states: {worst:.2e}; \
         {nonzero} of {STATES} amplitudes nonzero; that walk took {:.3} ms per state",
        1e3 * start.elapsed().as_secs_f64() / checked as f64
    );

    let inverse = case.body.inverse().unwrap();
    let backward = timed(3, || {
        let mut sparse = SparseBackend::new(42);
        sparse.init(case.circuit.num_qubits, 0).unwrap();
        for (q, _) in case.states[0].iter().enumerate().filter(|(_, b)| **b) {
            sparse
                .apply(&Instruction::Gate {
                    gate: Gate::X,
                    targets: [q].into_iter().collect(),
                })
                .unwrap();
        }
        for instruction in &inverse.instructions {
            sparse.apply(instruction).unwrap();
        }
        sparse.entry_count()
    });
    println!(
        "  SparseBackend on the inverse circuit, 1 state: {}",
        summary(backward)
    );
}

fn run_evaluator(case: &Case, reps: usize) -> (AmplitudeEvaluator, Vec<Complex64>) {
    println!("\n{} ({} gates)", case.name, case.circuit.gate_count());
    let evaluator = AmplitudeEvaluator::new(&case.circuit).unwrap();
    let got = evaluator.amplitudes(&case.states).unwrap();
    println!("  ray bound 2^{}", evaluator.log2_ray_bound());

    let batch = timed(reps, || {
        AmplitudeEvaluator::new(&case.circuit)
            .unwrap()
            .amplitudes(&case.states)
            .unwrap()
    });
    println!(
        "  evaluator, compile + {STATES} amplitudes: {}",
        summary(batch)
    );
    (evaluator, got)
}

fn run_case(case: &Case) {
    let (evaluator, got) = run_evaluator(case, REPS);
    let compile = timed(REPS, || AmplitudeEvaluator::new(&case.circuit).unwrap());
    println!("  evaluator, compile alone: {}", summary(compile));
    let one = timed(REPS, || evaluator.amplitude(&case.states[0]).unwrap());
    println!("  evaluator, 1 amplitude, 1 thread: {}", summary(one));

    let scale = 2f64.powf(-0.5 * case.inputs as f64);
    let branching = |gate: &Gate| matches!(gate, Gate::H | Gate::Rx(_));
    if gates(&case.body)
        .filter(|(gate, _)| branching(gate))
        .count()
        <= MAX_REFERENCE_BRANCHES
    {
        run_references(case, &got, scale);
    }

    let labels = case
        .states
        .iter()
        .map(|bits| bits.iter().map(|&b| if b { '1' } else { '0' }).collect())
        .collect();
    let start = Instant::now();
    let network = simulate(&case.circuit)
        .backend(BackendKind::TensorNetwork)
        .seed(42)
        .braket_results(&[ResultSpec::Amplitude(labels)]);
    let elapsed = 1e3 * start.elapsed().as_secs_f64();
    match network {
        Ok(values) => {
            let ResultValue::Amplitude(values) = &values[0] else {
                panic!("one amplitude request was made");
            };
            let worst = values
                .iter()
                .zip(&got)
                .map(|((_, a), b)| (a - b).norm() / scale);
            println!(
                "  TensorNetwork, {STATES} amplitudes: {elapsed:.3} ms; worst difference / \
                 2^(-inputs/2) from the evaluator: {:.2e}",
                worst.fold(0.0, f64::max)
            );
        }
        Err(e) => println!("  TensorNetwork refused after {elapsed:.3} ms: {e}"),
    }
}

fn run_refusal(name: &str, circuit: &Circuit) {
    let live = LIVE.load(Ordering::Relaxed);
    PEAK.store(live, Ordering::Relaxed);
    let error = AmplitudeEvaluator::new(circuit).unwrap_err();
    let peak = PEAK.load(Ordering::Relaxed) - live;
    let times = timed(1001, || AmplitudeEvaluator::new(circuit).unwrap_err());
    println!("\n{name} ({} gates)", circuit.gate_count());
    println!("  refusal: {}; peak heap {peak} bytes", summary(times));
    println!("  {error}");
}

/// `circuit` in a register of one more qubit.
fn widened(circuit: &Circuit) -> Circuit {
    let mut wide = Circuit::new(circuit.num_qubits + 1, 0);
    wide.instructions = circuit.instructions.clone();
    wide
}

fn main() {
    let mode = std::env::args().nth(1);
    let wants = |name: &str| mode.as_deref().is_none_or(|mode| mode == name);
    if wants("cases") {
        for (n, inputs) in [(64, 64), (100, 100), (64, 32), (100, 40)] {
            run_case(&reversible(n, inputs, 1000, 16));
        }
        run_case(&adder(33, 16));
        run_case(&adder(33, 33));
        run_case(&sparse_mixer_qaoa(64, 16));
    }
    if wants("length") {
        for n in [64, 100] {
            for seed in 0..4 {
                run_evaluator(&late_rotations(n, 1000, 16, seed), 7);
            }
            run_evaluator(&late_rotations(n, 3000, 16, 0), 7);
            run_evaluator(&late_rotations(n, 10_000, 16, 0), 7);
        }
    }
    if !wants("refusals") {
        return;
    }

    run_refusal("mixer n=64 depth=20", &mixer(64, 20));
    run_refusal("mixer n=100 depth=20", &mixer(100, 20));
    run_refusal("mixer n=100 depth=100", &mixer(100, 100));
    let idle = widened(&mixer(99, 100));
    run_refusal("mixer n=99 depth=100 beside an idle qubit", &idle);
    let mut late = idle;
    late.add_gate(Gate::Cx, &[0, 99]);
    run_refusal("the same, that qubit entangled by the last gate", &late);
    let mut product = widened(&mixer(99, 100));
    let layer = product.instructions.len() / 100;
    for at in (0..100).rev() {
        let rotation = Instruction::Gate {
            gate: Gate::Ry(0.3 + 0.01 * at as f64),
            targets: [99].into_iter().collect(),
        };
        product.instructions.insert(at * layer, rotation);
    }
    run_refusal(
        "the same, that qubit rotated in every layer instead",
        &product,
    );
    let mut qft = mixer(100, 1);
    qft.instructions
        .extend(prism_q::circuits::qft_circuit(100).instructions);
    run_refusal("mixer depth=1 then qft n=100", &qft);
    let mut qft = Circuit::new(100, 0);
    for q in 0..100 {
        qft.add_gate(Gate::Ry(0.3 + 0.01 * q as f64), &[q]);
    }
    qft.instructions
        .extend(prism_q::circuits::qft_circuit(100).instructions);
    run_refusal("product state then qft n=100", &qft);
    let full = sparse_mixer_qaoa(100, 100).circuit;
    run_refusal("qaoa n=100 every pair, full mixer", &full);
    run_refusal(
        "the same circuit fused",
        &prism_q::circuit::fusion::fuse_circuit(&full, true),
    );
}
