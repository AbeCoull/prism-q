//! PRISM-Q side of the cross-simulator comparison harness in `comparison/`.
//!
//! `export` writes one of the benchmark suite's circuit families as a gate list
//! that every comparator replays natively, so each simulator runs the same
//! gates in the same order. `exec` and `fusion` read a gate list (or Stim/DEM
//! text for QEC modes) from stdin. Building the circuit from the list is
//! excluded from the timed region here and in the qip and Python adapters.
//!
//! Gate list format, one instruction per line after a `qubits N` header and
//! optional `clbits M` / `noise_1q` / `noise_2q` headers, qubit 0 the least
//! significant bit of the probability index:
//!
//! ```text
//! qubits 3
//! clbits 2
//! h 0
//! cx 0 1
//! ry 2 0.4
//! cp 0 2 0.7853981633974483
//! measure 1 0
//! if 0 1 x 2
//! reset 1
//! measure 2 1
//! ```
//!
//! `if c v <gate>` applies the gate when classical bit `c` reads `v`. The
//! single-qubit gates are `h x z s sdg t tdg rx ry rz`, the two-qubit gates
//! `cx cz swap cp rzz`. With the `gpu` feature, `--backend gpu` and
//! `--backend dm-gpu` run on CUDA device 0.
//!
//! ```text
//! cargo run -p prism-q-tools --release --features parallel --bin compare_runner -- export qft 16 > qft16.txt
//! cargo run -p prism-q-tools --release --features parallel --bin compare_runner -- \
//!     exec --mode counts --shots 1000 --iterations 5 --out counts.txt --backend auto < circuit.txt
//! ```

use prism_q::circuit::{Circuit, ClassicalCondition, Instruction, expand_qft_blocks};
use prism_q::circuits;
use prism_q::gates::Gate;
use prism_q::sim::{self, BackendKind, Probabilities, Query};
use prism_q::{
    DetectorErrorModel, GateFilter, MatchingDecoder, NoiseBuilder, NoiseChannel, NoiseModel,
    PackedShots, Parameters, PauliObservable, PauliTerm, PreparedCircuit, QecOptions, QecProgram,
    ShotLayout, UnionFindDecoder, compile_measurements,
};
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::io::{Read, Write};
use std::time::Instant;

const CIRCUIT_SEED: u64 = 0xDEAD_BEEF;
const SIM_SEED: u64 = 42;
const HEA_LAYERS: usize = 5;
const PLAN_REPS: usize = 21;
const STATS_CHUNK_BYTES: usize = 1 << 26;

fn read_stdin() -> String {
    let mut text = String::new();
    std::io::stdin()
        .read_to_string(&mut text)
        .unwrap_or_else(|err| fail(3, format!("failed to read the gate list from stdin: {err}")));
    text
}

fn fail(code: i32, message: impl std::fmt::Display) -> ! {
    eprintln!("{message}");
    std::process::exit(code);
}

fn build_family(family: &str, n: usize, seed: u64) -> Circuit {
    match family {
        "ghz" => circuits::ghz_circuit(n),
        "qft" => circuits::qft_circuit(n),
        "hea" => circuits::hardware_efficient_ansatz(n, HEA_LAYERS, seed),
        "qv" => circuits::quantum_volume_circuit(n, n, seed),
        other => fail(2, format!("unknown family: {other} (ghz, qft, hea, qv)")),
    }
}

/// The controlled phase angle of a `Gate::Cu` whose matrix is `diag(1, e^{i theta})`.
fn cphase_angle(matrix: &[[num_complex::Complex64; 2]; 2]) -> Option<f64> {
    let [[a, b], [c, d]] = matrix;
    let tol = 1e-12;
    if (a.re - 1.0).abs() > tol || a.im.abs() > tol || b.norm() > tol || c.norm() > tol {
        return None;
    }
    if (d.norm() - 1.0).abs() > tol {
        return None;
    }
    Some(d.arg())
}

fn export(family: &str, n: usize, seed: u64) {
    let circuit = build_family(family, n, seed);
    let circuit = expand_qft_blocks(&circuit);
    let mut out = format!("qubits {}\n", circuit.num_qubits);
    for inst in &circuit.instructions {
        let Instruction::Gate { gate, targets, .. } = inst else {
            fail(
                2,
                format!("{family} contains a non-gate instruction: {inst:?}"),
            );
        };
        let line = match (gate, targets.as_slice()) {
            (Gate::H, [q]) => format!("h {q}"),
            (Gate::Cx, [c, t]) => format!("cx {c} {t}"),
            (Gate::Swap, [a, b]) => format!("swap {a} {b}"),
            (Gate::Ry(theta), [q]) => format!("ry {q} {theta:?}"),
            (Gate::Rz(theta), [q]) => format!("rz {q} {theta:?}"),
            (Gate::Cu(matrix), [c, t]) => match cphase_angle(matrix) {
                Some(theta) => format!("cp {c} {t} {theta:?}"),
                None => fail(
                    2,
                    format!("{family} contains a controlled unitary that is not a phase"),
                ),
            },
            (gate, targets) => fail(
                2,
                format!(
                    "{family} emits {gate:?} on {targets:?}, which the shared gate list does not carry"
                ),
            ),
        };
        out.push_str(&line);
        out.push('\n');
    }
    std::io::stdout()
        .write_all(out.as_bytes())
        .unwrap_or_else(|err| fail(5, format!("failed to write the gate list: {err}")));
}

fn parse_index(s: &str) -> usize {
    s.parse()
        .unwrap_or_else(|_| fail(3, format!("bad index `{s}`")))
}

fn parse_angle(s: &str) -> f64 {
    s.parse()
        .unwrap_or_else(|_| fail(3, format!("bad angle `{s}`")))
}

fn parse_gate(parts: &[&str]) -> Option<(Gate, Vec<usize>)> {
    let q = parse_index;
    Some(match parts {
        ["h", t] => (Gate::H, vec![q(t)]),
        ["x", t] => (Gate::X, vec![q(t)]),
        ["z", t] => (Gate::Z, vec![q(t)]),
        ["s", t] => (Gate::S, vec![q(t)]),
        ["sdg", t] => (Gate::Sdg, vec![q(t)]),
        ["t", t] => (Gate::T, vec![q(t)]),
        ["tdg", t] => (Gate::Tdg, vec![q(t)]),
        ["rx", t, theta] => (Gate::Rx(parse_angle(theta)), vec![q(t)]),
        ["ry", t, theta] => (Gate::Ry(parse_angle(theta)), vec![q(t)]),
        ["rz", t, theta] => (Gate::Rz(parse_angle(theta)), vec![q(t)]),
        ["cx", c, t] => (Gate::Cx, vec![q(c), q(t)]),
        ["cz", c, t] => (Gate::Cz, vec![q(c), q(t)]),
        ["swap", x, y] => (Gate::Swap, vec![q(x), q(y)]),
        ["cp", c, t, theta] => (Gate::cphase(parse_angle(theta)), vec![q(c), q(t)]),
        ["rzz", a, b, theta] => (Gate::Rzz(parse_angle(theta)), vec![q(a), q(b)]),
        _ => return None,
    })
}

fn check_qubits(targets: &[usize], n: usize, line: &str) {
    if let Some(q) = targets.iter().find(|&&q| q >= n) {
        fail(
            3,
            format!("qubit {q} out of range for {n} qubits in `{line}`"),
        );
    }
    if targets.len() == 2 && targets[0] == targets[1] {
        fail(3, format!("repeated qubit in `{line}`"));
    }
}

fn check_clbit(bit: usize, clbits: usize, line: &str) {
    if bit >= clbits {
        fail(
            3,
            format!("classical bit {bit} out of range for {clbits} clbits in `{line}`"),
        );
    }
}

fn parse_gate_list_and_noise(text: &str) -> (Circuit, Option<NoiseModel>) {
    let mut lines = text.lines().filter(|l| !l.trim().is_empty()).peekable();
    let header = lines.next().unwrap_or_else(|| fail(3, "empty gate list"));
    let n: usize = match header.split_whitespace().collect::<Vec<_>>().as_slice() {
        ["qubits", n] => n.parse().unwrap_or_else(|_| fail(3, "bad qubit count")),
        _ => fail(3, format!("expected `qubits N`, got `{header}`")),
    };
    let mut clbits = 0;
    let mut noise_specs: Vec<(&str, &str, f64)> = Vec::new();
    while let Some(&line) = lines.peek() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        match parts.as_slice() {
            ["clbits", m] => {
                clbits = parse_index(m);
                lines.next();
            }
            [scope @ ("noise_1q" | "noise_2q"), kind, rate] => {
                noise_specs.push((scope, kind, parse_angle(rate)));
                lines.next();
            }
            _ => break,
        }
    }
    let mut circuit = Circuit::new(n, clbits);
    for line in lines {
        let parts: Vec<&str> = line.split_whitespace().collect();
        match parts.as_slice() {
            ["measure", qubit, bit] => {
                let (qubit, bit) = (parse_index(qubit), parse_index(bit));
                check_qubits(&[qubit], n, line);
                check_clbit(bit, clbits, line);
                circuit.add_measure(qubit, bit);
            }
            ["reset", qubit] => {
                let qubit = parse_index(qubit);
                check_qubits(&[qubit], n, line);
                circuit.add_reset(qubit);
            }
            ["rxx", a, b, theta] => {
                let (a, b) = (parse_index(a), parse_index(b));
                check_qubits(&[a, b], n, line);
                circuit.add_pauli_rotation(parse_angle(theta), &[PauliTerm::x(a), PauliTerm::x(b)]);
            }
            ["ryy", a, b, theta] => {
                let (a, b) = (parse_index(a), parse_index(b));
                check_qubits(&[a, b], n, line);
                circuit.add_pauli_rotation(parse_angle(theta), &[PauliTerm::y(a), PauliTerm::y(b)]);
            }
            ["if", bit, value, rest @ ..] => {
                let Some((gate, targets)) = parse_gate(rest) else {
                    fail(3, format!("unsupported conditional `{line}`"));
                };
                check_qubits(&targets, n, line);
                let bit = parse_index(bit);
                check_clbit(bit, clbits, line);
                let condition = match *value {
                    "1" => ClassicalCondition::BitIsOne(bit),
                    "0" => ClassicalCondition::BitIsZero(bit),
                    _ => fail(3, format!("conditional value must be 0 or 1 in `{line}`")),
                };
                circuit.instructions.push(Instruction::Conditional {
                    condition,
                    gate,
                    targets: targets.into_iter().collect(),
                });
            }
            gate => match parse_gate(gate) {
                Some((gate, targets)) => {
                    check_qubits(&targets, n, line);
                    circuit.add_gate(gate, &targets);
                }
                None => fail(3, format!("unsupported gate line `{line}`")),
            },
        }
    }
    let noise = if noise_specs.is_empty() {
        None
    } else {
        let mut builder = NoiseBuilder::new();
        for &(scope, kind, rate) in &noise_specs {
            match (scope, kind) {
                ("noise_1q", "depol") => {
                    builder = builder.after_gates(
                        GateFilter::all().arity(1),
                        NoiseChannel::Depolarizing { p: rate },
                    );
                }
                ("noise_1q", "amp_damp") => {
                    builder = builder.after_gates(
                        GateFilter::all().arity(1),
                        NoiseChannel::AmplitudeDamping { gamma: rate },
                    );
                }
                ("noise_2q", "depol") => {
                    builder = builder.after_gates_joint(
                        GateFilter::all().arity(2),
                        NoiseChannel::TwoQubitDepolarizing { p: rate },
                    );
                }
                _ => fail(3, format!("unsupported noise directive `{scope} {kind}`")),
            }
        }
        Some(
            builder
                .build(&circuit)
                .unwrap_or_else(|err| fail(3, format!("invalid noise model: {err}"))),
        )
    };
    (circuit, noise)
}

#[cfg(feature = "gpu")]
fn gpu_context() -> std::sync::Arc<prism_q::gpu::GpuContext> {
    prism_q::gpu::GpuContext::new(0)
        .unwrap_or_else(|err| fail(4, format!("simulation error: no CUDA device: {err}")))
}

fn parse_backend(name: &str) -> BackendKind {
    match name.split_once(':') {
        Some(("mps", bond)) => BackendKind::Mps {
            max_bond_dim: parse_index(bond),
        },
        Some(("mpo", bond)) => BackendKind::Mpo {
            max_bond_dim: parse_index(bond),
        },
        _ => match name {
            "auto" => BackendKind::Auto,
            "statevector" => BackendKind::Statevector,
            "density-matrix" => BackendKind::DensityMatrix,
            "stabilizer" => BackendKind::Stabilizer,
            "factored-stabilizer" => BackendKind::FactoredStabilizer,
            "sparse" => BackendKind::Sparse,
            "product" => BackendKind::ProductState,
            "factored" => BackendKind::Factored,
            "tensor-network" => BackendKind::TensorNetwork,
            "stabilizer-rank" => BackendKind::StabilizerRank,
            #[cfg(feature = "gpu")]
            "gpu" => BackendKind::StatevectorGpu {
                context: gpu_context(),
            },
            #[cfg(feature = "gpu")]
            "auto-gpu" => BackendKind::AutoGpu {
                context: gpu_context(),
            },
            #[cfg(feature = "gpu")]
            "dm-gpu" => BackendKind::DensityMatrixGpu {
                context: gpu_context(),
            },
            other => fail(2, format!("unknown backend `{other}`")),
        },
    }
}

fn build_sim<'a>(
    circuit: &'a Circuit,
    kind: BackendKind,
    noise: Option<&'a NoiseModel>,
) -> sim::Simulate<'a, sim::Seeded> {
    let mut req = sim::simulate(circuit).backend(kind).seed(SIM_SEED);
    if let Some(model) = noise {
        req = req.noise(model);
    }
    req
}

/// Run on `kind` and materialize the full 2^n probability vector, the work the
/// other adapters are timed on.
fn dense_probabilities_on<'a>(
    circuit: &'a Circuit,
    kind: BackendKind,
    noise: Option<&'a NoiseModel>,
) -> (Vec<f64>, sim::RunMetadata) {
    let outcome = build_sim(circuit, kind, noise)
        .run()
        .unwrap_or_else(|err| fail(4, format!("simulation error: {err}")));
    let probs = match outcome.probabilities {
        Some(Probabilities::Dense(probs)) => probs,
        Some(factored) => factored.to_vec(),
        None => fail(
            4,
            "simulation error: backend exposed no probability distribution",
        ),
    };
    (probs, outcome.metadata)
}

fn sample_counts_on<'a>(
    circuit: &'a Circuit,
    kind: BackendKind,
    noise: Option<&'a NoiseModel>,
    shots: usize,
) -> (HashMap<Vec<u64>, u64>, sim::RunMetadata) {
    let result = build_sim(circuit, kind, noise)
        .sample_counts(shots)
        .unwrap_or_else(|err| fail(4, format!("simulation error: {err}")));
    (result.counts, result.metadata)
}

fn pool_threads() -> usize {
    #[cfg(feature = "parallel")]
    {
        rayon::current_num_threads()
    }
    #[cfg(not(feature = "parallel"))]
    {
        1
    }
}

fn join_ms(values: &[f64]) -> String {
    values
        .iter()
        .map(|t| format!("{t:.4}"))
        .collect::<Vec<_>>()
        .join(",")
}

/// Write `probs` as little-endian f64 through a bounded buffer, so a 2^30
/// vector is not duplicated in memory.
fn write_probabilities(path: &str, probs: &[f64]) {
    let write = || -> std::io::Result<()> {
        let mut file = std::fs::File::create(path)?;
        let mut buf: Vec<u8> = Vec::with_capacity(1 << 16);
        for chunk in probs.chunks(1 << 13) {
            buf.clear();
            for p in chunk {
                buf.extend_from_slice(&p.to_le_bytes());
            }
            file.write_all(&buf)?;
        }
        file.flush()
    };
    write().unwrap_or_else(|err| fail(5, format!("failed to write `{path}`: {err}")));
}

/// One line per outcome, `w0[,w1...] count`, words in hex with classical bit
/// `j` at bit `j % 64` of word `j / 64`, sorted so equal histograms are equal text.
fn counts_text(counts: &HashMap<Vec<u64>, u64>) -> String {
    let mut entries: Vec<(&Vec<u64>, &u64)> = counts.iter().collect();
    entries.sort();
    let mut out = String::new();
    for (key, count) in entries {
        for (i, w) in key.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "{w:x}");
        }
        let _ = writeln!(out, " {count}");
    }
    out
}

fn fnv1a(bytes: &[u8]) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for b in bytes {
        hash ^= u64::from(*b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

/// Multiplicative word hash over the f64 bit patterns in place. Four lanes keep
/// the multiply chain from serializing a 2^n pass; each step is a bijection of
/// its word, so a single changed probability always changes the hash.
fn hash_probs(probs: &[f64]) -> String {
    const K: u64 = 0x517c_c1b7_2722_0a95;
    let step = |h: u64, w: u64| (h.rotate_left(5) ^ w).wrapping_mul(K);
    let mut lanes = [0u64, 1, 2, 3];
    let (chunks, tail) = probs.as_chunks::<4>();
    for chunk in chunks {
        for (lane, p) in lanes.iter_mut().zip(chunk) {
            *lane = step(*lane, p.to_bits());
        }
    }
    let hash = lanes
        .into_iter()
        .chain(tail.iter().map(|p| p.to_bits()))
        .fold(probs.len() as u64, step);
    format!("{hash:016x}")
}

enum Output {
    Probs(Vec<f64>),
    Text(String),
}

impl Output {
    fn hash(&self) -> String {
        match self {
            Output::Probs(probs) => hash_probs(probs),
            Output::Text(text) => fnv1a(text.as_bytes()),
        }
    }

    fn write(&self, path: &str) {
        match self {
            Output::Probs(probs) => write_probabilities(path, probs),
            Output::Text(text) => std::fs::write(path, text)
                .unwrap_or_else(|err| fail(5, format!("failed to write `{path}`: {err}"))),
        }
    }
}

/// Keys from a `--keys` file, one per line: `Z5` or `Z5Z6` for `expval`, `b5` or
/// `b5^b6` for `stats`.
fn read_keys(path: Option<&str>) -> Vec<String> {
    let path = path.unwrap_or_else(|| fail(1, "this mode needs --keys PATH"));
    let text = std::fs::read_to_string(path)
        .unwrap_or_else(|err| fail(3, format!("failed to read `{path}`: {err}")));
    text.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(str::to_string)
        .collect()
}

fn z_observable(key: &str, n: usize) -> Vec<PauliTerm> {
    let qubits: Vec<usize> = key.split('Z').skip(1).map(parse_index).collect();
    if !key.starts_with('Z') || qubits.is_empty() || qubits.iter().any(|&q| q >= n) {
        fail(3, format!("bad observable key `{key}` for {n} qubits"));
    }
    qubits.into_iter().map(PauliTerm::z).collect()
}

fn values_text(keys: &[String], values: &[f64]) -> String {
    keys.iter()
        .zip(values)
        .map(|(k, v)| format!("{k} {v:?}\n"))
        .collect()
}

/// Measurement record indices a statistic key reads: one for `bA`, two for `bA^bB`.
fn stat_records(key: &str, record_of_bit: &HashMap<usize, usize>) -> Vec<usize> {
    key.split('^')
        .map(|part| {
            let bit = part
                .strip_prefix('b')
                .map(parse_index)
                .unwrap_or_else(|| fail(3, format!("bad statistic key `{key}`")));
            *record_of_bit
                .get(&bit)
                .unwrap_or_else(|| fail(3, format!("classical bit {bit} is never measured")))
        })
        .collect()
}

/// Add each statistic's count of ones (or of odd parities) over one shot chunk.
fn reduce_stats(packed: &PackedShots, records: &[Vec<usize>], totals: &mut [u64]) {
    let owned;
    let packed = if packed.layout() == ShotLayout::MeasMajor {
        packed
    } else {
        owned = packed.to_meas_major();
        &owned
    };
    for (total, recs) in totals.iter_mut().zip(records) {
        let ones: u64 = match recs.as_slice() {
            [m] => packed
                .meas_words(*m)
                .iter()
                .map(|w| u64::from(w.count_ones()))
                .sum(),
            [a, b] => packed
                .meas_words(*a)
                .iter()
                .zip(packed.meas_words(*b))
                .map(|(x, y)| u64::from((x ^ y).count_ones()))
                .sum(),
            _ => unreachable!("a statistic reads one or two bits"),
        };
        *total += ones;
    }
}

/// What a run reports about the route it took, as display strings.
struct RunInfo {
    backend: String,
    route: String,
    engine: String,
    exactness: String,
    placement: String,
    bond: Option<String>,
}

impl RunInfo {
    fn from_metadata(meta: &sim::RunMetadata) -> Self {
        Self {
            backend: format!("{:?}", meta.backend),
            route: format!("{:?}", meta.reason),
            engine: format!("{:?}", meta.engine),
            exactness: format!("{:?}", meta.exactness),
            placement: format!("{:?}", meta.placement),
            bond: meta.bond.as_ref().map(|b| format!("{b:?}")),
        }
    }

    fn fixed(backend: &str, route: &str, engine: &str, exactness: &str) -> Self {
        Self {
            backend: backend.to_string(),
            route: route.to_string(),
            engine: engine.to_string(),
            exactness: exactness.to_string(),
            placement: "Host".to_string(),
            bond: None,
        }
    }
}

struct ReportMeta {
    num_qubits: usize,
    num_operations: usize,
    build_ms: f64,
    plan_median_us: Option<f64>,
    plan: String,
    info: RunInfo,
}

struct ExecArgs {
    mode: String,
    shots: usize,
    iterations: usize,
    out: Option<String>,
    backend: String,
    budget_ms: f64,
    min_iterations: usize,
    min_window_ms: f64,
    max_iterations: Option<usize>,
    keys: Option<String>,
}

fn parse_exec_args(args: &[String]) -> ExecArgs {
    let mut parsed = ExecArgs {
        mode: "probs".to_string(),
        shots: 0,
        iterations: 5,
        out: None,
        backend: "auto".to_string(),
        budget_ms: f64::INFINITY,
        min_iterations: 1,
        min_window_ms: 0.0,
        max_iterations: None,
        keys: None,
    };
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        let value = it
            .next()
            .unwrap_or_else(|| fail(1, format!("{flag} needs a value")));
        match flag.as_str() {
            "--mode" => parsed.mode = value.clone(),
            "--shots" => parsed.shots = parse_index(value),
            "--iterations" => parsed.iterations = parse_index(value),
            "--out" => parsed.out = Some(value.clone()),
            "--backend" => parsed.backend = value.clone(),
            "--budget-ms" => parsed.budget_ms = parse_angle(value),
            "--min-iterations" => parsed.min_iterations = parse_index(value),
            "--min-window-ms" => parsed.min_window_ms = parse_angle(value),
            "--max-iterations" => parsed.max_iterations = Some(parse_index(value)),
            "--keys" => parsed.keys = Some(value.clone()),
            other => fail(1, format!("unknown exec flag {other}")),
        }
    }
    parsed
}

fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

/// Run one cold call (writing `--out` if requested), optional post-cold hook,
/// then warm calls up to `--iterations` / `--budget-ms`, printing one JSON line.
fn measure_and_report<F, G>(
    args: &ExecArgs,
    mut meta: ReportMeta,
    mut after_cold: G,
    mut execute: F,
) where
    F: FnMut() -> (Output, Option<RunInfo>, f64),
    G: FnMut(&mut ReportMeta),
{
    let (first_output, first_info, first_ms) = execute();
    if let Some(info) = first_info {
        meta.info = info;
    }
    let mut hashes = vec![first_output.hash()];
    if let Some(path) = &args.out {
        first_output.write(path);
    }
    drop(first_output);

    after_cold(&mut meta);

    let cap = args
        .max_iterations
        .unwrap_or(args.iterations)
        .max(args.iterations);
    let effective_min = if first_ms >= args.budget_ms {
        args.min_iterations.min(1)
    } else {
        args.min_iterations
    };
    let mut times_ms: Vec<f64> = Vec::with_capacity(args.iterations);
    let mut elapsed_ms = 0.0;
    for i in 0..cap {
        if i >= effective_min && elapsed_ms >= args.budget_ms {
            break;
        }
        if i >= args.iterations && elapsed_ms >= args.min_window_ms {
            break;
        }
        let (output, _, ms) = execute();
        elapsed_ms += ms;
        times_ms.push(ms);
        hashes.push(output.hash());
    }

    let hash_list = hashes
        .iter()
        .map(|h| json_str(h))
        .collect::<Vec<_>>()
        .join(",");
    let plan_median = meta
        .plan_median_us
        .map(|us| format!("{us:.3}"))
        .unwrap_or_else(|| "null".to_string());
    let bond = meta
        .info
        .bond
        .as_deref()
        .map(json_str)
        .unwrap_or_else(|| "null".to_string());
    println!(
        "{{\"schema\":\"prismq-compare-runner/3\",\"simulator\":\"prismq\",\"version\":\"{}\",\
         \"num_qubits\":{},\"num_operations\":{},\"requested_backend\":{},\"threads\":{},\
         \"build_ms\":{:.4},\"plan_median_us\":{plan_median},\"plan\":{},\
         \"resolved_backend\":{},\"route\":{},\"engine\":{},\"exactness\":{},\"placement\":{},\"bond\":{bond},\
         \"first_ms\":{first_ms:.4},\"times_ms\":[{}],\"output_hashes\":[{hash_list}]}}",
        env!("PRISM_Q_VERSION"),
        meta.num_qubits,
        meta.num_operations,
        json_str(&args.backend),
        json_str(&pool_threads().to_string()),
        meta.build_ms,
        json_str(&meta.plan),
        json_str(&meta.info.backend),
        json_str(&meta.info.route),
        json_str(&meta.info.engine),
        json_str(&meta.info.exactness),
        json_str(&meta.info.placement),
        join_ms(&times_ms),
    );
}

fn read_syndrome_batch(path: &str) -> (PackedShots, Vec<u8>, usize, usize, usize) {
    let raw = std::fs::read(path)
        .unwrap_or_else(|err| fail(3, format!("failed to read syndromes `{path}`: {err}")));
    if raw.len() < 24 {
        fail(3, "syndrome file too short for 24-byte header");
    }
    let shots = u64::from_le_bytes(raw[0..8].try_into().unwrap()) as usize;
    let num_dets = u64::from_le_bytes(raw[8..16].try_into().unwrap()) as usize;
    let num_obs = u64::from_le_bytes(raw[16..24].try_into().unwrap()) as usize;
    let det_bytes = num_dets.div_ceil(8);
    let obs_bytes = num_obs.div_ceil(8).max(1);
    let det_end = 24 + shots * det_bytes;
    let obs_end = det_end + shots * obs_bytes;
    if raw.len() < obs_end {
        fail(
            3,
            format!("syndrome file truncated: got {}, need {obs_end}", raw.len()),
        );
    }
    let m_words = num_dets.div_ceil(64);
    let mut words = vec![0u64; shots * m_words];
    let det_slice = &raw[24..det_end];
    for s in 0..shots {
        let src = &det_slice[s * det_bytes..(s + 1) * det_bytes];
        let dst = &mut words[s * m_words..(s + 1) * m_words];
        for (b_idx, &byte) in src.iter().enumerate() {
            dst[b_idx / 8] |= u64::from(byte) << ((b_idx % 8) * 8);
        }
    }
    let detectors = PackedShots::from_shot_major(words, shots, num_dets);
    let obs = raw[det_end..obs_end].to_vec();
    (detectors, obs, shots, num_dets, num_obs)
}

fn run_qec_sample(args: &ExecArgs, text: &str) {
    let build_start = Instant::now();
    let mut program = QecProgram::from_stim(text)
        .unwrap_or_else(|err| fail(3, format!("failed to parse Stim QEC circuit: {err}")));
    program.set_options(QecOptions {
        shots: args.shots,
        seed: SIM_SEED,
        chunk_size: Some(4096),
        keep_measurements: false,
        ..QecOptions::default()
    });
    let build_ms = build_start.elapsed().as_secs_f64() * 1000.0;
    let keys = read_keys(args.keys.as_deref());
    let num_dets = program.num_detectors();
    let num_obs = program.num_observables();
    enum QecKey {
        Obs(usize),
        Det(usize),
    }
    let parsed_keys: Vec<(&str, QecKey)> = keys
        .iter()
        .map(|key| {
            if let Some(rest) = key.strip_prefix("obs") {
                let idx = parse_index(rest);
                if idx >= num_obs {
                    fail(
                        3,
                        format!("observable index {idx} out of range ({num_obs})"),
                    );
                }
                (key.as_str(), QecKey::Obs(idx))
            } else if let Some(rest) = key.strip_prefix('d') {
                let idx = parse_index(rest);
                if idx >= num_dets {
                    fail(3, format!("detector index {idx} out of range ({num_dets})"));
                }
                (key.as_str(), QecKey::Det(idx))
            } else {
                fail(3, format!("unknown QEC statistic key `{key}`"));
            }
        })
        .collect();

    let meta = ReportMeta {
        num_qubits: program.num_qubits(),
        num_operations: program.ops().len(),
        build_ms,
        plan_median_us: None,
        plan: "QecCompiledSampler".to_string(),
        info: RunInfo::fixed(
            "QecCompiledSampler",
            "compile_sampler",
            "CompiledQec",
            "Exact",
        ),
    };
    measure_and_report(
        args,
        meta,
        |_| {},
        || {
            let start = Instant::now();
            let mut sampler = program
                .compile_sampler()
                .unwrap_or_else(|err| fail(4, format!("QEC compile error: {err}")));
            let result = sampler
                .sample(args.shots, Some(SIM_SEED))
                .unwrap_or_else(|err| fail(4, format!("QEC sample error: {err}")));
            let ms = start.elapsed().as_secs_f64() * 1000.0;

            let dets = result.detectors.to_meas_major();
            let mut out = format!("shots {}\n", result.total_shots);
            for &(key, ref kind) in &parsed_keys {
                let count: u64 = match *kind {
                    QecKey::Obs(idx) => *result.logical_errors.get(idx).unwrap_or_else(|| {
                        fail(3, format!("observable index {idx} missing from result"))
                    }),
                    QecKey::Det(idx) => dets
                        .meas_words(idx)
                        .iter()
                        .map(|w| u64::from(w.count_ones()))
                        .sum(),
                };
                let _ = writeln!(out, "{key} {count}");
            }
            (Output::Text(out), None, ms)
        },
    );
}

fn run_qec_decode(args: &ExecArgs, text: &str) {
    let syn_path = args
        .keys
        .as_deref()
        .unwrap_or_else(|| fail(1, "qec_decode needs --keys SYNDROMES_PATH"));
    let (detectors, obs_bytes, shots, num_dets, num_obs) = read_syndrome_batch(syn_path);
    let obs_stride = num_obs.div_ceil(8).max(1);

    let build_start = Instant::now();
    let model = DetectorErrorModel::from_text(text)
        .unwrap_or_else(|err| fail(3, format!("failed to parse DEM: {err}")))
        .decompose_graphlike()
        .unwrap_or_else(|err| fail(3, format!("failed to decompose DEM: {err}")));
    enum Decoder {
        Mwpm(MatchingDecoder),
        Uf(UnionFindDecoder),
    }
    let (decoder, label, exactness) = match args.backend.as_str() {
        "auto" | "mwpm" => (
            Decoder::Mwpm(
                MatchingDecoder::from_model(&model)
                    .unwrap_or_else(|err| fail(4, format!("MWPM build error: {err}"))),
            ),
            "MatchingDecoder",
            "Exact",
        ),
        "uf" => (
            Decoder::Uf(
                UnionFindDecoder::from_model(&model)
                    .unwrap_or_else(|err| fail(4, format!("UnionFind build error: {err}"))),
            ),
            "UnionFindDecoder",
            "Approximate",
        ),
        other => fail(2, format!("unknown decoder backend `{other}` (mwpm, uf)")),
    };
    let build_ms = build_start.elapsed().as_secs_f64() * 1000.0;

    let meta = ReportMeta {
        num_qubits: num_dets,
        num_operations: model.num_mechanisms(),
        build_ms,
        plan_median_us: None,
        plan: label.to_string(),
        info: RunInfo::fixed(label, "decode_packed", label, exactness),
    };
    measure_and_report(
        args,
        meta,
        |_| {},
        || {
            let start = Instant::now();
            let predicted = match &decoder {
                Decoder::Mwpm(d) => d.decode_packed(&detectors),
                Decoder::Uf(d) => d.decode_packed(&detectors),
            }
            .unwrap_or_else(|err| fail(4, format!("decode error: {err}")));
            let ms = start.elapsed().as_secs_f64() * 1000.0;

            let mut logical_errors: u64 = 0;
            let mut pred_flips: u64 = 0;
            for s in 0..shots {
                let mut mismatch = false;
                for o in 0..num_obs {
                    let pred = predicted.get_bit(s, o);
                    if pred {
                        pred_flips += 1;
                    }
                    let actual = (obs_bytes[s * obs_stride + (o / 8)] >> (o % 8)) & 1 != 0;
                    if pred != actual {
                        mismatch = true;
                    }
                }
                if mismatch {
                    logical_errors += 1;
                }
            }
            let out = format!(
                "shots {shots}\nlogical_errors {logical_errors}\npred_flips {pred_flips}\n"
            );
            (Output::Text(out), None, ms)
        },
    );
}

fn read_variational_sidecar(path: &str, n: usize) -> (PauliObservable, Vec<Vec<f64>>) {
    let text = std::fs::read_to_string(path).unwrap_or_else(|err| {
        fail(
            3,
            format!("failed to read variational sidecar `{path}`: {err}"),
        )
    });
    let mut terms: Vec<(f64, Vec<PauliTerm>)> = Vec::new();
    let mut points: Vec<Vec<f64>> = Vec::new();
    for line in text.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        match parts.as_slice() {
            [] => {}
            ["term", coeff, factors @ ..] => {
                let c = parse_angle(coeff);
                let mut paulis = Vec::with_capacity(factors.len());
                for tok in factors {
                    let Some(axis) = tok.chars().next() else {
                        fail(3, "empty Pauli token");
                    };
                    let q = parse_index(&tok[axis.len_utf8()..]);
                    if q >= n {
                        fail(
                            3,
                            format!("observable qubit {q} out of range for {n} qubits"),
                        );
                    }
                    let term = match axis {
                        'X' | 'x' => PauliTerm::x(q),
                        'Y' | 'y' => PauliTerm::y(q),
                        'Z' | 'z' => PauliTerm::z(q),
                        _ => fail(3, format!("bad Pauli term `{tok}`")),
                    };
                    paulis.push(term);
                }
                terms.push((c, paulis));
            }
            ["point", vals @ ..] => {
                points.push(vals.iter().map(|v| parse_angle(v)).collect());
            }
            _ => fail(3, format!("unknown variational sidecar line `{line}`")),
        }
    }
    let observable = PauliObservable::from_terms(terms)
        .unwrap_or_else(|err| fail(3, format!("invalid Hamiltonian: {err}")));
    (observable, points)
}

fn run_variational(args: &ExecArgs, text: &str) {
    let sidecar_path = args
        .keys
        .as_deref()
        .unwrap_or_else(|| fail(1, "grad/sweep mode needs --keys SIDECAR_PATH"));
    let build_start = Instant::now();
    let (circuit, noise) = parse_gate_list_and_noise(text);
    if noise.is_some() {
        fail(3, "grad/sweep mode does not support noise directives");
    }
    let num_qubits = circuit.num_qubits;
    let num_operations = circuit.instructions.len();
    let initial_angles: Vec<f64> = circuit
        .instructions
        .iter()
        .filter_map(|inst| match inst {
            Instruction::Gate {
                gate: Gate::Rx(a) | Gate::Ry(a) | Gate::Rz(a) | Gate::Rzz(a),
                ..
            } => Some(*a),
            _ => None,
        })
        .collect();
    let params = Parameters::all_rotations(&circuit);
    let kind = parse_backend(&args.backend);
    let (observable, points) = read_variational_sidecar(sidecar_path, num_qubits);
    let mut prepared = PreparedCircuit::with_backend(circuit, params, kind)
        .unwrap_or_else(|err| fail(4, format!("prepared circuit error: {err}")));
    let build_ms = build_start.elapsed().as_secs_f64() * 1000.0;

    let route = if args.mode == "grad" {
        "expectation_gradient"
    } else {
        "observable_expectation_many"
    };
    let meta = ReportMeta {
        num_qubits,
        num_operations,
        build_ms,
        plan_median_us: None,
        plan: "PreparedCircuit".to_string(),
        info: RunInfo::fixed("PreparedCircuit", route, "PreparedCircuit", "Exact"),
    };
    measure_and_report(
        args,
        meta,
        |_| {},
        || {
            if args.mode == "grad" {
                let start = Instant::now();
                let res = prepared
                    .expectation_gradient(&initial_angles, &observable, SIM_SEED)
                    .unwrap_or_else(|err| fail(4, format!("gradient error: {err}")));
                let ms = start.elapsed().as_secs_f64() * 1000.0;
                let keys: Vec<String> = std::iter::once("value".to_string())
                    .chain((0..res.gradient.len()).map(|i| format!("g{i}")))
                    .collect();
                let mut vals = Vec::with_capacity(1 + res.gradient.len());
                vals.push(res.value);
                vals.extend_from_slice(&res.gradient);
                (Output::Text(values_text(&keys, &vals)), None, ms)
            } else {
                let start = Instant::now();
                let results = prepared
                    .observable_expectation_many(&points, &observable, SIM_SEED)
                    .unwrap_or_else(|err| fail(4, format!("sweep error: {err}")));
                let ms = start.elapsed().as_secs_f64() * 1000.0;
                let keys: Vec<String> = (0..results.len()).map(|i| format!("e{i}")).collect();
                let vals: Vec<f64> = results.iter().map(|r| r.mean).collect();
                (Output::Text(values_text(&keys, &vals)), None, ms)
            }
        },
    );
}

fn run_exec(args: &[String]) {
    let args = parse_exec_args(args);
    let text = read_stdin();
    match args.mode.as_str() {
        "qec_sample" => return run_qec_sample(&args, &text),
        "qec_decode" => return run_qec_decode(&args, &text),
        "grad" | "sweep" => return run_variational(&args, &text),
        _ => {}
    }

    let build_start = Instant::now();
    let (circuit, noise) = parse_gate_list_and_noise(&text);
    let build_ms = build_start.elapsed().as_secs_f64() * 1000.0;
    let kind = parse_backend(&args.backend);

    let keys = match args.mode.as_str() {
        "expval" | "stats" => read_keys(args.keys.as_deref()),
        "probs" | "counts" => Vec::new(),
        other => fail(
            1,
            format!(
                "unknown mode {other} (probs, counts, expval, stats, qec_sample, qec_decode, grad, sweep)"
            ),
        ),
    };
    let observables: Vec<Vec<PauliTerm>> = if args.mode == "expval" {
        keys.iter()
            .map(|k| z_observable(k, circuit.num_qubits))
            .collect()
    } else {
        Vec::new()
    };
    let stat_rows: Vec<Vec<usize>> = if args.mode == "stats" {
        if !matches!(kind, BackendKind::Auto) {
            fail(
                1,
                "stats mode samples through compile_measurements; pass --backend auto",
            );
        }
        let record_of_bit: HashMap<usize, usize> = circuit
            .measurement_map()
            .into_iter()
            .enumerate()
            .map(|(record, (_, bit))| (bit, record))
            .collect();
        keys.iter()
            .map(|k| stat_records(k, &record_of_bit))
            .collect()
    } else {
        Vec::new()
    };
    let query = match args.mode.as_str() {
        "probs" => Some(Query::Run),
        "counts" => Some(Query::Counts(args.shots)),
        "expval" => Some(Query::Expectation(&observables)),
        _ => None,
    };

    let meta = ReportMeta {
        num_qubits: circuit.num_qubits,
        num_operations: circuit.instructions.len(),
        build_ms,
        plan_median_us: None,
        plan: "compile_measurements, no dispatch".to_string(),
        info: RunInfo::fixed(
            "CompiledStabilizer",
            "compile_measurements",
            "CompiledSampler",
            "Exact",
        ),
    };
    measure_and_report(
        &args,
        meta,
        |meta| {
            let Some(query) = query else {
                return;
            };
            let mut plan_us: Vec<f64> = Vec::with_capacity(PLAN_REPS);
            for _ in 0..PLAN_REPS {
                let start = Instant::now();
                let plan = build_sim(&circuit, kind.clone(), noise.as_ref()).plan(query);
                plan_us.push(start.elapsed().as_secs_f64() * 1e6);
                meta.plan = match plan {
                    Ok(plan) => format!("{:?} via {:?}", plan.backend, plan.rule),
                    Err(err) => format!("plan error: {err}"),
                };
            }
            plan_us.sort_by(f64::total_cmp);
            meta.plan_median_us = plan_us.get(plan_us.len() / 2).copied();
        },
        || match args.mode.as_str() {
            "probs" => {
                let start = Instant::now();
                let (probs, meta) = dense_probabilities_on(&circuit, kind.clone(), noise.as_ref());
                let ms = start.elapsed().as_secs_f64() * 1000.0;
                (
                    Output::Probs(probs),
                    Some(RunInfo::from_metadata(&meta)),
                    ms,
                )
            }
            "counts" => {
                let start = Instant::now();
                let (counts, meta) =
                    sample_counts_on(&circuit, kind.clone(), noise.as_ref(), args.shots);
                let ms = start.elapsed().as_secs_f64() * 1000.0;
                (
                    Output::Text(counts_text(&counts)),
                    Some(RunInfo::from_metadata(&meta)),
                    ms,
                )
            }
            "expval" => {
                let start = Instant::now();
                let result = build_sim(&circuit, kind.clone(), noise.as_ref())
                    .expectation_values_reported(&observables)
                    .unwrap_or_else(|err| fail(4, format!("simulation error: {err}")));
                let ms = start.elapsed().as_secs_f64() * 1000.0;
                (
                    Output::Text(values_text(&keys, &result.values)),
                    Some(RunInfo::from_metadata(&result.metadata)),
                    ms,
                )
            }
            _ => {
                let measurements = circuit.measurement_map().len().max(1);
                let chunk = (STATS_CHUNK_BYTES * 8 / measurements / 64).max(1) * 64;
                let mut totals = vec![0u64; stat_rows.len()];
                let start = Instant::now();
                let mut sampler = compile_measurements(&circuit, SIM_SEED)
                    .unwrap_or_else(|err| fail(4, format!("simulation error: {err}")));
                let mut ms = start.elapsed().as_secs_f64() * 1000.0;
                let mut left = args.shots;
                while left > 0 {
                    let take = left.min(chunk);
                    let start = Instant::now();
                    let packed = sampler
                        .try_sample_bulk_packed(take)
                        .unwrap_or_else(|err| fail(4, format!("simulation error: {err}")));
                    ms += start.elapsed().as_secs_f64() * 1000.0;
                    reduce_stats(&packed, &stat_rows, &mut totals);
                    left -= take;
                }
                let mut out = format!("shots {}\n", args.shots);
                for (key, total) in keys.iter().zip(&totals) {
                    let _ = writeln!(out, "{key} {total}");
                }
                (Output::Text(out), None, ms)
            }
        },
    );
}

/// Instruction counts before and after the fusion pass the statevector runs,
/// by gate kind: the number of passes over the state each circuit costs.
fn run_fusion() {
    let (circuit, _) = parse_gate_list_and_noise(&read_stdin());
    let fused = prism_q::circuit::fusion::fuse_circuit(&circuit, true);
    let mut kinds: BTreeMap<String, usize> = BTreeMap::new();
    for inst in &fused.instructions {
        let name = match inst {
            Instruction::Gate { gate, .. } => {
                let text = format!("{gate:?}");
                text.split(['(', ' ', '{']).next().unwrap_or("").to_string()
            }
            other => {
                let text = format!("{other:?}");
                text.split([' ', '{']).next().unwrap_or("").to_string()
            }
        };
        *kinds.entry(name).or_default() += 1;
    }
    let kinds = kinds
        .iter()
        .map(|(k, v)| format!("{}:{v}", json_str(k)))
        .collect::<Vec<_>>()
        .join(",");
    println!(
        "{{\"num_qubits\":{},\"input_instructions\":{},\"fused_instructions\":{},\"kinds\":{{{kinds}}}}}",
        circuit.num_qubits,
        circuit.instructions.len(),
        fused.instructions.len()
    );
}

fn usage() -> ! {
    fail(
        1,
        "Usage: compare_runner export <ghz|qft|hea|qv> <qubits> [seed]\n\
         \x20      compare_runner exec --mode probs|counts|expval|stats|qec_sample|qec_decode|grad|sweep\n\
         \x20                          [--shots S] [--iterations K] [--out PATH] [--backend NAME]\n\
         \x20                          [--budget-ms B] [--min-iterations M] [--keys PATH]\n\
         \x20      compare_runner fusion                   (gate list on stdin)\n\
         \x20      compare_runner version",
    )
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("version") => println!(
            "{{\"simulator\":\"prismq\",\"version\":\"{}\"}}",
            env!("PRISM_Q_VERSION")
        ),
        Some("export") if args.len() == 4 || args.len() == 5 => {
            let n: usize = args[3].parse().unwrap_or_else(|_| usage());
            let seed = match args.get(4) {
                Some(s) => {
                    let s = s.trim_start_matches("0x").replace('_', "");
                    u64::from_str_radix(&s, 16).unwrap_or_else(|_| usage())
                }
                None => CIRCUIT_SEED,
            };
            export(&args[2], n, seed);
        }
        Some("exec") => run_exec(&args[2..]),
        Some("fusion") => run_fusion(),
        _ => usage(),
    }
}
