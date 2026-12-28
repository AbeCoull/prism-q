//! Quotient propagation against the other exact routes to one expectation, by workload.
//!
//! Each engine runs in a child process that is stopped after a time limit, so an engine
//! that explodes on a workload reports the limit instead of ending the report. Times are
//! the fastest of a few repeats and serve to find crossovers; they gate nothing.
//!
//! ```text
//! cargo run -p prism-q-tools --release --bin quotient_report -- [workload filter]
//! ```

use std::io::Read;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use prism_q::engines::unified_pauli::quotient::{
    CompiledPauliQuotient, PauliQuotientOptions, QuotientOrdering, run_pauli_quotient,
};
use prism_q::engines::unified_pauli::run_spd_observable_light_cone;
use prism_q::gates::Gate;
use prism_q::sim::gradient::run_expectation_gradient_shift;
use prism_q::{
    BackendKind, Circuit, Parameters, PauliObservable, PauliTerm, PreparedCircuit, circuits,
};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

const LIMIT: Duration = Duration::from_secs(8);
const SEED: u64 = 0xDEAD_BEEF;

type Workload = (Circuit, PauliObservable);

fn observable(terms: Vec<(f64, Vec<PauliTerm>)>) -> PauliObservable {
    PauliObservable::from_terms(terms).expect("a valid observable")
}

fn z_parity(n: usize) -> PauliObservable {
    observable(vec![(1.0, (0..n).map(PauliTerm::z).collect())])
}

fn zz_sum(edges: &[(usize, usize)]) -> PauliObservable {
    observable(
        edges
            .iter()
            .enumerate()
            .map(|(k, &(a, b))| {
                (
                    1.0 + 0.01 * k as f64,
                    vec![PauliTerm::z(a), PauliTerm::z(b)],
                )
            })
            .collect(),
    )
}

/// Rounds of `RXX` on neighbours, `RZ` and `RX`, read through the global Z parity.
fn chain(n: usize, rounds: usize) -> Workload {
    let mut c = Circuit::new(n, 0);
    for r in 0..rounds {
        let shift = 0.1 * r as f64;
        for q in 0..n - 1 {
            c.add_pauli_rotation(0.4 + shift, &[PauliTerm::x(q), PauliTerm::x(q + 1)]);
        }
        for q in 0..n {
            c.add_gate(Gate::Rz(0.3 + shift + 0.01 * q as f64), &[q]);
        }
        for q in 0..n {
            c.add_gate(Gate::Rx(0.7 - shift), &[q]);
        }
    }
    (c, z_parity(n))
}

fn grid_edges(rows: usize, cols: usize) -> Vec<(usize, usize)> {
    let mut edges = Vec::new();
    for r in 0..rows {
        for c in 0..cols {
            let q = r * cols + c;
            if c + 1 < cols {
                edges.push((q, q + 1));
            }
            if r + 1 < rows {
                edges.push((q, q + cols));
            }
        }
    }
    edges
}

/// Two rounds of `RXX` on a lattice, `RZ` and `RX`, read through the global Z parity.
fn lattice_parity(rows: usize, cols: usize) -> Workload {
    let n = rows * cols;
    let mut c = Circuit::new(n, 0);
    for r in 0..2 {
        let angle = 0.3 + 0.1 * r as f64;
        for (a, b) in grid_edges(rows, cols) {
            c.add_pauli_rotation(angle, &[PauliTerm::x(a), PauliTerm::x(b)]);
        }
        for q in 0..n {
            c.add_gate(Gate::Rz(0.5 - angle + 0.02 * q as f64), &[q]);
            c.add_gate(Gate::Rx(0.9 * angle), &[q]);
        }
    }
    (c, z_parity(n))
}

/// Trotter steps of the transverse field Ising model on `edges`.
fn tfim(n: usize, edges: &[(usize, usize)], steps: usize) -> Circuit {
    let mut c = Circuit::new(n, 0);
    for s in 0..steps {
        for &(a, b) in edges {
            c.add_gate(Gate::Rzz(0.21 + 0.01 * s as f64), &[a, b]);
        }
        for q in 0..n {
            c.add_gate(Gate::Rx(0.33 + 0.001 * q as f64), &[q]);
        }
    }
    c
}

fn heisenberg(n: usize, steps: usize) -> Circuit {
    let mut c = Circuit::new(n, 0);
    for q in (0..n).step_by(2) {
        c.add_gate(Gate::X, &[q]);
    }
    for _ in 0..steps {
        for start in 0..2 {
            for q in (start..n - 1).step_by(2) {
                for p in [PauliTerm::x, PauliTerm::y, PauliTerm::z] {
                    c.add_pauli_rotation(0.2, &[p(q), p(q + 1)]);
                }
            }
        }
    }
    c
}

fn qaoa(n: usize, edges: &[(usize, usize)], layers: usize, weighted: bool) -> Workload {
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::H, &[q]);
    }
    for layer in 0..layers {
        for &(a, b) in edges {
            let weight = if weighted {
                rng.random::<f64>() + 0.5
            } else {
                1.0
            };
            c.add_gate(Gate::Rzz(weight * (0.3 + 0.1 * layer as f64)), &[a, b]);
        }
        for q in 0..n {
            c.add_gate(Gate::Rx(0.7 - 0.1 * layer as f64), &[q]);
        }
    }
    (c, zz_sum(edges))
}

fn petersen() -> Vec<(usize, usize)> {
    (0..5)
        .flat_map(|i| [(i, (i + 1) % 5), (i, i + 5), (i + 5, (i + 2) % 5 + 5)])
        .collect()
}

fn ring(n: usize) -> Vec<(usize, usize)> {
    (0..n).map(|q| (q, (q + 1) % n)).collect()
}

fn cubic(n: usize) -> Vec<(usize, usize)> {
    let mut edges = ring(n);
    edges.extend((0..n / 2).map(|q| (q, q + n / 2)));
    edges
}

/// Evolution under seeded strings of the Jordan-Wigner image of a two-body operator.
fn fermion(n: usize, terms: usize) -> Workload {
    let mut c = Circuit::new(n, 0);
    for q in 0..n / 2 {
        c.add_gate(Gate::X, &[q]);
    }
    for (weight, factors) in circuits::jordan_wigner_hamiltonian(n, terms, SEED) {
        if !factors.is_empty() {
            c.add_pauli_rotation(0.3 * weight, &factors);
        }
    }
    (c, observable(vec![(1.0, vec![PauliTerm::z(0)])]))
}

/// Rotations about strings that cover the whole register.
fn random_strings(n: usize, rotations: usize) -> Workload {
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    let letters = [PauliTerm::x, PauliTerm::y, PauliTerm::z];
    let mut c = Circuit::new(n, 0);
    for _ in 0..rotations {
        let factors: Vec<PauliTerm> = (0..n).map(|q| letters[rng.random_range(0..3)](q)).collect();
        c.add_pauli_rotation(rng.random::<f64>() * 3.0, &factors);
    }
    (c, observable(vec![(1.0, vec![PauliTerm::z(0)])]))
}

/// Pairs prepared with even parity, each rotating one probe through that parity.
fn parity_pairs(m: usize) -> Workload {
    let mut c = Circuit::new(2 * m + 1, 0);
    c.add_gate(Gate::Rx(0.37), &[0]);
    for i in 0..m {
        c.add_pauli_rotation(0.7, &[PauliTerm::x(2 * i + 1), PauliTerm::x(2 * i + 2)]);
    }
    for i in 0..m {
        let string = [
            PauliTerm::x(0),
            PauliTerm::z(2 * i + 1),
            PauliTerm::z(2 * i + 2),
        ];
        c.add_pauli_rotation((i + 1) as f64 / 53.0, &string);
    }
    (c, observable(vec![(1.0, vec![PauliTerm::z(0)])]))
}

fn workloads() -> Vec<(String, Workload)> {
    let mut all: Vec<(String, Workload)> = Vec::new();
    let mut add = |name: &str, workload: Workload| all.push((name.into(), workload));
    for (n, rounds) in [(12, 3), (32, 3), (128, 3), (12, 6), (32, 5)] {
        add(&format!("chain_parity_{n}q_r{rounds}"), chain(n, rounds));
    }
    add("parity_pairs_12", parity_pairs(12));
    add("parity_pairs_256", parity_pairs(256));
    for (r, c, steps) in [(3, 3, 2), (3, 4, 3), (4, 5, 3), (6, 6, 3)] {
        let edges = grid_edges(r, c);
        let mid = vec![(1.0, vec![PauliTerm::z(r / 2 * c + c / 2)])];
        add(
            &format!("tfim_{r}x{c}_s{steps}"),
            (tfim(r * c, &edges, steps), observable(mid)),
        );
    }
    for (rows, cols) in [(2, 5), (2, 7), (2, 9)] {
        add(
            &format!("lattice_parity_{rows}x{cols}"),
            lattice_parity(rows, cols),
        );
    }
    let line: Vec<(usize, usize)> = (0..39).map(|q| (q, q + 1)).collect();
    add(
        "tfim_line_40q_s5",
        (
            tfim(40, &line, 5),
            observable(vec![(1.0, vec![PauliTerm::z(20)])]),
        ),
    );
    for (n, steps) in [(12, 2), (40, 2)] {
        let mid = vec![(1.0, vec![PauliTerm::z(n / 2)])];
        add(
            &format!("heisenberg_{n}q_s{steps}"),
            (heisenberg(n, steps), observable(mid)),
        );
    }
    for p in 1..=3 {
        add(
            &format!("qaoa_petersen_p{p}"),
            qaoa(10, &petersen(), p, false),
        );
    }
    add("qaoa_ring_40q_p3", qaoa(40, &ring(40), 3, false));
    add("qaoa_cubic_40q_p1", qaoa(40, &cubic(40), 1, false));
    add("qaoa_cubic_40q_p2", qaoa(40, &cubic(40), 2, false));
    add("qaoa_cubic_w_20q_p2", qaoa(20, &cubic(20), 2, true));
    let complete: Vec<_> = (0..12)
        .flat_map(|a| (a + 1..12).map(move |b| (a, b)))
        .collect();
    add("qaoa_k12_w_p1", qaoa(12, &complete, 1, true));
    add("fermion_12q_60t", fermion(12, 60));
    for (n, layers) in [(12, 1), (12, 2), (12, 4), (12, 6), (40, 2)] {
        add(
            &format!("hea_{n}q_l{layers}"),
            (
                circuits::hardware_efficient_ansatz(n, layers, SEED),
                zz_sum(&(0..n - 1).map(|q| (q, q + 1)).collect::<Vec<_>>()),
            ),
        );
    }
    add("random_strings_10q_20", random_strings(10, 20));
    add("random_strings_16q_40", random_strings(16, 40));
    all
}

/// Fastest of up to `repeats` runs, stopping once they have taken a second.
fn fastest<T>(repeats: usize, mut run: impl FnMut() -> T) -> (Duration, T) {
    let begin = Instant::now();
    let mut best = Duration::MAX;
    loop {
        let start = Instant::now();
        let out = run();
        best = best.min(start.elapsed());
        if begin.elapsed() > Duration::from_secs(1) || repeats <= 1 {
            return (best, out);
        }
        if begin.elapsed() > repeats as u32 * best {
            return (best, out);
        }
    }
}

const ENGINES: [&str; 14] = [
    "quotient original",
    "quotient auto",
    "compile original",
    "compile auto",
    "compile reused",
    "compile reused, no antiunitary",
    "spd light cone",
    "auto",
    "statevector",
    "mps 256",
    "adjoint gradient",
    "shift gradient, prepared",
    "shift gradient, once",
    "batches",
];

fn run_engine(engine: &str, (circuit, h): &Workload) -> prism_q::Result<String> {
    let params = Parameters::all_rotations(circuit);
    let values = params.values(circuit)?;
    let numeric = |ordering| -> prism_q::Result<String> {
        let options = PauliQuotientOptions::default().with_ordering(ordering);
        let (time, got) = fastest(20, || run_pauli_quotient(circuit, h, &options));
        let got = got?;
        Ok(format!(
            "{time:>10.2?}  value {:+.12}  width {} of {}, peak {}",
            got.value, got.width, got.original_width, got.peak_terms
        ))
    };
    let compile = |options: PauliQuotientOptions| -> prism_q::Result<String> {
        let (built_in, compiled) = fastest(5, || {
            CompiledPauliQuotient::compile(circuit, h, &params, &options)
        });
        let compiled = compiled?;
        let (value_time, value) = fastest(50, || compiled.eval(&values));
        let (grad_time, _) = fastest(50, || compiled.eval_and_grad(&values));
        let batch = vec![values.clone(); 256];
        let (batch_time, _) = fastest(5, || compiled.eval_many(&batch));
        let r = compiled.report();
        Ok(format!(
            "{built_in:>10.2?}  value {:+.12}  eval {value_time:.2?}, grad {grad_time:.2?}, \
             256 evals {batch_time:.2?}; width {} of {}, edges {} of {}, live {}, graph {} KiB, \
             ordering {:.2?}",
            value?,
            r.width,
            r.original_width,
            r.edges,
            r.built_edges,
            r.live_values,
            r.graph_bytes >> 10,
            r.ordering_time,
        ))
    };
    let backend = |kind: BackendKind| -> prism_q::Result<String> {
        let mut prepared = PreparedCircuit::with_backend(circuit.clone(), params.clone(), kind)?;
        let (time, got) = fastest(5, || prepared.observable_expectation(&values, h, 42));
        Ok(format!("{time:>10.2?}  value {:+.12}", got?.mean))
    };
    match engine {
        "quotient original" => numeric(QuotientOrdering::Original),
        "quotient auto" => numeric(QuotientOrdering::Auto),
        "compile original" => {
            compile(PauliQuotientOptions::default().with_ordering(QuotientOrdering::Original))
        }
        "compile auto" => compile(PauliQuotientOptions::default()),
        "compile reused" => {
            compile(PauliQuotientOptions::default().with_expected_evaluations(1000))
        }
        "compile reused, no antiunitary" => compile(
            PauliQuotientOptions::default()
                .with_expected_evaluations(1000)
                .with_antiunitary(false),
        ),
        "spd light cone" => {
            let (time, got) = fastest(5, || {
                h.terms()
                    .iter()
                    .try_fold((0.0, 0), |(sum, peak), (w, factors)| {
                        let one = run_spd_observable_light_cone(circuit, factors, 0.0, 0)?;
                        Ok::<_, prism_q::PrismError>((sum + w * one.mean, one.peak_terms.max(peak)))
                    })
            });
            let (value, terms) = got?;
            Ok(format!("{time:>10.2?}  value {value:+.12}  peak {terms}"))
        }
        "auto" => backend(BackendKind::Auto),
        "statevector" => backend(BackendKind::Statevector),
        "mps 256" => backend(BackendKind::Mps { max_bond_dim: 256 }),
        "adjoint gradient" => {
            let mut prepared = PreparedCircuit::new(circuit.clone(), params.clone())?;
            let (time, got) = fastest(5, || prepared.expectation_gradient(&values, h, 42));
            Ok(format!("{time:>10.2?}  value {:+.12}", got?.value))
        }
        "shift gradient, prepared" => {
            let mut prepared = PreparedCircuit::new(circuit.clone(), params.clone())?;
            let start = Instant::now();
            prepared.expectation_gradient_shift(&values, h, 42)?;
            let first = start.elapsed();
            let (time, got) = fastest(5, || prepared.expectation_gradient_shift(&values, h, 42));
            Ok(format!(
                "{time:>10.2?}  value {:+.12}  first call {first:.2?}",
                got?.value
            ))
        }
        "shift gradient, once" => {
            let (time, got) = fastest(10, || {
                run_expectation_gradient_shift(circuit, h, &params, 42)
            });
            Ok(format!("{time:>10.2?}  value {:+.12}", got?.value))
        }
        "batches" => {
            let options = PauliQuotientOptions::default().with_expected_evaluations(1000);
            let compiled = CompiledPauliQuotient::compile(circuit, h, &params, &options)?;
            let mut out = String::from("per evaluation");
            let start = Instant::now();
            for size in [1, 4, 8, 16, 32, 64, 256, 1024] {
                if start.elapsed() > LIMIT / 4 {
                    out += &format!("  {size}: skipped for time");
                    continue;
                }
                let batch = vec![values.clone(); size];
                let (time, _) = fastest(5, || compiled.eval_many(&batch));
                let (grads, _) = fastest(5, || compiled.eval_and_grad_many(&batch));
                let each = |t: Duration| t.as_nanos() / size as u128;
                out += &format!("  {size}: {} ns, {} ns grad", each(time), each(grads));
            }
            Ok(out)
        }
        other => unreachable!("no engine is named {other}"),
    }
}

fn supervised(workload: &str, engine: &str) -> String {
    let exe = std::env::current_exe().expect("the running program has a path");
    let mut child = Command::new(exe)
        .args(["--child", workload, engine])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("the report can start itself");
    let start = Instant::now();
    loop {
        if child.try_wait().expect("the child is ours").is_some() {
            let mut out = String::new();
            let mut pipe = child.stdout.take().expect("the output is piped");
            pipe.read_to_string(&mut out).expect("the output is text");
            return if out.is_empty() {
                "crashed".into()
            } else {
                out
            };
        }
        if start.elapsed() > LIMIT {
            child.kill().expect("the child is ours");
            child.wait().expect("the child is ours");
            return format!("over {LIMIT:?}");
        }
        std::thread::sleep(Duration::from_millis(2));
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let [flag, workload, engine] = &args[..]
        && flag == "--child"
    {
        let (_, case) = workloads()
            .into_iter()
            .find(|(name, _)| name == workload)
            .expect("the parent names a known workload");
        match run_engine(engine, &case) {
            Ok(line) => print!("{line}"),
            Err(e) => print!("refused: {e}"),
        }
        return;
    }
    let filter = args.first().map_or("", String::as_str);
    let engines = args.get(1).map_or("", String::as_str);
    for (name, (circuit, h)) in workloads() {
        if !name.contains(filter) {
            continue;
        }
        println!(
            "{name}: {} qubits, {} gates, {} observable terms",
            circuit.num_qubits,
            circuit.instructions.len(),
            h.terms().len()
        );
        for engine in ENGINES.iter().filter(|e| e.contains(engines)) {
            println!("  {engine:<32}{}", supervised(&name, engine));
        }
    }
}
