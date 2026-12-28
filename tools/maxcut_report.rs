//! MaxCut pipeline on one graph: outputs, stage times, ablations and solution quality.
//!
//! Every row goes to stdout as one JSON object. Times are in milliseconds, and nothing here
//! gates a change.
//!
//! ```text
//! cargo run -p prism-q-tools --release --bin maxcut_report -- solve GRAPH.csv OUTDIR [RESTARTS]
//! cargo run -p prism-q-tools --release --bin maxcut_report -- stages GRAPH.csv [REPEATS]
//! cargo run -p prism-q-tools --release --bin maxcut_report -- ablation GRAPH.csv [REPEATS]
//! cargo run -p prism-q-tools --release --bin maxcut_report -- quality VERTICES GRAPHS SEEDS SECONDS
//! ```

use std::error::Error;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::time::{Duration, Instant};

use prism_q::circuits::maxcut_qaoa_circuit;
use prism_q::engines::chronos::{
    ChronosOptions, ChronosRoute, ChronosWorkspace, CompiledChronos, QaoaCircuit,
};
use prism_q::graphs::Graph;
use prism_q::optimization::{
    CandidateHistory, ClassicalStart, CutBound, MaxCut, MaxCutOptions, MaxCutSolution,
    SearchSchedule, SpectralCertificate, SpectralOptions, cubic_cut_bound, improve_cuts,
    random_starts, spectral_starts, verify_cut,
};

type Outcome<T = ()> = Result<T, Box<dyn Error>>;

/// Angles of the reference run this report reproduces. A depth below five takes a prefix,
/// which is not optimal for that depth.
const BETA: [f64; 5] = [0.52, 0.42, 0.29, 0.17, 0.11];
const GAMMA: [f64; 5] = [0.38, 0.58, 0.76, 0.89, 0.98];
/// Angles that gradient ascent reached at depth five on the same graph, where the mean cut
/// is 0.8364 of the edges and not 0.8208.
const TUNED_BETA: [f64; 5] = [0.632, 0.523, 0.390, 0.276, 0.149];
const TUNED_GAMMA: [f64; 5] = [0.359, 0.706, 0.822, 1.005, 1.155];
const DEPTH: usize = 5;
const SEED: u64 = 105;

fn main() -> Outcome {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    row("host", |r| {
        r.int("threads", threads())
            .text("os", std::env::consts::OS)
            .text("arch", std::env::consts::ARCH)
            .flag("debug_assertions", cfg!(debug_assertions));
    });
    match args[..] {
        ["solve", graph, outdir] => solve(&read(graph)?, Path::new(outdir), None)?,
        ["solve", graph, outdir, restarts] => {
            solve(&read(graph)?, Path::new(outdir), Some(restarts.parse()?))?;
        }
        ["starts", graph, restarts, seeds] => {
            long_searches(&read(graph)?, restarts.parse()?, seeds.parse()?)?;
        }
        ["stages", graph] => stages(&fs::read_to_string(graph)?, 7)?,
        ["stages", graph, repeats] => stages(&fs::read_to_string(graph)?, repeats.parse()?)?,
        ["ablation", graph] => ablation(&read(graph)?, 5)?,
        ["ablation", graph, repeats] => ablation(&read(graph)?, repeats.parse()?)?,
        ["quality", n, graphs, seeds, seconds] => quality(
            n.parse()?,
            graphs.parse()?,
            seeds.parse()?,
            Duration::try_from_secs_f64(seconds.parse()?)?,
        )?,
        _ => {
            return Err(
                "expected solve, starts, stages, ablation or quality with its arguments".into(),
            );
        }
    }
    row("process", |r| {
        r.float(
            "peak_rss_mib",
            peak_rss().map(|b| b as f64 / (1 << 20) as f64),
        );
    });
    Ok(())
}

fn read(path: &str) -> Outcome<Graph> {
    Ok(Graph::from_csv(&fs::read_to_string(path)?, None)?)
}

/// One JSON object under construction.
struct Row(String);

impl Row {
    fn key(&mut self, name: &str) -> &mut Self {
        write!(self.0, ",\"{name}\":").unwrap();
        self
    }

    fn int(&mut self, name: &str, value: impl std::fmt::Display) -> &mut Self {
        write!(self.key(name).0, "{value}").unwrap();
        self
    }

    fn flag(&mut self, name: &str, value: bool) -> &mut Self {
        self.int(name, value)
    }

    fn float(&mut self, name: &str, value: Option<f64>) -> &mut Self {
        match value.filter(|v| v.is_finite()) {
            Some(value) => write!(self.key(name).0, "{value:?}").unwrap(),
            None => self.key(name).0.push_str("null"),
        }
        self
    }

    fn text(&mut self, name: &str, value: &str) -> &mut Self {
        write!(self.key(name).0, "{value:?}").unwrap();
        self
    }

    fn list<T: std::fmt::Debug>(&mut self, name: &str, value: &[T]) -> &mut Self {
        write!(self.key(name).0, "{value:?}").unwrap();
        self
    }

    fn time(&mut self, name: &str, value: Duration) -> &mut Self {
        self.float(name, Some(ms(value)))
    }
}

fn row(kind: &str, fill: impl FnOnce(&mut Row)) {
    let mut row = Row(format!("{{\"row\":{kind:?}"));
    fill(&mut row);
    println!("{}}}", row.0);
}

fn ms(time: Duration) -> f64 {
    time.as_secs_f64() * 1e3
}

fn timed<T>(run: impl FnOnce() -> T) -> (T, Duration) {
    let clock = Instant::now();
    let out = run();
    (out, clock.elapsed())
}

/// Repeated times of one stage, printed as a row with their spread.
#[derive(Default)]
struct Samples(Vec<f64>);

impl Samples {
    fn push(&mut self, time: Duration) {
        self.0.push(ms(time));
    }

    fn print(mut self, stage: &str) {
        self.0.sort_by(f64::total_cmp);
        let times = &self.0;
        let mean = times.iter().sum::<f64>() / times.len() as f64;
        let spread = times.iter().map(|t| (t - mean).powi(2)).sum::<f64>();
        row("stage", |r| {
            r.text("stage", stage)
                .int("repeats", times.len())
                .float("p50_ms", times.get(times.len() / 2).copied())
                .float("min_ms", times.first().copied())
                .float("max_ms", times.last().copied())
                .float("std_ms", Some((spread / times.len() as f64).sqrt()));
        });
    }
}

fn solution_row(kind: &str, label: &str, total: Duration, s: &MaxCutSolution) {
    let best = |stage: fn(&CandidateHistory) -> Option<u64>| {
        s.search.candidates.iter().filter_map(stage).max()
    };
    let trajectory: Vec<u64> = [
        best(|c| Some(c.initial)),
        best(|c| Some(c.greedy)),
        best(|c| c.annealed),
        best(|c| c.forest),
        best(|c| c.restarted),
    ]
    .into_iter()
    .flatten()
    .collect();
    row(kind, |r| {
        r.text("method", label)
            .int("cut", s.cut_size)
            .list("best_after_each_stage", &trajectory)
            .int("winner", s.search.winner)
            .int("seed", s.search.seed)
            .float("expected_cut", s.expected_cut)
            .time("total_ms", total)
            .time("correlations_ms", s.timings.correlations)
            .time("starts_ms", s.timings.starts)
            .time("search_ms", s.timings.search);
    });
}

/// Every kind of start under one long schedule and the same seeds.
fn long_searches(graph: &Graph, restarts: usize, seeds: u64) -> Outcome {
    let problem = MaxCut::new(graph.clone())?;
    let mut solver = problem.clone().compile(DEPTH, &ChronosOptions::default())?;
    for seed in SEED..SEED + seeds {
        let mut options = MaxCutOptions::default().with_seed(seed);
        options.schedule.restarts = restarts;
        let run = |method: &str, solve: &mut dyn FnMut() -> Outcome<MaxCutSolution>| {
            let (solution, time) = timed(solve);
            solution_row("long", method, time, &solution?);
            Outcome::Ok(())
        };
        run(
            "chronos",
            &mut || Ok(solver.solve(&BETA, &GAMMA, &options)?),
        )?;
        run("chronos, tuned angles", &mut || {
            Ok(solver.solve(&TUNED_BETA, &TUNED_GAMMA, &options)?)
        })?;
        for (method, start) in [
            ("spectral", ClassicalStart::Spectral),
            ("random", ClassicalStart::Random),
        ] {
            run(
                method,
                &mut || Ok(problem.solve_classical(start, &options)?),
            )?;
        }
    }
    Ok(())
}

fn solve(graph: &Graph, outdir: &Path, restarts: Option<usize>) -> Outcome {
    fs::create_dir_all(outdir)?;
    let mut options = MaxCutOptions::default().with_seed(SEED).with_upper_bound();
    if let Some(restarts) = restarts {
        options.schedule.restarts = restarts;
    }
    let problem = MaxCut::new(graph.clone())?;
    let clock = Instant::now();
    let mut solver = problem.compile(DEPTH, &ChronosOptions::default())?;
    let compile = clock.elapsed();
    let solution = solver.solve(&BETA, &GAMMA, &options)?;
    let total = clock.elapsed();
    let uncut = verify_cut(graph, &solution.assignment, solution.cut_size)?;
    solution_row("solution", "chronos", total, &solution);

    fs::write(outdir.join("candidate.csv"), solution.assignment.to_csv())?;
    let correlations = solution.correlations.as_ref().expect("a QAOA start");
    let mut csv = String::from("u,v,p_cut\n");
    for (&(u, v), p) in graph.edges().iter().zip(correlations.cut_probabilities()) {
        writeln!(csv, "{u},{v},{p:?}")?;
    }
    fs::write(outdir.join("edge_probs.csv"), csv)?;
    let ones = solution
        .assignment
        .sides()
        .iter()
        .filter(|&&s| s == 1)
        .count();
    let report = solver.report();
    row("summary", |r| {
        r.int("cut", solution.cut_size)
            .int("uncut", uncut)
            .list("sides", &[graph.num_vertices() - ones, ones])
            .int("upper_bound", solution.upper_bound())
            .float("guaranteed_ratio", Some(solution.guaranteed_ratio()))
            .flag("proven_optimal", solution.is_proven_optimal())
            .int("seed", solution.search.seed)
            .text("termination", &format!("{:?}", solution.termination()))
            .time("compile_ms", compile)
            .int("evaluations", report.evaluations)
            .list("cycle_ranks", &report.cycle_ranks)
            .float("imaginary_residual", Some(correlations.imaginary_residual));
    });
    match &solution.bound {
        Some(CutBound::Certified(c)) => {
            c.verify(graph)?;
            let json = format!(
                "{{\n  \"num_vertices\": {},\n  \"degree\": {},\n  \"trace\": \"{}\",\n  \
                 \"r_numerator\": {},\n  \"r_denominator\": {},\n  \"bound\": {}\n}}\n",
                c.num_vertices, c.degree, c.trace, c.r_numerator, c.r_denominator, c.bound
            );
            fs::write(outdir.join("certificate.json"), json)?;
        }
        Some(CutBound::NotAvailable(reason)) => row("bound", |r| {
            r.text("not_available", reason);
        }),
        None => {}
    }
    Ok(())
}

fn stages(text: &str, repeats: usize) -> Outcome {
    let chronos = ChronosOptions::default();
    let mut samples: Vec<(&str, Samples)> = Vec::new();
    let mut add = |stage: &'static str, time: Duration| match samples
        .iter_mut()
        .find(|(name, _)| *name == stage)
    {
        Some((_, s)) => s.push(time),
        None => samples.push((stage, Samples(vec![ms(time)]))),
    };
    let certificate_degree = SpectralCertificate::DEFAULT_DEGREE;
    for _ in 0..repeats {
        let (graph, time) = timed(|| Graph::from_csv(text, None));
        let graph = graph?;
        add("graph construction", time);
        let (circuit, time) = timed(|| maxcut_qaoa_circuit(&graph, &BETA, &GAMMA));
        add("circuit construction", time);
        let (found, time) = timed(|| QaoaCircuit::recognize(&circuit));
        found?;
        add("circuit recognition", time);

        let (compiled, time) = timed(|| CompiledChronos::compile(&graph, DEPTH, &chronos));
        let compiled = compiled?;
        add("compile", time);
        add("compile: neighborhoods", compiled.report().extraction_time);
        add("compile: canonicalization", compiled.report().grouping_time);
        add(
            "compile: contraction orders",
            compiled.report().planning_time,
        );
        let (same, time) = timed(|| compiled.recompile(&graph));
        same?;
        add("recompile, every cone known", time);

        let mut workspace = ChronosWorkspace::default();
        let mut correlations = None;
        for stage in ["correlations, cold", "correlations, warm"] {
            let (out, time) = timed(|| compiled.evaluate_with(&BETA, &GAMMA, &mut workspace));
            correlations = Some(out?);
            add(stage, time);
        }
        let zz = correlations.expect("evaluated above").zz;
        let (out, time) = timed(|| compiled.expected_cut_and_gradient(&BETA, &GAMMA));
        out?;
        add("gradient", time);

        let spectral = SpectralOptions {
            seed: SEED,
            ..SpectralOptions::default()
        };
        let (starts, time) = timed(|| spectral_starts(&graph, &zz, &spectral));
        let starts = starts?.assignments;
        add("eigenvectors and rounding", time);
        let schedule = SearchSchedule {
            seed: SEED,
            ..SearchSchedule::default()
        };
        let (found, time) = timed(|| improve_cuts(&graph, &starts, &schedule));
        let found = found?;
        add("search from frozen starts", time);
        add("search: greedy", found.timings.greedy);
        add("search: annealing", found.timings.annealing);
        add("search: forest updates", found.timings.forest);
        add("search: restarts", found.timings.restarts);
        let (checked, time) = timed(|| verify_cut(&graph, &found.best, found.cut_size));
        checked?;
        add("verification", time);
        let (bound, time) = timed(|| cubic_cut_bound(&graph, certificate_degree));
        add("upper bound", time);
        std::hint::black_box(bound);

        let (solved, time) = timed(|| -> Outcome<MaxCutSolution> {
            let problem = MaxCut::new(Graph::from_csv(text, None)?)?;
            let mut solver = problem.compile(DEPTH, &chronos)?;
            Ok(solver.solve(&BETA, &GAMMA, &MaxCutOptions::default().with_seed(SEED))?)
        });
        solved?;
        add("whole pipeline without the bound", time);
    }
    for (stage, s) in samples {
        s.print(stage);
    }
    Ok(())
}

fn ablation(graph: &Graph, repeats: usize) -> Outcome {
    let full = ChronosOptions::default;
    let variants: [(&str, usize, ChronosOptions); 9] = [
        ("full", 5, full()),
        ("no grouping", 5, full().with_group_cones(false)),
        ("one contraction order", 5, full().with_order_restarts(1)),
        ("parity route", 5, full().with_route(ChronosRoute::Parity)),
        (
            "parity route, no grouping",
            3,
            full()
                .with_route(ChronosRoute::Parity)
                .with_group_cones(false),
        ),
        (
            "quotient propagation on cones",
            3,
            full().with_route(ChronosRoute::Quotient),
        ),
        (
            "quotient propagation, no grouping",
            2,
            full()
                .with_route(ChronosRoute::Quotient)
                .with_group_cones(false),
        ),
        (
            "folded route, one order, no grouping",
            4,
            full()
                .with_route(ChronosRoute::Folded)
                .with_order_restarts(1)
                .with_group_cones(false),
        ),
        ("folded route", 5, full().with_route(ChronosRoute::Folded)),
    ];
    for depth in 1..=DEPTH {
        let (beta, gamma) = (&BETA[..depth], &GAMMA[..depth]);
        let reference = CompiledChronos::compile(graph, depth, &full())?.evaluate(beta, gamma)?;
        for (name, deepest, options) in &variants {
            if depth > *deepest {
                row("ablation", |r| {
                    r.text("variant", name)
                        .int("depth", depth)
                        .text("skipped", "past the deepest setting this report runs");
                });
                continue;
            }
            let (mut compile, mut evaluate) = (Vec::new(), Vec::new());
            let mut last = None;
            for _ in 0..repeats {
                let (compiled, time) = timed(|| CompiledChronos::compile(graph, depth, options));
                let compiled = match compiled {
                    Ok(compiled) => compiled,
                    Err(err) => {
                        last = Some(Err(err.to_string()));
                        break;
                    }
                };
                compile.push(ms(time));
                let mut workspace = ChronosWorkspace::default();
                compiled.evaluate_with(beta, gamma, &mut workspace)?;
                let (out, time) = timed(|| compiled.evaluate_with(beta, gamma, &mut workspace));
                evaluate.push(ms(time));
                let error = out?
                    .zz
                    .iter()
                    .zip(&reference.zz)
                    .map(|(a, b)| (a - b).abs() / 2.0)
                    .fold(0.0, f64::max);
                last = Some(Ok((compiled.report().clone(), error)));
            }
            let median = |times: &mut Vec<f64>| {
                times.sort_by(f64::total_cmp);
                times.get(times.len() / 2).copied()
            };
            row("ablation", |r| {
                r.text("variant", name).int("depth", depth);
                match &last {
                    Some(Ok((report, error))) => {
                        r.int("repeats", compile.len())
                            .int("evaluations", report.evaluations)
                            .int("width", report.width)
                            .int("work", report.work)
                            .int("workspace_bytes", report.workspace_bytes)
                            .float("compile_p50_ms", median(&mut compile))
                            .float("evaluate_p50_ms", median(&mut evaluate))
                            .float("max_probability_error", Some(*error));
                    }
                    Some(Err(reason)) => {
                        r.text("refused", reason);
                    }
                    None => {}
                }
            });
        }
    }
    Ok(())
}

/// Cut sizes of each kind of start on seeded cubic graphs. At equal work every method runs
/// the same schedule on as many candidates. At equal time every method keeps restarting its
/// finalists until `budget`, from which compilation, correlations and eigenvectors count.
/// The search that found the tuned angles, on another graph, is not charged.
fn quality(vertices: usize, graphs: u64, seeds: u64, budget: Duration) -> Outcome {
    const METHODS: [&str; 4] = ["chronos", "chronos, tuned angles", "spectral", "random"];
    const GUIDED: usize = 2;
    let angles = [(&BETA, &GAMMA), (&TUNED_BETA, &TUNED_GAMMA)];
    let mut cuts = [const { [const { Vec::<u64>::new() }; 4] }; 2];
    for graph_seed in 0..graphs {
        let graph = Graph::random_regular(vertices, 3, graph_seed)?;
        for seed in 0..seeds {
            for (m, method) in METHODS.into_iter().enumerate() {
                for (kind, label) in ["equal_work", "equal_time"].into_iter().enumerate() {
                    let clock = Instant::now();
                    let guide = if m < GUIDED {
                        let compiled =
                            CompiledChronos::compile(&graph, DEPTH, &ChronosOptions::default())?;
                        compiled.evaluate(angles[m].0, angles[m].1)?.zz
                    } else {
                        vec![-1.0; graph.num_edges()]
                    };
                    let starts = if method == "random" {
                        random_starts(vertices, 32, seed)
                    } else {
                        let options = SpectralOptions {
                            seed,
                            ..SpectralOptions::default()
                        };
                        spectral_starts(&graph, &guide, &options)?.assignments
                    };
                    let mut schedule = SearchSchedule {
                        seed,
                        ..SearchSchedule::default()
                    };
                    if label == "equal_time" {
                        schedule.restarts = usize::MAX;
                        schedule.time_limit = Some(budget.saturating_sub(clock.elapsed()));
                    }
                    let found = improve_cuts(&graph, &starts, &schedule)?;
                    let total = clock.elapsed();
                    verify_cut(&graph, &found.best, found.cut_size)?;
                    cuts[kind][m].push(found.cut_size);
                    let mean = |pick: fn(&CandidateHistory) -> u64| {
                        let sum: u64 = found.candidates.iter().map(pick).sum();
                        sum as f64 / found.candidates.len() as f64
                    };
                    row(label, |r| {
                        r.int("graph_seed", graph_seed)
                            .int("seed", seed)
                            .text("method", method)
                            .int("cut", found.cut_size)
                            .text("termination", &format!("{:?}", found.termination))
                            .float("mean_rounded_cut", Some(mean(|c| c.initial)))
                            .float("mean_greedy_cut", Some(mean(|c| c.greedy)))
                            .float("mean_forest_cut", Some(mean(|c| c.forest.unwrap_or(0))))
                            .time("total_ms", total);
                    });
                }
            }
        }
    }
    for (kind, label) in ["equal_work", "equal_time"].into_iter().enumerate() {
        for (a, b) in (0..GUIDED).flat_map(|a| (GUIDED..METHODS.len()).map(move |b| (a, b))) {
            let lead: Vec<f64> = cuts[kind][a]
                .iter()
                .zip(&cuts[kind][b])
                .map(|(&a, &b)| a as f64 - b as f64)
                .collect();
            let count = lead.len() as f64;
            let mean = lead.iter().sum::<f64>() / count;
            // Runs on one graph are not independent, so the error is taken over graph means.
            let by_graph: Vec<f64> = lead
                .chunks(seeds as usize)
                .map(|runs| runs.iter().sum::<f64>() / runs.len() as f64)
                .collect();
            let spread = by_graph.iter().map(|d| (d - mean).powi(2)).sum::<f64>();
            let groups = by_graph.len() as f64;
            row("paired_lead", |r| {
                r.text("comparison", label)
                    .text("method", METHODS[a])
                    .text("against", METHODS[b])
                    .int("graphs", by_graph.len())
                    .int("pairs", lead.len())
                    .float("mean_lead", Some(mean))
                    .float(
                        "standard_error",
                        Some((spread / (groups - 1.0) / groups).sqrt()),
                    )
                    .int("wins", lead.iter().filter(|&&d| d > 0.0).count())
                    .int("ties", lead.iter().filter(|&&d| d == 0.0).count())
                    .int("losses", lead.iter().filter(|&&d| d < 0.0).count());
            });
        }
    }
    Ok(())
}

fn threads() -> usize {
    #[cfg(feature = "parallel")]
    return rayon::current_num_threads();
    #[cfg(not(feature = "parallel"))]
    1
}

#[cfg(windows)]
fn peak_rss() -> Option<u64> {
    #[repr(C)]
    #[derive(Default)]
    struct Counters {
        size: u32,
        page_faults: u32,
        peak_working_set: usize,
        others: [usize; 7],
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
        fn K32GetProcessMemoryInfo(
            process: *mut core::ffi::c_void,
            counters: *mut Counters,
            size: u32,
        ) -> i32;
    }
    let mut counters = Counters::default();
    let size = std::mem::size_of::<Counters>() as u32;
    counters.size = size;
    // SAFETY: the pseudo handle needs no close, and `counters` is a live, writable
    // `PROCESS_MEMORY_COUNTERS` of the size passed with it.
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, size) };
    (ok != 0).then_some(counters.peak_working_set as u64)
}

#[cfg(not(windows))]
fn peak_rss() -> Option<u64> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|l| l.starts_with("VmHWM:"))?;
    let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib * 1024)
}
