//! Expectation compiled to a graph over the sines and cosines of its parameters.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use super::flag::Flagged;
use super::frame::Frame;
use super::options::{PauliQuotientOptions, PauliQuotientReport, over_limit};
use super::plan::{Stop, THOROUGH_EVALUATIONS, plan, race};
use crate::circuit::Circuit;
use crate::circuit::parameter::Parameters;
#[cfg(feature = "parallel")]
use crate::engines::unified_pauli::dag_ad::splits_evaluations;
use crate::engines::unified_pauli::dag_ad::{
    ArenaLimits, Built, DagScratch, LANES, Lanes, SharedEdges, TrigTable, ValueProgram,
    compile_flagged,
};
use crate::engines::unified_pauli::{CompiledPauliGradient, PauliDagAd};
use crate::error::{PrismError, ResourceKind, Result};
use crate::observable::{PauliObservable, validate_weighted_observable};
use crate::pauli::PauliTerm;

/// Edges a rotation the circuit's own order may build before another order is looked for.
/// Bracketed by `gradient/shift_wide` (`tfim_40q_s5` against `hea_l2_40q`).
const PROBE_EDGES_PER_STEP: usize = 32;
/// Edges the first round of competing orders may build.
const FIRST_EDGE_CAP: u64 = 1 << 14;

/// `<0^n| U(theta)^dag H U(theta) |0^n>` as a graph reused across parameter values.
///
/// Building it fixes the circuit, the observable and the parameter links. Evaluation reads
/// only the values passed in, never the template's angles, and is exact at every one of
/// them.
///
/// # Examples
///
/// ```
/// use prism_q::engines::unified_pauli::quotient::{
///     CompiledPauliQuotient, PauliQuotientOptions,
/// };
/// use prism_q::{CircuitBuilder, PauliObservable, PauliTerm};
///
/// let mut b = CircuitBuilder::new(2);
/// b.ry(0.0, 0).param(0).cx(0, 1).rx(0.0, 1).param(1);
/// let (circuit, params) = b.build_parametric();
/// let h = PauliObservable::from_terms([(1.0, vec![PauliTerm::z(1)])])?;
///
/// let compiled =
///     CompiledPauliQuotient::compile(&circuit, &h, &params, &PauliQuotientOptions::default())?;
/// let (value, gradient) = compiled.eval_and_grad(&[0.3, 0.5])?;
/// assert!((value - 0.3_f64.cos() * 0.5_f64.cos()).abs() < 1e-12);
/// assert!((gradient[0] + 0.3_f64.sin() * 0.5_f64.cos()).abs() < 1e-12);
/// # Ok::<(), prism_q::PrismError>(())
/// ```
#[derive(Debug, Clone)]
pub struct CompiledPauliQuotient {
    parts: Vec<PauliDagAd>,
    programs: Vec<ValueProgram>,
    trig: TrigTable,
    num_params: usize,
    report: PauliQuotientReport,
}

/// Buffers an evaluation fills, kept between calls to avoid allocating.
#[derive(Default)]
pub struct PauliQuotientWorkspace {
    trig: Vec<[Lanes<1>; 2]>,
    registers: Vec<Lanes<1>>,
    gradient: DagScratch,
}

/// Buffers of a batch of values.
#[derive(Default)]
struct Buffers {
    trig: Vec<[Lanes<LANES>; 2]>,
    registers: Vec<Lanes<LANES>>,
    single: PauliQuotientWorkspace,
}

/// Bindings from which one pass over every lane beats a pass each.
const MIN_LANED: usize = 4;

/// One observable term, compiled.
struct Part {
    built: Option<Built>,
    reordered: bool,
    rank: usize,
    original_width: u32,
    width: u32,
    ordering_time: Duration,
    propagation_time: Duration,
}

impl CompiledPauliQuotient {
    /// Compile `observable` over `circuit`, whose linked angles become the parameters.
    ///
    /// # Errors
    /// Rejects circuits holding anything but gates and barriers, gates with no Pauli
    /// rotation form, invalid links or observables, and compiles past a limit of `options`.
    pub fn compile(
        circuit: &Circuit,
        observable: &PauliObservable,
        params: &Parameters,
        options: &PauliQuotientOptions,
    ) -> Result<Self> {
        options.validate()?;
        params.validate(circuit)?;
        validate_weighted_observable(observable.terms(), circuit.num_qubits)?;
        let start = Instant::now();
        let frame = Frame::new(circuit, params)?;
        let num_params = params.num_slots();

        let parts = compile_parts(&frame, observable.terms(), num_params, options, None)?;
        Self::assemble(&frame, parts, num_params, options, start)
    }

    /// Compile `hamiltonian` when that writes at most `max_edges` edges, counting the orders
    /// tried and dropped, and no term passes `max_terms` strings, or `early_terms` in
    /// the first half of its steps; `None` otherwise. Bounds the search for an order too.
    /// The caller has validated the parameters and the observable.
    pub(crate) fn compile_within(
        circuit: &Circuit,
        hamiltonian: &[(f64, Vec<PauliTerm>)],
        params: &Parameters,
        max_terms: usize,
        early_terms: usize,
        max_edges: u64,
    ) -> Option<CompiledPauliGradient> {
        /// Word operations a search may spend for the price of building one edge.
        const SEARCH_WORK_PER_EDGE: u64 = 8;
        let frame = Frame::new(circuit, params).ok()?;
        let options = PauliQuotientOptions::default()
            .with_max_terms(max_terms)
            .with_max_edges(usize::try_from(max_edges).unwrap_or(usize::MAX))
            .with_search_work(max_edges.saturating_mul(SEARCH_WORK_PER_EDGE));
        let shared = SharedEdges::new(max_edges, early_terms);
        let num_params = params.num_slots();
        let parts = compile_parts(&frame, hamiltonian, num_params, &options, Some(&shared)).ok()?;
        let dags = parts.into_iter().filter_map(|part| Some(part.built?.dag));
        Some(CompiledPauliGradient::from_parts(
            dags.collect(),
            num_params,
        ))
    }

    fn assemble(
        frame: &Frame,
        parts: Vec<Part>,
        num_params: usize,
        options: &PauliQuotientOptions,
        start: Instant,
    ) -> Result<Self> {
        let mut compiled = Self {
            parts: Vec::with_capacity(parts.len()),
            programs: Vec::with_capacity(parts.len()),
            trig: TrigTable::default(),
            num_params,
            report: PauliQuotientReport {
                num_qubits: frame.num_qubits,
                num_params,
                observable_terms: parts.len(),
                rotations: frame.rotations.len(),
                ..Default::default()
            },
        };
        let report = &mut compiled.report;
        for part in parts {
            report.ordering_time += part.ordering_time;
            report.propagation_time += part.propagation_time;
            let Some(built) = part.built else {
                report.vanishing_terms += 1;
                continue;
            };
            report.reordered_terms += usize::from(part.reordered);
            report.flip_rank = report.flip_rank.max(part.rank);
            report.original_width = report.original_width.max(part.original_width);
            report.width = report.width.max(part.width);
            report.built_nodes += built.nodes;
            report.built_edges += built.edges;
            report.peak_terms = report.peak_terms.max(built.dag.peak_terms());
            report.nodes += built.dag.num_nodes();
            report.edges += built.dag.num_edges();
            let program = ValueProgram::new(&built.dag, &mut compiled.trig);
            report.live_values = report.live_values.max(program.registers());
            report.graph_bytes += built.dag.heap_bytes() + program.heap_bytes();
            let sweep = 2 * built.dag.num_nodes() * size_of::<f64>();
            report.gradient_workspace_bytes = report.gradient_workspace_bytes.max(sweep);
            compiled.programs.push(program);
            compiled.parts.push(built.dag);
        }
        report.value_workspace_bytes =
            report.live_values * size_of::<f64>() + compiled.trig.len() * 2 * size_of::<f64>();
        let (bytes, limit) = (report.gradient_workspace_bytes, options.max_workspace_bytes);
        if bytes > limit {
            let over = (ResourceKind::HostBytes, bytes, limit);
            return Err(over_limit("the compiled expectation", over));
        }
        report.compile_time = start.elapsed();
        Ok(compiled)
    }

    pub fn num_params(&self) -> usize {
        self.num_params
    }

    pub fn report(&self) -> &PauliQuotientReport {
        &self.report
    }

    /// `<H>` at `values`, one per parameter slot.
    ///
    /// # Errors
    /// Rejects a wrong number of values and values that are not finite.
    pub fn eval(&self, values: &[f64]) -> Result<f64> {
        self.eval_with(values, &mut PauliQuotientWorkspace::default())
    }

    /// [`eval`](Self::eval) into buffers the caller keeps.
    ///
    /// # Errors
    /// Same conditions as [`eval`](Self::eval).
    pub fn eval_with(&self, values: &[f64], workspace: &mut PauliQuotientWorkspace) -> Result<f64> {
        self.check_values(values)?;
        let mut total = [0.0];
        self.run(
            &[values],
            &mut workspace.trig,
            &mut workspace.registers,
            &mut total,
        );
        Ok(total[0])
    }

    /// `<H>` at each of `bindings`, in order.
    ///
    /// # Errors
    /// The error of the first binding [`eval`](Self::eval) would reject.
    pub fn eval_many<V: AsRef<[f64]> + Sync>(&self, bindings: &[V]) -> Result<Vec<f64>> {
        for values in bindings {
            self.check_values(values.as_ref())?;
        }
        let mut out = vec![0.0; bindings.len()];
        let fill = |buffers: &mut Buffers, (tile, out): (&[V], &mut [f64])| {
            if tile.len() < MIN_LANED {
                for (values, out) in tile.iter().zip(out) {
                    let PauliQuotientWorkspace {
                        trig, registers, ..
                    } = &mut buffers.single;
                    let mut total = [0.0];
                    self.run(&[values.as_ref()], trig, registers, &mut total);
                    *out = total[0];
                }
                return;
            }
            let mut rows: [&[f64]; LANES] = [tile[0].as_ref(); LANES];
            for (row, values) in rows.iter_mut().zip(tile) {
                *row = values.as_ref();
            }
            let mut total = [0.0; LANES];
            self.run(&rows, &mut buffers.trig, &mut buffers.registers, &mut total);
            out.copy_from_slice(&total[..tile.len()]);
        };
        #[cfg(feature = "parallel")]
        if bindings.len() > LANES && self.splits(bindings.len()) {
            use rayon::prelude::*;
            bindings
                .par_chunks(LANES)
                .zip(out.par_chunks_mut(LANES))
                .for_each_init(Buffers::default, fill);
            return Ok(out);
        }
        let mut buffers = Buffers::default();
        for tile in bindings.chunks(LANES).zip(out.chunks_mut(LANES)) {
            fill(&mut buffers, tile);
        }
        Ok(out)
    }

    /// `<H>` and its gradient at `values`, one entry per parameter slot.
    ///
    /// # Errors
    /// Same conditions as [`eval`](Self::eval).
    pub fn eval_and_grad(&self, values: &[f64]) -> Result<(f64, Vec<f64>)> {
        let mut gradient = vec![0.0; self.num_params];
        let value = self.eval_and_grad_into(
            values,
            &mut gradient,
            &mut PauliQuotientWorkspace::default(),
        )?;
        Ok((value, gradient))
    }

    /// [`eval_and_grad`](Self::eval_and_grad) into buffers the caller keeps. `gradient` is
    /// overwritten.
    ///
    /// # Errors
    /// Same conditions as [`eval`](Self::eval), plus a `gradient` of the wrong length.
    pub fn eval_and_grad_into(
        &self,
        values: &[f64],
        gradient: &mut [f64],
        workspace: &mut PauliQuotientWorkspace,
    ) -> Result<f64> {
        self.check_values(values)?;
        if gradient.len() != self.num_params {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "expected a gradient buffer of {} entries, got {}",
                    self.num_params,
                    gradient.len()
                ),
            });
        }
        gradient.fill(0.0);
        Ok(self.sweep(values, gradient, workspace))
    }

    /// [`eval_and_grad`](Self::eval_and_grad) at each of `bindings`, in order.
    ///
    /// # Errors
    /// The error of the first binding [`eval`](Self::eval) would reject.
    pub fn eval_and_grad_many<V: AsRef<[f64]> + Sync>(
        &self,
        bindings: &[V],
    ) -> Result<Vec<(f64, Vec<f64>)>> {
        for values in bindings {
            self.check_values(values.as_ref())?;
        }
        let eval = |workspace: &mut PauliQuotientWorkspace, values: &V| {
            let mut gradient = vec![0.0; self.num_params];
            let value = self.sweep(values.as_ref(), &mut gradient, workspace);
            (value, gradient)
        };
        #[cfg(feature = "parallel")]
        if self.splits(bindings.len()) {
            use rayon::prelude::*;
            return Ok(bindings
                .par_iter()
                .map_init(PauliQuotientWorkspace::default, eval)
                .collect());
        }
        let mut workspace = PauliQuotientWorkspace::default();
        Ok(bindings.iter().map(|v| eval(&mut workspace, v)).collect())
    }

    #[cfg(feature = "parallel")]
    fn splits(&self, count: usize) -> bool {
        splits_evaluations(count, self.report.edges + self.trig.len())
    }

    fn check_values(&self, values: &[f64]) -> Result<()> {
        if values.len() != self.num_params {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "expected {} parameter values, got {}",
                    self.num_params,
                    values.len()
                ),
            });
        }
        if let Some(i) = values.iter().position(|v| !v.is_finite()) {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "parameter value {i} is {}, expected a finite angle",
                    values[i]
                ),
            });
        }
        Ok(())
    }

    fn run<const L: usize>(
        &self,
        bindings: &[&[f64]],
        trig: &mut Vec<[Lanes<L>; 2]>,
        registers: &mut Vec<Lanes<L>>,
        total: &mut Lanes<L>,
    ) {
        self.trig.fill(bindings, trig);
        for program in &self.programs {
            program.run(trig, registers, total);
        }
    }

    /// Add the gradient at `values` into `gradient` and return `<H>`.
    fn sweep(
        &self,
        values: &[f64],
        gradient: &mut [f64],
        workspace: &mut PauliQuotientWorkspace,
    ) -> f64 {
        self.trig.fill(&[values], &mut workspace.trig);
        let parts = self.programs.iter().zip(&self.parts);
        parts.fold(0.0, |sum, (program, part)| {
            sum + program.accumulate(part, &workspace.trig, gradient, &mut workspace.gradient)
        })
    }
}

/// Compile each term, stopping once their graphs pass a limit together. Which limit a
/// refusal names can depend on how the terms were scheduled when several run out; whether
/// it is refused cannot.
fn compile_parts(
    frame: &Frame,
    terms: &[(f64, Vec<PauliTerm>)],
    num_params: usize,
    options: &PauliQuotientOptions,
    shared: Option<&SharedEdges>,
) -> Result<Vec<Part>> {
    let (nodes, edges) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let charge = |more_nodes: usize, more_edges: usize| {
        for (resource, spent, more, limit) in [
            (ResourceKind::Nodes, &nodes, more_nodes, options.max_nodes),
            (ResourceKind::Edges, &edges, more_edges, options.max_edges),
        ] {
            let required = spent.fetch_add(more, Ordering::Relaxed) + more;
            if required > limit {
                let over = (resource, required, limit);
                return Err(over_limit("the compiled expectation", over));
            }
        }
        Ok(())
    };
    let compile = |(weight, factors): &(f64, Vec<PauliTerm>)| {
        charge(0, 0)?;
        let part = compile_term(frame, *weight, factors, num_params, options, shared).inspect_err(
            |_| {
                if let Some(shared) = shared {
                    shared.close();
                }
            },
        )?;
        if let Some(built) = &part.built {
            charge(built.nodes, built.edges)?;
        }
        Ok(part)
    };
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        terms.par_iter().map(compile).collect()
    }
    #[cfg(not(feature = "parallel"))]
    terms.iter().map(compile).collect()
}

fn compile_term(
    frame: &Frame,
    weight: f64,
    factors: &[PauliTerm],
    num_params: usize,
    options: &PauliQuotientOptions,
    shared: Option<&SharedEdges>,
) -> Result<Part> {
    let build = |problem: &Flagged, max_nodes: usize, max_edges: usize| {
        let limits = ArenaLimits {
            max_terms: options.max_terms,
            max_nodes,
            max_edges,
            max_bytes: options.max_compile_bytes,
            shared,
        };
        compile_flagged(
            problem,
            weight,
            num_params,
            &limits,
            options.use_antiunitary,
        )
    };
    let start = Instant::now();
    let mut settled = None;
    let mut settling = Duration::ZERO;
    let planned = plan(
        frame,
        &frame.observable(factors),
        options,
        |original, steps| {
            let start = Instant::now();
            let cap = (PROBE_EDGES_PER_STEP * steps).min(options.max_edges);
            settled = build(&original.problem, options.max_nodes, cap)
                .ok()
                .and_then(|built| built.ok());
            settling = start.elapsed();
            settled.is_some()
        },
    );
    let ordering_time = start.elapsed() - settling;
    let Some(planned) = planned.filter(|_| weight != 0.0) else {
        return Ok(Part {
            built: None,
            reordered: false,
            rank: 0,
            original_width: 0,
            width: 0,
            ordering_time,
            propagation_time: settling,
        });
    };

    let start = Instant::now();
    let candidates = &planned.candidates;
    let raced = match settled {
        Some(built) => Ok((0, built)),
        None => race(
            candidates,
            FIRST_EDGE_CAP,
            options.max_edges as u64,
            |candidate, cap| match build(&candidate.problem, options.max_nodes, cap as usize) {
                Ok(Ok(built)) => Ok(built),
                Ok(Err((ResourceKind::Edges, _, limit)))
                    if limit as u64 == cap && cap < options.max_edges as u64 =>
                {
                    Err(Stop::Cap)
                }
                Ok(Err(over)) => Err(Stop::Limit(over_limit(
                    "compiling one observable term",
                    over,
                ))),
                Err(e) => Err(Stop::Limit(e)),
            },
        ),
    };
    let (mut winner, mut built) = raced?;
    if options.expected_evaluations >= THOROUGH_EVALUATIONS {
        for (i, candidate) in candidates.iter().enumerate() {
            // Replay costs its live edges, which only a build tells. One that builds no more
            // than the winner cannot take the whole compile past a limit.
            if i != winner
                && let Ok(Ok(rival)) = build(&candidate.problem, built.nodes, built.edges)
                && rival.dag.num_edges() < built.dag.num_edges()
            {
                (winner, built) = (i, rival);
            }
        }
    }
    let chosen = &candidates[winner];
    Ok(Part {
        built: Some(built),
        reordered: chosen.reordered,
        rank: chosen.problem.rank,
        original_width: planned.original_width,
        width: chosen.peak_width,
        ordering_time,
        propagation_time: settling + start.elapsed(),
    })
}
