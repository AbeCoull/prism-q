//! Limits, ordering choice and diagnostics of the quotient engine.

use std::fmt;
use std::time::Duration;

use crate::error::{PrismError, ResourceKind, ResourceLimit, Result};
use crate::metadata::LimitSource;

/// How commuting rotations are ordered before propagation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum QuotientOrdering {
    /// Search, then keep the circuit's order unless another one proves cheaper.
    #[default]
    Auto,
    /// The circuit's order.
    Original,
    /// One rotation at a time, the one that adds least to the width bound.
    Greedy,
    /// Close one independent X mask at a time, the one fewest rotations stand before.
    Wavefront,
    /// The wavefront search over several partial orders at once.
    Beam,
}

/// Limits and search effort of [`run_pauli_quotient`](super::run_pauli_quotient) and
/// [`CompiledPauliQuotient`](super::CompiledPauliQuotient).
///
/// Every limit is a hard stop with [`PrismError::ResourceLimit`]; none of them truncates.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct PauliQuotientOptions {
    pub ordering: QuotientOrdering,
    /// Pauli strings one observable term may hold at once.
    pub max_terms: usize,
    /// Graph nodes built, over all observable terms and before dead ones are removed.
    pub max_nodes: usize,
    /// Graph edges built, over all observable terms and before dead ones are removed.
    pub max_edges: usize,
    /// Host memory one observable term's graph may take while it is built.
    pub max_compile_bytes: usize,
    /// Host memory one gradient evaluation may take.
    pub max_workspace_bytes: usize,
    /// Word operations each observable term may spend looking for an order.
    pub search_work: u64,
    /// Partial orders the beam search keeps, and extensions it tries of each.
    pub beam_width: usize,
    /// Evaluations the compiled graph is expected to serve. More of them justify a wider
    /// search and compiling several orders to keep the smallest graph.
    pub expected_evaluations: usize,
    /// Drop strings that an antiunitary symmetry of the remaining rotations forces to zero.
    pub use_antiunitary: bool,
}

impl Default for PauliQuotientOptions {
    fn default() -> Self {
        Self {
            ordering: QuotientOrdering::Auto,
            max_terms: 1 << 20,
            max_nodes: 1 << 26,
            max_edges: 1 << 26,
            max_compile_bytes: 2 << 30,
            max_workspace_bytes: 2 << 30,
            search_work: 1 << 28,
            beam_width: 4,
            expected_evaluations: 1,
            use_antiunitary: true,
        }
    }
}

impl PauliQuotientOptions {
    pub fn with_ordering(mut self, ordering: QuotientOrdering) -> Self {
        self.ordering = ordering;
        self
    }

    pub fn with_max_terms(mut self, max_terms: usize) -> Self {
        self.max_terms = max_terms;
        self
    }

    pub fn with_max_nodes(mut self, max_nodes: usize) -> Self {
        self.max_nodes = max_nodes;
        self
    }

    pub fn with_max_edges(mut self, max_edges: usize) -> Self {
        self.max_edges = max_edges;
        self
    }

    pub fn with_max_compile_bytes(mut self, max_compile_bytes: usize) -> Self {
        self.max_compile_bytes = max_compile_bytes;
        self
    }

    pub fn with_max_workspace_bytes(mut self, max_workspace_bytes: usize) -> Self {
        self.max_workspace_bytes = max_workspace_bytes;
        self
    }

    pub fn with_search_work(mut self, search_work: u64) -> Self {
        self.search_work = search_work;
        self
    }

    pub fn with_beam_width(mut self, beam_width: usize) -> Self {
        self.beam_width = beam_width;
        self
    }

    pub fn with_expected_evaluations(mut self, expected_evaluations: usize) -> Self {
        self.expected_evaluations = expected_evaluations;
        self
    }

    pub fn with_antiunitary(mut self, use_antiunitary: bool) -> Self {
        self.use_antiunitary = use_antiunitary;
        self
    }

    pub(super) fn validate(&self) -> Result<()> {
        let zero = [
            ("max_terms", self.max_terms),
            ("max_nodes", self.max_nodes),
            ("max_edges", self.max_edges),
            ("max_compile_bytes", self.max_compile_bytes),
            ("max_workspace_bytes", self.max_workspace_bytes),
            ("beam_width", self.beam_width),
            ("expected_evaluations", self.expected_evaluations),
        ]
        .into_iter()
        .find(|&(_, value)| value == 0);
        match zero {
            Some((name, _)) => Err(PrismError::InvalidParameter {
                message: format!("Pauli quotient option `{name}` must be at least 1"),
            }),
            None => Ok(()),
        }
    }
}

pub(super) fn over_limit(
    operation: &str,
    (resource, required, limit): (ResourceKind, usize, usize),
) -> PrismError {
    PrismError::ResourceLimit(Box::new(ResourceLimit {
        backend: "PauliQuotient".into(),
        operation: operation.into(),
        resource,
        required: required as u128,
        limit: limit as u128,
        env_var: None,
        knob: None,
        limit_source: LimitSource::Request,
    }))
}

/// Sizes and costs of a [`CompiledPauliQuotient`](super::CompiledPauliQuotient).
///
/// Widths are bounds computed before propagation. Counts, bytes and times are measured.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct PauliQuotientReport {
    pub num_qubits: usize,
    pub num_params: usize,
    pub observable_terms: usize,
    /// Observable terms found to be zero before any propagation.
    pub vanishing_terms: usize,
    /// Observable terms compiled in another order than the circuit's.
    pub reordered_terms: usize,
    /// Rotations left once the Clifford gates are moved onto the observable.
    pub rotations: usize,
    /// Largest rank of the X masks acting on one observable term. The spans of the
    /// remaining masks lose this many dimensions, one at a time.
    pub flip_rank: usize,
    /// `log2` of the bound on strings held at once in the circuit's order, for the
    /// observable term where it is largest.
    pub original_width: u32,
    /// The same bound in the order used.
    pub width: u32,
    /// Most strings one observable term held.
    pub peak_terms: usize,
    /// Nodes built before those no surviving string reads were removed.
    pub built_nodes: usize,
    pub built_edges: usize,
    pub nodes: usize,
    pub edges: usize,
    /// Most values one observable term keeps live in a value evaluation.
    pub live_values: usize,
    pub graph_bytes: usize,
    pub value_workspace_bytes: usize,
    pub gradient_workspace_bytes: usize,
    /// Time spent ordering, summed over observable terms.
    pub ordering_time: Duration,
    /// Time spent propagating and compacting, summed over observable terms.
    pub propagation_time: Duration,
    /// Wall time of the whole compile.
    pub compile_time: Duration,
}

impl fmt::Display for PauliQuotientReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut row = |name: &str, value: &dyn fmt::Display| writeln!(f, "{name:<28} {value}");
        row("Physical qubits", &self.num_qubits)?;
        row("Parameters", &self.num_params)?;
        row("Observable terms", &self.observable_terms)?;
        row("  zero before propagation", &self.vanishing_terms)?;
        row("  reordered", &self.reordered_terms)?;
        row("Normalized rotations", &self.rotations)?;
        row("Flip rank", &self.flip_rank)?;
        row(
            "Width bound, circuit order",
            &format_args!("{} bits", self.original_width),
        )?;
        row(
            "Width bound, order used",
            &format_args!("{} bits", self.width),
        )?;
        row("Peak strings", &self.peak_terms)?;
        row("Peak live values", &self.live_values)?;
        row(
            "Nodes (built, kept)",
            &format_args!("{}, {}", self.built_nodes, self.nodes),
        )?;
        row(
            "Edges (built, kept)",
            &format_args!("{}, {}", self.built_edges, self.edges),
        )?;
        row("Graph bytes", &self.graph_bytes)?;
        row("Value workspace bytes", &self.value_workspace_bytes)?;
        row("Gradient workspace bytes", &self.gradient_workspace_bytes)?;
        row("Ordering time", &format_args!("{:?}", self.ordering_time))?;
        row(
            "Propagation time",
            &format_args!("{:?}", self.propagation_time),
        )?;
        row(
            "Compile wall time",
            &format_args!("{:?}", self.compile_time),
        )?;
        write!(f, "{:<28} exact", "Result")
    }
}
