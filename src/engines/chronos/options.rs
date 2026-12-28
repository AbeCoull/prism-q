//! Limits, route choice and diagnostics of the causal cone engine.

use std::fmt;
use std::time::Duration;

/// How the correlation of one causal cone is computed. Every route is exact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum ChronosRoute {
    /// Folded contraction, then parity messages for a cone too wide for it.
    #[default]
    Auto,
    /// Binary ket and bra histories, joined after the last interaction that matters.
    Folded,
    /// Backward Pauli branches as linear forms over GF(2), contracted by rank.
    Parity,
    /// Pauli quotient propagation of the cone's circuit.
    Quotient,
}

/// Limits and search effort of [`CompiledChronos`](super::CompiledChronos).
///
/// Every limit is a hard stop with
/// [`PrismError::ResourceLimit`](crate::PrismError::ResourceLimit); none truncates.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ChronosOptions {
    pub route: ChronosRoute,
    /// Evaluate one cone for each group of isomorphic ones.
    pub group_cones: bool,
    /// Vertices one cone may hold.
    pub max_cone_vertices: usize,
    /// `log2` of the entries one intermediate message may hold. The tensor network peak of
    /// the process limits caps it further.
    pub max_message_bits: u32,
    /// Host memory all threads together may hold in message buffers and gradient tapes.
    /// Fewer cones run at once when they would pass it.
    pub max_workspace_bytes: usize,
    /// Contraction orders tried for each cone.
    pub order_restarts: usize,
    /// Seed of the randomized orders. Changes cost and rounding, not the exact value.
    pub seed: u64,
}

impl Default for ChronosOptions {
    fn default() -> Self {
        Self {
            route: ChronosRoute::Auto,
            group_cones: true,
            max_cone_vertices: 4096,
            max_message_bits: 26,
            max_workspace_bytes: 4 << 30,
            order_restarts: 16,
            seed: 0xDEAD_BEEF,
        }
    }
}

impl ChronosOptions {
    pub fn with_route(mut self, route: ChronosRoute) -> Self {
        self.route = route;
        self
    }

    pub fn with_group_cones(mut self, group_cones: bool) -> Self {
        self.group_cones = group_cones;
        self
    }

    pub fn with_max_cone_vertices(mut self, max_cone_vertices: usize) -> Self {
        self.max_cone_vertices = max_cone_vertices;
        self
    }

    pub fn with_max_message_bits(mut self, max_message_bits: u32) -> Self {
        self.max_message_bits = max_message_bits;
        self
    }

    pub fn with_max_workspace_bytes(mut self, max_workspace_bytes: usize) -> Self {
        self.max_workspace_bytes = max_workspace_bytes;
        self
    }

    pub fn with_order_restarts(mut self, order_restarts: usize) -> Self {
        self.order_restarts = order_restarts;
        self
    }

    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }
}

/// Sizes and costs of a [`CompiledChronos`](super::CompiledChronos).
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct ChronosReport {
    pub depth: usize,
    pub observables: usize,
    /// Cones evaluated, one for each group.
    pub evaluations: usize,
    /// Evaluations carried over from the graph this one was recompiled from.
    pub reused: usize,
    /// Observables by the number of independent cycles in their cone.
    pub cycle_ranks: Vec<usize>,
    pub largest_cone: usize,
    pub folded: usize,
    pub parity: usize,
    pub quotient: usize,
    /// `log2` of the entries in the largest message.
    pub width: u32,
    /// Complex products one evaluation of every group computes, over the folded and parity
    /// routes.
    pub work: u128,
    /// Most buffer memory a single cone needs for its value.
    pub workspace_bytes: u128,
    pub extraction_time: Duration,
    /// Color refinement and isomorphism tests.
    pub grouping_time: Duration,
    /// Contraction orders and lowering.
    pub planning_time: Duration,
}

impl fmt::Display for ChronosReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut row = |name: &str, value: &dyn fmt::Display| writeln!(f, "{name:<24} {value}");
        row("Depth", &self.depth)?;
        row("Observables", &self.observables)?;
        row("Cones evaluated", &self.evaluations)?;
        row("  reused", &self.reused)?;
        for (rank, count) in self.cycle_ranks.iter().enumerate() {
            row(&format!("Cones with {rank} cycles"), count)?;
        }
        row(
            "Largest cone",
            &format_args!("{} vertices", self.largest_cone),
        )?;
        row(
            "Routes",
            &format_args!(
                "{} folded, {} parity, {} quotient",
                self.folded, self.parity, self.quotient
            ),
        )?;
        row("Largest message", &format_args!("{} bits", self.width))?;
        row("Products", &self.work)?;
        row(
            "Workspace of a cone",
            &format_args!("{} bytes", self.workspace_bytes),
        )?;
        row(
            "Extraction time",
            &format_args!("{:?}", self.extraction_time),
        )?;
        row("Grouping time", &format_args!("{:?}", self.grouping_time))?;
        write!(f, "{:<24} {:?}", "Planning time", self.planning_time)
    }
}
