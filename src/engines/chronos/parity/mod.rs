//! Exact QAOA edge correlations by contracting messages on GF(2) linear forms.
//!
//! Backward propagation of `Z_u Z_v` turns every rotation into a factor on two affine forms
//! of the sine branches taken, and the plus state into linear constraints on them. Once
//! those are solved, the correlation is a sum over free bits of a product of factors. A
//! subtree of factors passes on one value for each assignment of the forms its span shares
//! with the span of the remaining factors, which can be far fewer than the variables the
//! two sides share.

mod join;
mod spaces;
mod system;
#[cfg(test)]
mod tests;
mod tree;

use join::{Program, Schedule, Scratch};
use spaces::{Algebra, Space};
use system::{Angle, Factor, Scopes, System};
use tree::Shape;

/// Index bits a message can have: its entries are stored through 32-bit indices.
const MAX_MESSAGE_BITS: usize = 31;

/// Caps of [`ParityPlan::compile`]. None of them truncates: a plan over one is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ParityLimits {
    /// `log2` of the complex products of one join.
    pub(super) max_product_bits: usize,
    /// Memory of the search, and separately of one evaluation.
    pub(super) max_bytes: usize,
    /// Estimated complex products of one evaluation.
    pub(super) max_work: u128,
    /// Elimination orders tried with random ties, after the four without.
    pub(super) restarts: usize,
    /// Row words the search may touch. At least one order is always priced.
    pub(super) search_work: u64,
}

impl Default for ParityLimits {
    fn default() -> Self {
        Self {
            max_product_bits: 26,
            max_bytes: 1 << 30,
            max_work: 1 << 32,
            restarts: 32,
            search_work: 1 << 28,
        }
    }
}

/// Cap a plan ran into, found before the memory it guards was allocated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ParityRefusal {
    ProductBits { required: usize, limit: usize },
    SearchBytes { required: usize, limit: usize },
    WorkspaceBytes { required: usize, limit: usize },
    Work { required: u128, limit: u128 },
}

/// Sizes of a plan. The widths are exponents of two.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct ParityStats {
    /// Rotations that can branch.
    pub(super) decisions: usize,
    pub(super) constraint_rank: usize,
    pub(super) free_bits: usize,
    pub(super) factors: usize,
    /// Smallest width of an ordinary variable elimination among the orders tried.
    pub(super) elimination_width: usize,
    pub(super) message_bits: usize,
    /// Largest rank of the two interfaces of a join together, the exponent of a join that
    /// enumerates every pair of compatible entries.
    pub(super) join_bits: usize,
    /// Largest exponent of the products taken, after Walsh transforms.
    pub(super) product_bits: usize,
    /// Estimated complex products of one evaluation.
    pub(super) work: u128,
    /// Workspace of one evaluation.
    pub(super) bytes: usize,
    /// Row words the search touched.
    pub(super) search_work: u64,
}

/// Contraction of one edge correlation, compiled from the structure of its causal cone.
#[derive(Debug)]
pub(super) struct ParityPlan {
    depth: usize,
    /// Weights the plan indexes.
    weights: usize,
    /// `None` when the initial state rules out every history.
    contraction: Option<Contraction>,
    stats: ParityStats,
}

/// Buffers of [`ParityPlan::eval`], reusable across plans. They only grow.
#[derive(Default, Debug)]
pub(super) struct ParityWorkspace {
    trig: Vec<(f64, f64)>,
    arena: Vec<f64>,
    scratch: Scratch,
    residual: f64,
}

impl ParityWorkspace {
    /// Imaginary part of the last evaluation, zero up to rounding.
    pub(super) fn residual(&self) -> f64 {
        self.residual
    }
}

impl ParityPlan {
    /// `edges` are vertex pairs with an index into the weights. `dist` bounds the distance
    /// of each vertex from `roots` from below, which the roots at zero and a difference of
    /// at most one across every edge guarantee.
    ///
    /// # Panics
    ///
    /// Panics if `dist` breaks that rule, or if a vertex is out of range.
    pub(super) fn compile(
        num_vertices: usize,
        edges: &[(u32, u32, u32)],
        roots: (u32, u32),
        dist: &[u32],
        depth: usize,
        limits: &ParityLimits,
    ) -> Result<Self, ParityRefusal> {
        assert_eq!(dist.len(), num_vertices, "one distance for each vertex");
        assert!(
            dist[roots.0 as usize] == 0 && dist[roots.1 as usize] == 0,
            "the roots are at distance zero"
        );
        assert!(
            edges
                .iter()
                .all(|&(u, v, _)| dist[u as usize].abs_diff(dist[v as usize]) <= 1),
            "distances differ by at most one across an edge"
        );
        let weights = edges.iter().map(|e| e.2 as usize + 1).max().unwrap_or(0);
        let mut plan = Self {
            depth,
            weights,
            contraction: None,
            stats: ParityStats::default(),
        };
        let Some(system) = System::build(num_vertices, edges, roots, dist, depth) else {
            return Ok(plan);
        };
        let trig = |factor: &Factor| match factor.angle {
            Angle::Mixer { layer } => layer as usize,
            Angle::Cost { layer, weight } => depth + layer as usize * weights + weight as usize,
        };
        let frames = [&system.native, &system.free_scopes()];
        let (contraction, stats) =
            Contraction::compile(system.free, &system.factors, &frames, trig, limits)?;
        plan.contraction = Some(contraction);
        plan.stats = ParityStats {
            decisions: system.decisions,
            constraint_rank: system.constraint_rank,
            ..stats
        };
        Ok(plan)
    }

    pub(super) fn report(&self) -> ParityStats {
        self.stats
    }

    /// `<Z_u Z_v>` with one angle of each kind for every layer. The imaginary residual is
    /// left in the workspace.
    pub(super) fn eval(
        &self,
        beta: &[f64],
        gamma: &[f64],
        weights: &[f64],
        ws: &mut ParityWorkspace,
    ) -> f64 {
        assert_eq!(beta.len(), self.depth, "one beta for each layer");
        assert_eq!(gamma.len(), self.depth, "one gamma for each layer");
        assert!(weights.len() >= self.weights, "a weight is missing");
        ws.residual = 0.0;
        let Some(contraction) = &self.contraction else {
            return 0.0;
        };
        let mut trig = std::mem::take(&mut ws.trig);
        trig.clear();
        let angle = |theta: f64| {
            let (sin, cos) = theta.sin_cos();
            (cos, sin)
        };
        trig.extend(beta.iter().map(|&b| angle(2.0 * b)));
        for &g in gamma {
            trig.extend(weights[..self.weights].iter().map(|&w| angle(g * w)));
        }
        let (re, im) = contraction.eval(&trig, ws);
        ws.trig = trig;
        ws.residual = im;
        re
    }
}

/// Sum over free bits of a product of factors.
#[derive(Debug)]
struct Contraction {
    /// `None` for the empty product.
    program: Option<Program>,
    entries: usize,
    convolved: usize,
    /// Free bits no factor reads, each of which doubles the sum.
    unread: i32,
}

impl Contraction {
    fn compile(
        free: usize,
        factors: &[Factor],
        frames: &[&Scopes],
        trig: impl Fn(&Factor) -> usize,
        limits: &ParityLimits,
    ) -> Result<(Self, ParityStats), ParityRefusal> {
        let mut algebra = Algebra::new(free);
        // Every node of the tree holds at most a full basis while interfaces are computed.
        let nodes = 2 * factors.len();
        let required = [free, algebra.words(), size_of::<u64>()]
            .into_iter()
            .fold(nodes, usize::saturating_mul);
        if required > limits.max_bytes {
            let limit = limits.max_bytes;
            return Err(ParityRefusal::SearchBytes { required, limit });
        }

        if factors.is_empty() {
            let contraction = Self {
                program: None,
                entries: 0,
                convolved: 0,
                unread: free as i32,
            };
            let stats = ParityStats {
                free_bits: free,
                ..ParityStats::default()
            };
            return Ok((contraction, stats));
        }

        let empty = Space::empty(algebra.words());
        let spans: Vec<Space> = factors
            .iter()
            .map(|f| {
                let mut forms = Space::empty(algebra.words());
                forms.push(&f.activation.form);
                forms.push(&f.branch.form);
                algebra.complement(&[&empty], &forms)
            })
            .collect();
        let read = algebra.rank(&spans.iter().collect::<Vec<_>>());
        let found = tree::search(&spans, frames, limits, &mut algebra);
        let ranked = &found.ranked;

        let mut stats = ParityStats {
            free_bits: free,
            factors: factors.len(),
            elimination_width: found.width,
            work: ranked.work,
            ..ParityStats::default()
        };
        let mut convolved = 0;
        for (j, &[a, b]) in ranked.tree.joins.iter().enumerate() {
            let [a, b, out] = [a, b, j + factors.len()].map(|n| &ranked.exposed[n]);
            let shape = Shape::of(a, b, out, &mut algebra);
            stats.join_bits = stats.join_bits.max(shape.join);
            stats.product_bits = stats.product_bits.max(shape.product);
            convolved = convolved.max(shape.join - shape.product);
        }
        let dims = ranked.exposed.iter().map(Space::dim);
        stats.message_bits = dims.max().unwrap_or(0);
        let limit = limits.max_product_bits.min(MAX_MESSAGE_BITS);
        if stats.product_bits > limit {
            let required = stats.product_bits;
            return Err(ParityRefusal::ProductBits { required, limit });
        }
        if ranked.work > limits.max_work {
            let (required, limit) = (ranked.work, limits.max_work);
            return Err(ParityRefusal::Work { required, limit });
        }
        let schedule = Schedule::new(ranked, convolved);
        stats.bytes = schedule.bytes();
        if stats.bytes > limits.max_bytes {
            let (required, limit) = (stats.bytes, limits.max_bytes);
            return Err(ParityRefusal::WorkspaceBytes { required, limit });
        }
        let program = Program::new(ranked, &schedule, factors, trig, &mut algebra);
        stats.search_work = algebra.work;
        let contraction = Self {
            program: Some(program),
            entries: schedule.entries,
            convolved,
            unread: (free - read) as i32,
        };
        Ok((contraction, stats))
    }

    fn eval(&self, trig: &[(f64, f64)], ws: &mut ParityWorkspace) -> (f64, f64) {
        if ws.arena.len() < 2 * self.entries {
            ws.arena.resize(2 * self.entries, 0.0);
        }
        ws.scratch.reserve(self.convolved);
        let (re, im) = match &self.program {
            Some(program) => program.run(trig, &mut ws.arena, &mut ws.scratch),
            None => (1.0, 0.0),
        };
        let copies = 2f64.powi(self.unread);
        (re * copies, im * copies)
    }
}
