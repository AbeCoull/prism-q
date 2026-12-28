//! Single search stages over one assignment, with buffers reused between calls.

use std::sync::Arc;
use std::time::Instant;

use crate::error::Result;
use crate::graphs::Graph;
use crate::optimization::{CutAssignment, invalid, is_unweighted};

const NONE: u32 = u32::MAX;

/// Xorshift generator the search stages draw from, one 32-bit word per step.
///
/// A seed of zero gives every stream its default start; another seed moves them all.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchRng(u64);

impl SearchRng {
    /// Stream of the annealing stage for the start at `index`.
    pub fn annealing(seed: u64, index: usize) -> Self {
        Self::stream(0x9e37_79b9_7f4a_7c15, seed, index)
    }

    /// Stream of the forest stage for the start at `index`.
    pub fn forest(seed: u64, index: usize) -> Self {
        Self::stream(0xf41b_e57e_9c4a_c1ad, seed, index)
    }

    /// Stream of the restart stage for the finalist at `rank`.
    pub fn restarts(seed: u64, rank: usize) -> Self {
        Self::stream(0x8be5_15d7_1941_2e0d, seed, rank)
    }

    fn stream(multiplier: u64, seed: u64, index: usize) -> Self {
        let mut mixed = seed;
        mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        mixed ^= mixed >> 31;
        let state = multiplier.wrapping_mul(index as u64 + 1) ^ mixed;
        // Zero is the fixed point of a xorshift step.
        Self(if state == 0 { multiplier } else { state })
    }

    #[inline(always)]
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 32) as u32
    }

    #[inline(always)]
    fn choice(&mut self, n: usize) -> usize {
        ((u64::from(self.next()) * n as u64) >> 32) as usize
    }
}

trait Adjacency {
    fn neighbors(&self, vertex: usize) -> &[u32];
}

impl Adjacency for Graph {
    #[inline(always)]
    fn neighbors(&self, vertex: usize) -> &[u32] {
        Graph::neighbors(self, vertex)
    }
}

/// Neighbor triples of a cubic graph, whose fixed length lets the stages unroll.
impl Adjacency for [[u32; 3]] {
    #[inline(always)]
    fn neighbors(&self, vertex: usize) -> &[u32] {
        &self[vertex]
    }
}

/// Search stages for one graph with their working memory. No stage allocates, except
/// [`restarts`](Self::restarts) for one trial assignment.
///
/// Every stage except [`anneal`](Self::anneal) and [`perturb`](Self::perturb) returns a cut
/// at least as large as the one it was given. A stage panics when the assignment and the
/// graph differ in vertex count.
#[derive(Debug, Clone)]
pub struct LocalSearch<'g> {
    graph: &'g Graph,
    cubic: Option<Arc<[[u32; 3]]>>,
    thresholds: Vec<u64>,
    forest: ForestBuffers,
}

macro_rules! dispatch {
    ($self:ident, $adjacency:ident => $call:expr) => {
        match &$self.cubic {
            Some(triples) => {
                let $adjacency: &[[u32; 3]] = triples;
                $call
            }
            None => {
                let $adjacency = $self.graph;
                $call
            }
        }
    };
}

impl<'g> LocalSearch<'g> {
    /// # Errors
    /// Rejects a graph with an edge weight other than one.
    pub fn new(graph: &'g Graph) -> Result<Self> {
        if !is_unweighted(graph) {
            return Err(invalid("the cut search counts edges and reads no weights"));
        }
        let n = graph.num_vertices();
        let cubic = (0..n)
            .map(|v| graph.neighbors(v).try_into().ok())
            .collect::<Option<Vec<[u32; 3]>>>();
        Ok(Self {
            graph,
            cubic: cubic.map(Arc::from),
            thresholds: Vec::with_capacity(graph.max_degree() + 1),
            forest: ForestBuffers::new(n, graph.max_degree()),
        })
    }

    pub fn graph(&self) -> &'g Graph {
        self.graph
    }

    /// Switch vertices of positive gain, in passes of increasing index, until none is left.
    pub fn polish(&self, cut: &mut CutAssignment) {
        let sides = self.sides(cut);
        dispatch!(self, adjacency => polish(adjacency, sides));
    }

    /// Metropolis annealing at `sweeps` temperatures falling linearly from
    /// `initial_temperature` towards `final_temperature`, then [`polish`](Self::polish).
    /// A sweep proposes as many switches as there are vertices, each of a random vertex.
    ///
    /// Returns whether every sweep ran before `deadline`, which is read once per sweep.
    ///
    /// # Panics
    /// Panics when a temperature is not positive.
    pub fn anneal(
        &mut self,
        cut: &mut CutAssignment,
        rng: &mut SearchRng,
        sweeps: usize,
        initial_temperature: f64,
        final_temperature: f64,
        deadline: Option<Instant>,
    ) -> bool {
        assert!(
            initial_temperature > 0.0 && final_temperature > 0.0,
            "annealing temperatures must be positive"
        );
        let sides = self.sides(cut);
        let max_degree = self.graph.max_degree();
        let mut completed = true;
        for sweep in 0..sweeps {
            if passed(deadline) {
                completed = false;
                break;
            }
            let temperature = initial_temperature
                + (final_temperature - initial_temperature) * sweep as f64 / sweeps as f64;
            self.thresholds.clear();
            for loss in 0..=max_degree {
                let threshold = (4_294_967_296.0 * (-(loss as f64) / temperature).exp()) as u64;
                if threshold == 0 {
                    break;
                }
                self.thresholds.push(threshold);
            }
            let thresholds = &self.thresholds;
            dispatch!(self, adjacency => anneal_sweep(adjacency, sides, rng, thresholds));
        }
        self.polish(cut);
        completed
    }

    /// Forget the vertex order that [`forest_update`](Self::forest_update) shuffles further
    /// on each call. Calling this before a run makes the run depend on its stream alone.
    pub fn reset_forest_order(&mut self) {
        for (i, vertex) in self.forest.order.iter_mut().enumerate() {
            *vertex = i as u32;
        }
    }

    /// Grow a random induced forest and place its vertices optimally with every other
    /// vertex held fixed. Ties are broken by `rng`.
    pub fn forest_update(&mut self, cut: &mut CutAssignment, rng: &mut SearchRng) {
        let sides = self.sides(cut);
        let forest = &mut self.forest;
        dispatch!(self, adjacency => forest.update(adjacency, sides, rng));
    }

    /// Switch the vertices met by `walks` random walks of `length` vertices each.
    pub fn perturb(
        &self,
        cut: &mut CutAssignment,
        rng: &mut SearchRng,
        walks: usize,
        length: usize,
    ) {
        let sides = self.sides(cut);
        if sides.is_empty() {
            return;
        }
        for _ in 0..walks {
            let mut v = rng.choice(sides.len());
            for _ in 0..length {
                sides[v] ^= 1;
                let neighbors = self.graph.neighbors(v);
                if neighbors.is_empty() {
                    break;
                }
                v = neighbors[rng.choice(neighbors.len())] as usize;
            }
        }
    }

    /// Vertices the last [`forest_update`](Self::forest_update) placed.
    #[cfg(test)]
    pub(in crate::optimization) fn last_forest(&self) -> Vec<usize> {
        let members = self.forest.root.iter().enumerate();
        members
            .filter(|&(_, &root)| root != NONE)
            .map(|(v, _)| v)
            .collect()
    }

    fn sides<'a>(&self, cut: &'a mut CutAssignment) -> &'a mut [u8] {
        assert_eq!(
            cut.len(),
            self.graph.num_vertices(),
            "assignment and graph differ in vertex count"
        );
        cut.sides_mut()
    }
}

pub(super) fn passed(deadline: Option<Instant>) -> bool {
    deadline.is_some_and(|deadline| Instant::now() >= deadline)
}

#[inline(always)]
fn gain<A: Adjacency + ?Sized>(adjacency: &A, sides: &[u8], vertex: usize) -> i32 {
    let neighbors = adjacency.neighbors(vertex);
    let ones: i32 = neighbors
        .iter()
        .map(|&u| i32::from(sides[u as usize]))
        .sum();
    let excess = 2 * ones - neighbors.len() as i32;
    if sides[vertex] == 1 { excess } else { -excess }
}

fn polish<A: Adjacency + ?Sized>(adjacency: &A, sides: &mut [u8]) {
    let mut changed = true;
    while changed {
        changed = false;
        for v in 0..sides.len() {
            if gain(adjacency, sides, v) > 0 {
                sides[v] ^= 1;
                changed = true;
            }
        }
    }
}

/// `thresholds[loss]` is the acceptance probability of a loss in units of 2^-32, with
/// losses past the end never accepted.
fn anneal_sweep<A: Adjacency + ?Sized>(
    adjacency: &A,
    sides: &mut [u8],
    rng: &mut SearchRng,
    thresholds: &[u64],
) {
    for _ in 0..sides.len() {
        let v = rng.choice(sides.len());
        let gain = gain(adjacency, sides, v);
        let draw = u64::from(rng.next());
        if gain > 0
            || thresholds
                .get(gain.unsigned_abs() as usize)
                .is_some_and(|&threshold| draw < threshold)
        {
            sides[v] ^= 1;
        }
    }
}

#[derive(Debug, Clone)]
struct ForestBuffers {
    order: Vec<u32>,
    /// Union-find parent, `NONE` for a vertex outside the forest.
    root: Vec<u32>,
    /// Vertex whose insertion last saw this root.
    seen_by: Vec<u32>,
    /// Distinct trees next to the vertex being inserted.
    trees: Vec<u32>,
    parent: Vec<u32>,
    /// Forest vertices, each after its parent, in the first `visited` slots. One spare
    /// slot takes the write of a vertex that is not a child.
    visit: Vec<u32>,
    visited: usize,
    /// Best cut of the subtree with its top on side 1, minus the best with it on side 0.
    difference: Vec<i32>,
    /// What a vertex adds to the difference of a neighbor above it.
    message: Vec<i32>,
}

impl ForestBuffers {
    fn new(n: usize, max_degree: usize) -> Self {
        Self {
            order: (0..n as u32).collect(),
            root: vec![NONE; n],
            seen_by: vec![NONE; n],
            trees: Vec::with_capacity(max_degree),
            parent: vec![NONE; n],
            visit: vec![NONE; n + 1],
            visited: 0,
            difference: vec![0; n],
            message: vec![0; n],
        }
    }

    #[inline(always)]
    fn find(&mut self, mut v: u32) -> u32 {
        while self.root[v as usize] != v {
            let above = self.root[self.root[v as usize] as usize];
            self.root[v as usize] = above;
            v = above;
        }
        v
    }

    fn update<A: Adjacency + ?Sized>(
        &mut self,
        adjacency: &A,
        sides: &mut [u8],
        rng: &mut SearchRng,
    ) {
        for i in (1..self.order.len()).rev() {
            self.order.swap(i, rng.choice(i + 1));
        }
        self.grow(adjacency);
        self.visit_trees(adjacency);

        // A forest vertex reports 0 until its subtree is solved, so a sum over all
        // neighbors never counts the parent on the way up.
        for ((message, &root), &side) in self.message.iter_mut().zip(&self.root).zip(&*sides) {
            *message = i32::from(root == NONE) * (1 - 2 * i32::from(side));
        }
        for &v in self.visit[..self.visited].iter().rev() {
            let neighbors = adjacency.neighbors(v as usize);
            let difference: i32 = neighbors.iter().map(|&u| self.message[u as usize]).sum();
            self.difference[v as usize] = difference;
            self.message[v as usize] = -difference.signum();
        }
        for &v in &self.visit[..self.visited] {
            let v = v as usize;
            let mut difference = self.difference[v];
            if self.parent[v] != NONE {
                difference += 1 - 2 * i32::from(sides[self.parent[v] as usize]);
            }
            sides[v] = if difference == 0 {
                rng.choice(2) as u8
            } else {
                u8::from(difference > 0)
            };
        }
    }

    /// Insert vertices in order, skipping one that would touch the same tree twice. The
    /// root of a tree is the vertex inserted into it last.
    fn grow<A: Adjacency + ?Sized>(&mut self, adjacency: &A) {
        self.root.fill(NONE);
        self.seen_by.fill(NONE);
        'insert: for i in 0..self.order.len() {
            let v = self.order[i];
            self.trees.clear();
            for &u in adjacency.neighbors(v as usize) {
                if self.root[u as usize] == NONE {
                    continue;
                }
                let tree = self.find(u);
                if self.seen_by[tree as usize] == v {
                    continue 'insert;
                }
                self.seen_by[tree as usize] = v;
                self.trees.push(tree);
            }
            self.root[v as usize] = v;
            for &tree in &self.trees {
                self.root[tree as usize] = v;
            }
        }
    }

    /// List each tree breadth first from its root, trees in insertion order.
    fn visit_trees<A: Adjacency + ?Sized>(&mut self, adjacency: &A) {
        self.parent.fill(NONE);
        let mut end = 0;
        for &top in &self.order {
            if self.root[top as usize] != top {
                continue;
            }
            let mut next = end;
            self.visit[end] = top;
            end += 1;
            while next < end {
                let v = self.visit[next];
                next += 1;
                let above = self.parent[v as usize];
                for &u in adjacency.neighbors(v as usize) {
                    // Written without a branch, which would be taken at random.
                    let child = u != above && self.root[u as usize] != NONE;
                    self.visit[end] = u;
                    end += usize::from(child);
                    let parent = &mut self.parent[u as usize];
                    *parent = if child { v } else { *parent };
                }
            }
        }
        self.visited = end;
    }
}
