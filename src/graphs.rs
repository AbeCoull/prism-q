//! Simple undirected graphs, the input of the graph optimization problems and of the
//! engines that read a circuit's interaction graph.

use rand::seq::SliceRandom;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::error::{PrismError, Result};

/// Sizes that leave every count and offset within 32 bits.
const MAX_VERTICES: usize = i32::MAX as usize;
const MAX_EDGES: usize = MAX_VERTICES / 2;

fn invalid(message: impl Into<String>) -> PrismError {
    PrismError::InvalidParameter {
        message: message.into(),
    }
}

/// Neighbor lists of a random simple `degree`-regular graph, `degree` entries for each
/// vertex, or `None` without the memory for them.
fn pair_half_edges(n: usize, degree: usize, rng: &mut ChaCha8Rng) -> Option<Vec<u32>> {
    let (mut stubs, mut adjacent) = (Vec::<u32>::new(), Vec::<u32>::new());
    stubs.try_reserve_exact(n * degree).ok()?;
    adjacent.try_reserve_exact(n * degree).ok()?;
    adjacent.resize(n * degree, 0);
    let mut filled = vec![0; n];
    loop {
        stubs.clear();
        stubs.extend((0..n * degree).map(|s| (s / degree) as u32));
        stubs.shuffle(rng);
        filled.fill(0);
        let mut misses = 0;
        while stubs.len() > 1 && misses < 64 * degree * degree {
            let i = rng.random_range(0..stubs.len() - 1);
            let last = stubs.len() - 1;
            let (u, v) = (stubs[i] as usize, stubs[last] as usize);
            let known = &adjacent[u * degree..u * degree + filled[u]];
            if u == v || known.contains(&(v as u32)) {
                misses += 1;
                let other = rng.random_range(0..stubs.len());
                stubs.swap(other, last);
                continue;
            }
            misses = 0;
            for (from, to) in [(u, v), (v, u)] {
                adjacent[from * degree + filled[from]] = to as u32;
                filled[from] += 1;
            }
            stubs.pop();
            stubs.swap_remove(i);
        }
        if stubs.is_empty() {
            return Some(adjacent);
        }
    }
}

/// Simple undirected graph in compressed adjacency form, with optional edge weights.
///
/// Vertices are `0..num_vertices`. Edges keep the order they were given in, each stored
/// with its smaller endpoint first, and the neighbors of a vertex follow that order.
///
/// # Examples
///
/// ```
/// use prism_q::graphs::Graph;
///
/// let square = Graph::new(4, [(0, 1), (1, 2), (3, 2), (0, 3)])?;
/// assert_eq!(square.edges()[2], (2, 3));
/// assert_eq!(square.neighbors(0), [1, 3]);
/// # Ok::<(), prism_q::PrismError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Graph {
    offsets: Vec<u32>,
    neighbors: Vec<u32>,
    incident: Vec<u32>,
    edges: Vec<(u32, u32)>,
    weights: Option<Vec<f64>>,
}

impl Graph {
    /// Build an unweighted graph from its edge list.
    ///
    /// # Errors
    /// Rejects a self-loop, a repeated edge in either direction, an endpoint outside
    /// `0..num_vertices`, and sizes past the 32-bit index range.
    pub fn new(
        num_vertices: usize,
        edges: impl IntoIterator<Item = (usize, usize)>,
    ) -> Result<Self> {
        if num_vertices > MAX_VERTICES {
            return Err(invalid(format!(
                "graph has too many vertices: {num_vertices}"
            )));
        }
        let mut list = Vec::new();
        for (u, v) in edges {
            if let Some(vertex) = [u, v].into_iter().find(|&x| x >= num_vertices) {
                return Err(invalid(format!(
                    "edge ({u}, {v}) names vertex {vertex} of a graph with {num_vertices} vertices"
                )));
            }
            if u == v {
                return Err(invalid(format!("edge ({u}, {v}) is a self-loop")));
            }
            list.push((u.min(v) as u32, u.max(v) as u32));
        }
        if list.len() > MAX_EDGES {
            return Err(invalid(format!("graph has too many edges: {}", list.len())));
        }
        let mut sorted = list.clone();
        sorted.sort_unstable();
        if let Some(pair) = sorted.windows(2).find(|pair| pair[0] == pair[1]) {
            let (u, v) = pair[0];
            return Err(invalid(format!("edge ({u}, {v}) appears more than once")));
        }

        let mut offsets = vec![0u32; num_vertices + 1];
        for &(u, v) in &list {
            offsets[u as usize + 1] += 1;
            offsets[v as usize + 1] += 1;
        }
        for v in 0..num_vertices {
            offsets[v + 1] += offsets[v];
        }
        let mut next = offsets.clone();
        let mut neighbors = vec![0; 2 * list.len()];
        let mut incident = vec![0; 2 * list.len()];
        for (e, &(u, v)) in list.iter().enumerate() {
            for (from, to) in [(u, v), (v, u)] {
                let slot = next[from as usize] as usize;
                neighbors[slot] = to;
                incident[slot] = e as u32;
                next[from as usize] += 1;
            }
        }
        Ok(Self {
            offsets,
            neighbors,
            incident,
            edges: list,
            weights: None,
        })
    }

    /// Attach one weight per edge, in edge order.
    ///
    /// # Errors
    /// Rejects a wrong number of weights and weights that are not finite.
    pub fn with_weights(mut self, weights: Vec<f64>) -> Result<Self> {
        if weights.len() != self.edges.len() {
            return Err(invalid(format!(
                "expected {} edge weights, got {}",
                self.edges.len(),
                weights.len()
            )));
        }
        if let Some(e) = weights.iter().position(|w| !w.is_finite()) {
            return Err(invalid(format!("weight of edge {e} is not finite")));
        }
        self.weights = Some(weights);
        Ok(self)
    }

    /// Read an unweighted edge list from CSV text under a `u,v` header, zero based.
    ///
    /// `num_vertices` defaults to one past the largest endpoint, so pass it when trailing
    /// vertices are isolated.
    ///
    /// # Errors
    /// [`PrismError::Parse`] for another header, a wrong field count or a field that is
    /// not an index, and the conditions of [`Graph::new`].
    pub fn from_csv(text: &str, num_vertices: Option<usize>) -> Result<Self> {
        let parse = |line: usize, message: String| PrismError::Parse { line, message };
        let mut lines = text
            .trim_start_matches('\u{feff}')
            .lines()
            .enumerate()
            .map(|(i, line)| (i + 1, line.trim()));
        match lines.next() {
            Some((_, "u,v")) => {}
            other => {
                let found = other.map_or("", |(_, line)| line);
                return Err(parse(
                    1,
                    format!("expected the edge list header `u,v`, found `{found}`"),
                ));
            }
        }
        let mut edges = Vec::new();
        for (line, row) in lines.filter(|(_, row)| !row.is_empty()) {
            let mut fields = row.split(',').map(|f| f.trim().parse::<usize>());
            match (fields.next(), fields.next(), fields.next()) {
                (Some(Ok(u)), Some(Ok(v)), None) => edges.push((u, v)),
                _ => {
                    return Err(parse(
                        line,
                        format!("expected two vertex indices, found `{row}`"),
                    ));
                }
            }
        }
        let needed = edges.iter().map(|&(u, v)| u.max(v).saturating_add(1)).max();
        Self::new(num_vertices.or(needed).unwrap_or(0), edges)
    }

    /// Draw a simple `degree`-regular graph by pairing half-edges, joining a pair only when
    /// it makes neither a loop nor a repeated edge and starting over when none is left.
    /// Above half of the possible degree the missing edges are drawn instead. Edges come out
    /// sorted.
    ///
    /// The distribution is close to uniform for a fixed degree, not exactly uniform.
    ///
    /// # Errors
    /// Rejects an odd `num_vertices * degree`, `degree >= num_vertices`, and a graph past the
    /// size limits of [`new`](Self::new) or the memory at hand.
    pub fn random_regular(num_vertices: usize, degree: usize, seed: u64) -> Result<Self> {
        let too_large = || {
            invalid(format!(
                "a {degree}-regular graph on {num_vertices} vertices is too large"
            ))
        };
        if degree >= num_vertices.max(1) || num_vertices % 2 * (degree % 2) == 1 {
            return Err(invalid(format!(
                "no simple {degree}-regular graph on {num_vertices} vertices"
            )));
        }
        let ends = num_vertices
            .checked_mul(degree)
            .filter(|_| num_vertices <= MAX_VERTICES);
        let ends = ends
            .filter(|&ends| ends / 2 <= MAX_EDGES)
            .ok_or_else(too_large)?;
        let mut edges: Vec<(usize, usize)> = Vec::new();
        edges.try_reserve_exact(ends / 2).map_err(|_| too_large())?;
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let missing = num_vertices.saturating_sub(1) - degree;
        if missing < degree {
            let absent = pair_half_edges(num_vertices, missing, &mut rng).ok_or_else(too_large)?;
            let mut keep = vec![true; num_vertices];
            for u in 0..num_vertices {
                let skipped = &absent[u * missing..(u + 1) * missing];
                skipped.iter().for_each(|&v| keep[v as usize] = false);
                edges.extend((u + 1..num_vertices).filter(|&v| keep[v]).map(|v| (u, v)));
                skipped.iter().for_each(|&v| keep[v as usize] = true);
            }
        } else {
            let adjacent = pair_half_edges(num_vertices, degree, &mut rng).ok_or_else(too_large)?;
            for u in 0..num_vertices {
                let list = &adjacent[u * degree..(u + 1) * degree];
                let later = list.iter().map(|&v| (u, v as usize)).filter(|(u, v)| u < v);
                edges.extend(later);
            }
            edges.sort_unstable();
        }
        Self::new(num_vertices, edges)
    }

    pub fn num_vertices(&self) -> usize {
        self.offsets.len() - 1
    }

    pub fn num_edges(&self) -> usize {
        self.edges.len()
    }

    /// Edges in input order, smaller endpoint first.
    pub fn edges(&self) -> &[(u32, u32)] {
        &self.edges
    }

    /// # Panics
    /// Panics when `vertex` is outside the graph.
    pub fn neighbors(&self, vertex: usize) -> &[u32] {
        &self.neighbors[self.span(vertex)]
    }

    /// Indices into [`edges`](Self::edges) aligned with [`neighbors`](Self::neighbors).
    ///
    /// # Panics
    /// Panics when `vertex` is outside the graph.
    pub fn incident_edges(&self, vertex: usize) -> &[u32] {
        &self.incident[self.span(vertex)]
    }

    /// # Panics
    /// Panics when `vertex` is outside the graph.
    pub fn degree(&self, vertex: usize) -> usize {
        self.span(vertex).len()
    }

    pub fn max_degree(&self) -> usize {
        (0..self.num_vertices())
            .map(|v| self.degree(v))
            .max()
            .unwrap_or(0)
    }

    /// Edge weights in edge order, `None` for an unweighted graph.
    pub fn weights(&self) -> Option<&[f64]> {
        self.weights.as_deref()
    }

    fn span(&self, vertex: usize) -> std::ops::Range<usize> {
        self.offsets[vertex] as usize..self.offsets[vertex + 1] as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adjacency_follows_edge_order() {
        let g = Graph::new(5, [(3, 0), (0, 1), (1, 3)]).unwrap();
        assert_eq!(g.edges(), [(0, 3), (0, 1), (1, 3)]);
        assert_eq!(g.neighbors(0), [3, 1]);
        assert_eq!(g.incident_edges(3), [0, 2]);
        assert_eq!((g.degree(4), g.max_degree()), (0, 2));
    }

    #[test]
    fn malformed_graphs_are_rejected() {
        for edges in [vec![(0, 3)], vec![(1, 1)], vec![(0, 1), (1, 0)]] {
            assert!(Graph::new(3, edges.clone()).is_err(), "{edges:?}");
        }
        let g = Graph::new(3, [(0, 1)]).unwrap();
        assert!(g.clone().with_weights(vec![]).is_err());
        assert!(g.with_weights(vec![f64::NAN]).is_err());
        assert_eq!(Graph::new(0, []).unwrap().num_vertices(), 0);
    }

    #[test]
    fn csv_errors_name_the_line() {
        let g = Graph::from_csv("\u{feff}u,v\r\n0,2\r\n\r\n1,2\r\n", Some(5)).unwrap();
        assert_eq!((g.num_vertices(), g.num_edges()), (5, 2));
        for (text, bad) in [
            ("", 1),
            ("a,b\n0,1", 1),
            ("u,v\n0,1\n0;2", 3),
            ("u,v\n0,1,2", 2),
            ("u,v\n-1,2", 2),
            ("u,v\n0,1.5", 2),
        ] {
            match Graph::from_csv(text, None) {
                Err(PrismError::Parse { line, .. }) => assert_eq!(line, bad, "{text:?}"),
                other => panic!("{text:?} gave {other:?}"),
            }
        }
        assert!(Graph::from_csv("u,v\n0,7", Some(4)).is_err());
    }

    #[test]
    fn random_regular_is_simple_regular_and_seeded() {
        for (n, d) in [
            (4, 3),
            (10, 3),
            (50, 4),
            (1000, 3),
            (7, 0),
            (60, 57),
            (41, 20),
            (30, 29),
        ] {
            let g = Graph::random_regular(n, d, 7).unwrap();
            assert!((0..n).all(|v| g.degree(v) == d));
            assert_eq!(g, Graph::random_regular(n, d, 7).unwrap());
        }
        assert!(Graph::random_regular(5, 3, 1).is_err());
        for (n, d) in [(1_000_000_000_000, 3), (1 << 62, 4), (usize::MAX, 2)] {
            assert!(Graph::random_regular(n, d, 1).is_err());
        }
        assert!(Graph::random_regular(3, 3, 1).is_err());
    }
}
