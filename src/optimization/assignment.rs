//! Two-sided vertex assignments, their exact cut size and their CSV form.

use super::invalid;
use crate::error::{PrismError, Result};
use crate::graphs::Graph;

const CSV_HEADER: &str = "vertex,side";

/// Side, 0 or 1, of every vertex of a graph.
///
/// Methods that take a graph panic when its vertex count differs from [`len`](Self::len).
///
/// # Examples
///
/// ```
/// use prism_q::graphs::Graph;
/// use prism_q::optimization::CutAssignment;
///
/// let path = Graph::new(3, [(0, 1), (1, 2)])?;
/// let cut = CutAssignment::new(vec![0, 1, 0])?;
/// assert_eq!(cut.cut_size(&path), 2);
/// assert_eq!(cut.to_csv(), "vertex,side\n0,0\n1,1\n2,0\n");
/// # Ok::<(), prism_q::PrismError>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CutAssignment {
    sides: Vec<u8>,
}

impl CutAssignment {
    /// # Errors
    /// Rejects a side other than 0 and 1.
    pub fn new(sides: Vec<u8>) -> Result<Self> {
        match sides.iter().position(|&side| side > 1) {
            None => Ok(Self { sides }),
            Some(v) => Err(invalid(format!(
                "vertex {v} has side {}, expected 0 or 1",
                sides[v]
            ))),
        }
    }

    pub(super) fn from_signs(signs: impl Iterator<Item = bool>) -> Self {
        Self {
            sides: signs.map(u8::from).collect(),
        }
    }

    pub(super) fn sides_mut(&mut self) -> &mut [u8] {
        &mut self.sides
    }

    pub fn len(&self) -> usize {
        self.sides.len()
    }

    pub fn is_empty(&self) -> bool {
        self.sides.is_empty()
    }

    pub fn sides(&self) -> &[u8] {
        &self.sides
    }

    /// Number of edges whose endpoints lie on different sides. Edge weights are not read.
    pub fn cut_size(&self, graph: &Graph) -> u64 {
        self.check_len(graph);
        cut_size(graph, &self.sides)
    }

    /// Change of the cut size when `vertex` alone switches sides.
    pub fn flip_gain(&self, graph: &Graph, vertex: usize) -> i64 {
        self.check_len(graph);
        let side = self.sides[vertex];
        let cut = graph
            .neighbors(vertex)
            .iter()
            .filter(|&&u| self.sides[u as usize] != side)
            .count();
        graph.degree(vertex) as i64 - 2 * cut as i64
    }

    /// Vertices whose switch alone enlarges the cut, in increasing order.
    pub fn improving_vertices(&self, graph: &Graph) -> Vec<usize> {
        self.check_len(graph);
        (0..self.len())
            .filter(|&v| self.flip_gain(graph, v) > 0)
            .collect()
    }

    /// The same cut with vertex 0 on side 0.
    pub fn canonical(mut self) -> Self {
        if self.sides.first() == Some(&1) {
            self.sides.iter_mut().for_each(|side| *side ^= 1);
        }
        self
    }

    /// One row per vertex in increasing order, under a `vertex,side` header.
    pub fn to_csv(&self) -> String {
        use std::fmt::Write;
        let mut out = format!("{CSV_HEADER}\n");
        for (v, side) in self.sides.iter().enumerate() {
            writeln!(out, "{v},{side}").expect("writing to a string cannot fail");
        }
        out
    }

    /// Read the [`to_csv`](Self::to_csv) form, with rows in any order.
    ///
    /// # Errors
    /// [`PrismError::Parse`] for another header, a malformed row, a vertex outside
    /// `0..num_vertices`, a repeated vertex or a side other than 0 and 1, and
    /// [`PrismError::InvalidParameter`] when a vertex has no row.
    pub fn from_csv(text: &str, num_vertices: usize) -> Result<Self> {
        const UNSET: u8 = u8::MAX;
        let mut lines = text.trim_start_matches('\u{feff}').lines().map(str::trim);
        let header = lines.next().unwrap_or("");
        if header != CSV_HEADER {
            return Err(PrismError::Parse {
                line: 1,
                message: format!("expected the header `{CSV_HEADER}`, found `{header}`"),
            });
        }
        let mut sides = vec![UNSET; num_vertices];
        for (i, row) in lines.enumerate().filter(|(_, row)| !row.is_empty()) {
            let fail = |message: String| PrismError::Parse {
                line: i + 2,
                message,
            };
            let (vertex, side) = row
                .split_once(',')
                .and_then(|(v, s)| Some((v.trim().parse::<usize>().ok()?, s.trim())))
                .ok_or_else(|| fail(format!("expected a vertex and a side, found `{row}`")))?;
            let side = match side {
                "0" => 0,
                "1" => 1,
                other => return Err(fail(format!("expected side 0 or 1, found `{other}`"))),
            };
            match sides.get_mut(vertex) {
                None => {
                    return Err(fail(format!(
                        "vertex {vertex} is outside a graph with {num_vertices} vertices"
                    )));
                }
                Some(slot) if *slot != UNSET => {
                    return Err(fail(format!("vertex {vertex} appears more than once")));
                }
                Some(slot) => *slot = side,
            }
        }
        match sides.iter().position(|&side| side == UNSET) {
            None => Ok(Self { sides }),
            Some(v) => Err(invalid(format!("vertex {v} has no row"))),
        }
    }

    fn check_len(&self, graph: &Graph) {
        assert_eq!(
            self.len(),
            graph.num_vertices(),
            "assignment and graph differ in vertex count"
        );
    }
}

pub(super) fn cut_size(graph: &Graph, sides: &[u8]) -> u64 {
    graph
        .edges()
        .iter()
        .map(|&(u, v)| u64::from(sides[u as usize] ^ sides[v as usize]))
        .sum()
}

/// Check a claimed cut size against the edge list and return the number of uncut edges.
///
/// Counts the uncut edges at each vertex rather than calling
/// [`CutAssignment::cut_size`], so the two do not share an error.
///
/// # Errors
/// Rejects an assignment for another vertex count and a claim that differs from the count.
pub fn verify_cut(graph: &Graph, assignment: &CutAssignment, claimed: u64) -> Result<u64> {
    if assignment.len() != graph.num_vertices() {
        return Err(invalid(format!(
            "assignment covers {} vertices, the graph has {}",
            assignment.len(),
            graph.num_vertices()
        )));
    }
    let mut uncut_at = vec![0u64; assignment.len()];
    for &(u, v) in graph.edges() {
        if assignment.sides[u as usize] == assignment.sides[v as usize] {
            uncut_at[u as usize] += 1;
            uncut_at[v as usize] += 1;
        }
    }
    let uncut = uncut_at.iter().sum::<u64>() / 2;
    let cut = graph.num_edges() as u64 - uncut;
    if cut != claimed {
        return Err(invalid(format!(
            "claimed cut of {claimed} edges, the assignment cuts {cut}"
        )));
    }
    Ok(uncut)
}
