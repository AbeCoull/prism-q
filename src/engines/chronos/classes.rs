//! Grouping of causal cones that a relabeling of vertices maps onto each other.

use super::cone::Cone;
use crate::rng::splitmix64;

/// Matching steps spent per cone vertex before two cones are kept apart. Keeping equal
/// cones apart costs a contraction and never an error.
const MATCH_STEPS_PER_VERTEX: usize = 64;

/// A cone with vertex colors that every isomorphism onto another cone preserves.
#[derive(Debug, Clone)]
pub(super) struct ColoredCone {
    pub(super) cone: Cone,
    colors: Vec<u64>,
    /// Vertices in matching order: the measured ones, the rest of what lies on cycles or
    /// between them, then the trees hanging off. Stable colors settle a hanging tree without
    /// a wrong turn, so only the few vertices before them are ever matched twice.
    order: Vec<u32>,
    /// Equal for isomorphic cones. Unequal cones may share it.
    pub(super) key: u64,
}

fn pair(a: u64, b: u64) -> u64 {
    splitmix64(a.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ b.rotate_left(32))
}

impl ColoredCone {
    /// Refine colors by the multiset of neighboring colors until no class splits.
    pub(super) fn new(cone: Cone) -> Self {
        let n = cone.num_vertices();
        let mut colors: Vec<u64> = (0..n)
            .map(|v| {
                let measured = u64::from((v as u32) < cone.roots);
                pair(
                    u64::from(cone.dist[v]) << 1 | measured,
                    cone.adjacent(v).len() as u64,
                )
            })
            .collect();
        let mut sorted = Vec::with_capacity(n);
        let mut count = distinct(&colors, &mut sorted);
        let mut next = vec![0; n];
        loop {
            for (v, slot) in next.iter_mut().enumerate() {
                let around = cone.adjacent(v).iter().fold(0u64, |sum, &(w, class)| {
                    sum.wrapping_add(pair(colors[w as usize], u64::from(class) + 1))
                });
                *slot = pair(colors[v], around);
            }
            std::mem::swap(&mut colors, &mut next);
            let refined = distinct(&colors, &mut sorted);
            if refined <= count {
                break;
            }
            count = refined;
        }
        let key = colors
            .iter()
            .fold(pair(n as u64, cone.edges.len() as u64), |sum, &c| {
                sum.wrapping_add(splitmix64(c))
            });
        let order = matching_order(&cone);
        Self {
            cone,
            colors,
            order,
            key,
        }
    }

    /// Whether a bijection of vertices maps this cone onto `other`, taking measured
    /// vertices to measured vertices and every edge to an edge of its weight class.
    ///
    /// The bijection is constructed, so `true` never rests on a hash. `false` may also mean
    /// the search gave up.
    pub(super) fn is_isomorphic(&self, other: &Self) -> bool {
        let n = self.cone.num_vertices();
        if self.key != other.key
            || n != other.cone.num_vertices()
            || self.cone.edges.len() != other.cone.edges.len()
            || (self.cone.roots, self.cone.depth) != (other.cone.roots, other.cone.depth)
        {
            return false;
        }
        let roots = self.cone.roots as usize;
        const FREE: u32 = u32::MAX;
        let mut image = vec![FREE; n];
        let mut used = vec![false; n];
        // Candidate each vertex tries next.
        let mut choice = vec![0usize; n];
        let mut budget = MATCH_STEPS_PER_VERTEX * n;
        let mut at = 0;
        while at < n {
            if budget == 0 {
                return false;
            }
            budget -= 1;
            let v = self.order[at] as usize;
            let candidate = if v < roots {
                (choice[v] < roots).then_some(choice[v] as u32)
            } else {
                // A cone is grown from its measured vertices, so one neighbor is matched.
                let around = self.cone.adjacent(v).iter();
                let anchor = around.map(|&(w, _)| image[w as usize]).find(|&i| i != FREE);
                anchor
                    .and_then(|a| other.cone.adjacent(a as usize).get(choice[v]))
                    .map(|&(w, _)| w)
            };
            let Some(candidate) = candidate else {
                choice[v] = 0;
                if at == 0 {
                    return false;
                }
                at -= 1;
                let v = self.order[at] as usize;
                used[image[v] as usize] = false;
                image[v] = FREE;
                continue;
            };
            choice[v] += 1;
            if used[candidate as usize]
                || self.colors[v] != other.colors[candidate as usize]
                || !self.edges_agree(v, candidate, &image, other)
            {
                continue;
            }
            image[v] = candidate;
            used[candidate as usize] = true;
            at += 1;
        }
        // Every edge landed on an edge, injectively, and the counts are equal.
        true
    }

    /// Whether each edge from `v` to an already matched vertex exists at `candidate`.
    fn edges_agree(&self, v: usize, candidate: u32, image: &[u32], other: &Self) -> bool {
        let around = other.cone.adjacent(candidate as usize);
        self.cone
            .adjacent(v)
            .iter()
            .filter(|&&(w, _)| image[w as usize] != u32::MAX)
            .all(|&(w, class)| around.contains(&(image[w as usize], class)))
    }
}

fn matching_order(cone: &Cone) -> Vec<u32> {
    let n = cone.num_vertices();
    let mut degree: Vec<u32> = (0..n).map(|v| cone.adjacent(v).len() as u32).collect();
    let hangs = |v: usize, degree: u32| v >= cone.roots as usize && degree == 1;
    let mut stack: Vec<u32> = (0..n as u32)
        .filter(|&v| hangs(v as usize, degree[v as usize]))
        .collect();
    while let Some(v) = stack.pop() {
        degree[v as usize] = 0;
        for &(w, _) in cone.adjacent(v as usize) {
            if degree[w as usize] > 0 {
                degree[w as usize] -= 1;
                if hangs(w as usize, degree[w as usize]) {
                    stack.push(w);
                }
            }
        }
    }
    let core = |&v: &u32| v < cone.roots || degree[v as usize] > 0;
    let mut order: Vec<u32> = (0..n as u32).filter(core).collect();
    order.extend((0..n as u32).filter(|v| !core(v)));
    order
}

fn distinct(colors: &[u64], sorted: &mut Vec<u64>) -> usize {
    sorted.clear();
    sorted.extend_from_slice(colors);
    sorted.sort_unstable();
    sorted.dedup();
    sorted.len()
}
