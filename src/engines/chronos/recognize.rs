//! Reading a MaxCut QAOA instance back out of a circuit.

use std::collections::BTreeMap;

use crate::circuit::{Circuit, Instruction};
use crate::error::{PrismError, Result};
use crate::gates::Gate;
use crate::graphs::Graph;

/// Disagreement allowed between the angles of one layer, relative to angles from one up to
/// a thousand. Past that it stays put, since what matters is the angle modulo a turn.
const ANGLE_TOLERANCE: f64 = 1e-12;

/// The graph and angles of a circuit that prepares a MaxCut QAOA state.
///
/// Edge weights and `gamma` only enter as products. The weight of the first edge is taken
/// as one, so a circuit whose layers use one angle each gives an unweighted graph.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct QaoaCircuit {
    pub graph: Graph,
    pub beta: Vec<f64>,
    pub gamma: Vec<f64>,
}

impl QaoaCircuit {
    /// Match `circuit` against `H` on every qubit followed by layers of `Rzz` and `Rx`.
    ///
    /// Gates are placed by the qubits they act on, not by their position, so any reordering
    /// that keeps the order on each qubit is read the same way.
    ///
    /// # Errors
    /// [`PrismError::IncompatibleBackend`] naming the first gate or layer that does not fit.
    pub fn recognize(circuit: &Circuit) -> Result<Self> {
        let reject = |reason: String| PrismError::IncompatibleBackend {
            backend: "Chronos".into(),
            reason,
        };
        let n = circuit.num_qubits;
        // Mixers seen on each qubit, `None` before its Hadamard.
        let mut layer: Vec<Option<usize>> = vec![None; n];
        let mut costs: Vec<BTreeMap<(usize, usize), f64>> = Vec::new();
        let mut mixers: Vec<Vec<f64>> = Vec::new();
        for (i, instruction) in circuit.instructions.iter().enumerate() {
            let misplaced = |what: &str| reject(format!("instruction {i}: {what}"));
            let (gate, targets) = match instruction {
                Instruction::Gate { gate, targets } => (gate, targets),
                Instruction::Barrier { .. } => continue,
                _ => return Err(misplaced("not a gate")),
            };
            match (gate, targets.as_slice()) {
                (Gate::H, &[q]) if layer[q].is_none() => layer[q] = Some(0),
                (Gate::Rzz(angle), &[a, b]) => {
                    let t = layer[a].ok_or_else(|| misplaced("cost gate before the Hadamard"))?;
                    if layer[b] != Some(t) {
                        return Err(misplaced("cost gate between two layers"));
                    }
                    if costs.len() <= t {
                        costs.resize(t + 1, BTreeMap::new());
                    }
                    *costs[t].entry((a.min(b), a.max(b))).or_insert(0.0) += angle;
                }
                (Gate::Rx(angle), &[q]) => {
                    let t = layer[q].ok_or_else(|| misplaced("mixer before the Hadamard"))?;
                    if mixers.len() <= t {
                        mixers.resize(t + 1, Vec::new());
                    }
                    mixers[t].push(*angle);
                    layer[q] = Some(t + 1);
                }
                _ => return Err(misplaced("expected H once on each qubit, Rzz or Rx")),
            }
        }
        let depth = mixers.len();
        if depth == 0 || layer.iter().any(|&t| t != Some(depth)) {
            return Err(reject("qubits do not all pass the same layers".into()));
        }
        // Cost gates after the last mixer would be read as one more layer without mixers.
        if costs.len() != depth {
            return Err(reject(
                "a layer has a mixer or cost gates but not both".into(),
            ));
        }
        let close =
            |a: f64, b: f64, scale: f64| (a - b).abs() <= ANGLE_TOLERANCE * scale.clamp(1.0, 1e3);

        let mut beta = Vec::with_capacity(depth);
        for (t, angles) in mixers.iter().enumerate() {
            if angles.iter().any(|&a| !close(a, angles[0], a.abs())) {
                return Err(reject(format!("mixer angles of layer {t} differ")));
            }
            beta.push(angles[0] / 2.0);
        }
        let edges: Vec<(usize, usize)> = costs[0].keys().copied().collect();
        // The layer with the largest angle fixes the weights to the best precision.
        let first = |t: usize| costs[t].values().next().copied().unwrap_or(0.0);
        let pivot = (0..depth).fold(0, |best, t| {
            if first(t).abs() > first(best).abs() {
                t
            } else {
                best
            }
        });
        if first(pivot) == 0.0 {
            return Err(reject(
                "the cost gates of the first edge are all trivial".into(),
            ));
        }
        let weights: Vec<f64> = costs[pivot].values().map(|a| a / first(pivot)).collect();
        let mut gamma = Vec::with_capacity(depth);
        for (t, cost) in costs.iter().enumerate() {
            if !cost.keys().eq(costs[0].keys()) {
                return Err(reject(format!(
                    "layer {t} couples other qubits than layer 0"
                )));
            }
            let base = first(t);
            let proportional = cost
                .values()
                .zip(&weights)
                .all(|(&angle, w)| close(angle, base * w, angle.abs()));
            if !proportional {
                return Err(reject(format!(
                    "cost angles of layer {t} do not scale together"
                )));
            }
            gamma.push(-base);
        }
        let graph = Graph::new(n, edges)?;
        let uniform = weights.iter().all(|&w| close(w, 1.0, 1.0));
        let graph = if uniform {
            graph
        } else {
            graph.with_weights(weights)?
        };
        Ok(Self { graph, beta, gamma })
    }
}
