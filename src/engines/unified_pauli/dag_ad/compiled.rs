//! Per-term exact DAGs behind the shift gradient `Auto` compiles, and the budget that
//! stops a compile dearer than the runs it replaces.

use std::sync::atomic::{AtomicU64, Ordering};

use super::*;

/// Limits an automatic compile stops at, shared by the terms compiling at once. The
/// edges a compile writes do not depend on how its terms are scheduled, so whether it
/// finishes does not either.
pub(super) struct CompileBudget {
    max_terms: usize,
    max_edges: u64,
    edges: AtomicU64,
}

impl CompileBudget {
    /// Record `edges` more, returning whether the compile may go on with `terms` strings
    /// and `left` of its `total` gates to go. A term that passes a quarter of the limit
    /// before half its gates is refused there, since the rest would grow it further.
    /// Once one term is refused the others stop at their next gate.
    pub(super) fn charge(&self, terms: usize, edges: u64, left: usize, total: usize) -> bool {
        let spent = self.edges.fetch_add(edges, Ordering::Relaxed) + edges;
        let max_terms = if 2 * left > total {
            self.max_terms / 4
        } else {
            self.max_terms
        };
        let within = terms <= max_terms && spent <= self.max_edges;
        if !within {
            self.edges.store(u64::MAX / 2, Ordering::Relaxed);
        }
        within
    }
}

/// Exact gradient of a noiseless Hamiltonian expectation, one Pauli DAG per term.
///
/// Each term compiles against only the gates that reach it, which is far less work
/// than one DAG over the whole Hamiltonian when terms are local.
#[derive(Debug, Clone)]
pub(crate) struct CompiledPauliGradient {
    parts: Vec<PauliDagAd>,
    num_params: usize,
}

impl CompiledPauliGradient {
    /// Compile `hamiltonian`, or return `None` when a term passes `max_terms` Pauli
    /// strings, when the DAGs need more edges than `max_edges` allows, or when
    /// `circuit` holds an instruction the Pauli basis cannot carry.
    ///
    /// `max_edges` receives, per term, how many trainable gates and how many gates
    /// reach it.
    pub(crate) fn compile_within(
        circuit: &Circuit,
        hamiltonian: &[(f64, Vec<PauliTerm>)],
        params: &Parameters,
        max_terms: usize,
        max_edges: impl FnOnce(&[(usize, usize)]) -> u64,
    ) -> Option<Self> {
        let ops = build_dag_ops(circuit, params, None).ok()?;
        let n = circuit.num_qubits;
        let num_params = params.num_slots();
        let reach: Vec<Vec<&DagOp>> = hamiltonian
            .iter()
            .map(|(_, factors)| ops_reaching(n, &ops, factors))
            .collect();
        let counts: Vec<(usize, usize)> = reach
            .iter()
            .map(|ops| {
                let trainable = ops
                    .iter()
                    .filter(|op| matches!(op, DagOp::TrainableRot { .. }));
                (trainable.count(), ops.len())
            })
            .collect();
        let budget = CompileBudget {
            max_terms,
            max_edges: max_edges(&counts),
            edges: AtomicU64::new(0),
        };
        let options = PauliDagOptions::default().with_max_terms(0);
        let compile = |(term, ops): (&(f64, Vec<PauliTerm>), &Vec<&DagOp>)| {
            with_spd_key!(n, K => compile_typed::<K>(
                n,
                std::slice::from_ref(term),
                num_params,
                ops.iter().copied(),
                &options,
                Some(&budget),
            ))
            .ok()
            .flatten()
        };
        #[cfg(feature = "parallel")]
        let parts: Option<Vec<PauliDagAd>> = {
            use rayon::prelude::*;
            hamiltonian.par_iter().zip(&reach).map(compile).collect()
        };
        #[cfg(not(feature = "parallel"))]
        let parts: Option<Vec<PauliDagAd>> = hamiltonian.iter().zip(&reach).map(compile).collect();
        Some(Self {
            parts: parts?,
            num_params,
        })
    }

    /// `<H>` and its gradient at `values`, one per parameter slot, or at the angles of
    /// the compiled circuit.
    pub(crate) fn evaluate(&self, values: Option<&[f64]>) -> (f64, Vec<f64>) {
        let mut gradient = vec![0.0_f64; self.num_params];
        let mut scratch = DagScratch::default();
        let value = self
            .parts
            .iter()
            .map(|part| part.accumulate(values, &mut gradient, &mut scratch))
            .fold(0.0, |sum, term| sum + term);
        (value, gradient)
    }
}

/// The unitary `ops` that can reach `observable`, last gate first. A gate off every
/// qubit the later ones spread it to commutes with it and changes nothing.
fn ops_reaching<'a>(
    num_qubits: usize,
    ops: &'a [DagOp],
    observable: &[PauliTerm],
) -> Vec<&'a DagOp> {
    let mut support = vec![0u64; num_qubits.div_ceil(64)];
    for factor in observable {
        support[factor.qubit / 64] |= 1 << (factor.qubit % 64);
    }
    let mut kept = Vec::new();
    for op in ops.iter().rev() {
        let targets: &[usize] = match op {
            DagOp::StaticGate(_, targets) | DagOp::TrainableRot { targets, .. } => targets,
            DagOp::Channel(_, qubits) => qubits,
        };
        if targets.iter().any(|&q| get_bit(&support, q)) {
            for &q in targets {
                support[q / 64] |= 1 << (q % 64);
            }
            kept.push(op);
        }
    }
    kept
}
