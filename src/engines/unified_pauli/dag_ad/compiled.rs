//! Compiled gradient of a Hamiltonian, one graph per term, behind `Auto` shift gradients.

use super::*;

/// Exact gradient of a noiseless Hamiltonian expectation, one graph per term.
#[derive(Debug, Clone)]
pub(crate) struct CompiledPauliGradient {
    parts: Vec<PauliDagAd>,
    num_params: usize,
}

impl CompiledPauliGradient {
    pub(in crate::engines::unified_pauli) fn from_parts(
        parts: Vec<PauliDagAd>,
        num_params: usize,
    ) -> Self {
        Self { parts, num_params }
    }

    /// `<H>` and its gradient at `values`, one per parameter slot, or at the angles of
    /// the compiled circuit.
    pub(crate) fn evaluate(&self, values: Option<&[f64]>) -> (f64, Vec<f64>) {
        self.evaluate_with(values, &mut DagScratch::default())
    }

    /// [`evaluate`](Self::evaluate) at each of `bindings`, in order.
    pub(crate) fn evaluate_many<V: AsRef<[f64]> + Sync>(
        &self,
        bindings: &[V],
    ) -> Vec<(f64, Vec<f64>)> {
        let run = |scratch: &mut DagScratch, values: &V| {
            self.evaluate_with(Some(values.as_ref()), scratch)
        };
        #[cfg(feature = "parallel")]
        if splits_evaluations(
            bindings.len(),
            self.parts.iter().map(PauliDagAd::num_edges).sum(),
        ) {
            use rayon::prelude::*;
            return bindings
                .par_iter()
                .map_init(DagScratch::default, run)
                .collect();
        }
        let mut scratch = DagScratch::default();
        bindings.iter().map(|v| run(&mut scratch, v)).collect()
    }

    fn evaluate_with(&self, values: Option<&[f64]>, scratch: &mut DagScratch) -> (f64, Vec<f64>) {
        let mut gradient = vec![0.0_f64; self.num_params];
        let value = self
            .parts
            .iter()
            .map(|part| part.accumulate(values, &mut gradient, scratch))
            .fold(0.0, |sum, term| sum + term);
        (value, gradient)
    }
}

/// Trainable gates and gates in all that reach each term, or `None` when `circuit` holds an
/// instruction the Pauli basis cannot carry.
pub(crate) fn gates_reaching(
    circuit: &Circuit,
    hamiltonian: &[(f64, Vec<PauliTerm>)],
    params: &Parameters,
) -> Option<Vec<(usize, usize)>> {
    let ops = build_dag_ops(circuit, params, None).ok()?;
    let count =
        |(_, factors): &(f64, Vec<PauliTerm>)| count_reaching(circuit.num_qubits, &ops, factors);
    Some(hamiltonian.iter().map(count).collect())
}

/// [`gates_reaching`] for one `observable`. A gate off every qubit the later ones spread it
/// to commutes with it and changes nothing.
fn count_reaching(num_qubits: usize, ops: &[DagOp], observable: &[PauliTerm]) -> (usize, usize) {
    let mut support = vec![0u64; num_qubits.div_ceil(64)];
    for factor in observable {
        support[factor.qubit / 64] |= 1 << (factor.qubit % 64);
    }
    let (mut trainable, mut gates) = (0, 0);
    for op in ops.iter().rev() {
        let targets: &[usize] = match op {
            DagOp::StaticGate(_, targets) | DagOp::TrainableRot { targets, .. } => targets,
            DagOp::Channel(_, qubits) => qubits,
        };
        if targets.iter().any(|&q| get_bit(&support, q)) {
            for &q in targets {
                support[q / 64] |= 1 << (q % 64);
            }
            gates += 1;
            trainable += usize::from(matches!(op, DagOp::TrainableRot { .. }));
        }
    }
    (trainable, gates)
}
