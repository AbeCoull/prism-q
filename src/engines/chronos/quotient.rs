//! A causal cone as a circuit for Pauli quotient propagation.

use super::cone::Cone;
use crate::circuit::{Circuit, Parameters};
use crate::engines::unified_pauli::quotient::{CompiledPauliQuotient, PauliQuotientOptions};
use crate::error::Result;
use crate::gates::Gate;
use crate::observable::PauliObservable;
use crate::pauli::PauliTerm;

/// Compile the Z parity on the measured vertices of `cone`. The parameters are the cost
/// angles of every layer, then the mixer angles.
pub(super) fn compile(
    cone: &Cone,
    weights: &[f64],
    max_bytes: usize,
) -> Result<CompiledPauliQuotient> {
    let (n, depth) = (cone.num_vertices(), cone.depth as usize);
    let mut circuit = Circuit::new(n, 0);
    let mut params = Parameters::new(2 * depth);
    for q in 0..n {
        circuit.add_gate(Gate::H, &[q]);
    }
    for t in 0..depth {
        for &(u, v, class) in &cone.edges {
            if t < depth - cone.dist[u as usize].min(cone.dist[v as usize]) as usize {
                let at = circuit.instructions.len();
                params.link_affine(at, t, -weights[class as usize], 0.0);
                circuit.add_gate(Gate::Rzz(0.0), &[u as usize, v as usize]);
            }
        }
        for q in 0..n {
            if t < depth - cone.dist[q] as usize {
                params.link_affine(circuit.instructions.len(), depth + t, 2.0, 0.0);
                circuit.add_gate(Gate::Rx(0.0), &[q]);
            }
        }
    }
    let parity = (0..cone.roots as usize).map(PauliTerm::z).collect();
    let observable = PauliObservable::from_terms([(1.0, parity)])?;
    let options = PauliQuotientOptions::default()
        .with_max_compile_bytes(max_bytes)
        .with_max_workspace_bytes(max_bytes);
    CompiledPauliQuotient::compile(&circuit, &observable, &params, &options)
}
