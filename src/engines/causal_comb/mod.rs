//! Causal Process Tensor (Quantum Comb) Cavity Belief Propagation engine.
//!
//! Inverts the conventional forward in time simulation axis by evolving temporal memory
//! horizontally across graph edges in the folded Schwinger-Keldysh Pauli-transfer basis
//! `{I, X, Y, Z} / sqrt(2)`. Each directed edge `u -> v` carries a real 1D temporal MPS
//! (process tensor) of length `T` and temporal memory bond dimension `D_M`, compressed via
//! Thin QR left canonicalization and pinned to the causal mode right-to-left SVD sweeps that
//! preserve trace-preserving causality at any `D_M >= 1`.
//!
//! Native support includes non-Clifford 1q/2q unitaries (including dual-unitary `SWAP*Rzz`
//! gates), non-Pauli CPTP noise (`AmplitudeDamping`, `ThermalRelaxation`, `Kraus2q`),
//! resets, and mid-circuit measurement instruments (`apply_measure_z`,
//! `apply_measure_z_feedforward_x`). Exact on arbitrary trees and 1D chains.

mod cavity;
mod circuit;
mod loop_corr;
mod mps;
#[cfg(test)]
mod tests;

use std::f64::consts::{FRAC_1_SQRT_2, SQRT_2};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::backend::mpo::ptm::ptm_1q_from_unitary;
use crate::backend::tensor_linalg::{SvdWorkspace, ThinQr};
use crate::error::{PrismError, Result};
use crate::gates::Gate;
use crate::pauli::PauliAxis;

use cavity::{IncidentEdge, compute_directed_message, eval_qubit_bloch_with_combs};
use circuit::compose_1q;
use mps::{EdgeSchmidt, TemporalMps};

pub use circuit::CombCircuit;
pub use loop_corr::{CausalCombLoopResult, LoopCorrectionOptions};

/// Initial `|0><0|` state in `{I, X, Y, Z} / sqrt(2)`: `(I + Z) / 2 = (e_0 + e_3) / sqrt(2)`.
pub(super) const INIT_ZERO_VEC: [f64; 4] = [FRAC_1_SQRT_2, 0.0, 0.0, FRAC_1_SQRT_2];

/// Final trace functional `Tr(rho) = sqrt(2) <e_0 | rho>`.
pub(super) const TRACE_COVEC: [f64; 4] = [SQRT_2, 0.0, 0.0, 0.0];

/// Non-selective projective Z measurement PTM: `rho -> P_0 rho P_0 + P_1 rho P_1`.
pub(super) const MEASURE_Z_PTM_1Q: [[f64; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

/// Relative singular value floor when factoring 16x16 2-qubit PTMs into edge Schmidt ops.
pub(super) const SCHMIDT_REL_EPS: f64 = 1e-12;

/// Reusable thread-local linear algebra scratch buffers for QR and SVD sweeps.
#[derive(Default)]
pub(super) struct CombScratch {
    pub(super) qr: ThinQr<f64>,
    pub(super) svd: SvdWorkspace<f64>,
}

/// Configuration for [`solve_cavity_combs`].
#[derive(Debug, Clone, Copy)]
pub struct CausalCombOptions {
    /// Maximum temporal memory bond dimension `D_M` kept on each directed edge comb (default `16`).
    pub max_memory_dim: usize,
    /// Relative SVD cutoff for temporal comb compression (default `1e-10`).
    pub svd_epsilon: f64,
    /// Maximum synchronous cavity belief propagation iterations (default `24`).
    pub max_bp_iters: usize,
    /// Convergence threshold on the maximum Bloch vector shift between BP iterations (default `1e-7`).
    pub convergence_tol: f64,
}

impl Default for CausalCombOptions {
    fn default() -> Self {
        Self {
            max_memory_dim: 16,
            svd_epsilon: 1e-10,
            max_bp_iters: 24,
            convergence_tol: 1e-7,
        }
    }
}

pub(super) fn validate_comb_options(options: CausalCombOptions) -> Result<()> {
    if options.max_memory_dim == 0 {
        return Err(PrismError::InvalidParameter {
            message: "causal_comb max_memory_dim must be at least 1".to_string(),
        });
    }
    if !(0.0..1.0).contains(&options.svd_epsilon) || !options.svd_epsilon.is_finite() {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "causal_comb svd_epsilon must lie in [0, 1), got {}",
                options.svd_epsilon
            ),
        });
    }
    if options.max_bp_iters == 0 {
        return Err(PrismError::InvalidParameter {
            message: "causal_comb max_bp_iters must be at least 1".to_string(),
        });
    }
    if !options.convergence_tol.is_finite() || options.convergence_tol < 0.0 {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "causal_comb convergence_tol must be finite and non-negative, got {}",
                options.convergence_tol
            ),
        });
    }
    Ok(())
}

/// Operator-Schmidt factorization of a 2-qubit CPTP PTM across edge `(u, v)`.
///
/// Satisfies `sum_alpha u_ops[alpha][r0][c0] * v_ops[alpha][r1][c1] = PTM[4*r0+r1][4*c0+c1]`.
/// Converged cavity process tensor state supporting fast local observable and differential
/// queries on any qubit without rerunning belief propagation.
pub struct CausalCombState {
    circuit: CombCircuit,
    schmidts: Vec<Vec<EdgeSchmidt>>,
    /// Sorted once per-vertex incident edges in ascending `(slot, edge_id)` order.
    adj: Vec<Vec<IncidentEdge>>,
    /// Directed messages: index `2 * edge_id` is `u -> v`, `2 * edge_id + 1` is `v -> u`.
    messages: Vec<TemporalMps>,
    pub bp_iters: usize,
    pub converged: bool,
    pub max_message_delta: f64,
    pub max_truncation_discarded: f64,
    pub peak_memory_dim: usize,
    pub mean_memory_dim: f64,
}

/// Observable evaluation outcome on a converged [`CausalCombState`].
#[derive(Debug, Clone, Copy)]
pub struct CausalCombObservableResult {
    /// Expectation `<P_q(T)> = Tr(P_q rho_q(T)) / Tr(rho_q(T))`.
    pub expectation: f64,
    /// Normalized trace component (`state[0] * sqrt(2)` after at each step rescaling); always
    /// positive for physical combs.
    pub trace_norm: f64,
}

/// Full single-qubit Bloch vector `(<X>, <Y>, <Z>)` and trace diagnostic.
#[derive(Debug, Clone, Copy)]
pub struct CausalCombBlochResult {
    pub bloch: [f64; 3],
    pub trace_norm: f64,
}

/// Run synchronous Causal Process Tensor Cavity Belief Propagation on `circuit`.
///
/// Converges in at most `diameter(G)` iterations on any tree (including 1D chains) and
/// runs parallel edge updates across Rayon workers when the `parallel` feature is enabled.
#[allow(clippy::needless_range_loop)]
pub fn solve_cavity_combs(
    circuit: &CombCircuit,
    options: CausalCombOptions,
) -> Result<CausalCombState> {
    validate_comb_options(options)?;

    let n = circuit.num_qubits;
    let t_len = circuit.num_cycles;
    let num_edges = circuit.edges.len();

    let mut schmidts = vec![Vec::with_capacity(num_edges); t_len];
    for t in 0..t_len {
        for e in 0..num_edges {
            if circuit.edge_active[t][e] {
                schmidts[t].push(EdgeSchmidt::from_ptm_2q(&circuit.edge_ptm[t][e]));
            } else {
                schmidts[t].push(EdgeSchmidt::identity());
            }
        }
    }

    let mut adj: Vec<Vec<IncidentEdge>> = vec![Vec::new(); n];
    for (edge_id, &(u, v)) in circuit.edges.iter().enumerate() {
        let slot = circuit.edge_slots[edge_id];
        let dir_uv = 2 * edge_id;
        let dir_vu = 2 * edge_id + 1;
        adj[u].push(IncidentEdge {
            edge_id,
            side: 0,
            slot,
            incoming_dir_id: dir_vu,
            outgoing_dir_id: dir_uv,
        });
        adj[v].push(IncidentEdge {
            edge_id,
            side: 1,
            slot,
            incoming_dir_id: dir_uv,
            outgoing_dir_id: dir_vu,
        });
    }
    for inc_list in &mut adj {
        inc_list.sort_by_key(|inc| (inc.slot, inc.edge_id));
    }

    let mut messages: Vec<TemporalMps> = Vec::with_capacity(2 * num_edges);
    for e in 0..num_edges {
        let ranks: Vec<usize> = (0..t_len).map(|t| schmidts[t][e].rank()).collect();
        let u_ops: Vec<&[[[f64; 4]; 4]]> = (0..t_len)
            .map(|t| schmidts[t][e].u_ops.as_slice())
            .collect();
        let v_ops: Vec<&[[[f64; 4]; 4]]> = (0..t_len)
            .map(|t| schmidts[t][e].v_ops.as_slice())
            .collect();
        let c_uv: Vec<&[f64]> = (0..t_len)
            .map(|t| schmidts[t][e].causal_for_uv.as_slice())
            .collect();
        let c_vu: Vec<&[f64]> = (0..t_len)
            .map(|t| schmidts[t][e].causal_for_vu.as_slice())
            .collect();
        messages.push(TemporalMps::trivial(&ranks, &u_ops, &c_uv));
        messages.push(TemporalMps::trivial(&ranks, &v_ops, &c_vu));
    }

    let mut dir_tasks: Vec<(usize, IncidentEdge)> = Vec::with_capacity(2 * num_edges);
    for (u, inc_list) in adj.iter().enumerate() {
        for &inc in inc_list {
            dir_tasks.push((u, inc));
        }
    }
    dir_tasks.sort_by_key(|&(_, inc)| inc.outgoing_dir_id);

    let mut prev_bloch = vec![[0.0f64; 3]; n];
    let mut max_trunc = 0.0f64;
    let mut bp_iters = 0usize;
    let mut converged = false;
    let mut max_delta = f64::INFINITY;

    for iter in 0..options.max_bp_iters {
        bp_iters = iter + 1;
        #[cfg(feature = "parallel")]
        let updated: Vec<(TemporalMps, f64)> = dir_tasks
            .par_iter()
            .map_init(CombScratch::default, |scratch, &(u, inc)| {
                compute_directed_message(
                    circuit, &schmidts, &adj, &messages, u, inc, options, scratch,
                )
            })
            .collect();
        #[cfg(not(feature = "parallel"))]
        let updated: Vec<(TemporalMps, f64)> = {
            let mut scratch = CombScratch::default();
            dir_tasks
                .iter()
                .map(|&(u, inc)| {
                    compute_directed_message(
                        circuit,
                        &schmidts,
                        &adj,
                        &messages,
                        u,
                        inc,
                        options,
                        &mut scratch,
                    )
                })
                .collect()
        };

        for (dir_id, (msg, disc)) in updated.into_iter().enumerate() {
            messages[dir_id] = msg;
            max_trunc = max_trunc.max(disc);
        }

        // Check convergence across all three Bloch components `(X, Y, Z)` on every qubit.
        #[cfg(feature = "parallel")]
        let cur_bloch: Vec<[f64; 3]> = (0..n)
            .into_par_iter()
            .map_init(CombScratch::default, |scratch, q| {
                eval_qubit_bloch_with_combs(
                    circuit, &schmidts, &adj, &messages, q, None, options, scratch,
                )
                .bloch
            })
            .collect();
        #[cfg(not(feature = "parallel"))]
        let cur_bloch: Vec<[f64; 3]> = {
            let mut scratch = CombScratch::default();
            (0..n)
                .map(|q| {
                    eval_qubit_bloch_with_combs(
                        circuit,
                        &schmidts,
                        &adj,
                        &messages,
                        q,
                        None,
                        options,
                        &mut scratch,
                    )
                    .bloch
                })
                .collect()
        };

        max_delta = cur_bloch
            .iter()
            .zip(&prev_bloch)
            .flat_map(|(a, b)| {
                [
                    (a[0] - b[0]).abs(),
                    (a[1] - b[1]).abs(),
                    (a[2] - b[2]).abs(),
                ]
            })
            .fold(0.0f64, f64::max);
        prev_bloch = cur_bloch;

        if iter > 0 && max_delta <= options.convergence_tol {
            converged = true;
            break;
        }
    }

    let peak_memory_dim = messages
        .iter()
        .map(TemporalMps::max_bond_dim)
        .max()
        .unwrap_or(1);
    let mean_memory_dim = if messages.is_empty() {
        1.0
    } else {
        messages
            .iter()
            .map(|m| m.max_bond_dim() as f64)
            .sum::<f64>()
            / (messages.len() as f64)
    };

    Ok(CausalCombState {
        circuit: circuit.clone(),
        schmidts,
        adj,
        messages,
        bp_iters,
        converged,
        max_message_delta: max_delta,
        max_truncation_discarded: max_trunc,
        peak_memory_dim,
        mean_memory_dim,
    })
}

impl CausalCombState {
    /// Evaluate the full single-qubit Bloch vector `(<X>, <Y>, <Z>)` on `qubit`.
    pub fn bloch_vector(
        &self,
        qubit: usize,
        options: CausalCombOptions,
    ) -> Result<CausalCombBlochResult> {
        validate_comb_options(options)?;
        if qubit >= self.circuit.num_qubits {
            return Err(PrismError::InvalidQubit {
                index: qubit,
                register_size: self.circuit.num_qubits,
            });
        }
        let mut scratch = CombScratch::default();
        Ok(eval_qubit_bloch_with_combs(
            &self.circuit,
            &self.schmidts,
            &self.adj,
            &self.messages,
            qubit,
            None,
            options,
            &mut scratch,
        ))
    }

    /// Evaluate `<P_q(T)>` on `qubit` from the converged incoming cavity combs.
    pub fn expectation_1q(
        &self,
        qubit: usize,
        axis: PauliAxis,
        options: CausalCombOptions,
    ) -> Result<CausalCombObservableResult> {
        let res = self.bloch_vector(qubit, options)?;
        let expectation = match axis {
            PauliAxis::X => res.bloch[0],
            PauliAxis::Y => res.bloch[1],
            PauliAxis::Z => res.bloch[2],
        };
        Ok(CausalCombObservableResult {
            expectation,
            trace_norm: res.trace_norm,
        })
    }

    /// Evaluate the differential shift `<P_q(T)>_pert - <P_q(T)>_base` after composing on the left
    /// `perturbed_gate` onto `qubit`'s local map in `cycle` (`None` perturbs every cycle
    /// `0..num_cycles`, `Some(t)` perturbs only cycle `t`), reusing cached bath cavity combs.
    pub fn local_differential_1q(
        &self,
        qubit: usize,
        axis: PauliAxis,
        perturbed_gate: &Gate,
        cycle: Option<usize>,
        options: CausalCombOptions,
    ) -> Result<f64> {
        validate_comb_options(options)?;
        if qubit >= self.circuit.num_qubits {
            return Err(PrismError::InvalidQubit {
                index: qubit,
                register_size: self.circuit.num_qubits,
            });
        }
        if let Some(t) = cycle
            && t >= self.circuit.num_cycles
        {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "cycle {t} out of range (num_cycles={})",
                    self.circuit.num_cycles
                ),
            });
        }
        if perturbed_gate.num_qubits() != 1 {
            return Err(PrismError::InvalidParameter {
                message: format!("gate {perturbed_gate:?} is not a 1-qubit unitary"),
            });
        }
        let u = perturbed_gate.matrix_2x2();
        let pert_ptm = ptm_1q_from_unitary(&u);
        let t_len = self.circuit.num_cycles;
        let perturbed_locals: Vec<[[f64; 4]; 4]> = (0..t_len)
            .map(|t| {
                let base_m = self.circuit.local_ptm[t][qubit];
                if cycle.is_none_or(|target_t| target_t == t) {
                    compose_1q(&pert_ptm, &base_m)
                } else {
                    base_m
                }
            })
            .collect();

        let mut scratch = CombScratch::default();
        let base = eval_qubit_bloch_with_combs(
            &self.circuit,
            &self.schmidts,
            &self.adj,
            &self.messages,
            qubit,
            None,
            options,
            &mut scratch,
        );
        let pert = eval_qubit_bloch_with_combs(
            &self.circuit,
            &self.schmidts,
            &self.adj,
            &self.messages,
            qubit,
            Some(&perturbed_locals),
            options,
            &mut scratch,
        );
        let idx = match axis {
            PauliAxis::X => 0,
            PauliAxis::Y => 1,
            PauliAxis::Z => 2,
        };
        Ok(pert.bloch[idx] - base.bloch[idx])
    }

    /// Temporal bond dimension `D_M` of directed message `edge_id` (`forward`: `u -> v`,
    /// `!forward`: `v -> u`).
    ///
    /// # Panics
    /// Panics if `edge_id >= circuit.num_edges()`.
    pub fn edge_memory_dim(&self, edge_id: usize, forward: bool) -> usize {
        let dir = 2 * edge_id + usize::from(!forward);
        self.messages[dir].max_bond_dim()
    }
}
