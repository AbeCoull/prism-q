//! Deflated subspace 1-loop cycle corrections over elementary cycles.

use std::collections::VecDeque;
use std::f64::consts::SQRT_2;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::cavity::IncidentEdge;
use super::circuit::CombCircuit;
use super::mps::{EdgeSchmidt, TempSite, TemporalMps, WireMpo};
use super::{
    CausalCombObservableResult, CausalCombOptions, CausalCombState, CombScratch, INIT_ZERO_VEC,
    TRACE_COVEC, validate_comb_options,
};
use crate::backend::mpo::ptm::IDENTITY_PTM_1Q;
use crate::error::{PrismError, Result};
use crate::pauli::PauliAxis;

/// Configuration for deflated subspace 1-loop cycle corrections around a target qubit.
#[derive(Debug, Clone, Copy)]
pub struct LoopCorrectionOptions {
    /// Maximum elementary (chordless) cycle length to include (default `4`).
    pub max_cycle_len: usize,
    /// Maximum orthonormal deflated basis vectors evaluated per cycle (default `24`).
    pub max_subspace_dim: usize,
    /// Temporal MPS bond dimension cap during loop transfer sweeps (default `16`).
    pub loop_memory_dim: usize,
    /// Relative SVD truncation floor during loop transfer sweeps (default `1e-8`).
    pub svd_epsilon: f64,
}

impl Default for LoopCorrectionOptions {
    fn default() -> Self {
        Self {
            max_cycle_len: 4,
            max_subspace_dim: 24,
            loop_memory_dim: 16,
            svd_epsilon: 1e-8,
        }
    }
}

fn validate_loop_options(options: LoopCorrectionOptions) -> Result<()> {
    if options.max_cycle_len < 3 {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "loop max_cycle_len must be at least 3, got {}",
                options.max_cycle_len
            ),
        });
    }
    if options.max_subspace_dim == 0 {
        return Err(PrismError::InvalidParameter {
            message: "loop max_subspace_dim must be at least 1".to_string(),
        });
    }
    if options.loop_memory_dim == 0 {
        return Err(PrismError::InvalidParameter {
            message: "loop loop_memory_dim must be at least 1".to_string(),
        });
    }
    if !(0.0..1.0).contains(&options.svd_epsilon) || !options.svd_epsilon.is_finite() {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "loop svd_epsilon must lie in [0, 1), got {}",
                options.svd_epsilon
            ),
        });
    }
    Ok(())
}

/// Result of a deflated subspace 1-loop with cycle corrections observable evaluation.
#[derive(Debug, Clone, Copy)]
pub struct CausalCombLoopResult {
    /// Corrected Bloch vector `(<X>, <Y>, <Z>)`.
    pub bloch: [f64; 3],
    /// Uncorrected Bethe (BP) Bloch vector `(<X>, <Y>, <Z>)`.
    pub bp_bloch: [f64; 3],
    /// Sum of deflated 1-loop numerator shifts `sum_C delta_N_C` for `(X, Y, Z)`.
    pub loop_numerator_shift: [f64; 3],
    /// Sum of deflated 1-loop partition shifts `sum_C delta_Z_C` (near `0` for causal combs).
    pub loop_partition_shift: f64,
    /// Number of elementary cycles touching the target qubit included in the correction.
    pub num_cycles_corrected: usize,
}

impl CausalCombState {
    /// Evaluate the full single-qubit Bloch vector `(<X>, <Y>, <Z>)` on `qubit` with
    /// deflated subspace 1-loop cycle corrections over elementary cycles containing `qubit`.
    ///
    /// For each chordless cycle `C = (v_0, v_1, ..., v_{L-1})` (`v_0 = qubit`, `3 <= L <= max_cycle_len`),
    /// projects out the rank-1 BP fixed point `Pi_0 = |r_0><l_0| / <l_0 | r_0>` on cut edge
    /// `(v_0, v_1)` and computes `Tr(Q_C T_0^(P) T_{L-1} ... T_1 Q_C)` across a deflated
    /// temporal MPS subspace for all four Pauli components `(I, X, Y, Z)` simultaneously.
    pub fn bloch_vector_loop_corrected(
        &self,
        qubit: usize,
        bp_options: CausalCombOptions,
        loop_options: LoopCorrectionOptions,
    ) -> Result<CausalCombLoopResult> {
        validate_comb_options(bp_options)?;
        validate_loop_options(loop_options)?;
        if qubit >= self.circuit.num_qubits {
            return Err(PrismError::InvalidQubit {
                index: qubit,
                register_size: self.circuit.num_qubits,
            });
        }

        let bp_res = self.bloch_vector(qubit, bp_options)?;
        let cycles = find_elementary_cycles_through(
            self.circuit.num_qubits,
            &self.circuit.edges,
            qubit,
            loop_options.max_cycle_len,
        );
        if cycles.is_empty() {
            return Ok(CausalCombLoopResult {
                bloch: bp_res.bloch,
                bp_bloch: bp_res.bloch,
                loop_numerator_shift: [0.0; 3],
                loop_partition_shift: 0.0,
                num_cycles_corrected: 0,
            });
        }

        #[cfg(feature = "parallel")]
        let cycle_shifts: Vec<([f64; 3], f64)> = cycles
            .par_iter()
            .map_init(CombScratch::default, |scratch, cyc| {
                deflated_cycle_correction(
                    &self.circuit,
                    &self.schmidts,
                    &self.adj,
                    &self.messages,
                    cyc,
                    loop_options,
                    scratch,
                )
            })
            .collect();
        #[cfg(not(feature = "parallel"))]
        let cycle_shifts: Vec<([f64; 3], f64)> = {
            let mut scratch = CombScratch::default();
            cycles
                .iter()
                .map(|cyc| {
                    deflated_cycle_correction(
                        &self.circuit,
                        &self.schmidts,
                        &self.adj,
                        &self.messages,
                        cyc,
                        loop_options,
                        &mut scratch,
                    )
                })
                .collect()
        };

        let mut total_dn = [0.0f64; 3];
        let mut total_dz = 0.0f64;
        for (dn, dz) in cycle_shifts {
            for k in 0..3 {
                total_dn[k] += dn[k];
            }
            total_dz += dz;
        }
        // Every CombCircuit operation is CPTP, so exact Tr(Q_C T_C Q_C) = 0 identically;
        // `total_dz` is kept as a subspace completeness diagnostic rather than dividing by it.
        let bloch = [
            bp_res.bloch[0] + total_dn[0],
            bp_res.bloch[1] + total_dn[1],
            bp_res.bloch[2] + total_dn[2],
        ];

        Ok(CausalCombLoopResult {
            bloch,
            bp_bloch: bp_res.bloch,
            loop_numerator_shift: total_dn,
            loop_partition_shift: total_dz,
            num_cycles_corrected: cycles.len(),
        })
    }

    /// Evaluate `<P_q(T)>` on `qubit` with deflated subspace 1-loop cycle corrections.
    pub fn expectation_1q_loop_corrected(
        &self,
        qubit: usize,
        axis: PauliAxis,
        bp_options: CausalCombOptions,
        loop_options: LoopCorrectionOptions,
    ) -> Result<CausalCombObservableResult> {
        let res = self.bloch_vector_loop_corrected(qubit, bp_options, loop_options)?;
        let expectation = match axis {
            PauliAxis::X => res.bloch[0],
            PauliAxis::Y => res.bloch[1],
            PauliAxis::Z => res.bloch[2],
        };
        Ok(CausalCombObservableResult {
            expectation,
            trace_norm: 1.0 + res.loop_partition_shift,
        })
    }
}

/// Enumerate all canonical undirected chordless simple cycles `(v_0, v_1, ..., v_{L-1})`
/// with `v_0 = target`, `v_1 < v_{L-1}`, and `3 <= L <= max_cycle_len`.
fn find_elementary_cycles_through(
    num_qubits: usize,
    edges: &[(usize, usize)],
    target: usize,
    max_cycle_len: usize,
) -> Vec<Vec<usize>> {
    if max_cycle_len < 3 {
        return Vec::new();
    }
    let mut neighbors: Vec<Vec<usize>> = vec![Vec::new(); num_qubits];
    for &(u, v) in edges {
        neighbors[u].push(v);
        neighbors[v].push(u);
    }
    for list in &mut neighbors {
        list.sort_unstable();
        list.dedup();
    }
    let has_edge = |a: usize, b: usize| neighbors[a].binary_search(&b).is_ok();

    let mut cycles = Vec::new();
    let mut path = vec![target];
    let mut visited = vec![false; num_qubits];
    visited[target] = true;

    fn dfs(
        target: usize,
        max_len: usize,
        neighbors: &[Vec<usize>],
        has_edge: &dyn Fn(usize, usize) -> bool,
        path: &mut Vec<usize>,
        visited: &mut [bool],
        cycles: &mut Vec<Vec<usize>>,
    ) {
        let cur = *path.last().unwrap();
        let len = path.len();
        for &nxt in &neighbors[cur] {
            if visited[nxt] {
                continue;
            }
            // Reject internal chords to any earlier vertex in `path[1..len - 1]`.
            let has_internal_chord =
                len > 2 && path[1..len - 1].iter().any(|&prev| has_edge(prev, nxt));
            if has_internal_chord {
                continue;
            }
            if len >= 2 && has_edge(nxt, target) {
                // `nxt` closes an elementary chordless cycle of length `len + 1`.
                if path[1] < nxt {
                    let mut cyc = path.clone();
                    cyc.push(nxt);
                    cycles.push(cyc);
                }
                continue;
            }
            if len + 1 < max_len {
                visited[nxt] = true;
                path.push(nxt);
                dfs(target, max_len, neighbors, has_edge, path, visited, cycles);
                path.pop();
                visited[nxt] = false;
            }
        }
    }

    dfs(
        target,
        max_cycle_len,
        &neighbors,
        &has_edge,
        &mut path,
        &mut visited,
        &mut cycles,
    );
    cycles
}

/// Composed upfront external cavity MPOs on a single cycle vertex `u`, isolating the linear
/// transfer map from incoming cycle edge `in_edge_id` to outgoing cycle edge `out_edge_id`.
struct VertexTransferCache {
    pre_mpo: Option<WireMpo>,
    post_mpo: Option<WireMpo>,
    in_edge_id: usize,
    in_side: usize,
    in_shift: usize,
    out_edge_id: usize,
    out_side: usize,
    has_after: bool,
    total_blocks: usize,
}

fn compose_wire_chain(
    items: Vec<WireMpo>,
    max_bond: usize,
    svd_eps: f64,
    scratch: &mut CombScratch,
) -> Option<WireMpo> {
    let mut iter = items.into_iter();
    let mut acc = iter.next()?;
    for nxt in iter {
        let (next_acc, _) = WireMpo::compose_and_compress(&nxt, &acc, max_bond, svd_eps, scratch);
        acc = next_acc;
    }
    Some(acc)
}

#[allow(clippy::too_many_arguments)]
fn build_vertex_transfer_cache(
    circuit: &CombCircuit,
    schmidts: &[Vec<EdgeSchmidt>],
    adj: &[Vec<IncidentEdge>],
    messages: &[TemporalMps],
    u: usize,
    in_edge_id: usize,
    out_edge_id: usize,
    max_bond: usize,
    svd_eps: f64,
    scratch: &mut CombScratch,
) -> VertexTransferCache {
    let t_len = circuit.num_cycles;
    let out_inc = *adj[u]
        .iter()
        .find(|inc| inc.edge_id == out_edge_id)
        .expect("cycle outgoing edge must be incident to vertex");
    let in_inc = *adj[u]
        .iter()
        .find(|inc| inc.edge_id == in_edge_id)
        .expect("cycle incoming edge must be incident to vertex");

    let mut before_inc = Vec::new();
    let mut after_inc = Vec::new();
    for &inc in &adj[u] {
        if inc.edge_id == out_edge_id {
            continue;
        }
        if (inc.slot, inc.edge_id) < (out_inc.slot, out_inc.edge_id) {
            before_inc.push(inc);
        } else {
            after_inc.push(inc);
        }
    }
    let has_after = !after_inc.is_empty();
    let total_blocks = if has_after { t_len + 1 } else { t_len };

    let mut local_blocks: Vec<[[f64; 4]; 4]> =
        (0..t_len).map(|t| circuit.local_ptm[t][u]).collect();
    if has_after {
        local_blocks.push(IDENTITY_PTM_1Q);
    }
    let local_mpo = WireMpo::from_local_ptms(&local_blocks);

    let make_ext_mpo = |inc: IncidentEdge, shift: usize| -> WireMpo {
        let ops: Vec<&[[[f64; 4]; 4]]> = (0..t_len)
            .map(|t| {
                if inc.side == 0 {
                    schmidts[t][inc.edge_id].u_ops.as_slice()
                } else {
                    schmidts[t][inc.edge_id].v_ops.as_slice()
                }
            })
            .collect();
        WireMpo::from_incoming_message(&messages[inc.incoming_dir_id], &ops, total_blocks, shift)
    };

    let mut pre_items = Vec::new();
    let mut post_items = Vec::new();
    let mut seen_in = false;
    let mut in_shift = 0usize;

    // Chronological order within each block: `after_inc` (shift=1), `local`, `before_inc` (shift=0).
    for &inc in &after_inc {
        if inc.edge_id == in_edge_id {
            seen_in = true;
            in_shift = 1;
        } else if !seen_in {
            pre_items.push(make_ext_mpo(inc, 1));
        } else {
            post_items.push(make_ext_mpo(inc, 1));
        }
    }
    if !seen_in {
        pre_items.push(local_mpo);
    } else {
        post_items.push(local_mpo);
    }
    for &inc in &before_inc {
        if inc.edge_id == in_edge_id {
            seen_in = true;
            in_shift = 0;
        } else if !seen_in {
            pre_items.push(make_ext_mpo(inc, 0));
        } else {
            post_items.push(make_ext_mpo(inc, 0));
        }
    }

    let pre_mpo = compose_wire_chain(pre_items, max_bond, svd_eps, scratch);
    let post_mpo = compose_wire_chain(post_items, max_bond, svd_eps, scratch);

    VertexTransferCache {
        pre_mpo,
        post_mpo,
        in_edge_id,
        in_side: in_inc.side,
        in_shift,
        out_edge_id,
        out_side: out_inc.side,
        has_after,
        total_blocks,
    }
}

impl VertexTransferCache {
    fn apply_wire(
        &self,
        x: &TemporalMps,
        schmidts: &[Vec<EdgeSchmidt>],
        t_len: usize,
        max_bond: usize,
        svd_eps: f64,
        scratch: &mut CombScratch,
    ) -> WireMpo {
        let in_ops: Vec<&[[[f64; 4]; 4]]> = (0..t_len)
            .map(|t| {
                if self.in_side == 0 {
                    schmidts[t][self.in_edge_id].u_ops.as_slice()
                } else {
                    schmidts[t][self.in_edge_id].v_ops.as_slice()
                }
            })
            .collect();
        let mut acc = WireMpo::from_incoming_message(x, &in_ops, self.total_blocks, self.in_shift);
        if let Some(pre) = &self.pre_mpo {
            acc =
                WireMpo::compose_and_compress_unnormalized(&acc, pre, max_bond, svd_eps, scratch).0;
        }
        if let Some(post) = &self.post_mpo {
            acc =
                WireMpo::compose_and_compress_unnormalized(post, &acc, max_bond, svd_eps, scratch)
                    .0;
        }
        acc
    }
}

/// Contract a vertex `WireMpo` with `INIT_ZERO_VEC`, `final_covec`, and outgoing Schmidt ops
/// into an unnormalized, uncompressed [`TemporalMps`].
#[allow(clippy::needless_range_loop)]
fn contract_wire_to_message(
    acc: &WireMpo,
    schmidts: &[Vec<EdgeSchmidt>],
    out_edge: usize,
    out_side: usize,
    t_len: usize,
    has_after: bool,
    final_covec: [f64; 4],
) -> TemporalMps {
    let (cap_bl, cap_vec) = if has_after {
        let last = &acc.sites[t_len];
        debug_assert_eq!(last.br, 1);
        let mut cap = vec![0.0f64; last.bl * 4];
        for l in 0..last.bl {
            for inp in 0..4 {
                let mut val = 0.0;
                for out in 0..4 {
                    val += final_covec[out] * last.data[last.idx(l, out * 4 + inp, 0)];
                }
                cap[l * 4 + inp] = val;
            }
        }
        (last.bl, cap)
    } else {
        (1usize, final_covec.to_vec())
    };

    let mut comb_sites = Vec::with_capacity(t_len);
    for t in 0..t_len {
        let s = &acc.sites[t];
        let out_ops: &[[[f64; 4]; 4]] = if out_side == 0 {
            &schmidts[t][out_edge].u_ops
        } else {
            &schmidts[t][out_edge].v_ops
        };
        let phys = out_ops.len();

        let bl = if t == 0 { 1 } else { s.bl * 4 };
        let br = if t + 1 == t_len { 1 } else { s.br * 4 };
        let mut data = vec![0.0f64; bl * phys * br];

        for ls in 0..s.bl {
            for rs in 0..s.br {
                let mut b_mat = [[0.0f64; 4]; 4];
                for mid in 0..4 {
                    for inp in 0..4 {
                        b_mat[mid][inp] = s.data[s.idx(ls, mid * 4 + inp, rs)];
                    }
                }
                for (alpha, a_op) in out_ops.iter().enumerate() {
                    let mut c_mat = [[0.0f64; 4]; 4];
                    for out in 0..4 {
                        for mid in 0..4 {
                            let av = a_op[out][mid];
                            if av == 0.0 {
                                continue;
                            }
                            for inp in 0..4 {
                                c_mat[out][inp] += av * b_mat[mid][inp];
                            }
                        }
                    }

                    if t == 0 && t + 1 == t_len {
                        let mut val = 0.0;
                        for out in 0..4 {
                            let cv = cap_vec[rs * 4 + out];
                            for inp in 0..4 {
                                val += cv * c_mat[out][inp] * INIT_ZERO_VEC[inp];
                            }
                        }
                        data[alpha] += val;
                    } else if t == 0 {
                        for out in 0..4 {
                            let mut val = 0.0;
                            for inp in 0..4 {
                                val += c_mat[out][inp] * INIT_ZERO_VEC[inp];
                            }
                            let r = rs * 4 + out;
                            data[alpha * br + r] += val;
                        }
                    } else if t + 1 == t_len {
                        debug_assert_eq!(s.br, cap_bl);
                        for inp in 0..4 {
                            let mut val = 0.0;
                            for out in 0..4 {
                                val += cap_vec[rs * 4 + out] * c_mat[out][inp];
                            }
                            let l = ls * 4 + inp;
                            data[l * phys + alpha] += val;
                        }
                    } else {
                        for inp in 0..4 {
                            let l = ls * 4 + inp;
                            for out in 0..4 {
                                let r = rs * 4 + out;
                                data[(l * phys + alpha) * br + r] += c_mat[out][inp];
                            }
                        }
                    }
                }
            }
        }
        comb_sites.push(TempSite { bl, phys, br, data });
    }
    TemporalMps { sites: comb_sites }
}

/// Apply the oblique BP projector `Q_C |x> = |x> - (<l0 | x> / <l0 | r0>) |r0>`.
fn project_oblique_bp(
    x: &TemporalMps,
    r0: &TemporalMps,
    l0: &TemporalMps,
    l0_r0: f64,
    max_bond: usize,
    svd_eps: f64,
    scratch: &mut CombScratch,
) -> TemporalMps {
    let coeff = TemporalMps::dot(l0, x) / l0_r0;
    if coeff.abs() < 1e-15 {
        return x.clone();
    }
    let mut out = x.add_scaled(1.0, r0, -coeff);
    if out.max_bond_dim() > max_bond {
        out.compress_unnormalized(max_bond, svd_eps, scratch);
    }
    out
}

/// Compute the deflated 1-loop shifts `(delta_N[X, Y, Z], delta_Z)` on a single elementary
/// cycle `cyc = [v_0, v_1, ..., v_{L-1}]` normalized by the cycle's BP denominator.
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn deflated_cycle_correction(
    circuit: &CombCircuit,
    schmidts: &[Vec<EdgeSchmidt>],
    adj: &[Vec<IncidentEdge>],
    messages: &[TemporalMps],
    cyc: &[usize],
    options: LoopCorrectionOptions,
    scratch: &mut CombScratch,
) -> ([f64; 3], f64) {
    let l_len = cyc.len();
    let t_len = circuit.num_cycles;
    let loop_bond = options.loop_memory_dim;
    let eps = options.svd_epsilon;

    // Resolve cycle edges `e_j` connecting `cyc[j]` and `cyc[(j + 1) % L]`.
    let mut cyc_edges = Vec::with_capacity(l_len);
    for j in 0..l_len {
        let u = cyc[j];
        let v = cyc[(j + 1) % l_len];
        let edge_id = adj[u]
            .iter()
            .find(|inc| {
                let (a, b) = circuit.edges[inc.edge_id];
                (a == u && b == v) || (a == v && b == u)
            })
            .expect("cycle edge must exist")
            .edge_id;
        cyc_edges.push(edge_id);
    }

    // Cut edge `e_0` connecting `v_0` and `v_1`:
    // `|r0> = m_{v_0 -> v_1}`, `<l0| = m_{v_1 -> v_0}`.
    let e0 = cyc_edges[0];
    let (r0_dir, l0_dir, r0_side) = if circuit.edges[e0].0 == cyc[0] {
        (2 * e0, 2 * e0 + 1, 0usize)
    } else {
        (2 * e0 + 1, 2 * e0, 1usize)
    };
    let r0 = &messages[r0_dir];
    let l0 = &messages[l0_dir];
    let l0_r0 = TemporalMps::dot(l0, r0);
    if l0_r0.abs() < 1e-15 {
        return ([0.0; 3], 0.0);
    }

    // Build upfront vertex transfer caches for `v_1, ..., v_{L-1}` and target `v_0`.
    let mut rest_caches = Vec::with_capacity(l_len - 1);
    for j in 1..l_len {
        rest_caches.push(build_vertex_transfer_cache(
            circuit,
            schmidts,
            adj,
            messages,
            cyc[j],
            cyc_edges[j - 1],
            cyc_edges[j],
            loop_bond,
            eps,
            scratch,
        ));
    }
    let v0_cache = build_vertex_transfer_cache(
        circuit,
        schmidts,
        adj,
        messages,
        cyc[0],
        cyc_edges[l_len - 1],
        e0,
        loop_bond,
        eps,
        scratch,
    );

    let apply_rest = |x: &TemporalMps, scratch: &mut CombScratch| -> TemporalMps {
        let mut cur = x.clone();
        for cache in &rest_caches {
            let wire = cache.apply_wire(&cur, schmidts, t_len, loop_bond, eps, scratch);
            cur = contract_wire_to_message(
                &wire,
                schmidts,
                cache.out_edge_id,
                cache.out_side,
                t_len,
                cache.has_after,
                TRACE_COVEC,
            );
            cur.compress_unnormalized(loop_bond, eps, scratch);
            if cur.norm_frob() < 1e-15 {
                break;
            }
        }
        cur
    };

    // Exact cycle BP denominator `<l0 | T_0^(I) T_rest | r0> / <l0 | r0>` (near `1.0`).
    let y0 = apply_rest(r0, scratch);
    let w0_wire = v0_cache.apply_wire(&y0, schmidts, t_len, loop_bond, eps, scratch);
    let w0_tr = contract_wire_to_message(
        &w0_wire,
        schmidts,
        v0_cache.out_edge_id,
        v0_cache.out_side,
        t_len,
        v0_cache.has_after,
        TRACE_COVEC,
    );
    let z_bp_c = TemporalMps::dot(l0, &w0_tr) / l0_r0;
    if z_bp_c.abs() < 1e-12 {
        return ([0.0; 3], 0.0);
    }

    // Build deterministic single site BP-tangent excitations on cut edge `e_0` by copying
    // the maximum-norm physical slice `M_{p_max}(l, r)` of `r0.sites[t]` into each
    // complementary channel `alpha != p_max`. Together with `r0` (which has non-zero weight
    // in `p_max`), these `s.phys - 1` vectors always span all `s.phys` local channels
    // regardless of degenerate SVD basis rotations while keeping `r0`'s full bond-`D_M`
    // temporal background on all other cycles `s != t`.
    let _ = r0_side;
    let mut seed_queue: VecDeque<TemporalMps> = VecDeque::new();
    for t in (0..t_len).rev() {
        let s = &r0.sites[t];
        if s.phys <= 1 {
            continue;
        }
        let mut p_max = 0usize;
        let mut best_sq = -1.0f64;
        for p in 0..s.phys {
            let mut sq = 0.0f64;
            for l in 0..s.bl {
                for r in 0..s.br {
                    let v = s.data[s.idx(l, p, r)];
                    sq += v * v;
                }
            }
            if sq > best_sq {
                best_sq = sq;
                p_max = p;
            }
        }
        if best_sq <= 1e-28 {
            continue;
        }
        for alpha in 0..s.phys {
            if alpha == p_max {
                continue;
            }
            let mut cand = r0.clone();
            let dst = &mut cand.sites[t].data;
            dst.fill(0.0);
            for l in 0..s.bl {
                for r in 0..s.br {
                    dst[(l * s.phys + alpha) * s.br + r] = s.data[s.idx(l, p_max, r)];
                }
            }
            seed_queue.push_back(cand);
        }
    }

    let mut krylov_candidates: Vec<(f64, TemporalMps)> = Vec::new();
    let mut basis: Vec<TemporalMps> = Vec::with_capacity(options.max_subspace_dim);
    let mut delta_n = [0.0f64; 3];
    let mut delta_z = 0.0f64;

    const OBS_COVECS: [[f64; 4]; 4] = [
        TRACE_COVEC,
        [0.0, SQRT_2, 0.0, 0.0],
        [0.0, 0.0, SQRT_2, 0.0],
        [0.0, 0.0, 0.0, SQRT_2],
    ];

    let work_bond = (loop_bond * 2).max(loop_bond);
    while basis.len() < options.max_subspace_dim {
        let raw_cand = if let Some(seed) = seed_queue.pop_front() {
            seed
        } else if !krylov_candidates.is_empty() {
            let best_idx = krylov_candidates
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.0.total_cmp(&b.0))
                .map_or(0, |(idx, _)| idx);
            krylov_candidates.swap_remove(best_idx).1
        } else {
            break;
        };

        // Project obliquely candidate out of the BP fixed point and run two pass MGS
        // against the existing orthonormal basis `basis`.
        let mut q = project_oblique_bp(&raw_cand, r0, l0, l0_r0, work_bond, eps, scratch);
        for _pass in 0..2 {
            for b in &basis {
                let ov = TemporalMps::dot(b, &q);
                if ov.abs() > 1e-15 {
                    q = q.add_scaled(1.0, b, -ov);
                    if q.max_bond_dim() > work_bond {
                        q.compress_unnormalized(work_bond, eps, scratch);
                    }
                }
            }
        }
        let nrm = q.norm_frob();
        if nrm < 1e-10 {
            continue;
        }
        q.scale(1.0 / nrm);
        if q.max_bond_dim() > loop_bond {
            q.compress_unnormalized(loop_bond, eps, scratch);
            let nrm2 = q.norm_frob();
            if nrm2 < 1e-10 {
                continue;
            }
            q.scale(1.0 / nrm2);
        }

        // Apply `Q_C T_0^(P) T_rest Q_C` to `q` for all four Pauli components `(I, X, Y, Z)`.
        let u_q = project_oblique_bp(&q, r0, l0, l0_r0, loop_bond, eps, scratch);
        let y_q = apply_rest(&u_q, scratch);
        let y_norm = y_q.norm_frob();
        if y_norm > 1e-14 {
            let acc_v0 = v0_cache.apply_wire(&y_q, schmidts, t_len, loop_bond, eps, scratch);
            let q_r0_ratio = TemporalMps::dot(&q, r0) / l0_r0;
            let mut best_krylov: Option<(f64, TemporalMps)> = None;

            for (comp, &covec) in OBS_COVECS.iter().enumerate() {
                let v_p = contract_wire_to_message(
                    &acc_v0,
                    schmidts,
                    v0_cache.out_edge_id,
                    v0_cache.out_side,
                    t_len,
                    v0_cache.has_after,
                    covec,
                );
                let diag = TemporalMps::dot(&q, &v_p) - q_r0_ratio * TemporalMps::dot(l0, &v_p);
                if comp == 0 {
                    delta_z += diag;
                } else {
                    delta_n[comp - 1] += diag;
                    if basis.len() + 1 < options.max_subspace_dim {
                        let score = diag.abs();
                        if best_krylov.as_ref().is_none_or(|(s, _)| score > *s) {
                            best_krylov = Some((score, v_p));
                        }
                    }
                }
            }

            if let Some((score, mut kry)) = best_krylov {
                kry.compress_unnormalized(loop_bond, eps, scratch);
                let kry_norm = kry.norm_frob();
                if kry_norm > 1e-12 {
                    krylov_candidates.push((score + 1e-3 * kry_norm, kry));
                }
            }
        }

        basis.push(q);
    }

    (
        [
            delta_n[0] / z_bp_c,
            delta_n[1] / z_bp_c,
            delta_n[2] / z_bp_c,
        ],
        delta_z / z_bp_c,
    )
}
