//! Polynomial-width entanglement diagnostics (`schmidt_values` and `overlap_sq`)
//! for graph-native TN-BP states.

use std::collections::VecDeque;

use num_complex::Complex64;
use smallvec::SmallVec;

use super::linalg::{JacobiWorkspace, ZERO, apply_rect_leg_matrix, hermitian_psd_sqrt_into};
use super::readout::{
    MAX_DENSE_CONTRACTION_QUBITS, MAX_PAULI_RDM_QUBITS, contract_dense_subset, permute_tensor,
};
use super::{BondEdge, SiteTensor, TensorNetworkBpBackend};
use crate::backend::gemm::{gemm_nh_seq, gemm_nn_seq};
use crate::backend::mps::svd_singular_values;
use crate::backend::{Backend, NORM_CLAMP_MIN, overlap, schmidt};
use crate::error::{PrismError, Result};

impl TensorNetworkBpBackend {
    /// Schmidt values across `(subsystem, complement)`:
    ///
    /// - 0 nontrivial cut edges: `[1.0]` at any width.
    /// - At most one cut edge per nontrivial connected component (so every cut edge is a
    ///   bridge): exact `O(chi^3)` bond spectrum from `(M_{u->v}^T) * M_{v->u}` on acyclic
    ///   components (and BP-approximate on wide graphs `n > MAX_DENSE_CONTRACTION_QUBITS`).
    /// - Small registers (`n <= MAX_DENSE_CONTRACTION_QUBITS`): exact dense contraction.
    /// - Wide registers with a small smaller side (`<= MAX_PAULI_RDM_QUBITS`): reduced
    ///   density matrix via Pauli reconstruction.
    pub(super) fn schmidt_values_bp(&mut self, subsystem: &[usize]) -> Result<Vec<f64>> {
        schmidt::validate_subsystem(subsystem, self.num_qubits)?;
        if self.bp.borrow().dirty {
            self.run_bp_inner();
        }
        let n = self.num_qubits;
        let mut in_a = vec![false; n];
        for &q in subsystem {
            in_a[q] = true;
        }

        let mut cut_edges: Vec<usize> = Vec::new();
        for (eid, edge) in self.edges.iter().enumerate() {
            if edge.dim > 1 && in_a[edge.endpoints[0]] != in_a[edge.endpoints[1]] {
                cut_edges.push(eid);
            }
        }
        if cut_edges.is_empty() {
            return Ok(vec![1.0]);
        }

        // Partition nontrivial (dim > 1) graph into connected components to detect bridge cuts
        // and per-component acyclicity.
        let mut comp_id = vec![usize::MAX; n];
        let mut comp_verts: Vec<usize> = Vec::new();
        let mut comp_edges: Vec<usize> = Vec::new();
        let mut queue = VecDeque::new();
        for start in 0..n {
            if comp_id[start] != usize::MAX {
                continue;
            }
            let cid = comp_verts.len();
            comp_id[start] = cid;
            queue.push_back(start);
            let mut v_count = 0usize;
            let mut deg_sum = 0usize;
            while let Some(u) = queue.pop_front() {
                v_count += 1;
                for leg in &self.sites[u].neighbors {
                    let edge = self.edges[leg.edge];
                    if edge.dim <= 1 {
                        continue;
                    }
                    deg_sum += 1;
                    let v = edge.endpoints[1 - leg.side];
                    if comp_id[v] == usize::MAX {
                        comp_id[v] = cid;
                        queue.push_back(v);
                    }
                }
            }
            comp_verts.push(v_count);
            comp_edges.push(deg_sum / 2);
        }

        let mut cut_per_comp = vec![0usize; comp_verts.len()];
        for &eid in &cut_edges {
            let cid = comp_id[self.edges[eid].endpoints[0]];
            cut_per_comp[cid] += 1;
        }
        let all_single_bridge = cut_per_comp.iter().all(|&c| c <= 1);
        let cut_comps_acyclic = cut_edges.iter().all(|&eid| {
            let cid = comp_id[self.edges[eid].endpoints[0]];
            comp_edges[cid] + 1 == comp_verts[cid]
        });

        if all_single_bridge && (cut_comps_acyclic || n > MAX_DENSE_CONTRACTION_QUBITS) {
            return self.schmidt_from_bridge_edges(&cut_edges);
        }

        if n <= MAX_DENSE_CONTRACTION_QUBITS {
            let state = self.contract_dense_statevector()?;
            return schmidt::dense_schmidt_values(self.name(), &state, n, subsystem, &self.limits);
        }

        let side = schmidt::smaller_side(subsystem, n);
        if side.len() <= MAX_PAULI_RDM_QUBITS {
            schmidt::check_schmidt_side(self.name(), "Schmidt values", side.len(), &self.limits)?;
            let rho = self.reduced_density_matrix(&side)?;
            return Ok(schmidt::schmidt_values_from_density(
                &rho,
                1usize << side.len(),
            ));
        }

        Err(PrismError::BackendUnsupported {
            backend: self.name().into(),
            operation: format!(
                "Schmidt values across a multi-edge cut with {} qubits on the smaller side \
                 for a {n}-qubit TN-BP state",
                side.len()
            ),
        })
    }

    /// Compute the joint Schmidt spectrum across one or more independent bridge edges,
    /// where each bridge's squared spectrum is the eigenvalue set of `(M_{u->v}^T) * M_{v->u}`.
    fn schmidt_from_bridge_edges(&mut self, cut_edges: &[usize]) -> Result<Vec<f64>> {
        let max_values =
            crate::limits::checked_pow2(self.limits.export_cap().min(30)).unwrap_or(usize::MAX);
        let bp = self.bp.borrow();
        let mut ws = JacobiWorkspace::default();
        let mut combined: Vec<f64> = vec![1.0];

        for &eid in cut_edges {
            let chi = self.edges[eid].dim;
            let n2 = chi * chi;
            let m0 = &bp.msgs[eid][0];
            let m1 = &bp.msgs[eid][1];

            // M_{u->v}^T = R_A^2 and M_{v->u} = R_B^2 (Hermitian PSD). Taking the SVD of
            // R_A * R_B avoids squaring the Schmidt spectrum and resolves values to 1e-14.
            let mut a_t = vec![ZERO; n2];
            for i in 0..chi {
                for j in 0..chi {
                    a_t[i * chi + j] = m0[j * chi + i];
                }
            }
            let mut r_a = vec![ZERO; n2];
            hermitian_psd_sqrt_into(&a_t, chi, &mut ws, &mut r_a);
            let mut r_b = vec![ZERO; n2];
            hermitian_psd_sqrt_into(m1, chi, &mut ws, &mut r_b);

            let mut prod = vec![ZERO; n2];
            gemm_nn_seq(&mut prod, &r_a, &r_b, chi, chi, chi);
            let edge_vals = schmidt::finish_schmidt_values(svd_singular_values(&prod, chi, chi));
            let next_len = combined.len().saturating_mul(edge_vals.len());
            if next_len > max_values {
                let width = (usize::BITS - next_len.saturating_sub(1).leading_zeros()) as usize;
                return Err(schmidt::export_cap_exceeded(
                    self.name(),
                    "Schmidt values across disconnected bridge cuts".to_string(),
                    width,
                    &self.limits,
                ));
            }
            let mut next = Vec::with_capacity(next_len);
            for &a in &combined {
                for &b in &edge_vals {
                    next.push(a * b);
                }
            }
            combined = schmidt::finish_schmidt_values(next);
        }

        Ok(combined)
    }

    /// Polynomial-width normalized squared overlap `|<self|rhs>|^2 / (<self|self><rhs|rhs>)`
    /// between two TN-BP states.
    ///
    /// Decomposes the union nontrivial interaction graph into connected components:
    /// - Isolated qubits contract in `O(1)`.
    /// - Tree components of arbitrary width contract exactly in `O(m * deg * chi^{deg+1})`
    ///   using log-scale normalization to avoid overflow/underflow.
    /// - Cyclic components up to `MAX_DENSE_CONTRACTION_QUBITS` contract densely and exactly.
    /// - Wider cyclic components return `BackendUnsupported`.
    pub(super) fn overlap_sq_tn_bp(&self, rhs: &Self) -> Result<f64> {
        let n = self.num_qubits;
        if n == 0 {
            return Ok(1.0);
        }

        let mut union_adj: Vec<SmallVec<[usize; 6]>> = vec![SmallVec::new(); n];
        for edge in self.edges.iter().chain(rhs.edges.iter()) {
            if edge.dim <= 1 {
                continue;
            }
            let [u, v] = edge.endpoints;
            if !union_adj[u].contains(&v) {
                union_adj[u].push(v);
                union_adj[v].push(u);
            }
        }
        for nbrs in &mut union_adj {
            nbrs.sort_unstable();
        }

        let mut visited = vec![false; n];
        let mut parent = vec![None; n];
        let mut order = Vec::new();
        let mut log_overlap_sq = 0.0f64;

        for start in 0..n {
            if visited[start] {
                continue;
            }
            if union_adj[start].is_empty() {
                visited[start] = true;
                let a = &self.sites[start].data;
                let b = &rhs.sites[start].data;
                debug_assert_eq!(a.len(), 2);
                debug_assert_eq!(b.len(), 2);
                let inner = a[0].conj() * b[0] + a[1].conj() * b[1];
                let na = a[0].norm_sqr() + a[1].norm_sqr();
                let nb = b[0].norm_sqr() + b[1].norm_sqr();
                let val = overlap::normalized(inner.norm_sqr(), na, nb);
                if val <= NORM_CLAMP_MIN {
                    return Ok(0.0);
                }
                log_overlap_sq += val.ln();
                continue;
            }

            order.clear();
            visited[start] = true;
            parent[start] = None;
            order.push(start);
            let mut head = 0usize;
            let mut deg_sum = 0usize;
            while head < order.len() {
                let u = order[head];
                head += 1;
                deg_sum += union_adj[u].len();
                for &v in &union_adj[u] {
                    if !visited[v] {
                        visited[v] = true;
                        parent[v] = Some(u);
                        order.push(v);
                    }
                }
            }
            let edge_count = deg_sum / 2;

            if edge_count + 1 == order.len() {
                let Some(log_ab) = tree_inner_product_log(self, rhs, &order, &parent, &union_adj)
                else {
                    return Ok(0.0);
                };
                let Some(log_aa) = tree_inner_product_log(self, self, &order, &parent, &union_adj)
                else {
                    return Ok(0.0);
                };
                let Some(log_bb) = tree_inner_product_log(rhs, rhs, &order, &parent, &union_adj)
                else {
                    return Ok(0.0);
                };
                log_overlap_sq += 2.0 * log_ab - log_aa - log_bb;
            } else if order.len() <= MAX_DENSE_CONTRACTION_QUBITS {
                let vec_a = contract_dense_subset(&self.sites, &self.edges, &order);
                let vec_b = contract_dense_subset(&rhs.sites, &rhs.edges, &order);
                let val = overlap::dense_overlap_sq(&vec_a, &vec_b);
                if val <= NORM_CLAMP_MIN {
                    return Ok(0.0);
                }
                log_overlap_sq += val.ln();
            } else {
                return Err(PrismError::BackendUnsupported {
                    backend: self.name().into(),
                    operation: format!(
                        "state overlap on a cyclic TN-BP component of {} qubits \
                         (supported up to {MAX_DENSE_CONTRACTION_QUBITS} qubits per cyclic component)",
                        order.len()
                    ),
                });
            }
        }

        Ok(log_overlap_sq.exp().clamp(0.0, 1.0))
    }
}

/// Permute nontrivial (`dim > 1`) bond legs of `site` into the neighbor order `u_nbrs`,
/// returning `(aligned_data, dims_along_u_nbrs)` with virtual `dim == 1` inserted for
/// neighbors absent in `site`.
fn align_site_to_neighbors(
    site: &SiteTensor,
    edges: &[BondEdge],
    u_nbrs: &[usize],
    conjugate: bool,
) -> (Vec<Complex64>, SmallVec<[usize; 6]>) {
    let mut active_nbrs: SmallVec<[usize; 6]> = SmallVec::new();
    let mut active_dims: SmallVec<[usize; 7]> = SmallVec::new();
    active_dims.push(2);
    for (slot, leg) in site.neighbors.iter().enumerate() {
        let d = site.dims[slot];
        if d > 1 {
            active_nbrs.push(edges[leg.edge].endpoints[1 - leg.side]);
            active_dims.push(d);
        }
    }

    let mut perm: SmallVec<[usize; 7]> = SmallVec::with_capacity(active_dims.len());
    perm.push(0);
    let mut out_dims: SmallVec<[usize; 6]> = SmallVec::with_capacity(u_nbrs.len());
    for &nbr in u_nbrs {
        if let Some(pos) = active_nbrs.iter().position(|&v| v == nbr) {
            perm.push(1 + pos);
            out_dims.push(active_dims[1 + pos]);
        } else {
            out_dims.push(1);
        }
    }
    debug_assert_eq!(perm.len(), active_dims.len());

    let mut data = permute_tensor(&site.data, &active_dims, &perm);
    if conjugate {
        for x in &mut data {
            *x = x.conj();
        }
    }
    (data, out_dims)
}

/// Compute `ln |<A_comp | B_comp>|` on an acyclic component `order` (BFS order, root at
/// `order[0]`), returning `None` if the contraction vanishes numerically.
fn tree_inner_product_log(
    a: &TensorNetworkBpBackend,
    b: &TensorNetworkBpBackend,
    order: &[usize],
    parent: &[Option<usize>],
    union_adj: &[SmallVec<[usize; 6]>],
) -> Option<f64> {
    let n = a.num_qubits;
    let mut child_msgs: Vec<Vec<Complex64>> = vec![Vec::new(); n];
    let mut log_scale = 0.0f64;

    for &u in order.iter().rev() {
        let p_opt = parent[u];
        let mut u_nbrs: SmallVec<[usize; 6]> = SmallVec::with_capacity(union_adj[u].len());
        if let Some(p) = p_opt {
            u_nbrs.push(p);
        }
        for &v in &union_adj[u] {
            if Some(v) != p_opt {
                u_nbrs.push(v);
            }
        }

        let (mut ta, mut cur_dims) = align_site_to_neighbors(&a.sites[u], &a.edges, &u_nbrs, true);
        let (tb, dims_b) = align_site_to_neighbors(&b.sites[u], &b.edges, &u_nbrs, false);

        let child_start = usize::from(p_opt.is_some());
        for k in child_start..u_nbrs.len() {
            let child = u_nbrs[k];
            let dim_in = cur_dims[k];
            let dim_out = dims_b[k];
            let outer_bonds: usize = cur_dims[..k].iter().product();
            let inner: usize = cur_dims[k + 1..].iter().product();
            let outer = 2 * outer_bonds;
            let mut next = vec![ZERO; outer * dim_out * inner];
            apply_rect_leg_matrix(
                &mut next,
                &ta,
                outer,
                dim_in,
                dim_out,
                inner,
                &child_msgs[child],
            );
            ta = next;
            cur_dims[k] = dim_out;
            // Release child message buffer once consumed.
            child_msgs[child] = Vec::new();
        }

        if p_opt.is_none() {
            debug_assert_eq!(ta.len(), tb.len());
            let val = ta.iter().zip(&tb).fold(ZERO, |acc, (&x, &y)| acc + x * y);
            let mag = val.norm();
            if mag <= NORM_CLAMP_MIN || !mag.is_finite() {
                return None;
            }
            return Some(log_scale + mag.ln());
        }

        let d_p_a = cur_dims[0];
        let d_p_b = dims_b[0];
        let inner_b: usize = dims_b[1..].iter().product();
        let cols = 2 * inner_b;

        // Pack ta[s, a, i] -> ta_mat[a, s * inner_b + i] and tb[s, b, i].conj() -> tb_mat[b, s * inner_b + i],
        // so gemm_nh_seq computes m[a, b] = sum_{s, i} ta[s, a, i] * tb[s, b, i].
        let mut ta_mat = vec![ZERO; d_p_a * cols];
        let mut tb_mat = vec![ZERO; d_p_b * cols];
        for s in 0..2 {
            let ta_s = &ta[s * d_p_a * inner_b..(s + 1) * d_p_a * inner_b];
            for a_idx in 0..d_p_a {
                let dst = &mut ta_mat[a_idx * cols + s * inner_b..a_idx * cols + (s + 1) * inner_b];
                dst.copy_from_slice(&ta_s[a_idx * inner_b..(a_idx + 1) * inner_b]);
            }
            let tb_s = &tb[s * d_p_b * inner_b..(s + 1) * d_p_b * inner_b];
            for b_idx in 0..d_p_b {
                let dst = &mut tb_mat[b_idx * cols + s * inner_b..b_idx * cols + (s + 1) * inner_b];
                for (d, &v) in dst
                    .iter_mut()
                    .zip(&tb_s[b_idx * inner_b..(b_idx + 1) * inner_b])
                {
                    *d = v.conj();
                }
            }
        }

        let mut msg = vec![ZERO; d_p_a * d_p_b];
        gemm_nh_seq(&mut msg, &ta_mat, &tb_mat, d_p_a, cols, d_p_b);

        let norm = msg.iter().map(Complex64::norm_sqr).sum::<f64>().sqrt();
        if norm <= NORM_CLAMP_MIN || !norm.is_finite() {
            return None;
        }
        let inv = 1.0 / norm;
        for x in &mut msg {
            *x *= inv;
        }
        log_scale += norm.ln();
        child_msgs[u] = msg;
    }

    None
}
