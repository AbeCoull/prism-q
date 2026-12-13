//! Belief propagation message passing for graph-native tensor networks.

use num_complex::Complex64;

use super::linalg::{ZERO, apply_leg_matrix, frobenius_diff, symmetrize_and_normalize_trace};
use super::{BondEdge, SiteTensor};
use crate::backend::gemm::gemm_nh;

/// Mutable belief-propagation message state held behind a `RefCell` so `&self` readout
/// methods can converge stale messages lazily while keeping the backend `Send`.
#[derive(Default)]
pub(super) struct BpState {
    /// Directed Hermitian PSD messages per edge: `[u -> v, v -> u]`, each `dim x dim`
    /// row-major and normalized to unit trace.
    pub(super) msgs: Vec<[Vec<Complex64>; 2]>,
    pub(super) dirty: bool,
    pub(super) residual: f64,
    pub(super) iterations: usize,
    pub(super) scratch: BpScratch,
}

impl Clone for BpState {
    fn clone(&self) -> Self {
        Self {
            msgs: self.msgs.clone(),
            dirty: self.dirty,
            residual: self.residual,
            iterations: self.iterations,
            scratch: BpScratch::default(),
        }
    }
}

/// Reusable scratch buffers for BP message updates and single-site RDM contraction.
#[derive(Default)]
pub(super) struct BpScratch {
    pub(super) buf_a: Vec<Complex64>,
    pub(super) buf_b: Vec<Complex64>,
    w_perm: Vec<Complex64>,
    t_perm: Vec<Complex64>,
}

/// Permute bond axis `leg` of `[2, dims[0], ..., dims[deg-1]]` to the outermost axis
/// `[dims[leg], 2 * D_ext]`.
pub(super) fn move_leg_to_outermost(
    dst: &mut [Complex64],
    src: &[Complex64],
    dims: &[usize],
    leg: usize,
) {
    let outer_bonds: usize = dims[..leg].iter().product();
    let d = dims[leg];
    let inner: usize = dims[leg + 1..].iter().product();
    let outer = 2 * outer_bonds;
    let row_len = outer * inner;
    debug_assert_eq!(src.len(), d * row_len);
    debug_assert_eq!(dst.len(), d * row_len);

    if inner == 1 {
        for o in 0..outer {
            let src_o = &src[o * d..(o + 1) * d];
            for (k, &val) in src_o.iter().enumerate() {
                dst[k * outer + o] = val;
            }
        }
        return;
    }

    for o in 0..outer {
        let src_o = o * d * inner;
        let dst_o = o * inner;
        for k in 0..d {
            let src_start = src_o + k * inner;
            let dst_start = k * row_len + dst_o;
            dst[dst_start..dst_start + inner].copy_from_slice(&src[src_start..src_start + inner]);
        }
    }
}

/// Compute the normalized Hermitian PSD outgoing message `M_{u -> neighbor}` for `site`
/// along `target_slot`.
pub(super) fn compute_outgoing_message(
    site: &SiteTensor,
    target_slot: usize,
    msgs: &[[Vec<Complex64>; 2]],
    scratch: &mut BpScratch,
    out: &mut [Complex64],
) {
    let deg = site.neighbors.len();
    let chi = site.dims[target_slot];
    debug_assert_eq!(out.len(), chi * chi);

    if deg == 1 {
        let s0 = &site.data[..chi];
        let s1 = &site.data[chi..2 * chi];
        for a in 0..chi {
            let s0a = s0[a];
            let s1a = s1[a];
            for b in 0..chi {
                out[a * chi + b] = s0a * s0[b].conj() + s1a * s1[b].conj();
            }
        }
        symmetrize_and_normalize_trace(out, chi);
        return;
    }

    let len = site.data.len();
    scratch.buf_a.resize(len, ZERO);
    scratch.buf_b.resize(len, ZERO);

    let mut applied = 0usize;
    let mut use_a_as_src = true;

    for j in 0..deg {
        if j == target_slot || site.dims[j] == 1 {
            continue;
        }
        let leg = site.neighbors[j];
        let msg = &msgs[leg.edge][1 - leg.side];
        let d_j = site.dims[j];
        let outer_bonds: usize = site.dims[..j].iter().product();
        let inner: usize = site.dims[j + 1..].iter().product();
        let outer = 2 * outer_bonds;

        if applied == 0 {
            apply_leg_matrix(
                &mut scratch.buf_a[..len],
                &site.data,
                outer,
                d_j,
                inner,
                msg,
            );
            use_a_as_src = true;
        } else if use_a_as_src {
            apply_leg_matrix(
                &mut scratch.buf_b[..len],
                &scratch.buf_a[..len],
                outer,
                d_j,
                inner,
                msg,
            );
            use_a_as_src = false;
        } else {
            apply_leg_matrix(
                &mut scratch.buf_a[..len],
                &scratch.buf_b[..len],
                outer,
                d_j,
                inner,
                msg,
            );
            use_a_as_src = true;
        }
        applied += 1;
    }

    let w_slice: &[Complex64] = if applied == 0 {
        &site.data
    } else if use_a_as_src {
        &scratch.buf_a[..len]
    } else {
        &scratch.buf_b[..len]
    };

    let cols = len / chi;
    scratch.w_perm.resize(len, ZERO);
    scratch.t_perm.resize(len, ZERO);
    move_leg_to_outermost(&mut scratch.w_perm[..len], w_slice, &site.dims, target_slot);
    move_leg_to_outermost(
        &mut scratch.t_perm[..len],
        &site.data,
        &site.dims,
        target_slot,
    );

    gemm_nh(
        out,
        &scratch.w_perm[..len],
        &scratch.t_perm[..len],
        chi,
        cols,
        chi,
    );
    symmetrize_and_normalize_trace(out, chi);
}

/// Refresh outgoing messages from `qubits` to all their neighbors (1-hop local update).
pub(super) fn refresh_local_messages(
    sites: &[SiteTensor],
    bp: &mut BpState,
    qubits: &[usize],
    scratch: &mut BpScratch,
) {
    let mut cand = Vec::new();
    for &q in qubits {
        let site = &sites[q];
        for (slot, leg) in site.neighbors.iter().enumerate() {
            let chi = site.dims[slot];
            cand.resize(chi * chi, ZERO);
            compute_outgoing_message(site, slot, &bp.msgs, scratch, &mut cand[..chi * chi]);
            bp.msgs[leg.edge][leg.side].copy_from_slice(&cand[..chi * chi]);
        }
    }
}

/// Whether the current interaction graph is a forest (contains no cycles).
pub(super) fn is_acyclic(sites: &[SiteTensor], edges: &[BondEdge]) -> bool {
    let n = sites.len();
    if edges.is_empty() {
        return true;
    }
    let mut visited = vec![false; n];
    let mut stack = Vec::with_capacity(n);
    let mut components = 0usize;
    for start in 0..n {
        if visited[start] {
            continue;
        }
        components += 1;
        visited[start] = true;
        stack.push(start);
        while let Some(u) = stack.pop() {
            for leg in &sites[u].neighbors {
                let v = edges[leg.edge].endpoints[1 - leg.side];
                if !visited[v] {
                    visited[v] = true;
                    stack.push(v);
                }
            }
        }
    }
    edges.len() + components == n
}

/// Return `true` when the subgraph of nontrivial (`dim > 1`) bond edges contains a cycle.
/// Trivial `dim == 1` edges carry constant scalar messages and cannot introduce BP loop
/// error, so a product or basis-only state stays exact regardless of its 2q gate graph.
pub(super) fn has_entangled_cycles(sites: &[SiteTensor], edges: &[BondEdge]) -> bool {
    let n = sites.len();
    let entangled_edges = edges.iter().filter(|e| e.dim > 1).count();
    if entangled_edges == 0 {
        return false;
    }
    let mut visited = vec![false; n];
    let mut stack = Vec::with_capacity(n);
    let mut components = 0usize;
    for start in 0..n {
        if visited[start] {
            continue;
        }
        components += 1;
        visited[start] = true;
        stack.push(start);
        while let Some(u) = stack.pop() {
            for leg in &sites[u].neighbors {
                let edge = edges[leg.edge];
                if edge.dim <= 1 {
                    continue;
                }
                let v = edge.endpoints[1 - leg.side];
                if !visited[v] {
                    visited[v] = true;
                    stack.push(v);
                }
            }
        }
    }
    entangled_edges + components != n
}

/// Converge belief-propagation messages across the whole graph.
///
/// Forests use an exact two-pass (leaves-to-root, root-to-leaves) schedule in one
/// iteration. Cyclic graphs use alternating Gauss-Seidel sweeps with adaptive damping.
pub(super) fn run_bp_pass(
    sites: &[SiteTensor],
    edges: &[BondEdge],
    bp: &mut BpState,
    tol: f64,
    max_iters: usize,
    scratch: &mut BpScratch,
) {
    if edges.is_empty() {
        bp.residual = 0.0;
        bp.iterations = 0;
        bp.dirty = false;
        return;
    }

    if is_acyclic(sites, edges) {
        run_exact_tree_bp(sites, edges, bp, scratch);
        return;
    }

    let n = sites.len();
    let mut damping = 0.0f64;
    let mut prev_diff = f64::INFINITY;
    let mut last_diff = 0.0f64;
    let mut iters = 0usize;
    let mut cand = Vec::new();

    for iter in 1..=max_iters.max(1) {
        iters = iter;
        let mut max_diff = 0.0f64;
        let reverse = iter % 2 == 0;
        for step in 0..n {
            let u = if reverse { n - 1 - step } else { step };
            let site = &sites[u];
            if site.neighbors.is_empty() {
                continue;
            }
            for (slot, leg) in site.neighbors.iter().enumerate() {
                let chi = site.dims[slot];
                cand.resize(chi * chi, ZERO);
                compute_outgoing_message(site, slot, &bp.msgs, scratch, &mut cand[..chi * chi]);
                let old = &mut bp.msgs[leg.edge][leg.side];
                let diff = frobenius_diff(&cand[..chi * chi], old);
                if diff > max_diff {
                    max_diff = diff;
                }
                if damping > 0.0 {
                    let keep = 1.0 - damping;
                    for (o, &c) in old.iter_mut().zip(&cand[..chi * chi]) {
                        *o = *o * damping + c * keep;
                    }
                    symmetrize_and_normalize_trace(old, chi);
                } else {
                    old.copy_from_slice(&cand[..chi * chi]);
                }
            }
        }
        last_diff = max_diff;
        if max_diff < tol {
            break;
        }
        if iter >= 2 && max_diff > prev_diff * 0.95 && damping < 0.5 {
            damping = (damping + 0.2).min(0.5);
        }
        prev_diff = max_diff;
    }

    bp.residual = last_diff;
    bp.iterations = iters;
    bp.dirty = false;
}

/// Exact two-pass message passing on a forest: upward from leaves to roots, then downward
/// from roots to leaves.
fn run_exact_tree_bp(
    sites: &[SiteTensor],
    edges: &[BondEdge],
    bp: &mut BpState,
    scratch: &mut BpScratch,
) {
    let n = sites.len();
    let mut visited = vec![false; n];
    let mut parent_slot: Vec<Option<usize>> = vec![None; n];
    let mut order = Vec::with_capacity(n);

    for start in 0..n {
        if visited[start] || sites[start].neighbors.is_empty() {
            continue;
        }
        order.clear();
        visited[start] = true;
        order.push(start);
        let mut head = 0;
        while head < order.len() {
            let u = order[head];
            head += 1;
            for leg in &sites[u].neighbors {
                let v = edges[leg.edge].endpoints[1 - leg.side];
                if !visited[v] {
                    visited[v] = true;
                    parent_slot[v] = Some(edges[leg.edge].slots[1 - leg.side]);
                    order.push(v);
                }
            }
        }

        let mut cand = Vec::new();
        // Upward pass: children -> parents.
        for &u in order.iter().rev() {
            if let Some(p_slot) = parent_slot[u] {
                let site = &sites[u];
                let leg = site.neighbors[p_slot];
                let chi = site.dims[p_slot];
                cand.resize(chi * chi, ZERO);
                compute_outgoing_message(site, p_slot, &bp.msgs, scratch, &mut cand[..chi * chi]);
                bp.msgs[leg.edge][leg.side].copy_from_slice(&cand[..chi * chi]);
            }
        }

        // Downward pass: parents -> children.
        for &u in &order {
            let site = &sites[u];
            let p_slot = parent_slot[u];
            for (slot, leg) in site.neighbors.iter().enumerate() {
                if Some(slot) == p_slot {
                    continue;
                }
                let chi = site.dims[slot];
                cand.resize(chi * chi, ZERO);
                compute_outgoing_message(site, slot, &bp.msgs, scratch, &mut cand[..chi * chi]);
                bp.msgs[leg.edge][leg.side].copy_from_slice(&cand[..chi * chi]);
            }
        }
    }

    bp.residual = 0.0;
    bp.iterations = 1;
    bp.dirty = false;
}
