//! Belief propagation message passing for graph-native tensor networks.

use std::collections::VecDeque;

use num_complex::Complex64;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use smallvec::SmallVec;

use super::linalg::{
    JacobiWorkspace, ONE, ZERO, apply_leg_matrix, frobenius_diff, hermitian_psd_sqrt_and_inv_into,
    symmetrize_and_normalize_trace,
};
use super::readout::PlaquetteCache;
use super::{BondEdge, SiteTensor};
use crate::backend::NORM_CLAMP_MIN;
use crate::backend::gemm::gemm_nh_seq;

/// Minimum sites in one independent color class before fanning out across Rayon threads.
#[cfg(feature = "parallel")]
const MIN_PAR_BP_SITES: usize = 8;

/// Minimum missing message square roots before computing Jacobi EVDs in parallel.
#[cfg(feature = "parallel")]
const MIN_PAR_SQRT_SLOTS: usize = 4;

/// Relative eigenvalue regularization floor for `R = sqrt(M)` / `R^{-1}` during
/// truncating two-site updates (`cond(R) <= 1e6`).
pub(super) const ENV_SQRT_REG: f64 = 1e-12;

/// Cached regularized `(sqrt(M), M^{-1/2})` pair for one directed BP message slot.
#[derive(Default)]
pub(super) struct MsgSqrtSlot {
    pub(super) r_mat: Vec<Complex64>,
    pub(super) r_inv: Vec<Complex64>,
    pub(super) valid: bool,
}

/// Mutable belief-propagation message state held behind a `RefCell` so `&self` readout
/// methods can converge stale messages lazily while keeping the backend `Send`.
#[derive(Default)]
pub(super) struct BpState {
    /// Directed Hermitian PSD messages per edge: `[u -> v, v -> u]`, each `dim x dim`
    /// row-major and normalized to unit trace.
    pub(super) msgs: Vec<[Vec<Complex64>; 2]>,
    /// Lazily populated regularized `(sqrt(M), M^{-1/2})` cache aligned with `msgs`.
    pub(super) msg_sqrt: Vec<[MsgSqrtSlot; 2]>,
    pub(super) dirty: bool,
    pub(super) residual: f64,
    pub(super) iterations: usize,
    pub(super) scratch: BpScratch,
    pub(super) color_edge_count: usize,
    pub(super) color_classes: Vec<Vec<usize>>,
    pub(super) plaquette_cache: PlaquetteCache,
}

impl BpState {
    pub(super) fn invalidate_slot_sqrt(&mut self, edge: usize, side: usize) {
        if let Some(pair) = self.msg_sqrt.get_mut(edge) {
            pair[side].valid = false;
        }
    }

    pub(super) fn invalidate_all_sqrt(&mut self) {
        for pair in &mut self.msg_sqrt {
            pair[0].valid = false;
            pair[1].valid = false;
        }
    }

    /// Populate both directions of `edge` directly from a real non-negative diagonal
    /// message spectrum `diag_vals` in `O(dim)` without running a Jacobi EVD.
    pub(super) fn set_diag_edge_sqrt(&mut self, edge: usize, diag_vals: &[f64]) {
        if self.msg_sqrt.len() < self.msgs.len() {
            self.msg_sqrt.resize_with(self.msgs.len(), Default::default);
        }
        let dim = diag_vals.len();
        let n2 = dim * dim;
        let d_max = diag_vals.iter().copied().fold(0.0f64, f64::max);
        let [s0, s1] = &mut self.msg_sqrt[edge];
        s0.r_mat.resize(n2, ZERO);
        s0.r_mat.fill(ZERO);
        s0.r_inv.resize(n2, ZERO);
        s0.r_inv.fill(ZERO);
        if dim == 1 {
            let w = diag_vals[0].max(NORM_CLAMP_MIN).sqrt();
            s0.r_mat[0] = Complex64::new(w, 0.0);
            s0.r_inv[0] = Complex64::new(1.0 / w, 0.0);
        } else if d_max <= NORM_CLAMP_MIN || !d_max.is_finite() {
            for i in 0..dim {
                s0.r_mat[i * dim + i] = ONE;
                s0.r_inv[i * dim + i] = ONE;
            }
        } else {
            let floor = (ENV_SQRT_REG * d_max).max(NORM_CLAMP_MIN);
            for (i, &val) in diag_vals.iter().enumerate() {
                let w = val.max(floor).sqrt();
                s0.r_mat[i * dim + i] = Complex64::new(w, 0.0);
                s0.r_inv[i * dim + i] = Complex64::new(1.0 / w, 0.0);
            }
        }
        s0.valid = true;
        s1.r_mat.resize(n2, ZERO);
        s1.r_mat.copy_from_slice(&s0.r_mat[..n2]);
        s1.r_inv.resize(n2, ZERO);
        s1.r_inv.copy_from_slice(&s0.r_inv[..n2]);
        s1.valid = true;
    }

    /// Ensure cached `(sqrt(M), M^{-1/2})` entries exist for every `(edge, side, dim)` in
    /// `needed`, computing missing entries once (in parallel when the batch is wide).
    pub(super) fn ensure_sqrt_slots(
        &mut self,
        needed: &[(usize, usize, usize)],
        jacobi: &mut JacobiWorkspace,
    ) {
        if needed.is_empty() {
            return;
        }
        if self.msg_sqrt.len() < self.msgs.len() {
            self.msg_sqrt.resize_with(self.msgs.len(), Default::default);
        }
        let mut missing: SmallVec<[(usize, usize, usize); 16]> = SmallVec::new();
        for &(edge, side, dim) in needed {
            let slot = &self.msg_sqrt[edge][side];
            if slot.valid {
                debug_assert_eq!(slot.r_mat.len(), dim * dim);
                debug_assert_eq!(slot.r_inv.len(), dim * dim);
            } else if !missing.iter().any(|&(e, s, _)| e == edge && s == side) {
                missing.push((edge, side, dim));
            }
        }
        if missing.is_empty() {
            return;
        }

        #[cfg(feature = "parallel")]
        if missing.len() >= MIN_PAR_SQRT_SLOTS
            && !crate::backend::serial_kernels()
            && rayon::current_num_threads() > 1
        {
            let msgs_ref = self.msgs.as_slice();
            let computed: Vec<(usize, usize, Vec<Complex64>, Vec<Complex64>)> = missing
                .par_iter()
                .map_init(JacobiWorkspace::default, |ws, &(edge, side, dim)| {
                    let n2 = dim * dim;
                    let mut r_mat = vec![ZERO; n2];
                    let mut r_inv = vec![ZERO; n2];
                    hermitian_psd_sqrt_and_inv_into(
                        &msgs_ref[edge][side],
                        dim,
                        ENV_SQRT_REG,
                        ws,
                        &mut r_mat,
                        &mut r_inv,
                    );
                    (edge, side, r_mat, r_inv)
                })
                .collect();
            for (edge, side, r_mat, r_inv) in computed {
                let slot = &mut self.msg_sqrt[edge][side];
                slot.r_mat = r_mat;
                slot.r_inv = r_inv;
                slot.valid = true;
            }
            return;
        }

        for &(edge, side, dim) in &missing {
            let n2 = dim * dim;
            let slot = &mut self.msg_sqrt[edge][side];
            slot.r_mat.resize(n2, ZERO);
            slot.r_inv.resize(n2, ZERO);
            hermitian_psd_sqrt_and_inv_into(
                &self.msgs[edge][side],
                dim,
                ENV_SQRT_REG,
                jacobi,
                &mut slot.r_mat[..n2],
                &mut slot.r_inv[..n2],
            );
            slot.valid = true;
        }
    }
}

impl Clone for BpState {
    fn clone(&self) -> Self {
        Self {
            msgs: self.msgs.clone(),
            msg_sqrt: (0..self.msgs.len())
                .map(|_| [MsgSqrtSlot::default(), MsgSqrtSlot::default()])
                .collect(),
            dirty: self.dirty,
            residual: self.residual,
            iterations: self.iterations,
            scratch: BpScratch::default(),
            color_edge_count: 0,
            color_classes: Vec::new(),
            plaquette_cache: PlaquetteCache::default(),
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
    cand: Vec<Complex64>,
    level_bufs: Vec<Vec<Complex64>>,
    site_out: Vec<Vec<Complex64>>,
    nbhd_seen: Vec<u32>,
    nbhd_epoch: u32,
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

/// Apply incoming BP messages for every slot in `slots` to `src`, writing the result into
/// `dst[..len]` with zero trailing copies.
fn apply_leg_range(
    dst: &mut [Complex64],
    tmp: &mut [Complex64],
    src: &[Complex64],
    site: &SiteTensor,
    slots: &[usize],
    msgs: &[[Vec<Complex64>; 2]],
) {
    let len = site.data.len();
    let count = slots.len();
    debug_assert!(count >= 1);
    let mut write_to_dst = count % 2 == 1;
    let mut from_src = true;

    for &j in slots {
        let leg = site.neighbors[j];
        let msg = &msgs[leg.edge][1 - leg.side];
        let d_j = site.dims[j];
        let outer_bonds: usize = site.dims[..j].iter().product();
        let inner: usize = site.dims[j + 1..].iter().product();
        let outer = 2 * outer_bonds;

        if from_src {
            if write_to_dst {
                apply_leg_matrix(&mut dst[..len], src, outer, d_j, inner, msg);
            } else {
                apply_leg_matrix(&mut tmp[..len], src, outer, d_j, inner, msg);
            }
            from_src = false;
        } else if write_to_dst {
            apply_leg_matrix(&mut dst[..len], &tmp[..len], outer, d_j, inner, msg);
        } else {
            apply_leg_matrix(&mut tmp[..len], &dst[..len], outer, d_j, inner, msg);
        }
        write_to_dst = !write_to_dst;
    }
}

/// Contract weighted tensor `w_slice` against `site.data` along all axes except `slot`
/// and write the normalized Hermitian PSD message into `out`.
fn finalize_slot_message(
    site: &SiteTensor,
    slot: usize,
    w_slice: &[Complex64],
    w_perm: &mut [Complex64],
    t_perm: &mut [Complex64],
    out: &mut [Complex64],
) {
    let chi = site.dims[slot];
    let len = site.data.len();
    let cols = len / chi;
    move_leg_to_outermost(&mut w_perm[..len], w_slice, &site.dims, slot);
    move_leg_to_outermost(&mut t_perm[..len], &site.data, &site.dims, slot);
    gemm_nh_seq(out, &w_perm[..len], &t_perm[..len], chi, cols, chi);
    symmetrize_and_normalize_trace(out, chi);
}

#[allow(clippy::too_many_arguments)]
fn fill_outgoing_tree(
    site: &SiteTensor,
    targets: &[usize],
    cur: &[Complex64],
    msgs: &[[Vec<Complex64>; 2]],
    level_bufs: &mut [Vec<Complex64>],
    tmp: &mut [Complex64],
    w_perm: &mut [Complex64],
    t_perm: &mut [Complex64],
    out_buf: &mut [Complex64],
    slot_offsets: &[usize],
) {
    if targets.len() == 1 {
        let slot = targets[0];
        let chi = site.dims[slot];
        let off = slot_offsets[slot];
        finalize_slot_message(
            site,
            slot,
            cur,
            w_perm,
            t_perm,
            &mut out_buf[off..off + chi * chi],
        );
        return;
    }

    let mid = targets.len() / 2;
    let len = site.data.len();
    let (this_buf, rest_bufs) = level_bufs
        .split_first_mut()
        .expect("level_bufs pre-sized for tree depth");
    if this_buf.len() < len {
        this_buf.resize(len, ZERO);
    }

    // Left half needs incoming messages from the right half.
    apply_leg_range(this_buf, tmp, cur, site, &targets[mid..], msgs);
    fill_outgoing_tree(
        site,
        &targets[..mid],
        &this_buf[..len],
        msgs,
        rest_bufs,
        tmp,
        w_perm,
        t_perm,
        out_buf,
        slot_offsets,
    );

    // Right half needs incoming messages from the left half.
    apply_leg_range(this_buf, tmp, cur, site, &targets[..mid], msgs);
    fill_outgoing_tree(
        site,
        &targets[mid..],
        &this_buf[..len],
        msgs,
        rest_bufs,
        tmp,
        w_perm,
        t_perm,
        out_buf,
        slot_offsets,
    );
}

/// Compute all outgoing messages of `site` (optionally skipping `skip_slot`) using a
/// divide-and-conquer prefix/suffix contraction tree and pack them contiguously into
/// `out_buf` in slot order (`slot_offsets[slot]`).
pub(super) fn compute_site_outgoing_packed(
    site: &SiteTensor,
    msgs: &[[Vec<Complex64>; 2]],
    skip_slot: Option<usize>,
    scratch: &mut BpScratch,
    out_buf: &mut Vec<Complex64>,
) {
    let deg = site.neighbors.len();
    let mut slot_offsets: SmallVec<[usize; 8]> = SmallVec::with_capacity(deg);
    let mut total_elems = 0usize;
    for &d in &site.dims {
        slot_offsets.push(total_elems);
        total_elems += d * d;
    }
    out_buf.resize(total_elems, ZERO);
    if deg == 0 {
        return;
    }

    // Fast path for degree-1 leaves.
    if deg == 1 {
        if skip_slot == Some(0) {
            return;
        }
        let chi = site.dims[0];
        if chi == 1 {
            out_buf[0] = ONE;
            return;
        }
        let s0 = &site.data[..chi];
        let s1 = &site.data[chi..2 * chi];
        for a in 0..chi {
            let s0a = s0[a];
            let s1a = s1[a];
            for b in 0..chi {
                out_buf[a * chi + b] = s0a * s0[b].conj() + s1a * s1[b].conj();
            }
        }
        symmetrize_and_normalize_trace(&mut out_buf[..chi * chi], chi);
        return;
    }

    let mut targets: SmallVec<[usize; 6]> = SmallVec::new();
    for slot in 0..deg {
        if Some(slot) == skip_slot {
            continue;
        }
        if site.dims[slot] == 1 {
            out_buf[slot_offsets[slot]] = ONE;
        } else {
            targets.push(slot);
        }
    }
    if targets.is_empty() {
        return;
    }

    // Place larger bond dimensions in the shallower left branch so the heaviest leg
    // contractions execute the fewest times.
    targets.sort_unstable_by(|&a, &b| site.dims[b].cmp(&site.dims[a]));

    let len = site.data.len();
    if scratch.buf_a.len() < len {
        scratch.buf_a.resize(len, ZERO);
    }
    if scratch.buf_b.len() < len {
        scratch.buf_b.resize(len, ZERO);
    }
    if scratch.w_perm.len() < len {
        scratch.w_perm.resize(len, ZERO);
    }
    if scratch.t_perm.len() < len {
        scratch.t_perm.resize(len, ZERO);
    }

    // If skip_slot carries a nontrivial incoming message, contract it once up front.
    let base_is_buf_a = if let Some(p_slot) = skip_slot
        && site.dims[p_slot] > 1
    {
        let leg = site.neighbors[p_slot];
        let msg = &msgs[leg.edge][1 - leg.side];
        let d_j = site.dims[p_slot];
        let outer_bonds: usize = site.dims[..p_slot].iter().product();
        let inner: usize = site.dims[p_slot + 1..].iter().product();
        apply_leg_matrix(
            &mut scratch.buf_a[..len],
            &site.data,
            2 * outer_bonds,
            d_j,
            inner,
            msg,
        );
        true
    } else {
        false
    };

    let depth_needed = (usize::BITS - targets.len().leading_zeros()) as usize + 1;
    if scratch.level_bufs.len() < depth_needed {
        scratch.level_bufs.resize_with(depth_needed, Vec::new);
    }

    let base_slice: &[Complex64] = if base_is_buf_a {
        &scratch.buf_a[..len]
    } else {
        &site.data
    };
    fill_outgoing_tree(
        site,
        &targets,
        base_slice,
        msgs,
        &mut scratch.level_bufs,
        &mut scratch.buf_b,
        &mut scratch.w_perm,
        &mut scratch.t_perm,
        out_buf,
        &slot_offsets,
    );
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

    if chi == 1 {
        out[0] = ONE;
        return;
    }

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
    if scratch.buf_a.len() < len {
        scratch.buf_a.resize(len, ZERO);
    }
    if scratch.buf_b.len() < len {
        scratch.buf_b.resize(len, ZERO);
    }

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

    if scratch.w_perm.len() < len {
        scratch.w_perm.resize(len, ZERO);
    }
    if scratch.t_perm.len() < len {
        scratch.t_perm.resize(len, ZERO);
    }
    finalize_slot_message(
        site,
        target_slot,
        w_slice,
        &mut scratch.w_perm,
        &mut scratch.t_perm,
        out,
    );
}

/// Refresh outgoing messages from `qubits` to all their neighbors (1-hop local update).
pub(super) fn refresh_local_messages(
    sites: &[SiteTensor],
    bp: &mut BpState,
    qubits: &[usize],
    scratch: &mut BpScratch,
) {
    let mut packed = std::mem::take(&mut scratch.cand);
    for &q in qubits {
        let site = &sites[q];
        if site.neighbors.is_empty() {
            continue;
        }
        compute_site_outgoing_packed(site, &bp.msgs, None, scratch, &mut packed);
        let mut off = 0usize;
        for (slot, leg) in site.neighbors.iter().enumerate() {
            let n2 = site.dims[slot] * site.dims[slot];
            bp.msgs[leg.edge][leg.side].copy_from_slice(&packed[off..off + n2]);
            bp.invalidate_slot_sqrt(leg.edge, leg.side);
            off += n2;
        }
    }
    scratch.cand = packed;
}

/// Bounded-radius local BP refresh around `seeds` within hop distance `max_hops`.
///
/// Propagates updated bond environments across a constant-size neighborhood in `O(1)`
/// time per overlapping gate on bounded-degree graphs instead of sweeping the full graph.
pub(super) fn refresh_neighborhood_messages(
    sites: &[SiteTensor],
    edges: &[BondEdge],
    bp: &mut BpState,
    seeds: &[usize],
    max_hops: usize,
    scratch: &mut BpScratch,
) {
    let n = sites.len();
    if scratch.nbhd_seen.len() < n {
        scratch.nbhd_seen.resize(n, 0);
    }
    scratch.nbhd_epoch = scratch.nbhd_epoch.wrapping_add(1);
    if scratch.nbhd_epoch == 0 {
        scratch.nbhd_seen.fill(0);
        scratch.nbhd_epoch = 1;
    }
    let epoch = scratch.nbhd_epoch;

    let mut region: SmallVec<[usize; 32]> = SmallVec::new();
    let mut queue: SmallVec<[(usize, usize); 32]> = SmallVec::new();
    for &q in seeds {
        if q < n && scratch.nbhd_seen[q] != epoch && !sites[q].neighbors.is_empty() {
            scratch.nbhd_seen[q] = epoch;
            queue.push((q, 0));
        }
    }
    let mut head = 0usize;
    while head < queue.len() {
        let (u, dist) = queue[head];
        head += 1;
        region.push(u);
        if dist >= max_hops {
            continue;
        }
        for leg in &sites[u].neighbors {
            let edge = edges[leg.edge];
            if edge.dim <= 1 {
                continue;
            }
            let v = edge.endpoints[1 - leg.side];
            if scratch.nbhd_seen[v] != epoch {
                scratch.nbhd_seen[v] = epoch;
                queue.push((v, dist + 1));
            }
        }
    }

    if region.is_empty() {
        return;
    }

    // Two sweeps (inward from boundary to seeds, then outward from seeds) propagate
    // freshly truncated bond messages into both endpoints' external environments.
    let mut packed = std::mem::take(&mut scratch.cand);
    for &u in region.iter().rev().chain(region.iter()) {
        let site = &sites[u];
        compute_site_outgoing_packed(site, &bp.msgs, None, scratch, &mut packed);
        let mut off = 0usize;
        for (slot, leg) in site.neighbors.iter().enumerate() {
            let n2 = site.dims[slot] * site.dims[slot];
            bp.msgs[leg.edge][leg.side].copy_from_slice(&packed[off..off + n2]);
            bp.invalidate_slot_sqrt(leg.edge, leg.side);
            off += n2;
        }
    }
    scratch.cand = packed;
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

/// Partition non-isolated vertices into deterministic independent sets.
///
/// Uses BFS 2-coloring on bipartite graphs (heavy-hex, 2D grids, chains, trees) so every
/// full sweep runs in two parallel phases, falling back to greedy coloring on odd-cycle
/// graphs.
fn ensure_vertex_coloring(sites: &[SiteTensor], edges: &[BondEdge], bp: &mut BpState) {
    if bp.color_edge_count == edges.len() && !bp.color_classes.is_empty() {
        return;
    }
    let n = sites.len();
    let mut color = vec![u32::MAX; n];
    let mut queue = VecDeque::new();
    let mut bipartite = true;

    'bfs: for start in 0..n {
        if color[start] != u32::MAX || sites[start].neighbors.is_empty() {
            continue;
        }
        color[start] = 0;
        queue.push_back(start);
        while let Some(u) = queue.pop_front() {
            let next_c = 1 - color[u];
            for leg in &sites[u].neighbors {
                let v = edges[leg.edge].endpoints[1 - leg.side];
                if color[v] == u32::MAX {
                    color[v] = next_c;
                    queue.push_back(v);
                } else if color[v] == color[u] {
                    bipartite = false;
                    break 'bfs;
                }
            }
        }
    }

    let num_colors = if bipartite {
        2
    } else {
        color.fill(u32::MAX);
        let mut max_c = 0usize;
        let mut used_vec = Vec::new();
        for u in 0..n {
            if sites[u].neighbors.is_empty() {
                continue;
            }
            let mut mask = 0u64;
            let mut overflow = false;
            for leg in &sites[u].neighbors {
                let v = edges[leg.edge].endpoints[1 - leg.side];
                let cv = color[v];
                if cv != u32::MAX {
                    if cv < 64 {
                        mask |= 1u64 << cv;
                    } else {
                        overflow = true;
                    }
                }
            }
            let chosen = if !overflow && mask != u64::MAX {
                (!mask).trailing_zeros() as usize
            } else {
                used_vec.clear();
                used_vec.resize(max_c + 2, false);
                for leg in &sites[u].neighbors {
                    let v = edges[leg.edge].endpoints[1 - leg.side];
                    let cv = color[v] as usize;
                    if cv < used_vec.len() {
                        used_vec[cv] = true;
                    }
                }
                used_vec.iter().position(|&b| !b).unwrap_or(max_c + 1)
            };
            color[u] = chosen as u32;
            if chosen + 1 > max_c {
                max_c = chosen + 1;
            }
        }
        max_c
    };

    bp.color_classes.clear();
    bp.color_classes.resize_with(num_colors, Vec::new);
    for (u, &c) in color.iter().enumerate() {
        if c != u32::MAX {
            bp.color_classes[c as usize].push(u);
        }
    }
    bp.color_classes.retain(|cls| !cls.is_empty());
    bp.color_edge_count = edges.len();
}

/// Converge belief-propagation messages across the whole graph.
///
/// Forests use an exact two-pass (leaves-to-root, root-to-leaves) schedule in one
/// iteration. Cyclic graphs use vertex-colored Gauss-Seidel sweeps with adaptive damping
/// and deterministic Rayon parallelism over each independent color class.
pub(super) fn run_bp_pass(
    sites: &[SiteTensor],
    edges: &[BondEdge],
    bp: &mut BpState,
    tol: f64,
    max_iters: usize,
    scratch: &mut BpScratch,
) {
    bp.plaquette_cache.invalidate();
    bp.invalidate_all_sqrt();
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

    ensure_vertex_coloring(sites, edges, bp);
    let num_classes = bp.color_classes.len();

    let mut damping = 0.0f64;
    let mut prev_diff = f64::INFINITY;
    let mut last_diff = 0.0f64;
    let mut iters = 0usize;
    let mut site_out = std::mem::take(&mut scratch.site_out);

    for iter in 1..=max_iters.max(1) {
        iters = iter;
        let mut max_diff = 0.0f64;
        let reverse = iter % 2 == 0;

        for c_step in 0..num_classes {
            let c_idx = if reverse {
                num_classes - 1 - c_step
            } else {
                c_step
            };
            let class = &bp.color_classes[c_idx];
            if site_out.len() < class.len() {
                site_out.resize_with(class.len(), Vec::new);
            }
            let out_slice = &mut site_out[..class.len()];

            let ran_par = {
                #[cfg(feature = "parallel")]
                {
                    if class.len() >= MIN_PAR_BP_SITES && !crate::backend::serial_kernels() {
                        let msgs_ref = bp.msgs.as_slice();
                        class
                            .par_iter()
                            .zip(out_slice.par_iter_mut())
                            .for_each_init(BpScratch::default, |local_scratch, (&u, out_buf)| {
                                crate::backend::with_serial_kernels(|| {
                                    compute_site_outgoing_packed(
                                        &sites[u],
                                        msgs_ref,
                                        None,
                                        local_scratch,
                                        out_buf,
                                    );
                                });
                            });
                        true
                    } else {
                        false
                    }
                }
                #[cfg(not(feature = "parallel"))]
                {
                    false
                }
            };

            if !ran_par {
                for (&u, out_buf) in class.iter().zip(out_slice.iter_mut()) {
                    compute_site_outgoing_packed(&sites[u], &bp.msgs, None, scratch, out_buf);
                }
            }

            // Commit the independent color class in deterministic vertex order.
            for (&u, out_buf) in class.iter().zip(out_slice.iter()) {
                let site = &sites[u];
                let mut off = 0usize;
                for (slot, leg) in site.neighbors.iter().enumerate() {
                    let chi = site.dims[slot];
                    let n2 = chi * chi;
                    let cand = &out_buf[off..off + n2];
                    off += n2;
                    let old = &mut bp.msgs[leg.edge][leg.side];
                    let diff = frobenius_diff(cand, old);
                    if diff > max_diff {
                        max_diff = diff;
                    }
                    if damping > 0.0 {
                        let keep = 1.0 - damping;
                        for (o, &c) in old.iter_mut().zip(cand) {
                            *o = *o * damping + c * keep;
                        }
                        symmetrize_and_normalize_trace(old, chi);
                    } else {
                        old.copy_from_slice(cand);
                    }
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

    scratch.site_out = site_out;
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
    let mut cand = std::mem::take(&mut scratch.cand);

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

        // Downward pass: parents -> children using prefix/suffix tree contraction.
        for &u in &order {
            let site = &sites[u];
            let p_slot = parent_slot[u];
            if site.neighbors.len() <= usize::from(p_slot.is_some()) {
                continue;
            }
            compute_site_outgoing_packed(site, &bp.msgs, p_slot, scratch, &mut cand);
            let mut off = 0usize;
            for (slot, leg) in site.neighbors.iter().enumerate() {
                let n2 = site.dims[slot] * site.dims[slot];
                if Some(slot) != p_slot {
                    bp.msgs[leg.edge][leg.side].copy_from_slice(&cand[off..off + n2]);
                }
                off += n2;
            }
        }
    }

    scratch.cand = cand;
    bp.residual = 0.0;
    bp.iterations = 1;
    bp.dirty = false;
}
