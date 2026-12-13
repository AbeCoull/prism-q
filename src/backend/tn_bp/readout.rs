//! Expectation values, cached 2x2 plaquette 1-loop readout, grouped Pauli evaluation,
//! reduced density matrices, native conditional sampling, and dense contraction for TN-BP.

use std::collections::VecDeque;

use num_complex::Complex64;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use smallvec::SmallVec;

use super::bp::{
    BpScratch, BpState, compute_outgoing_message, is_acyclic, move_leg_to_outermost, run_bp_pass,
};
use super::linalg::{ONE, ZERO, apply_leg_matrix, move_two_legs_to_last, pauli_matrix};
use super::{BondEdge, SiteTensor, TensorNetworkBpBackend};
use crate::backend::gemm::{gemm_nh, gemm_nn};
use crate::backend::{BasisSamples, NORM_CLAMP_MIN, measurement_inv_norm};
use crate::error::{PrismError, Result};
use crate::hash::FxHashMap;
use crate::pauli::{PauliAxis, PauliTerm};

/// Maximum bond dimension on plaquette edges for 2x2 1-loop readout (`chi^2 <= 256`).
const MAX_PLAQUETTE_BOND_DIM: usize = 16;

/// Maximum qubit count for full dense statevector/probability contraction.
pub(super) const MAX_DENSE_CONTRACTION_QUBITS: usize = 16;

/// Maximum subsystem width `k` for Pauli-reconstruction reduced density matrices past
/// `MAX_DENSE_CONTRACTION_QUBITS` (`4^6 = 4096` Pauli strings).
pub(super) const MAX_PAULI_RDM_QUBITS: usize = 6;

#[cfg(feature = "parallel")]
const MIN_SHOTS_FOR_PAR: usize = 32;

#[cfg(feature = "parallel")]
const MIN_PAR_READOUT_QUBITS: usize = 16;

/// Precomputed identity vertex tensors and complement products for one 2x2 plaquette.
struct CachedPlaquette {
    cycle: [usize; 4],
    edge_ids: [usize; 4],
    left_slots: [usize; 4],
    right_slots: [usize; 4],
    d_sq: [usize; 4],
    fwd_sides: [usize; 4],
    /// `pair_23[pos] = E_id[(pos+2)%4] * E_id[(pos+3)%4]` of shape `d_sq[(pos+1)%4] x d_sq[(pos+3)%4]`.
    pair_23: [Vec<Complex64>; 4],
    /// `env_3[pos] = E_id[(pos+1)%4] * pair_23[pos]` of shape `d_sq[pos] x d_sq[(pos+3)%4]`.
    env_3: [Vec<Complex64>; 4],
    local_norms: [Complex64; 4],
    edge_norms: [Complex64; 4],
    z_bp: Complex64,
    loop_weight: f64,
}

/// Cached 2x2 plaquette identity tensors and topology index, invalidated on state mutation
/// or BP re-convergence.
#[derive(Default)]
pub(super) struct PlaquetteCache {
    valid: bool,
    epoch: u64,
    topo_edge_count: usize,
    raw_plaquettes: Vec<[usize; 4]>,
    cached: Vec<CachedPlaquette>,
    by_qubit: Vec<SmallVec<[usize; 4]>>,
}

impl PlaquetteCache {
    pub(super) fn invalidate(&mut self) {
        self.valid = false;
    }

    pub(super) fn clear_all(&mut self) {
        self.valid = false;
        self.epoch = 0;
        self.topo_edge_count = 0;
        self.raw_plaquettes.clear();
        self.cached.clear();
        self.by_qubit.clear();
    }

    #[cfg(test)]
    pub(super) fn is_valid_for(&self, epoch: u64) -> bool {
        self.valid && self.epoch == epoch
    }

    #[cfg(test)]
    pub(super) fn cached_count(&self) -> usize {
        self.cached.len()
    }
}

/// Single-site reduced density matrix `[[p0, r*], [r, p1]]` from converged BP messages.
pub(super) fn site_rdm_1q_with(
    sites: &[SiteTensor],
    msgs: &[[Vec<Complex64>; 2]],
    qubit: usize,
    scratch: &mut BpScratch,
) -> [[Complex64; 2]; 2] {
    let site = &sites[qubit];
    let deg = site.neighbors.len();
    let bond_prod = site.bond_prod();
    let len = site.data.len();

    let mut applied = 0usize;
    let mut use_a_as_src = true;

    for j in 0..deg {
        if site.dims[j] == 1 {
            continue;
        }
        let leg = site.neighbors[j];
        let msg = &msgs[leg.edge][1 - leg.side];
        let outer_bonds: usize = site.dims[..j].iter().product();
        let inner: usize = site.dims[j + 1..].iter().product();
        let outer = 2 * outer_bonds;

        if applied == 0 {
            if scratch.buf_a.len() < len {
                scratch.buf_a.resize(len, ZERO);
            }
            apply_leg_matrix(
                &mut scratch.buf_a[..len],
                &site.data,
                outer,
                site.dims[j],
                inner,
                msg,
            );
            use_a_as_src = true;
        } else if use_a_as_src {
            if scratch.buf_b.len() < len {
                scratch.buf_b.resize(len, ZERO);
            }
            apply_leg_matrix(
                &mut scratch.buf_b[..len],
                &scratch.buf_a[..len],
                outer,
                site.dims[j],
                inner,
                msg,
            );
            use_a_as_src = false;
        } else {
            apply_leg_matrix(
                &mut scratch.buf_a[..len],
                &scratch.buf_b[..len],
                outer,
                site.dims[j],
                inner,
                msg,
            );
            use_a_as_src = true;
        }
        applied += 1;
    }

    let cur: &[Complex64] = if applied == 0 {
        &site.data
    } else if use_a_as_src {
        &scratch.buf_a[..len]
    } else {
        &scratch.buf_b[..len]
    };

    let w0 = &cur[..bond_prod];
    let w1 = &cur[bond_prod..];
    let t0 = &site.data[..bond_prod];
    let t1 = &site.data[bond_prod..];

    let mut r00 = ZERO;
    let mut r01 = ZERO;
    let mut r11 = ZERO;
    for i in 0..bond_prod {
        let t0c = t0[i].conj();
        let t1c = t1[i].conj();
        r00 += w0[i] * t0c;
        r01 += w0[i] * t1c;
        r11 += w1[i] * t1c;
    }

    let p0 = r00.re.max(0.0);
    let p1 = r11.re.max(0.0);
    let tr = p0 + p1;
    if tr > NORM_CLAMP_MIN && tr.is_finite() {
        let inv = 1.0 / tr;
        [
            [Complex64::new(p0 * inv, 0.0), r01 * inv],
            [r01.conj() * inv, Complex64::new(p1 * inv, 0.0)],
        ]
    } else {
        [
            [Complex64::new(0.5, 0.0), ZERO],
            [ZERO, Complex64::new(0.5, 0.0)],
        ]
    }
}

/// Apply a 2x2 operator to a site tensor buffer `[2, bond_prod]`.
fn apply_op_1q_copy(data: &[Complex64], op: &[[Complex64; 2]; 2]) -> Vec<Complex64> {
    let bond_prod = data.len() / 2;
    let mut out = vec![ZERO; data.len()];
    let (s0, s1) = data.split_at(bond_prod);
    let (d0, d1) = out.split_at_mut(bond_prod);
    let (u00, u01) = (op[0][0], op[0][1]);
    let (u10, u11) = (op[1][0], op[1][1]);
    for i in 0..bond_prod {
        d0[i] = u00 * s0[i] + u01 * s1[i];
        d1[i] = u10 * s0[i] + u11 * s1[i];
    }
    out
}

/// Single-qubit Pauli expectation from a 2x2 reduced density matrix.
#[inline]
fn rdm_1q_pauli(rho: &[[Complex64; 2]; 2], axis: PauliAxis) -> f64 {
    match axis {
        PauliAxis::X => (2.0 * rho[0][1].re).clamp(-1.0, 1.0),
        PauliAxis::Y => (2.0 * rho[1][0].im).clamp(-1.0, 1.0),
        PauliAxis::Z => (rho[0][0].re - rho[1][1].re).clamp(-1.0, 1.0),
    }
}

#[inline]
fn axis_index(axis: PauliAxis) -> usize {
    match axis {
        PauliAxis::X => 0,
        PauliAxis::Y => 1,
        PauliAxis::Z => 2,
    }
}

/// Contract a site with optional 1q operator `op` and all incoming messages except
/// `exclude_slot`, producing the `chi x chi` bond matrix `out[a, a']`.
fn site_operator_message(
    site: &SiteTensor,
    op: Option<&[[Complex64; 2]; 2]>,
    exclude_slot: usize,
    msgs: &[[Vec<Complex64>; 2]],
    override_msgs: &[(usize, &[Complex64])],
) -> Vec<Complex64> {
    let deg = site.neighbors.len();
    let chi = site.dims[exclude_slot];
    let len = site.data.len();

    let mut cur = match op {
        Some(mat) => apply_op_1q_copy(&site.data, mat),
        None => site.data.clone(),
    };
    let mut next = vec![ZERO; len];

    for j in 0..deg {
        if j == exclude_slot {
            continue;
        }
        let d_j = site.dims[j];
        let custom = override_msgs
            .iter()
            .find(|&&(slot, _)| slot == j)
            .map(|&(_, m)| m);
        if d_j == 1 && custom.is_none() {
            continue;
        }
        let msg = match custom {
            Some(m) => m,
            None => {
                let leg = site.neighbors[j];
                &msgs[leg.edge][1 - leg.side]
            }
        };
        let outer_bonds: usize = site.dims[..j].iter().product();
        let inner: usize = site.dims[j + 1..].iter().product();
        apply_leg_matrix(&mut next, &cur, 2 * outer_bonds, d_j, inner, msg);
        std::mem::swap(&mut cur, &mut next);
    }

    let cols = len / chi;
    let mut w_perm = vec![ZERO; len];
    let mut t_perm = vec![ZERO; len];
    move_leg_to_outermost(&mut w_perm, &cur, &site.dims, exclude_slot);
    move_leg_to_outermost(&mut t_perm, &site.data, &site.dims, exclude_slot);

    let mut out = vec![ZERO; chi * chi];
    gemm_nh(&mut out, &w_perm, &t_perm, chi, cols, chi);
    out
}

/// Contract a site completely (all legs) with optional 1q operator and messages.
fn site_operator_scalar(
    site: &SiteTensor,
    op: Option<&[[Complex64; 2]; 2]>,
    msgs: &[[Vec<Complex64>; 2]],
    override_msgs: &[(usize, &[Complex64])],
) -> Complex64 {
    let deg = site.neighbors.len();
    let len = site.data.len();
    let mut cur = match op {
        Some(mat) => apply_op_1q_copy(&site.data, mat),
        None => site.data.clone(),
    };
    let mut next = vec![ZERO; len];

    for j in 0..deg {
        let d_j = site.dims[j];
        let custom = override_msgs
            .iter()
            .find(|&&(slot, _)| slot == j)
            .map(|&(_, m)| m);
        if d_j == 1 && custom.is_none() {
            continue;
        }
        let msg = match custom {
            Some(m) => m,
            None => {
                let leg = site.neighbors[j];
                &msgs[leg.edge][1 - leg.side]
            }
        };
        let outer_bonds: usize = site.dims[..j].iter().product();
        let inner: usize = site.dims[j + 1..].iter().product();
        apply_leg_matrix(&mut next, &cur, 2 * outer_bonds, d_j, inner, msg);
        std::mem::swap(&mut cur, &mut next);
    }

    cur.iter()
        .zip(&site.data)
        .fold(ZERO, |acc, (&w, &t)| acc + w * t.conj())
}

/// Discover all unique 4-cycles (2x2 plaquettes) `[v0, v1, v2, v3]` in canonical order
/// where `v0` is minimal, `v1 < v3`, and edges are `(v0,v1)-(v1,v2)-(v2,v3)-(v3,v0)`.
pub(super) fn find_plaquettes(sites: &[SiteTensor], edges: &[BondEdge]) -> Vec<[usize; 4]> {
    let n = sites.len();
    let mut adj: Vec<SmallVec<[usize; 6]>> = vec![SmallVec::new(); n];
    for e in edges {
        let [u, v] = e.endpoints;
        adj[u].push(v);
        adj[v].push(u);
    }
    for nbrs in &mut adj {
        nbrs.sort_unstable();
    }

    let mut plaquettes = Vec::new();
    for a in 0..n {
        let nbrs_a = &adj[a];
        for i in 0..nbrs_a.len() {
            let b = nbrs_a[i];
            if b <= a {
                continue;
            }
            for &c in &nbrs_a[i + 1..] {
                if c <= a {
                    continue;
                }
                for &d in &adj[b] {
                    if d > a && d != c && adj[c].binary_search(&d).is_ok() {
                        plaquettes.push([a, b, d, c]);
                    }
                }
            }
        }
    }
    plaquettes
}

/// Doubled vertex transfer tensor `E[(l, l'), (r, r')]` of shape `(chi_l^2) x (chi_r^2)`
/// for a site inside a 2x2 plaquette, with BP messages contracted on all external legs.
fn build_plaquette_vertex_tensor(
    site: &SiteTensor,
    left_slot: usize,
    right_slot: usize,
    op: Option<&[[Complex64; 2]; 2]>,
    msgs: &[[Vec<Complex64>; 2]],
) -> Vec<Complex64> {
    let deg = site.neighbors.len();
    let len = site.data.len();
    let chi_l = site.dims[left_slot];
    let chi_r = site.dims[right_slot];

    let mut cur = match op {
        Some(mat) => apply_op_1q_copy(&site.data, mat),
        None => site.data.clone(),
    };
    let mut next = vec![ZERO; len];
    for j in 0..deg {
        if j == left_slot || j == right_slot || site.dims[j] == 1 {
            continue;
        }
        let leg = site.neighbors[j];
        let msg = &msgs[leg.edge][1 - leg.side];
        let outer_bonds: usize = site.dims[..j].iter().product();
        let inner: usize = site.dims[j + 1..].iter().product();
        apply_leg_matrix(&mut next, &cur, 2 * outer_bonds, site.dims[j], inner, msg);
        std::mem::swap(&mut cur, &mut next);
    }

    let mut w_perm = vec![ZERO; len];
    let mut t_perm = vec![ZERO; len];
    move_two_legs_to_last(&mut w_perm, &cur, &site.dims, left_slot, right_slot);
    move_two_legs_to_last(&mut t_perm, &site.data, &site.dims, left_slot, right_slot);

    let lr = chi_l * chi_r;
    let ext = len / lr;
    let mut w_lr = vec![ZERO; len];
    let mut t_lr = vec![ZERO; len];
    for e in 0..ext {
        let w_e = &w_perm[e * lr..(e + 1) * lr];
        let t_e = &t_perm[e * lr..(e + 1) * lr];
        for idx in 0..lr {
            w_lr[idx * ext + e] = w_e[idx];
            t_lr[idx * ext + e] = t_e[idx];
        }
    }
    let mut gram = vec![ZERO; lr * lr];
    gemm_nh(&mut gram, &w_lr, &t_lr, lr, ext, lr);

    let rows = chi_l * chi_l;
    let cols = chi_r * chi_r;
    let mut out = vec![ZERO; rows * cols];
    for l in 0..chi_l {
        for lp in 0..chi_l {
            let row = l * chi_l + lp;
            for r in 0..chi_r {
                let g_row = (l * chi_r + r) * lr;
                for rp in 0..chi_r {
                    out[row * cols + r * chi_r + rp] = gram[g_row + lp * chi_r + rp];
                }
            }
        }
    }
    out
}

/// Bilinear form `left^T * mat * right` where `mat` is `rows x cols` row-major.
fn bilinear_form(
    left: &[Complex64],
    mat: &[Complex64],
    right: &[Complex64],
    rows: usize,
    cols: usize,
) -> Complex64 {
    let mut acc = ZERO;
    for r in 0..rows {
        let lv = left[r];
        let row = &mat[r * cols..(r + 1) * cols];
        let mut inner = ZERO;
        for c in 0..cols {
            inner += row[c] * right[c];
        }
        acc += lv * inner;
    }
    acc
}

/// Inner product `sum_i a[i] * b[i]` (bilinear, unconjugated, matching doubled-bond trace).
#[inline]
fn bilinear_dot(a: &[Complex64], b: &[Complex64]) -> Complex64 {
    a.iter().zip(b).fold(ZERO, |acc, (&x, &y)| acc + x * y)
}

/// Trace `Tr(a * b)` where `a` is `rows x cols` and `b` is `cols x rows`, both row-major.
#[inline]
fn trace_ab(a: &[Complex64], b: &[Complex64], rows: usize, cols: usize) -> Complex64 {
    let mut tr = ZERO;
    for r in 0..rows {
        let a_row = &a[r * cols..(r + 1) * cols];
        for (c, &av) in a_row.iter().enumerate() {
            tr += av * b[c * rows + r];
        }
    }
    tr
}

/// Precomputed Steiner tree and identity denominator contractions for one connected
/// component of a multi-qubit Pauli support.
struct ComponentSteiner {
    qubits: SmallVec<[usize; 8]>,
    tree_order: Vec<usize>,
    parent: Vec<Option<(usize, usize)>>,
    children: Vec<SmallVec<[(usize, usize); 4]>>,
    inv_scales: Vec<f64>,
    den_root: Complex64,
}

/// Apply cached 2x2 plaquette 1-loop correction to a single-qubit BP expectation value.
fn apply_cached_plaquette_1q(
    sites: &[SiteTensor],
    plaquette_readout: bool,
    qubit: usize,
    axis: PauliAxis,
    bp_val: f64,
    msgs: &[[Vec<Complex64>; 2]],
    cache: &PlaquetteCache,
) -> f64 {
    if !plaquette_readout
        || cache.cached.is_empty()
        || qubit >= cache.by_qubit.len()
        || cache.by_qubit[qubit].is_empty()
    {
        return bp_val;
    }
    let op = pauli_matrix(axis);
    let mut sum_delta = 0.0f64;
    let mut sum_w = 0.0f64;
    let mut used = false;

    for &p_idx in &cache.by_qubit[qubit] {
        let cp = &cache.cached[p_idx];
        let Some(pos) = cp.cycle.iter().position(|&v| v == qubit) else {
            continue;
        };
        let prev = (pos + 3) % 4;
        let e0_op = build_plaquette_vertex_tensor(
            &sites[qubit],
            cp.left_slots[pos],
            cp.right_slots[pos],
            Some(&op),
            msgs,
        );
        let z_op = trace_ab(&e0_op, &cp.env_3[pos], cp.d_sq[prev], cp.d_sq[pos]);
        let m_prev = &msgs[cp.edge_ids[prev]][cp.fwd_sides[prev]];
        let m_next = &msgs[cp.edge_ids[pos]][1 - cp.fwd_sides[pos]];
        let loc_op = bilinear_form(m_prev, &e0_op, m_next, cp.d_sq[prev], cp.d_sq[pos]);
        let z_bp_op = (loc_op / cp.local_norms[pos]) * cp.z_bp;
        sum_delta += ((z_op - z_bp_op) / cp.z_bp).re;
        sum_w += cp.loop_weight;
        used = true;
    }

    if !used || (1.0 + sum_w).abs() <= 1e-6 {
        return bp_val;
    }
    ((bp_val + sum_delta) / (1.0 + sum_w)).clamp(-1.0, 1.0)
}

impl TensorNetworkBpBackend {
    pub(super) fn site_rdm_1q_converged(&self, qubit: usize) -> [[Complex64; 2]; 2] {
        let mut bp = self.bp.borrow_mut();
        let BpState { msgs, scratch, .. } = &mut *bp;
        site_rdm_1q_with(&self.sites, msgs, qubit, scratch)
    }

    fn find_edge_id(&self, u: usize, v: usize) -> Option<usize> {
        let key = if u < v { (u, v) } else { (v, u) };
        self.edge_map.get(&key).copied()
    }

    fn slot_to_neighbor(&self, u: usize, v: usize) -> Option<(usize, usize, usize)> {
        let edge_id = self.find_edge_id(u, v)?;
        let e = self.edges[edge_id];
        if e.endpoints[0] == u {
            Some((edge_id, e.slots[0], 0))
        } else {
            Some((edge_id, e.slots[1], 1))
        }
    }

    /// Populate `bp.plaquette_cache` for the current `state_epoch` if stale.
    pub(super) fn ensure_plaquette_cache(&self) {
        let mut bp = self.bp.borrow_mut();
        let edge_count = self.edges.len();
        if bp.plaquette_cache.valid
            && bp.plaquette_cache.epoch == self.state_epoch
            && bp.plaquette_cache.topo_edge_count == edge_count
        {
            return;
        }
        if bp.plaquette_cache.topo_edge_count != edge_count {
            bp.plaquette_cache.raw_plaquettes = find_plaquettes(&self.sites, &self.edges);
            bp.plaquette_cache.topo_edge_count = edge_count;
        }
        bp.plaquette_cache.cached.clear();
        bp.plaquette_cache.by_qubit.clear();
        if !self.plaquette_readout || bp.plaquette_cache.raw_plaquettes.is_empty() {
            bp.plaquette_cache.valid = true;
            bp.plaquette_cache.epoch = self.state_epoch;
            return;
        }

        let BpState {
            msgs,
            plaquette_cache,
            ..
        } = &mut *bp;
        plaquette_cache
            .by_qubit
            .resize_with(self.num_qubits, SmallVec::new);

        for &cycle in &plaquette_cache.raw_plaquettes {
            if let Some(cp) = self.build_cached_plaquette(cycle, msgs) {
                let idx = plaquette_cache.cached.len();
                for &v in &cp.cycle {
                    plaquette_cache.by_qubit[v].push(idx);
                }
                plaquette_cache.cached.push(cp);
            }
        }
        plaquette_cache.valid = true;
        plaquette_cache.epoch = self.state_epoch;
    }

    fn build_cached_plaquette(
        &self,
        cycle: [usize; 4],
        msgs: &[[Vec<Complex64>; 2]],
    ) -> Option<CachedPlaquette> {
        let mut edge_ids = [0usize; 4];
        let mut left_slots = [0usize; 4];
        let mut right_slots = [0usize; 4];
        let mut d_sq = [0usize; 4];
        let mut fwd_sides = [0usize; 4];

        for i in 0..4 {
            let a = cycle[i];
            let b = cycle[(i + 1) % 4];
            let (eid, slot_a, side_a) = self.slot_to_neighbor(a, b)?;
            let chi = self.edges[eid].dim;
            if chi > MAX_PLAQUETTE_BOND_DIM {
                return None;
            }
            edge_ids[i] = eid;
            right_slots[i] = slot_a;
            fwd_sides[i] = side_a;
            d_sq[i] = chi * chi;
            let e = self.edges[eid];
            left_slots[(i + 1) % 4] = e.slots[1 - side_a];
        }

        let e_id: [Vec<Complex64>; 4] = std::array::from_fn(|i| {
            build_plaquette_vertex_tensor(
                &self.sites[cycle[i]],
                left_slots[i],
                right_slots[i],
                None,
                msgs,
            )
        });

        // Precompute adjacent pairs `pair_23[pos] = e_id[pos+2] * e_id[pos+3]` and
        // 3-vertex complements `env_3[pos] = e_id[pos+1] * pair_23[pos]`.
        let pair_23: [Vec<Complex64>; 4] = std::array::from_fn(|pos| {
            let i2 = (pos + 2) % 4;
            let i3 = (pos + 3) % 4;
            let m = d_sq[(pos + 1) % 4];
            let k = d_sq[i2];
            let n = d_sq[i3];
            let mut prod = vec![ZERO; m * n];
            gemm_nn(&mut prod, &e_id[i2], &e_id[i3], m, k, n);
            prod
        });
        let env_3: [Vec<Complex64>; 4] = std::array::from_fn(|pos| {
            let i1 = (pos + 1) % 4;
            let m = d_sq[pos];
            let k = d_sq[i1];
            let n = d_sq[(pos + 3) % 4];
            let mut prod = vec![ZERO; m * n];
            gemm_nn(&mut prod, &e_id[i1], &pair_23[pos], m, k, n);
            prod
        });

        let z_exact = trace_ab(&e_id[0], &env_3[0], d_sq[3], d_sq[0]);

        let mut local_norms = [ZERO; 4];
        let mut edge_norms = [ZERO; 4];
        for i in 0..4 {
            let prev_e = edge_ids[(i + 3) % 4];
            let next_e = edge_ids[i];
            let m_prev_to_i = &msgs[prev_e][fwd_sides[(i + 3) % 4]];
            let m_next_to_i = &msgs[next_e][1 - fwd_sides[i]];
            local_norms[i] = bilinear_form(
                m_prev_to_i,
                &e_id[i],
                m_next_to_i,
                d_sq[(i + 3) % 4],
                d_sq[i],
            );
            edge_norms[i] = bilinear_dot(&msgs[next_e][0], &msgs[next_e][1]);
        }

        let mut num_bp = ONE;
        let mut den_bp = ONE;
        for i in 0..4 {
            num_bp *= local_norms[i];
            den_bp *= edge_norms[i];
        }
        if den_bp.norm() <= NORM_CLAMP_MIN || num_bp.norm() <= NORM_CLAMP_MIN {
            return None;
        }
        let z_bp = num_bp / den_bp;
        if z_bp.norm() <= NORM_CLAMP_MIN {
            return None;
        }
        let loop_weight = (z_exact / z_bp).re - 1.0;

        Some(CachedPlaquette {
            cycle,
            edge_ids,
            left_slots,
            right_slots,
            d_sq,
            fwd_sides,
            pair_23,
            env_3,
            local_norms,
            edge_norms,
            z_bp,
            loop_weight,
        })
    }

    /// Maximum `|w_P|` loop weight over all 2x2 plaquettes in the current graph.
    pub(super) fn max_plaquette_loop_weight_inner(&self) -> f64 {
        self.ensure_bp_const();
        let was_enabled = self.plaquette_readout;
        if was_enabled {
            self.ensure_plaquette_cache();
            let bp = self.bp.borrow();
            return bp
                .plaquette_cache
                .cached
                .iter()
                .filter(|cp| cp.z_bp.norm() > NORM_CLAMP_MIN)
                .map(|cp| cp.loop_weight.abs())
                .fold(0.0f64, f64::max);
        }
        let plaquettes = find_plaquettes(&self.sites, &self.edges);
        let bp = self.bp.borrow();
        plaquettes
            .into_iter()
            .filter_map(|cycle| self.build_cached_plaquette(cycle, &bp.msgs))
            .filter(|cp| cp.z_bp.norm() > NORM_CLAMP_MIN)
            .map(|cp| cp.loop_weight.abs())
            .fold(0.0f64, f64::max)
    }

    /// Apply cached 2x2 plaquette 1-loop correction to an adjacent two-qubit BP expectation.
    fn apply_cached_plaquette_2q(
        &self,
        term_u: (usize, PauliAxis),
        term_v: (usize, PauliAxis),
        bp_val: f64,
        msgs: &[[Vec<Complex64>; 2]],
        cache: &PlaquetteCache,
    ) -> f64 {
        let (u, axis_u) = term_u;
        let (v, axis_v) = term_v;
        if !self.plaquette_readout
            || cache.cached.is_empty()
            || u >= cache.by_qubit.len()
            || cache.by_qubit[u].is_empty()
        {
            return bp_val;
        }
        let op_u = pauli_matrix(axis_u);
        let op_v = pauli_matrix(axis_v);
        let mut sum_delta = 0.0f64;
        let mut sum_w = 0.0f64;
        let mut used = false;

        for &p_idx in &cache.by_qubit[u] {
            let cp = &cache.cached[p_idx];
            let Some(pos_u) = cp.cycle.iter().position(|&x| x == u) else {
                continue;
            };
            // Orient the pair along the canonical forward cycle edge `(pos0, (pos0+1)%4)`
            // using commutativity `<P_u P_v> = <P_v P_u>`.
            let (pos0, o0, o1) = if cp.cycle[(pos_u + 1) % 4] == v {
                (pos_u, &op_u, &op_v)
            } else if cp.cycle[(pos_u + 3) % 4] == v {
                ((pos_u + 3) % 4, &op_v, &op_u)
            } else {
                continue;
            };
            let pos1 = (pos0 + 1) % 4;
            let pos2 = (pos0 + 2) % 4;
            let pos3 = (pos0 + 3) % 4;

            let e0_op = build_plaquette_vertex_tensor(
                &self.sites[cp.cycle[pos0]],
                cp.left_slots[pos0],
                cp.right_slots[pos0],
                Some(o0),
                msgs,
            );
            let e1_op = build_plaquette_vertex_tensor(
                &self.sites[cp.cycle[pos1]],
                cp.left_slots[pos1],
                cp.right_slots[pos1],
                Some(o1),
                msgs,
            );

            let mut e01_op = vec![ZERO; cp.d_sq[pos3] * cp.d_sq[pos1]];
            gemm_nn(
                &mut e01_op,
                &e0_op,
                &e1_op,
                cp.d_sq[pos3],
                cp.d_sq[pos0],
                cp.d_sq[pos1],
            );
            let z_op = trace_ab(&e01_op, &cp.pair_23[pos0], cp.d_sq[pos3], cp.d_sq[pos1]);

            let m_3_to_0 = &msgs[cp.edge_ids[pos3]][cp.fwd_sides[pos3]];
            let m_2_to_1 = &msgs[cp.edge_ids[pos1]][1 - cp.fwd_sides[pos1]];
            let pair_val = bilinear_form(m_3_to_0, &e01_op, m_2_to_1, cp.d_sq[pos3], cp.d_sq[pos1]);
            let z_2bp_op = pair_val * cp.local_norms[pos2] * cp.local_norms[pos3]
                / (cp.edge_norms[pos1] * cp.edge_norms[pos2] * cp.edge_norms[pos3]);
            sum_delta += ((z_op - z_2bp_op) / cp.z_bp).re;
            sum_w += cp.loop_weight;
            used = true;
        }

        if !used || (1.0 + sum_w).abs() <= 1e-6 {
            return bp_val;
        }
        ((bp_val + sum_delta) / (1.0 + sum_w)).clamp(-1.0, 1.0)
    }

    /// Single-qubit RDM with cached 2x2 plaquette correction applied when active.
    pub(super) fn reduced_density_matrix_1q_cached(&self, qubit: usize) -> [[Complex64; 2]; 2] {
        self.ensure_bp_const();
        let rho = self.site_rdm_1q_converged(qubit);
        if !self.plaquette_readout || self.sites[qubit].neighbors.len() < 2 {
            return rho;
        }
        self.ensure_plaquette_cache();
        let bp = self.bp.borrow();
        if bp.plaquette_cache.cached.is_empty()
            || qubit >= bp.plaquette_cache.by_qubit.len()
            || bp.plaquette_cache.by_qubit[qubit].is_empty()
        {
            return rho;
        }
        let ex = apply_cached_plaquette_1q(
            &self.sites,
            self.plaquette_readout,
            qubit,
            PauliAxis::X,
            rdm_1q_pauli(&rho, PauliAxis::X),
            &bp.msgs,
            &bp.plaquette_cache,
        );
        let ey = apply_cached_plaquette_1q(
            &self.sites,
            self.plaquette_readout,
            qubit,
            PauliAxis::Y,
            rdm_1q_pauli(&rho, PauliAxis::Y),
            &bp.msgs,
            &bp.plaquette_cache,
        );
        let ez = apply_cached_plaquette_1q(
            &self.sites,
            self.plaquette_readout,
            qubit,
            PauliAxis::Z,
            rdm_1q_pauli(&rho, PauliAxis::Z),
            &bp.msgs,
            &bp.plaquette_cache,
        );
        let p0 = ((1.0 + ez) * 0.5).clamp(0.0, 1.0);
        let p1 = (1.0 - p0).clamp(0.0, 1.0);
        let off = Complex64::new(ex * 0.5, -ey * 0.5);
        [
            [Complex64::new(p0, 0.0), off],
            [off.conj(), Complex64::new(p1, 0.0)],
        ]
    }

    /// Deduplicated and support-grouped batch Pauli expectation evaluator.
    ///
    /// Canonicalizes and deduplicates identical Pauli strings, groups 1q queries per qubit
    /// (sharing one `site_rdm_1q`), groups adjacent 2q queries per edge (caching identity and
    /// per-axis bond messages), and groups multi-qubit queries by support (sharing BFS
    /// Steiner trees and identity denominator contractions).
    pub(super) fn pauli_expectations_batched(&self, observables: &[Vec<PauliTerm>]) -> Vec<f64> {
        if observables.is_empty() {
            return Vec::new();
        }
        if self.num_qubits == 0 {
            return vec![1.0; observables.len()];
        }

        // Canonicalize (sort by qubit) and deduplicate identical Pauli strings.
        let mut unique_obs: Vec<SmallVec<[PauliTerm; 8]>> = Vec::new();
        let mut canon_map: FxHashMap<SmallVec<[PauliTerm; 8]>, usize> = FxHashMap::default();
        let mut out_map: Vec<usize> = Vec::with_capacity(observables.len());

        for obs in observables {
            let mut key: SmallVec<[PauliTerm; 8]> = obs.iter().copied().collect();
            if key.len() >= 2 {
                key.sort_unstable_by_key(|t| t.qubit);
            }
            if let Some(&idx) = canon_map.get(&key) {
                out_map.push(idx);
            } else {
                let idx = unique_obs.len();
                canon_map.insert(key.clone(), idx);
                unique_obs.push(key);
                out_map.push(idx);
            }
        }

        self.ensure_bp_const();
        self.ensure_plaquette_cache();
        let bp = self.bp.borrow();
        let msgs = bp.msgs.as_slice();
        let cache = &bp.plaquette_cache;

        type SingleAxisGroup = SmallVec<[(usize, PauliAxis); 3]>;
        let mut unique_vals = vec![0.0f64; unique_obs.len()];
        let mut single_by_qubit: FxHashMap<usize, SingleAxisGroup> = FxHashMap::default();
        let mut adj_by_edge: FxHashMap<usize, Vec<(usize, PauliAxis, PauliAxis)>> =
            FxHashMap::default();
        let mut multi_by_support: FxHashMap<SmallVec<[usize; 8]>, Vec<usize>> =
            FxHashMap::default();

        for (u_idx, terms) in unique_obs.iter().enumerate() {
            match terms.as_slice() {
                [] => {
                    unique_vals[u_idx] = 1.0;
                }
                [t] => {
                    single_by_qubit
                        .entry(t.qubit)
                        .or_default()
                        .push((u_idx, t.axis));
                }
                [t0, t1] if self.find_edge_id(t0.qubit, t1.qubit).is_some() => {
                    let eid = self.find_edge_id(t0.qubit, t1.qubit).unwrap();
                    let [eu, _] = self.edges[eid].endpoints;
                    let (ax_u, ax_v) = if t0.qubit == eu {
                        (t0.axis, t1.axis)
                    } else {
                        (t1.axis, t0.axis)
                    };
                    adj_by_edge
                        .entry(eid)
                        .or_default()
                        .push((u_idx, ax_u, ax_v));
                }
                _ => {
                    let support: SmallVec<[usize; 8]> = terms.iter().map(|t| t.qubit).collect();
                    multi_by_support.entry(support).or_default().push(u_idx);
                }
            }
        }

        // 1. Evaluate all single-qubit groups (computing each qubit's 2x2 RDM once).
        if !single_by_qubit.is_empty() {
            let mut groups: Vec<(usize, SingleAxisGroup)> = single_by_qubit.into_iter().collect();
            groups.sort_unstable_by_key(|(q, _)| *q);

            let sites_ref = self.sites.as_slice();
            let plaquette_enabled = self.plaquette_readout;
            let eval_1q_group =
                |q: usize, items: &[(usize, PauliAxis)], scratch: &mut BpScratch| {
                    let rho = site_rdm_1q_with(sites_ref, msgs, q, scratch);
                    let mut res: SmallVec<[(usize, f64); 3]> = SmallVec::with_capacity(items.len());
                    for &(u_idx, axis) in items {
                        let bp_val = rdm_1q_pauli(&rho, axis);
                        let val = apply_cached_plaquette_1q(
                            sites_ref,
                            plaquette_enabled,
                            q,
                            axis,
                            bp_val,
                            msgs,
                            cache,
                        );
                        res.push((u_idx, val));
                    }
                    res
                };

            let ran_par = {
                #[cfg(feature = "parallel")]
                {
                    if groups.len() >= MIN_PAR_READOUT_QUBITS && !crate::backend::serial_kernels() {
                        let results: Vec<SmallVec<[(usize, f64); 3]>> = groups
                            .par_iter()
                            .map_init(BpScratch::default, |scratch, (q, items)| {
                                crate::backend::with_serial_kernels(|| {
                                    eval_1q_group(*q, items, scratch)
                                })
                            })
                            .collect();
                        for res in results {
                            for (u_idx, val) in res {
                                unique_vals[u_idx] = val;
                            }
                        }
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
                let mut scratch = BpScratch::default();
                for (q, items) in &groups {
                    for (u_idx, val) in eval_1q_group(*q, items, &mut scratch) {
                        unique_vals[u_idx] = val;
                    }
                }
            }
        }

        // 2. Evaluate all adjacent 2-qubit groups (caching identity and per-axis messages).
        for (eid, items) in adj_by_edge {
            let edge = self.edges[eid];
            let [u, v] = edge.endpoints;
            let [slot_u, slot_v] = edge.slots;
            let eu_id = site_operator_message(&self.sites[u], None, slot_u, msgs, &[]);
            let ev_id = site_operator_message(&self.sites[v], None, slot_v, msgs, &[]);
            let den = bilinear_dot(&eu_id, &ev_id);

            let mut eu_ops: [Option<Vec<Complex64>>; 3] = [None, None, None];
            let mut ev_ops: [Option<Vec<Complex64>>; 3] = [None, None, None];

            for (u_idx, ax_u, ax_v) in items {
                let bp_val = if den.norm() > NORM_CLAMP_MIN {
                    let iu = axis_index(ax_u);
                    let iv = axis_index(ax_v);
                    let mu = eu_ops[iu].get_or_insert_with(|| {
                        let op = pauli_matrix(ax_u);
                        site_operator_message(&self.sites[u], Some(&op), slot_u, msgs, &[])
                    });
                    let mv = ev_ops[iv].get_or_insert_with(|| {
                        let op = pauli_matrix(ax_v);
                        site_operator_message(&self.sites[v], Some(&op), slot_v, msgs, &[])
                    });
                    (bilinear_dot(mu, mv) / den).re.clamp(-1.0, 1.0)
                } else {
                    0.0
                };
                unique_vals[u_idx] =
                    self.apply_cached_plaquette_2q((u, ax_u), (v, ax_v), bp_val, msgs, cache);
            }
        }

        // 3. Evaluate general multi-qubit groups sharing each unique support.
        if !multi_by_support.is_empty() {
            let mut scratch_1q = BpScratch::default();
            let mut rdm_cache_1q: FxHashMap<usize, [[Complex64; 2]; 2]> = FxHashMap::default();
            for (support, group_indices) in multi_by_support {
                let comps = self.build_support_steiner_components(&support, msgs);
                for u_idx in group_indices {
                    let terms = &unique_obs[u_idx];
                    let mut prod = 1.0f64;
                    for comp in &comps {
                        if comp.qubits.len() == 1 {
                            let q = comp.qubits[0];
                            let axis = terms
                                .iter()
                                .find(|t| t.qubit == q)
                                .expect("support qubit present")
                                .axis;
                            let rho = *rdm_cache_1q.entry(q).or_insert_with(|| {
                                site_rdm_1q_with(&self.sites, msgs, q, &mut scratch_1q)
                            });
                            let bp_val = rdm_1q_pauli(&rho, axis);
                            prod *= apply_cached_plaquette_1q(
                                &self.sites,
                                self.plaquette_readout,
                                q,
                                axis,
                                bp_val,
                                msgs,
                                cache,
                            );
                        } else if comp.qubits.len() == 2
                            && let Some(eid) = self.find_edge_id(comp.qubits[0], comp.qubits[1])
                        {
                            let edge = self.edges[eid];
                            let [eu, ev] = edge.endpoints;
                            let [su, sv] = edge.slots;
                            let ax_u = terms.iter().find(|t| t.qubit == eu).unwrap().axis;
                            let ax_v = terms.iter().find(|t| t.qubit == ev).unwrap().axis;
                            let op_u = pauli_matrix(ax_u);
                            let op_v = pauli_matrix(ax_v);
                            let eu_op =
                                site_operator_message(&self.sites[eu], Some(&op_u), su, msgs, &[]);
                            let ev_op =
                                site_operator_message(&self.sites[ev], Some(&op_v), sv, msgs, &[]);
                            let eu_id = site_operator_message(&self.sites[eu], None, su, msgs, &[]);
                            let ev_id = site_operator_message(&self.sites[ev], None, sv, msgs, &[]);
                            let den = bilinear_dot(&eu_id, &ev_id);
                            let bp_val = if den.norm() > NORM_CLAMP_MIN {
                                (bilinear_dot(&eu_op, &ev_op) / den).re.clamp(-1.0, 1.0)
                            } else {
                                0.0
                            };
                            prod *= self.apply_cached_plaquette_2q(
                                (eu, ax_u),
                                (ev, ax_v),
                                bp_val,
                                msgs,
                                cache,
                            );
                        } else {
                            prod *= self.eval_steiner_component(comp, terms, msgs);
                        }
                    }
                    unique_vals[u_idx] = prod;
                }
            }
        }

        out_map.into_iter().map(|idx| unique_vals[idx]).collect()
    }

    /// Partition `support` into connected components of the interaction graph and precompute
    /// each non-trivial component's BFS Steiner tree and identity denominator contraction.
    fn build_support_steiner_components(
        &self,
        support: &[usize],
        msgs: &[[Vec<Complex64>; 2]],
    ) -> Vec<ComponentSteiner> {
        let n = self.num_qubits;
        let mut remaining: SmallVec<[usize; 8]> = support.iter().copied().collect();
        let mut comps = Vec::new();

        while let Some(root) = remaining.pop() {
            let mut visited = vec![false; n];
            let mut parent: Vec<Option<(usize, usize)>> = vec![None; n];
            let mut queue = VecDeque::new();
            visited[root] = true;
            queue.push_back(root);
            while let Some(u) = queue.pop_front() {
                for leg in &self.sites[u].neighbors {
                    let v = self.edges[leg.edge].endpoints[1 - leg.side];
                    if !visited[v] {
                        visited[v] = true;
                        let slot_in_v = self.edges[leg.edge].slots[1 - leg.side];
                        parent[v] = Some((u, slot_in_v));
                        queue.push_back(v);
                    }
                }
            }

            let mut comp_qubits: SmallVec<[usize; 8]> = SmallVec::new();
            comp_qubits.push(root);
            let mut next_remaining: SmallVec<[usize; 8]> = SmallVec::new();
            for q in remaining {
                if visited[q] {
                    comp_qubits.push(q);
                } else {
                    next_remaining.push(q);
                }
            }
            remaining = next_remaining;

            if comp_qubits.len() == 1
                || (comp_qubits.len() == 2
                    && self.find_edge_id(comp_qubits[0], comp_qubits[1]).is_some())
            {
                comps.push(ComponentSteiner {
                    qubits: comp_qubits,
                    tree_order: Vec::new(),
                    parent: Vec::new(),
                    children: Vec::new(),
                    inv_scales: Vec::new(),
                    den_root: ONE,
                });
                continue;
            }

            let mut in_tree = vec![false; n];
            in_tree[root] = true;
            for &q in &comp_qubits {
                let mut cur = q;
                while !in_tree[cur] {
                    in_tree[cur] = true;
                    cur = parent[cur].expect("reachable vertex has BFS parent").0;
                }
            }

            let mut tree_order = Vec::new();
            let mut children: Vec<SmallVec<[(usize, usize); 4]>> = vec![SmallVec::new(); n];
            let mut q2 = VecDeque::new();
            q2.push_back(root);
            let mut seen2 = vec![false; n];
            seen2[root] = true;
            while let Some(u) = q2.pop_front() {
                tree_order.push(u);
                for (slot, leg) in self.sites[u].neighbors.iter().enumerate() {
                    let v = self.edges[leg.edge].endpoints[1 - leg.side];
                    if in_tree[v] && !seen2[v] && parent[v].is_some_and(|(p, _)| p == u) {
                        seen2[v] = true;
                        children[u].push((slot, v));
                        q2.push_back(v);
                    }
                }
            }

            // Precompute identity denominator contraction and per-vertex rescaling factors once.
            let mut den_msgs: Vec<Vec<Complex64>> = vec![Vec::new(); n];
            let mut inv_scales = vec![1.0f64; n];
            let mut den_root = ZERO;
            for &u in tree_order.iter().rev() {
                if let Some((_, p_slot)) = parent[u] {
                    let mut d_m = {
                        let den_overrides: SmallVec<[(usize, &[Complex64]); 4]> = children[u]
                            .iter()
                            .map(|&(slot, c)| (slot, den_msgs[c].as_slice()))
                            .collect();
                        site_operator_message(&self.sites[u], None, p_slot, msgs, &den_overrides)
                    };
                    let scale = d_m.iter().map(Complex64::norm_sqr).sum::<f64>().sqrt();
                    if scale > NORM_CLAMP_MIN && scale.is_finite() {
                        let inv = 1.0 / scale;
                        inv_scales[u] = inv;
                        for x in &mut d_m {
                            *x *= inv;
                        }
                    }
                    den_msgs[u] = d_m;
                } else {
                    let den_overrides: SmallVec<[(usize, &[Complex64]); 4]> = children[u]
                        .iter()
                        .map(|&(slot, c)| (slot, den_msgs[c].as_slice()))
                        .collect();
                    den_root = site_operator_scalar(&self.sites[u], None, msgs, &den_overrides);
                }
            }

            comps.push(ComponentSteiner {
                qubits: comp_qubits,
                tree_order,
                parent,
                children,
                inv_scales,
                den_root,
            });
        }
        comps
    }

    /// Evaluate the numerator contraction on a precomputed Steiner component using its
    /// cached rescaling factors and denominator scalar.
    fn eval_steiner_component(
        &self,
        comp: &ComponentSteiner,
        terms: &[PauliTerm],
        msgs: &[[Vec<Complex64>; 2]],
    ) -> f64 {
        if comp.den_root.norm() <= NORM_CLAMP_MIN {
            return 0.0;
        }
        let n = self.num_qubits;
        let mut num_msgs: Vec<Vec<Complex64>> = vec![Vec::new(); n];
        let mut num_root = ZERO;

        for &u in comp.tree_order.iter().rev() {
            let op_mat = terms
                .iter()
                .find(|t| t.qubit == u)
                .map(|t| pauli_matrix(t.axis));
            if let Some((_, p_slot)) = comp.parent[u] {
                let mut n_m = {
                    let num_overrides: SmallVec<[(usize, &[Complex64]); 4]> = comp.children[u]
                        .iter()
                        .map(|&(slot, c)| (slot, num_msgs[c].as_slice()))
                        .collect();
                    site_operator_message(
                        &self.sites[u],
                        op_mat.as_ref(),
                        p_slot,
                        msgs,
                        &num_overrides,
                    )
                };
                let inv = comp.inv_scales[u];
                if inv != 1.0 {
                    for x in &mut n_m {
                        *x *= inv;
                    }
                }
                num_msgs[u] = n_m;
            } else {
                let num_overrides: SmallVec<[(usize, &[Complex64]); 4]> = comp.children[u]
                    .iter()
                    .map(|&(slot, c)| (slot, num_msgs[c].as_slice()))
                    .collect();
                num_root =
                    site_operator_scalar(&self.sites[u], op_mat.as_ref(), msgs, &num_overrides);
            }
        }

        (num_root / comp.den_root).re.clamp(-1.0, 1.0)
    }

    /// Reconstruct a `k`-qubit reduced density matrix from its `4^k` Pauli expectations in
    /// one grouped batch and `O(8^k)` sparse Pauli accumulation.
    pub(super) fn rdm_from_paulis(&self, subsystem: &[usize]) -> Vec<Complex64> {
        let k = subsystem.len();
        let dim = 1usize << k;
        let scale = 1.0 / dim as f64;
        let total = 1usize << (2 * k);

        let mut observables: Vec<Vec<PauliTerm>> = Vec::with_capacity(total - 1);
        for code in 1..total {
            let mut terms = Vec::with_capacity(k);
            for (j, &q) in subsystem.iter().enumerate() {
                match (code >> (2 * j)) & 3 {
                    1 => terms.push(PauliTerm::x(q)),
                    2 => terms.push(PauliTerm::y(q)),
                    3 => terms.push(PauliTerm::z(q)),
                    _ => {}
                }
            }
            observables.push(terms);
        }

        let expectations = self.pauli_expectations_batched(&observables);

        let mut rho = vec![ZERO; dim * dim];
        // Identity term (`code == 0`, `<I> = 1.0`).
        for r in 0..dim {
            rho[r * dim + r] = Complex64::new(scale, 0.0);
        }

        let neg_i = Complex64::new(0.0, -1.0);
        let pos_i = Complex64::new(0.0, 1.0);
        for (idx, &exp_val) in expectations.iter().enumerate() {
            let coeff = exp_val * scale;
            if coeff.abs() <= 1e-18 {
                continue;
            }
            let code = idx + 1;
            let mut x_mask = 0usize;
            let mut z_mask = 0usize;
            let mut y_count = 0u32;
            for j in 0..k {
                match (code >> (2 * j)) & 3 {
                    1 => x_mask |= 1usize << j,
                    2 => {
                        x_mask |= 1usize << j;
                        z_mask |= 1usize << j;
                        y_count += 1;
                    }
                    3 => z_mask |= 1usize << j,
                    _ => {}
                }
            }
            // Y = (-i) * Z * X, so <r| P |r ^ x_mask> = (-i)^{y_count} * (-1)^{popcount(r & z_mask)}.
            let phase = match y_count & 3 {
                0 => ONE,
                1 => neg_i,
                2 => -ONE,
                _ => pos_i,
            };
            let pos_val = phase * coeff;
            let neg_val = -pos_val;
            for r in 0..dim {
                let c = r ^ x_mask;
                let entry = if (r & z_mask).count_ones() & 1 == 1 {
                    neg_val
                } else {
                    pos_val
                };
                rho[r * dim + c] += entry;
            }
        }

        crate::backend::reduced_density::normalize_trace(&mut rho, dim);
        rho
    }

    /// Contract the graph tensor network into a normalized `2^n` statevector (qubit 0 LSB)
    /// for small registers (`n <= MAX_DENSE_CONTRACTION_QUBITS`).
    pub(super) fn contract_dense_statevector(&self) -> Result<Vec<Complex64>> {
        let n = self.num_qubits;
        if n > MAX_DENSE_CONTRACTION_QUBITS {
            return Err(PrismError::BackendUnsupported {
                backend: "tn_bp".into(),
                operation: format!(
                    "dense statevector contraction for {n} qubits (supported up to {MAX_DENSE_CONTRACTION_QUBITS} qubits)"
                ),
            });
        }
        let dim =
            crate::backend::dense_statevector_len("tn_bp", "statevector export", n, &self.limits)?;
        self.contract_dense_statevector_with_dim(dim)
    }

    pub(super) fn contract_dense_statevector_with_dim(&self, dim: usize) -> Result<Vec<Complex64>> {
        let n = self.num_qubits;
        if n > MAX_DENSE_CONTRACTION_QUBITS {
            return Err(PrismError::BackendUnsupported {
                backend: "tn_bp".into(),
                operation: format!(
                    "dense statevector contraction for {n} qubits (supported up to {MAX_DENSE_CONTRACTION_QUBITS} qubits)"
                ),
            });
        }
        if n == 0 {
            return Ok(vec![ONE]);
        }
        let all: SmallVec<[usize; 16]> = (0..n).collect();
        let mut state = contract_dense_subset(&self.sites, &self.edges, &all);
        debug_assert_eq!(state.len(), dim);
        let norm_sq: f64 = state.iter().map(Complex64::norm_sqr).sum();
        if norm_sq > NORM_CLAMP_MIN && norm_sq.is_finite() {
            let inv = 1.0 / norm_sq.sqrt();
            for a in &mut state {
                *a *= inv;
            }
        }
        Ok(state)
    }

    /// Native BP conditional Born sampling in BFS order: exact on trees and polynomial
    /// `O(N * deg * chi^deg)` per shot on sparse graphs of arbitrary width.
    pub(super) fn sample_basis_states_bp(
        &self,
        num_shots: usize,
        seed: u64,
    ) -> Result<BasisSamples> {
        self.ensure_bp_const();
        let n = self.num_qubits;
        let mut samples = BasisSamples::new(num_shots, n);
        if n == 0 || num_shots == 0 {
            return Ok(samples);
        }

        let mut bfs_order = Vec::with_capacity(n);
        let mut visited = vec![false; n];
        let mut queue = VecDeque::new();
        for start in 0..n {
            if visited[start] {
                continue;
            }
            visited[start] = true;
            queue.push_back(start);
            while let Some(u) = queue.pop_front() {
                bfs_order.push(u);
                for leg in &self.sites[u].neighbors {
                    let v = self.edges[leg.edge].endpoints[1 - leg.side];
                    if !visited[v] {
                        visited[v] = true;
                        queue.push_back(v);
                    }
                }
            }
        }

        let base_msgs = self.bp.borrow().msgs.clone();
        let sites_ref = self.sites.as_slice();
        let edges_ref = self.edges.as_slice();
        let acyclic = is_acyclic(sites_ref, edges_ref);
        let bp_tol = self.bp_tolerance;
        let bp_max_iters = self.bp_max_iters;
        let words_per_shot = samples.words_per_shot();

        let sample_one_shot = |shot: usize, shot_words: &mut [u64]| {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            rng.set_stream(shot as u64 + 2);
            let mut shot_sites = sites_ref.to_vec();
            let mut shot_bp = BpState {
                msgs: base_msgs.clone(),
                dirty: false,
                residual: 0.0,
                iterations: 0,
                scratch: BpScratch::default(),
                color_edge_count: 0,
                color_classes: Vec::new(),
                plaquette_cache: PlaquetteCache::default(),
            };
            let mut scratch = BpScratch::default();
            let mut cand = Vec::new();
            let mut stale = if acyclic {
                vec![[false; 2]; edges_ref.len()]
            } else {
                Vec::new()
            };
            let mut mark_stack: Vec<(usize, usize)> = Vec::new();
            let mut refresh_stack: Vec<(usize, usize, bool)> = Vec::new();

            for (step, &q) in bfs_order.iter().enumerate() {
                if acyclic {
                    for leg in &shot_sites[q].neighbors {
                        let in_edge = leg.edge;
                        let in_side = 1 - leg.side;
                        if !stale[in_edge][in_side] {
                            continue;
                        }
                        refresh_stack.push((in_edge, in_side, false));
                        while let Some((e, side, ready)) = refresh_stack.pop() {
                            if !stale[e][side] {
                                continue;
                            }
                            let u = edges_ref[e].endpoints[side];
                            let target_slot = edges_ref[e].slots[side];
                            if ready {
                                let chi = shot_sites[u].dims[target_slot];
                                cand.resize(chi * chi, ZERO);
                                compute_outgoing_message(
                                    &shot_sites[u],
                                    target_slot,
                                    &shot_bp.msgs,
                                    &mut scratch,
                                    &mut cand[..chi * chi],
                                );
                                shot_bp.msgs[e][side].copy_from_slice(&cand[..chi * chi]);
                                stale[e][side] = false;
                            } else {
                                refresh_stack.push((e, side, true));
                                for (j, in_leg) in shot_sites[u].neighbors.iter().enumerate() {
                                    if j == target_slot {
                                        continue;
                                    }
                                    let pe = in_leg.edge;
                                    let ps = 1 - in_leg.side;
                                    if stale[pe][ps] {
                                        refresh_stack.push((pe, ps, false));
                                    }
                                }
                            }
                        }
                    }
                }

                let rho = site_rdm_1q_with(&shot_sites, &shot_bp.msgs, q, &mut scratch);
                let p1 = rho[1][1].re.clamp(0.0, 1.0);
                let outcome = rng.random::<f64>() < p1;
                if outcome {
                    shot_words[q / 64] |= 1u64 << (q % 64);
                }

                if step + 1 == n {
                    break;
                }

                let inv_norm = measurement_inv_norm(outcome, p1);
                let bond_prod = shot_sites[q].bond_prod();
                let (s0, s1) = shot_sites[q].data.split_at_mut(bond_prod);
                if outcome {
                    s0.fill(ZERO);
                    for a in s1.iter_mut() {
                        *a *= inv_norm;
                    }
                } else {
                    s1.fill(ZERO);
                    for a in s0.iter_mut() {
                        *a *= inv_norm;
                    }
                }

                if acyclic {
                    for leg in &shot_sites[q].neighbors {
                        if !stale[leg.edge][leg.side] {
                            stale[leg.edge][leg.side] = true;
                            mark_stack.push((leg.edge, leg.side));
                        }
                    }
                    while let Some((e_in, side_in)) = mark_stack.pop() {
                        let v = edges_ref[e_in].endpoints[1 - side_in];
                        for out_leg in &shot_sites[v].neighbors {
                            if out_leg.edge == e_in {
                                continue;
                            }
                            if !stale[out_leg.edge][out_leg.side] {
                                stale[out_leg.edge][out_leg.side] = true;
                                mark_stack.push((out_leg.edge, out_leg.side));
                            }
                        }
                    }
                } else {
                    for (slot, leg) in shot_sites[q].neighbors.iter().enumerate() {
                        let chi = shot_sites[q].dims[slot];
                        cand.resize(chi * chi, ZERO);
                        compute_outgoing_message(
                            &shot_sites[q],
                            slot,
                            &shot_bp.msgs,
                            &mut scratch,
                            &mut cand[..chi * chi],
                        );
                        shot_bp.msgs[leg.edge][leg.side].copy_from_slice(&cand[..chi * chi]);
                    }
                    run_bp_pass(
                        &shot_sites,
                        edges_ref,
                        &mut shot_bp,
                        bp_tol,
                        bp_max_iters,
                        &mut scratch,
                    );
                }
            }
        };

        #[cfg(feature = "parallel")]
        if num_shots >= MIN_SHOTS_FOR_PAR {
            samples
                .words_mut()
                .par_chunks_mut(words_per_shot)
                .enumerate()
                .for_each(|(shot, shot_words)| sample_one_shot(shot, shot_words));
            return Ok(samples);
        }

        for shot in 0..num_shots {
            let start = shot * words_per_shot;
            sample_one_shot(
                shot,
                &mut samples.words_mut()[start..start + words_per_shot],
            );
        }
        Ok(samples)
    }
}

/// Contract a disconnected subset `subset` of sites (all bonds leaving `subset` must have
/// `dim == 1`) into a `2^{subset.len()}` unnormalized statevector indexed with `subset[0]`
/// as bit 0.
pub(super) fn contract_dense_subset(
    sites: &[SiteTensor],
    _edges: &[BondEdge],
    subset: &[usize],
) -> Vec<Complex64> {
    let m = subset.len();
    let dim = 1usize << m;
    if m == 0 {
        return vec![ONE];
    }

    struct DenseTensor {
        legs: Vec<usize>,
        dims: Vec<usize>,
        data: Vec<Complex64>,
    }

    let mut pool: Vec<DenseTensor> = Vec::with_capacity(m);
    for (local_pos, &q) in subset.iter().enumerate() {
        let site = &sites[q];
        let mut legs = Vec::with_capacity(1 + site.neighbors.len());
        let mut dims = Vec::with_capacity(1 + site.neighbors.len());
        legs.push(local_pos);
        dims.push(2);
        for (slot, leg) in site.neighbors.iter().enumerate() {
            let d = site.dims[slot];
            if d > 1 {
                legs.push(m + leg.edge);
                dims.push(d);
            }
        }
        pool.push(DenseTensor {
            legs,
            dims,
            data: site.data.clone(),
        });
    }

    while pool.len() > 1 {
        let mut best_pair = (0usize, 1usize);
        let mut best_cost = usize::MAX;
        let mut best_shared = false;

        for i in 0..pool.len() {
            for j in (i + 1)..pool.len() {
                let mut shared = false;
                let mut out_size = 1usize;
                for (&la, &da) in pool[i].legs.iter().zip(&pool[i].dims) {
                    if pool[j].legs.contains(&la) {
                        shared = true;
                    } else {
                        out_size = out_size.saturating_mul(da);
                    }
                }
                for (&lb, &db) in pool[j].legs.iter().zip(&pool[j].dims) {
                    if !pool[i].legs.contains(&lb) {
                        out_size = out_size.saturating_mul(db);
                    }
                }
                if (shared && !best_shared) || (shared == best_shared && out_size < best_cost) {
                    best_shared = shared;
                    best_cost = out_size;
                    best_pair = (i, j);
                }
            }
        }

        let (i, j) = best_pair;
        let b = pool.remove(j);
        let a = pool.remove(i);
        let contracted = contract_pair(&a.legs, &a.dims, &a.data, &b.legs, &b.dims, &b.data);
        pool.push(DenseTensor {
            legs: contracted.0,
            dims: contracted.1,
            data: contracted.2,
        });
    }

    let final_t = pool.pop().expect("at least one tensor");
    debug_assert_eq!(final_t.legs.len(), m);
    debug_assert_eq!(final_t.data.len(), dim);

    let mut state = vec![ZERO; dim];
    let mut strides = vec![1usize; m];
    for i in (0..m.saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * final_t.dims[i + 1];
    }
    let mut qubit_stride = vec![0usize; m];
    for (pos, &local_q) in final_t.legs.iter().enumerate() {
        qubit_stride[local_q] = strides[pos];
    }
    for (basis, dst) in state.iter_mut().enumerate() {
        let mut src_idx = 0usize;
        for (local_q, &stride) in qubit_stride.iter().enumerate() {
            if (basis >> local_q) & 1 == 1 {
                src_idx += stride;
            }
        }
        *dst = final_t.data[src_idx];
    }
    state
}

/// Contract two small tensors over all shared leg IDs.
fn contract_pair(
    legs_a: &[usize],
    dims_a: &[usize],
    data_a: &[Complex64],
    legs_b: &[usize],
    dims_b: &[usize],
    data_b: &[Complex64],
) -> (Vec<usize>, Vec<usize>, Vec<Complex64>) {
    let mut shared_a = Vec::new();
    let mut shared_b = Vec::new();
    let mut free_a = Vec::new();
    let mut free_b = Vec::new();

    for (ia, &la) in legs_a.iter().enumerate() {
        if let Some(ib) = legs_b.iter().position(|&lb| lb == la) {
            shared_a.push(ia);
            shared_b.push(ib);
        } else {
            free_a.push(ia);
        }
    }
    for (ib, &lb) in legs_b.iter().enumerate() {
        if !legs_a.contains(&lb) {
            free_b.push(ib);
        }
    }

    let k: usize = shared_a.iter().map(|&i| dims_a[i]).product();
    let m: usize = free_a.iter().map(|&i| dims_a[i]).product();
    let n: usize = free_b.iter().map(|&i| dims_b[i]).product();

    let mut perm_a = Vec::with_capacity(legs_a.len());
    perm_a.extend_from_slice(&free_a);
    perm_a.extend_from_slice(&shared_a);
    let mat_a = permute_tensor(data_a, dims_a, &perm_a);

    let mut perm_b = Vec::with_capacity(legs_b.len());
    perm_b.extend_from_slice(&shared_b);
    perm_b.extend_from_slice(&free_b);
    let mat_b = permute_tensor(data_b, dims_b, &perm_b);

    let mut out_data = vec![ZERO; m * n];
    gemm_nn(&mut out_data, &mat_a, &mat_b, m, k, n);

    let mut out_legs = Vec::with_capacity(free_a.len() + free_b.len());
    let mut out_dims = Vec::with_capacity(free_a.len() + free_b.len());
    for &i in &free_a {
        out_legs.push(legs_a[i]);
        out_dims.push(dims_a[i]);
    }
    for &i in &free_b {
        out_legs.push(legs_b[i]);
        out_dims.push(dims_b[i]);
    }
    (out_legs, out_dims, out_data)
}

pub(super) fn permute_tensor(data: &[Complex64], dims: &[usize], perm: &[usize]) -> Vec<Complex64> {
    let rank = dims.len();
    if perm.iter().enumerate().all(|(i, &p)| i == p) {
        return data.to_vec();
    }
    let mut old_strides = vec![1usize; rank];
    for i in (0..rank.saturating_sub(1)).rev() {
        old_strides[i] = old_strides[i + 1] * dims[i + 1];
    }
    let new_dims: Vec<usize> = perm.iter().map(|&p| dims[p]).collect();
    let mapped_strides: Vec<usize> = perm.iter().map(|&p| old_strides[p]).collect();
    let total = data.len();
    let mut out = vec![ZERO; total];
    let mut coords = vec![0usize; rank];
    for dst in &mut out {
        let mut src_idx = 0usize;
        for i in 0..rank {
            src_idx += coords[i] * mapped_strides[i];
        }
        *dst = data[src_idx];
        for i in (0..rank).rev() {
            coords[i] += 1;
            if coords[i] < new_dims[i] {
                break;
            }
            coords[i] = 0;
        }
    }
    out
}
