//! Expectation values, 2x2 plaquette 1-loop readout, reduced density matrices,
//! native conditional sampling, and small-register dense contraction for TN-BP.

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
use crate::pauli::{PauliAxis, PauliTerm};

/// Maximum bond dimension on plaquette edges for 2x2 1-loop readout (`chi^2 <= 256`).
const MAX_PLAQUETTE_BOND_DIM: usize = 16;

/// Maximum qubit count for full dense statevector/probability contraction.
pub(super) const MAX_DENSE_CONTRACTION_QUBITS: usize = 16;

#[cfg(feature = "parallel")]
const MIN_SHOTS_FOR_PAR: usize = 32;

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
    // Transpose `[ext, lr]` -> `[lr, ext]` for one `gemm_nh(lr, ext, lr)`.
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

/// Trace `Tr(E0 * E1 * E2 * E3)` for four matrices around a 4-cycle with doubled
/// bond dimensions `d = [d01, d12, d23, d30]`.
fn cycle_trace_4(
    e0: &[Complex64],
    e1: &[Complex64],
    e2: &[Complex64],
    e3: &[Complex64],
    d: [usize; 4],
) -> Complex64 {
    // e0: d30 x d01, e1: d01 x d12, e2: d12 x d23, e3: d23 x d30.
    let mut e01 = vec![ZERO; d[3] * d[1]];
    gemm_nn(&mut e01, e0, e1, d[3], d[0], d[1]);
    let mut e23 = vec![ZERO; d[1] * d[3]];
    gemm_nn(&mut e23, e2, e3, d[1], d[2], d[3]);
    let mut tr = ZERO;
    for i in 0..d[3] {
        for j in 0..d[1] {
            tr += e01[i * d[1] + j] * e23[j * d[3] + i];
        }
    }
    tr
}

/// Plaquette 1-loop data for a single 4-cycle rotated so vertex 0 is the target qubit
/// (and edge `(0, 1)` is the target edge for 2-site observables).
struct PlaquetteEval {
    loop_weight: f64,
    z_bp: Complex64,
    delta_op: f64,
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

    /// Evaluate 1-loop plaquette correction on a single cycle `[v0, v1, v2, v3]` for
    /// either a 1-qubit operator on `v0` (`op1 = None`) or a 2-qubit operator on
    /// `(v0, v1)` (`op1 = Some(...)`).
    fn eval_plaquette_loop(
        &self,
        cycle: [usize; 4],
        op0: Option<&[[Complex64; 2]; 2]>,
        op1: Option<&[[Complex64; 2]; 2]>,
    ) -> Option<PlaquetteEval> {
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

        let bp = self.bp.borrow();
        let e_id: [Vec<Complex64>; 4] = std::array::from_fn(|i| {
            build_plaquette_vertex_tensor(
                &self.sites[cycle[i]],
                left_slots[i],
                right_slots[i],
                None,
                &bp.msgs,
            )
        });

        let z_exact = cycle_trace_4(&e_id[0], &e_id[1], &e_id[2], &e_id[3], d_sq);

        // Compute BP baseline Z_P^BP(I) and edge overlaps.
        let mut local_norms = [ZERO; 4];
        let mut edge_norms = [ZERO; 4];
        for i in 0..4 {
            let prev_e = edge_ids[(i + 3) % 4];
            let next_e = edge_ids[i];
            let m_prev_to_i = &bp.msgs[prev_e][fwd_sides[(i + 3) % 4]];
            let m_next_to_i = &bp.msgs[next_e][1 - fwd_sides[i]];
            local_norms[i] = bilinear_form(
                m_prev_to_i,
                &e_id[i],
                m_next_to_i,
                d_sq[(i + 3) % 4],
                d_sq[i],
            );
            edge_norms[i] = bilinear_dot(&bp.msgs[next_e][0], &bp.msgs[next_e][1]);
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

        let delta_op = match (op0, op1) {
            (None, None) => 0.0,
            (Some(o0), None) => {
                let e0_op = build_plaquette_vertex_tensor(
                    &self.sites[cycle[0]],
                    left_slots[0],
                    right_slots[0],
                    Some(o0),
                    &bp.msgs,
                );
                let z_op = cycle_trace_4(&e0_op, &e_id[1], &e_id[2], &e_id[3], d_sq);
                let m_3_to_0 = &bp.msgs[edge_ids[3]][fwd_sides[3]];
                let m_1_to_0 = &bp.msgs[edge_ids[0]][1 - fwd_sides[0]];
                let loc0_op = bilinear_form(m_3_to_0, &e0_op, m_1_to_0, d_sq[3], d_sq[0]);
                let z_bp_op = (loc0_op / local_norms[0]) * z_bp;
                ((z_op - z_bp_op) / z_bp).re
            }
            (Some(o0), Some(o1)) => {
                let e0_op = build_plaquette_vertex_tensor(
                    &self.sites[cycle[0]],
                    left_slots[0],
                    right_slots[0],
                    Some(o0),
                    &bp.msgs,
                );
                let e1_op = build_plaquette_vertex_tensor(
                    &self.sites[cycle[1]],
                    left_slots[1],
                    right_slots[1],
                    Some(o1),
                    &bp.msgs,
                );
                let z_op = cycle_trace_4(&e0_op, &e1_op, &e_id[2], &e_id[3], d_sq);

                // Two-site BP value across edge (v0, v1), keeping edges 1, 2, 3 projected.
                let mut e01_op = vec![ZERO; d_sq[3] * d_sq[1]];
                gemm_nn(&mut e01_op, &e0_op, &e1_op, d_sq[3], d_sq[0], d_sq[1]);
                let m_3_to_0 = &bp.msgs[edge_ids[3]][fwd_sides[3]];
                let m_2_to_1 = &bp.msgs[edge_ids[1]][1 - fwd_sides[1]];
                let pair_val = bilinear_form(m_3_to_0, &e01_op, m_2_to_1, d_sq[3], d_sq[1]);
                let z_2bp_op = pair_val * local_norms[2] * local_norms[3]
                    / (edge_norms[1] * edge_norms[2] * edge_norms[3]);
                ((z_op - z_2bp_op) / z_bp).re
            }
            (None, Some(_)) => 0.0,
        };

        Some(PlaquetteEval {
            loop_weight,
            z_bp,
            delta_op,
        })
    }

    /// Maximum `|w_P|` loop weight over all 2x2 plaquettes in the current graph.
    pub(super) fn max_plaquette_loop_weight_inner(&self) -> f64 {
        self.ensure_bp_const();
        let plaquettes = find_plaquettes(&self.sites, &self.edges);
        let mut worst = 0.0f64;
        for cycle in plaquettes {
            if let Some(ev) = self.eval_plaquette_loop(cycle, None, None)
                && ev.z_bp.norm() > NORM_CLAMP_MIN
            {
                worst = worst.max(ev.loop_weight.abs());
            }
        }
        worst
    }

    /// Single-qubit Pauli expectation `<P_q>`, applying 2x2 plaquette 1-loop correction
    /// when `plaquettes` is non-empty.
    pub(super) fn pauli_expectation_1q_with_plaquettes(
        &self,
        qubit: usize,
        axis: PauliAxis,
        plaquettes: &[[usize; 4]],
    ) -> f64 {
        let rho = self.site_rdm_1q_converged(qubit);
        let bp_val = rdm_1q_pauli(&rho, axis);
        if !self.plaquette_readout || plaquettes.is_empty() || self.sites[qubit].neighbors.len() < 2
        {
            return bp_val;
        }
        let op = pauli_matrix(axis);
        let mut sum_delta = 0.0f64;
        let mut sum_w = 0.0f64;
        let mut used = false;
        for &cycle in plaquettes {
            let Some(pos) = cycle.iter().position(|&v| v == qubit) else {
                continue;
            };
            let rotated = [
                cycle[pos],
                cycle[(pos + 1) % 4],
                cycle[(pos + 2) % 4],
                cycle[(pos + 3) % 4],
            ];
            if let Some(ev) = self.eval_plaquette_loop(rotated, Some(&op), None) {
                sum_delta += ev.delta_op;
                sum_w += ev.loop_weight;
                used = true;
            }
        }
        if !used || (1.0 + sum_w).abs() <= 1e-6 {
            return bp_val;
        }
        ((bp_val + sum_delta) / (1.0 + sum_w)).clamp(-1.0, 1.0)
    }

    /// Adjacent two-qubit Pauli expectation `<P_u P_v>` on an existing graph edge.
    fn pauli_expectation_adjacent_with_plaquettes(
        &self,
        u: usize,
        axis_u: PauliAxis,
        v: usize,
        axis_v: PauliAxis,
        plaquettes: &[[usize; 4]],
    ) -> f64 {
        let Some((edge_id, slot_u, side_u)) = self.slot_to_neighbor(u, v) else {
            return self.pauli_expectation_1q_with_plaquettes(u, axis_u, plaquettes)
                * self.pauli_expectation_1q_with_plaquettes(v, axis_v, plaquettes);
        };
        let slot_v = self.edges[edge_id].slots[1 - side_u];
        let op_u = pauli_matrix(axis_u);
        let op_v = pauli_matrix(axis_v);
        let bp_val = {
            let bp = self.bp.borrow();
            let eu_op = site_operator_message(&self.sites[u], Some(&op_u), slot_u, &bp.msgs, &[]);
            let ev_op = site_operator_message(&self.sites[v], Some(&op_v), slot_v, &bp.msgs, &[]);
            let eu_id = site_operator_message(&self.sites[u], None, slot_u, &bp.msgs, &[]);
            let ev_id = site_operator_message(&self.sites[v], None, slot_v, &bp.msgs, &[]);
            let num = bilinear_dot(&eu_op, &ev_op);
            let den = bilinear_dot(&eu_id, &ev_id);
            if den.norm() > NORM_CLAMP_MIN {
                (num / den).re.clamp(-1.0, 1.0)
            } else {
                0.0
            }
        };

        if !self.plaquette_readout || plaquettes.is_empty() {
            return bp_val;
        }
        let mut sum_delta = 0.0f64;
        let mut sum_w = 0.0f64;
        let mut used = false;
        for &cycle in plaquettes {
            let Some(pos_u) = cycle.iter().position(|&x| x == u) else {
                continue;
            };
            let rotated = if cycle[(pos_u + 1) % 4] == v {
                [
                    cycle[pos_u],
                    cycle[(pos_u + 1) % 4],
                    cycle[(pos_u + 2) % 4],
                    cycle[(pos_u + 3) % 4],
                ]
            } else if cycle[(pos_u + 3) % 4] == v {
                [
                    cycle[pos_u],
                    cycle[(pos_u + 3) % 4],
                    cycle[(pos_u + 2) % 4],
                    cycle[(pos_u + 1) % 4],
                ]
            } else {
                continue;
            };
            if let Some(ev) = self.eval_plaquette_loop(rotated, Some(&op_u), Some(&op_v)) {
                sum_delta += ev.delta_op;
                sum_w += ev.loop_weight;
                used = true;
            }
        }
        if !used || (1.0 + sum_w).abs() <= 1e-6 {
            return bp_val;
        }
        ((bp_val + sum_delta) / (1.0 + sum_w)).clamp(-1.0, 1.0)
    }

    /// Evaluate a general Pauli string by splitting across connected graph components
    /// and contracting each component's BFS Steiner tree bottom-up against BP boundaries.
    pub(super) fn pauli_expectation_terms_with_plaquettes(
        &self,
        terms: &[PauliTerm],
        plaquettes: &[[usize; 4]],
    ) -> f64 {
        if terms.is_empty() {
            return 1.0;
        }
        if terms.len() == 1 {
            return self.pauli_expectation_1q_with_plaquettes(
                terms[0].qubit,
                terms[0].axis,
                plaquettes,
            );
        }
        if terms.len() == 2 && self.find_edge_id(terms[0].qubit, terms[1].qubit).is_some() {
            return self.pauli_expectation_adjacent_with_plaquettes(
                terms[0].qubit,
                terms[0].axis,
                terms[1].qubit,
                terms[1].axis,
                plaquettes,
            );
        }

        // Partition terms into connected components of the interaction graph.
        let mut remaining: Vec<PauliTerm> = terms.to_vec();
        let mut product = 1.0f64;

        while let Some(root_term) = remaining.pop() {
            let root = root_term.qubit;
            let n = self.num_qubits;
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

            let mut comp_terms = vec![root_term];
            let mut next_remaining = Vec::new();
            for term in remaining {
                if visited[term.qubit] {
                    comp_terms.push(term);
                } else {
                    next_remaining.push(term);
                }
            }
            remaining = next_remaining;

            if comp_terms.len() == 1 {
                product *= self.pauli_expectation_1q_with_plaquettes(
                    comp_terms[0].qubit,
                    comp_terms[0].axis,
                    plaquettes,
                );
                continue;
            }
            if comp_terms.len() == 2
                && self
                    .find_edge_id(comp_terms[0].qubit, comp_terms[1].qubit)
                    .is_some()
            {
                product *= self.pauli_expectation_adjacent_with_plaquettes(
                    comp_terms[0].qubit,
                    comp_terms[0].axis,
                    comp_terms[1].qubit,
                    comp_terms[1].axis,
                    plaquettes,
                );
                continue;
            }

            // Build Steiner tree as the union of BFS parent paths from every term to root.
            let mut in_tree = vec![false; n];
            let mut term_axis: Vec<Option<PauliAxis>> = vec![None; n];
            in_tree[root] = true;
            for t in &comp_terms {
                term_axis[t.qubit] = Some(t.axis);
                let mut cur = t.qubit;
                while !in_tree[cur] {
                    in_tree[cur] = true;
                    cur = parent[cur].expect("reachable vertex has BFS parent").0;
                }
            }

            // Collect tree vertices in BFS order and their child slots.
            let mut tree_order = Vec::new();
            let mut children: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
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

            let bp = self.bp.borrow();
            let mut num_msgs: Vec<Vec<Complex64>> = vec![Vec::new(); n];
            let mut den_msgs: Vec<Vec<Complex64>> = vec![Vec::new(); n];
            let mut num_root = ZERO;
            let mut den_root = ZERO;

            for &u in tree_order.iter().rev() {
                let num_overrides: Vec<(usize, &[Complex64])> = children[u]
                    .iter()
                    .map(|&(slot, c)| (slot, num_msgs[c].as_slice()))
                    .collect();
                let den_overrides: Vec<(usize, &[Complex64])> = children[u]
                    .iter()
                    .map(|&(slot, c)| (slot, den_msgs[c].as_slice()))
                    .collect();
                let op_mat = term_axis[u].map(pauli_matrix);
                if let Some((_, p_slot)) = parent[u] {
                    let mut n_m = site_operator_message(
                        &self.sites[u],
                        op_mat.as_ref(),
                        p_slot,
                        &bp.msgs,
                        &num_overrides,
                    );
                    let mut d_m = site_operator_message(
                        &self.sites[u],
                        None,
                        p_slot,
                        &bp.msgs,
                        &den_overrides,
                    );
                    let scale = d_m.iter().map(Complex64::norm_sqr).sum::<f64>().sqrt();
                    if scale > NORM_CLAMP_MIN && scale.is_finite() {
                        let inv = 1.0 / scale;
                        for x in &mut n_m {
                            *x *= inv;
                        }
                        for x in &mut d_m {
                            *x *= inv;
                        }
                    }
                    num_msgs[u] = n_m;
                    den_msgs[u] = d_m;
                } else {
                    num_root = site_operator_scalar(
                        &self.sites[u],
                        op_mat.as_ref(),
                        &bp.msgs,
                        &num_overrides,
                    );
                    den_root = site_operator_scalar(&self.sites[u], None, &bp.msgs, &den_overrides);
                }
            }

            if den_root.norm() > NORM_CLAMP_MIN {
                product *= (num_root / den_root).re.clamp(-1.0, 1.0);
            } else {
                product = 0.0;
            }
        }
        product
    }

    /// Reconstruct a 2-qubit reduced density matrix from its 16 Pauli expectations.
    pub(super) fn rdm_from_paulis(&self, subsystem: &[usize]) -> Vec<Complex64> {
        let k = subsystem.len();
        let dim = 1usize << k;
        let scale = 1.0 / dim as f64;
        let paulis = [
            [[ONE, ZERO], [ZERO, ONE]],
            pauli_matrix(PauliAxis::X),
            pauli_matrix(PauliAxis::Y),
            pauli_matrix(PauliAxis::Z),
        ];
        let mut rho = vec![ZERO; dim * dim];
        let mut terms = Vec::with_capacity(k);
        let mut codes = vec![0usize; k];
        let total = 1usize << (2 * k);

        let plaquettes = if self.plaquette_readout {
            find_plaquettes(&self.sites, &self.edges)
        } else {
            Vec::new()
        };
        for code in 0..total {
            terms.clear();
            for j in 0..k {
                let p = (code >> (2 * j)) & 3;
                codes[j] = p;
                match p {
                    1 => terms.push(PauliTerm::x(subsystem[j])),
                    2 => terms.push(PauliTerm::y(subsystem[j])),
                    3 => terms.push(PauliTerm::z(subsystem[j])),
                    _ => {}
                }
            }
            let coeff = self.pauli_expectation_terms_with_plaquettes(&terms, &plaquettes) * scale;
            if coeff.abs() <= 1e-18 {
                continue;
            }
            for r in 0..dim {
                for c in 0..dim {
                    let mut entry = Complex64::new(coeff, 0.0);
                    for (j, &p) in codes.iter().enumerate() {
                        let rb = (r >> j) & 1;
                        let cb = (c >> j) & 1;
                        entry *= paulis[p][rb][cb];
                        if entry == ZERO {
                            break;
                        }
                    }
                    rho[r * dim + c] += entry;
                }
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

        // Represent each tensor with leg IDs: physical legs 0..n, bond legs n + edge_id.
        struct DenseTensor {
            legs: Vec<usize>,
            dims: Vec<usize>,
            data: Vec<Complex64>,
        }

        let mut pool: Vec<DenseTensor> = Vec::with_capacity(n);
        for (q, site) in self.sites.iter().enumerate() {
            let mut legs = Vec::with_capacity(1 + site.neighbors.len());
            let mut dims = Vec::with_capacity(1 + site.neighbors.len());
            legs.push(q);
            dims.push(2);
            for (slot, leg) in site.neighbors.iter().enumerate() {
                legs.push(n + leg.edge);
                dims.push(site.dims[slot]);
            }
            pool.push(DenseTensor {
                legs,
                dims,
                data: site.data.clone(),
            });
        }

        // Greedy min-size contraction over the n site tensors.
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
        debug_assert_eq!(final_t.legs.len(), n);
        debug_assert_eq!(final_t.data.len(), dim);

        // Permute physical legs into PRISM-Q convention (qubit 0 is LSB of basis index).
        let mut state = vec![ZERO; dim];
        let mut strides = vec![1usize; n];
        for i in (0..n.saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * final_t.dims[i + 1];
        }
        let mut qubit_stride = vec![0usize; n];
        for (pos, &q) in final_t.legs.iter().enumerate() {
            qubit_stride[q] = strides[pos];
        }
        for (basis, dst) in state.iter_mut().enumerate() {
            let mut src_idx = 0usize;
            for (q, &stride) in qubit_stride.iter().enumerate() {
                if (basis >> q) & 1 == 1 {
                    src_idx += stride;
                }
            }
            *dst = final_t.data[src_idx];
        }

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

        // Build BFS sampling order so parent measurements propagate forward cleanly.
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
                    // Refresh only the stale incoming messages needed at q, propagating
                    // through already-measured vertices in post-order.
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

                // Collapse site q onto the drawn basis state.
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
                    // Mark all directed edges oriented away from q as stale; downstream
                    // edges of an already-stale edge are already stale by invariant.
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
                    // Update outgoing messages from q (including to measured neighbors)
                    // and re-converge BP on the cyclic graph.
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

fn permute_tensor(data: &[Complex64], dims: &[usize], perm: &[usize]) -> Vec<Complex64> {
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
