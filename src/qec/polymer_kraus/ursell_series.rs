//! Ursell cumulant accumulation, Kotecky-Preiss convergence ratio, and `O(1)` local-diff
//! bulk Ursell state for Born MCMC proposals.

use num_complex::Complex64;
use smallvec::SmallVec;

use super::code::StabilizerCode;
use super::core_elim::ScaledComplex;
use super::noise::{CoherentRoundNoise, UrsellConfig};
use super::pauli::{I_POW, PAULI_I, PAULI_MUL_OP, PAULI_MUL_PHASE};
use super::topology::{PolymerCluster, PolymerTopology};

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
const ONE: Complex64 = Complex64::new(1.0, 0.0);

/// Kotecky-Preiss convergence ratio over positive polymer size scales `a(gamma) = c * |gamma|`.
pub(crate) fn compute_kotecky_preiss_ratio(
    topo: &PolymerTopology,
    active_ids: &[u32],
    weights: &[Complex64],
    is_active: &[bool],
) -> f64 {
    if active_ids.is_empty() {
        return 0.0;
    }
    let num_cl = topo.clusters.len();
    let mut w_abs = vec![0.0f64; num_cl];
    let mut k_sz = vec![1u8; num_cl];
    let mut heavy_ids: Vec<u32> = Vec::new();
    let mut max_light_w = 0.0f64;
    let mut max_incompat_deg = 0usize;
    let use_scatter = topo.n > 18 && active_ids.len() > 256;

    for &cid in active_ids {
        let cu = cid as usize;
        let wa = weights[cu].norm();
        w_abs[cu] = wa;
        let cl = &topo.clusters[cu];
        k_sz[cu] = (cl.checks.len() + cl.bonds.len()).clamp(1, 15) as u8;
        if use_scatter {
            let deg = topo.incompat[cu].len();
            if deg > max_incompat_deg {
                max_incompat_deg = deg;
            }
            if wa >= 1e-6 {
                heavy_ids.push(cid);
            } else if wa > max_light_w {
                max_light_w = wa;
            }
        }
    }

    const SCALES: [f64; 4] = [1.00, 0.50, 0.30, 0.15];
    let n_scales = if topo.n <= 18 { 1 } else { SCALES.len() };
    let mut best_kappa = f64::INFINITY;
    let mut sums = if use_scatter {
        vec![0.0f64; num_cl]
    } else {
        Vec::new()
    };

    for (s_idx, &c) in SCALES.iter().take(n_scales).enumerate() {
        let mut exp_tbl = [1.0f64; 16];
        let mut inv_a_tbl = [1.0f64; 16];
        for k in 1..16 {
            let a = c * (k as f64);
            exp_tbl[k] = a.exp();
            inv_a_tbl[k] = 1.0 / a;
        }
        let mut kappa = 0.0f64;
        if use_scatter {
            let light_rem = max_light_w * exp_tbl[4] * (max_incompat_deg as f64);
            sums.fill(0.0);
            for &nb in &heavy_ids {
                let nbu = nb as usize;
                let contrib = w_abs[nbu] * exp_tbl[k_sz[nbu] as usize];
                for &cu_u32 in &topo.incompat[nbu] {
                    sums[cu_u32 as usize] += contrib;
                }
            }
            for &cid in active_ids {
                let cu = cid as usize;
                let ratio = (sums[cu] + light_rem) * inv_a_tbl[k_sz[cu] as usize];
                if ratio > kappa {
                    kappa = ratio;
                }
            }
        } else {
            for &cid in active_ids {
                let cu = cid as usize;
                let mut sum = 0.0f64;
                for &nb in &topo.incompat[cu] {
                    let nbu = nb as usize;
                    if is_active[nbu] {
                        sum += w_abs[nbu] * exp_tbl[k_sz[nbu] as usize];
                    }
                }
                let ratio = sum * inv_a_tbl[k_sz[cu] as usize];
                if ratio > kappa {
                    kappa = ratio;
                }
            }
        }
        if kappa < best_kappa {
            best_kappa = kappa;
        }
        if s_idx == 0 && kappa < 0.5 {
            break;
        }
    }
    if best_kappa.is_finite() {
        best_kappa
    } else {
        0.0
    }
}

/// Exact unnormalized Ursell integer `sum_{G subseteq H spanning connected} (-1)^{|E(G)|}`
/// for a small incompatibility graph on `m <= 8` vertices.
#[inline]
pub(crate) fn ursell_integer(m: usize, adj: &[u8]) -> i64 {
    match m {
        0 => 0,
        1 => 1,
        2 => {
            if (adj[0] & 2) != 0 {
                -1
            } else {
                0
            }
        }
        3 => {
            let e01 = ((adj[0] >> 1) & 1) as i64;
            let e02 = ((adj[0] >> 2) & 1) as i64;
            let e12 = ((adj[1] >> 2) & 1) as i64;
            let edges = e01 + e02 + e12;
            if edges < 2 { 0 } else { edges - 1 }
        }
        _ => {
            debug_assert!(m <= 8);
            let total = 1usize << m;
            let mut ind = [0i64; 256];
            ind[0] = 1;
            for mask in 1..total {
                let b = mask.trailing_zeros() as usize;
                let rest = mask ^ (1 << b);
                ind[mask] = if ind[rest] == 1 && ((adj[b] as usize) & rest) == 0 {
                    1
                } else {
                    0
                };
            }
            let mut u = [0i64; 256];
            for mask in 1..total {
                let r_bit = 1usize << mask.trailing_zeros();
                let mut val = ind[mask];
                let mut sub = (mask - 1) & mask;
                while sub > 0 {
                    if (sub & r_bit) != 0 {
                        let comp = mask ^ sub;
                        if ind[comp] != 0 {
                            val -= u[sub];
                        }
                    }
                    sub = (sub - 1) & mask;
                }
                u[mask] = val;
            }
            u[total - 1]
        }
    }
}

#[inline]
fn clusters_incompatible(topo: &PolymerTopology, a: u32, b: u32) -> bool {
    a == b || topo.incompat[a as usize].binary_search(&b).is_ok()
}

#[inline]
fn ursell_tols(n: usize) -> (f64, f64, f64) {
    if n <= 18 {
        (1e-19, 1e-19, 1e-16)
    } else {
        (1e-12, 1e-9, 1e-8)
    }
}

#[inline]
fn next_stamp(marks: &mut [u32], stamp: &mut u32) -> u32 {
    *stamp = stamp.wrapping_add(1);
    if *stamp == 0 {
        marks.fill(0);
        *stamp = 1;
    }
    *stamp
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn emit_ursell_3(
    s0: u32,
    s1: u32,
    s2: u32,
    adj0: u8,
    adj1: u8,
    adj2: u8,
    deg: usize,
    prod: Complex64,
    scale: f64,
    coeffs: &mut [Complex64],
) {
    let adj = [adj0, adj1, adj2];
    let u_int = ursell_integer(3, &adj);
    if u_int != 0 {
        let denom = if s0 == s1 && s1 == s2 {
            6.0
        } else if s0 == s1 || s0 == s2 || s1 == s2 {
            2.0
        } else {
            1.0
        };
        coeffs[deg] += prod * (scale * (u_int as f64) / denom);
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn emit_ursell_4(
    s0: u32,
    s1: u32,
    s2: u32,
    s3: u32,
    adj: [u8; 4],
    deg: usize,
    prod: Complex64,
    scale: f64,
    coeffs: &mut [Complex64],
) {
    let u_int = ursell_integer(4, &adj);
    if u_int != 0 {
        let mut a = [s0, s1, s2, s3];
        if a[0] > a[1] {
            a.swap(0, 1);
        }
        if a[2] > a[3] {
            a.swap(2, 3);
        }
        if a[0] > a[2] {
            a.swap(0, 2);
        }
        if a[1] > a[3] {
            a.swap(1, 3);
        }
        if a[1] > a[2] {
            a.swap(1, 2);
        }
        let denom = match (a[0] == a[1], a[1] == a[2], a[2] == a[3]) {
            (true, true, true) => 24.0,
            (true, true, false) | (false, true, true) => 6.0,
            (true, false, true) => 4.0,
            (true, false, false) | (false, true, false) | (false, false, true) => 2.0,
            (false, false, false) => 1.0,
        };
        coeffs[deg] += prod * (scale * (u_int as f64) / denom);
    }
}

#[allow(clippy::too_many_arguments)]
fn accumulate_ursell_impl(
    topo: &PolymerTopology,
    roots: &[u32],
    is_touched: &[bool],
    delta_mode: bool,
    weights: &[Complex64],
    degs: &[u8],
    is_active: &[bool],
    max_w: f64,
    r_max: usize,
    max_len: usize,
    node_budget: usize,
    scale: f64,
    excl_flag: &mut [bool],
    mark1: &mut [u32],
    mark2: &mut [u32],
    stamp1: &mut u32,
    stamp2: &mut u32,
    excluded: &mut Vec<u32>,
    coeffs: &mut [Complex64],
) {
    if max_w == 0.0 {
        return;
    }
    let (tol_2, tol_3, tol_4) = ursell_tols(topo.n);
    let tol_2_sq = tol_2 * tol_2;
    let tol_3_sq = tol_3 * tol_3;
    let tol_4_sq = tol_4 * tol_4;
    let max_w_sq = max_w * max_w;

    for &root in roots {
        let ru = root as usize;
        if !is_active[ru] {
            continue;
        }
        let d0 = degs[ru] as usize;
        let w0 = weights[ru];
        if d0 <= r_max {
            coeffs[d0] += w0 * scale;
        }
        if d0 >= r_max {
            continue;
        }
        let w0_sq = w0.norm_sqr();
        if max_w <= 1.0 && w0_sq * max_w_sq < tol_2_sq {
            continue;
        }
        let rem = r_max - d0;
        if d0 <= rem && w0_sq * w0_sq >= tol_2_sq {
            coeffs[2 * d0] -= (w0 * w0) * (0.5 * scale);
        }
        for &nb in &topo.incompat[ru] {
            let nbu = nb as usize;
            if !is_active[nbu] || (degs[nbu] as usize) > rem {
                continue;
            }
            if delta_mode {
                if nb == root || (nb < root && is_touched[nbu]) {
                    continue;
                }
            } else if nb <= root {
                continue;
            }
            let wn = weights[nbu];
            if w0_sq * wn.norm_sqr() >= tol_2_sq {
                coeffs[d0 + (degs[nbu] as usize)] -= (w0 * wn) * scale;
            }
        }
    }

    if max_len < 3 {
        return;
    }

    let mut nodes_left = node_budget;
    let root_min_3_sq = if max_w <= 1.0 {
        tol_3_sq / (max_w_sq * max_w_sq).max(1e-300)
    } else {
        0.0
    };
    let mut init_cands: SmallVec<[u32; 64]> = SmallVec::new();
    let mut cands2: SmallVec<[u32; 64]> = SmallVec::new();

    for &root in roots {
        if nodes_left == 0 {
            break;
        }
        let ru = root as usize;
        if !is_active[ru] {
            continue;
        }
        let d0 = degs[ru] as usize;
        if d0 + 2 > r_max {
            continue;
        }
        let w0 = weights[ru];
        let w0_sq = w0.norm_sqr();
        if max_w <= 1.0 && w0_sq < root_min_3_sq {
            continue;
        }
        let rem1 = r_max - d0;
        let cand1_min_sq = if max_w <= 1.0 {
            tol_3_sq / (w0_sq * max_w_sq).max(1e-300)
        } else {
            0.0
        };

        init_cands.clear();
        if d0 < rem1 && (max_w > 1.0 || w0_sq >= cand1_min_sq) {
            init_cands.push(root);
        }
        for &nb in &topo.incompat[ru] {
            let nbu = nb as usize;
            if !is_active[nbu] || (degs[nbu] as usize) >= rem1 {
                continue;
            }
            if delta_mode {
                if nb == root || (nb < root && is_touched[nbu]) {
                    continue;
                }
            } else if nb <= root {
                continue;
            }
            if max_w > 1.0 || weights[nbu].norm_sqr() >= cand1_min_sq {
                init_cands.push(nb);
            }
        }
        if init_cands.is_empty() {
            continue;
        }
        if init_cands.len() > 1 {
            init_cands.sort_unstable_by(|&a, &b| {
                weights[b as usize]
                    .norm_sqr()
                    .total_cmp(&weights[a as usize].norm_sqr())
            });
        }

        let s1 = next_stamp(mark1, stamp1);
        mark1[ru] = s1;
        for &c in &init_cands {
            mark1[c as usize] = s1;
        }
        excluded.clear();

        for (idx1, &c1) in init_cands.iter().enumerate() {
            if nodes_left == 0 {
                break;
            }
            let c1u = c1 as usize;
            let w1 = weights[c1u];
            let w01 = w0 * w1;
            let w01_sq = w01.norm_sqr();
            if max_w <= 1.0 && w01_sq * max_w_sq < tol_3_sq {
                break;
            }
            let d1 = degs[c1u] as usize;
            let rem2 = rem1 - d1;
            if rem2 == 0 {
                excl_flag[c1u] = true;
                excluded.push(c1);
                continue;
            }

            cands2.clear();
            let cand2_min_sq = if max_w <= 1.0 {
                tol_3_sq / w01_sq.max(1e-300)
            } else {
                0.0
            };
            for &c_prev in &init_cands[idx1..] {
                let cpu = c_prev as usize;
                if max_w <= 1.0 && weights[cpu].norm_sqr() < cand2_min_sq {
                    break;
                }
                if (degs[cpu] as usize) <= rem2 {
                    cands2.push(c_prev);
                }
            }
            let mut added_new = false;
            if c1 != root {
                for &nb in &topo.incompat[c1u] {
                    let nbu = nb as usize;
                    if !is_active[nbu] || (degs[nbu] as usize) > rem2 {
                        continue;
                    }
                    if max_w <= 1.0 && weights[nbu].norm_sqr() < cand2_min_sq {
                        continue;
                    }
                    if delta_mode {
                        if nb < root && is_touched[nbu] {
                            continue;
                        }
                    } else if nb <= root {
                        continue;
                    }
                    if !excl_flag[nbu] && mark1[nbu] != s1 {
                        cands2.push(nb);
                        added_new = true;
                    }
                }
            }
            if added_new && cands2.len() > 1 {
                cands2.sort_unstable_by(|&a, &b| {
                    weights[b as usize]
                        .norm_sqr()
                        .total_cmp(&weights[a as usize].norm_sqr())
                });
            }

            if !cands2.is_empty() {
                let s2 = next_stamp(mark2, stamp2);
                mark2[ru] = s2;
                mark2[c1u] = s2;
                for &c in &cands2 {
                    mark2[c as usize] = s2;
                }
                let excl_start2 = excluded.len();
                let deg01 = d0 + d1;
                let adj0_base = 2u8;
                let adj1_base = 1u8;

                for (idx2, &c2) in cands2.iter().enumerate() {
                    if nodes_left == 0 {
                        break;
                    }
                    let c2u = c2 as usize;
                    let w2 = weights[c2u];
                    let w012 = w01 * w2;
                    let w012_sq = w012.norm_sqr();
                    if max_w <= 1.0 && w012_sq < tol_3_sq {
                        break;
                    }
                    let d2 = degs[c2u] as usize;
                    if d2 <= rem2 {
                        nodes_left = nodes_left.saturating_sub(1);
                        let deg012 = deg01 + d2;
                        let e02 = u8::from(clusters_incompatible(topo, root, c2));
                        let e12 = u8::from(clusters_incompatible(topo, c1, c2));
                        let a0 = adj0_base | (e02 << 2);
                        let a1 = adj1_base | (e12 << 2);
                        let a2 = e02 | (e12 << 1);

                        if w012_sq >= tol_3_sq {
                            emit_ursell_3(root, c1, c2, a0, a1, a2, deg012, w012, scale, coeffs);
                        }

                        if max_len >= 4
                            && deg012 < r_max
                            && (max_w > 1.0 || w012_sq * max_w_sq >= tol_4_sq)
                        {
                            let rem4 = r_max - deg012;
                            let cand4_min_sq = if max_w <= 1.0 {
                                tol_4_sq / w012_sq.max(1e-300)
                            } else {
                                0.0
                            };
                            for &c4 in &cands2[idx2..] {
                                if nodes_left == 0 {
                                    break;
                                }
                                let c4u = c4 as usize;
                                let w4 = weights[c4u];
                                if max_w <= 1.0 && w4.norm_sqr() < cand4_min_sq {
                                    break;
                                }
                                let d4 = degs[c4u] as usize;
                                if d4 <= rem4 {
                                    let w0124 = w012 * w4;
                                    if w0124.norm_sqr() >= tol_4_sq {
                                        nodes_left = nodes_left.saturating_sub(1);
                                        let e04 = u8::from(clusters_incompatible(topo, root, c4));
                                        let e14 = u8::from(clusters_incompatible(topo, c1, c4));
                                        let e24 = u8::from(clusters_incompatible(topo, c2, c4));
                                        let adj4 = [
                                            a0 | (e04 << 3),
                                            a1 | (e14 << 3),
                                            a2 | (e24 << 3),
                                            e04 | (e14 << 1) | (e24 << 2),
                                        ];
                                        emit_ursell_4(
                                            root,
                                            c1,
                                            c2,
                                            c4,
                                            adj4,
                                            deg012 + d4,
                                            w0124,
                                            scale,
                                            coeffs,
                                        );
                                    }
                                }
                            }
                            if c2 != c1 {
                                for &nb in &topo.incompat[c2u] {
                                    if nodes_left == 0 {
                                        break;
                                    }
                                    let nbu = nb as usize;
                                    if !is_active[nbu] || (degs[nbu] as usize) > rem4 {
                                        continue;
                                    }
                                    let w4 = weights[nbu];
                                    if max_w <= 1.0 && w4.norm_sqr() < cand4_min_sq {
                                        continue;
                                    }
                                    if delta_mode {
                                        if nb < root && is_touched[nbu] {
                                            continue;
                                        }
                                    } else if nb <= root {
                                        continue;
                                    }
                                    if !excl_flag[nbu] && mark2[nbu] != s2 {
                                        let w0124 = w012 * w4;
                                        if w0124.norm_sqr() >= tol_4_sq {
                                            nodes_left = nodes_left.saturating_sub(1);
                                            let e04 =
                                                u8::from(clusters_incompatible(topo, root, nb));
                                            let e14 = u8::from(clusters_incompatible(topo, c1, nb));
                                            let adj4 = [
                                                a0 | (e04 << 3),
                                                a1 | (e14 << 3),
                                                a2 | (1u8 << 3),
                                                e04 | (e14 << 1) | (1u8 << 2),
                                            ];
                                            emit_ursell_4(
                                                root,
                                                c1,
                                                c2,
                                                nb,
                                                adj4,
                                                deg012 + (degs[nbu] as usize),
                                                w0124,
                                                scale,
                                                coeffs,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                    excl_flag[c2u] = true;
                    excluded.push(c2);
                }
                for &ex in &excluded[excl_start2..] {
                    excl_flag[ex as usize] = false;
                }
                excluded.truncate(excl_start2);
            }

            excl_flag[c1u] = true;
            excluded.push(c1);
        }
        for &ex in excluded.iter() {
            excl_flag[ex as usize] = false;
        }
        excluded.clear();
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn accumulate_ursell_series(
    topo: &PolymerTopology,
    active_ids: &[u32],
    weights: &[Complex64],
    degs: &[u8],
    is_active: &[bool],
    r_max: usize,
    max_len: usize,
    node_budget: usize,
    excl_flag: &mut [bool],
    mark1: &mut [u32],
    mark2: &mut [u32],
    stamp1: &mut u32,
    stamp2: &mut u32,
    excluded: &mut Vec<u32>,
    coeffs: &mut [Complex64],
) {
    let mut max_w = 0.0f64;
    for &cid in active_ids {
        let wn = weights[cid as usize].norm();
        if wn > max_w {
            max_w = wn;
        }
    }
    accumulate_ursell_impl(
        topo,
        active_ids,
        &[],
        false,
        weights,
        degs,
        is_active,
        max_w,
        r_max,
        max_len,
        node_budget,
        1.0,
        excl_flag,
        mark1,
        mark2,
        stamp1,
        stamp2,
        excluded,
        coeffs,
    );
}

/// Incremental `O(1)` local-diff bulk Ursell state for the identity coset (`V_core == empty`).
#[derive(Debug, Clone)]
pub(crate) struct BulkLocalDiffState {
    pub tau: Vec<u8>,
    pub s_in: Vec<u8>,
    pub weights: Vec<Complex64>,
    pub degs: Vec<u8>,
    pub is_active: Vec<bool>,
    pub coeffs: Vec<Complex64>,
    pub w0: Vec<Complex64>,
    pub w0_inv: Vec<Complex64>,
    pub log_w0_prod: ScaledComplex,
    pub max_w: f64,
    pub valid: bool,
    touched_buf: Vec<u32>,
    is_touched: Vec<bool>,
    undo_buf: Vec<(u32, Complex64, u8, bool)>,
    excluded_buf: Vec<u32>,
    excl_flag: Vec<bool>,
    mark1: Vec<u32>,
    mark2: Vec<u32>,
    stamp1: u32,
    stamp2: u32,
}

impl BulkLocalDiffState {
    pub fn init(
        code: &StabilizerCode,
        noise: &CoherentRoundNoise,
        topo: &PolymerTopology,
        s_in: &[u8],
        tau: &[u8],
        config: &UrsellConfig,
    ) -> Self {
        let n = code.n;
        let num_cl = topo.clusters.len();
        let mut st = Self {
            tau: tau.to_vec(),
            s_in: s_in.to_vec(),
            weights: vec![ZERO; num_cl],
            degs: vec![0; num_cl],
            is_active: vec![false; num_cl],
            coeffs: vec![ZERO; config.r_max + 1],
            w0: vec![ZERO; n],
            w0_inv: vec![ZERO; n],
            log_w0_prod: ScaledComplex::ONE,
            max_w: 0.0,
            valid: false,
            touched_buf: Vec::with_capacity(256),
            is_touched: vec![false; num_cl],
            undo_buf: Vec::with_capacity(256),
            excluded_buf: Vec::with_capacity(64),
            excl_flag: vec![false; num_cl],
            mark1: vec![0; num_cl],
            mark2: vec![0; num_cl],
            stamp1: 0,
            stamp2: 0,
        };
        st.rebuild(code, noise, topo, s_in, tau, config);
        st
    }

    pub fn kappa_kp(&self, topo: &PolymerTopology) -> f64 {
        let active_ids: Vec<u32> = self
            .is_active
            .iter()
            .enumerate()
            .filter_map(|(cid, &a)| if a { Some(cid as u32) } else { None })
            .collect();
        compute_kotecky_preiss_ratio(topo, &active_ids, &self.weights, &self.is_active)
    }

    pub fn rebuild(
        &mut self,
        code: &StabilizerCode,
        noise: &CoherentRoundNoise,
        topo: &PolymerTopology,
        s_in: &[u8],
        tau: &[u8],
        config: &UrsellConfig,
    ) {
        self.tau.copy_from_slice(tau);
        self.s_in.copy_from_slice(s_in);
        self.valid = false;
        self.max_w = 0.0;
        if config.force_exact_core {
            return;
        }
        let n = code.n;
        let mut prod = noise.bond_cos_prefactor;
        for (j, &tj) in tau.iter().enumerate().take(n) {
            let w = noise.u_pauli[j][tj as usize];
            let a = w.norm();
            if a <= 1e-12 * noise.u_max_abs[j].max(1e-30) {
                return;
            }
            self.w0[j] = w;
            self.w0_inv[j] = ONE / w;
            prod = prod.mul_complex(w);
        }
        if has_core_variable(code, noise, &self.w0_inv, tau, config.rho_thresh) {
            return;
        }

        self.log_w0_prod = prod;
        self.weights.fill(ZERO);
        self.degs.fill(0);
        self.is_active.fill(false);
        let mut active_ids = Vec::with_capacity(topo.clusters.len());
        let mut max_w = 0.0f64;
        for (cid, cl) in topo.clusters.iter().enumerate() {
            let (w, d) = eval_bulk_cluster(cl, noise, &self.w0_inv, s_in, tau);
            let wn = w.norm();
            if d > 0 && d <= config.r_max && wn > 1e-15 {
                if wn > max_w {
                    max_w = wn;
                }
                self.weights[cid] = w;
                self.degs[cid] = d as u8;
                self.is_active[cid] = true;
                active_ids.push(cid as u32);
            }
        }
        self.max_w = max_w;
        self.coeffs.fill(ZERO);
        accumulate_ursell_series(
            topo,
            &active_ids,
            &self.weights,
            &self.degs,
            &self.is_active,
            config.r_max,
            4,
            usize::MAX,
            &mut self.excl_flag,
            &mut self.mark1,
            &mut self.mark2,
            &mut self.stamp1,
            &mut self.stamp2,
            &mut self.excluded_buf,
            &mut self.coeffs,
        );
        self.valid = true;
    }

    #[allow(clippy::too_many_arguments)]
    pub fn propose_local_diff(
        &mut self,
        code: &StabilizerCode,
        noise: &CoherentRoundNoise,
        topo: &PolymerTopology,
        new_s_in: &[u8],
        new_tau: &[u8],
        changed_qubits: &[usize],
        changed_checks: &[usize],
        config: &UrsellConfig,
    ) -> Option<LocalDiffProposal> {
        if !self.valid || config.force_exact_core {
            return None;
        }

        let mut new_w0_prod = self.log_w0_prod;
        let mut new_w0_local: SmallVec<[(usize, Complex64, Complex64); 16]> = SmallVec::new();
        for &q in changed_qubits {
            let w = noise.u_pauli[q][new_tau[q] as usize];
            let a = w.norm();
            if a <= 1e-12 * noise.u_max_abs[q].max(1e-30) {
                return None;
            }
            let inv = ONE / w;
            new_w0_prod = new_w0_prod.mul_complex(w * self.w0_inv[q]);
            new_w0_local.push((q, w, inv));
        }

        for &q in changed_qubits {
            for &(a, _) in &code.qubit_checks[q] {
                let mut rho = 1.0f64;
                let mut deg = 0isize;
                for &(qq, cp) in &code.check_qubits[a] {
                    let inv = new_w0_local
                        .iter()
                        .find(|x| x.0 == qq)
                        .map_or(self.w0_inv[qq], |x| x.2);
                    let np = PAULI_MUL_OP[cp as usize][new_tau[qq] as usize];
                    rho *= noise.u_pauli[qq][np as usize].norm() * inv.norm();
                    deg += isize::from(np != PAULI_I) - isize::from(new_tau[qq] != PAULI_I);
                }
                if rho > config.rho_thresh || deg <= 0 {
                    return None;
                }
            }
            for &(e, _) in &noise.qubit_bonds_desc[q] {
                let b = &noise.bonds[e];
                if b.cos_half.abs() < 1e-3 {
                    return None;
                }
                let inv_u = new_w0_local
                    .iter()
                    .find(|x| x.0 == b.u)
                    .map_or(self.w0_inv[b.u], |x| x.2);
                let inv_v = new_w0_local
                    .iter()
                    .find(|x| x.0 == b.v)
                    .map_or(self.w0_inv[b.v], |x| x.2);
                let nu = PAULI_MUL_OP[new_tau[b.u] as usize][b.pauli_u as usize];
                let nv = PAULI_MUL_OP[new_tau[b.v] as usize][b.pauli_v as usize];
                let rho = b.kappa.norm()
                    * noise.u_pauli[b.u][nu as usize].norm()
                    * inv_u.norm()
                    * noise.u_pauli[b.v][nv as usize].norm()
                    * inv_v.norm();
                let deg = 1isize
                    + (isize::from(nu != PAULI_I) - isize::from(new_tau[b.u] != PAULI_I))
                    + (isize::from(nv != PAULI_I) - isize::from(new_tau[b.v] != PAULI_I));
                if rho > config.rho_thresh || deg <= 0 {
                    return None;
                }
            }
        }

        self.touched_buf.clear();
        for &q in changed_qubits {
            for &cid in &topo.qubit_to_clusters[q] {
                if !self.is_touched[cid as usize] {
                    self.is_touched[cid as usize] = true;
                    self.touched_buf.push(cid);
                }
            }
        }
        for &a in changed_checks {
            for &cid in &topo.check_to_clusters[a] {
                if !self.is_touched[cid as usize] {
                    self.is_touched[cid as usize] = true;
                    self.touched_buf.push(cid);
                }
            }
        }
        self.touched_buf.sort_unstable();

        let mut new_coeffs = self.coeffs.clone();

        accumulate_ursell_impl(
            topo,
            &self.touched_buf,
            &self.is_touched,
            true,
            &self.weights,
            &self.degs,
            &self.is_active,
            self.max_w,
            config.r_max,
            4,
            usize::MAX,
            -1.0,
            &mut self.excl_flag,
            &mut self.mark1,
            &mut self.mark2,
            &mut self.stamp1,
            &mut self.stamp2,
            &mut self.excluded_buf,
            &mut new_coeffs,
        );

        self.undo_buf.clear();
        let mut updates: Vec<(u32, Complex64, u8, bool)> =
            Vec::with_capacity(self.touched_buf.len());
        let mut new_max_w = self.max_w;
        for &cid in &self.touched_buf {
            let cu = cid as usize;
            let cl = &topo.clusters[cu];
            let (w, d) = eval_bulk_cluster_with_override(
                cl,
                noise,
                &self.w0_inv,
                &new_w0_local,
                new_s_in,
                new_tau,
            );
            let wn = w.norm();
            if wn > config.rho_thresh {
                for &(ucid, ow, od, oa) in &self.undo_buf {
                    let ucu = ucid as usize;
                    self.weights[ucu] = ow;
                    self.degs[ucu] = od;
                    self.is_active[ucu] = oa;
                }
                for &tcid in &self.touched_buf {
                    self.is_touched[tcid as usize] = false;
                }
                return None;
            }
            let active = d > 0 && d <= config.r_max && wn > 1e-15;
            if active && wn > new_max_w {
                new_max_w = wn;
            }
            self.undo_buf
                .push((cid, self.weights[cu], self.degs[cu], self.is_active[cu]));
            let nw = if active { w } else { ZERO };
            let nd = if active { d as u8 } else { 0 };
            self.weights[cu] = nw;
            self.degs[cu] = nd;
            self.is_active[cu] = active;
            updates.push((cid, nw, nd, active));
        }

        accumulate_ursell_impl(
            topo,
            &self.touched_buf,
            &self.is_touched,
            true,
            &self.weights,
            &self.degs,
            &self.is_active,
            new_max_w,
            config.r_max,
            4,
            usize::MAX,
            1.0,
            &mut self.excl_flag,
            &mut self.mark1,
            &mut self.mark2,
            &mut self.stamp1,
            &mut self.stamp2,
            &mut self.excluded_buf,
            &mut new_coeffs,
        );

        for &(ucid, ow, od, oa) in &self.undo_buf {
            let ucu = ucid as usize;
            self.weights[ucu] = ow;
            self.degs[ucu] = od;
            self.is_active[ucu] = oa;
        }
        for &tcid in &self.touched_buf {
            self.is_touched[tcid as usize] = false;
        }

        Some(LocalDiffProposal {
            new_w0_prod,
            new_w0_local,
            updates,
            new_coeffs,
            new_max_w,
        })
    }

    pub fn commit_diff(&mut self, proposal: &LocalDiffProposal, new_s_in: &[u8], new_tau: &[u8]) {
        self.log_w0_prod = proposal.new_w0_prod;
        for &(q, w, inv) in &proposal.new_w0_local {
            self.w0[q] = w;
            self.w0_inv[q] = inv;
            self.tau[q] = new_tau[q];
        }
        self.s_in.copy_from_slice(new_s_in);
        for &(cid, w, d, act) in &proposal.updates {
            let cu = cid as usize;
            self.weights[cu] = w;
            self.degs[cu] = d;
            self.is_active[cu] = act;
        }
        self.max_w = proposal.new_max_w;
        self.coeffs.copy_from_slice(&proposal.new_coeffs);
    }
}

#[derive(Debug, Clone)]
pub(crate) struct LocalDiffProposal {
    pub new_w0_prod: ScaledComplex,
    pub new_w0_local: SmallVec<[(usize, Complex64, Complex64); 16]>,
    pub updates: Vec<(u32, Complex64, u8, bool)>,
    pub new_coeffs: Vec<Complex64>,
    pub new_max_w: f64,
}

fn has_core_variable(
    code: &StabilizerCode,
    noise: &CoherentRoundNoise,
    w0_inv: &[Complex64],
    tau: &[u8],
    rho_thresh: f64,
) -> bool {
    for a in 0..code.m_full {
        let mut rho = 1.0f64;
        let mut deg = 0isize;
        for &(q, cp) in &code.check_qubits[a] {
            let np = PAULI_MUL_OP[cp as usize][tau[q] as usize];
            rho *= noise.u_pauli[q][np as usize].norm() * w0_inv[q].norm();
            deg += isize::from(np != PAULI_I) - isize::from(tau[q] != PAULI_I);
        }
        if rho > rho_thresh || deg <= 0 {
            return true;
        }
    }
    for b in &noise.bonds {
        if b.cos_half.abs() < 1e-3 {
            return true;
        }
        let nu = PAULI_MUL_OP[tau[b.u] as usize][b.pauli_u as usize];
        let nv = PAULI_MUL_OP[tau[b.v] as usize][b.pauli_v as usize];
        let rho = b.kappa.norm()
            * noise.u_pauli[b.u][nu as usize].norm()
            * w0_inv[b.u].norm()
            * noise.u_pauli[b.v][nv as usize].norm()
            * w0_inv[b.v].norm();
        let deg = 1isize
            + (isize::from(nu != PAULI_I) - isize::from(tau[b.u] != PAULI_I))
            + (isize::from(nv != PAULI_I) - isize::from(tau[b.v] != PAULI_I));
        if rho > rho_thresh || deg <= 0 {
            return true;
        }
    }
    false
}

#[inline]
fn eval_bulk_cluster(
    cl: &PolymerCluster,
    noise: &CoherentRoundNoise,
    w0_inv: &[Complex64],
    s_in: &[u8],
    tau: &[u8],
) -> (Complex64, usize) {
    let mut s_parity = 0u8;
    for &a in &cl.checks {
        s_parity ^= s_in[a as usize] & 1;
    }
    let sign = if (s_parity == 0) == (cl.check_sign_prod > 0) {
        1.0
    } else {
        -1.0
    };
    let mut weight = Complex64::new(sign, 0.0);
    for &e in &cl.bonds {
        weight *= noise.bonds[e as usize].kappa;
    }
    let mut deg = cl.bonds.len() as isize;
    for act in &cl.actions {
        let q = act.qubit as usize;
        let tq = tau[q];
        let p1 = PAULI_MUL_OP[act.p_chk as usize][tq as usize];
        let ph1 = PAULI_MUL_PHASE[act.p_chk as usize][tq as usize];
        let p_net = PAULI_MUL_OP[p1 as usize][act.p_bond as usize];
        let ph2 = PAULI_MUL_PHASE[p1 as usize][act.p_bond as usize];
        let total_ph = (act.phase_chk_bond + ph1 + ph2) & 3;
        let w_new = noise.u_pauli[q][p_net as usize] * I_POW[total_ph as usize];
        if w_new == ZERO {
            return (ZERO, 0);
        }
        weight *= w_new * w0_inv[q];
        deg += isize::from(p_net != PAULI_I) - isize::from(tq != PAULI_I);
    }
    (weight, deg.max(1) as usize)
}

#[inline]
fn eval_bulk_cluster_with_override(
    cl: &PolymerCluster,
    noise: &CoherentRoundNoise,
    w0_inv: &[Complex64],
    overrides: &[(usize, Complex64, Complex64)],
    s_in: &[u8],
    tau: &[u8],
) -> (Complex64, usize) {
    let mut s_parity = 0u8;
    for &a in &cl.checks {
        s_parity ^= s_in[a as usize] & 1;
    }
    let sign = if (s_parity == 0) == (cl.check_sign_prod > 0) {
        1.0
    } else {
        -1.0
    };
    let mut weight = Complex64::new(sign, 0.0);
    for &e in &cl.bonds {
        weight *= noise.bonds[e as usize].kappa;
    }
    let mut deg = cl.bonds.len() as isize;
    for act in &cl.actions {
        let q = act.qubit as usize;
        let tq = tau[q];
        let inv = overrides
            .iter()
            .find(|x| x.0 == q)
            .map_or(w0_inv[q], |x| x.2);
        let p1 = PAULI_MUL_OP[act.p_chk as usize][tq as usize];
        let ph1 = PAULI_MUL_PHASE[act.p_chk as usize][tq as usize];
        let p_net = PAULI_MUL_OP[p1 as usize][act.p_bond as usize];
        let ph2 = PAULI_MUL_PHASE[p1 as usize][act.p_bond as usize];
        let total_ph = (act.phase_chk_bond + ph1 + ph2) & 3;
        let w_new = noise.u_pauli[q][p_net as usize] * I_POW[total_ph as usize];
        if w_new == ZERO {
            return (ZERO, 0);
        }
        weight *= w_new * inv;
        deg += isize::from(p_net != PAULI_I) - isize::from(tq != PAULI_I);
    }
    (weight, deg.max(1) as usize)
}
