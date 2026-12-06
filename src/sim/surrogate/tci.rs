//! Two-site tensor cross interpolation (TCI) on periodic trigonometric grids.

use std::collections::HashSet;
use std::f64::consts::TAU;

use crate::error::{PrismError, Result};
use crate::hash::FxHashMap;

fn invalid(message: impl Into<String>) -> PrismError {
    PrismError::InvalidParameter {
        message: message.into(),
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct TtCore {
    pub(super) r_left: usize,
    pub(super) n_phys: usize,
    pub(super) r_right: usize,
    /// Row-major `(r_left * n_phys) x r_right`: `(i, s, j)` at `(i * n_phys + s) * r_right + j`.
    pub(super) data: Vec<f64>,
}

pub(super) struct TciFit {
    pub(super) cores: Vec<TtCore>,
    pub(super) oracle_calls: usize,
    pub(super) max_bond_dim: usize,
    pub(super) sweeps: usize,
    pub(super) residual: f64,
    pub(super) converged: bool,
}

pub(super) struct TciConfig {
    pub(super) tolerance: f64,
    pub(super) max_bond_dim: usize,
    pub(super) max_sweeps: usize,
    pub(super) max_oracle_calls: usize,
    pub(super) allow_unconverged: bool,
    pub(super) seed: u64,
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

/// Equidistant Dirichlet kernel weights and first derivatives on odd `n = 2 * k + 1` nodes
/// `phi_j = 2 * pi * j / n` for `j = 0..n`. For `n == 1`, writes `w = [1.0]`, `dw = [0.0]`.
#[inline]
pub(super) fn trig_weights_and_derivs(theta: f64, n: usize, w: &mut [f64], dw: &mut [f64]) {
    if n == 1 {
        w[0] = 1.0;
        dw[0] = 0.0;
        return;
    }
    let theta = theta.rem_euclid(TAU);
    let k = n / 2;
    let inv_n = 1.0 / (n as f64);
    let step = TAU * inv_n;
    for j in 0..n {
        let diff = theta - (j as f64) * step;
        let (s1, c1) = diff.sin_cos();
        let mut val = 1.0;
        let mut dval = 0.0;
        let mut s = s1;
        let mut c = c1;
        for r in 1..=k {
            val += 2.0 * c;
            dval -= 2.0 * (r as f64) * s;
            let c_next = c * c1 - s * s1;
            let s_next = s * c1 + c * s1;
            c = c_next;
            s = s_next;
        }
        w[j] = val * inv_n;
        dw[j] = dval * inv_n;
    }
}

/// Equidistant Dirichlet kernel weights only (no derivatives).
#[inline]
pub(super) fn trig_weights(theta: f64, n: usize, w: &mut [f64]) {
    if n == 1 {
        w[0] = 1.0;
        return;
    }
    let theta = theta.rem_euclid(TAU);
    let k = n / 2;
    let inv_n = 1.0 / (n as f64);
    let step = TAU * inv_n;
    for (j, w_j) in w.iter_mut().enumerate().take(n) {
        let diff = theta - (j as f64) * step;
        let (s1, c1) = diff.sin_cos();
        let mut val = 1.0;
        let mut s = s1;
        let mut c = c1;
        for _ in 1..=k {
            val += 2.0 * c;
            let c_next = c * c1 - s * s1;
            let s_next = s * c1 + c * s1;
            c = c_next;
            s = s_next;
        }
        *w_j = val * inv_n;
    }
}

/// Solve `X * P = B` for `X` (`m x r`), where `P` is `r x r` and `B` is `m x r`,
/// via Gaussian elimination with complete pivoting on `P^T * X^T = B^T`.
fn solve_right(b: &[f64], m: usize, p: &[f64], r: usize) -> Vec<f64> {
    let mut a = vec![0.0; r * r];
    for i in 0..r {
        for j in 0..r {
            a[i * r + j] = p[j * r + i];
        }
    }
    let mut rhs = vec![0.0; r * m];
    for i in 0..r {
        for col in 0..m {
            rhs[i * m + col] = b[col * r + i];
        }
    }

    let mut col_perm: Vec<usize> = (0..r).collect();
    let mut max_diag = 0.0f64;
    let mut rank = r;

    for k in 0..r {
        let mut best_val = 0.0;
        let mut best_row = k;
        let mut best_col = k;
        for i in k..r {
            for j in k..r {
                let v = a[i * r + j].abs();
                if v > best_val {
                    best_val = v;
                    best_row = i;
                    best_col = j;
                }
            }
        }
        if k == 0 {
            max_diag = best_val;
        }
        if best_val == 0.0 || best_val <= 1e-14 * max_diag {
            rank = k;
            break;
        }
        if best_row != k {
            for j in 0..r {
                a.swap(k * r + j, best_row * r + j);
            }
            for col in 0..m {
                rhs.swap(k * m + col, best_row * m + col);
            }
        }
        if best_col != k {
            for i in 0..r {
                a.swap(i * r + k, i * r + best_col);
            }
            col_perm.swap(k, best_col);
        }
        let inv_piv = 1.0 / a[k * r + k];
        for i in (k + 1)..r {
            let f = a[i * r + k] * inv_piv;
            if f == 0.0 {
                continue;
            }
            for j in (k + 1)..r {
                a[i * r + j] -= f * a[k * r + j];
            }
            for col in 0..m {
                rhs[i * m + col] -= f * rhs[k * m + col];
            }
        }
    }

    let mut y = vec![0.0; r * m];
    for k in (0..rank).rev() {
        let inv_piv = 1.0 / a[k * r + k];
        for col in 0..m {
            let mut s = rhs[k * m + col];
            for j in (k + 1)..rank {
                s -= a[k * r + j] * y[j * m + col];
            }
            y[k * m + col] = s * inv_piv;
        }
    }

    let mut x = vec![0.0; m * r];
    for i in 0..r {
        let orig_j = col_perm[i];
        for col in 0..m {
            x[col * r + orig_j] = y[i * m + col];
        }
    }
    x
}

/// Partial rank-revealing LU with complete pivoting on `mat` (`rows x cols`).
/// Returns `(pivot_rows, pivot_cols, remaining_max_abs)`.
fn prrlu(
    mat: &[f64],
    rows: usize,
    cols: usize,
    max_chi: usize,
    abs_tol: f64,
) -> (Vec<usize>, Vec<usize>, f64) {
    let mut rem = mat.to_vec();
    let mut used_r = vec![false; rows];
    let mut used_c = vec![false; cols];
    let mut piv_r = Vec::new();
    let mut piv_c = Vec::new();
    let mut piv_col_vals = vec![0.0; rows];
    let mut piv_row_vals = vec![0.0; cols];
    let limit = rows.min(cols).min(max_chi);
    let mut first_piv = 0.0f64;

    for step in 0..limit {
        let mut best_val = 0.0;
        let mut br = 0;
        let mut bc = 0;
        for (i, &u_r) in used_r.iter().enumerate() {
            if u_r {
                continue;
            }
            let row_off = i * cols;
            for (j, &u_c) in used_c.iter().enumerate() {
                if u_c {
                    continue;
                }
                let v = rem[row_off + j].abs();
                if v > best_val {
                    best_val = v;
                    br = i;
                    bc = j;
                }
            }
        }
        if step == 0 {
            first_piv = best_val;
        }
        if step > 0 && (best_val <= abs_tol || best_val <= 1e-14 * first_piv) {
            break;
        }
        if best_val == 0.0 {
            if step == 0 {
                piv_r.push(0);
                piv_c.push(0);
            }
            break;
        }
        used_r[br] = true;
        used_c[bc] = true;
        piv_r.push(br);
        piv_c.push(bc);

        let inv_piv = 1.0 / rem[br * cols + bc];
        for i in 0..rows {
            piv_col_vals[i] = if used_r[i] {
                0.0
            } else {
                rem[i * cols + bc] * inv_piv
            };
        }
        for j in 0..cols {
            piv_row_vals[j] = if used_c[j] { 0.0 } else { rem[br * cols + j] };
        }
        for i in 0..rows {
            if used_r[i] || piv_col_vals[i] == 0.0 {
                continue;
            }
            let c_i = piv_col_vals[i];
            let row_off = i * cols;
            for j in 0..cols {
                if !used_c[j] {
                    rem[row_off + j] -= c_i * piv_row_vals[j];
                }
            }
        }
    }

    let mut rem_err = 0.0;
    for (i, &u_r) in used_r.iter().enumerate() {
        if u_r {
            continue;
        }
        let row_off = i * cols;
        for (j, &u_c) in used_c.iter().enumerate() {
            if !u_c {
                let v = rem[row_off + j].abs();
                if v > rem_err {
                    rem_err = v;
                }
            }
        }
    }
    (piv_r, piv_c, rem_err)
}

fn eval_grid_point(cores: &[TtCore], idx: &[u16]) -> f64 {
    let mut cur = vec![1.0f64];
    let mut next = Vec::new();
    for (core, &s) in cores.iter().zip(idx) {
        let s = usize::from(s);
        next.clear();
        next.resize(core.r_right, 0.0);
        for (i, &ci) in cur.iter().enumerate() {
            let off = (i * core.n_phys + s) * core.r_right;
            let row = &core.data[off..off + core.r_right];
            for (dst, &g) in next.iter_mut().zip(row) {
                *dst += ci * g;
            }
        }
        std::mem::swap(&mut cur, &mut next);
    }
    cur[0]
}

struct CachedOracle<'a, F> {
    dims: &'a [usize],
    max_calls: usize,
    cache: FxHashMap<Vec<u16>, f64>,
    global_scale: f64,
    eval_batch: F,
}

impl<'a, F> CachedOracle<'a, F>
where
    F: FnMut(&[Vec<f64>]) -> Result<Vec<f64>>,
{
    fn new(dims: &'a [usize], max_calls: usize, eval_batch: F) -> Self {
        Self {
            dims,
            max_calls,
            cache: FxHashMap::default(),
            global_scale: 0.0,
            eval_batch,
        }
    }

    fn query_batch(&mut self, indices: &[Vec<u16>]) -> Result<Vec<f64>> {
        let mut missing: Vec<Vec<u16>> = Vec::new();
        let mut seen: HashSet<&[u16]> = HashSet::new();
        for idx in indices {
            if !self.cache.contains_key(idx) && seen.insert(idx.as_slice()) {
                missing.push(idx.clone());
            }
        }
        if !missing.is_empty() {
            let projected = self.cache.len().saturating_add(missing.len());
            if projected > self.max_calls {
                return Err(invalid(format!(
                    "surrogate compilation needs {projected} oracle calls, exceeding \
                     max_oracle_calls ({})",
                    self.max_calls
                )));
            }
            let angles: Vec<Vec<f64>> = missing
                .iter()
                .map(|pt| {
                    pt.iter()
                        .enumerate()
                        .map(|(k, &j)| {
                            if self.dims[k] <= 1 {
                                0.0
                            } else {
                                f64::from(j) * TAU / (self.dims[k] as f64)
                            }
                        })
                        .collect()
                })
                .collect();
            let vals = (self.eval_batch)(&angles)?;
            if vals.len() != missing.len() {
                return Err(invalid(format!(
                    "surrogate oracle returned {} values for {} grid points",
                    vals.len(),
                    missing.len()
                )));
            }
            for (pt, val) in missing.into_iter().zip(vals) {
                if !val.is_finite() {
                    return Err(invalid(format!(
                        "surrogate oracle returned a value that is not finite: {val}"
                    )));
                }
                self.global_scale = self.global_scale.max(val.abs());
                self.cache.insert(pt, val);
            }
        }
        Ok(indices.iter().map(|pt| self.cache[pt]).collect())
    }
}

fn assemble_cores<F>(
    dims: &[usize],
    i_sets: &[Vec<Vec<u16>>],
    j_sets: &[Vec<Vec<u16>>],
    oracle: &mut CachedOracle<'_, F>,
) -> Result<(Vec<TtCore>, usize)>
where
    F: FnMut(&[Vec<f64>]) -> Result<Vec<f64>>,
{
    let d = dims.len();
    let mut cores = Vec::with_capacity(d);
    let mut max_bond = 1usize;

    for k in 0..d {
        let r_l = i_sets[k].len();
        let n_k = dims[k];
        let r_r = j_sets[k + 1].len();
        max_bond = max_bond.max(r_l).max(r_r);

        let mut t_pts = Vec::with_capacity(r_l * n_k * r_r);
        for pref in &i_sets[k] {
            for s in 0..n_k {
                for suff in &j_sets[k + 1] {
                    let mut pt = Vec::with_capacity(d);
                    pt.extend_from_slice(pref);
                    pt.push(s as u16);
                    pt.extend_from_slice(suff);
                    t_pts.push(pt);
                }
            }
        }
        let t_k = oracle.query_batch(&t_pts)?;

        let data = if k + 1 < d {
            debug_assert_eq!(i_sets[k + 1].len(), r_r);
            let mut p_pts = Vec::with_capacity(r_r * r_r);
            for pref in &i_sets[k + 1] {
                for suff in &j_sets[k + 1] {
                    let mut pt = Vec::with_capacity(d);
                    pt.extend_from_slice(pref);
                    pt.extend_from_slice(suff);
                    p_pts.push(pt);
                }
            }
            let p_mat = oracle.query_batch(&p_pts)?;
            solve_right(&t_k, r_l * n_k, &p_mat, r_r)
        } else {
            t_k
        };

        cores.push(TtCore {
            r_left: r_l,
            n_phys: n_k,
            r_right: r_r,
            data,
        });
    }

    Ok((cores, max_bond))
}

fn push_unique_pivot(set: &mut Vec<Vec<u16>>, cand: Vec<u16>, cap: usize) {
    if set.len() < cap && !set.contains(&cand) {
        set.push(cand);
    }
}

/// Fit a periodic tensor train on `dims` (in TT site order) via two-site TCI.
pub(super) fn fit_tci<F>(dims: &[usize], cfg: &TciConfig, mut eval_batch: F) -> Result<TciFit>
where
    F: FnMut(&[Vec<f64>]) -> Result<Vec<f64>>,
{
    let d = dims.len();
    if d == 0 {
        if cfg.max_oracle_calls == 0 {
            return Err(invalid("max_oracle_calls must be at least 1"));
        }
        let vals = eval_batch(&[Vec::new()])?;
        if vals.len() != 1 || !vals[0].is_finite() {
            return Err(invalid(format!(
                "surrogate oracle returned invalid values for constant circuit (len={})",
                vals.len()
            )));
        }
        return Ok(TciFit {
            cores: vec![TtCore {
                r_left: 1,
                n_phys: 1,
                r_right: 1,
                data: vec![vals[0]],
            }],
            oracle_calls: 1,
            max_bond_dim: 1,
            sweeps: 0,
            residual: 0.0,
            converged: true,
        });
    }
    if d == 1 {
        let n0 = dims[0];
        if n0 > cfg.max_oracle_calls {
            return Err(invalid(format!(
                "1D surrogate needs {n0} oracle calls, exceeding max_oracle_calls ({})",
                cfg.max_oracle_calls
            )));
        }
        let angles: Vec<Vec<f64>> = (0..n0)
            .map(|j| {
                vec![if n0 <= 1 {
                    0.0
                } else {
                    (j as f64) * TAU / (n0 as f64)
                }]
            })
            .collect();
        let vals = eval_batch(&angles)?;
        if vals.len() != n0 || vals.iter().any(|v| !v.is_finite()) {
            return Err(invalid(
                "surrogate oracle returned invalid values on 1D grid",
            ));
        }
        return Ok(TciFit {
            cores: vec![TtCore {
                r_left: 1,
                n_phys: n0,
                r_right: 1,
                data: vals,
            }],
            oracle_calls: n0,
            max_bond_dim: 1,
            sweeps: 0,
            residual: 0.0,
            converged: true,
        });
    }

    let mut oracle = CachedOracle::new(dims, cfg.max_oracle_calls, eval_batch);
    let mut rng = SplitMix64::new(cfg.seed);

    let init_count = 16usize.min(cfg.max_oracle_calls);
    let mut init_pts: Vec<Vec<u16>> = Vec::with_capacity(init_count);
    for _ in 0..init_count {
        let pt: Vec<u16> = dims
            .iter()
            .map(|&n| (rng.next_u64() % (n as u64)) as u16)
            .collect();
        init_pts.push(pt);
    }
    let init_vals = oracle.query_batch(&init_pts)?;
    let best_init = init_vals
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
        .map(|(i, _)| i)
        .unwrap_or(0);
    let seed_pt = init_pts[best_init].clone();

    let mut i_sets: Vec<Vec<Vec<u16>>> = vec![Vec::new(); d + 1];
    let mut j_sets: Vec<Vec<Vec<u16>>> = vec![Vec::new(); d + 1];
    i_sets[0].push(Vec::new());
    j_sets[d].push(Vec::new());
    for k in 1..d {
        i_sets[k].push(seed_pt[..k].to_vec());
        j_sets[k].push(seed_pt[k..].to_vec());
    }

    let mut sweeps_run = 0usize;
    let mut sweep_residual = f64::INFINITY;
    let mut prev_ranks: Vec<usize> = vec![0; d + 1];
    let mut injections = 0usize;
    let mut cached_assembly: Option<(Vec<TtCore>, usize)> = None;

    let bonds: Vec<usize> = (0..(d - 1)).chain((0..(d - 2)).rev()).collect();

    loop {
        if sweeps_run >= cfg.max_sweeps {
            break;
        }
        sweeps_run += 1;
        cached_assembly = None;
        let mut sweep_max_err = 0.0f64;

        for &b in &bonds {
            let r_l = i_sets[b].len();
            let n_l = dims[b];
            let n_r = dims[b + 1];
            let r_r = j_sets[b + 2].len();
            let rows = r_l * n_l;
            let cols = n_r * r_r;

            let mut grid_pts = Vec::with_capacity(rows * cols);
            for pref in &i_sets[b] {
                for sl in 0..n_l {
                    for sr in 0..n_r {
                        for suff in &j_sets[b + 2] {
                            let mut pt = Vec::with_capacity(d);
                            pt.extend_from_slice(pref);
                            pt.push(sl as u16);
                            pt.push(sr as u16);
                            pt.extend_from_slice(suff);
                            grid_pts.push(pt);
                        }
                    }
                }
            }
            let pi = oracle.query_batch(&grid_pts)?;
            let scale = oracle.global_scale.max(1.0);
            let abs_tol = cfg.tolerance * scale;
            let (piv_r, piv_c, rem_err) = prrlu(&pi, rows, cols, cfg.max_bond_dim, abs_tol);
            sweep_max_err = sweep_max_err.max(rem_err / scale);

            let mut new_i = Vec::with_capacity(piv_r.len());
            for p in piv_r {
                let i = p / n_l;
                let sl = (p % n_l) as u16;
                let mut pref = i_sets[b][i].clone();
                pref.push(sl);
                new_i.push(pref);
            }
            let mut new_j = Vec::with_capacity(piv_c.len());
            for q in piv_c {
                let sr = (q / r_r) as u16;
                let j = q % r_r;
                let mut suff = Vec::with_capacity(1 + j_sets[b + 2][j].len());
                suff.push(sr);
                suff.extend_from_slice(&j_sets[b + 2][j]);
                new_j.push(suff);
            }
            i_sets[b + 1] = new_i;
            j_sets[b + 1] = new_j;
        }

        sweep_residual = sweep_max_err;
        let ranks: Vec<usize> = i_sets.iter().map(|v| v.len()).collect();
        if sweeps_run >= 2 && sweep_residual <= cfg.tolerance && ranks == prev_ranks {
            // Probe initial random points to catch isolated symmetry islands before declaring
            // convergence; inject the worst missed point if sweeps remain.
            let (probe_cores, probe_max_bond) =
                assemble_cores(dims, &i_sets, &j_sets, &mut oracle)?;
            let scale = oracle.global_scale.max(1.0);
            let mut worst_err = 0.0f64;
            let mut worst_idx = None;
            for (idx, (pt, &exact)) in init_pts.iter().zip(&init_vals).enumerate() {
                let pred = eval_grid_point(&probe_cores, pt);
                let rel = (pred - exact).abs() / scale;
                if rel > worst_err {
                    worst_err = rel;
                    worst_idx = Some(idx);
                }
            }
            sweep_residual = sweep_residual.max(worst_err);
            if sweep_residual <= cfg.tolerance {
                cached_assembly = Some((probe_cores, probe_max_bond));
                break;
            }
            if injections < 2
                && sweeps_run < cfg.max_sweeps
                && let Some(idx) = worst_idx
            {
                injections += 1;
                let pt = &init_pts[idx];
                for k in 1..d {
                    push_unique_pivot(&mut i_sets[k], pt[..k].to_vec(), cfg.max_bond_dim);
                    push_unique_pivot(&mut j_sets[k], pt[k..].to_vec(), cfg.max_bond_dim);
                }
                prev_ranks.clear();
                continue;
            }
            cached_assembly = Some((probe_cores, probe_max_bond));
            break;
        }
        prev_ranks = ranks;
    }

    let (cores, max_bond_dim) = match cached_assembly {
        Some(pair) => pair,
        None => assemble_cores(dims, &i_sets, &j_sets, &mut oracle)?,
    };

    // Verify against cached initial random points plus fresh holdout points when budget
    // allows, so missed symmetry islands show up in the reported residual.
    let scale = oracle.global_scale.max(1.0);
    let mut holdout_err = 0.0f64;
    for (pt, &exact) in init_pts.iter().zip(&init_vals) {
        let pred = eval_grid_point(&cores, pt);
        holdout_err = holdout_err.max((pred - exact).abs() / scale);
    }
    let remaining_budget = cfg.max_oracle_calls.saturating_sub(oracle.cache.len());
    let extra_probes = 8usize.min(remaining_budget);
    if extra_probes > 0 {
        let probe_pts: Vec<Vec<u16>> = (0..extra_probes)
            .map(|_| {
                dims.iter()
                    .map(|&n| (rng.next_u64() % (n as u64)) as u16)
                    .collect()
            })
            .collect();
        let probe_vals = oracle.query_batch(&probe_pts)?;
        let scale = oracle.global_scale.max(1.0);
        for (pt, exact) in probe_pts.iter().zip(probe_vals) {
            let pred = eval_grid_point(&cores, pt);
            holdout_err = holdout_err.max((pred - exact).abs() / scale);
        }
    }

    let residual = sweep_residual.max(holdout_err);
    let converged = residual <= cfg.tolerance;
    if !converged && !cfg.allow_unconverged {
        return Err(invalid(format!(
            "trigonometric surrogate did not reach tolerance {:.3e} within max_bond_dim={} \
             and max_sweeps={} (final residual {:.3e} after {} oracle calls); raise \
             max_bond_dim/max_sweeps or set with_allow_unconverged(true)",
            cfg.tolerance,
            cfg.max_bond_dim,
            cfg.max_sweeps,
            residual,
            oracle.cache.len()
        )));
    }

    Ok(TciFit {
        cores,
        oracle_calls: oracle.cache.len(),
        max_bond_dim,
        sweeps: sweeps_run,
        residual,
        converged,
    })
}
