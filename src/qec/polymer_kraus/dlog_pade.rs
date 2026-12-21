//! SVD-regularized Dlog-Pade resurgence after factoring leading zeros, with
//! Gonnet-Guttel-Trefethen Froissart doublet elimination, closed-form pole-residue
//! integration, and certified truncated Ursell fallback inside the Kotecky-Preiss
//! convergence disc.

use num_complex::Complex64;

use crate::backend::tensor_linalg::SvdWorkspace;
#[cfg(feature = "parallel")]
use crate::backend::tensor_linalg::svd_faer_into_par;
#[cfg(not(feature = "parallel"))]
use crate::backend::tensor_linalg::svd_with_workspace_seq;

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
const ONE: Complex64 = Complex64::new(1.0, 0.0);

const SVD_DROP_REL_TOL: f64 = 1e-12;
const SERIES_ZERO_REL_TOL: f64 = 1e-14;
const GENUINE_POLE_RES_MIN: f64 = 0.05;
/// Maximum certified Ursell remainder accepted when falling back from a failed Pade fit.
pub(crate) const URSELL_FALLBACK_TOL: f64 = 0.05;

/// Output of SVD Dlog-Pade resurgence on `F(g) = sum_{r=1}^R f_r g^r`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct DlogPadeResult {
    pub value: Complex64,
    pub delta_pade: f64,
    pub d_ly: f64,
    #[cfg_attr(not(test), allow(dead_code))]
    pub r0: usize,
    #[cfg_attr(not(test), allow(dead_code))]
    pub d_step: usize,
    #[cfg_attr(not(test), allow(dead_code))]
    pub ursell_fallback: bool,
    pub pole_on_contour: bool,
}

#[derive(Default)]
pub(crate) struct DlogPadeScratch {
    svd_ws: SvdWorkspace<Complex64>,
    toeplitz: Vec<Complex64>,
    h: Vec<Complex64>,
    a_poly: Vec<Complex64>,
    b_poly: Vec<Complex64>,
    q_poly: Vec<Complex64>,
    r_poly: Vec<Complex64>,
    roots: Vec<Complex64>,
}

/// Conservative geometric remainder bound on `sum_{r > R} |f_r|` inside the Kotecky-Preiss
/// convergence disc (`kappa_kp < 1.0`).
///
/// Uses both `kappa_kp` and the empirical upper-tail stride ratio across `coeffs` so
/// parity zeros, single-term cancellations, and non-decaying tails cannot understate
/// the omitted series tail. Returns `INFINITY` whenever `kappa_kp >= 1.0` or the empirical
/// tail ratio is `>= 1.0`.
pub(crate) fn certified_ursell_remainder(
    coeffs: &[Complex64],
    r0: usize,
    d_step: usize,
    n_u: usize,
    kappa_kp: f64,
    f_inf: f64,
) -> f64 {
    if !kappa_kp.is_finite() || kappa_kp >= 1.0 || f_inf == 0.0 || !f_inf.is_finite() {
        return f64::INFINITY;
    }
    let kp = kappa_kp.max(0.0);
    let nz_floor = SERIES_ZERO_REL_TOL * f_inf;
    let t_at = |j: usize| -> f64 { coeffs[r0 + j * d_step].norm() };
    let t0 = t_at(0);
    let t_last = t_at(n_u);

    let mut q = kp;
    if n_u >= 1 {
        let t_prev = t_at(n_u - 1);
        if t_last > nz_floor && t_prev > nz_floor {
            let ratio_last = t_last / t_prev;
            if ratio_last > q {
                q = ratio_last;
            }
        }
        if t_last > nz_floor && t0 > nz_floor {
            let ratio_geo = (t_last / t0).powf(1.0 / (n_u as f64));
            if ratio_geo > q {
                q = ratio_geo;
            }
        }
    }

    if !q.is_finite() || q >= 1.0 {
        return f64::INFINITY;
    }

    // Majorize the first omitted stride `n_u + 1` from the last three stride positions so
    // accidental cancellation at `n_u` cannot collapse the bound to zero.
    let start_k = n_u.saturating_sub(2);
    let mut lead_tail = 0.0f64;
    for k in start_k..=n_u {
        let step_gap = (n_u + 1 - k) as i32;
        let est = t_at(k) * q.powi(step_gap);
        if est > lead_tail {
            lead_tail = est;
        }
    }
    let rem = lead_tail / (1.0 - q);
    if rem.is_finite() { rem } else { f64::INFINITY }
}

/// Evaluate `F(1)` from truncated Ursell log-series `coeffs[r]` (`r = 1..=R`).
///
/// When `kappa_kp < 0.05` and `!force_pade`, takes the direct Ursell fast path with its
/// certified remainder bound. When all Pade orders fail (or produce a spurious contour
/// artifact) inside `kappa_kp < 1.0`, falls back to the truncated Ursell series carrying
/// [`certified_ursell_remainder`]; outside `kappa_kp < 1.0` or when the remainder exceeds
/// [`URSELL_FALLBACK_TOL`], breakdown is certified explicitly.
pub(crate) fn eval_dlog_pade(
    coeffs: &[Complex64],
    kappa_kp: f64,
    force_pade: bool,
    scratch: &mut DlogPadeScratch,
) -> DlogPadeResult {
    let r_max = coeffs.len().saturating_sub(1);
    if r_max == 0 {
        return DlogPadeResult {
            value: ZERO,
            delta_pade: 0.0,
            d_ly: f64::INFINITY,
            r0: 0,
            d_step: 1,
            ursell_fallback: false,
            pole_on_contour: false,
        };
    }

    let mut f_inf = 0.0f64;
    let mut direct_sum = ZERO;
    for &c in coeffs.iter().skip(1) {
        let a = c.norm();
        if !a.is_finite() {
            return DlogPadeResult {
                value: ZERO,
                delta_pade: f64::INFINITY,
                d_ly: 0.0,
                r0: 1,
                d_step: 1,
                ursell_fallback: false,
                pole_on_contour: true,
            };
        }
        if a > f_inf {
            f_inf = a;
        }
        direct_sum += c;
    }

    if f_inf == 0.0 {
        return DlogPadeResult {
            value: ZERO,
            delta_pade: 0.0,
            d_ly: f64::INFINITY,
            r0: 0,
            d_step: 1,
            ursell_fallback: false,
            pole_on_contour: false,
        };
    }

    let cutoff = SERIES_ZERO_REL_TOL * f_inf;
    let mut r0 = 0usize;
    let mut d_step = 0usize;
    for (r, &c) in coeffs.iter().enumerate().skip(1) {
        if c.norm() > cutoff {
            if r0 == 0 {
                r0 = r;
            } else {
                d_step = gcd_usize(d_step, r - r0);
            }
        }
    }
    if d_step == 0 {
        return DlogPadeResult {
            value: coeffs[r0],
            delta_pade: 0.0,
            d_ly: f64::INFINITY,
            r0,
            d_step: 1,
            ursell_fallback: false,
            pole_on_contour: false,
        };
    }

    let n_u = (r_max - r0) / d_step;

    if !force_pade && kappa_kp < 0.05 {
        let rem = certified_ursell_remainder(coeffs, r0, d_step, n_u, kappa_kp, f_inf);
        return DlogPadeResult {
            value: direct_sum,
            delta_pade: rem,
            d_ly: f64::INFINITY,
            r0,
            d_step,
            ursell_fallback: false,
            pole_on_contour: false,
        };
    }

    scratch.h.clear();
    for j in 0..=n_u {
        let deg = r0 + j * d_step;
        scratch.h.push(coeffs[deg] * (deg as f64));
    }
    if n_u < 2 {
        let rem = certified_ursell_remainder(coeffs, r0, d_step, n_u, kappa_kp, f_inf);
        let finite_ok = rem.is_finite() && rem <= URSELL_FALLBACK_TOL;
        return DlogPadeResult {
            value: direct_sum,
            delta_pade: rem,
            d_ly: if finite_ok { f64::INFINITY } else { 0.0 },
            r0,
            d_step,
            ursell_fallback: true,
            pole_on_contour: !finite_ok,
        };
    }

    let mut orders: [(usize, usize); 3] = [(0, 0); 3];
    let n_orders = if d_step == 1 && n_u >= 9 {
        orders[0] = (4, 5);
        orders[1] = (5, 4);
        orders[2] = (4, 4);
        3
    } else if n_u.is_multiple_of(2) && n_u >= 4 {
        let half = n_u / 2;
        orders[0] = (half, half);
        orders[1] = (half, half - 1);
        orders[2] = (half - 1, half);
        3
    } else {
        let l0 = n_u / 2;
        let m0 = n_u - l0;
        let l1 = m0;
        let m1 = l0;
        let d_min = l0.min(m0);
        orders[0] = (l0, m0);
        let mut cnt = 1;
        if (l1, m1) != (l0, m0) {
            orders[cnt] = (l1, m1);
            cnt += 1;
        }
        if (d_min, d_min) != orders[0] && (cnt < 2 || (d_min, d_min) != orders[1]) && d_min >= 1 {
            orders[cnt] = (d_min, d_min);
            cnt += 1;
        }
        cnt
    };

    let h_copy = scratch.h.clone();
    let mut vals = [ZERO; 3];
    let mut valid_count = 0usize;
    let mut min_d_ly = f64::INFINITY;
    let mut any_genuine_contour_pole = false;
    let mut rejected_min_d_ly = f64::INFINITY;

    for &(l_ord, m_ord) in orders.iter().take(n_orders) {
        if let Some((val, d_ly, contour_hit)) =
            fit_and_integrate_pade(&h_copy, r0, d_step, l_ord, m_ord, scratch)
        {
            let sane_mag = val.re.is_finite()
                && val.im.is_finite()
                && val.re.abs() <= 80.0
                && val.im.abs() <= 80.0;
            if sane_mag {
                vals[valid_count] = val;
                valid_count += 1;
                if d_ly < min_d_ly {
                    min_d_ly = d_ly;
                }
                any_genuine_contour_pole |= contour_hit;
            } else if d_ly < rejected_min_d_ly {
                rejected_min_d_ly = d_ly;
            }
        }
    }

    let safe_direct = if direct_sum.re.is_finite()
        && direct_sum.im.is_finite()
        && direct_sum.re.abs() <= 80.0
        && direct_sum.im.abs() <= 80.0
    {
        Some(direct_sum)
    } else {
        None
    };

    if valid_count == 0 {
        if kappa_kp < 1.0
            && let Some(val) = safe_direct
        {
            let rem = certified_ursell_remainder(coeffs, r0, d_step, n_u, kappa_kp, f_inf);
            if rem.is_finite() && rem <= URSELL_FALLBACK_TOL {
                // Inside kappa_KP < 1, the cluster expansion is provably zero-free on |g| <= 1;
                // failed Pade fits are numerical artifacts and `rem` certifies truncation error.
                return DlogPadeResult {
                    value: val,
                    delta_pade: rem,
                    d_ly: f64::INFINITY,
                    r0,
                    d_step,
                    ursell_fallback: true,
                    pole_on_contour: false,
                };
            }
            return DlogPadeResult {
                value: val,
                delta_pade: rem,
                d_ly: rejected_min_d_ly.min(0.0),
                r0,
                d_step,
                ursell_fallback: true,
                pole_on_contour: true,
            };
        }
        return DlogPadeResult {
            value: safe_direct.unwrap_or(ZERO),
            delta_pade: f64::INFINITY,
            d_ly: rejected_min_d_ly.min(0.0),
            r0,
            d_step,
            ursell_fallback: false,
            pole_on_contour: true,
        };
    }

    let mut delta_pade = 0.0f64;
    for i in 0..valid_count {
        for j in (i + 1)..valid_count {
            let diff = (vals[i] - vals[j]).norm();
            if diff > delta_pade {
                delta_pade = diff;
            }
        }
    }

    let value = if valid_count == 3 {
        let d0 = (vals[0] - vals[1]).norm() + (vals[0] - vals[2]).norm();
        let d1 = (vals[1] - vals[0]).norm() + (vals[1] - vals[2]).norm();
        let d2 = (vals[2] - vals[0]).norm() + (vals[2] - vals[1]).norm();
        if d0 <= d1 && d0 <= d2 {
            vals[0]
        } else if d1 <= d2 {
            vals[1]
        } else {
            vals[2]
        }
    } else {
        vals[0]
    };

    // Inside kappa_KP < 1, if a partial Pade family suffers a spurious Froissart spread or
    // contour pole (or dropped to a single surviving order) while the certified Ursell
    // remainder is strictly tighter and within tolerance, take the certified Ursell value.
    let pade_degraded = valid_count == 1
        || any_genuine_contour_pole
        || delta_pade > URSELL_FALLBACK_TOL
        || min_d_ly < 0.15;
    if kappa_kp < 1.0
        && pade_degraded
        && let Some(direct_val) = safe_direct
    {
        let rem = certified_ursell_remainder(coeffs, r0, d_step, n_u, kappa_kp, f_inf);
        if rem.is_finite()
            && rem <= URSELL_FALLBACK_TOL
            && (any_genuine_contour_pole || valid_count == 1 || min_d_ly < 0.15 || rem < delta_pade)
        {
            return DlogPadeResult {
                value: direct_val,
                delta_pade: rem,
                d_ly: f64::INFINITY,
                r0,
                d_step,
                ursell_fallback: true,
                pole_on_contour: false,
            };
        }
    }

    DlogPadeResult {
        value,
        delta_pade,
        d_ly: min_d_ly,
        r0,
        d_step,
        ursell_fallback: false,
        pole_on_contour: any_genuine_contour_pole,
    }
}

/// Fit SVD-regularized `[L/M]_H(u)` and integrate `int_0^1 g^{r0 - 1} [L/M]_H(g^{d_step}) dg`.
fn fit_and_integrate_pade(
    h: &[Complex64],
    r0: usize,
    d_step: usize,
    l_req: usize,
    m_req: usize,
    scratch: &mut DlogPadeScratch,
) -> Option<(Complex64, f64, bool)> {
    let mut l_eff = l_req;
    let mut m_eff = m_req;
    debug_assert!(l_eff + m_eff < h.len());

    let h_norm2 = h.iter().map(|c| c.norm_sqr()).sum::<f64>().sqrt();
    if h_norm2 == 0.0 || !h_norm2.is_finite() {
        return Some((ZERO, f64::INFINITY, false));
    }
    let svd_tol = SVD_DROP_REL_TOL * h_norm2;

    loop {
        if m_eff == 0 {
            scratch.a_poly.clear();
            scratch.a_poly.extend_from_slice(&h[..=l_eff]);
            scratch.b_poly.clear();
            scratch.b_poly.push(ONE);
            break;
        }
        let rows = m_eff;
        let cols = m_eff + 1;
        scratch.toeplitz.clear();
        scratch.toeplitz.resize(rows * cols, ZERO);
        for c in 0..cols {
            for r in 0..rows {
                let idx = l_eff + 1 + r;
                if idx >= c && (idx - c) < h.len() {
                    scratch.toeplitz[c * rows + r] = h[idx - c];
                }
            }
        }

        compute_svd_seq(&mut scratch.svd_ws, &scratch.toeplitz, rows, cols);
        let sv = &scratch.svd_ws.result.s;
        let rank = sv.iter().filter(|&&s| s > svd_tol).count();
        if rank < m_eff {
            let drop = m_eff - rank;
            m_eff = rank;
            l_eff = l_eff.saturating_sub(drop);
            continue;
        }

        let b_vec = right_null_vector_from_vt(&scratch.svd_ws.result.vt, rows, cols)?;
        scratch.b_poly.clear();
        scratch.b_poly.extend_from_slice(&b_vec);

        while scratch.b_poly.len() > 1 && scratch.b_poly.last()?.norm() <= SVD_DROP_REL_TOL {
            scratch.b_poly.pop();
        }
        scratch.a_poly.clear();
        scratch.a_poly.resize(l_eff + 1, ZERO);
        for j in 0..=l_eff {
            let mut acc = ZERO;
            let k_max = j.min(scratch.b_poly.len() - 1);
            for k in 0..=k_max {
                acc += h[j - k] * scratch.b_poly[k];
            }
            scratch.a_poly[j] = acc;
        }
        let mut lead_zeros = 0usize;
        while lead_zeros + 1 < scratch.b_poly.len()
            && scratch.b_poly[lead_zeros].norm() <= SVD_DROP_REL_TOL
            && lead_zeros < scratch.a_poly.len()
            && scratch.a_poly[lead_zeros].norm() <= svd_tol
        {
            lead_zeros += 1;
        }
        if lead_zeros > 0 {
            scratch.b_poly.drain(0..lead_zeros);
            scratch.a_poly.drain(0..lead_zeros);
        }
        while scratch.a_poly.len() > 1 && scratch.a_poly.last()?.norm() <= svd_tol {
            scratch.a_poly.pop();
        }
        break;
    }

    let deg_b = scratch.b_poly.len() - 1;
    if deg_b == 0 {
        let b0 = scratch.b_poly[0];
        if b0.norm() == 0.0 {
            return None;
        }
        let mut val = ZERO;
        for (j, &aj) in scratch.a_poly.iter().enumerate() {
            val += (aj / b0) / ((r0 + j * d_step) as f64);
        }
        return Some((val, f64::INFINITY, false));
    }

    let b_lead = scratch.b_poly[deg_b];
    if b_lead.norm() == 0.0 || !b_lead.norm().is_finite() {
        return None;
    }
    for c in &mut scratch.a_poly {
        *c /= b_lead;
    }
    for c in &mut scratch.b_poly {
        *c /= b_lead;
    }

    poly_divmod(
        &scratch.a_poly,
        &scratch.b_poly,
        &mut scratch.q_poly,
        &mut scratch.r_poly,
    );

    let mut integral = ZERO;
    for (j, &qj) in scratch.q_poly.iter().enumerate() {
        integral += qj / ((r0 + j * d_step) as f64);
    }

    find_roots_aberth(&scratch.b_poly, &mut scratch.roots)?;

    let mut min_sep = f64::INFINITY;
    for i in 0..scratch.roots.len() {
        for j in (i + 1)..scratch.roots.len() {
            let s = (scratch.roots[i] - scratch.roots[j]).norm();
            if s < min_sep {
                min_sep = s;
            }
        }
    }

    let mut d_ly = f64::INFINITY;
    let mut contour_hit = false;

    if min_sep < 1e-6 {
        for &uk in &scratch.roots {
            if uk.im.abs() < 1e-10 && uk.re >= -1e-10 && uk.re <= 1.0 + 1e-10 {
                contour_hit = true;
            }
            let p_dist = nearest_root_distance_to_one(uk, d_step);
            if p_dist < d_ly {
                d_ly = p_dist;
            }
        }
        if contour_hit {
            return None;
        }
        integral += gauss_legendre_integrate_rational(&scratch.r_poly, &scratch.b_poly, r0, d_step);
        return Some((integral, d_ly, false));
    }

    for &uk in &scratch.roots {
        let r_val = eval_poly(&scratch.r_poly, uk);
        let bp_val = eval_poly_deriv(&scratch.b_poly, uk);
        if bp_val.norm() < 1e-15 {
            return None;
        }
        let res_u = r_val / bp_val;

        let p_mag = uk.norm().powf(1.0 / (d_step as f64));
        let g_res_mag = res_u.norm() * p_mag.powi(r0 as i32 - d_step as i32) / (d_step as f64);
        if g_res_mag > GENUINE_POLE_RES_MIN {
            let p_dist = nearest_root_distance_to_one(uk, d_step);
            if p_dist < d_ly {
                d_ly = p_dist;
            }
            if uk.im.abs() < 1e-10 && uk.re >= -1e-10 && uk.re <= 1.0 + 1e-10 {
                contour_hit = true;
            }
        }
        if uk.im.abs() < 1e-13 && uk.re >= 0.0 && uk.re <= 1.0 {
            if res_u.norm() > 1e-10 {
                return None;
            }
            continue;
        }

        let pole_int = integrate_pole_term(r0, d_step, uk);
        integral += res_u * pole_int;
    }

    Some((integral, d_ly, contour_hit))
}

/// Evaluate `int_0^1 g^{r0 - 1} / (g^{d_step} - u_k) dg`.
///
/// Switches at `|u_k| > 2.0` to `-sum_{m=0}^{55} 1 / ((r0 + m*d_step) u_k^{m+1})` to avoid
/// cancellation.
pub(crate) fn integrate_pole_term(r0: usize, d_step: usize, uk: Complex64) -> Complex64 {
    let uk_abs = uk.norm();
    if uk_abs > 2.0 {
        let inv_u = ONE / uk;
        let mut pow = inv_u;
        let mut sum = ZERO;
        for m in 0..56usize {
            let denom = (r0 + m * d_step) as f64;
            let term = pow / denom;
            sum -= term;
            if term.norm() < 1e-17 * sum.norm() {
                break;
            }
            pow *= inv_u;
        }
        return sum;
    }

    if r0.is_multiple_of(d_step) {
        let q = r0 / d_step;
        let mut poly_sum = ZERO;
        let mut u_pow = ONE;
        for p in 0..q.saturating_sub(1) {
            poly_sum += u_pow / ((q - 1 - p) as f64);
            u_pow *= uk;
        }
        let log_term = u_pow * (ONE - ONE / uk).ln();
        return (poly_sum + log_term) / (d_step as f64);
    }

    let mut sum = ZERO;
    for &(x, w) in &GL32_NODES_WEIGHTS {
        let g = 0.5 * (x + 1.0);
        let g_pow_num = g.powi((r0 - 1) as i32);
        let g_pow_den = g.powi(d_step as i32);
        sum += Complex64::new(0.5 * w * g_pow_num, 0.0) / (Complex64::new(g_pow_den, 0.0) - uk);
    }
    sum
}

fn nearest_root_distance_to_one(uk: Complex64, d_step: usize) -> f64 {
    let r = uk.norm().powf(1.0 / (d_step as f64));
    let phi = uk.arg();
    let mut best = f64::INFINITY;
    for j in 0..d_step {
        let ang = (phi + 2.0 * std::f64::consts::PI * (j as f64)) / (d_step as f64);
        let pk = Complex64::new(r * ang.cos(), r * ang.sin());
        let dist = (ONE - pk).norm();
        if dist < best {
            best = dist;
        }
    }
    best
}

fn compute_svd_seq(ws: &mut SvdWorkspace<Complex64>, a: &[Complex64], m: usize, n: usize) {
    #[cfg(feature = "parallel")]
    {
        svd_faer_into_par(ws, a, m, n, faer::Par::Seq);
    }
    #[cfg(not(feature = "parallel"))]
    {
        svd_with_workspace_seq(ws, a, m, n);
    }
}

fn right_null_vector_from_vt(vt: &[Complex64], rows: usize, cols: usize) -> Option<Vec<Complex64>> {
    debug_assert_eq!(cols, rows + 1);
    debug_assert_eq!(vt.len(), rows * cols);

    let mut best_vec = vec![ZERO; cols];
    let mut best_norm = -1.0f64;

    for j in 0..cols {
        let mut v = vec![ZERO; cols];
        v[j] = ONE;
        for _ in 0..2 {
            for r in 0..rows {
                let row = &vt[r * cols..(r + 1) * cols];
                let mut dot = ZERO;
                for c in 0..cols {
                    dot += row[c] * v[c];
                }
                for c in 0..cols {
                    v[c] -= dot * row[c].conj();
                }
            }
        }
        let nrm = v.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
        if nrm > best_norm {
            best_norm = nrm;
            best_vec = v;
        }
    }
    if best_norm <= 1e-14 || !best_norm.is_finite() {
        return None;
    }
    for z in &mut best_vec {
        *z /= best_norm;
    }
    Some(best_vec)
}

fn poly_divmod(
    a: &[Complex64],
    b: &[Complex64],
    q_out: &mut Vec<Complex64>,
    r_out: &mut Vec<Complex64>,
) {
    let deg_b = b.len() - 1;
    let b_lead = b[deg_b];
    r_out.clear();
    r_out.extend_from_slice(a);
    q_out.clear();
    if a.len() < b.len() {
        return;
    }
    let q_len = a.len() - deg_b;
    q_out.resize(q_len, ZERO);
    for i in (0..q_len).rev() {
        let coeff = r_out[i + deg_b] / b_lead;
        q_out[i] = coeff;
        for j in 0..=deg_b {
            r_out[i + j] -= coeff * b[j];
        }
    }
    r_out.truncate(deg_b);
}

#[inline]
fn eval_poly(p: &[Complex64], z: Complex64) -> Complex64 {
    let mut acc = ZERO;
    for &c in p.iter().rev() {
        acc = acc * z + c;
    }
    acc
}

#[inline]
fn eval_poly_deriv(p: &[Complex64], z: Complex64) -> Complex64 {
    let mut acc = ZERO;
    for (idx, &c) in p.iter().enumerate().skip(1).rev() {
        acc = acc * z + c * (idx as f64);
    }
    acc
}

fn find_roots_aberth(b: &[Complex64], roots: &mut Vec<Complex64>) -> Option<()> {
    let deg = b.len() - 1;
    roots.clear();
    if deg == 0 {
        return Some(());
    }
    if deg == 1 {
        roots.push(-b[0] / b[1]);
        return Some(());
    }

    let max_coeff = b[..deg].iter().map(|c| c.norm()).fold(0.0f64, f64::max);
    let radius = (1.0 + max_coeff).clamp(0.25, 1e6);
    for k in 0..deg {
        let ang = 2.0 * std::f64::consts::PI * (k as f64) / (deg as f64) + 0.1234567;
        roots.push(Complex64::new(radius * ang.cos(), radius * ang.sin()));
    }

    for _iter in 0..80 {
        let mut max_step = 0.0f64;
        for k in 0..deg {
            let zk = roots[k];
            let p_val = eval_poly(b, zk);
            if p_val.norm() < 1e-15 {
                continue;
            }
            let dp_val = eval_poly_deriv(b, zk);
            if dp_val.norm() < 1e-30 {
                roots[k] += Complex64::new(1e-6, 1e-6);
                continue;
            }
            let ratio = p_val / dp_val;
            let mut sum = ZERO;
            for (j, &rj) in roots.iter().enumerate().take(deg) {
                if j != k {
                    let diff = zk - rj;
                    if diff.norm() > 1e-30 {
                        sum += ONE / diff;
                    }
                }
            }
            let denom = ONE - ratio * sum;
            if denom.norm() < 1e-30 {
                continue;
            }
            let step = ratio / denom;
            roots[k] -= step;
            let s = step.norm();
            if s > max_step {
                max_step = s;
            }
        }
        if max_step < 1e-14 {
            break;
        }
    }

    for z in roots.iter_mut() {
        for _ in 0..2 {
            let pv = eval_poly(b, *z);
            let dpv = eval_poly_deriv(b, *z);
            if dpv.norm() > 1e-20 {
                *z -= pv / dpv;
            }
        }
        if !z.re.is_finite() || !z.im.is_finite() {
            return None;
        }
    }
    Some(())
}

fn gauss_legendre_integrate_rational(
    r_poly: &[Complex64],
    b_poly: &[Complex64],
    r0: usize,
    d_step: usize,
) -> Complex64 {
    let mut sum = ZERO;
    for &(x, w) in &GL32_NODES_WEIGHTS {
        let g = 0.5 * (x + 1.0);
        let u = Complex64::new(g.powi(d_step as i32), 0.0);
        let g_pow = g.powi((r0 - 1) as i32);
        let val = eval_poly(r_poly, u) / eval_poly(b_poly, u);
        sum += val * (0.5 * w * g_pow);
    }
    sum
}

const fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

const GL32_NODES_WEIGHTS: [(f64, f64); 32] = [
    (-0.997_263_861_849_481_6, 0.007_018_610_009_470_097),
    (-0.985_611_511_545_268_3, 0.016_274_394_730_905_67),
    (-0.964_762_255_587_506_4, 0.025_392_065_309_262_06),
    (-0.934_906_075_937_739_7, 0.034_273_862_913_021_43),
    (-0.896_321_155_766_052_1, 0.042_835_898_022_226_68),
    (-0.849_367_613_732_57, 0.050_998_059_262_376_18),
    (-0.794_483_795_967_942_4, 0.058_684_093_478_535_55),
    (-0.732_182_118_740_289_7, 0.065_822_222_776_361_85),
    (-0.663_044_266_930_215_2, 0.072_345_794_108_848_5),
    (-0.587_715_757_240_762_3, 0.078_193_895_787_070_3),
    (-0.506_899_908_932_229_4, 0.083_311_924_226_946_76),
    (-0.421_351_276_130_635_3, 0.087_652_093_004_403_81),
    (-0.331_868_602_282_127_6, 0.091_173_878_695_763_88),
    (-0.239_287_362_252_137_1, 0.093_844_399_080_804_57),
    (-0.144_471_961_582_796_5, 0.095_638_720_079_274_86),
    (-0.048_307_665_687_738_32, 0.096_540_088_514_727_8),
    (0.048_307_665_687_738_32, 0.096_540_088_514_727_8),
    (0.144_471_961_582_796_5, 0.095_638_720_079_274_86),
    (0.239_287_362_252_137_1, 0.093_844_399_080_804_57),
    (0.331_868_602_282_127_6, 0.091_173_878_695_763_88),
    (0.421_351_276_130_635_3, 0.087_652_093_004_403_81),
    (0.506_899_908_932_229_4, 0.083_311_924_226_946_76),
    (0.587_715_757_240_762_3, 0.078_193_895_787_070_3),
    (0.663_044_266_930_215_2, 0.072_345_794_108_848_5),
    (0.732_182_118_740_289_7, 0.065_822_222_776_361_85),
    (0.794_483_795_967_942_4, 0.058_684_093_478_535_55),
    (0.849_367_613_732_57, 0.050_998_059_262_376_18),
    (0.896_321_155_766_052_1, 0.042_835_898_022_226_68),
    (0.934_906_075_937_739_7, 0.034_273_862_913_021_43),
    (0.964_762_255_587_506_4, 0.025_392_065_309_262_06),
    (0.985_611_511_545_268_3, 0.016_274_394_730_905_67),
    (0.997_263_861_849_481_6, 0.007_018_610_009_470_097),
];
