//! Real `f64` GEMM, thin QR, and thin SVD kernels for the Pauli-basis MPO engine.

use crate::backend::NORM_CLAMP_MIN;

#[cfg(feature = "parallel")]
const MIN_FAER_REAL_GEMM_WORK: usize = 1 << 17;
#[cfg(feature = "parallel")]
const QR_FAER_MIN_ELEMS: usize = 4096;
#[cfg(feature = "parallel")]
const SVD_PROBE_TOL: f64 = 1e-12;

const JACOBI_MAX_SWEEPS: usize = 100;
const JACOBI_REL_TOL: f64 = 1e-15;
const QR_MAX_PASSES: usize = 3;
const QR_PASS_RETAIN: f64 = 0.5;
const QR_RANK_REL_TOL: f64 = 1e-14;

pub(super) fn scratch_f64(buf: &mut Vec<f64>, len: usize) -> &mut [f64] {
    if buf.len() < len {
        buf.resize(len, 0.0);
    }
    &mut buf[..len]
}

#[inline]
pub(super) fn l2_norm_f64(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

/// Row-major `out = x * y` for `x` (`m` by `k`), `y` (`k` by `n`), `out` (`m` by `n`).
pub(super) fn gemm_nn_f64(out: &mut [f64], x: &[f64], y: &[f64], m: usize, k: usize, n: usize) {
    debug_assert_eq!((x.len(), y.len(), out.len()), (m * k, k * n, m * n));
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        out.fill(0.0);
        return;
    }
    #[cfg(feature = "parallel")]
    if m * k * n >= MIN_FAER_REAL_GEMM_WORK {
        use faer::linalg::matmul::matmul;
        use faer::{Accum, MatMut, MatRef};
        matmul(
            MatMut::from_column_major_slice_mut(out, n, m),
            Accum::Replace,
            MatRef::from_column_major_slice(y, n, k),
            MatRef::from_column_major_slice(x, k, m),
            1.0,
            faer::get_global_parallelism(),
        );
        return;
    }
    out.fill(0.0);
    for (out_row, x_row) in out.chunks_exact_mut(n).zip(x.chunks_exact(k)) {
        for (&xv, y_row) in x_row.iter().zip(y.chunks_exact(n)) {
            for (o, &yv) in out_row.iter_mut().zip(y_row) {
                *o += xv * yv;
            }
        }
    }
}

/// Row-major `out = x * y^T` for `x` (`m` by `k`), `y` (`n` by `k`), `out` (`m` by `n`).
pub(super) fn gemm_nt_f64(out: &mut [f64], x: &[f64], y: &[f64], m: usize, k: usize, n: usize) {
    debug_assert_eq!((x.len(), y.len(), out.len()), (m * k, n * k, m * n));
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        out.fill(0.0);
        return;
    }
    #[cfg(feature = "parallel")]
    if m * k * n >= MIN_FAER_REAL_GEMM_WORK {
        use faer::linalg::matmul::matmul;
        use faer::{Accum, MatMut, MatRef};
        matmul(
            MatMut::from_column_major_slice_mut(out, n, m),
            Accum::Replace,
            MatRef::from_column_major_slice(y, k, n).transpose(),
            MatRef::from_column_major_slice(x, k, m),
            1.0,
            faer::get_global_parallelism(),
        );
        return;
    }
    for (out_row, x_row) in out.chunks_exact_mut(n).zip(x.chunks_exact(k)) {
        for (o, y_row) in out_row.iter_mut().zip(y.chunks_exact(k)) {
            *o = x_row.iter().zip(y_row).map(|(&xv, &yv)| xv * yv).sum();
        }
    }
}

#[cfg(feature = "parallel")]
fn ensure_mem_stack(
    slot: &mut Option<faer::dyn_stack::MemBuffer>,
    req: faer::dyn_stack::StackReq,
) -> &mut faer::dyn_stack::MemStack {
    use faer::dyn_stack::{MemBuffer, MemStack};
    let needs_alloc = slot
        .as_mut()
        .is_none_or(|buf| !MemStack::new(buf).can_hold(req));
    if needs_alloc {
        *slot = Some(MemBuffer::new(req));
    }
    MemStack::new(slot.as_mut().expect("buffer initialized above"))
}

/// Real thin QR factorization with reusable buffers: `q` is column-major `rows x rank`,
/// `r` is row-major `rank x cols`.
#[derive(Default)]
pub(super) struct RealThinQr {
    pub(super) q: Vec<f64>,
    pub(super) r: Vec<f64>,
    pub(super) rank: usize,
    v: Vec<f64>,
    #[cfg(feature = "parallel")]
    qr_work: Vec<f64>,
    #[cfg(feature = "parallel")]
    q_coeff: Vec<f64>,
    #[cfg(feature = "parallel")]
    faer_scratch: Option<faer::dyn_stack::MemBuffer>,
}

impl RealThinQr {
    pub(super) fn factorize(&mut self, a: &[f64], rows: usize, cols: usize) {
        #[cfg(feature = "parallel")]
        if rows * cols >= QR_FAER_MIN_ELEMS {
            self.factorize_faer(a, rows, cols);
            return;
        }
        self.factorize_gram_schmidt(a, rows, cols);
    }

    #[cfg(feature = "parallel")]
    fn factorize_faer(&mut self, a: &[f64], rows: usize, cols: usize) {
        use faer::dyn_stack::StackReq;
        use faer::linalg::householder::{
            apply_block_householder_sequence_on_the_left_in_place_scratch,
            apply_block_householder_sequence_on_the_left_in_place_with_conj,
        };
        use faer::linalg::qr::no_pivoting::factor::{
            qr_in_place, qr_in_place_scratch, recommended_block_size,
        };
        use faer::{Conj, MatMut, MatRef};

        let k = rows.min(cols);
        let block_size = recommended_block_size::<f64>(rows, cols);
        let par = faer::get_global_parallelism();

        let qr_work = scratch_f64(&mut self.qr_work, rows * cols);
        qr_work.copy_from_slice(&a[..rows * cols]);
        let q_coeff = scratch_f64(&mut self.q_coeff, block_size * k);
        q_coeff.fill(0.0);

        let req = StackReq::any_of(&[
            qr_in_place_scratch::<f64>(rows, cols, block_size, par, Default::default()),
            apply_block_householder_sequence_on_the_left_in_place_scratch::<f64>(
                rows, block_size, k,
            ),
        ]);
        let stack = ensure_mem_stack(&mut self.faer_scratch, req);

        qr_in_place(
            MatMut::from_column_major_slice_mut(qr_work, rows, cols),
            MatMut::from_column_major_slice_mut(q_coeff, block_size, k),
            par,
            stack,
            Default::default(),
        );

        let r = scratch_f64(&mut self.r, k * cols);
        r.fill(0.0);
        for (j, col) in qr_work[..rows * cols].chunks_exact(rows).enumerate() {
            for (i, &val) in col.iter().take(k.min(j + 1)).enumerate() {
                r[i * cols + j] = val;
            }
        }

        let q = scratch_f64(&mut self.q, rows * k);
        q.fill(0.0);
        for i in 0..k {
            q[i * rows + i] = 1.0;
        }
        apply_block_householder_sequence_on_the_left_in_place_with_conj(
            MatRef::from_column_major_slice(qr_work, rows, cols).subcols(0, k),
            MatRef::from_column_major_slice(q_coeff, block_size, k),
            Conj::No,
            MatMut::from_column_major_slice_mut(q, rows, k),
            par,
            stack,
        );
        self.rank = k;
    }

    fn factorize_gram_schmidt(&mut self, a: &[f64], rows: usize, cols: usize) {
        let rank_cap = rows.min(cols);
        let q = scratch_f64(&mut self.q, rows * rank_cap);
        let r = scratch_f64(&mut self.r, rank_cap * cols);
        let v = scratch_f64(&mut self.v, rows);
        r.fill(0.0);
        let mut rank = 0usize;

        for j in 0..cols {
            v.copy_from_slice(&a[j * rows..j * rows + rows]);
            let col_norm = l2_norm_f64(v);
            let mut prev = col_norm;
            let mut residual = col_norm;
            for _ in 0..QR_MAX_PASSES {
                for i in 0..rank {
                    let basis = &q[i * rows..i * rows + rows];
                    let dot: f64 = basis.iter().zip(v.iter()).map(|(&b, &x)| b * x).sum();
                    for (&b, x) in basis.iter().zip(v.iter_mut()) {
                        *x -= dot * b;
                    }
                    r[i * cols + j] += dot;
                }
                residual = l2_norm_f64(v);
                if residual > QR_PASS_RETAIN * prev {
                    break;
                }
                prev = residual;
            }
            if rank < rank_cap && residual > QR_RANK_REL_TOL * col_norm {
                let inv = 1.0 / residual;
                for (out, &x) in q[rank * rows..rank * rows + rows].iter_mut().zip(v.iter()) {
                    *out = x * inv;
                }
                r[rank * cols + j] = residual;
                rank += 1;
            }
        }
        if rank == 0 {
            q[..rows].fill(0.0);
            q[0] = 1.0;
            rank = 1;
        }
        self.rank = rank;
    }
}

/// Real thin SVD result: `A = U * diag(S) * VT` (`u` col-major `m x k`, `vt` row-major `k x n`).
#[derive(Default)]
pub(super) struct RealSvdResult {
    pub(super) u: Vec<f64>,
    pub(super) u_rows: usize,
    pub(super) s: Vec<f64>,
    pub(super) vt: Vec<f64>,
    pub(super) vt_cols: usize,
}

#[derive(Default)]
pub(super) struct RealSvdWorkspace {
    pub(super) result: RealSvdResult,
    #[cfg(feature = "parallel")]
    probe_x: Vec<f64>,
    #[cfg(feature = "parallel")]
    probe_r: Vec<f64>,
    #[cfg(feature = "parallel")]
    faer_scratch: Option<faer::dyn_stack::MemBuffer>,
    jacobi_work: Vec<f64>,
    jacobi_v: Vec<f64>,
    jacobi_s: Vec<f64>,
    jacobi_u: Vec<f64>,
    jacobi_order: Vec<usize>,
}

pub(super) fn svd_real_into(ws: &mut RealSvdWorkspace, a: &[f64], m: usize, n: usize) {
    #[cfg(feature = "parallel")]
    if m * n >= 256 {
        if faer_svd_real(ws, a, m, n, true) {
            return;
        }
        if faer_svd_real(ws, a, m, n, false) {
            return;
        }
    }
    svd_real_jacobi_into(ws, a, m, n);
}

#[cfg(feature = "parallel")]
fn faer_svd_real(
    ws: &mut RealSvdWorkspace,
    a: &[f64],
    m: usize,
    n: usize,
    divide_and_conquer: bool,
) -> bool {
    use faer::diag::DiagMut;
    use faer::linalg::svd::{self as faer_svd, ComputeSvdVectors, SvdParams};
    use faer::{Auto, MatMut, MatRef};

    let k = m.min(n);
    let par = faer::get_global_parallelism();
    let mut params = <SvdParams as Auto<f64>>::auto();
    if !divide_and_conquer {
        params.recursion_threshold = usize::MAX;
    }
    let req = faer_svd::svd_scratch::<f64>(
        m,
        n,
        ComputeSvdVectors::Thin,
        ComputeSvdVectors::Thin,
        par,
        params.into(),
    );
    let stack = ensure_mem_stack(&mut ws.faer_scratch, req);

    ws.result.u_rows = m;
    ws.result.vt_cols = n;
    ws.result.s.resize(k, 0.0);
    ws.result.u.resize(m * k, 0.0);
    ws.result.vt.resize(k * n, 0.0);

    // faer writes column-major V (n x k); element (j, i) at i * n + j is already row-major V^T.
    let ok = faer_svd::svd(
        MatRef::from_column_major_slice(a, m, n),
        DiagMut::from_slice_mut(&mut ws.result.s[..k]),
        Some(MatMut::from_column_major_slice_mut(
            &mut ws.result.u[..m * k],
            m,
            k,
        )),
        Some(MatMut::from_column_major_slice_mut(
            &mut ws.result.vt[..k * n],
            n,
            k,
        )),
        par,
        stack,
        params.into(),
    )
    .is_ok();

    if !ok
        || !ws.result.s.iter().all(|x| x.is_finite())
        || !ws.result.u.iter().all(|x| x.is_finite())
        || !ws.result.vt.iter().all(|x| x.is_finite())
    {
        return false;
    }

    real_probe_residual(&mut ws.probe_x, &mut ws.probe_r, a, &ws.result) <= SVD_PROBE_TOL
}

#[cfg(feature = "parallel")]
fn real_probe_residual(
    probe_x: &mut Vec<f64>,
    residual: &mut Vec<f64>,
    a: &[f64],
    r: &RealSvdResult,
) -> f64 {
    const GOLDEN_ANGLE: f64 = 2.399_963_229_728_653;
    let (m, n) = (r.u_rows, r.vt_cols);
    if m == 0 || n == 0 {
        return 0.0;
    }
    if probe_x.len() < n {
        let start = probe_x.len();
        probe_x.extend((start..n).map(|j| (j as f64 * GOLDEN_ANGLE).cos()));
    }
    let x = &probe_x[..n];
    residual.clear();
    residual.resize(m, 0.0);
    let mut a_norm_sqr = 0.0;
    let mut x_norm_sqr = 0.0;
    for (col, &xj) in a.chunks_exact(m).zip(x) {
        x_norm_sqr += xj * xj;
        for (out, &aij) in residual.iter_mut().zip(col) {
            *out += aij * xj;
            a_norm_sqr += aij * aij;
        }
    }
    for (g, &sg) in r.s.iter().enumerate() {
        let row = &r.vt[g * n..(g + 1) * n];
        let y: f64 = row.iter().zip(x).map(|(&v, &xv)| v * xv).sum::<f64>() * sg;
        for (out, &ug) in residual.iter_mut().zip(&r.u[g * m..(g + 1) * m]) {
            *out -= ug * y;
        }
    }
    let scale = (a_norm_sqr * x_norm_sqr).sqrt();
    if scale > 0.0 {
        l2_norm_f64(residual) / scale
    } else {
        0.0
    }
}

/// Real one-sided Jacobi thin SVD fallback (for small matrices and `--no-default-features`).
fn svd_real_jacobi_into(ws: &mut RealSvdWorkspace, a: &[f64], m: usize, n: usize) {
    let transposed = m < n;
    let (work_m, work_n) = if transposed { (n, m) } else { (m, n) };

    let work = scratch_f64(&mut ws.jacobi_work, work_m * work_n);
    if transposed {
        for c in 0..n {
            for r in 0..m {
                work[r * n + c] = a[c * m + r];
            }
        }
    } else {
        work.copy_from_slice(&a[..m * n]);
    }

    let v = scratch_f64(&mut ws.jacobi_v, work_n * work_n);
    v.fill(0.0);
    for i in 0..work_n {
        v[i * work_n + i] = 1.0;
    }

    for _ in 0..JACOBI_MAX_SWEEPS {
        let mut converged = true;
        for p in 0..work_n {
            for q in (p + 1)..work_n {
                let mut app = 0.0;
                let mut aqq = 0.0;
                let mut apq = 0.0;
                let p_off = p * work_m;
                let q_off = q * work_m;
                for r in 0..work_m {
                    let wp = work[p_off + r];
                    let wq = work[q_off + r];
                    app += wp * wp;
                    aqq += wq * wq;
                    apq += wp * wq;
                }
                if apq.abs() <= JACOBI_REL_TOL * (app * aqq).sqrt() {
                    continue;
                }
                converged = false;
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                for r in 0..work_m {
                    let wp = work[p_off + r];
                    let wq = work[q_off + r];
                    work[p_off + r] = c * wp - s * wq;
                    work[q_off + r] = s * wp + c * wq;
                }
                let vp_off = p * work_n;
                let vq_off = q * work_n;
                for r in 0..work_n {
                    let vp = v[vp_off + r];
                    let vq = v[vq_off + r];
                    v[vp_off + r] = c * vp - s * vq;
                    v[vq_off + r] = s * vp + c * vq;
                }
            }
        }
        if converged {
            break;
        }
    }

    ws.jacobi_s.clear();
    let ju = scratch_f64(&mut ws.jacobi_u, work_m * work_n);
    for col in 0..work_n {
        let col_slice = &work[col * work_m..(col + 1) * work_m];
        let sigma = l2_norm_f64(col_slice);
        ws.jacobi_s.push(sigma);
        let dst = &mut ju[col * work_m..(col + 1) * work_m];
        if sigma > NORM_CLAMP_MIN {
            let inv = 1.0 / sigma;
            for (d, &x) in dst.iter_mut().zip(col_slice) {
                *d = x * inv;
            }
        } else {
            dst.fill(0.0);
        }
    }

    ws.jacobi_order.clear();
    ws.jacobi_order.extend(0..work_n);
    ws.jacobi_order.sort_by(|&a, &b| {
        ws.jacobi_s[b]
            .partial_cmp(&ws.jacobi_s[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let k = work_n;
    ws.result.u_rows = m;
    ws.result.vt_cols = n;
    ws.result.s.clear();
    ws.result.u.resize(m * k, 0.0);
    ws.result.vt.resize(k * n, 0.0);

    for (new_idx, &old_idx) in ws.jacobi_order.iter().enumerate() {
        ws.result.s.push(ws.jacobi_s[old_idx]);
        if transposed {
            // A^T = U_w S V_w^T => A = V_w S U_w^T.
            ws.result.u[new_idx * m..(new_idx + 1) * m]
                .copy_from_slice(&v[old_idx * work_n..(old_idx + 1) * work_n]);
            ws.result.vt[new_idx * n..(new_idx + 1) * n]
                .copy_from_slice(&ju[old_idx * work_m..(old_idx + 1) * work_m]);
        } else {
            ws.result.u[new_idx * m..(new_idx + 1) * m]
                .copy_from_slice(&ju[old_idx * work_m..(old_idx + 1) * work_m]);
            ws.result.vt[new_idx * n..(new_idx + 1) * n]
                .copy_from_slice(&v[old_idx * work_n..(old_idx + 1) * work_n]);
        }
    }
}

pub(super) fn truncated_rank(singular_values: &[f64], epsilon: f64, max_bond_dim: usize) -> usize {
    let Some(&s_max) = singular_values.first() else {
        return 1;
    };
    if s_max <= 0.0 {
        return 1;
    }
    let cutoff = epsilon * s_max;
    let keep = singular_values
        .iter()
        .take(max_bond_dim)
        .take_while(|&&s| s > cutoff)
        .count();
    keep.max(1)
}
