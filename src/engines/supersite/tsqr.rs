//! Tall-skinny Householder QR and two-qubit operator Schmidt decomposition for
//! super-site MPS bond compression.

use num_complex::Complex64;

use crate::backend::mps::{SvdWorkspace, ThinQr, svd_with_workspace};

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
#[cfg(feature = "parallel")]
const ONE: Complex64 = Complex64::new(1.0, 0.0);
const SCHMIDT_REL_EPS: f64 = 1e-13;
#[cfg(feature = "parallel")]
const TSQR_MIN_ROWS: usize = 8192;
#[cfg(feature = "parallel")]
const TSQR_MIN_CHUNK_ROWS: usize = 4096;

pub(super) type Op2x2 = [[Complex64; 2]; 2];

/// Thin QR result: column-major `q` (`rows x rank`) and row-major `r` (`rank x cols`).
pub(super) struct TsqrFactor {
    pub(super) q: Vec<Complex64>,
    pub(super) r: Vec<Complex64>,
    pub(super) rank: usize,
}

/// Factorize a column-major `rows x cols` matrix via parallel two-level Householder
/// TSQR when tall and skinny under `parallel`, falling back to [`ThinQr`] otherwise.
pub(super) fn tsqr_tall_skinny(a: &[Complex64], rows: usize, cols: usize) -> TsqrFactor {
    debug_assert_eq!(a.len(), rows * cols);
    if rows == 0 || cols == 0 {
        return TsqrFactor {
            q: Vec::new(),
            r: Vec::new(),
            rank: 0,
        };
    }

    #[cfg(feature = "parallel")]
    if rows >= TSQR_MIN_ROWS && rows >= 2 * cols {
        let max_chunks = (rows / TSQR_MIN_CHUNK_ROWS.max(cols)).min(rayon::current_num_threads());
        if max_chunks >= 2 {
            return tsqr_parallel_two_level(a, rows, cols, max_chunks);
        }
    }

    let mut qr = ThinQr::default();
    qr.factorize(a, rows, cols);
    let rank = qr.rank;
    qr.q.truncate(rows * rank);
    qr.r.truncate(rank * cols);
    TsqrFactor {
        q: qr.q,
        r: qr.r,
        rank,
    }
}

#[cfg(feature = "parallel")]
fn householder_thin_qr_seq(
    col_major: &[Complex64],
    m: usize,
    n: usize,
) -> (Vec<Complex64>, Vec<Complex64>) {
    use faer::dyn_stack::{MemBuffer, MemStack, StackReq};
    use faer::linalg::householder::{
        apply_block_householder_sequence_on_the_left_in_place_scratch,
        apply_block_householder_sequence_on_the_left_in_place_with_conj,
    };
    use faer::linalg::qr::no_pivoting::factor::{
        qr_in_place, qr_in_place_scratch, recommended_block_size,
    };
    use faer::{Conj, MatMut, MatRef, Par};

    debug_assert!(m >= n && n > 0);
    let bs = recommended_block_size::<Complex64>(m, n);
    let mut work = col_major.to_vec();
    let mut coeff = vec![ZERO; bs * n];

    let req = StackReq::any_of(&[
        qr_in_place_scratch::<Complex64>(m, n, bs, Par::Seq, Default::default()),
        apply_block_householder_sequence_on_the_left_in_place_scratch::<Complex64>(m, bs, n),
    ]);
    let mut mem = MemBuffer::new(req);

    {
        let a_mat = MatMut::from_column_major_slice_mut(&mut work, m, n);
        let t_mat = MatMut::from_column_major_slice_mut(&mut coeff, bs, n);
        qr_in_place(
            a_mat,
            t_mat,
            Par::Seq,
            MemStack::new(&mut mem),
            Default::default(),
        );
    }

    let mut r_col = vec![ZERO; n * n];
    for c in 0..n {
        for row in 0..=c {
            r_col[c * n + row] = work[c * m + row];
        }
    }

    let mut q = vec![ZERO; m * n];
    for c in 0..n {
        q[c * m + c] = ONE;
    }
    {
        let basis = MatRef::from_column_major_slice(&work, m, n);
        let t_mat = MatRef::from_column_major_slice(&coeff, bs, n);
        let q_mat = MatMut::from_column_major_slice_mut(&mut q, m, n);
        apply_block_householder_sequence_on_the_left_in_place_with_conj(
            basis,
            t_mat,
            Conj::No,
            q_mat,
            Par::Seq,
            MemStack::new(&mut mem),
        );
    }

    (q, r_col)
}

#[cfg(feature = "parallel")]
fn tsqr_parallel_two_level(
    a: &[Complex64],
    rows: usize,
    cols: usize,
    num_chunks: usize,
) -> TsqrFactor {
    use faer::linalg::matmul::matmul;
    use faer::{Accum, MatMut, MatRef, Par};
    use rayon::prelude::*;

    let base = rows / num_chunks;
    let rem = rows % num_chunks;
    let ranges: Vec<(usize, usize)> = (0..num_chunks)
        .map(|c| {
            let start = c * base + c.min(rem);
            let len = base + usize::from(c < rem);
            (start, len)
        })
        .collect();

    let level1: Vec<(Vec<Complex64>, Vec<Complex64>)> = ranges
        .par_iter()
        .map(|&(start, len)| {
            let mut panel = vec![ZERO; len * cols];
            for col in 0..cols {
                let src = &a[col * rows + start..col * rows + start + len];
                panel[col * len..(col + 1) * len].copy_from_slice(src);
            }
            householder_thin_qr_seq(&panel, len, cols)
        })
        .collect();

    let stack_rows = num_chunks * cols;
    let mut r_stack = vec![ZERO; stack_rows * cols];
    for (c, (_, r_c)) in level1.iter().enumerate() {
        for col in 0..cols {
            let dst = col * stack_rows + c * cols;
            r_stack[dst..dst + cols].copy_from_slice(&r_c[col * cols..(col + 1) * cols]);
        }
    }

    let (q_top, r_col) = householder_thin_qr_seq(&r_stack, stack_rows, cols);

    let q_chunks: Vec<Vec<Complex64>> = level1
        .par_iter()
        .enumerate()
        .map(|(c, (q_c, _))| {
            let len = ranges[c].1;
            let mut q_top_c = vec![ZERO; cols * cols];
            for col in 0..cols {
                let src = col * stack_rows + c * cols;
                q_top_c[col * cols..(col + 1) * cols].copy_from_slice(&q_top[src..src + cols]);
            }
            let mut out = vec![ZERO; len * cols];
            let dst = MatMut::from_column_major_slice_mut(&mut out, len, cols);
            let lhs = MatRef::from_column_major_slice(q_c, len, cols);
            let rhs = MatRef::from_column_major_slice(&q_top_c, cols, cols);
            matmul(dst, Accum::Replace, lhs, rhs, ONE, Par::Seq);
            out
        })
        .collect();

    let mut q = vec![ZERO; rows * cols];
    q.par_chunks_mut(rows)
        .enumerate()
        .for_each(|(col, dst_col)| {
            for (c, &(start, len)) in ranges.iter().enumerate() {
                let src = &q_chunks[c][col * len..(col + 1) * len];
                dst_col[start..start + len].copy_from_slice(src);
            }
        });

    let mut r_row = vec![ZERO; cols * cols];
    for row in 0..cols {
        for col in row..cols {
            r_row[row * cols + col] = r_col[col * cols + row];
        }
    }

    TsqrFactor {
        q,
        r: r_row,
        rank: cols,
    }
}

/// Decompose a two-qubit gate matrix `G` into exact operator Schmidt terms
/// `G = sum_s (A_s kron B_s)` with singular value absorbed into `A_s`.
pub(super) fn operator_schmidt_2q(
    mat: &[[Complex64; 4]; 4],
    ws: &mut SvdWorkspace,
) -> Vec<(Op2x2, Op2x2)> {
    let mut reshaped = [ZERO; 16];
    for i in 0..2 {
        for j in 0..2 {
            for k in 0..2 {
                for l in 0..2 {
                    let row = i * 2 + k;
                    let col = j * 2 + l;
                    reshaped[col * 4 + row] = mat[i * 2 + j][k * 2 + l];
                }
            }
        }
    }

    svd_with_workspace(ws, &reshaped, 4, 4);
    let s0 = ws.result.s.first().copied().unwrap_or(0.0);
    let cutoff = s0 * SCHMIDT_REL_EPS;
    let u = &ws.result.u;
    let vt = &ws.result.vt;
    let mut terms = Vec::with_capacity(4);
    for (t, &sigma) in ws.result.s.iter().enumerate() {
        if sigma <= cutoff {
            break;
        }
        let scale = sigma.sqrt();
        let base = t * 4;
        let a = [
            [u[base] * scale, u[base + 1] * scale],
            [u[base + 2] * scale, u[base + 3] * scale],
        ];
        let b = [
            [vt[base] * scale, vt[base + 1] * scale],
            [vt[base + 2] * scale, vt[base + 3] * scale],
        ];
        terms.push((a, b));
    }
    terms
}
