//! CPU kernels for the real Pauli-transfer matrix (PTM) density-matrix engine.

#[cfg(test)]
use num_complex::Complex64;

use super::ops::PtmOp;
use super::tile::PtmTile;

#[cfg(feature = "parallel")]
const PAR_PTM_THRESHOLD_QUBITS: usize = 8; // 4^8 = 65,536 f64s = 512 KiB

thread_local! {
    static PTM_TILE_SCRATCH: std::cell::RefCell<Vec<f64>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

fn with_ptm_tile<R>(len: usize, f: impl FnOnce(&mut [f64]) -> R) -> R {
    PTM_TILE_SCRATCH.with(|cell| {
        let mut buf = cell.borrow_mut();
        if buf.len() != len {
            buf.resize(len, 0.0);
        }
        f(&mut buf)
    })
}

/// Scatter each bit of `z` into the `{I=0, Z=3}` base-4 index: bit `q` -> `3 << (2*q)`.
#[inline(always)]
pub(crate) fn iz_index(z: usize, n: usize) -> usize {
    let mut out = 0usize;
    for q in 0..n {
        if (z >> q) & 1 != 0 {
            out |= 3usize << (2 * q);
        }
    }
    out
}

/// Initialize `state` (`4^n` f64s) to `|0...0><0...0|` in the orthonormal Pauli basis:
/// `2^{-n/2}` on every `{I, Z}^n` entry and `0` elsewhere.
pub(crate) fn init_zero_cpu(state: &mut [f64], n: usize) {
    state.fill(0.0);
    let val = 2.0_f64.powf(-0.5 * n as f64);
    let dim = 1usize << n;
    for z in 0..dim {
        state[iz_index(z, n)] = val;
    }
}

/// Purity `Tr(rho^2) = sum_P c_P^2`.
#[cfg(test)]
pub(crate) fn purity_cpu(state: &[f64]) -> f64 {
    #[cfg(feature = "parallel")]
    if state.len() >= (1usize << 16) && !crate::backend::serial_kernels() {
        use rayon::prelude::*;
        return state
            .par_chunks(4096)
            .map(|chunk| chunk.iter().map(|&x| x * x).sum::<f64>())
            .sum();
    }
    state.iter().map(|&x| x * x).sum()
}

/// Computational-basis probabilities `p(x) = <x|rho|x>` via an in-place real FWHT
/// over the `2^n` `{I, Z}^n` Pauli coordinates in `O(n * 2^n)`.
pub(crate) fn probabilities_from_iz(iz: &mut [f64], n: usize) {
    let dim = 1usize << n;
    debug_assert_eq!(iz.len(), dim);
    for bit in 0..n {
        let step = 1usize << bit;
        for chunk in iz.chunks_exact_mut(step << 1) {
            let (lo, hi) = chunk.split_at_mut(step);
            for (a, b) in lo.iter_mut().zip(hi.iter_mut()) {
                let u = *a;
                let v = *b;
                *a = u + v;
                *b = u - v;
            }
        }
    }
    let scale = 2.0_f64.powf(-0.5 * n as f64);
    for p in iz.iter_mut() {
        *p *= scale;
    }
}

pub(crate) fn probabilities_cpu(state: &[f64], n: usize) -> Vec<f64> {
    let dim = 1usize << n;
    let mut probs = vec![0.0_f64; dim];
    for (z, slot) in probs.iter_mut().enumerate() {
        *slot = state[iz_index(z, n)];
    }
    probabilities_from_iz(&mut probs, n);
    probs
}

#[cfg(test)]
#[inline(always)]
fn interleave_ket_bra(row: usize, col: usize, n: usize) -> usize {
    let mut out = 0usize;
    for q in 0..n {
        let a = (row >> q) & 1;
        let b = (col >> q) & 1;
        out |= ((a << 1) | b) << (2 * q);
    }
    out
}

/// Convert row-major `rho[(r << n) | c]` into real orthonormal Pauli coordinates in `O(n * 4^n)`.
#[cfg(test)]
pub(crate) fn density_matrix_to_ptm(rho: &[Complex64], n: usize) -> Vec<f64> {
    let len = 1usize << (2 * n);
    let d = 1usize << n;
    debug_assert_eq!(rho.len(), len);
    let mut buf = vec![Complex64::new(0.0, 0.0); len];
    for r in 0..d {
        let row_base = r * d;
        for c in 0..d {
            buf[interleave_ket_bra(r, c, n)] = rho[row_base + c];
        }
    }
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
    for q in 0..n {
        let stride = 1usize << (2 * q);
        for blk in buf.chunks_exact_mut(stride << 2) {
            let (s0, rest) = blk.split_at_mut(stride);
            let (s1, rest) = rest.split_at_mut(stride);
            let (s2, s3) = rest.split_at_mut(stride);
            for i in 0..stride {
                let (v00, v01, v10, v11) = (s0[i], s1[i], s2[i], s3[i]);
                let d01 = v01 - v10;
                s0[i] = (v00 + v11) * inv_sqrt2;
                s1[i] = (v01 + v10) * inv_sqrt2;
                s2[i] = Complex64::new(-d01.im, d01.re) * inv_sqrt2;
                s3[i] = (v00 - v11) * inv_sqrt2;
            }
        }
    }
    buf.into_iter().map(|z| z.re).collect()
}

/// Convert real orthonormal Pauli coordinates back to row-major `rho[(r << n) | c]` in `O(n * 4^n)`.
#[cfg(test)]
pub(crate) fn ptm_to_density_matrix(state: &[f64], n: usize) -> Vec<Complex64> {
    let len = 1usize << (2 * n);
    let d = 1usize << n;
    debug_assert_eq!(state.len(), len);
    let mut buf: Vec<Complex64> = state.iter().map(|&x| Complex64::new(x, 0.0)).collect();
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
    for q in 0..n {
        let stride = 1usize << (2 * q);
        for blk in buf.chunks_exact_mut(stride << 2) {
            let (s0, rest) = blk.split_at_mut(stride);
            let (s1, rest) = rest.split_at_mut(stride);
            let (s2, s3) = rest.split_at_mut(stride);
            for i in 0..stride {
                let (ci, cx, cy, cz) = (s0[i], s1[i], s2[i], s3[i]);
                let i_cy = Complex64::new(-cy.im, cy.re);
                s0[i] = (ci + cz) * inv_sqrt2;
                s1[i] = (cx - i_cy) * inv_sqrt2;
                s2[i] = (cx + i_cy) * inv_sqrt2;
                s3[i] = (ci - cz) * inv_sqrt2;
            }
        }
    }
    let mut rho = vec![Complex64::new(0.0, 0.0); len];
    for r in 0..d {
        let row_base = r * d;
        for c in 0..d {
            rho[row_base + c] = buf[interleave_ket_bra(r, c, n)];
        }
    }
    rho
}

#[inline(always)]
fn apply_diag1_in_tile(tile: &mut [f64], local_q: usize, d: [f64; 4]) {
    let stride = 1usize << (2 * local_q);
    for blk in tile.chunks_exact_mut(stride << 2) {
        let (s0, rest) = blk.split_at_mut(stride);
        let (s1, rest) = rest.split_at_mut(stride);
        let (s2, s3) = rest.split_at_mut(stride);
        if d[0] != 1.0 {
            for v in s0 {
                *v *= d[0];
            }
        }
        if d[1] != 1.0 {
            for v in s1 {
                *v *= d[1];
            }
        }
        if d[2] != 1.0 {
            for v in s2 {
                *v *= d[2];
            }
        }
        if d[3] != 1.0 {
            for v in s3 {
                *v *= d[3];
            }
        }
    }
}

#[inline(always)]
fn apply_mat1_in_tile(tile: &mut [f64], local_q: usize, m: &[[f64; 4]; 4]) {
    let stride = 1usize << (2 * local_q);
    for blk in tile.chunks_exact_mut(stride << 2) {
        let (s0, rest) = blk.split_at_mut(stride);
        let (s1, rest) = rest.split_at_mut(stride);
        let (s2, s3) = rest.split_at_mut(stride);
        for i in 0..stride {
            let (v0, v1, v2, v3) = (s0[i], s1[i], s2[i], s3[i]);
            s0[i] = m[0][0] * v0 + m[0][1] * v1 + m[0][2] * v2 + m[0][3] * v3;
            s1[i] = m[1][0] * v0 + m[1][1] * v1 + m[1][2] * v2 + m[1][3] * v3;
            s2[i] = m[2][0] * v0 + m[2][1] * v1 + m[2][2] * v2 + m[2][3] * v3;
            s3[i] = m[3][0] * v0 + m[3][1] * v1 + m[3][2] * v2 + m[3][3] * v3;
        }
    }
}

/// Iterate every 16-slot block base for local qubits `(qa, qb)` (`qa != qb`) inside `tile`.
#[inline(always)]
fn for_each_2q_block(
    tile_len: usize,
    qa: usize,
    qb: usize,
    mut body: impl FnMut(usize, [usize; 16]),
) {
    let (lo, hi) = if qa < qb { (qa, qb) } else { (qb, qa) };
    let sa = 1usize << (2 * qa);
    let sb = 1usize << (2 * qb);
    let mut offs = [0usize; 16];
    for pa in 0..4 {
        for pb in 0..4 {
            offs[4 * pa + pb] = pa * sa + pb * sb;
        }
    }
    let s_lo = 1usize << (2 * lo);
    let s_hi = 1usize << (2 * hi);
    let mut base_hi = 0usize;
    while base_hi < tile_len {
        let mut base_lo = base_hi;
        let end_lo = base_hi + s_hi;
        while base_lo < end_lo {
            for inner in 0..s_lo {
                body(base_lo + inner, offs);
            }
            base_lo += s_lo << 2;
        }
        base_hi += s_hi << 2;
    }
}

#[inline(always)]
fn apply_cx_in_tile(tile: &mut [f64], ctrl: usize, tgt: usize) {
    let len = tile.len();
    for_each_2q_block(len, ctrl, tgt, |base, o| {
        tile.swap(base | o[2], base | o[14]); // IY <-> ZY
        tile.swap(base | o[3], base | o[15]); // IZ <-> ZZ
        tile.swap(base | o[4], base | o[5]); // XI <-> XX
        tile.swap(base | o[8], base | o[9]); // YI <-> YX
        tile.swap(base | o[6], base | o[11]); // XY <-> YZ
        let xz = tile[base | o[7]];
        let yy = tile[base | o[10]];
        tile[base | o[7]] = -yy;
        tile[base | o[10]] = -xz;
    });
}

#[inline(always)]
fn apply_cz_in_tile(tile: &mut [f64], qa: usize, qb: usize) {
    let len = tile.len();
    for_each_2q_block(len, qa, qb, |base, o| {
        tile.swap(base | o[1], base | o[13]); // IX <-> ZX
        tile.swap(base | o[2], base | o[14]); // IY <-> ZY
        tile.swap(base | o[4], base | o[7]); // XI <-> XZ
        tile.swap(base | o[8], base | o[11]); // YI <-> YZ
        tile.swap(base | o[5], base | o[10]); // XX <-> YY
        let xy = tile[base | o[6]];
        let yx = tile[base | o[9]];
        tile[base | o[6]] = -yx;
        tile[base | o[9]] = -xy;
    });
}

#[inline(always)]
fn apply_swap_in_tile(tile: &mut [f64], qa: usize, qb: usize) {
    let len = tile.len();
    for_each_2q_block(len, qa, qb, |base, o| {
        tile.swap(base | o[1], base | o[4]);
        tile.swap(base | o[2], base | o[8]);
        tile.swap(base | o[3], base | o[12]);
        tile.swap(base | o[6], base | o[9]);
        tile.swap(base | o[7], base | o[13]);
        tile.swap(base | o[11], base | o[14]);
    });
}

#[inline(always)]
fn apply_depol2_in_tile(tile: &mut [f64], qa: usize, qb: usize, alpha: f64) {
    let len = tile.len();
    for_each_2q_block(len, qa, qb, |base, o| {
        for &off in &o[1..] {
            tile[base | off] *= alpha;
        }
    });
}

#[inline(always)]
fn apply_rzz_in_tile(tile: &mut [f64], qa: usize, qb: usize, c: f64, s: f64) {
    let len = tile.len();
    for_each_2q_block(len, qa, qb, |base, o| {
        // (IX, ZY) -> (c*IX - s*ZY, s*IX + c*ZY)
        let (a, b) = (tile[base | o[1]], tile[base | o[14]]);
        tile[base | o[1]] = c * a - s * b;
        tile[base | o[14]] = s * a + c * b;
        // (IY, ZX) -> (c*IY + s*ZX, -s*IY + c*ZX)
        let (a, b) = (tile[base | o[2]], tile[base | o[13]]);
        tile[base | o[2]] = c * a + s * b;
        tile[base | o[13]] = -s * a + c * b;
        // (XI, YZ) -> (c*XI - s*YZ, s*XI + c*YZ)
        let (a, b) = (tile[base | o[4]], tile[base | o[11]]);
        tile[base | o[4]] = c * a - s * b;
        tile[base | o[11]] = s * a + c * b;
        // (YI, XZ) -> (c*YI + s*XZ, -s*YI + c*XZ)
        let (a, b) = (tile[base | o[8]], tile[base | o[7]]);
        tile[base | o[8]] = c * a + s * b;
        tile[base | o[7]] = -s * a + c * b;
    });
}

#[inline(always)]
fn apply_mat2_in_tile(tile: &mut [f64], qa: usize, qb: usize, m: &[[f64; 16]; 16]) {
    let len = tile.len();
    for_each_2q_block(len, qa, qb, |base, o| {
        let mut v = [0.0_f64; 16];
        for k in 0..16 {
            v[k] = tile[base | o[k]];
        }
        for (r, row) in m.iter().enumerate() {
            let mut acc = 0.0_f64;
            for k in 0..16 {
                acc = row[k].mul_add(v[k], acc);
            }
            tile[base | o[r]] = acc;
        }
    });
}

enum LocalOp<'a> {
    Diag1 {
        q: usize,
        d: [f64; 4],
    },
    Mat1 {
        q: usize,
        m: [[f64; 4]; 4],
    },
    Cx {
        ctrl: usize,
        tgt: usize,
    },
    Cz {
        a: usize,
        b: usize,
    },
    Swap {
        a: usize,
        b: usize,
    },
    Depol2 {
        a: usize,
        b: usize,
        alpha: f64,
    },
    Rzz {
        a: usize,
        b: usize,
        c: f64,
        s: f64,
    },
    Mat2 {
        a: usize,
        b: usize,
        m: &'a [[f64; 16]; 16],
    },
}

fn apply_local_ops(tile: &mut [f64], ops: &[LocalOp<'_>]) {
    for op in ops {
        match *op {
            LocalOp::Diag1 { q, d } => apply_diag1_in_tile(tile, q, d),
            LocalOp::Mat1 { q, ref m } => apply_mat1_in_tile(tile, q, m),
            LocalOp::Cx { ctrl, tgt } => apply_cx_in_tile(tile, ctrl, tgt),
            LocalOp::Cz { a, b } => apply_cz_in_tile(tile, a, b),
            LocalOp::Swap { a, b } => apply_swap_in_tile(tile, a, b),
            LocalOp::Depol2 { a, b, alpha } => apply_depol2_in_tile(tile, a, b, alpha),
            LocalOp::Rzz { a, b, c, s } => apply_rzz_in_tile(tile, a, b, c, s),
            LocalOp::Mat2 { a, b, m } => apply_mat2_in_tile(tile, a, b, m),
        }
    }
}

fn build_ptm_run_offsets(high: &[usize]) -> Vec<usize> {
    let mut offsets = vec![0usize; 1usize << (2 * high.len())];
    let mut len = 1usize;
    for &q in high {
        let s = 1usize << (2 * q);
        for d in 1..4 {
            let add = d * s;
            let dst = d * len;
            for i in 0..len {
                offsets[dst + i] = offsets[i] | add;
            }
        }
        len <<= 2;
    }
    offsets
}

#[inline(always)]
fn ptm_outer_base(rest: &[usize], outer: usize) -> usize {
    let mut base = 0usize;
    for (j, &q) in rest.iter().enumerate() {
        let digit = (outer >> (2 * j)) & 3;
        base |= digit << (2 * q);
    }
    base
}

/// Execute planned PTM tiles over the host `4^n` real buffer.
pub(crate) fn execute_ptm_tiles_cpu(state: &mut [f64], n: usize, ops: &[PtmOp], tiles: &[PtmTile]) {
    assert!(n > 0 && n <= 24, "PTM width {n} out of range 1..=24");
    assert_eq!(
        state.len(),
        1usize << (2 * n),
        "PTM state length {} does not match 4^{n}",
        state.len()
    );
    for tile in tiles {
        let mut map = [usize::MAX; 32];
        for (local, &g) in tile.qubits.iter().enumerate() {
            map[g] = local;
        }
        let local_ops: Vec<LocalOp<'_>> = tile
            .op_indices
            .iter()
            .map(|&idx| match &ops[idx] {
                PtmOp::Diag1 { q, d } => LocalOp::Diag1 { q: map[*q], d: *d },
                PtmOp::Mat1 { q, m } => LocalOp::Mat1 { q: map[*q], m: *m },
                PtmOp::Cx { control, target } => LocalOp::Cx {
                    ctrl: map[*control],
                    tgt: map[*target],
                },
                PtmOp::Cz { a, b } => LocalOp::Cz {
                    a: map[*a],
                    b: map[*b],
                },
                PtmOp::Swap { a, b } => LocalOp::Swap {
                    a: map[*a],
                    b: map[*b],
                },
                PtmOp::Depol2 { a, b, alpha } => LocalOp::Depol2 {
                    a: map[*a],
                    b: map[*b],
                    alpha: *alpha,
                },
                PtmOp::Rzz { a, b, c, s } => LocalOp::Rzz {
                    a: map[*a],
                    b: map[*b],
                    c: *c,
                    s: *s,
                },
                PtmOp::Mat2 { a, b, m } => LocalOp::Mat2 {
                    a: map[*a],
                    b: map[*b],
                    m: m.as_ref(),
                },
            })
            .collect();

        if tile.qubits.len() == n {
            apply_local_ops(state, &local_ops);
            continue;
        }

        let low_q = tile
            .qubits
            .iter()
            .enumerate()
            .take_while(|&(i, &q)| i == q)
            .count();
        let high = &tile.qubits[low_q..];
        let rest: Vec<usize> = (0..n).filter(|&q| map[q] == usize::MAX).collect();
        let tile_len = 1usize << (2 * tile.qubits.len());
        let run_len = 1usize << (2 * low_q);
        let outer_count = 1usize << (2 * rest.len());

        if high.is_empty() {
            // Contiguous chunks of `tile_len` f64s: operate directly in place!
            let run_chunk = |chunk: &mut [f64]| {
                if chunk.iter().all(|&x| x == 0.0) {
                    return;
                }
                apply_local_ops(chunk, &local_ops);
            };
            #[cfg(feature = "parallel")]
            if n >= PAR_PTM_THRESHOLD_QUBITS && !crate::backend::serial_kernels() {
                use rayon::prelude::*;
                state.par_chunks_exact_mut(tile_len).for_each(run_chunk);
                continue;
            }
            for chunk in state.chunks_exact_mut(tile_len) {
                run_chunk(chunk);
            }
            continue;
        }

        let run_offsets = build_ptm_run_offsets(high);
        let run_one = |base_ptr: *mut f64, outer: usize| {
            let base = ptm_outer_base(&rest, outer);
            with_ptm_tile(tile_len, |buf| {
                // SAFETY: `outer`, `run_offsets`, and `0..run_len` partition the `2*n` bit
                // positions disjointly, so distinct `outer` iterations touch disjoint slices
                // inside `state` of length `4^n`.
                unsafe {
                    for (c, &off) in run_offsets.iter().enumerate() {
                        std::ptr::copy_nonoverlapping(
                            base_ptr.add(base | off),
                            buf.as_mut_ptr().add(c * run_len),
                            run_len,
                        );
                    }
                }
                if buf.iter().all(|&x| x == 0.0) {
                    return;
                }
                apply_local_ops(buf, &local_ops);
                // SAFETY: inverse of the gather above over the same disjoint runs.
                unsafe {
                    for (c, &off) in run_offsets.iter().enumerate() {
                        std::ptr::copy_nonoverlapping(
                            buf.as_ptr().add(c * run_len),
                            base_ptr.add(base | off),
                            run_len,
                        );
                    }
                }
            });
        };

        #[cfg(feature = "parallel")]
        if n >= PAR_PTM_THRESHOLD_QUBITS && !crate::backend::serial_kernels() {
            use crate::backend::SendMutPtr;
            use rayon::prelude::*;
            let ptr = SendMutPtr(state.as_mut_ptr());
            (0..outer_count).into_par_iter().for_each(|outer| {
                run_one(ptr.ptr(), outer);
            });
            continue;
        }
        let ptr = state.as_mut_ptr();
        for outer in 0..outer_count {
            run_one(ptr, outer);
        }
    }
}
