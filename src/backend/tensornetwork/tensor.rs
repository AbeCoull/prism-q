//! Dense tensors, the buffer pool and the transpose and contraction kernels.

use std::borrow::Cow;

use num_complex::Complex64;
use smallvec::SmallVec;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[cfg(feature = "parallel")]
use crate::backend::MIN_PAR_ELEMS;
#[cfg(feature = "parallel")]
use crate::backend::gemm::{
    MIN_FAER_PAR_WORK, MIN_FAER_SEQ_GEMM_WORK, faer_gemm_nn, faer_gemm_nn_seq,
};

use super::LegId;

/// Dense multidimensional tensor with named legs for contraction.
///
/// Legs with matching `LegId` across two tensors are contracted (summed over)
/// when those tensors are pairwise contracted.
#[derive(Clone, Debug)]
pub(super) struct Tensor {
    pub(super) data: Vec<Complex64>,
    pub(super) shape: SmallVec<[usize; 6]>,
    pub(super) legs: SmallVec<[LegId; 6]>,
}

impl Tensor {
    pub(super) fn num_elements(&self) -> usize {
        self.shape.iter().product()
    }

    pub(super) fn rank(&self) -> usize {
        self.legs.len()
    }
}

/// Elements from which a freed buffer enters the small reuse tier, 1 KiB.
const POOL_SMALL_MIN_ELEMENTS: usize = 1 << 6;

/// Elements from which a freed buffer enters the large reuse tier, 512 KiB.
const POOL_MIN_ELEMENTS: usize = 1 << 15;

/// Freed buffers each tier of a [`BufferPool`] holds at once: the two operands
/// and two transposes one contraction step releases.
const POOL_BUFFERS: usize = 4;

/// Tensor buffers one plan replay frees and reuses across two size tiers.
///
/// Tracking allocation capacity rather than logical length lets a buffer
/// truncated for a smaller intermediate satisfy a later larger request
/// without reallocating or faulting fresh pages.
#[derive(Default)]
pub(super) struct BufferPool {
    free: Vec<Vec<Complex64>>,
    free_small: Vec<Vec<Complex64>>,
}

impl BufferPool {
    /// A buffer of `len` elements whose contents the caller overwrites.
    pub(super) fn take(&mut self, len: usize) -> Vec<Complex64> {
        self.reuse(len)
            .unwrap_or_else(|| vec![Complex64::new(0.0, 0.0); len])
    }

    fn take_zeroed(&mut self, len: usize) -> Vec<Complex64> {
        let zero = Complex64::new(0.0, 0.0);
        match self.reuse(len) {
            Some(mut buf) => {
                buf.fill(zero);
                buf
            }
            None => vec![zero; len],
        }
    }

    /// The smallest held buffer with capacity at least `len`, resized to `len`.
    fn reuse_from(list: &mut Vec<Vec<Complex64>>, len: usize) -> Option<Vec<Complex64>> {
        let (index, _) = list
            .iter()
            .enumerate()
            .filter(|(_, buf)| buf.capacity() >= len)
            .min_by_key(|(_, buf)| buf.capacity())?;
        let mut buf = list.swap_remove(index);
        if buf.len() >= len {
            buf.truncate(len);
        } else {
            buf.resize(len, Complex64::new(0.0, 0.0));
        }
        Some(buf)
    }

    fn reuse(&mut self, len: usize) -> Option<Vec<Complex64>> {
        if len >= POOL_MIN_ELEMENTS {
            Self::reuse_from(&mut self.free, len)
        } else if len >= POOL_SMALL_MIN_ELEMENTS {
            Self::reuse_from(&mut self.free_small, len)
        } else {
            None
        }
    }

    fn give_to(list: &mut Vec<Vec<Complex64>>, buf: Vec<Complex64>) {
        if list.len() == POOL_BUFFERS {
            let (index, smallest) = list
                .iter()
                .enumerate()
                .min_by_key(|(_, held)| held.capacity())
                .expect("a full pool holds buffers");
            if smallest.capacity() >= buf.capacity() {
                return;
            }
            list.swap_remove(index);
        }
        list.push(buf);
    }

    /// Hold `buf` for reuse in its capacity tier, displacing the smallest held
    /// buffer when that tier is full.
    pub(super) fn give(&mut self, buf: Vec<Complex64>) {
        let cap = buf.capacity();
        if cap >= POOL_MIN_ELEMENTS {
            Self::give_to(&mut self.free, buf);
        } else if cap >= POOL_SMALL_MIN_ELEMENTS {
            Self::give_to(&mut self.free_small, buf);
        }
    }
}

/// Extent and source stride of each output axis, in output order.
type Axes = SmallVec<[(usize, usize); 6]>;

/// Source elements a tiled transpose reads per contiguous run, two cache lines.
const TRANSPOSE_TILE: usize = 8;

/// Elements from which a strided transpose tiles its reads: twice the tile budget,
/// 512 KiB on the x86 cores measured, past a private L2.
#[inline(always)]
fn transpose_tile_min() -> usize {
    2 * crate::platform::cache::tile_budget_bytes() / size_of::<Complex64>()
}

/// Output axes of `perm` over a tensor of `shape`, with neighbours that stay
/// adjacent in the source merged into one axis and unit extents dropped.
///
/// Merging keeps every walk below on the fewest axes: a permutation that moves
/// a few legs of a rank-20 tensor becomes a handful of long runs.
fn fused_axes(shape: &[usize], perm: &[usize]) -> Axes {
    let mut strides: SmallVec<[usize; 6]> = SmallVec::from_elem(0, shape.len());
    let mut stride = 1;
    for (axis, &extent) in shape.iter().enumerate().rev() {
        strides[axis] = stride;
        stride *= extent;
    }
    let mut axes = Axes::new();
    for &old in perm {
        let (extent, stride) = (shape[old], strides[old]);
        if extent == 1 {
            continue;
        }
        match axes.last_mut() {
            Some((outer_extent, outer_stride)) if *outer_stride == stride * extent => {
                *outer_extent *= extent;
                *outer_stride = stride;
            }
            _ => axes.push((extent, stride)),
        }
    }
    if axes.is_empty() {
        axes.push((1, 1));
    }
    axes
}

/// Source offset of a row-major walk over `axes`.
struct Odometer<'a> {
    axes: &'a [(usize, usize)],
    counter: SmallVec<[usize; 6]>,
    offset: usize,
}

impl<'a> Odometer<'a> {
    /// Start the walk at row-major index `start`; only a nonzero start divides.
    fn new(axes: &'a [(usize, usize)], start: usize) -> Self {
        let mut counter: SmallVec<[usize; 6]> = SmallVec::from_elem(0, axes.len());
        let mut offset = 0;
        let mut rem = start;
        if start != 0 {
            for (slot, &(extent, stride)) in counter.iter_mut().zip(axes).rev() {
                *slot = rem % extent;
                rem /= extent;
                offset += *slot * stride;
            }
        }
        Self {
            axes,
            counter,
            offset,
        }
    }

    #[inline(always)]
    fn advance(&mut self) {
        for (slot, &(extent, stride)) in self.counter.iter_mut().zip(self.axes).rev() {
            *slot += 1;
            self.offset += stride;
            if *slot < extent {
                return;
            }
            *slot = 0;
            self.offset -= stride * extent;
        }
    }
}

/// Write `out`, the output elements from index `start`, as whole runs of the
/// innermost axis, which the source holds contiguously.
fn transpose_runs(out: &mut [Complex64], src: &[Complex64], axes: &[(usize, usize)], start: usize) {
    let (run, _) = axes[axes.len() - 1];
    let mut outer = Odometer::new(&axes[..axes.len() - 1], start / run);
    for dst in out.chunks_exact_mut(run) {
        dst.copy_from_slice(&src[outer.offset..outer.offset + run]);
        outer.advance();
    }
}

/// Write `out`, `TILE` consecutive indices of the contiguous source axis `b`
/// starting at output index `start`.
///
/// Output index is `prefix | b | mid | inner`. Walking `b` innermost reads whole
/// cache lines of the source and writes the tile's output rows in step, where the
/// plain output-order walk reads one element per line on a strided inner axis.
fn transpose_tile<const TILE: usize>(
    out: &mut [Complex64],
    src: &[Complex64],
    axes: &[(usize, usize)],
    b: usize,
    start: usize,
) {
    let (inner_extent, inner_stride) = axes[axes.len() - 1];
    let mid = &axes[b + 1..axes.len() - 1];
    let row: usize = axes[b + 1..].iter().map(|&(extent, _)| extent).product();
    let (b_extent, _) = axes[b];
    let first = start / row;
    let base = Odometer::new(&axes[..b], first / b_extent).offset + first % b_extent;

    let mut walk = Odometer::new(mid, 0);
    for mid_out in (0..row).step_by(inner_extent) {
        let mut from = base + walk.offset;
        for a in 0..inner_extent {
            let lane = &src[from..from + TILE];
            for (t, &value) in lane.iter().enumerate() {
                out[t * row + mid_out + a] = value;
            }
            from += inner_stride;
        }
        walk.advance();
    }
}

fn dispatch_transpose_tile<const TILE: usize>(
    out: &mut [Complex64],
    src: &[Complex64],
    axes: &[(usize, usize)],
    b: usize,
    b_extent: usize,
) {
    let row: usize = axes[b + 1..].iter().map(|&(extent, _)| extent).product();
    let part = TILE * row;
    let per_task = (MIN_TRANSPOSE_TASK / part).max(1);
    let chunk = part * gcd(b_extent / TILE, per_task);
    for_each_chunk(out, chunk, |start, dst| {
        for (index, piece) in dst.chunks_exact_mut(part).enumerate() {
            transpose_tile::<TILE>(piece, src, axes, b, start + index * part);
        }
    });
}

/// Write `out`, the output elements from index `start`, peeling the innermost
/// strided axis out of the odometer walk.
fn transpose_elements(
    out: &mut [Complex64],
    src: &[Complex64],
    axes: &[(usize, usize)],
    start: usize,
) {
    match axes {
        [(_, s0)] => {
            let mut off = start * s0;
            for slot in out {
                *slot = src[off];
                off += s0;
            }
        }
        [(_, s0), (e1, s1)] => {
            let first = start / e1;
            for (i, dst) in out.chunks_exact_mut(*e1).enumerate() {
                let mut off = (first + i) * s0;
                for slot in dst {
                    *slot = src[off];
                    off += s1;
                }
            }
        }
        [(_, s0), (e1, s1), (e2, s2)] => {
            let row = start / e2;
            let mut i0 = row / e1;
            let mut i1 = row % e1;
            for dst in out.chunks_exact_mut(*e2) {
                let mut off = i0 * s0 + i1 * s1;
                for slot in dst {
                    *slot = src[off];
                    off += s2;
                }
                i1 += 1;
                if i1 == *e1 {
                    i1 = 0;
                    i0 += 1;
                }
            }
        }
        _ => {
            let (inner_extent, inner_stride) = axes[axes.len() - 1];
            let mut outer = Odometer::new(&axes[..axes.len() - 1], start / inner_extent);
            for dst in out.chunks_exact_mut(inner_extent) {
                let mut off = outer.offset;
                for slot in dst {
                    *slot = src[off];
                    off += inner_stride;
                }
                outer.advance();
            }
        }
    }
}

/// Fill `out` with `src` read along `axes`.
///
/// Contiguous runs copy whole. A strided inner axis on a tensor past
/// [`transpose_tile_min`] tiles over the contiguous source axis in width 8, 4,
/// or 2; smaller tensors peel the inner strided axis directly.
fn transpose_into(out: &mut [Complex64], src: &[Complex64], axes: &[(usize, usize)]) {
    let (inner_extent, inner_stride) = axes[axes.len() - 1];
    if inner_stride == 1 && inner_extent >= 2 {
        if axes.len() == 1 {
            out.copy_from_slice(src);
            return;
        }
        let chunk = inner_extent * (MIN_TRANSPOSE_TASK / inner_extent).max(1);
        return for_each_chunk(out, chunk, |start, dst| {
            transpose_runs(dst, src, axes, start)
        });
    }
    if inner_stride != 1 && out.len() >= transpose_tile_min() {
        let b = axes
            .iter()
            .position(|&(_, stride)| stride == 1)
            .expect("the source's last axis has unit stride");
        let (b_extent, _) = axes[b];
        if b_extent % TRANSPOSE_TILE == 0 {
            return dispatch_transpose_tile::<TRANSPOSE_TILE>(out, src, axes, b, b_extent);
        }
        if b_extent % 4 == 0 {
            return dispatch_transpose_tile::<4>(out, src, axes, b, b_extent);
        }
        if b_extent % 2 == 0 {
            return dispatch_transpose_tile::<2>(out, src, axes, b, b_extent);
        }
    }
    let chunk = if axes.len() == 1 {
        MIN_TRANSPOSE_TASK
    } else {
        inner_extent * (MIN_TRANSPOSE_TASK / inner_extent).max(1)
    };
    for_each_chunk(out, chunk, |start, dst| {
        transpose_elements(dst, src, axes, start)
    })
}

/// Output elements below which a transpose task is not worth a Rayon split.
#[cfg(feature = "parallel")]
const MIN_TRANSPOSE_TASK: usize = MIN_PAR_ELEMS;
#[cfg(not(feature = "parallel"))]
const MIN_TRANSPOSE_TASK: usize = usize::MAX;

/// Run `body` over `out` in `chunk`-sized pieces with each piece's start index,
/// in parallel when there is more than one.
fn for_each_chunk(
    out: &mut [Complex64],
    chunk: usize,
    body: impl Fn(usize, &mut [Complex64]) + Sync,
) {
    #[cfg(feature = "parallel")]
    if out.len() > chunk && !crate::backend::serial_kernels() {
        out.par_chunks_mut(chunk)
            .enumerate()
            .for_each(|(index, dst)| body(index * chunk, dst));
        return;
    }
    let _ = chunk;
    body(0, out);
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// Transpose a tensor by permuting its axes.
///
/// `perm[new_axis] = old_axis`. The output tensor has shape
/// `[input.shape[perm[0]], input.shape[perm[1]], ...]`.
pub(super) fn transpose(t: &Tensor, perm: &[usize]) -> Tensor {
    transpose_with(t, perm, &mut BufferPool::default())
}

/// [`transpose`] into a buffer from `pool`.
fn transpose_with(t: &Tensor, perm: &[usize], pool: &mut BufferPool) -> Tensor {
    debug_assert_eq!(perm.len(), t.rank());
    let shape: SmallVec<[usize; 6]> = perm.iter().map(|&p| t.shape[p]).collect();
    let legs: SmallVec<[LegId; 6]> = perm.iter().map(|&p| t.legs[p]).collect();
    let mut data = pool.take(t.num_elements());
    transpose_into(&mut data, &t.data, &fused_axes(&t.shape, perm));
    Tensor { data, shape, legs }
}

/// Add the product of the length `k` row `a_row` with the row-major `k` by `n`
/// operand `b` into `c_row`, skipping the zero entries of `a_row`.
#[inline(always)]
fn accumulate_row(c_row: &mut [Complex64], a_row: &[Complex64], b: &[Complex64], n: usize) {
    let zero = Complex64::new(0.0, 0.0);
    for (j, &a_val) in a_row.iter().enumerate() {
        if a_val == zero {
            continue;
        }
        let b_row = &b[j * n..(j + 1) * n];
        for (c_elem, &b_val) in c_row.iter_mut().zip(b_row) {
            *c_elem += a_val * b_val;
        }
    }
}

/// Contract two tensors over shared legs (matching LegId).
///
/// Standard tensordot: find shared legs, reshape both to 2D matrices,
/// multiply, reshape result.
pub(super) fn contract(a: &Tensor, b: &Tensor) -> Tensor {
    contract_with(a, b, &mut BufferPool::default())
}

/// [`contract`] with its transposes and result drawn from `pool`, and the
/// transposes handed back to it.
pub(super) fn contract_with(a: &Tensor, b: &Tensor, pool: &mut BufferPool) -> Tensor {
    let mut a_shared: SmallVec<[usize; 4]> = SmallVec::new();
    let mut b_shared: SmallVec<[usize; 4]> = SmallVec::new();
    for (ai, &a_leg) in a.legs.iter().enumerate() {
        for (bi, &b_leg) in b.legs.iter().enumerate() {
            if a_leg == b_leg {
                a_shared.push(ai);
                b_shared.push(bi);
            }
        }
    }

    let a_free: SmallVec<[usize; 6]> = (0..a.rank()).filter(|i| !a_shared.contains(i)).collect();
    let b_free: SmallVec<[usize; 6]> = (0..b.rank()).filter(|i| !b_shared.contains(i)).collect();

    let mut a_perm: SmallVec<[usize; 6]> = SmallVec::new();
    a_perm.extend_from_slice(&a_free);
    a_perm.extend_from_slice(&a_shared);

    let mut b_perm: SmallVec<[usize; 6]> = SmallVec::new();
    b_perm.extend_from_slice(&b_shared);
    b_perm.extend_from_slice(&b_free);

    let a_t = if a_perm.iter().enumerate().all(|(i, &p)| i == p) {
        Cow::Borrowed(a)
    } else {
        Cow::Owned(transpose_with(a, &a_perm, pool))
    };

    let b_t = if b_perm.iter().enumerate().all(|(i, &p)| i == p) {
        Cow::Borrowed(b)
    } else {
        Cow::Owned(transpose_with(b, &b_perm, pool))
    };

    let m: usize = a_free.iter().map(|&i| a.shape[i]).product::<usize>().max(1);
    let k: usize = a_shared
        .iter()
        .map(|&i| a.shape[i])
        .product::<usize>()
        .max(1);
    let n: usize = b_free.iter().map(|&i| b.shape[i]).product::<usize>().max(1);

    #[cfg(feature = "parallel")]
    let work = m * k * n;
    #[cfg(feature = "parallel")]
    let faer = work >= MIN_FAER_SEQ_GEMM_WORK;
    #[cfg(not(feature = "parallel"))]
    let faer = false;
    let mut c_data = if faer {
        pool.take(m * n)
    } else {
        pool.take_zeroed(m * n)
    };

    #[cfg(feature = "parallel")]
    let done = if faer {
        if work >= MIN_FAER_PAR_WORK && !crate::backend::serial_kernels() {
            crate::backend::hybrid::on_narrow_pool(true, || {
                faer_gemm_nn(&mut c_data, &a_t.data, &b_t.data, m, k, n);
            });
        } else {
            faer_gemm_nn_seq(&mut c_data, &a_t.data, &b_t.data, m, k, n);
        }
        true
    } else {
        false
    };
    #[cfg(not(feature = "parallel"))]
    let done = false;
    if !done {
        for i in 0..m {
            accumulate_row(
                &mut c_data[i * n..(i + 1) * n],
                &a_t.data[i * k..(i + 1) * k],
                &b_t.data,
                n,
            );
        }
    }

    if let Cow::Owned(t) = a_t {
        pool.give(t.data);
    }
    if let Cow::Owned(t) = b_t {
        pool.give(t.data);
    }

    let mut result_shape: SmallVec<[usize; 6]> = SmallVec::new();
    let mut result_legs: SmallVec<[LegId; 6]> = SmallVec::new();
    for &i in &a_free {
        result_shape.push(a.shape[i]);
        result_legs.push(a.legs[i]);
    }
    for &i in &b_free {
        result_shape.push(b.shape[i]);
        result_legs.push(b.legs[i]);
    }

    if result_shape.is_empty() {
        result_shape.push(1);
    }

    Tensor {
        data: c_data,
        shape: result_shape,
        legs: result_legs,
    }
}
