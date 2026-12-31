//! Arbitrary-width dense, diagonal, permutation, and controlled unitary kernels
//! for CPU statevectors.
//!
//! Matrices of width `k <= 4` stay on a stack-allocated gather-scatter fast path;
//! wider matrices batch bases into thread-local scratch buffers and dispatch to
//! `faer` complex GEMM (with a scalar fallback when `parallel` is disabled).

use std::cell::RefCell;

use num_complex::Complex64;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use smallvec::SmallVec;

use crate::backend::validate::insert_zero_bits;
#[cfg(feature = "parallel")]
use crate::backend::{MIN_PAR_ITERS, SendPtr, kernel_parallel_qubits, serial_shot};
use crate::gates::{UnitaryData, UnitaryStructure};

/// Width cutoff below which the stack-allocated scalar gather-scatter path runs.
const SMALL_UNITARY_MAX_QUBITS: usize = 4;

/// Columns grouped into one batched GEMM call for `k >= 4` dense unitaries.
const BATCH_COLS: usize = 64;

/// Columns grouped into one batched GEMM call for `k == 3` (`dim == 8`), so
/// `8 * 8 * 256 = 16,384` meets [`MIN_FAER_BATCH_WORK`] while staying in L1 cache.
const BATCH_COLS_3Q: usize = 256;

/// Minimum `dim * dim * batch` work for `faer` GEMM to beat scalar matmul.
#[cfg(feature = "parallel")]
const MIN_FAER_BATCH_WORK: usize = 1 << 14;

/// Minimum total complex multiply-adds (`num_bases * dim * dim`) to parallelize
/// wide unitary sweeps across Rayon workers even below `PARALLEL_THRESHOLD_QUBITS`.
#[cfg(feature = "parallel")]
const MIN_WIDE_PAR_WORK: usize = 1 << 17;

#[inline(always)]
fn batch_cols_for_dim(dim: usize) -> usize {
    if dim < 16 { BATCH_COLS_3Q } else { BATCH_COLS }
}

/// Whether `k`-qubit dense matrix multiplication over `num_bases` blocks should
/// route through batched `faer` GEMM rather than the stack scalar fast path.
#[inline(always)]
fn use_wide_batched(k: usize, num_bases: usize) -> bool {
    #[cfg(feature = "parallel")]
    {
        match k {
            0..=2 => false,
            3 => num_bases >= (1 << 13), // n >= 16
            4 => num_bases >= (1 << 10), // n >= 14
            _ => true,
        }
    }
    #[cfg(not(feature = "parallel"))]
    {
        let _ = num_bases;
        k > SMALL_UNITARY_MAX_QUBITS
    }
}

struct UnitaryScratch {
    in_buf: Vec<Complex64>,
    out_buf: Vec<Complex64>,
    bases: Vec<usize>,
}

impl UnitaryScratch {
    fn new() -> Self {
        Self {
            in_buf: Vec::new(),
            out_buf: Vec::new(),
            bases: Vec::new(),
        }
    }

    fn prepare_buffers(&mut self, len: usize) {
        if self.in_buf.len() < len {
            self.in_buf.resize(len, Complex64::new(0.0, 0.0));
        }
        if self.out_buf.len() < len {
            self.out_buf.resize(len, Complex64::new(0.0, 0.0));
        }
    }
}

thread_local! {
    static UNITARY_SCRATCH: RefCell<UnitaryScratch> = RefCell::new(UnitaryScratch::new());
}

/// Gather offsets for a `k`-qubit matrix (`targets[0]` = MSB) when `k <= 4`.
#[inline(always)]
pub(super) fn unitary_offsets(targets: &[usize]) -> [usize; 1 << SMALL_UNITARY_MAX_QUBITS] {
    let k = targets.len();
    let mut offsets = [0usize; 1 << SMALL_UNITARY_MAX_QUBITS];
    for (m, offset) in offsets.iter_mut().enumerate().take(1 << k) {
        for (i, &target) in targets.iter().enumerate() {
            *offset |= ((m >> (k - 1 - i)) & 1) << target;
        }
    }
    offsets
}

/// Targets sorted ascending for `k <= 4`, matching the Kani proof interface.
#[cfg(any(kani, test))]
#[inline(always)]
pub(super) fn sorted_unitary_targets(targets: &[usize]) -> [usize; SMALL_UNITARY_MAX_QUBITS] {
    let mut sorted = [0usize; SMALL_UNITARY_MAX_QUBITS];
    sorted[..targets.len()].copy_from_slice(targets);
    sorted[..targets.len()].sort_unstable();
    sorted
}

/// Gather offsets for an arbitrary `k`-qubit matrix (`targets[0]` = MSB).
pub(crate) fn unitary_offsets_vec(targets: &[usize]) -> Vec<usize> {
    let k = targets.len();
    let dim = 1usize << k;
    let mut offsets = vec![0usize; dim];
    for (m, offset) in offsets.iter_mut().enumerate() {
        let mut off = 0usize;
        for (i, &target) in targets.iter().enumerate() {
            off |= ((m >> (k - 1 - i)) & 1) << target;
        }
        *offset = off;
    }
    offsets
}

#[inline(always)]
fn sorted_targets_small(targets: &[usize]) -> SmallVec<[usize; 12]> {
    let mut sorted: SmallVec<[usize; 12]> = targets.iter().copied().collect();
    sorted.sort_unstable();
    sorted
}

#[inline(always)]
fn assert_unitary_args(state_len: usize, targets: &[usize], sorted: &[usize], mat_len: usize) {
    let k = targets.len();
    assert!(
        state_len.is_power_of_two(),
        "statevector length must be a power of two, got {state_len}"
    );
    let num_qubits = state_len.trailing_zeros() as usize;
    assert!(
        k <= num_qubits,
        "unitary target count {k} exceeds register width {num_qubits}"
    );
    for pair in sorted.windows(2) {
        assert!(
            pair[0] < pair[1],
            "unitary targets must be distinct, got duplicate qubit {}",
            pair[0]
        );
    }
    if let Some(&max_q) = sorted.last() {
        assert!(
            max_q < num_qubits,
            "unitary target {max_q} out of range for {num_qubits}-qubit state"
        );
    }
    let dim = crate::limits::checked_pow2(k).expect("unitary dimension overflow");
    let needed = dim
        .checked_mul(dim)
        .expect("unitary matrix length overflow");
    assert!(
        mat_len >= needed,
        "unitary matrix length {mat_len} smaller than required {needed}"
    );
}

/// `state[base + offsets[r]] = sum_c mat[r * dim + c] * state[base + offsets[c]]`
/// over the `dim` amplitudes one base index selects, `amps` the gather buffer.
///
/// # Safety
/// `base + off` must index the buffer behind `ptr` for every entry of
/// `offsets`, `mat.len() >= dim * dim` where `dim = offsets.len()`, and nothing
/// else may touch those amplitudes meanwhile.
#[inline(always)]
unsafe fn apply_unitary_at(
    ptr: *mut Complex64,
    base: usize,
    offsets: &[usize],
    mat: &[Complex64],
    amps: &mut [Complex64],
) {
    let dim = offsets.len();
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe {
        for (slot, &off) in amps.iter_mut().zip(offsets) {
            *slot = *ptr.add(base + off);
        }
        for (row, &off) in offsets.iter().enumerate() {
            let coeffs = mat.get_unchecked(row * dim..(row + 1) * dim);
            let mut acc = Complex64::new(0.0, 0.0);
            for (c, a) in coeffs.iter().zip(amps.iter()) {
                acc += c * a;
            }
            *ptr.add(base + off) = acc;
        }
    }
}

/// Compute `out = mat * inp` where `mat` is row-major `dim x dim` and `inp`,
/// `out` are row-major `dim x cols`.
#[inline]
fn matmul_row_batch(
    mat: &[Complex64],
    inp: &[Complex64],
    out: &mut [Complex64],
    dim: usize,
    cols: usize,
    allow_par: bool,
) {
    debug_assert_eq!(mat.len(), dim * dim);
    debug_assert_eq!(inp.len(), dim * cols);
    debug_assert_eq!(out.len(), dim * cols);

    if cols == 1 {
        for (r, out_val) in out.iter_mut().enumerate().take(dim) {
            let row = &mat[r * dim..(r + 1) * dim];
            let mut acc = Complex64::new(0.0, 0.0);
            for (c, a) in row.iter().zip(inp.iter()) {
                acc += c * a;
            }
            *out_val = acc;
        }
        return;
    }

    #[cfg(feature = "parallel")]
    {
        let work = dim * dim * cols;
        if work >= MIN_FAER_BATCH_WORK {
            use faer::linalg::matmul::matmul;
            use faer::{Accum, MatMut, MatRef};
            // Row-major C = U * B equals col-major C^T = B^T * U^T, where
            // B^T is (cols x dim) col-major and U^T is (dim x dim) col-major.
            let out_cm = MatMut::from_column_major_slice_mut(out, cols, dim);
            let inp_cm = MatRef::from_column_major_slice(inp, cols, dim);
            let mat_cm = MatRef::from_column_major_slice(mat, dim, dim);
            let par = if allow_par {
                crate::backend::gemm::faer_par(work)
            } else {
                faer::Par::Seq
            };
            matmul(
                out_cm,
                Accum::Replace,
                inp_cm,
                mat_cm,
                Complex64::new(1.0, 0.0),
                par,
            );
            return;
        }
    }
    let _ = allow_par;

    out.fill(Complex64::new(0.0, 0.0));
    for (r, out_row) in out.chunks_exact_mut(cols).enumerate() {
        let m_row = &mat[r * dim..(r + 1) * dim];
        for (&mv, in_row) in m_row.iter().zip(inp.chunks_exact(cols)) {
            if mv.re == 0.0 && mv.im == 0.0 {
                continue;
            }
            for (o, &iv) in out_row.iter_mut().zip(in_row) {
                *o += mv * iv;
            }
        }
    }
}

/// Compute `out = mat * inp` where `mat` is row-major `dim x dim` and `inp`,
/// `out` are column-major `dim x cols` (matching contiguous bottom-qubit blocks).
#[inline]
fn matmul_col_batch(
    mat: &[Complex64],
    inp: &[Complex64],
    out: &mut [Complex64],
    dim: usize,
    cols: usize,
    allow_par: bool,
) {
    debug_assert_eq!(mat.len(), dim * dim);
    debug_assert_eq!(inp.len(), dim * cols);
    debug_assert_eq!(out.len(), dim * cols);

    #[cfg(feature = "parallel")]
    {
        let work = dim * dim * cols;
        if work >= MIN_FAER_BATCH_WORK {
            use faer::linalg::matmul::matmul;
            use faer::{Accum, MatMut, MatRef};
            let out_cm = MatMut::from_column_major_slice_mut(out, dim, cols);
            let mat_t = MatRef::from_column_major_slice(mat, dim, dim).transpose();
            let inp_cm = MatRef::from_column_major_slice(inp, dim, cols);
            let par = if allow_par {
                crate::backend::gemm::faer_par(work)
            } else {
                faer::Par::Seq
            };
            matmul(
                out_cm,
                Accum::Replace,
                mat_t,
                inp_cm,
                Complex64::new(1.0, 0.0),
                par,
            );
            return;
        }
    }
    let _ = allow_par;

    for col in 0..cols {
        let in_col = &inp[col * dim..(col + 1) * dim];
        let out_col = &mut out[col * dim..(col + 1) * dim];
        for (r, out_val) in out_col.iter_mut().enumerate() {
            let row = &mat[r * dim..(r + 1) * dim];
            let mut acc = Complex64::new(0.0, 0.0);
            for (c, a) in row.iter().zip(in_col.iter()) {
                acc += c * a;
            }
            *out_val = acc;
        }
    }
}

/// True when `targets == [k - 1, k - 2, ..., 0]`, so `offsets[m] == m` and each
/// base selects a contiguous `dim`-element slice of the statevector.
#[inline]
fn is_contiguous_bottom(targets: &[usize]) -> bool {
    let k = targets.len();
    targets.iter().enumerate().all(|(i, &q)| q == k - 1 - i)
}

/// Apply a dense `2^k x 2^k` matrix over `targets` sequentially.
pub(crate) fn apply_unitary_seq(state: &mut [Complex64], targets: &[usize], mat: &[Complex64]) {
    let k = targets.len();
    if k == 0 {
        return;
    }
    let sorted = sorted_targets_small(targets);
    assert_unitary_args(state.len(), targets, &sorted, mat.len());
    let dim = 1usize << k;
    let num_bases = state.len() >> k;

    if !use_wide_batched(k, num_bases) {
        let offsets = unitary_offsets(targets);
        let ptr = state.as_mut_ptr();
        let mut amps = [Complex64::new(0.0, 0.0); 1 << SMALL_UNITARY_MAX_QUBITS];
        for i in 0..num_bases {
            let base = insert_zero_bits(i, &sorted);
            // SAFETY: assert_unitary_args verified state length, distinct targets in
            // range, and mat.len() >= dim * dim; insert_zero_bits over ascending
            // targets maps each base index to disjoint amplitudes in bounds.
            unsafe {
                apply_unitary_at(ptr, base, &offsets[..dim], mat, &mut amps[..dim]);
            }
        }
        return;
    }

    apply_wide_dense(state, targets, &sorted, mat, false);
}

/// Apply a dense `2^k x 2^k` matrix over `targets` with Rayon parallelism.
#[cfg(feature = "parallel")]
pub(crate) fn par_apply_unitary(state: &mut [Complex64], targets: &[usize], mat: &[Complex64]) {
    let k = targets.len();
    if k == 0 {
        return;
    }
    let sorted = sorted_targets_small(targets);
    assert_unitary_args(state.len(), targets, &sorted, mat.len());
    let dim = 1usize << k;
    let num_bases = state.len() >> k;

    if !use_wide_batched(k, num_bases) {
        let offsets = unitary_offsets(targets);
        let ptr = SendPtr(state.as_mut_ptr());
        let sorted_arr = {
            let mut a = [0usize; SMALL_UNITARY_MAX_QUBITS];
            a[..k].copy_from_slice(&sorted);
            a
        };
        (0..num_bases)
            .into_par_iter()
            .with_min_len(MIN_PAR_ITERS)
            .for_each(move |i| {
                let mut amps = [Complex64::new(0.0, 0.0); 1 << SMALL_UNITARY_MAX_QUBITS];
                let base = insert_zero_bits(i, &sorted_arr[..k]);
                // SAFETY: assert_unitary_args verified state length, distinct targets in
                // range, and mat.len() >= dim * dim; insert_zero_bits over ascending
                // targets maps each base index to disjoint amplitudes in bounds across tasks.
                unsafe {
                    apply_unitary_at(
                        ptr.as_complex_ptr(),
                        base,
                        &offsets[..dim],
                        mat,
                        &mut amps[..dim],
                    );
                }
            });
        return;
    }

    apply_wide_dense(state, targets, &sorted, mat, true);
}

fn apply_wide_dense(
    state: &mut [Complex64],
    targets: &[usize],
    sorted: &[usize],
    mat: &[Complex64],
    parallel: bool,
) {
    let k = targets.len();
    let dim = 1usize << k;
    let num_bases = state.len() >> k;

    if is_contiguous_bottom(targets) {
        apply_wide_contiguous_bottom(state, mat, dim, num_bases, parallel);
        return;
    }

    let offsets = unitary_offsets_vec(targets);
    let low_free = sorted[0];
    let batch_cols = batch_cols_for_dim(dim);
    // Only use single-run low strips when a single contiguous run fills a full
    // batched GEMM tile; shorter runs batch multiple runs through the scattered path.
    if low_free < usize::BITS as usize && (1usize << low_free) >= batch_cols {
        apply_wide_low_runs(
            state, sorted, &offsets, mat, dim, num_bases, low_free, parallel,
        );
    } else {
        #[cfg(feature = "parallel")]
        let use_par = parallel && num_bases * dim * dim >= MIN_WIDE_PAR_WORK;
        #[cfg(not(feature = "parallel"))]
        let use_par = parallel;
        apply_scattered_batched(state, sorted, 0, &offsets, mat, dim, num_bases, use_par);
    }
}

fn apply_wide_contiguous_bottom(
    state: &mut [Complex64],
    mat: &[Complex64],
    dim: usize,
    num_bases: usize,
    parallel: bool,
) {
    let batch = num_bases.min(batch_cols_for_dim(dim));
    let chunk_elems = batch * dim;

    #[cfg(feature = "parallel")]
    if parallel && num_bases > batch && num_bases * dim * dim >= MIN_WIDE_PAR_WORK {
        state.par_chunks_mut(chunk_elems).for_each(|chunk| {
            let cols = chunk.len() / dim;
            UNITARY_SCRATCH.with(|cell| {
                let mut scratch = cell.borrow_mut();
                scratch.prepare_buffers(chunk.len());
                matmul_col_batch(
                    mat,
                    chunk,
                    &mut scratch.out_buf[..chunk.len()],
                    dim,
                    cols,
                    false,
                );
                chunk.copy_from_slice(&scratch.out_buf[..chunk.len()]);
            });
        });
        return;
    }

    let allow_inner_par = parallel;
    UNITARY_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        scratch.prepare_buffers(chunk_elems);
        for chunk in state.chunks_mut(chunk_elems) {
            let cols = chunk.len() / dim;
            let len = chunk.len();
            matmul_col_batch(
                mat,
                chunk,
                &mut scratch.out_buf[..len],
                dim,
                cols,
                allow_inner_par,
            );
            chunk.copy_from_slice(&scratch.out_buf[..len]);
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn apply_wide_low_runs(
    state: &mut [Complex64],
    sorted: &[usize],
    offsets: &[usize],
    mat: &[Complex64],
    dim: usize,
    num_bases: usize,
    low_free: usize,
    parallel: bool,
) {
    let run_len = 1usize << low_free;
    let strip = run_len.min(batch_cols_for_dim(dim));
    let num_strips = num_bases / strip;
    debug_assert_eq!(num_bases % strip, 0);

    let process_strip = |ptr: *mut Complex64, strip_idx: usize, allow_inner_par: bool| {
        let base_start = insert_zero_bits(strip_idx * strip, sorted);
        UNITARY_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            let elems = dim * strip;
            scratch.prepare_buffers(elems);
            let UnitaryScratch {
                in_buf, out_buf, ..
            } = &mut *scratch;
            // SAFETY: base_start has low `low_free` bits aligned to `strip <= 1 << low_free`,
            // so `base_start + off .. base_start + off + strip` is in bounds and disjoint
            // across strips and offsets.
            unsafe {
                for (m, &off) in offsets.iter().enumerate() {
                    let src = std::slice::from_raw_parts(ptr.add(base_start + off), strip);
                    in_buf[m * strip..(m + 1) * strip].copy_from_slice(src);
                }
            }
            matmul_row_batch(
                mat,
                &in_buf[..elems],
                &mut out_buf[..elems],
                dim,
                strip,
                allow_inner_par,
            );
            // SAFETY: same disjointness and bounds invariant as the gather loop above.
            unsafe {
                for (r, &off) in offsets.iter().enumerate() {
                    let dst = std::slice::from_raw_parts_mut(ptr.add(base_start + off), strip);
                    dst.copy_from_slice(&out_buf[r * strip..(r + 1) * strip]);
                }
            }
        });
    };

    #[cfg(feature = "parallel")]
    if parallel && num_strips >= 2 && num_bases * dim * dim >= MIN_WIDE_PAR_WORK {
        let ptr = SendPtr(state.as_mut_ptr());
        (0..num_strips).into_par_iter().for_each(|strip_idx| {
            process_strip(ptr.as_complex_ptr(), strip_idx, false);
        });
        return;
    }

    let ptr = state.as_mut_ptr();
    for strip_idx in 0..num_strips {
        process_strip(ptr, strip_idx, parallel);
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_scattered_batched(
    state: &mut [Complex64],
    sorted_all: &[usize],
    ctrl_offset: usize,
    offsets: &[usize],
    mat: &[Complex64],
    dim: usize,
    num_bases: usize,
    parallel: bool,
) {
    let batch = num_bases.clamp(1, batch_cols_for_dim(dim));
    let num_batches = num_bases.div_ceil(batch);

    let process_batch = |ptr: *mut Complex64, batch_idx: usize, allow_inner_par: bool| {
        let start = batch_idx * batch;
        let end = (start + batch).min(num_bases);
        let cols = end - start;
        let elems = dim * cols;
        UNITARY_SCRATCH.with(|cell| {
            let mut scratch = cell.borrow_mut();
            scratch.prepare_buffers(elems);
            scratch.bases.clear();
            for i in start..end {
                scratch
                    .bases
                    .push(insert_zero_bits(i, sorted_all) | ctrl_offset);
            }
            let UnitaryScratch {
                in_buf,
                out_buf,
                bases,
            } = &mut *scratch;
            // SAFETY: insert_zero_bits over sorted control+target positions plus ctrl_offset
            // produces disjoint base indices across batches, and base + off is below state.len().
            unsafe {
                for (m, &off) in offsets.iter().enumerate() {
                    let row = &mut in_buf[m * cols..(m + 1) * cols];
                    for (slot, &base) in row.iter_mut().zip(bases.iter()) {
                        *slot = *ptr.add(base + off);
                    }
                }
            }
            matmul_row_batch(
                mat,
                &in_buf[..elems],
                &mut out_buf[..elems],
                dim,
                cols,
                allow_inner_par,
            );
            // SAFETY: same disjointness and bounds invariant as the gather loop above.
            unsafe {
                for (r, &off) in offsets.iter().enumerate() {
                    let row = &out_buf[r * cols..(r + 1) * cols];
                    for (&val, &base) in row.iter().zip(bases.iter()) {
                        *ptr.add(base + off) = val;
                    }
                }
            }
        });
    };

    #[cfg(feature = "parallel")]
    if parallel && num_batches >= 2 {
        let ptr = SendPtr(state.as_mut_ptr());
        (0..num_batches).into_par_iter().for_each(|batch_idx| {
            process_batch(ptr.as_complex_ptr(), batch_idx, false);
        });
        return;
    }

    let ptr = state.as_mut_ptr();
    for batch_idx in 0..num_batches {
        process_batch(ptr, batch_idx, parallel);
    }
}

/// Apply a validated [`UnitaryData`] gate, taking O(2^n) diagonal and
/// permutation fast paths whenever the cached structure permits.
pub(crate) fn apply_unitary_data(
    state: &mut [Complex64],
    num_qubits: usize,
    targets: &[usize],
    data: &UnitaryData,
) {
    let k = targets.len();
    if k == 0 {
        return;
    }
    let sorted = sorted_targets_small(targets);
    assert_unitary_args(state.len(), targets, &sorted, data.matrix().len());

    #[cfg(feature = "parallel")]
    let state_par = num_qubits >= kernel_parallel_qubits();
    #[cfg(not(feature = "parallel"))]
    let state_par = {
        let _ = num_qubits;
        false
    };

    match data.structure() {
        UnitaryStructure::Diagonal(diag) => {
            apply_diagonal_unitary(state, targets, &sorted, diag, state_par);
        }
        UnitaryStructure::Permutation(perm) => {
            apply_permutation_unitary(state, targets, &sorted, perm, state_par);
        }
        UnitaryStructure::Dense => {
            #[cfg(feature = "parallel")]
            if state_par
                || (!serial_shot()
                    && use_wide_batched(k, state.len() >> k)
                    && (state.len() >> k) * (1usize << (2 * k)) >= MIN_WIDE_PAR_WORK)
            {
                par_apply_unitary(state, targets, data.matrix());
                return;
            }
            apply_unitary_seq(state, targets, data.matrix());
        }
    }
}

fn apply_diagonal_unitary(
    state: &mut [Complex64],
    targets: &[usize],
    sorted: &[usize],
    diag: &[Complex64],
    parallel: bool,
) {
    let k = targets.len();
    let num_bases = state.len() >> k;
    let offsets = unitary_offsets_vec(targets);

    #[cfg(feature = "parallel")]
    if parallel && num_bases >= MIN_PAR_ITERS {
        let ptr = SendPtr(state.as_mut_ptr());
        (0..num_bases)
            .into_par_iter()
            .with_min_len(MIN_PAR_ITERS)
            .for_each(|i| {
                let base = insert_zero_bits(i, sorted);
                // SAFETY: insert_zero_bits over sorted targets maps distinct i to
                // disjoint index sets in bounds of state.
                unsafe {
                    let p = ptr.as_complex_ptr();
                    for (&off, &phase) in offsets.iter().zip(diag.iter()) {
                        *p.add(base + off) *= phase;
                    }
                }
            });
        return;
    }
    let _ = parallel;

    let ptr = state.as_mut_ptr();
    for i in 0..num_bases {
        let base = insert_zero_bits(i, sorted);
        // SAFETY: same disjointness and bounds invariant as the parallel path.
        unsafe {
            for (&off, &phase) in offsets.iter().zip(diag.iter()) {
                *ptr.add(base + off) *= phase;
            }
        }
    }
}

fn apply_permutation_unitary(
    state: &mut [Complex64],
    targets: &[usize],
    sorted: &[usize],
    perm: &[(usize, Complex64)],
    parallel: bool,
) {
    let k = targets.len();
    let dim = 1usize << k;
    let num_bases = state.len() >> k;
    let offsets = unitary_offsets_vec(targets);

    let apply_one = |ptr: *mut Complex64, i: usize, buf: &mut [Complex64]| {
        let base = insert_zero_bits(i, sorted);
        // SAFETY: insert_zero_bits maps each i to disjoint amplitudes in bounds.
        unsafe {
            for (slot, &off) in buf.iter_mut().zip(offsets.iter()) {
                *slot = *ptr.add(base + off);
            }
            for (&off, &(src, phase)) in offsets.iter().zip(perm.iter()) {
                *ptr.add(base + off) = phase * buf[src];
            }
        }
    };

    #[cfg(feature = "parallel")]
    if parallel && num_bases >= MIN_PAR_ITERS {
        let ptr = SendPtr(state.as_mut_ptr());
        (0..num_bases)
            .into_par_iter()
            .with_min_len(MIN_PAR_ITERS)
            .for_each(|i| {
                UNITARY_SCRATCH.with(|cell| {
                    let mut scratch = cell.borrow_mut();
                    scratch.prepare_buffers(dim);
                    apply_one(ptr.as_complex_ptr(), i, &mut scratch.in_buf[..dim]);
                });
            });
        return;
    }
    let _ = parallel;

    let ptr = state.as_mut_ptr();
    UNITARY_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        scratch.prepare_buffers(dim);
        for i in 0..num_bases {
            apply_one(ptr, i, &mut scratch.in_buf[..dim]);
        }
    });
}

/// Apply an arbitrary `2^k x 2^k` matrix over `targets` conditioned on
/// `controls[i] == control_values[i]` without constructing a `2^(c+k)` matrix.
pub(crate) fn apply_controlled_unitary(
    state: &mut [Complex64],
    num_qubits: usize,
    controls: &[usize],
    control_values: &[bool],
    targets: &[usize],
    mat: &[Complex64],
) {
    assert_eq!(controls.len(), control_values.len());
    if controls.is_empty() {
        #[cfg(feature = "parallel")]
        if num_qubits >= kernel_parallel_qubits() {
            par_apply_unitary(state, targets, mat);
            return;
        }
        apply_unitary_seq(state, targets, mat);
        return;
    }

    let k = targets.len();
    let c = controls.len();
    let total_k = k + c;
    let dim = 1usize << k;
    let num_bases = state.len() >> total_k;

    let mut all_sorted: SmallVec<[usize; 16]> =
        controls.iter().chain(targets.iter()).copied().collect();
    all_sorted.sort_unstable();
    for pair in all_sorted.windows(2) {
        assert!(
            pair[0] < pair[1],
            "duplicate control or target qubit {}",
            pair[0]
        );
    }
    if let Some(&max_q) = all_sorted.last() {
        assert!(
            max_q < num_qubits,
            "qubit {max_q} out of range for {num_qubits}"
        );
    }
    assert!(mat.len() >= dim * dim);

    let mut ctrl_offset = 0usize;
    for (&q, &val) in controls.iter().zip(control_values.iter()) {
        if val {
            ctrl_offset |= 1usize << q;
        }
    }
    let offsets = unitary_offsets_vec(targets);
    #[cfg(feature = "parallel")]
    let parallel = num_qubits >= kernel_parallel_qubits()
        || (!serial_shot() && num_bases * dim * dim >= MIN_WIDE_PAR_WORK);
    #[cfg(not(feature = "parallel"))]
    let parallel = false;
    apply_scattered_batched(
        state,
        &all_sorted,
        ctrl_offset,
        &offsets,
        mat,
        dim,
        num_bases,
        parallel,
    );
}

/// Apply a single-qubit matrix reading from immutable `src` and writing directly
/// into `dst`, fusing checkpoint restoration with the first gate pass.
pub(crate) fn apply_1q_out_of_place(
    src: &[Complex64],
    dst: &mut [Complex64],
    num_qubits: usize,
    target: usize,
    mat: [[Complex64; 2]; 2],
) {
    assert_eq!(src.len(), dst.len());
    let stride = 1usize << target;
    let block = stride << 1;
    let [[m00, m01], [m10, m11]] = mat;

    let apply_pair =
        |s0: &[Complex64], s1: &[Complex64], d0: &mut [Complex64], d1: &mut [Complex64]| {
            for (((&a, &b), o0), o1) in s0.iter().zip(s1).zip(d0).zip(d1) {
                *o0 = m00 * a + m01 * b;
                *o1 = m10 * a + m11 * b;
            }
        };

    #[cfg(feature = "parallel")]
    if num_qubits >= kernel_parallel_qubits() {
        let num_blocks = dst.len() / block;
        if num_blocks >= 4 {
            src.par_chunks_exact(block)
                .zip(dst.par_chunks_exact_mut(block))
                .for_each(|(sb, db)| {
                    let (s0, s1) = sb.split_at(stride);
                    let (d0, d1) = db.split_at_mut(stride);
                    apply_pair(s0, s1, d0, d1);
                });
            return;
        }
        let tile = crate::backend::MIN_PAR_ELEMS.min(stride).max(1);
        for (sb, db) in src.chunks_exact(block).zip(dst.chunks_exact_mut(block)) {
            let (s0, s1) = sb.split_at(stride);
            let (d0, d1) = db.split_at_mut(stride);
            s0.par_chunks(tile)
                .zip(s1.par_chunks(tile))
                .zip(d0.par_chunks_mut(tile))
                .zip(d1.par_chunks_mut(tile))
                .for_each(|(((a, b), o0), o1)| apply_pair(a, b, o0, o1));
        }
        return;
    }
    #[cfg(not(feature = "parallel"))]
    let _ = num_qubits;

    for (sb, db) in src.chunks_exact(block).zip(dst.chunks_exact_mut(block)) {
        let (s0, s1) = sb.split_at(stride);
        let (d0, d1) = db.split_at_mut(stride);
        apply_pair(s0, s1, d0, d1);
    }
}

#[cfg(all(test, feature = "parallel"))]
mod tests {
    use super::*;
    use crate::backend::with_serial_shot;
    use crate::gates::Gate;

    type Apply<'a> = &'a (dyn Fn(&mut [Complex64]) + Sync);

    // A worker that ran any part of a dense gate holds gather buffers afterwards.
    #[test]
    fn wide_dense_gates_stay_on_one_worker_inside_a_serial_shot() {
        let n = 17;
        let identity = |k: usize| -> Vec<Complex64> {
            let dim = 1usize << k;
            (0..dim * dim)
                .map(|i| Complex64::new(f64::from(u8::from(i % (dim + 1) == 0)), 0.0))
                .collect()
        };
        let mut dense = identity(4);
        let h = Complex64::new(std::f64::consts::FRAC_1_SQRT_2, 0.0);
        for (at, value) in [(0, h), (1, h), (16, h), (17, -h)] {
            dense[at] = value;
        }
        let Gate::Unitary(dense) = Gate::unitary(dense, 4).unwrap() else {
            unreachable!()
        };
        assert!(matches!(dense.structure(), UnitaryStructure::Dense));
        let pair = identity(2);
        let gates: [Apply; 2] = [
            &|state| apply_unitary_data(state, n, &[16, 9, 5, 2], &dense),
            &|state| apply_controlled_unitary(state, n, &[3], &[true], &[12, 7], &pair),
        ];
        for apply in gates {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(4)
                .build()
                .unwrap();
            pool.install(|| {
                with_serial_shot(|| {
                    let mut state = vec![Complex64::new(1.0, 0.0); 1 << n];
                    apply(&mut state);
                });
            });
            let used = pool.broadcast(|_| UNITARY_SCRATCH.with(|s| !s.borrow().in_buf.is_empty()));
            assert_eq!(used.iter().filter(|&&used| used).count(), 1);
        }
    }
}
