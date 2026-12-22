//! Launchers for the GPU super-site engine: exact Gram accumulation, bond recombination,
//! and bond expansion over slabs of column-major blocks.

use cudarc::driver::{DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg};
use num_complex::Complex64;

use crate::error::{PrismError, Result};
use crate::gpu::cublas::CublasOp;
use crate::gpu::{GpuBuffer, GpuContext, complex_as_interleaved, complex_as_interleaved_mut};

use super::spectral::{
    SpectralScratch, gram_g16_chunk_residues, launch_recomb_oz15, pack_recomb_oz15,
    reserve_gram_g16,
};
use super::{
    ensure_capacity, grid_for, grid_y_tiles, launch_counted, linear_cfg, require_i32, require_u32,
    stream_and_fn,
};

pub(crate) const KERNEL_SOURCE: &str = include_str!("supersite.cu");

const BLOCK_SIZE: u32 = 256;
const G16_MOD_COUNT: usize = 16;
/// Largest `k` the INT8 recombination tables hold.
const OZAKI_MAX_K: usize = 128;
/// Below this `k * n` the padded `32 x 16` INT8 tile costs more than native FP64.
const OZAKI_MIN_KN: usize = 192;

/// `blocks` consecutive column-major `rows x cols` matrices of `Complex64`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Blocks {
    pub(crate) blocks: usize,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
}

impl Blocks {
    pub(crate) fn amps(self) -> usize {
        self.blocks * self.rows * self.cols
    }

    fn block_bytes(self) -> u64 {
        (self.rows * self.cols * size_of::<Complex64>()) as u64
    }
}

fn unavailable(operation: &str) -> PrismError {
    PrismError::BackendUnsupported {
        backend: "supersite-gpu".into(),
        operation: operation.into(),
    }
}

/// Accumulate `sum_b S_b^H S_b` into `out` as column-major `(re_hi, re_lo, im_hi, im_lo)`
/// quadruples. Each chunk is exact for entries rounded to 53 bits below its column maximum,
/// so the relative error of the sum is about `2^-104`.
pub(crate) fn gram_dd(
    ctx: &GpuContext,
    s: &GpuBuffer<f64>,
    shape: Blocks,
    scratch: &mut SpectralScratch,
    out: &mut Vec<f64>,
) -> Result<()> {
    let device = ctx.device();
    let cols = shape.cols;
    let cols_pad = cols.next_multiple_of(4);
    let g_len = 4 * cols * cols;
    assert!(s.len() >= 2 * shape.amps() && shape.rows.is_multiple_of(4));
    ensure_capacity(&mut scratch.a_buf, device, g_len)?.zero_prefix(device, g_len)?;
    let chunk_max = reserve_gram_g16(ctx, shape.rows, cols, scratch)?;
    let cols_i = require_i32("supersite_gram", "cols", cols)?;
    let cols_pad_i = require_i32("supersite_gram", "cols_pad", cols_pad)?;
    let slice_bytes = (G16_MOD_COUNT * cols_pad * cols_pad * size_of::<i32>()) as u64;

    let stream = device.stream()?;
    let (s_ptr, _s_guard) = s.raw().device_ptr(stream);
    for b in 0..shape.blocks {
        let block_ptr = s_ptr + b as u64 * shape.block_bytes();
        for row_off in (0..shape.rows).step_by(chunk_max) {
            let k_chunk = (shape.rows - row_off).min(chunk_max);
            // SAFETY: block `b` lies inside `s`, held live by `_s_guard`; both `rows` and
            // `chunk_max` are multiples of 4, so `k_chunk` is; the scratch is reserved above.
            let ok = unsafe {
                gram_g16_chunk_residues(ctx, block_ptr, shape.rows, row_off, k_chunk, cols, scratch)
            }?;
            if !ok {
                return Err(unavailable("cuBLAS declined the INT8 Gram batch"));
            }
            let (stream, func) = stream_and_fn(ctx, "supersite_gram_crt_dd")?;
            let g_buf = scratch.a_buf.as_mut().unwrap();
            let (c_rr, _c_guard) = scratch
                .g16_out_s32
                .as_ref()
                .unwrap()
                .raw()
                .device_ptr(stream);
            let c_ii = c_rr + slice_bytes;
            let c_ri = c_ii + slice_bytes;
            let mut builder = stream.launch_builder(&func);
            builder
                .arg(&c_rr)
                .arg(&c_ii)
                .arg(&c_ri)
                .arg(&cols_i)
                .arg(&cols_pad_i)
                .arg(scratch.g16_exps_a.as_ref().unwrap().raw())
                .arg(scratch.bad_flag.as_ref().unwrap().raw())
                .arg(g_buf.raw_mut());
            let cfg = linear_cfg(BLOCK_SIZE, grid_for((cols * cols) as u64, BLOCK_SIZE));
            // SAFETY: the three residue pointers cover 16 slices each of `g16_out_s32`, held
            // live by `_c_guard`; `g_buf` holds `4 * cols^2` f64s.
            unsafe { launch_counted(builder, cfg, "supersite_gram_crt_dd", device, 0) }?;
        }
    }
    out.resize(g_len, 0.0);
    scratch
        .a_buf
        .as_ref()
        .unwrap()
        .copy_prefix_to_host(device, out)?;
    if out[0].is_nan() {
        return Err(unavailable(
            "super-site tensor holds a non-finite amplitude",
        ));
    }
    Ok(())
}

/// Multiply column `c` of every block by `scale[c]`, each a power of two.
pub(crate) fn scale_cols(
    ctx: &GpuContext,
    s: &mut GpuBuffer<f64>,
    shape: Blocks,
    scale: &[f64],
    scratch: &mut SpectralScratch,
) -> Result<()> {
    assert!(s.len() >= 2 * shape.amps() && scale.len() == shape.cols);
    let device = ctx.device();
    let buf = ensure_capacity(&mut scratch.coeffs, device, scale.len())?;
    buf.copy_prefix_from_host(device, scale)?;
    let (stream, func) = stream_and_fn(ctx, "supersite_scale_cols")?;
    let rows = shape.rows as u64;
    let cols_i = require_i32("supersite_scale_cols", "cols", shape.cols)?;
    let slabs = require_u32("supersite_scale_cols", "slabs", shape.blocks * shape.cols)?;
    for (y_off, y_cnt) in grid_y_tiles(slabs) {
        let cfg = LaunchConfig {
            grid_dim: (grid_for(rows, BLOCK_SIZE), y_cnt, 1),
            block_dim: (BLOCK_SIZE, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = stream.launch_builder(&func);
        builder
            .arg(s.raw_mut())
            .arg(&rows)
            .arg(&cols_i)
            .arg(buf.raw())
            .arg(&y_off);
        // SAFETY: the grid tiles cover the `blocks * cols` columns of `s` and `scale` holds
        // one factor per column.
        unsafe { launch_counted(builder, cfg, "supersite_scale_cols", device, 1) }?;
    }
    Ok(())
}

/// Compute `D_b (rows x n) = S_b (rows x cols) * C (cols x n)` for every block, with `coeff`
/// column-major. Entries of `coeff` must be normal or zero.
pub(crate) fn recombine(
    ctx: &GpuContext,
    s: &GpuBuffer<f64>,
    shape: Blocks,
    coeff: &[Complex64],
    n: usize,
    dst: &mut GpuBuffer<f64>,
    scratch: &mut SpectralScratch,
) -> Result<()> {
    let k = shape.cols;
    let out = Blocks { cols: n, ..shape };
    assert!(s.len() >= 2 * shape.amps() && dst.len() >= 2 * out.amps() && coeff.len() == k * n);
    let device = ctx.device();
    let c_buf = ensure_capacity(&mut scratch.c_buf, device, 2 * k * n)?;
    c_buf.copy_prefix_from_host(device, complex_as_interleaved(coeff))?;

    let stream = device.stream()?;
    let (s_ptr, _s_guard) = s.raw().device_ptr(stream);
    let (d_ptr, _d_guard) = dst.raw_mut().device_ptr_mut(stream);
    let at = |b: usize| {
        (
            s_ptr + b as u64 * shape.block_bytes(),
            d_ptr + b as u64 * out.block_bytes(),
        )
    };
    if k <= OZAKI_MAX_K && k * n >= OZAKI_MIN_KN && device.supports_ozaki_int8() {
        pack_recomb_oz15(ctx, k, n, scratch)?;
        for b in 0..shape.blocks {
            let (sb, db) = at(b);
            // SAFETY: block `b` of each slab lies inside its buffer, both held live by the
            // guards, and `pack_recomb_oz15` packed this `k x n` matrix.
            unsafe { launch_recomb_oz15(ctx, sb, db, shape.rows, k, n, scratch) }?;
        }
        return Ok(());
    }
    let (c_ptr, _c_guard) = scratch.c_buf.as_ref().unwrap().raw().device_ptr(stream);
    let rows_i = require_i32("supersite_recombine", "rows", shape.rows)?;
    let k_i = require_i32("supersite_recombine", "k", k)?;
    let n_i = require_i32("supersite_recombine", "n", n)?;
    for b in 0..shape.blocks {
        let (sb, db) = at(b);
        // SAFETY: as above, with `c_ptr` covering `k x n` values held live by `_c_guard`.
        let ok = unsafe {
            ctx.try_zgemm_device(
                CublasOp::None,
                CublasOp::None,
                rows_i,
                n_i,
                k_i,
                Complex64::new(1.0, 0.0),
                sb,
                rows_i,
                c_ptr,
                k_i,
                Complex64::new(0.0, 0.0),
                db,
                rows_i,
            )
        }?;
        if !ok {
            return Err(unavailable("cuBLAS declined the bond recombination"));
        }
    }
    Ok(())
}

/// Source of one output slab of [`expand`].
#[derive(Clone, Copy)]
pub(crate) enum SlabSource {
    Zero,
    /// Input slab copied unchanged.
    Copy(usize),
    /// Input slab with single-qubit operator `op` applied.
    Apply {
        slab: usize,
        op: usize,
    },
}

/// Fill `map.len()` output slabs of `2^num_qubits` amplitudes from the slabs of `src`, with
/// the operators of `ops` acting on `qubit`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn expand(
    ctx: &GpuContext,
    src: &GpuBuffer<f64>,
    dst: &mut GpuBuffer<f64>,
    num_qubits: usize,
    qubit: usize,
    map: &[SlabSource],
    ops: &[[[Complex64; 2]; 2]],
    scratch: &mut SpectralScratch,
) -> Result<()> {
    super::check_qubit(num_qubits, qubit)?;
    let dim = 1u64 << num_qubits;
    let slab_len = 2usize << num_qubits;
    assert!(dst.len() >= map.len() * slab_len);
    let device = ctx.device();
    let mut picks = Vec::with_capacity(2 * map.len());
    for &m in map {
        let (slab, op) = match m {
            SlabSource::Zero => (-1, -1),
            SlabSource::Copy(slab) => (require_i32("supersite_expand", "slab", slab)?, -1),
            SlabSource::Apply { slab, op } => {
                assert!(op < ops.len());
                (require_i32("supersite_expand", "slab", slab)?, op as i32)
            }
        };
        assert!(slab < 0 || (slab as usize + 1) * slab_len <= src.len());
        picks.extend([slab, op]);
    }
    let flat: Vec<f64> = ops
        .iter()
        .flatten()
        .flatten()
        .flat_map(|z| [z.re, z.im])
        .collect();
    let map_buf = ensure_capacity(&mut scratch.masks_y, device, picks.len())?;
    map_buf.copy_prefix_from_host(device, &picks)?;
    let ops_buf = ensure_capacity(&mut scratch.coeffs, device, flat.len())?;
    ops_buf.copy_prefix_from_host(device, &flat)?;

    let (stream, func) = stream_and_fn(ctx, "supersite_expand")?;
    let q_i = qubit as i32;
    let slabs = require_u32("supersite_expand", "slabs", map.len())?;
    for (y_off, y_cnt) in grid_y_tiles(slabs) {
        let cfg = LaunchConfig {
            grid_dim: (grid_for(dim >> 1, BLOCK_SIZE), y_cnt, 1),
            block_dim: (BLOCK_SIZE, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = stream.launch_builder(&func);
        builder
            .arg(src.raw())
            .arg(dst.raw_mut())
            .arg(&dim)
            .arg(&q_i)
            .arg(map_buf.raw())
            .arg(ops_buf.raw())
            .arg(&y_off);
        // SAFETY: every picked slab lies inside `src` and every operator inside `ops_buf`
        // (asserted above), and the grid tiles cover the `map.len()` slabs of `dst`.
        unsafe { launch_counted(builder, cfg, "supersite_expand", device, 1) }?;
    }
    Ok(())
}

/// Column-major `out (cols x cols) = sum_b L_b^H R_b` in native FP64.
pub(crate) fn overlap(
    ctx: &GpuContext,
    left: &GpuBuffer<f64>,
    right: &GpuBuffer<f64>,
    shape: Blocks,
    scratch: &mut SpectralScratch,
) -> Result<Vec<Complex64>> {
    assert!(left.len() >= 2 * shape.amps() && right.len() >= 2 * shape.amps());
    let device = ctx.device();
    let cols = shape.cols;
    let buf = ensure_capacity(&mut scratch.a_buf, device, 2 * cols * cols)?;
    let stream = device.stream()?;
    let rows_i = require_i32("supersite_overlap", "rows", shape.rows)?;
    let cols_i = require_i32("supersite_overlap", "cols", cols)?;
    {
        let (l_ptr, _l_guard) = left.raw().device_ptr(stream);
        let (r_ptr, _r_guard) = right.raw().device_ptr(stream);
        let (o_ptr, _o_guard) = buf.raw_mut().device_ptr_mut(stream);
        for b in 0..shape.blocks {
            let off = b as u64 * shape.block_bytes();
            let beta = if b == 0 { 0.0 } else { 1.0 };
            // SAFETY: block `b` lies inside both slabs and `buf` holds `cols^2` values, all
            // held live by the guards; `buf` is a separate allocation.
            let ok = unsafe {
                ctx.try_zgemm_device(
                    CublasOp::ConjTranspose,
                    CublasOp::None,
                    cols_i,
                    cols_i,
                    rows_i,
                    Complex64::new(1.0, 0.0),
                    l_ptr + off,
                    rows_i,
                    r_ptr + off,
                    rows_i,
                    Complex64::new(beta, 0.0),
                    o_ptr,
                    cols_i,
                )
            }?;
            if !ok {
                return Err(unavailable("cuBLAS declined the bond overlap"));
            }
        }
    }
    let mut out = vec![Complex64::new(0.0, 0.0); cols * cols];
    buf.copy_prefix_to_host(device, complex_as_interleaved_mut(&mut out))?;
    Ok(out)
}
