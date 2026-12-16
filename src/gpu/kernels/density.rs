//! Density-matrix channel, measurement, and readout kernels. The `4^n` buffer is a
//! `2n`-qubit statevector with the ket index in the high `n` bits and the bra index in
//! the low `n`, so unitaries reuse the dense kernels unchanged.

use cudarc::driver::{DevicePtr, LaunchConfig, PushKernelArg};
use num_complex::Complex64;

use crate::error::Result;

use super::super::device::GpuDevice;
use super::super::memory::GpuBuffer;
use super::super::{GpuContext, GpuState, complex_as_interleaved, driver_err};
use super::{
    check_pair, ensure_capacity, ensure_exact, ensure_scratch, grid_for, launch_counted,
    linear_cfg, require_u32, stream_and_fn,
};

const BLOCK_SIZE: u32 = 256;
const DM_SUPEROP_RING_SLOTS: usize = 64;
const DM_SUPEROP_SLOT_F64S: usize = 3 * 256;

/// Device ring buffer (64 slots) for 16x16 superoperator uploads. Rotating device
/// slots keeps back-to-back launches writing to disjoint addresses in stream order
/// while allowing the CUDA driver's inline pushbuffer staging path for 6 KiB copies
/// without a separate Copy-Engine handoff or per-launch event fences.
pub(crate) struct DmSuperopRing {
    host: Box<[f64; DM_SUPEROP_SLOT_F64S]>,
    device: GpuBuffer<f64>,
    cursor: usize,
}

impl DmSuperopRing {
    fn new(device: &GpuDevice) -> Result<Self> {
        let total = DM_SUPEROP_RING_SLOTS * DM_SUPEROP_SLOT_F64S;
        let dev_buf = GpuBuffer::alloc_zeros(device, total)?;
        Ok(Self {
            host: Box::new([0.0; DM_SUPEROP_SLOT_F64S]),
            device: dev_buf,
            cursor: 0,
        })
    }

    fn upload_slot(&mut self, device: &GpuDevice, s: &[[Complex64; 16]; 16]) -> Result<u64> {
        let slot = self.cursor & (DM_SUPEROP_RING_SLOTS - 1);
        self.cursor = self.cursor.wrapping_add(1);
        let (p0, rest) = self.host.split_at_mut(256);
        let (p1, p2) = rest.split_at_mut(256);
        for col in 0..16 {
            let col_base = col << 4;
            for (row, s_row) in s.iter().enumerate() {
                let e = s_row[col];
                p0[col_base | row] = e.re;
                p1[col_base | row] = e.im - e.re;
                p2[col_base | row] = e.re + e.im;
            }
        }
        let base = slot * DM_SUPEROP_SLOT_F64S;
        let stream = device.stream()?;
        let mut dst_slice = self
            .device
            .raw_mut()
            .slice_mut(base..base + DM_SUPEROP_SLOT_F64S);
        stream
            .memcpy_htod(self.host.as_slice(), &mut dst_slice)
            .map_err(|e| driver_err("dm superop ring htod", e))?;
        device.count_upload();
        let (dev_base, _guard) = self.device.raw().device_ptr(stream);
        Ok(dev_base + (base * std::mem::size_of::<f64>()) as u64)
    }

    fn upload_real_slot(&mut self, device: &GpuDevice, s: &[[Complex64; 16]; 16]) -> Result<u64> {
        let slot = self.cursor & (DM_SUPEROP_RING_SLOTS - 1);
        self.cursor = self.cursor.wrapping_add(1);
        let p0 = &mut self.host[..256];
        for col in 0..16 {
            let col_base = col << 4;
            for (row, s_row) in s.iter().enumerate() {
                p0[col_base | row] = s_row[col].re;
            }
        }
        let base = slot * DM_SUPEROP_SLOT_F64S;
        let stream = device.stream()?;
        let mut dst_slice = self.device.raw_mut().slice_mut(base..base + 256);
        stream
            .memcpy_htod(&self.host[..256], &mut dst_slice)
            .map_err(|e| driver_err("dm superop real ring htod", e))?;
        device.count_upload();
        let (dev_base, _guard) = self.device.raw().device_ptr(stream);
        Ok(dev_base + (base * std::mem::size_of::<f64>()) as u64)
    }
}

const DM_CSR_MAX_NNZ: usize = 128;
const DM_CSR_BLOCK_SIZE: u32 = 128;

/// Sparse real 16x16 block superoperator in CSR form passed by value; mirrors `struct DmCsr2qReal`.
#[repr(C)]
#[derive(Clone, Copy)]
struct DmCsr2qRealArg {
    val: [f64; DM_CSR_MAX_NNZ],
    col: [u8; DM_CSR_MAX_NNZ],
    row_off: [u8; 17],
    _pad: [u8; 7],
}

// SAFETY: plain `repr(C)` arrays matching `struct DmCsr2qReal` in `density.cu`.
unsafe impl cudarc::driver::DeviceRepr for DmCsr2qRealArg {}

/// Sparse complex 16x16 block superoperator in CSR form passed by value; mirrors `struct DmCsr2qComplex`.
#[repr(C)]
#[derive(Clone, Copy)]
struct DmCsr2qComplexArg {
    re: [f64; DM_CSR_MAX_NNZ],
    im: [f64; DM_CSR_MAX_NNZ],
    col: [u8; DM_CSR_MAX_NNZ],
    row_off: [u8; 17],
    _pad: [u8; 7],
}

// SAFETY: plain `repr(C)` arrays matching `struct DmCsr2qComplex` in `density.cu`.
unsafe impl cudarc::driver::DeviceRepr for DmCsr2qComplexArg {}

const _: () = {
    assert!(std::mem::size_of::<DmCsr2qRealArg>() == 1176);
    assert!(std::mem::size_of::<DmCsr2qComplexArg>() == 2200);
    assert!(std::mem::size_of::<DmCsr2qComplexArg>() + 64 <= 4096);
};

/// Diagonal 16-entry block superoperator passed by value; mirrors `struct DmDiag2q`.
#[repr(C)]
#[derive(Clone, Copy)]
struct DmDiag2qArg {
    d: [f64; 32],
}

// SAFETY: plain `repr(C)` array of 32 f64s matching `struct DmDiag2q` in `density.cu`.
unsafe impl cudarc::driver::DeviceRepr for DmDiag2qArg {}

/// Subsystem qubit metadata passed by value to `dm_partial_trace*`; mirrors `struct DmSubMeta`.
#[repr(C)]
#[derive(Clone, Copy)]
struct DmSubMetaArg {
    sub: [u8; 32],
    sorted: [u8; 32],
    k: i32,
}

// SAFETY: plain `repr(C)` arrays and an i32 matching `struct DmSubMeta` in `density.cu`.
unsafe impl cudarc::driver::DeviceRepr for DmSubMetaArg {}

pub(crate) const KERNEL_SOURCE: &str = include_str!("density.cu");

fn shared_cfg(grid: u32, columns: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (grid, 1, 1),
        block_dim: (BLOCK_SIZE, 1, 1),
        shared_mem_bytes: columns * BLOCK_SIZE * std::mem::size_of::<f64>() as u32,
    }
}

/// Buffer length of the `n`-qubit mixture, `4^n`, and a check that the device
/// state is the embedded `2n`-qubit buffer.
fn buffer_len(state: &GpuState, n: usize) -> u64 {
    debug_assert_eq!(
        state.num_qubits(),
        2 * n,
        "device buffer is not the 2n-qubit embedding"
    );
    1u64 << (2 * n)
}

/// `Re rho[r][r]` for every `r`, the `2^n` diagonal of the `4^n` buffer.
pub(crate) fn diagonal(ctx: &GpuContext, state: &GpuState, n: usize) -> Result<Vec<f64>> {
    buffer_len(state, n);
    let d: u64 = 1u64 << n;
    let device = ctx.device();
    let (stream, func) = stream_and_fn(ctx, "dm_diagonal")?;
    let cfg = linear_cfg(BLOCK_SIZE, grid_for(d, BLOCK_SIZE));
    let mut scratch = ctx.launcher_scratch();
    let out = ensure_exact(&mut scratch.dm_diag, device, d as usize)?;
    let mut builder = stream.launch_builder(&func);
    builder.arg(state.buffer().raw()).arg(&d).arg(out.raw_mut());
    // SAFETY: signature matches the kernel; the grid covers `d` rows, each read
    // at `r * d + r` inside the `d * d` buffer, and `out` holds `d` f64s.
    unsafe { launch_counted(builder, cfg, "dm_diagonal", ctx.device(), 0) }?;
    let mut host = vec![0.0_f64; d as usize];
    out.copy_to_host(device, &mut host)?;
    Ok(host)
}

/// `sum |rho[r][c]|^2` over the buffer, the purity `Tr(rho^2)`.
pub(crate) fn norm_sqr(ctx: &GpuContext, state: &GpuState, n: usize) -> Result<f64> {
    let len = buffer_len(state, n);
    let elems_per_block = 2u64 * BLOCK_SIZE as u64;
    let num_blocks = len.div_ceil(elems_per_block).max(1) as u32;
    let device = ctx.device();
    let stream = device.stream()?;
    let stage1 = device.function("dm_norm_sqr")?;
    let stage2 = device.function("measure_prob_one_finalize")?;
    let mut scratch = ctx.launcher_scratch();
    let scratch = &mut *scratch;
    let partials =
        super::ensure_capacity(&mut scratch.measure_partials, device, num_blocks as usize)?;
    {
        let mut builder = stream.launch_builder(&stage1);
        builder
            .arg(state.buffer().raw())
            .arg(&len)
            .arg(partials.raw_mut());
        // SAFETY: signature matches the kernel; `num_blocks` blocks of two
        // elements per thread cover `len`, and `partials` holds one f64 per block.
        unsafe {
            launch_counted(
                builder,
                shared_cfg(num_blocks, 1),
                "dm_norm_sqr",
                ctx.device(),
                0,
            )
        }?;
    }
    let result = super::ensure_capacity(&mut scratch.measure_result, device, 1)?;
    {
        let mut builder = stream.launch_builder(&stage2);
        builder
            .arg(scratch.measure_partials.as_ref().unwrap().raw())
            .arg(&num_blocks)
            .arg(result.raw_mut());
        // SAFETY: signature matches the kernel; one block strides over
        // `num_blocks` partials, both buffers held by the scratch guard.
        unsafe {
            launch_counted(
                builder,
                shared_cfg(1, 1),
                "measure_prob_one_finalize",
                ctx.device(),
                0,
            )
        }?;
    }
    let mut host = [0.0_f64];
    scratch
        .measure_result
        .as_ref()
        .unwrap()
        .copy_to_host(device, &mut host)?;
    Ok(host[0])
}

/// Collapse onto the `outcome` subspace of `qubit`, scaling survivors by `scale`.
pub(crate) fn project(
    ctx: &GpuContext,
    state: &mut GpuState,
    n: usize,
    qubit: usize,
    outcome: bool,
    scale: f64,
) -> Result<()> {
    let len = buffer_len(state, n);
    let rmask: u64 = 1u64 << (qubit + n);
    let cmask: u64 = 1u64 << qubit;
    let outcome_i: i32 = i32::from(outcome);
    let (stream, func) = stream_and_fn(ctx, "dm_project")?;
    let cfg = linear_cfg(BLOCK_SIZE, grid_for(len, BLOCK_SIZE));
    let mut builder = stream.launch_builder(&func);
    builder
        .arg(state.buffer_mut().raw_mut())
        .arg(&len)
        .arg(&rmask)
        .arg(&cmask)
        .arg(&outcome_i)
        .arg(&scale);
    // SAFETY: signature matches the kernel and the grid covers `len`; each
    // thread touches its own amplitude only.
    unsafe { launch_counted(builder, cfg, "dm_project", ctx.device(), 1) }
}

/// `rho -> |0><0| (x) tr_q rho` for `qubit`.
pub(crate) fn reset(ctx: &GpuContext, state: &mut GpuState, n: usize, qubit: usize) -> Result<()> {
    let groups = buffer_len(state, n) >> 2;
    let qubit_i = qubit as i32;
    let n_i = n as i32;
    let (stream, func) = stream_and_fn(ctx, "dm_reset")?;
    let cfg = linear_cfg(BLOCK_SIZE, grid_for(groups, BLOCK_SIZE));
    let mut builder = stream.launch_builder(&func);
    builder
        .arg(state.buffer_mut().raw_mut())
        .arg(&groups)
        .arg(&qubit_i)
        .arg(&n_i);
    // SAFETY: signature matches the kernel. Inserting a zero bit at `qubit` and
    // `qubit + n` is a bijection from the `4^n / 4` compacted indices onto the
    // block bases, so the four amplitudes one thread touches are disjoint from
    // every other thread's.
    unsafe { launch_counted(builder, cfg, "dm_reset", ctx.device(), 1) }
}

pub(crate) fn conjugate(ctx: &GpuContext, state: &mut GpuState, n: usize) -> Result<()> {
    let len = buffer_len(state, n);
    let (stream, func) = stream_and_fn(ctx, "dm_conjugate")?;
    let cfg = linear_cfg(BLOCK_SIZE, grid_for(len, BLOCK_SIZE));
    let mut builder = stream.launch_builder(&func);
    builder.arg(state.buffer_mut().raw_mut()).arg(&len);
    // SAFETY: signature matches the kernel and the grid covers `len`.
    unsafe { launch_counted(builder, cfg, "dm_conjugate", ctx.device(), 1) }
}

/// `rho[r][c] *= table[r] * conj(table[c])` for a `2^n`-entry phase table.
pub(crate) fn diagonal_sandwich(
    ctx: &GpuContext,
    state: &mut GpuState,
    n: usize,
    table: &[Complex64],
) -> Result<()> {
    let len = buffer_len(state, n);
    debug_assert_eq!(table.len(), 1usize << n);
    let n_i = n as i32;
    let device = ctx.device();
    let (stream, func) = stream_and_fn(ctx, "dm_diagonal_sandwich")?;
    let cfg = linear_cfg(BLOCK_SIZE, grid_for(len, BLOCK_SIZE));
    let mut scratch = ctx.launcher_scratch();
    let table_buf = super::stage_complex(&mut scratch.blob, device, table)?;
    let mut builder = stream.launch_builder(&func);
    builder
        .arg(state.buffer_mut().raw_mut())
        .arg(&len)
        .arg(&n_i)
        .arg(&table_buf.f64s);
    // SAFETY: signature matches the kernel; the grid covers `len`, every table
    // read is below `2^n`, and the table is held by the scratch guard.
    unsafe { launch_counted(builder, cfg, "dm_diagonal_sandwich", ctx.device(), 1) }
}

/// One complex multiply per amplitude by the diagonal block superoperator
/// `diag`, indexed `4 * tr + tc`. Passed by value in kernel parameter space
/// with zero HtoD transfer.
pub(crate) fn kraus_2q_diagonal(
    ctx: &GpuContext,
    state: &mut GpuState,
    n: usize,
    q0: usize,
    q1: usize,
    diag: &[Complex64; 16],
) -> Result<()> {
    check_pair(n, q0, q1)?;
    let len = buffer_len(state, n);
    let (q0_i, q1_i, n_i) = (q0 as i32, q1 as i32, n as i32);
    let mut arg = DmDiag2qArg { d: [0.0; 32] };
    for (i, &c) in diag.iter().enumerate() {
        arg.d[2 * i] = c.re;
        arg.d[2 * i + 1] = c.im;
    }
    let (stream, func) = stream_and_fn(ctx, "dm_kraus_2q_diagonal")?;
    let cfg = linear_cfg(BLOCK_SIZE, grid_for(len, BLOCK_SIZE));
    let mut builder = stream.launch_builder(&func);
    builder
        .arg(state.buffer_mut().raw_mut())
        .arg(&len)
        .arg(&q0_i)
        .arg(&q1_i)
        .arg(&n_i)
        .arg(&arg);
    // SAFETY: signature matches `dm_kraus_2q_diagonal`; the grid covers `len` and
    // `arg` travels by value in parameter space.
    unsafe { launch_counted(builder, cfg, "dm_kraus_2q_diagonal", ctx.device(), 1) }
}

/// 16x16 block superoperator sweep, `s` indexed `[4 * tr + tc][4 * trp + tcp]`.
/// Dispatches sparse maps (`total_nnz <= 128`) by value through shared memory
/// CSR kernels with zero HtoD upload, dense real maps through a single transposed
/// plane, and general complex maps through the Gauss kernel over three planes.
pub(crate) fn kraus_2q_dense(
    ctx: &GpuContext,
    state: &mut GpuState,
    n: usize,
    q0: usize,
    q1: usize,
    s: &[[Complex64; 16]; 16],
) -> Result<()> {
    check_pair(n, q0, q1)?;
    let groups = buffer_len(state, n) >> 4;
    let (q0_i, q1_i, n_i) = (q0 as i32, q1 as i32, n as i32);
    let device = ctx.device();

    let zero = Complex64::new(0.0, 0.0);
    let is_real = s.iter().all(|row| row.iter().all(|c| c.im == 0.0));
    let total_nnz: usize = s
        .iter()
        .map(|row| row.iter().filter(|&&c| c != zero).count())
        .sum();

    if total_nnz <= DM_CSR_MAX_NNZ {
        let cfg = linear_cfg(DM_CSR_BLOCK_SIZE, grid_for(groups, DM_CSR_BLOCK_SIZE));
        if is_real {
            let mut arg = DmCsr2qRealArg {
                val: [0.0; DM_CSR_MAX_NNZ],
                col: [0u8; DM_CSR_MAX_NNZ],
                row_off: [0u8; 17],
                _pad: [0u8; 7],
            };
            let mut k = 0usize;
            for (r, row) in s.iter().enumerate() {
                arg.row_off[r] = k as u8;
                for (c, &e) in row.iter().enumerate() {
                    if e != zero {
                        arg.val[k] = e.re;
                        arg.col[k] = c as u8;
                        k += 1;
                    }
                }
            }
            arg.row_off[16] = k as u8;
            let (stream, func) = stream_and_fn(ctx, "dm_kraus_2q_csr_real")?;
            let mut builder = stream.launch_builder(&func);
            builder
                .arg(state.buffer_mut().raw_mut())
                .arg(&groups)
                .arg(&q0_i)
                .arg(&q1_i)
                .arg(&n_i)
                .arg(&arg);
            // SAFETY: signature matches `dm_kraus_2q_csr_real`; each thread owns one
            // disjoint 16-amplitude block, `col` entries are in `0..16`, `row_off[16] <= 128`,
            // and `arg` travels by value in kernel parameter space.
            return unsafe { launch_counted(builder, cfg, "dm_kraus_2q_csr_real", device, 1) };
        }
        let mut arg = DmCsr2qComplexArg {
            re: [0.0; DM_CSR_MAX_NNZ],
            im: [0.0; DM_CSR_MAX_NNZ],
            col: [0u8; DM_CSR_MAX_NNZ],
            row_off: [0u8; 17],
            _pad: [0u8; 7],
        };
        let mut k = 0usize;
        for (r, row) in s.iter().enumerate() {
            arg.row_off[r] = k as u8;
            for (c, &e) in row.iter().enumerate() {
                if e != zero {
                    arg.re[k] = e.re;
                    arg.im[k] = e.im;
                    arg.col[k] = c as u8;
                    k += 1;
                }
            }
        }
        arg.row_off[16] = k as u8;
        let (stream, func) = stream_and_fn(ctx, "dm_kraus_2q_csr_complex")?;
        let mut builder = stream.launch_builder(&func);
        builder
            .arg(state.buffer_mut().raw_mut())
            .arg(&groups)
            .arg(&q0_i)
            .arg(&q1_i)
            .arg(&n_i)
            .arg(&arg);
        // SAFETY: signature matches `dm_kraus_2q_csr_complex`; each thread owns one
        // disjoint 16-amplitude block, `col` entries are in `0..16`, `row_off[16] <= 128`,
        // and `arg` travels by value in kernel parameter space.
        return unsafe { launch_counted(builder, cfg, "dm_kraus_2q_csr_complex", device, 1) };
    }

    let total_threads = groups << 2;
    let cfg = linear_cfg(BLOCK_SIZE, grid_for(total_threads, BLOCK_SIZE));
    let mut scratch = ctx.launcher_scratch();
    let ring = match scratch.dm_superop_ring.as_mut() {
        Some(r) => r,
        None => {
            let created = DmSuperopRing::new(device)?;
            scratch.dm_superop_ring.insert(created)
        }
    };
    if is_real {
        let (stream, func) = stream_and_fn(ctx, "dm_kraus_2q_real")?;
        let s_ptr = ring.upload_real_slot(device, s)?;
        let mut builder = stream.launch_builder(&func);
        builder
            .arg(state.buffer_mut().raw_mut())
            .arg(&groups)
            .arg(&q0_i)
            .arg(&q1_i)
            .arg(&n_i)
            .arg(&s_ptr);
        // SAFETY: signature matches `dm_kraus_2q_real`; four consecutive warp lanes
        // cooperate on each disjoint 16-amplitude block, and `s_ptr` holds 256 f64s in a
        // device ring slot written in stream order before this launch.
        return unsafe { launch_counted(builder, cfg, "dm_kraus_2q_real", device, 1) };
    }
    let (stream, func) = stream_and_fn(ctx, "dm_kraus_2q_dense")?;
    let s_ptr = ring.upload_slot(device, s)?;
    let mut builder = stream.launch_builder(&func);
    builder
        .arg(state.buffer_mut().raw_mut())
        .arg(&groups)
        .arg(&q0_i)
        .arg(&q1_i)
        .arg(&n_i)
        .arg(&s_ptr);
    // SAFETY: signature matches `dm_kraus_2q_dense`; four consecutive warp lanes
    // cooperate on each disjoint 16-amplitude block, and `s_ptr` holds 768 f64s in a
    // device ring slot written in stream order before this launch.
    unsafe { launch_counted(builder, cfg, "dm_kraus_2q_dense", device, 1) }
}

/// `B -> alpha B + beta Tr(B) I` on every `(q0, q1)` block.
pub(crate) fn depolarizing_2q(
    ctx: &GpuContext,
    state: &mut GpuState,
    n: usize,
    q0: usize,
    q1: usize,
    alpha: f64,
    beta: f64,
) -> Result<()> {
    check_pair(n, q0, q1)?;
    let groups = buffer_len(state, n) >> 4;
    let (q0_i, q1_i, n_i) = (q0 as i32, q1 as i32, n as i32);
    let (stream, func) = stream_and_fn(ctx, "dm_depolarizing_2q")?;
    let cfg = linear_cfg(BLOCK_SIZE, grid_for(groups, BLOCK_SIZE));
    let mut builder = stream.launch_builder(&func);
    builder
        .arg(state.buffer_mut().raw_mut())
        .arg(&groups)
        .arg(&q0_i)
        .arg(&q1_i)
        .arg(&n_i)
        .arg(&alpha)
        .arg(&beta);
    // SAFETY: signature matches the kernel; block bases are disjoint as in
    // `kraus_2q_dense`, so each thread owns its 16 amplitudes.
    unsafe { launch_counted(builder, cfg, "dm_depolarizing_2q", ctx.device(), 1) }
}

/// Fill the buffer with `|psi><psi|` for the `2^n` amplitudes `amps`.
pub(crate) fn outer_product(
    ctx: &GpuContext,
    state: &mut GpuState,
    n: usize,
    amps: &[Complex64],
) -> Result<()> {
    let len = buffer_len(state, n);
    debug_assert_eq!(amps.len(), 1usize << n);
    let n_i = n as i32;
    let device = ctx.device();
    let (stream, func) = stream_and_fn(ctx, "dm_outer_product")?;
    let cfg = linear_cfg(BLOCK_SIZE, grid_for(len, BLOCK_SIZE));
    let mut scratch = ctx.launcher_scratch();
    let amps_buf = ensure_scratch(&mut scratch.f64_a, device, complex_as_interleaved(amps))?;
    let mut builder = stream.launch_builder(&func);
    builder
        .arg(state.buffer_mut().raw_mut())
        .arg(&len)
        .arg(&n_i)
        .arg(amps_buf.raw());
    // SAFETY: signature matches the kernel; the grid covers `len`, every
    // amplitude read is below `2^n`, and the table is held by the scratch guard.
    unsafe { launch_counted(builder, cfg, "dm_outer_product", ctx.device(), 1) }
}

/// `sum_j (-1)^{popcount(j & zmask)} rho[j][j ^ xmask]` per `(xmask, zmask)`
/// pair, the complex accumulator behind `Tr(rho P)` before the `i^{num_y}`
/// factor. Two launches and a `16 * masks.len()` byte readback.
pub(crate) fn pauli_sums(
    ctx: &GpuContext,
    state: &GpuState,
    n: usize,
    masks: &[(u64, u64)],
) -> Result<Vec<Complex64>> {
    buffer_len(state, n);
    if masks.is_empty() {
        return Ok(Vec::new());
    }
    let d: u64 = 1u64 << n;
    let elems_per_block = 2u64 * BLOCK_SIZE as u64;
    let blocks_per_mask = d.div_ceil(elems_per_block).max(1) as u32;
    let num_masks = super::require_u32("dm_pauli_expect", "masks", masks.len())?;
    let device = ctx.device();
    let stream = device.stream()?;
    let stage1 = device.function("dm_pauli_expect")?;
    let xmasks: Vec<u64> = masks.iter().map(|m| m.0).collect();
    let zmasks: Vec<u64> = masks.iter().map(|m| m.1).collect();

    let mut scratch = ctx.launcher_scratch();
    let scratch = &mut *scratch;
    let partial_len = 2 * masks.len() * blocks_per_mask as usize;
    super::ensure_capacity(&mut scratch.measure_partials, device, partial_len)?;
    ensure_scratch(&mut scratch.u64_a, device, &xmasks)?;
    ensure_scratch(&mut scratch.u64_b, device, &zmasks)?;
    let partials = scratch.measure_partials.as_mut().unwrap();
    for (mask_base, launch_masks) in super::grid_y_tiles(num_masks) {
        let cfg = LaunchConfig {
            grid_dim: (blocks_per_mask, launch_masks, 1),
            block_dim: (BLOCK_SIZE, 1, 1),
            shared_mem_bytes: 2 * BLOCK_SIZE * std::mem::size_of::<f64>() as u32,
        };
        let mut builder = stream.launch_builder(&stage1);
        builder
            .arg(state.buffer().raw())
            .arg(&d)
            .arg(scratch.u64_a.as_ref().unwrap().raw())
            .arg(scratch.u64_b.as_ref().unwrap().raw())
            .arg(&mask_base)
            .arg(partials.raw_mut());
        // SAFETY: signature matches the kernel. `blocks_per_mask` blocks of two
        // rows per thread cover the `d` rows of each of the `launch_masks` masks
        // from `mask_base`, which end at or below `num_masks`,
        // every read `j * d + (j ^ x)` stays inside the `d * d` buffer because
        // `x < d`, and `partials` holds two f64s per (mask, block).
        unsafe { launch_counted(builder, cfg, "dm_pauli_expect", ctx.device(), 0) }?;
    }
    super::finalize_pauli_sums(device, scratch, num_masks, blocks_per_mask, BLOCK_SIZE, 1.0)
}

/// On-device partial trace of the `4^n` density matrix onto `subsystem` (`subsystem[0]` is LSB).
/// Transfers only the `4^k` output matrix across PCIe instead of the full `4^n` buffer.
pub(crate) fn partial_trace(
    ctx: &GpuContext,
    state: &GpuState,
    n: usize,
    subsystem: &[usize],
) -> Result<Vec<Complex64>> {
    const MAX_SCRATCH_OUT_F64: usize = 1 << 18; // 2 MiB

    buffer_len(state, n);
    let k = subsystem.len();
    debug_assert!(k >= 1 && k <= n && k <= 32);

    let mut meta = DmSubMetaArg {
        sub: [0u8; 32],
        sorted: [0u8; 32],
        k: k as i32,
    };
    let mut sorted_vec = [0u8; 32];
    for (i, &q) in subsystem.iter().enumerate() {
        meta.sub[i] = q as u8;
        sorted_vec[i] = q as u8;
    }
    sorted_vec[..k].sort_unstable();
    meta.sorted[..k].copy_from_slice(&sorted_vec[..k]);

    let dim = 1usize << k;
    let dim_u32 = require_u32("dm_partial_trace", "dim", dim)?;
    let out_entries = dim * dim;
    let out_f64 = 2 * out_entries;
    let groups: u64 = 1u64 << (n - k);
    let n_i = n as i32;

    let device = ctx.device();
    let mut scratch = ctx.launcher_scratch();
    let mut temp_out: Option<GpuBuffer<f64>>;
    let out_buf: &mut GpuBuffer<f64> = if out_f64 <= MAX_SCRATCH_OUT_F64 {
        ensure_capacity(&mut scratch.f64_a, device, out_f64)?
    } else {
        temp_out = Some(GpuBuffer::alloc_zeros(device, out_f64)?);
        temp_out.as_mut().unwrap()
    };

    if groups >= 16 {
        let (stream, func) = stream_and_fn(ctx, "dm_partial_trace")?;
        let block = (groups.min(u64::from(BLOCK_SIZE)) as u32)
            .next_power_of_two()
            .clamp(32, BLOCK_SIZE);
        let grid = require_u32("dm_partial_trace", "entries", out_entries)?;
        let cfg = linear_cfg(block, grid);
        let mut builder = stream.launch_builder(&func);
        builder
            .arg(state.buffer().raw())
            .arg(&n_i)
            .arg(&groups)
            .arg(&meta)
            .arg(&dim_u32)
            .arg(out_buf.raw_mut());
        // SAFETY: signature matches `dm_partial_trace`; `meta` lists distinct qubits below
        // `n`, every read stays within `4^n`, and `out_buf` holds `dim*dim` double2s.
        unsafe { launch_counted(builder, cfg, "dm_partial_trace", device, 0) }?;
    } else {
        let (stream, func) = stream_and_fn(ctx, "dm_partial_trace_wide")?;
        let cfg = linear_cfg(BLOCK_SIZE, grid_for(out_entries as u64, BLOCK_SIZE));
        let mut builder = stream.launch_builder(&func);
        builder
            .arg(state.buffer().raw())
            .arg(&n_i)
            .arg(&groups)
            .arg(&meta)
            .arg(&dim_u32)
            .arg(out_buf.raw_mut());
        // SAFETY: signature matches `dm_partial_trace_wide`; `out_buf` holds `dim*dim` double2s.
        unsafe { launch_counted(builder, cfg, "dm_partial_trace_wide", device, 0) }?;
    }

    let mut host = vec![0.0_f64; out_f64];
    out_buf.copy_prefix_to_host(device, &mut host)?;
    Ok(host
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| Complex64::new(c[0], c[1]))
        .collect())
}
