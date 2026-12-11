//! Launchers and device buffers for the `F_p` cyclotomic Clifford+T oracle kernels.

use std::sync::Arc;

use cudarc::driver::{
    DevicePtr, DevicePtrMut, DeviceRepr, LaunchConfig, PushKernelArg, ValidAsZeroBits,
};

use crate::error::Result;
use crate::gpu::GpuContext;
use crate::gpu::memory::GpuBuffer;

use super::{grid_for, launch_counted, linear_cfg, require_u32, stream_and_fn};

pub(crate) const KERNEL_SOURCE: &str = include_str!("cyclotomic.cu");

const BLOCK_SIZE: u32 = 256;
const REDUCE_MAX_BLOCKS: u32 = 4096;
const TILE_QUBITS: usize = 10;
pub(crate) const TILE_HI_QUBITS: usize = 7;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CyclotomicFieldArg {
    pub(crate) p: u32,
    pub(crate) p_inv_neg: u32,
    pub(crate) w8: u32,
    pub(crate) w8_inv: u32,
    pub(crate) imag: u32,
    pub(crate) neg_imag: u32,
    pub(crate) inv_sqrt2: u32,
    pub(crate) sx_diag: u32,
    pub(crate) sx_off: u32,
}

// SAFETY: plain `repr(C)` `u32` struct matching `struct CyclotomicField` in `cyclotomic.cu`.
unsafe impl DeviceRepr for CyclotomicFieldArg {}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(crate) struct CyclotomicOpArg {
    pub(crate) kind: u32,
    pub(crate) q0: u32,
    pub(crate) q1: u32,
    pub(crate) c0: u32,
    pub(crate) c1: u32,
    pub(crate) c2: u32,
    pub(crate) c3: u32,
    pub(crate) pad: u32,
}

// SAFETY: plain `repr(C)` `u32` struct matching `struct CyclotomicOp` in `cyclotomic.cu`.
unsafe impl DeviceRepr for CyclotomicOpArg {}
// SAFETY: all zero `CyclotomicOpArg` is a valid `repr(C)` struct of `u32`s.
unsafe impl ValidAsZeroBits for CyclotomicOpArg {}

#[repr(C)]
#[derive(Clone, Copy)]
struct CyclotomicHiQubitsArg {
    q: [u32; TILE_HI_QUBITS],
}

// SAFETY: plain `repr(C)` `[u32; 7]` matching `struct CyclotomicHiQubits` in `cyclotomic.cu`.
unsafe impl DeviceRepr for CyclotomicHiQubitsArg {}

pub(crate) struct CyclotomicTileSlice {
    pub(crate) hi_qubits: [u32; TILE_HI_QUBITS],
    pub(crate) op_offset: u32,
    pub(crate) op_count: u32,
}

/// Bytecode uploaded to the device once per prime and reused across all basis probes.
pub(crate) struct PreparedGpuProgram {
    ops_buf: Option<GpuBuffer<CyclotomicOpArg>>,
    tiles: Vec<CyclotomicTileSlice>,
    total_ops: u32,
}

impl PreparedGpuProgram {
    pub(crate) fn upload(
        context: &GpuContext,
        flat_ops: &[CyclotomicOpArg],
        tiles: Vec<CyclotomicTileSlice>,
    ) -> Result<Self> {
        if flat_ops.is_empty() {
            return Ok(Self {
                ops_buf: None,
                tiles: Vec::new(),
                total_ops: 0,
            });
        }
        let total_ops = require_u32("cyclotomic", "op_count", flat_ops.len())?;
        let ops_buf = GpuBuffer::from_host(context.device(), flat_ops)?;
        Ok(Self {
            ops_buf: Some(ops_buf),
            tiles,
            total_ops,
        })
    }
}

/// Device `2^n` `u32` Montgomery statevector (`4 bytes/amplitude`) and scalar reduction scratch.
pub(crate) struct CyclotomicGpuState {
    context: Arc<GpuContext>,
    state: GpuBuffer<u32>,
    num_qubits: usize,
    freshly_zeroed: bool,
    scalar_u32: GpuBuffer<u32>,
    scalar_u64: GpuBuffer<u64>,
}

impl CyclotomicGpuState {
    pub(crate) fn new(context: Arc<GpuContext>, num_qubits: usize) -> Result<Self> {
        let len = 1usize << num_qubits;
        let device = context.device();
        let state = GpuBuffer::<u32>::alloc_zeros(device, len)?;
        let scalar_u32 = GpuBuffer::<u32>::alloc_zeros(device, 1)?;
        let scalar_u64 = GpuBuffer::<u64>::alloc_zeros(device, 3)?;
        Ok(Self {
            context,
            state,
            num_qubits,
            freshly_zeroed: true,
            scalar_u32,
            scalar_u64,
        })
    }

    pub(crate) fn context(&self) -> &GpuContext {
        &self.context
    }

    pub(crate) fn reset_to_basis(&mut self, basis_idx: u64, mont_one: u32) -> Result<()> {
        let device = self.context.device();
        if self.freshly_zeroed {
            self.freshly_zeroed = false;
        } else {
            self.state.zero(device)?;
        }
        let (stream, func) = stream_and_fn(&self.context, "cyclotomic_set_basis_state")?;
        let (state_ptr, _state_guard) = self.state.raw_mut().device_ptr_mut(stream);
        let mut builder = stream.launch_builder(&func);
        builder.arg(&state_ptr);
        builder.arg(&basis_idx);
        builder.arg(&mont_one);
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (1, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: `state_ptr` has `2^num_qubits` elements and `basis_idx < 2^num_qubits`;
        // the guard keeps the slice alive until the launch completes on `stream`.
        unsafe { launch_counted(builder, cfg, "cyclotomic_set_basis_state", device, 0) }
    }

    pub(crate) fn run_program(
        &mut self,
        program: &PreparedGpuProgram,
        field_arg: CyclotomicFieldArg,
    ) -> Result<()> {
        let Some(ops_buf) = program.ops_buf.as_ref() else {
            return Ok(());
        };
        let device = self.context.device();

        if self.num_qubits < TILE_QUBITS {
            let (stream, func) = stream_and_fn(&self.context, "cyclotomic_apply_small")?;
            let (state_ptr, _state_guard) = self.state.raw_mut().device_ptr_mut(stream);
            let (ops_ptr, _ops_guard) = ops_buf.raw().device_ptr(stream);
            let n_u32 = self.num_qubits as u32;
            let op_count = program.total_ops;
            let mut builder = stream.launch_builder(&func);
            builder.arg(&state_ptr);
            builder.arg(&n_u32);
            builder.arg(&ops_ptr);
            builder.arg(&op_count);
            builder.arg(&field_arg);
            let cfg = linear_cfg(BLOCK_SIZE, 1);
            // SAFETY: `state_ptr` has `1 << n_u32` elements (`n_u32 < 10`) and `ops_ptr` has
            // `op_count` valid ops with local qubits in `0..n_u32`.
            unsafe { launch_counted(builder, cfg, "cyclotomic_apply_small", device, 1) }?;
            return Ok(());
        }

        let (stream, func) = stream_and_fn(&self.context, "cyclotomic_apply_tile_10q")?;
        let grid_blocks = require_u32(
            "cyclotomic_apply_tile_10q",
            "grid_blocks",
            1usize << (self.num_qubits - TILE_QUBITS),
        )?;
        let cfg = linear_cfg(BLOCK_SIZE, grid_blocks);
        let (state_ptr, _state_guard) = self.state.raw_mut().device_ptr_mut(stream);
        let (ops_ptr, _ops_guard) = ops_buf.raw().device_ptr(stream);

        for tile in &program.tiles {
            let hi_arg = CyclotomicHiQubitsArg { q: tile.hi_qubits };
            let mut builder = stream.launch_builder(&func);
            builder.arg(&state_ptr);
            builder.arg(&ops_ptr);
            builder.arg(&tile.op_offset);
            builder.arg(&tile.op_count);
            builder.arg(&hi_arg);
            builder.arg(&field_arg);
            // SAFETY: `grid_blocks * 1024 == 2^num_qubits`, `hi_arg` holds 7 sorted distinct
            // indices in `3..num_qubits`, and `ops_ptr[op_offset..op_offset+op_count]` holds
            // valid ops with local qubits in `0..10`.
            unsafe { launch_counted(builder, cfg, "cyclotomic_apply_tile_10q", device, 1) }?;
        }
        Ok(())
    }

    pub(crate) fn reduce_equivalence(
        &mut self,
        probe_basis: u64,
    ) -> Result<(u32, u64, Option<u64>)> {
        let device = self.context.device();
        self.scalar_u32.copy_from_host(device, &[0u32])?;
        self.scalar_u64
            .copy_from_host(device, &[0u64, u64::MAX, 0u64])?;

        {
            let len = 1u64 << self.num_qubits;
            let blocks = grid_for(len, BLOCK_SIZE).min(REDUCE_MAX_BLOCKS);
            let cfg = linear_cfg(BLOCK_SIZE, blocks);
            let (stream, func) = stream_and_fn(&self.context, "cyclotomic_reduce_equivalence")?;
            let (state_ptr, _state_guard) = self.state.raw().device_ptr(stream);
            let (amp_ptr, _amp_guard) = self.scalar_u32.raw_mut().device_ptr_mut(stream);
            let (u64_ptr, _u64_guard) = self.scalar_u64.raw_mut().device_ptr_mut(stream);
            let first_ptr = u64_ptr + std::mem::size_of::<u64>() as u64;

            let mut builder = stream.launch_builder(&func);
            builder.arg(&state_ptr);
            builder.arg(&len);
            builder.arg(&probe_basis);
            builder.arg(&amp_ptr);
            builder.arg(&u64_ptr);
            builder.arg(&first_ptr);
            // SAFETY: `state_ptr` has `len` elements, `amp_ptr` holds 1 `u32`, and `u64_ptr` holds
            // 3 `u64`s so `u64_ptr` and `first_ptr` are valid disjoint device slots.
            unsafe { launch_counted(builder, cfg, "cyclotomic_reduce_equivalence", device, 1) }?;
        }

        let mut amp_host = [0u32; 1];
        let mut stats_host = [0u64; 3];
        self.scalar_u32.copy_prefix_to_host(device, &mut amp_host)?;
        self.scalar_u64
            .copy_prefix_to_host(device, &mut stats_host)?;
        let mismatch_count = stats_host[0];
        let first_mismatch =
            (mismatch_count > 0 && stats_host[1] != u64::MAX).then_some(stats_host[1]);
        Ok((amp_host[0], mismatch_count, first_mismatch))
    }

    pub(crate) fn reduce_support(
        &mut self,
        forbidden_mask: Option<(u64, u64)>,
    ) -> Result<(u64, u64, Option<u64>)> {
        let device = self.context.device();
        self.scalar_u64
            .copy_from_host(device, &[0u64, 0u64, u64::MAX])?;

        {
            let (has_forbidden, forbid_mask, forbid_expected) = match forbidden_mask {
                Some((mask, expected)) => (1u32, mask, expected),
                None => (0u32, 0u64, 0u64),
            };
            let len = 1u64 << self.num_qubits;
            let blocks = grid_for(len, BLOCK_SIZE).min(REDUCE_MAX_BLOCKS);
            let cfg = linear_cfg(BLOCK_SIZE, blocks);
            let (stream, func) = stream_and_fn(&self.context, "cyclotomic_reduce_support")?;
            let (state_ptr, _state_guard) = self.state.raw().device_ptr(stream);
            let (u64_ptr, _u64_guard) = self.scalar_u64.raw_mut().device_ptr_mut(stream);
            let forbid_ptr = u64_ptr + std::mem::size_of::<u64>() as u64;
            let first_ptr = u64_ptr + (2 * std::mem::size_of::<u64>()) as u64;

            let mut builder = stream.launch_builder(&func);
            builder.arg(&state_ptr);
            builder.arg(&len);
            builder.arg(&has_forbidden);
            builder.arg(&forbid_mask);
            builder.arg(&forbid_expected);
            builder.arg(&u64_ptr);
            builder.arg(&forbid_ptr);
            builder.arg(&first_ptr);
            // SAFETY: `state_ptr` has `len` elements and `u64_ptr` holds 3 `u64`s covering
            // `u64_ptr`, `forbid_ptr`, and `first_ptr`.
            unsafe { launch_counted(builder, cfg, "cyclotomic_reduce_support", device, 1) }?;
        }

        let mut stats_host = [0u64; 3];
        self.scalar_u64
            .copy_prefix_to_host(device, &mut stats_host)?;
        let support_count = stats_host[0];
        let leak_count = stats_host[1];
        let first_leak = (leak_count > 0 && stats_host[2] != u64::MAX).then_some(stats_host[2]);
        Ok((support_count, leak_count, first_leak))
    }

    pub(crate) fn gather_bases(&self, query_bases: &[u64]) -> Result<Vec<u32>> {
        if query_bases.is_empty() {
            return Ok(Vec::new());
        }
        let device = self.context.device();
        let num_queries = require_u32("cyclotomic_gather_bases", "num_queries", query_bases.len())?;
        let bases_buf = GpuBuffer::from_host(device, query_bases)?;
        let mut out_buf = GpuBuffer::<u32>::alloc_zeros(device, query_bases.len())?;

        {
            let blocks = grid_for(u64::from(num_queries), BLOCK_SIZE);
            let cfg = linear_cfg(BLOCK_SIZE, blocks);
            let (stream, func) = stream_and_fn(&self.context, "cyclotomic_gather_bases")?;
            let (state_ptr, _state_guard) = self.state.raw().device_ptr(stream);
            let (bases_ptr, _bases_guard) = bases_buf.raw().device_ptr(stream);
            let (out_ptr, _out_guard) = out_buf.raw_mut().device_ptr_mut(stream);

            let mut builder = stream.launch_builder(&func);
            builder.arg(&state_ptr);
            builder.arg(&bases_ptr);
            builder.arg(&num_queries);
            builder.arg(&out_ptr);
            // SAFETY: every index in `query_bases` was validated `< 2^num_qubits`, and `out_ptr`
            // holds `num_queries` `u32` elements.
            unsafe { launch_counted(builder, cfg, "cyclotomic_gather_bases", device, 0) }?;
        }

        let mut host = vec![0u32; query_bases.len()];
        out_buf.copy_prefix_to_host(device, &mut host)?;
        Ok(host)
    }
}
