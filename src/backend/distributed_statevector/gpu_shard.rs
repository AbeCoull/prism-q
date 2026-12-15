//! GPU-backed shard exchanges (CUDA-aware MPI and double-buffered host-staged
//! exchanges with async communication/compute overlap) for
//! [`DistributedStatevectorBackend`].

use num_complex::Complex64;

use super::DistributedStatevectorBackend;
use super::shard::{combine_shard, required_local_qubits};
use crate::backend::Backend;
use crate::circuit::Instruction;
use crate::error::Result;
use crate::gates::Gate;
use crate::gpu::{GpuBuffer, complex_as_interleaved, complex_as_interleaved_mut};

/// Default tile size in amplitudes (1 MiB) for pipelined GPU host-staged
/// exchanges, chosen so tile `k + 1`'s transport exchange overlaps tile `k`'s
/// host combine and H2D upload while staying inside L2/L3 cache.
const GPU_OVERLAP_TILE_AMPS: usize = 1 << 16;

/// Persistent grow-only host staging buffers for double-buffered GPU shard
/// exchanges, avoiding per-exchange heap allocation and OS page faults.
#[derive(Default)]
pub(super) struct GpuStageBuffers {
    send_a: Vec<Complex64>,
    send_b: Vec<Complex64>,
    recv_a: Vec<Complex64>,
    recv_b: Vec<Complex64>,
}

impl GpuStageBuffers {
    fn prepare(&mut self, tile: usize, double_buffer: bool) {
        let zero = Complex64::new(0.0, 0.0);
        if self.send_a.len() < tile {
            self.send_a.resize(tile, zero);
        }
        if self.recv_a.len() < tile {
            self.recv_a.resize(tile, zero);
        }
        if double_buffer {
            if self.send_b.len() < tile {
                self.send_b.resize(tile, zero);
            }
            if self.recv_b.len() < tile {
                self.recv_b.resize(tile, zero);
            }
        }
    }
}

impl DistributedStatevectorBackend {
    /// Whether this backend's local shard currently resides in CUDA device memory.
    #[inline]
    pub fn is_on_gpu(&self) -> bool {
        self.inner.is_gpu_resident()
    }

    /// Tile size in amplitudes for GPU staged exchanges: honors `exchange_chunk`
    /// strictly, and splits large slices at [`GPU_OVERLAP_TILE_AMPS`] so
    /// communication and compute/H2D overlap.
    #[inline]
    fn gpu_exchange_tile(&self, total: usize) -> usize {
        let cap = if total > GPU_OVERLAP_TILE_AMPS {
            self.exchange_chunk.min(GPU_OVERLAP_TILE_AMPS)
        } else {
            self.exchange_chunk
        };
        cap.min(total).max(1)
    }

    fn ensure_gpu_recv(&mut self, amps: usize) -> Result<()> {
        let f64_len = amps * 2;
        let needs_alloc = self.gpu_recv.as_ref().is_none_or(|buf| buf.len() < f64_len);
        if needs_alloc {
            let ctx = self
                .gpu_context
                .as_ref()
                .expect("ensure_gpu_recv requires gpu_context");
            self.gpu_recv = Some(GpuBuffer::<f64>::alloc_zeros(ctx.device(), f64_len)?);
        }
        Ok(())
    }

    /// Temporarily stage the GPU shard onto `self.inner.state`, run `f`, and
    /// upload the updated shard back into the same `GpuState` allocation.
    pub(super) fn with_gpu_shard_on_host(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<()>,
    ) -> Result<()> {
        let Some(gpu) = self.inner.detach_gpu_to_host()? else {
            return f(self);
        };
        let res = f(self);
        let restore = self.inner.restore_gpu_from_host(gpu);
        res?;
        restore
    }

    /// Download raw amplitudes of a GPU-resident shard without applying `pending_norm`.
    pub(super) fn download_raw_gpu_shard(&self) -> Result<Vec<Complex64>> {
        let gpu = self
            .inner
            .gpu_state()
            .expect("download_raw_gpu_shard requires gpu_state");
        let len = 1usize << self.local_qubits();
        let mut out = vec![Complex64::new(0.0, 0.0); len];
        gpu.buffer()
            .copy_to_host(gpu.context().device(), complex_as_interleaved_mut(&mut out))?;
        Ok(out)
    }

    /// Exchange a contiguous amplitude slice `[base_amp..base_amp + total]`
    /// with `partner`, replacing it with the partner's corresponding slice.
    ///
    /// Uses direct device-pointer `MPI_Sendrecv` when the transport advertises
    /// CUDA-aware support, and double-buffered D2H / `sendrecv_c64_overlap` /
    /// H2D pipelining otherwise.
    fn gpu_exchange_contiguous_replace(
        &mut self,
        partner: usize,
        base_amp: usize,
        total: usize,
    ) -> Result<()> {
        if total == 0 {
            return Ok(());
        }
        if self.context.comm().supports_cuda_aware() {
            let chunk = self.exchange_chunk.min(total).max(1);
            self.ensure_gpu_recv(chunk)?;
            let comm = self.context.comm().clone();
            let mut off = 0usize;
            while off < total {
                let count = (off + chunk).min(total) - off;
                self.count_exchange(count);
                let gpu = self.inner.gpu_state_mut().expect("gpu_state");
                let ctx = gpu.context().clone();
                let device = ctx.device();
                let recv_buf = self.gpu_recv.as_mut().expect("gpu_recv");
                let send_ptr = gpu
                    .buffer()
                    .sync_device_ptr_at(device, (base_amp + off) * 2)?
                    as *const Complex64;
                let recv_ptr = recv_buf.sync_device_ptr_at(device, 0)? as *mut Complex64;
                // SAFETY: both pointers target live device buffers synced on this stream
                // covering at least `count` Complex64 amplitudes and do not alias.
                unsafe {
                    comm.sendrecv_device_c64(partner, send_ptr, recv_ptr, count);
                }
                gpu.buffer_mut().copy_range_from_device(
                    device,
                    (base_amp + off) * 2,
                    recv_buf,
                    0,
                    count * 2,
                )?;
                off += count;
            }
            return Ok(());
        }

        let tile = self.gpu_exchange_tile(total);
        let comm = self.context.comm().clone();
        self.gpu_stage.prepare(tile, total > tile);

        let mut prev = 0..tile.min(total);
        {
            let gpu = self.inner.gpu_state().expect("gpu_state");
            let device = gpu.context().device();
            gpu.buffer().copy_range_to_host(
                device,
                (base_amp + prev.start) * 2,
                complex_as_interleaved_mut(&mut self.gpu_stage.send_a[..prev.len()]),
            )?;
        }
        self.count_exchange(prev.len());
        comm.sendrecv_c64(
            partner,
            &self.gpu_stage.send_a[..prev.len()],
            &mut self.gpu_stage.recv_a[..prev.len()],
        );

        while prev.end < total {
            let next = prev.end..(prev.end + tile).min(total);
            {
                let gpu = self.inner.gpu_state().expect("gpu_state");
                let device = gpu.context().device();
                gpu.buffer().copy_range_to_host(
                    device,
                    (base_amp + next.start) * 2,
                    complex_as_interleaved_mut(&mut self.gpu_stage.send_b[..next.len()]),
                )?;
            }
            self.count_exchange(next.len());
            let mut h2d_err: Result<()> = Ok(());
            {
                let gpu = self.inner.gpu_state_mut().expect("gpu_state");
                let ctx = gpu.context().clone();
                let stage = &mut self.gpu_stage;
                let prev_buf = &stage.recv_a[..prev.len()];
                let dst_off = (base_amp + prev.start) * 2;
                comm.sendrecv_c64_overlap(
                    partner,
                    &stage.send_b[..next.len()],
                    &mut stage.recv_b[..next.len()],
                    &mut || {
                        h2d_err = gpu.buffer_mut().copy_range_from_host(
                            ctx.device(),
                            dst_off,
                            complex_as_interleaved(prev_buf),
                        );
                    },
                );
            }
            h2d_err?;
            std::mem::swap(&mut self.gpu_stage.send_a, &mut self.gpu_stage.send_b);
            std::mem::swap(&mut self.gpu_stage.recv_a, &mut self.gpu_stage.recv_b);
            prev = next;
        }

        let gpu = self.inner.gpu_state_mut().expect("gpu_state");
        let ctx = gpu.context().clone();
        gpu.buffer_mut().copy_range_from_host(
            ctx.device(),
            (base_amp + prev.start) * 2,
            complex_as_interleaved(&self.gpu_stage.recv_a[..prev.len()]),
        )
    }

    /// Global 1-qubit gate on a GPU-resident shard using CUDA-aware MPI or
    /// double-buffered overlapped D2H / `sendrecv_c64_overlap` / combine + H2D.
    pub(super) fn gpu_apply_global_1q(
        &mut self,
        target: usize,
        mat: [[Complex64; 2]; 2],
    ) -> Result<()> {
        let partner = self.context.rank() ^ (1usize << self.global_bit(target));
        let (c_self, c_remote) = if self.rank_bit_set(target) {
            (mat[1][1], mat[1][0])
        } else {
            (mat[0][0], mat[0][1])
        };
        let total = 1usize << self.local_qubits();

        if self.context.comm().supports_cuda_aware() {
            let chunk = self.exchange_chunk.min(total).max(1);
            self.ensure_gpu_recv(chunk)?;
            let comm = self.context.comm().clone();
            let mut off = 0usize;
            while off < total {
                let count = (off + chunk).min(total) - off;
                self.count_exchange(count);
                let gpu = self.inner.gpu_state_mut().expect("gpu_state");
                let ctx = gpu.context().clone();
                let device = ctx.device();
                let recv_buf = self.gpu_recv.as_ref().expect("gpu_recv");
                let send_ptr =
                    gpu.buffer().sync_device_ptr_at(device, off * 2)? as *const Complex64;
                let recv_ptr = recv_buf.sync_device_ptr_at(device, 0)? as *mut Complex64;
                // SAFETY: both pointers target live synced device buffers covering at least
                // `count` Complex64 amplitudes and do not alias.
                unsafe {
                    comm.sendrecv_device_c64(partner, send_ptr, recv_ptr, count);
                }
                crate::gpu::kernels::dense::launch_combine_shard(
                    &ctx, gpu, recv_buf, off, count, c_self, c_remote,
                )?;
                off += count;
            }
            return Ok(());
        }

        let tile = self.gpu_exchange_tile(total);
        let comm = self.context.comm().clone();
        self.gpu_stage.prepare(tile, total > tile);

        let mut prev = 0..tile.min(total);
        {
            let gpu = self.inner.gpu_state().expect("gpu_state");
            let device = gpu.context().device();
            gpu.buffer().copy_range_to_host(
                device,
                prev.start * 2,
                complex_as_interleaved_mut(&mut self.gpu_stage.send_a[..prev.len()]),
            )?;
        }
        self.count_exchange(prev.len());
        comm.sendrecv_c64(
            partner,
            &self.gpu_stage.send_a[..prev.len()],
            &mut self.gpu_stage.recv_a[..prev.len()],
        );

        while prev.end < total {
            let next = prev.end..(prev.end + tile).min(total);
            {
                let gpu = self.inner.gpu_state().expect("gpu_state");
                let device = gpu.context().device();
                gpu.buffer().copy_range_to_host(
                    device,
                    next.start * 2,
                    complex_as_interleaved_mut(&mut self.gpu_stage.send_b[..next.len()]),
                )?;
            }
            self.count_exchange(next.len());
            let mut h2d_err: Result<()> = Ok(());
            {
                let gpu = self.inner.gpu_state_mut().expect("gpu_state");
                let ctx = gpu.context().clone();
                let stage = &mut self.gpu_stage;
                let prev_own = &mut stage.send_a[..prev.len()];
                let prev_rem = &stage.recv_a[..prev.len()];
                let dst_off = prev.start * 2;
                comm.sendrecv_c64_overlap(
                    partner,
                    &stage.send_b[..next.len()],
                    &mut stage.recv_b[..next.len()],
                    &mut || {
                        combine_shard(prev_own, prev_rem, c_self, c_remote);
                        h2d_err = gpu.buffer_mut().copy_range_from_host(
                            ctx.device(),
                            dst_off,
                            complex_as_interleaved(prev_own),
                        );
                    },
                );
            }
            h2d_err?;
            std::mem::swap(&mut self.gpu_stage.send_a, &mut self.gpu_stage.send_b);
            std::mem::swap(&mut self.gpu_stage.recv_a, &mut self.gpu_stage.recv_b);
            prev = next;
        }

        combine_shard(
            &mut self.gpu_stage.send_a[..prev.len()],
            &self.gpu_stage.recv_a[..prev.len()],
            c_self,
            c_remote,
        );
        let gpu = self.inner.gpu_state_mut().expect("gpu_state");
        let ctx = gpu.context().clone();
        gpu.buffer_mut().copy_range_from_host(
            ctx.device(),
            prev.start * 2,
            complex_as_interleaved(&self.gpu_stage.send_a[..prev.len()]),
        )
    }

    /// Half-slice local/global SWAP on a GPU-resident shard.
    ///
    /// Conjugates by a local GPU `SWAP(local_pos, top)` when `local_pos < top` so
    /// the exchanged half-slice is always contiguous (`[0..half]` or `[half..len]`),
    /// avoiding strided host pack/unpack and enabling contiguous overlapped DMA.
    pub(super) fn gpu_half_slice_swap(
        &mut self,
        local_pos: usize,
        global_pos: usize,
    ) -> Result<()> {
        let local_qubits = self.local_qubits();
        let top = local_qubits - 1;
        if local_pos != top {
            self.inner.apply_gate_ref(&Gate::Swap, &[local_pos, top])?;
        }
        let partner = self.context.rank() ^ (1usize << self.global_bit(global_pos));
        let half = 1usize << (local_qubits - 1);
        let moving_start = if self.rank_bit_set(global_pos) {
            0
        } else {
            half
        };
        self.gpu_exchange_contiguous_replace(partner, moving_start, half)?;
        if local_pos != top {
            self.inner.apply_gate_ref(&Gate::Swap, &[local_pos, top])?;
        }
        Ok(())
    }

    /// Full-slice exchange for swapping two global qubits `a` and `b` on GPU shards.
    pub(super) fn gpu_swap_global_slices(&mut self, a: usize, b: usize) -> Result<()> {
        if self.rank_bit_set(a) == self.rank_bit_set(b) {
            return Ok(());
        }
        let partner =
            self.context.rank() ^ (1usize << self.global_bit(a)) ^ (1usize << self.global_bit(b));
        let total = 1usize << self.local_qubits();
        self.gpu_exchange_contiguous_replace(partner, 0, total)
    }

    /// Apply an instruction slice on a GPU-resident shard, batching consecutive
    /// local gates through `StatevectorBackend::apply_instructions` (which enables
    /// shared-memory GPU tile fusion whenever `local_qubits` qualifies) while
    /// flushing before any relabel, global exchange, or control flow.
    pub(super) fn apply_slice_gpu(&mut self, instructions: &[Instruction]) -> Result<()> {
        let mut local_batch: Vec<Instruction> = Vec::new();
        let local = self.local_qubits();
        for instruction in instructions {
            match instruction {
                Instruction::Barrier { .. } => {}
                Instruction::Gate { gate, targets } => {
                    if self.global_qubits == 0 {
                        local_batch.push(instruction.clone());
                        continue;
                    }
                    if matches!(gate, Gate::MultiPauliRot(_)) {
                        if !local_batch.is_empty() {
                            self.inner.apply_instructions(&local_batch)?;
                            local_batch.clear();
                        }
                        return Err(self.unsupported("Pauli rotation batch over a sharded state"));
                    }
                    if self.relabel {
                        self.touch_instruction(gate, targets);
                        if matches!(gate, Gate::Swap) {
                            self.swap_circuit_qubits(targets[0], targets[1]);
                            continue;
                        }
                        let req = required_local_qubits(gate, targets);
                        if req.iter().any(|&q| self.qubit_map[q] >= local) {
                            if !local_batch.is_empty() {
                                self.inner.apply_instructions(&local_batch)?;
                                local_batch.clear();
                            }
                            self.make_local(&req)?;
                        }
                    }
                    if matches!(gate, Gate::QftBlock { .. }) && !self.map_identity {
                        if !local_batch.is_empty() {
                            self.inner.apply_instructions(&local_batch)?;
                            local_batch.clear();
                        }
                        return Err(self.unsupported("QftBlock with a permuted qubit map"));
                    }
                    let (pgate, ptargets) = self.to_physical(gate, targets);
                    if self.instruction_qubits_local(&pgate, &ptargets) {
                        local_batch.push(Instruction::Gate {
                            gate: pgate.into_owned(),
                            targets: ptargets,
                        });
                    } else {
                        if !local_batch.is_empty() {
                            self.inner.apply_instructions(&local_batch)?;
                            local_batch.clear();
                        }
                        self.apply_global_translated(pgate.as_ref(), &ptargets)?;
                    }
                }
                _ => {
                    if !local_batch.is_empty() {
                        self.inner.apply_instructions(&local_batch)?;
                        local_batch.clear();
                    }
                    self.apply(instruction)?;
                }
            }
        }
        if !local_batch.is_empty() {
            self.inner.apply_instructions(&local_batch)?;
        }
        Ok(())
    }
}
