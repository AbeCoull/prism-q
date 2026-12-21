//! GPU SMEM-resident fp16 Relay-BP orchestration for [`BpOsdDecoder`].

use std::fmt;
use std::sync::{Arc, Mutex, PoisonError};

use crate::error::{PrismError, Result};
use crate::gpu::kernels::relay_bp::{
    GpuRelayBpGraph, RelayBpLaunch, f16_bits_to_f32, f32_to_f16_bits, launch_relay_bp_smem_fp16,
    smem_bytes_for_graph,
};
use crate::gpu::{GpuBuffer, GpuContext};
use crate::qec::decoder::ShotDecoder;
use crate::sim::compiled::{PackedShots, ShotLayout};

use super::scratch::BpOsdScratch;
use super::{BpMethod, BpOsdDecoder, Unexplained};

/// Minimum shot batch before launching GPU SMEM Relay-BP; smaller batches stay on CPU
/// to avoid launch and transfer overhead.
const GPU_BP_MIN_SHOTS: usize = 64;

/// Maximum shots decoded per GPU launch, bounding device scratch memory. Must stay a
/// multiple of 64 so `MeasMajor` chunks align on `u64` word boundaries.
const GPU_BP_CHUNK_SHOTS: usize = 65_536;

/// Upper bound on uploading the whole syndrome matrix in one host-to-device copy.
const MAX_SINGLE_SYN_UPLOAD_BYTES: usize = 256 << 20;

/// Cap on the per-chunk unconverged fp16 posterior staging buffer (64 MiB).
const MAX_UNCONV_POST_BYTES: usize = 64 << 20;

/// Clamp magnitude for fp16 prior LLR encoding, matching the kernel's `[-32, 32]` range.
const PRIOR_FP16_CLAMP: f32 = 32.0;

/// Attached GPU context and lazily initialized Tanner graph cache for [`BpOsdDecoder`].
pub(super) struct GpuBpContext {
    ctx: Arc<GpuContext>,
    cache: Mutex<Option<GpuRelayBpCache>>,
}

impl fmt::Debug for GpuBpContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GpuBpContext")
            .field("ctx", &self.ctx)
            .finish_non_exhaustive()
    }
}

impl GpuBpContext {
    pub(super) fn new(ctx: Arc<GpuContext>) -> Self {
        Self {
            ctx,
            cache: Mutex::new(None),
        }
    }

    pub(super) fn context(&self) -> &Arc<GpuContext> {
        &self.ctx
    }
}

struct GpuRelayBpCache {
    graph: GpuRelayBpGraph,
    syn_dev: GpuBuffer<u64>,
    out_obs_dev: GpuBuffer<u64>,
    unconv_count_dev: GpuBuffer<u32>,
    unconv_shots_dev: GpuBuffer<u32>,
    unconv_post_dev: GpuBuffer<u16>,
    host_syn_chunk: Vec<u64>,
    host_unconv_shots: Vec<u32>,
    host_unconv_post: Vec<u16>,
}

struct ColoredChecks {
    check_offsets: Vec<u32>,
    slot_column: Vec<u32>,
    color_offsets: Vec<u32>,
    check_to_orig: Vec<u32>,
    has_deg1: bool,
    block_threads: u32,
}

/// Greedy Welsh-Powell check coloring on the check-conflict graph `H * H^T`.
///
/// Checks sharing any variable column receive distinct colors, then checks and their CSR
/// edge lists are reordered contiguously by color so each color sweep executes in parallel
/// inside a CTA with zero data races on `post_h`.
fn color_checks_reordered(decoder: &BpOsdDecoder) -> ColoredChecks {
    let m = decoder.num_detectors;
    let nnz = decoder.slot_column.len();

    let mut order: Vec<(usize, usize)> = (0..m)
        .map(|c| {
            let deg = (decoder.check_offsets[c + 1] - decoder.check_offsets[c]) as usize;
            (deg, c)
        })
        .collect();
    order.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let mut color_of = vec![u32::MAX; m];
    let mut used_stamp = Vec::<u32>::new();
    let mut stamp = 0u32;
    let mut num_colors = 0usize;

    for &(_, c) in &order {
        stamp += 1;
        let begin = decoder.check_offsets[c] as usize;
        let end = decoder.check_offsets[c + 1] as usize;
        for slot in begin..end {
            let col = decoder.slot_column[slot] as usize;
            let c_begin = decoder.column_offsets[col] as usize;
            let c_end = decoder.column_offsets[col + 1] as usize;
            for &c_slot in &decoder.column_slots[c_begin..c_end] {
                let nbr = decoder.slot_check[c_slot as usize] as usize;
                let col_id = color_of[nbr];
                if col_id != u32::MAX {
                    let idx = col_id as usize;
                    if idx >= used_stamp.len() {
                        used_stamp.resize(idx + 1, 0);
                    }
                    used_stamp[idx] = stamp;
                }
            }
        }
        let mut chosen = 0usize;
        while chosen < used_stamp.len() && used_stamp[chosen] == stamp {
            chosen += 1;
        }
        color_of[c] = chosen as u32;
        if chosen + 1 > num_colors {
            num_colors = chosen + 1;
        }
    }

    let mut color_counts = vec![0u32; num_colors];
    for &col_id in &color_of {
        color_counts[col_id as usize] += 1;
    }
    let mut color_offsets = vec![0u32; num_colors + 1];
    let mut max_color_len = 0usize;
    for k in 0..num_colors {
        let count = color_counts[k] as usize;
        max_color_len = max_color_len.max(count);
        color_offsets[k + 1] = color_offsets[k] + color_counts[k];
    }

    let mut cursor = color_offsets[..num_colors].to_vec();
    let mut check_to_orig = vec![0u32; m];
    for (orig, &col_id) in color_of.iter().enumerate() {
        let pos = cursor[col_id as usize] as usize;
        cursor[col_id as usize] += 1;
        check_to_orig[pos] = orig as u32;
    }

    let mut check_offsets = Vec::with_capacity(m + 1);
    check_offsets.push(0u32);
    let mut slot_column = Vec::with_capacity(nnz);
    let mut has_deg1 = false;
    for &orig_u32 in &check_to_orig {
        let orig = orig_u32 as usize;
        let begin = decoder.check_offsets[orig] as usize;
        let end = decoder.check_offsets[orig + 1] as usize;
        if end - begin == 1 {
            has_deg1 = true;
        }
        slot_column.extend_from_slice(&decoder.slot_column[begin..end]);
        check_offsets.push(slot_column.len() as u32);
    }

    let block_threads = if max_color_len <= 32 {
        32
    } else if max_color_len <= 64 {
        64
    } else {
        128
    };

    ColoredChecks {
        check_offsets,
        slot_column,
        color_offsets,
        check_to_orig,
        has_deg1,
        block_threads,
    }
}

impl GpuRelayBpCache {
    fn new(ctx: &GpuContext, decoder: &BpOsdDecoder) -> Result<Self> {
        let device = ctx.device();
        let colored = color_checks_reordered(decoder);
        let prior_h_host: Vec<u16> = decoder
            .prior_f32
            .iter()
            .map(|&v| f32_to_f16_bits(v.clamp(-PRIOR_FP16_CLAMP, PRIOR_FP16_CLAMP)))
            .collect();

        let check_offsets = GpuBuffer::<u32>::from_host(device, &colored.check_offsets)?;
        let slot_column = if colored.slot_column.is_empty() {
            GpuBuffer::<u32>::alloc_zeros(device, 1)?
        } else {
            GpuBuffer::<u32>::from_host(device, &colored.slot_column)?
        };
        let color_offsets = GpuBuffer::<u32>::from_host(device, &colored.color_offsets)?;
        let check_to_orig = if colored.check_to_orig.is_empty() {
            GpuBuffer::<u32>::alloc_zeros(device, 1)?
        } else {
            GpuBuffer::<u32>::from_host(device, &colored.check_to_orig)?
        };
        let prior_h = GpuBuffer::<u16>::from_host(device, &prior_h_host)?;
        let col_obs = if decoder.column_obs.is_empty() {
            GpuBuffer::<u64>::alloc_zeros(device, 1)?
        } else {
            GpuBuffer::<u64>::from_host(device, &decoder.column_obs)?
        };

        let graph = GpuRelayBpGraph {
            check_offsets,
            slot_column,
            color_offsets,
            check_to_orig,
            prior_h,
            col_obs,
            num_checks: decoder.num_detectors,
            num_cols: decoder.num_columns,
            nnz: decoder.slot_column.len(),
            num_colors: colored.color_offsets.len().saturating_sub(1),
            obs_words: decoder.obs_words,
            has_deg1: colored.has_deg1,
            block_threads: colored.block_threads,
        };

        Ok(Self {
            graph,
            syn_dev: GpuBuffer::<u64>::alloc_zeros(device, 1)?,
            out_obs_dev: GpuBuffer::<u64>::alloc_zeros(device, 1)?,
            unconv_count_dev: GpuBuffer::<u32>::alloc_zeros(device, 1)?,
            unconv_shots_dev: GpuBuffer::<u32>::alloc_zeros(device, 1)?,
            unconv_post_dev: GpuBuffer::<u16>::alloc_zeros(device, 1)?,
            host_syn_chunk: Vec::new(),
            host_unconv_shots: Vec::new(),
            host_unconv_post: Vec::new(),
        })
    }

    fn ensure_chunk_buffers(
        &mut self,
        ctx: &GpuContext,
        chunk_shots: usize,
        obs_words: usize,
        post_cap: usize,
        num_cols: usize,
    ) -> Result<()> {
        let device = ctx.device();
        let out_words = (chunk_shots * obs_words).max(1);
        if self.out_obs_dev.len() < out_words {
            self.out_obs_dev = GpuBuffer::<u64>::alloc_zeros(device, out_words)?;
        }
        if self.unconv_shots_dev.len() < chunk_shots.max(1) {
            self.unconv_shots_dev = GpuBuffer::<u32>::alloc_zeros(device, chunk_shots.max(1))?;
        }
        let post_elems = (post_cap * num_cols).max(1);
        if self.unconv_post_dev.len() < post_elems {
            self.unconv_post_dev = GpuBuffer::<u16>::alloc_zeros(device, post_elems)?;
        }
        Ok(())
    }

    fn ensure_syn_capacity(&mut self, ctx: &GpuContext, words: usize) -> Result<()> {
        let needed = words.max(1);
        if self.syn_dev.len() < needed {
            self.syn_dev = GpuBuffer::<u64>::alloc_zeros(ctx.device(), needed)?;
        }
        Ok(())
    }
}

impl BpOsdDecoder {
    /// Dynamic shared memory in bytes required by the GPU SMEM Relay-BP path for this
    /// decoder.
    pub(crate) fn gpu_relay_bp_smem_bytes(&self) -> usize {
        smem_bytes_for_graph(
            self.num_detectors,
            self.num_columns,
            self.slot_column.len(),
            self.relay_legs > 0,
        )
    }

    /// True when the GPU SMEM fp16 Relay-BP path is eligible for `num_shots` under this
    /// decoder's configuration and device dynamic SMEM limit (capped at 96 KiB).
    pub(crate) fn can_use_gpu_relay_bp(&self, num_shots: usize) -> bool {
        let Some(gpu) = &self.gpu else {
            return false;
        };
        if self.herald.is_some()
            || !matches!(self.options.bp_method, BpMethod::MinSum { .. })
            || self.options.max_iterations == 0
            || self.num_detectors == 0
            || self.num_columns == 0
            || num_shots < GPU_BP_MIN_SHOTS
        {
            return false;
        }
        let max_smem = gpu.context().device().max_relay_bp_smem_bytes();
        max_smem > 0 && self.gpu_relay_bp_smem_bytes() <= max_smem
    }

    /// Attempt GPU SMEM fp16 Relay-BP decoding on `detectors`, reading either `MeasMajor`
    /// or `ShotMajor` packed words directly without a host layout transpose. Returns
    /// `Ok(None)` when the batch falls outside the GPU SMEM cap or eligibility rules so
    /// the caller falls back cleanly to CPU AVX2 Relay-BP.
    pub(super) fn try_decode_packed_gpu(
        &self,
        detectors: &PackedShots,
    ) -> Result<Option<PackedShots>> {
        if detectors.num_measurements() != self.num_detectors {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "detector shots carry {} measurements, the model has {} detectors",
                    detectors.num_measurements(),
                    self.num_detectors
                ),
            });
        }
        let num_shots = detectors.num_shots();
        if !self.can_use_gpu_relay_bp(num_shots) {
            return Ok(None);
        }
        let BpMethod::MinSum { scaling } = self.options.bp_method else {
            return Ok(None);
        };
        let gpu = self.gpu.as_ref().expect("checked in can_use_gpu_relay_bp");
        let ctx = gpu.context();
        let device = ctx.device();
        let smem_bytes = self.gpu_relay_bp_smem_bytes();
        let is_meas_major = detectors.layout() == ShotLayout::MeasMajor;
        let raw = detectors.raw_data();
        let upload_whole =
            raw.len().saturating_mul(std::mem::size_of::<u64>()) <= MAX_SINGLE_SYN_UPLOAD_BYTES;

        let out_words = self.obs_words;
        let mut out = vec![0u64; num_shots * out_words];

        let mut cache_guard = gpu.cache.lock().unwrap_or_else(PoisonError::into_inner);
        if cache_guard.is_none() {
            *cache_guard = Some(GpuRelayBpCache::new(ctx, self)?);
        }
        let cache = cache_guard.as_mut().expect("cache initialized");

        if upload_whole && !raw.is_empty() {
            cache.ensure_syn_capacity(ctx, raw.len())?;
            cache.syn_dev.copy_prefix_from_host(device, raw)?;
        }

        let mut chunk_start = 0usize;
        while chunk_start < num_shots {
            let chunk_shots = (num_shots - chunk_start).min(GPU_BP_CHUNK_SHOTS);
            let post_cap =
                chunk_shots.min((MAX_UNCONV_POST_BYTES / (2 * self.num_columns).max(1)).max(1));
            cache.ensure_chunk_buffers(ctx, chunk_shots, out_words, post_cap, self.num_columns)?;
            cache.unconv_count_dev.zero_prefix(device, 1)?;

            let (syn_stride_words, shot_offset) = if upload_whole {
                let stride = if is_meas_major {
                    detectors.s_words()
                } else {
                    detectors.m_words()
                };
                (stride, chunk_start)
            } else if is_meas_major {
                let chunk_s_words = chunk_shots.div_ceil(64);
                let word_start = chunk_start / 64;
                let total_s_words = detectors.s_words();
                cache.host_syn_chunk.clear();
                cache
                    .host_syn_chunk
                    .reserve(self.num_detectors * chunk_s_words);
                for d in 0..self.num_detectors {
                    let row_base = d * total_s_words + word_start;
                    cache
                        .host_syn_chunk
                        .extend_from_slice(&raw[row_base..row_base + chunk_s_words]);
                }
                cache.ensure_syn_capacity(ctx, cache.host_syn_chunk.len())?;
                cache
                    .syn_dev
                    .copy_prefix_from_host(device, &cache.host_syn_chunk)?;
                (chunk_s_words, 0)
            } else {
                let m_words = detectors.m_words();
                let slice = &raw[chunk_start * m_words..(chunk_start + chunk_shots) * m_words];
                cache.ensure_syn_capacity(ctx, slice.len())?;
                cache.syn_dev.copy_prefix_from_host(device, slice)?;
                (m_words, 0)
            };

            launch_relay_bp_smem_fp16(
                ctx,
                RelayBpLaunch {
                    graph: &cache.graph,
                    syn_words: &cache.syn_dev,
                    is_meas_major,
                    syn_stride_words,
                    shot_offset,
                    chunk_shots,
                    max_iters: self.options.max_iterations,
                    relay_legs: self.relay_legs,
                    scaling: scaling as f32,
                    nonnegative_priors: self.nonnegative_priors,
                    smem_bytes,
                    post_cap,
                    out_obs: &mut cache.out_obs_dev,
                    unconv_count: &mut cache.unconv_count_dev,
                    unconv_shots: &mut cache.unconv_shots_dev,
                    unconv_post_h: &mut cache.unconv_post_dev,
                },
            )?;

            if out_words > 0 {
                let dst =
                    &mut out[chunk_start * out_words..(chunk_start + chunk_shots) * out_words];
                cache.out_obs_dev.copy_prefix_to_host(device, dst)?;
            }
            let mut count_host = [0u32; 1];
            cache
                .unconv_count_dev
                .copy_prefix_to_host(device, &mut count_host)?;
            let unconv_count = count_host[0] as usize;
            if unconv_count > 0 {
                cache.host_unconv_shots.resize(unconv_count, 0);
                cache
                    .unconv_shots_dev
                    .copy_prefix_to_host(device, &mut cache.host_unconv_shots[..unconv_count])?;
                let stored = unconv_count.min(post_cap);
                let post_len = stored * self.num_columns;
                cache.host_unconv_post.resize(post_len, 0);
                if post_len > 0 {
                    cache
                        .unconv_post_dev
                        .copy_prefix_to_host(device, &mut cache.host_unconv_post[..post_len])?;
                }
                self.finish_unconverged_chunk(
                    detectors,
                    chunk_start,
                    &cache.host_unconv_shots[..unconv_count],
                    &cache.host_unconv_post[..post_len],
                    stored,
                    &mut out,
                )?;
            }

            chunk_start += chunk_shots;
        }

        Ok(Some(PackedShots::from_shot_major(
            out,
            num_shots,
            self.num_observables,
        )))
    }

    /// Decode a device-resident `MeasMajor` syndrome buffer produced by `bts.cu` without
    /// uploading syndromes from the host. Falls back to reading back only if residual
    /// unconverged shots require CPU LSD/OSD or if the decoder exceeds the 96 KiB SMEM cap.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn decode_device_meas_major(
        &self,
        syn_dev: &GpuBuffer<u64>,
        num_shots: usize,
        s_words: usize,
    ) -> Result<PackedShots> {
        if !self.can_use_gpu_relay_bp(num_shots) {
            let mut host = vec![0u64; self.num_detectors * s_words];
            if !host.is_empty() {
                let ctx = self
                    .gpu
                    .as_ref()
                    .expect("device buffer requires gpu context")
                    .context();
                syn_dev.copy_prefix_to_host(ctx.device(), &mut host)?;
            }
            let packed = PackedShots::try_from_meas_major(host, num_shots, self.num_detectors)?;
            return self.decode_packed(&packed);
        }
        let BpMethod::MinSum { scaling } = self.options.bp_method else {
            unreachable!("validated in can_use_gpu_relay_bp");
        };
        let gpu = self.gpu.as_ref().expect("checked in can_use_gpu_relay_bp");
        let ctx = gpu.context();
        let device = ctx.device();
        let smem_bytes = self.gpu_relay_bp_smem_bytes();
        let out_words = self.obs_words;
        let mut out = vec![0u64; num_shots * out_words];
        let mut host_detectors: Option<PackedShots> = None;

        let mut cache_guard = gpu.cache.lock().unwrap_or_else(PoisonError::into_inner);
        if cache_guard.is_none() {
            *cache_guard = Some(GpuRelayBpCache::new(ctx, self)?);
        }
        let cache = cache_guard.as_mut().expect("cache initialized");

        let mut chunk_start = 0usize;
        while chunk_start < num_shots {
            let chunk_shots = (num_shots - chunk_start).min(GPU_BP_CHUNK_SHOTS);
            let post_cap =
                chunk_shots.min((MAX_UNCONV_POST_BYTES / (2 * self.num_columns).max(1)).max(1));
            cache.ensure_chunk_buffers(ctx, chunk_shots, out_words, post_cap, self.num_columns)?;
            cache.unconv_count_dev.zero_prefix(device, 1)?;

            launch_relay_bp_smem_fp16(
                ctx,
                RelayBpLaunch {
                    graph: &cache.graph,
                    syn_words: syn_dev,
                    is_meas_major: true,
                    syn_stride_words: s_words,
                    shot_offset: chunk_start,
                    chunk_shots,
                    max_iters: self.options.max_iterations,
                    relay_legs: self.relay_legs,
                    scaling: scaling as f32,
                    nonnegative_priors: self.nonnegative_priors,
                    smem_bytes,
                    post_cap,
                    out_obs: &mut cache.out_obs_dev,
                    unconv_count: &mut cache.unconv_count_dev,
                    unconv_shots: &mut cache.unconv_shots_dev,
                    unconv_post_h: &mut cache.unconv_post_dev,
                },
            )?;

            if out_words > 0 {
                let dst =
                    &mut out[chunk_start * out_words..(chunk_start + chunk_shots) * out_words];
                cache.out_obs_dev.copy_prefix_to_host(device, dst)?;
            }
            let mut count_host = [0u32; 1];
            cache
                .unconv_count_dev
                .copy_prefix_to_host(device, &mut count_host)?;
            let unconv_count = count_host[0] as usize;
            if unconv_count > 0 {
                if host_detectors.is_none() {
                    let mut host = vec![0u64; self.num_detectors * s_words];
                    if !host.is_empty() {
                        syn_dev.copy_prefix_to_host(device, &mut host)?;
                    }
                    host_detectors = Some(PackedShots::try_from_meas_major(
                        host,
                        num_shots,
                        self.num_detectors,
                    )?);
                }
                cache.host_unconv_shots.resize(unconv_count, 0);
                cache
                    .unconv_shots_dev
                    .copy_prefix_to_host(device, &mut cache.host_unconv_shots[..unconv_count])?;
                let stored = unconv_count.min(post_cap);
                let post_len = stored * self.num_columns;
                cache.host_unconv_post.resize(post_len, 0);
                if post_len > 0 {
                    cache
                        .unconv_post_dev
                        .copy_prefix_to_host(device, &mut cache.host_unconv_post[..post_len])?;
                }
                self.finish_unconverged_chunk(
                    host_detectors.as_ref().expect("populated above"),
                    chunk_start,
                    &cache.host_unconv_shots[..unconv_count],
                    &cache.host_unconv_post[..post_len],
                    stored,
                    &mut out,
                )?;
            }
            chunk_start += chunk_shots;
        }

        Ok(PackedShots::from_shot_major(
            out,
            num_shots,
            self.num_observables,
        ))
    }

    fn finish_unconverged_shot(
        &self,
        detectors: &PackedShots,
        global_shot: usize,
        post_h: Option<&[u16]>,
        out_row: &mut [u64],
        s: &mut BpOsdScratch,
    ) -> std::result::Result<(), Unexplained> {
        let mut any = false;
        for (d, bit) in s.syndrome.iter_mut().enumerate() {
            let b = u8::from(detectors.get_bit(global_shot, d));
            *bit = b;
            any |= b != 0;
        }
        s.solution.fill(0);
        out_row.fill(0);
        if let Some(h_slice) = post_h {
            for (dst, &h) in s.posterior.iter_mut().zip(h_slice.iter()) {
                *dst = f64::from(f16_bits_to_f32(h));
            }
            self.finish_after_bp(&self.prior, false, any, self.nonnegative_priors, out_row, s)?;
        } else {
            let converged = self.belief_propagation(&self.prior, &self.prior_f32, s);
            self.finish_after_bp(
                &self.prior,
                converged,
                any,
                self.nonnegative_priors,
                out_row,
                s,
            )?;
        }
        Ok(())
    }

    fn finish_unconverged_chunk(
        &self,
        detectors: &PackedShots,
        chunk_start: usize,
        unconv_shots: &[u32],
        unconv_post: &[u16],
        stored: usize,
        out: &mut [u64],
    ) -> Result<()> {
        let out_words = self.obs_words;
        let num_cols = self.num_columns;

        #[cfg(feature = "parallel")]
        if unconv_shots.len() >= 16 && rayon::current_num_threads() > 1 {
            use rayon::prelude::*;
            type ResidualResult = std::result::Result<(usize, Vec<u64>), (usize, Unexplained)>;
            let results: Vec<ResidualResult> = unconv_shots
                .par_iter()
                .enumerate()
                .map_init(
                    || self.scratch(),
                    |scratch, (slot, &local_u32)| {
                        let global_shot = chunk_start + local_u32 as usize;
                        let post_h = (slot < stored)
                            .then(|| &unconv_post[slot * num_cols..(slot + 1) * num_cols]);
                        let mut row = vec![0u64; out_words];
                        match self.finish_unconverged_shot(
                            detectors,
                            global_shot,
                            post_h,
                            &mut row,
                            scratch,
                        ) {
                            Ok(()) => Ok((global_shot, row)),
                            Err(failure) => Err((global_shot, failure)),
                        }
                    },
                )
                .collect();

            let mut first_err: Option<(usize, Unexplained)> = None;
            for item in results {
                match item {
                    Ok((global_shot, row)) => {
                        if out_words > 0 {
                            out[global_shot * out_words..(global_shot + 1) * out_words]
                                .copy_from_slice(&row);
                        }
                    }
                    Err((shot, failure)) => match first_err {
                        Some((best, _)) if best <= shot => {}
                        _ => first_err = Some((shot, failure)),
                    },
                }
            }
            if let Some((shot, failure)) = first_err {
                return Err(Self::failure_error(failure, shot));
            }
            return Ok(());
        }

        let mut scratch = self.scratch();
        let mut first_err: Option<(usize, Unexplained)> = None;
        for (slot, &local_u32) in unconv_shots.iter().enumerate() {
            let global_shot = chunk_start + local_u32 as usize;
            let post_h =
                (slot < stored).then(|| &unconv_post[slot * num_cols..(slot + 1) * num_cols]);
            let shot_out = if out_words > 0 {
                &mut out[global_shot * out_words..(global_shot + 1) * out_words]
            } else {
                &mut []
            };
            if let Err(failure) =
                self.finish_unconverged_shot(detectors, global_shot, post_h, shot_out, &mut scratch)
            {
                match first_err {
                    Some((best, _)) if best <= global_shot => {}
                    _ => first_err = Some((global_shot, failure)),
                }
            }
        }
        if let Some((shot, failure)) = first_err {
            return Err(Self::failure_error(failure, shot));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::color_checks_reordered;
    use crate::qec::{BpOsdDecoder, DetectorErrorModel};

    #[test]
    fn check_coloring_is_conflict_free_and_preserves_edges() {
        let text = "\
            error(0.02) D0 D1 D2 L0\n\
            error(0.02) D1 D3 D4\n\
            error(0.02) D2 D4 D5\n\
            error(0.02) D0 D5 L1\n\
            error(0.02) D3\n\
            error(0.02) D6\n";
        let dem = DetectorErrorModel::from_text(text).unwrap();
        let dec = BpOsdDecoder::from_model(&dem).unwrap();
        let colored = color_checks_reordered(&dec);
        assert!(colored.has_deg1);
        assert_eq!(colored.check_to_orig.len(), dec.num_detectors);
        assert_eq!(colored.slot_column.len(), dec.slot_column.len());

        // No two checks in the same color share a column.
        for k in 0..colored.color_offsets.len() - 1 {
            let c0 = colored.color_offsets[k] as usize;
            let c1 = colored.color_offsets[k + 1] as usize;
            let mut seen = vec![false; dec.num_columns];
            for c in c0..c1 {
                let s0 = colored.check_offsets[c] as usize;
                let s1 = colored.check_offsets[c + 1] as usize;
                for &col in &colored.slot_column[s0..s1] {
                    assert!(
                        !seen[col as usize],
                        "color {k} has two checks sharing column {col}"
                    );
                    seen[col as usize] = true;
                }
            }
        }
    }

    mod gpu_scaffold {
        use crate::gpu::{GpuBuffer, GpuContext};
        use crate::qec::{BpOsdDecoder, DetectorErrorModel};
        use crate::sim::compiled::PackedShots;

        #[test]
        fn stub_gpu_falls_back_to_cpu_cleanly() {
            let ctx = GpuContext::stub_for_tests();
            let dem = DetectorErrorModel::from_text(
                "error(0.02) D0 D1 L0\nerror(0.02) D1 D2\nerror(0.02) D2 L0\n",
            )
            .unwrap();
            let cpu = BpOsdDecoder::from_model(&dem).unwrap();
            let gpu = cpu.clone().with_gpu(ctx);
            assert!(!gpu.can_use_gpu_relay_bp(128));
            let shots = 128;
            let mut data = vec![0u64; shots];
            data[3] = 0b11;
            data[19] = 0b110;
            let packed = PackedShots::from_shot_major(data, shots, 3);
            assert_eq!(
                gpu.decode_packed(&packed).unwrap().raw_data(),
                cpu.decode_packed(&packed).unwrap().raw_data()
            );
        }

        #[test]
        fn device_meas_major_matches_packed() {
            let ctx = match GpuContext::new(0) {
                Ok(ctx) => ctx,
                Err(e) => {
                    if std::env::var("PRISM_ALLOW_NO_GPU").is_ok() {
                        return;
                    }
                    panic!("PRISM_ALLOW_NO_GPU unset and GpuContext::new(0) failed: {e}");
                }
            };
            let dem = DetectorErrorModel::from_text(
                "error(0.02) D0 D1 L0\n\
                 error(0.02) D1 D2\n\
                 error(0.02) D2 D3 L0\n\
                 error(0.02) D3\n",
            )
            .unwrap();
            let dec = BpOsdDecoder::from_model(&dem)
                .unwrap()
                .with_localized_statistics(true)
                .with_relay_legs(4)
                .with_gpu(ctx.clone());
            let num_shots = 256usize;
            let s_words = num_shots.div_ceil(64);
            let mut mm = vec![0u64; 4 * s_words];
            mm[0] = 0x5555_0000_0000_0003;
            mm[s_words] = 0x5555_0000_0000_0003;
            mm[2 * s_words + 1] = 0x00FF;
            mm[3 * s_words + 1] = 0x00FF;
            let packed = PackedShots::from_meas_major(mm.clone(), num_shots, 4);
            let syn_dev = GpuBuffer::<u64>::from_host(ctx.device(), &mm).unwrap();
            let from_dev = dec
                .decode_device_meas_major(&syn_dev, num_shots, s_words)
                .unwrap();
            let from_packed = dec.decode_packed(&packed).unwrap();
            assert_eq!(from_dev.raw_data(), from_packed.raw_data());
        }
    }
}
