//! Shot sampling and detector sampling implementations for [`CompiledSampler`] and [`CompiledDetectorSampler`].

use std::sync::OnceLock;

#[cfg(feature = "parallel")]
use crate::backend::SendMutPtr;
#[cfg(feature = "gpu")]
use crate::error::PrismError;
use crate::error::Result;
#[cfg(feature = "gpu")]
use crate::gpu::kernels::bts::GpuBtsCache;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::accumulator::{
    HistogramAccumulator, ShotAccumulator, default_chunk_size, for_each_chunk,
    marginals_from_chunks,
};
use super::bts::{self, BTS_BATCH_SHOTS, bts_batched, bts_single_pass, sample_bts_meas_major};
#[cfg(feature = "gpu")]
use super::device::DevicePackedShots;
#[cfg(feature = "parallel")]
use super::flip_lut::MIN_KEYS_FOR_PAR_MULTINOMIAL;
use super::flip_lut::{
    FlipGroups, LUT_GROUP_SIZE, LUT_MIN_RANK, MAX_LUT_ALLOC_BYTES, MAX_RANK_FOR_GRAY_CODE,
    MAX_RANK_FOR_MULTINOMIAL, MAX_RANK_FOR_RANK_SPACE, MIN_SHOTS_FOR_FLIP_LUT,
    MIN_SHOTS_PER_OUTCOME, MIN_SHOTS_PER_OUTCOME_MULTINOMIAL, draw_flip_groups, fill_group_bytes,
    for_each_multinomial_count, gray_code_exact_counts, outcome_for_key, shots_mostly_distinct,
    xor_tiles,
};
use super::packed::{PackedShots, ShotLayout};
use super::parity::{ParityBlock, ParityBlocks, ParityStats, SparseParity};
use super::pauli::get_bit;
use super::rng::Xoshiro256PlusPlus;
use super::{CompiledDetectorSampler, CompiledSampler, DetectorSampleBatch, xor_words};

pub(super) fn pack_bools(bools: &[bool]) -> Vec<u64> {
    let n_words = bools.len().div_ceil(64);
    let mut packed = vec![0u64; n_words];
    for (i, &b) in bools.iter().enumerate() {
        if b {
            packed[i / 64] |= 1u64 << (i % 64);
        }
    }
    packed
}

#[cfg(feature = "parallel")]
impl SendMutPtr<u64> {
    #[inline(always)]
    unsafe fn copy_from_slice(self, dst_offset: usize, src: &[u64]) {
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe { self.write_slice(dst_offset, src.as_ptr(), src.len()) }
    }

    #[inline(always)]
    pub(super) unsafe fn write_slice(self, offset: usize, src: *const u64, len: usize) {
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe {
            std::ptr::copy_nonoverlapping(src, self.0.add(offset), len);
        }
    }

    /// XOR `bits` into the word at `offset`.
    ///
    /// # Safety
    ///
    /// `offset` must be in bounds, and no other thread may access that word concurrently.
    #[inline(always)]
    pub(crate) unsafe fn xor_word(self, offset: usize, bits: u64) {
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe {
            *self.0.add(offset) ^= bits;
        }
    }

    /// Write `value` to the word at `offset` without reading it.
    ///
    /// # Safety
    ///
    /// `offset` must be in bounds, and no other thread may access that word concurrently.
    #[inline(always)]
    pub(crate) unsafe fn write_word(self, offset: usize, value: u64) {
        // SAFETY: same contract as the enclosing unsafe fn.
        unsafe {
            self.0.add(offset).write(value);
        }
    }
}

#[inline(always)]
pub(super) fn scatter_meas_major_rows(
    dst: &mut [u64],
    dst_s_words: usize,
    src: &[u64],
    src_s_words: usize,
    meas_indices: &[usize],
) {
    debug_assert_eq!(src.len(), meas_indices.len() * src_s_words);
    for (local_m, &global_m) in meas_indices.iter().enumerate() {
        let src_row = &src[local_m * src_s_words..(local_m + 1) * src_s_words];
        let dst_offset = global_m * dst_s_words;
        dst[dst_offset..dst_offset + src_s_words].copy_from_slice(src_row);
    }
}

/// Draw `num_shots` measurement-major shots of `block` from a stream seeded by `seed`.
#[inline]
pub(super) fn sample_block(block: &ParityBlock, seed: u64, num_shots: usize) -> Vec<u64> {
    let mut block_chacha = ChaCha8Rng::seed_from_u64(seed);
    let mut block_rng = Xoshiro256PlusPlus::from_chacha(&mut block_chacha);
    sample_bts_meas_major(
        &block.sparse,
        num_shots,
        &block.ref_bits_packed,
        &mut block_rng,
        block.block_rank,
    )
}

#[inline(always)]
pub(super) fn project_local_flip_row(
    local_row: &[u64],
    mapping: &[usize],
    m_words: usize,
) -> Vec<u64> {
    let mut global_row = vec![0u64; m_words];
    for (local_word, &word) in local_row.iter().enumerate() {
        let mut bits = word;
        while bits != 0 {
            let bit = bits.trailing_zeros() as usize;
            let local_m = local_word * 64 + bit;
            debug_assert!(local_m < mapping.len());
            let global_m = mapping[local_m];
            global_row[global_m / 64] |= 1u64 << (global_m % 64);
            bits &= bits - 1;
        }
    }
    global_row
}

pub(super) fn build_sparse_from_filtered_blocks(
    block_samplers: &[CompiledSampler],
    meas_map: &[(usize, usize)],
    rank_offsets: &[usize],
    num_global_measurements: usize,
) -> SparseParity {
    let mut row_offsets = Vec::with_capacity(num_global_measurements + 1);
    let mut col_indices = Vec::new();

    for &(block_idx, local_meas) in meas_map {
        row_offsets.push(col_indices.len() as u32);
        let sparse = block_samplers[block_idx]
            .sparse
            .as_ref()
            .expect("filtered block samplers must retain sparse parity");
        let rank_offset = rank_offsets[block_idx] as u32;
        for &col in sparse.row_cols(local_meas) {
            col_indices.push(rank_offset + col);
        }
    }
    row_offsets.push(col_indices.len() as u32);

    let non_det_rows: Vec<u32> = (0..num_global_measurements as u32)
        .filter(|&m| row_offsets[m as usize + 1] != row_offsets[m as usize])
        .collect();

    SparseParity {
        col_indices,
        row_offsets,
        num_rows: num_global_measurements,
        non_det_rows,
    }
}

pub(super) fn build_filtered_parity_blocks(
    block_samplers: Vec<CompiledSampler>,
    local_to_global: Vec<Vec<usize>>,
) -> Option<ParityBlocks> {
    let mut blocks = Vec::new();

    for (sampler, mapping) in block_samplers.into_iter().zip(local_to_global) {
        if mapping.is_empty() {
            continue;
        }

        if let Some(parity_blocks) = sampler.parity_blocks {
            for mut block in parity_blocks.blocks {
                for local_m in &mut block.meas_indices {
                    *local_m = mapping[*local_m];
                }
                blocks.push(block);
            }
            continue;
        }

        let sparse = sampler
            .sparse
            .expect("filtered block samplers must retain sparse parity");
        blocks.push(ParityBlock {
            meas_indices: mapping,
            sparse,
            block_rank: sampler.rank,
            ref_bits_packed: sampler.ref_bits_packed,
        });
    }

    ParityBlocks::from_blocks_if_useful(blocks)
}

impl CompiledSampler {
    pub(super) fn from_parts(
        flip_rows: Vec<Vec<u64>>,
        ref_bits_packed: Vec<u64>,
        rank: usize,
        num_measurements: usize,
        sparse: Option<SparseParity>,
        parity_blocks: Option<ParityBlocks>,
        seed: u64,
    ) -> Self {
        Self {
            flip_rows,
            ref_bits_packed,
            rank,
            num_measurements,
            rng: ChaCha8Rng::seed_from_u64(seed),
            lut: OnceLock::new(),
            shot_major_shots: 0,
            sparse,
            parity_blocks,
            #[cfg(feature = "gpu")]
            gpu_context: None,
            #[cfg(feature = "gpu")]
            gpu_bts_cache: None,
        }
    }

    pub(super) fn empty(seed: u64) -> Self {
        Self::from_parts(Vec::new(), Vec::new(), 0, 0, None, None, seed)
    }

    /// Number of independent random bits in the compiled parity system.
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Opt in to GPU-accelerated BTS sampling. The sampler routes
    /// `sample_bulk_packed` through the GPU path when the circuit compiled
    /// to a flat sparse parity (no parity blocks) and the shot count
    /// crosses the GPU BTS threshold.
    #[cfg(feature = "gpu")]
    pub fn with_gpu(mut self, context: std::sync::Arc<crate::gpu::GpuContext>) -> Self {
        self.gpu_context = Some(context);
        self.gpu_bts_cache = None;
        self
    }

    #[cfg(feature = "gpu")]
    fn can_use_gpu_bts(&self) -> bool {
        self.gpu_context.is_some()
            && self.sparse.is_some()
            && self.rank > 0
            && self.parity_blocks.is_none()
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn should_use_gpu_bts(&self, num_shots: usize) -> bool {
        let Some(sparse) = &self.sparse else {
            return false;
        };
        if !self.can_use_gpu_bts()
            || num_shots < crate::gpu::bts_min_shots()
            || self.rank < crate::gpu::bts_min_rank()
        {
            return false;
        }

        let stats = sparse.stats();
        let min_total_weight = sparse
            .num_rows
            .saturating_mul(crate::gpu::bts_min_weight_factor());
        stats.total_weight >= min_total_weight
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn has_gpu_context(&self) -> bool {
        self.gpu_context.is_some()
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn gpu_context(&self) -> Option<std::sync::Arc<crate::gpu::GpuContext>> {
        self.gpu_context.clone()
    }

    #[cfg(feature = "gpu")]
    fn should_try_gpu_counts(&self, total_shots: usize) -> bool {
        if !self.should_use_gpu_bts(total_shots) || self.rank <= MAX_RANK_FOR_RANK_SPACE {
            return false;
        }

        let m_words = self.num_measurements.div_ceil(64);
        if m_words == 0 || m_words > crate::gpu::kernels::bts::GPU_COUNTS_MAX_WORDS {
            return false;
        }

        let entropy_guard = total_shots.ilog2() as usize + 8;
        self.rank <= entropy_guard
    }

    #[cfg(feature = "gpu")]
    fn ensure_gpu_bts_cache(&mut self) -> Result<&mut GpuBtsCache> {
        if self.gpu_bts_cache.is_none() {
            let ctx = self
                .gpu_context
                .as_ref()
                .expect("gpu BTS cache requested without gpu_context")
                .clone();
            let sparse = self
                .sparse
                .as_ref()
                .expect("gpu BTS cache requested without sparse parity");
            self.gpu_bts_cache = Some(GpuBtsCache::new(&ctx, sparse, &self.ref_bits_packed)?);
        }
        Ok(self
            .gpu_bts_cache
            .as_mut()
            .expect("gpu BTS cache initialized above"))
    }

    pub fn num_measurements(&self) -> usize {
        self.num_measurements
    }

    pub fn parity_stats(&self) -> Option<ParityStats> {
        self.sparse.as_ref().map(|s| s.stats())
    }

    pub fn sample(&mut self) -> Vec<bool> {
        let num_meas_words = self.num_measurements.div_ceil(64);
        let mut accum = vec![0u64; num_meas_words];
        self.sample_into(&mut accum);
        self.unpack_result(&accum)
    }

    pub(crate) fn sample_bulk_words_shot_major(&mut self, num_shots: usize) -> (Vec<u64>, usize) {
        let m_words = self.num_measurements.div_ceil(64);
        let mut accum = vec![0u64; num_shots * m_words];
        let mut rand_buf = Vec::new();
        self.sample_bulk_words_shot_major_reuse(&mut accum, &mut rand_buf, num_shots);
        (accum, m_words)
    }

    pub(crate) fn sample_bulk_words_shot_major_reuse(
        &mut self,
        accum: &mut Vec<u64>,
        rand_buf: &mut Vec<u8>,
        num_shots: usize,
    ) -> usize {
        let m_words = self.num_measurements.div_ceil(64);
        let needed = num_shots * m_words;
        accum.resize(needed, 0);
        accum[..needed].fill(0);
        if num_shots == 0 || self.num_measurements == 0 || self.rank == 0 {
            return m_words;
        }

        if self.rank >= LUT_MIN_RANK {
            self.shot_major_shots = self.shot_major_shots.saturating_add(num_shots);
            let build_table = self.shot_major_shots >= MIN_SHOTS_FOR_FLIP_LUT;
            let lut = if build_table {
                FlipGroups::new(&self.lut, &self.flip_rows, m_words)
            } else {
                FlipGroups::existing(&self.lut, &self.flip_rows)
            };
            rand_buf.resize(num_shots * lut.total_groups(), 0);
            fill_group_bytes(rand_buf, num_shots, &lut, || self.rng.next_u64());
            let rand_buf: &[u8] = rand_buf;

            let max_batch = if m_words > 0 {
                (256 * 1024 / (m_words * 8)).max(64)
            } else {
                num_shots
            };

            #[cfg(feature = "parallel")]
            const PAR_SHOT_THRESHOLD: usize = 256;

            #[cfg(feature = "parallel")]
            if num_shots >= PAR_SHOT_THRESHOLD {
                use rayon::prelude::*;
                let shots_per_chunk =
                    (num_shots.div_ceil(rayon::current_num_threads())).max(max_batch);
                let chunk_m = shots_per_chunk * m_words;
                accum
                    .par_chunks_mut(chunk_m)
                    .enumerate()
                    .for_each(|(ci, chunk)| {
                        xor_tiles(
                            chunk,
                            ci * shots_per_chunk,
                            rand_buf,
                            &lut,
                            m_words,
                            max_batch,
                        );
                    });
                return m_words;
            }
            xor_tiles(accum, 0, rand_buf, &lut, m_words, max_batch);
            m_words
        } else {
            for s in 0..num_shots {
                let shot_base = s * m_words;
                self.xor_random_rows(&mut accum[shot_base..shot_base + m_words]);
            }
            m_words
        }
    }

    /// XOR into `accum` each flip row whose random bit is set, one `next_u32` per row.
    #[inline(always)]
    fn xor_random_rows(&mut self, accum: &mut [u64]) {
        for j in 0..self.rank {
            let bit = self.rng.next_u32() & 1;
            if bit != 0 {
                let row = &self.flip_rows[j];
                xor_words(accum, row);
            }
        }
    }

    pub(super) fn should_use_bts(&self, num_shots: usize) -> bool {
        if let Some(sparse) = &self.sparse {
            if self.rank == 0 {
                return false;
            }
            let m_words = self.num_measurements.div_ceil(64) as u64;
            let lut_groups = (self.rank.div_ceil(LUT_GROUP_SIZE)) as u64;

            let lut_alloc_bytes = num_shots as u64 * (lut_groups + m_words * 8);
            if lut_alloc_bytes > MAX_LUT_ALLOC_BYTES {
                return true;
            }

            let s_words = num_shots.div_ceil(64);
            let stats = sparse.stats();
            let bts_work = stats.total_weight as u64 * s_words as u64;
            let lut_work = num_shots as u64 * lut_groups * m_words;
            bts_work < lut_work
        } else {
            false
        }
    }

    pub(crate) fn ref_bits_packed(&self) -> &[u64] {
        &self.ref_bits_packed
    }

    /// Packed measurement flips, one row per random bit; every sample is the reference
    /// bits XOR a subset of these rows.
    pub(crate) fn flip_rows(&self) -> &[Vec<u64>] {
        &self.flip_rows
    }

    /// Restart the random-bit stream as a sampler compiled with `seed` starts it.
    pub(crate) fn reseed(&mut self, seed: u64) {
        self.rng = ChaCha8Rng::seed_from_u64(seed);
    }

    /// Replace the reference bits with `reference`, another point of the same affine
    /// space of outcomes, so the samples no longer depend on the seed the reference was
    /// drawn with.
    pub(crate) fn rebase_reference(&mut self, reference: Vec<u64>) {
        debug_assert_eq!(reference.len(), self.ref_bits_packed.len());
        if reference == self.ref_bits_packed {
            return;
        }
        if let Some(parity_blocks) = &mut self.parity_blocks {
            for block in &mut parity_blocks.blocks {
                block.ref_bits_packed.fill(0);
                for (local, &measurement) in block.meas_indices.iter().enumerate() {
                    if get_bit(&reference, measurement) {
                        block.ref_bits_packed[local / 64] |= 1u64 << (local % 64);
                    }
                }
            }
        }
        self.ref_bits_packed = reference;
        #[cfg(feature = "gpu")]
        {
            self.gpu_bts_cache = None;
        }
    }

    pub fn sample_bulk(&mut self, num_shots: usize) -> Vec<Vec<bool>> {
        self.sample_bulk_packed(num_shots).to_shots()
    }

    /// Materialise packed shots directly on the GPU.
    ///
    /// Requires a GPU context and a circuit that compiled to the flat sparse
    /// BTS path. Use
    /// [`DevicePackedShots::to_host`] to copy the full packed payload back, or
    /// [`DevicePackedShots::marginals`] / [`DevicePackedShots::counts`] to
    /// reduce on device first.
    #[cfg(feature = "gpu")]
    pub fn sample_bulk_packed_device(&mut self, num_shots: usize) -> Result<DevicePackedShots> {
        if !self.can_use_gpu_bts() {
            return Err(PrismError::BackendUnsupported {
                backend: "CompiledSampler".to_string(),
                operation: "sample_bulk_packed_device requires with_gpu() and flat sparse BTS"
                    .to_string(),
            });
        }

        let ctx = self
            .gpu_context
            .as_ref()
            .expect("gpu BTS selected without gpu_context")
            .clone();
        let rank = self.rank;
        let mut fast_rng = Xoshiro256PlusPlus::from_chacha(&mut self.rng);
        let cache = self.ensure_gpu_bts_cache()?;
        let data = crate::gpu::kernels::bts::launch_bts_sample_device(
            &ctx,
            &mut fast_rng,
            rank,
            num_shots,
            cache,
        )?;

        Ok(DevicePackedShots::new(
            ctx,
            data,
            num_shots,
            self.num_measurements,
            rank,
        ))
    }

    /// GPU BTS sampling with on-device meas-major to shot-major bit-transpose.
    ///
    /// `Some(Ok(data))` with `data` shot-major (`num_shots * m_words` words)
    /// when the circuit takes the GPU BTS path (flat sparse, shot threshold
    /// crossed), sparing the host `into_shot_major_data()` transpose. `None`
    /// means use the CPU path.
    #[cfg(feature = "gpu")]
    pub(crate) fn try_sample_bulk_shot_major_gpu(
        &mut self,
        num_shots: usize,
    ) -> Option<Result<Vec<u64>>> {
        if !self.should_use_gpu_bts(num_shots) {
            return None;
        }
        let ctx = self
            .gpu_context
            .as_ref()
            .expect("gpu BTS selected without gpu_context")
            .clone();
        let rank = self.rank;
        let mut fast_rng = Xoshiro256PlusPlus::from_chacha(&mut self.rng);
        let cache = match self.ensure_gpu_bts_cache() {
            Ok(c) => c,
            Err(e) => return Some(Err(e)),
        };
        Some(crate::gpu::kernels::bts::launch_bts_sample_shot_major_host(
            &ctx,
            &mut fast_rng,
            rank,
            num_shots,
            cache,
        ))
    }

    #[inline(always)]
    fn sample_into(&mut self, accum: &mut [u64]) {
        if self.rank == 0 {
            return;
        }

        if self.rank >= LUT_MIN_RANK {
            let lut = FlipGroups::new(&self.lut, &self.flip_rows, accum.len());
            let rng = &mut self.rng;
            match lut.table {
                Some(table) => {
                    draw_flip_groups(rng, &lut, |g, byte| xor_words(accum, table.lookup(g, byte)))
                }
                None => draw_flip_groups(rng, &lut, |g, byte| lut.xor_rows(accum, g, byte)),
            }
        } else {
            self.xor_random_rows(accum);
        }
    }

    #[inline(always)]
    fn unpack_result(&self, accum: &[u64]) -> Vec<bool> {
        let mut result = Vec::with_capacity(self.num_measurements);
        for m in 0..self.num_measurements {
            let w = m / 64;
            let bit = ((accum[w] ^ self.ref_bits_packed[w]) >> (m % 64)) & 1 != 0;
            result.push(bit);
        }
        result
    }

    /// Draw `num_shots` shots as a packed bit matrix. The result layout
    /// depends on the sampling path taken; branch on [`PackedShots::layout`].
    pub fn sample_bulk_packed(&mut self, num_shots: usize) -> PackedShots {
        match self.sample_bulk_packed_inner(num_shots, false) {
            Ok(packed) => packed,
            Err(_) => unreachable!("compiled sampler CPU fallback should not fail"),
        }
    }

    pub fn try_sample_bulk_packed(&mut self, num_shots: usize) -> Result<PackedShots> {
        self.sample_bulk_packed_inner(num_shots, true)
    }

    fn sample_bulk_packed_inner(
        &mut self,
        num_shots: usize,
        propagate_gpu_errors: bool,
    ) -> Result<PackedShots> {
        let m_words = self.num_measurements.div_ceil(64);
        let s_words = num_shots.div_ceil(64);
        if num_shots == 0 || self.num_measurements == 0 {
            return Ok(PackedShots::from_parts(
                Vec::new(),
                num_shots,
                self.num_measurements,
                ShotLayout::ShotMajor,
            ));
        }
        if self.rank == 0 {
            let mut data = vec![0u64; num_shots * m_words];
            for s in 0..num_shots {
                let base = s * m_words;
                data[base..base + m_words].copy_from_slice(&self.ref_bits_packed);
            }
            return Ok(PackedShots::from_parts(
                data,
                num_shots,
                self.num_measurements,
                ShotLayout::ShotMajor,
            ));
        }

        if self.should_use_bts(num_shots) {
            return self.sample_bulk_packed_bts(num_shots, s_words, propagate_gpu_errors);
        }

        let (mut data, _) = self.sample_bulk_words_shot_major(num_shots);
        for s in 0..num_shots {
            let base = s * m_words;
            xor_words(&mut data[base..base + m_words], &self.ref_bits_packed);
        }
        Ok(PackedShots::from_parts(
            data,
            num_shots,
            self.num_measurements,
            ShotLayout::ShotMajor,
        ))
    }

    fn sample_bulk_packed_bts(
        &mut self,
        num_shots: usize,
        s_words: usize,
        propagate_gpu_errors: bool,
    ) -> Result<PackedShots> {
        #[cfg(not(feature = "gpu"))]
        let _ = propagate_gpu_errors;

        let num_meas = self.num_measurements;

        if let Some(pb) = &self.parity_blocks {
            let block_seeds: Vec<u64> = (0..pb.blocks.len()).map(|_| self.rng.next_u64()).collect();
            let meas_major = if pb.direct_scatter {
                let total_len = num_meas
                    .checked_mul(s_words)
                    .expect("packed BTS output size overflows usize");
                let mut meas_major: Vec<u64> = Vec::with_capacity(total_len);

                #[cfg(feature = "parallel")]
                {
                    use rayon::prelude::*;

                    let ptr = SendMutPtr(meas_major.as_mut_ptr());
                    pb.blocks
                        .par_iter()
                        .zip(block_seeds.par_iter())
                        .for_each(|(block, &seed)| {
                            let block_data = sample_block(block, seed, num_shots);

                            // SAFETY: Each parity block owns a disjoint set of global
                            // measurement rows, so these row copies target non-overlapping
                            // regions of the uninitialized spare capacity.
                            unsafe {
                                for (local_m, &global_m) in block.meas_indices.iter().enumerate() {
                                    let row =
                                        &block_data[local_m * s_words..(local_m + 1) * s_words];
                                    ptr.copy_from_slice(global_m * s_words, row);
                                }
                            }
                        });
                }

                #[cfg(not(feature = "parallel"))]
                {
                    let spare = &mut meas_major.spare_capacity_mut()[..total_len];
                    for (block, &seed) in pb.blocks.iter().zip(block_seeds.iter()) {
                        let block_data = sample_block(block, seed, num_shots);
                        for (local_m, &global_m) in block.meas_indices.iter().enumerate() {
                            let row = &block_data[local_m * s_words..(local_m + 1) * s_words];
                            let dst_offset = global_m * s_words;
                            for (slot, &word) in
                                spare[dst_offset..dst_offset + s_words].iter_mut().zip(row)
                            {
                                slot.write(word);
                            }
                        }
                    }
                }

                // SAFETY: Every measurement row was written once by the parity block
                // partition before exposing the buffer as initialized.
                unsafe { meas_major.set_len(total_len) };
                meas_major
            } else {
                #[cfg(feature = "parallel")]
                let block_results: Vec<(Vec<u64>, &[usize])> = {
                    use rayon::prelude::*;
                    pb.blocks
                        .par_iter()
                        .zip(block_seeds.par_iter())
                        .map(|(block, &seed)| {
                            (
                                sample_block(block, seed, num_shots),
                                block.meas_indices.as_slice(),
                            )
                        })
                        .collect()
                };

                #[cfg(not(feature = "parallel"))]
                let block_results: Vec<(Vec<u64>, &[usize])> = pb
                    .blocks
                    .iter()
                    .zip(block_seeds.iter())
                    .map(|(block, &seed)| {
                        (
                            sample_block(block, seed, num_shots),
                            block.meas_indices.as_slice(),
                        )
                    })
                    .collect();

                let mut meas_major = vec![0u64; num_meas * s_words];
                for (block_data, meas_indices) in &block_results {
                    scatter_meas_major_rows(
                        &mut meas_major,
                        s_words,
                        block_data,
                        s_words,
                        meas_indices,
                    );
                }
                meas_major
            };

            return Ok(PackedShots::from_parts(
                meas_major,
                num_shots,
                num_meas,
                ShotLayout::MeasMajor,
            ));
        }

        #[cfg(feature = "gpu")]
        if self.should_use_gpu_bts(num_shots) {
            match self.sample_bulk_packed_bts_gpu(num_shots) {
                Ok(packed) => return Ok(packed),
                Err(e) if propagate_gpu_errors => return Err(e),
                Err(_) => {}
            }
        }

        let sparse = self
            .sparse
            .as_ref()
            .expect("sparse parity required for BTS (should_use_bts guards this)");

        let mut fast_rng = Xoshiro256PlusPlus::from_chacha(&mut self.rng);

        if num_shots <= BTS_BATCH_SHOTS {
            let data = bts_single_pass(
                sparse,
                num_shots,
                &self.ref_bits_packed,
                &mut fast_rng,
                self.rank,
            );
            return Ok(PackedShots::from_parts(
                data,
                num_shots,
                num_meas,
                ShotLayout::MeasMajor,
            ));
        }

        let data = bts_batched(
            sparse,
            num_shots,
            s_words,
            &self.ref_bits_packed,
            &mut fast_rng,
            self.rank,
        );
        Ok(PackedShots::from_parts(
            data,
            num_shots,
            num_meas,
            ShotLayout::MeasMajor,
        ))
    }

    #[cfg(feature = "gpu")]
    fn sample_bulk_packed_bts_gpu(&mut self, num_shots: usize) -> Result<PackedShots> {
        let ctx = self
            .gpu_context
            .as_ref()
            .expect("gpu BTS selected without gpu_context")
            .clone();
        let rank = self.rank;
        let mut fast_rng = Xoshiro256PlusPlus::from_chacha(&mut self.rng);
        let cache = self.ensure_gpu_bts_cache()?;
        let data = crate::gpu::kernels::bts::launch_bts_sample(
            &ctx,
            &mut fast_rng,
            rank,
            num_shots,
            cache,
        )?;
        Ok(PackedShots::from_parts(
            data,
            num_shots,
            self.num_measurements,
            ShotLayout::MeasMajor,
        ))
    }

    /// Stream `total_shots` through `acc` in [`default_chunk_size`] chunks,
    /// bounding peak memory.
    pub fn sample_chunked<A: ShotAccumulator>(&mut self, total_shots: usize, acc: &mut A) {
        let chunk_size = default_chunk_size(self.num_measurements);
        self.sample_chunked_with_size(total_shots, chunk_size, acc);
    }

    pub fn sample_chunked_with_size<A: ShotAccumulator>(
        &mut self,
        total_shots: usize,
        chunk_size: usize,
        acc: &mut A,
    ) {
        for_each_chunk(total_shots, chunk_size, |batch| {
            let packed = self.sample_bulk_packed(batch);
            acc.accumulate(&packed);
        });
    }

    /// Histogram of `total_shots` outcomes keyed by packed measurement words.
    /// Ranks small relative to the shot count use a closed-form multinomial
    /// draw with no per-shot work.
    ///
    /// A GPU failure falls back to the CPU sampler; [`Self::try_sample_counts`]
    /// surfaces it instead.
    pub fn sample_counts(
        &mut self,
        total_shots: usize,
    ) -> std::collections::HashMap<Vec<u64>, u64> {
        match self.try_sample_counts(total_shots) {
            Ok(counts) => counts,
            Err(_) => self.sample_counts_cpu(total_shots),
        }
    }

    pub fn try_sample_counts(
        &mut self,
        total_shots: usize,
    ) -> Result<std::collections::HashMap<Vec<u64>, u64>> {
        #[cfg(feature = "gpu")]
        if self.should_try_gpu_counts(total_shots) {
            return self.sample_bulk_packed_device(total_shots)?.counts();
        }

        Ok(self.sample_counts_cpu(total_shots))
    }

    fn sample_counts_cpu(
        &mut self,
        total_shots: usize,
    ) -> std::collections::HashMap<Vec<u64>, u64> {
        if self.rank == 0 {
            let mut counts = std::collections::HashMap::new();
            if total_shots > 0 {
                let m_words = self.num_measurements.div_ceil(64);
                counts.insert(self.ref_bits_packed[..m_words].to_vec(), total_shots as u64);
            }
            return counts;
        }

        if self.parity_blocks.is_none() {
            let num_outcomes = crate::limits::checked_pow2(self.rank).unwrap_or(usize::MAX);

            if self.rank <= MAX_RANK_FOR_MULTINOMIAL
                && total_shots >= num_outcomes * MIN_SHOTS_PER_OUTCOME_MULTINOMIAL
            {
                #[cfg(feature = "parallel")]
                if num_outcomes >= MIN_KEYS_FOR_PAR_MULTINOMIAL {
                    return self.sample_counts_multinomial_pooled(total_shots);
                }
                return self.sample_counts_multinomial(total_shots);
            }

            if self.rank <= MAX_RANK_FOR_RANK_SPACE
                && total_shots >= num_outcomes * MIN_SHOTS_PER_OUTCOME
            {
                return self.sample_counts_rank_space(total_shots);
            }
        }
        let mut acc = if shots_mostly_distinct(self.rank, total_shots) {
            HistogramAccumulator::direct()
        } else {
            HistogramAccumulator::new()
        };
        self.sample_chunked(total_shots, &mut acc);
        acc.into_counts()
    }

    fn sample_counts_multinomial(
        &mut self,
        total_shots: usize,
    ) -> std::collections::HashMap<Vec<u64>, u64> {
        use std::collections::HashMap;

        let m_words = self.num_measurements.div_ceil(64);
        debug_assert!(total_shots > 0 && self.num_measurements > 0);

        let rank = self.rank;
        let num_outcomes = 1usize << rank;
        let mut fast_rng = Xoshiro256PlusPlus::from_chacha(&mut self.rng);
        let lut =
            (rank >= LUT_MIN_RANK).then(|| FlipGroups::new(&self.lut, &self.flip_rows, m_words));
        let ref_bits = &self.ref_bits_packed[..m_words];
        let mut counts = HashMap::new();
        for_each_multinomial_count(&mut fast_rng, total_shots, num_outcomes, |key, count| {
            if count > 0 {
                let outcome = outcome_for_key(ref_bits, lut, &self.flip_rows, key);
                counts.insert(outcome, count as u64);
            }
        });
        counts
    }

    #[cfg(feature = "parallel")]
    fn sample_counts_multinomial_pooled(
        &mut self,
        total_shots: usize,
    ) -> std::collections::HashMap<Vec<u64>, u64> {
        use rayon::prelude::*;
        use std::collections::HashMap;

        let m_words = self.num_measurements.div_ceil(64);
        debug_assert!(total_shots > 0 && self.num_measurements > 0);

        let rank = self.rank;
        let num_outcomes = 1usize << rank;
        let mut fast_rng = Xoshiro256PlusPlus::from_chacha(&mut self.rng);
        let mut key_counts = vec![0u64; num_outcomes];
        let mut nonzero_keys = 0;
        for_each_multinomial_count(&mut fast_rng, total_shots, num_outcomes, |key, count| {
            key_counts[key] = count as u64;
            nonzero_keys += usize::from(count > 0);
        });

        let lut =
            (rank >= LUT_MIN_RANK).then(|| FlipGroups::new(&self.lut, &self.flip_rows, m_words));
        let ref_bits = &self.ref_bits_packed[..m_words];
        let flip_rows = &self.flip_rows;
        let outcome = |key: usize| outcome_for_key(ref_bits, lut, flip_rows, key);

        let keys_per_thread = num_outcomes.div_ceil(rayon::current_num_threads());
        let shards: Vec<Vec<(Vec<u64>, u64)>> = key_counts
            .par_chunks(keys_per_thread)
            .enumerate()
            .map(|(tid, shard)| {
                let shard_start = tid * keys_per_thread;
                shard
                    .iter()
                    .enumerate()
                    .filter(|&(_, &count)| count > 0)
                    .map(|(i, &count)| (outcome(shard_start + i), count))
                    .collect()
            })
            .collect();

        let mut counts = HashMap::with_capacity(nonzero_keys);
        for shard in shards {
            counts.extend(shard);
        }
        counts
    }

    fn sample_counts_rank_space(
        &mut self,
        total_shots: usize,
    ) -> std::collections::HashMap<Vec<u64>, u64> {
        use std::collections::HashMap;

        let m_words = self.num_measurements.div_ceil(64);
        debug_assert!(total_shots > 0 && self.num_measurements > 0);

        let rank = self.rank;
        let num_outcomes = 1usize << rank;
        let mut rank_counts = vec![0u64; num_outcomes];
        let mut fast_rng = Xoshiro256PlusPlus::from_chacha(&mut self.rng);
        let lut =
            (rank >= LUT_MIN_RANK).then(|| FlipGroups::new(&self.lut, &self.flip_rows, m_words));

        if let Some(lut) = lut {
            let bytes_per_shot = lut.total_groups();
            let chunk_size = (32 * 1024 * 1024 / bytes_per_shot).max(64);
            let mut rand_buf = vec![0u8; chunk_size * bytes_per_shot];
            let mut remaining = total_shots;

            while remaining > 0 {
                let this_chunk = remaining.min(chunk_size);
                fill_group_bytes(&mut rand_buf, this_chunk, &lut, || fast_rng.next_u64());

                for s in 0..this_chunk {
                    let base = s * bytes_per_shot;
                    let mut key: usize = 0;
                    for g in 0..bytes_per_shot {
                        key |= (rand_buf[base + g] as usize) << (g * 8);
                    }
                    rank_counts[key] += 1;
                }

                remaining -= this_chunk;
            }
        } else {
            let mut remaining = total_shots;
            while remaining > 0 {
                let this_chunk = remaining.min(4 * 1024 * 1024);
                for _ in 0..this_chunk {
                    let bits = fast_rng.next_u64();
                    let key = (bits as usize) & (num_outcomes - 1);
                    rank_counts[key] += 1;
                }
                remaining -= this_chunk;
            }
        }

        let ref_bits = &self.ref_bits_packed[..m_words];
        let mut counts = HashMap::new();
        for (key, &count) in rank_counts.iter().enumerate() {
            if count == 0 {
                continue;
            }
            counts.insert(outcome_for_key(ref_bits, lut, &self.flip_rows, key), count);
        }

        counts
    }

    /// Per-measurement frequency of reading 1 across `total_shots` sampled
    /// shots.
    pub fn sample_marginals(&mut self, total_shots: usize) -> Vec<f64> {
        match self.try_sample_marginals(total_shots) {
            Ok(marginals) => marginals,
            Err(_) => self.sample_marginals_cpu(total_shots),
        }
    }

    pub fn try_sample_marginals(&mut self, total_shots: usize) -> Result<Vec<f64>> {
        #[cfg(feature = "gpu")]
        if self.should_use_gpu_bts(total_shots) {
            return self.sample_bulk_packed_device(total_shots)?.marginals();
        }

        Ok(self.sample_marginals_cpu(total_shots))
    }

    fn sample_marginals_cpu(&mut self, total_shots: usize) -> Vec<f64> {
        marginals_from_chunks(self.num_measurements, |acc| {
            self.sample_chunked(total_shots, acc)
        })
    }

    /// Sample packed detection events: event `e` holds the XOR of measurement
    /// pair `pairs[e]`'s outcomes in each shot.
    ///
    /// # Panics
    /// Panics if the sampler was compiled with no measurements.
    pub fn sample_detection_events(
        &mut self,
        pairs: &[(usize, usize)],
        num_shots: usize,
    ) -> PackedShots {
        let sparse = self.sparse.as_ref().expect("sparse parity required");
        let det_sparse = sparse.compile_detection_events(pairs);
        let num_events = det_sparse.num_rows;
        let m_words = num_events.div_ceil(64);
        let s_words = num_shots.div_ceil(64);

        let det_weight = det_sparse.stats().total_weight;
        let meas_weight = sparse.stats().total_weight;
        if self.rank > 0 && num_shots > 0 && det_weight > meas_weight + num_events {
            let rows: Vec<Vec<usize>> = pairs.iter().map(|&(a, b)| vec![a, b]).collect();
            return self
                .sample_bulk_packed(num_shots)
                .parity_rows(&rows)
                .expect("compile_detection_events bounds-checked every pair");
        }

        let ref_bit = |m: usize| (self.ref_bits_packed[m / 64] >> (m % 64)) & 1;
        let mut det_ref = vec![0u64; m_words];
        for (e, &(m_a, m_b)) in pairs.iter().enumerate() {
            det_ref[e / 64] |= (ref_bit(m_a) ^ ref_bit(m_b)) << (e % 64);
        }

        let data = if num_events == 0 || num_shots == 0 || self.rank == 0 {
            let mut data = vec![0u64; num_events * s_words];
            bts::apply_ref_bits_meas_major(&mut data, &det_ref, num_events, s_words, num_shots);
            data
        } else {
            let mut fast_rng = Xoshiro256PlusPlus::from_chacha(&mut self.rng);
            if num_shots > BTS_BATCH_SHOTS {
                bts_batched(
                    &det_sparse,
                    num_shots,
                    s_words,
                    &det_ref,
                    &mut fast_rng,
                    self.rank,
                )
            } else {
                sample_bts_meas_major(&det_sparse, num_shots, &det_ref, &mut fast_rng, self.rank)
            }
        };

        PackedShots::from_parts(data, num_shots, num_events, ShotLayout::MeasMajor)
    }

    /// Exact outcome multiplicities over all `2^rank` equally likely
    /// random-bit assignments; counts sum to `2^rank`. `None` when `rank`
    /// exceeds 25 or no sparse parity is available.
    pub fn exact_counts(&self) -> Option<std::collections::HashMap<Vec<u64>, u64>> {
        if self.rank > MAX_RANK_FOR_GRAY_CODE {
            return None;
        }
        let sparse = self.sparse.as_ref()?;
        Some(gray_code_exact_counts(
            sparse,
            self.rank,
            &self.ref_bits_packed,
            self.num_measurements,
        ))
    }

    /// Analytic per-measurement probabilities: 0.5 for any measurement that
    /// depends on a random bit, otherwise the deterministic reference bit.
    pub(crate) fn marginal_probabilities(&self) -> Vec<f64> {
        let mut probs = vec![0.5f64; self.num_measurements];
        if let Some(sparse) = &self.sparse {
            for (m, p) in probs.iter_mut().enumerate() {
                if sparse.row_weight(m) == 0 {
                    let ref_bit = (self.ref_bits_packed[m / 64] >> (m % 64)) & 1;
                    *p = ref_bit as f64;
                }
            }
        } else {
            for (m, p) in probs.iter_mut().enumerate() {
                let mut depends_on_random = false;
                for row in &self.flip_rows {
                    if (row[m / 64] >> (m % 64)) & 1 != 0 {
                        depends_on_random = true;
                        break;
                    }
                }
                if !depends_on_random {
                    let ref_bit = (self.ref_bits_packed[m / 64] >> (m % 64)) & 1;
                    *p = ref_bit as f64;
                }
            }
        }
        probs
    }

    pub fn parity_report(&self) -> String {
        let mut report = format!(
            "CompiledSampler: {} measurements, rank {}, {} flip rows\n",
            self.num_measurements,
            self.rank,
            self.flip_rows.len()
        );
        if let Some(sparse) = &self.sparse {
            let stats = sparse.stats();
            report.push_str(&format!(
                "Parity matrix: {} rows, total weight {}\n\
                 Weight range: {} to {}, mean {:.1}\n\
                 Deterministic measurements: {}\n",
                sparse.num_rows,
                stats.total_weight,
                stats.min_weight,
                stats.max_weight,
                stats.mean_weight,
                stats.num_deterministic,
            ));
            let mut histogram = [0usize; 8];
            for m in 0..sparse.num_rows {
                let w = sparse.row_weight(m);
                let bucket = w.min(7);
                histogram[bucket] += 1;
            }
            report.push_str("Weight histogram: ");
            for (i, &count) in histogram.iter().enumerate() {
                if count > 0 {
                    if i < 7 {
                        report.push_str(&format!("w{}={} ", i, count));
                    } else {
                        report.push_str(&format!("w7+={} ", count));
                    }
                }
            }
            report.push('\n');
        } else {
            report.push_str("No sparse parity matrix available\n");
        }
        report
    }
}

impl CompiledDetectorSampler {
    pub fn num_measurements(&self) -> usize {
        self.num_measurements
    }

    pub fn num_detectors(&self) -> usize {
        self.detector_rows.len()
    }

    pub fn num_observables(&self) -> usize {
        self.observable_rows.len()
    }

    pub fn rank(&self) -> usize {
        self.measurement_sampler.rank()
    }

    pub fn detector_rows(&self) -> &[Vec<usize>] {
        &self.detector_rows
    }

    pub fn observable_rows(&self) -> &[Vec<usize>] {
        &self.observable_rows
    }

    #[cfg(test)]
    pub(crate) fn measurement_sampler(&self) -> &CompiledSampler {
        &self.measurement_sampler
    }

    /// Opt the underlying measurement sampler into GPU BTS sampling.
    #[cfg(feature = "gpu")]
    pub fn with_gpu(mut self, context: std::sync::Arc<crate::gpu::GpuContext>) -> Self {
        self.measurement_sampler = self.measurement_sampler.with_gpu(context);
        self
    }

    /// Sample packed measurement records; errors surface only from an
    /// attached GPU context.
    pub fn sample_measurements_packed(&mut self, num_shots: usize) -> Result<PackedShots> {
        self.measurement_sampler.try_sample_bulk_packed(num_shots)
    }

    pub fn sample_detectors_packed(&mut self, num_shots: usize) -> Result<PackedShots> {
        let measurements = self.sample_measurements_packed(num_shots)?;
        measurements.parity_rows(&self.detector_rows)
    }

    pub fn sample_observables_packed(&mut self, num_shots: usize) -> Result<PackedShots> {
        let measurements = self.sample_measurements_packed(num_shots)?;
        measurements.parity_rows(&self.observable_rows)
    }

    /// Sample measurements once and derive detector and observable bits from
    /// the same shots.
    pub fn sample_packed(&mut self, num_shots: usize) -> Result<DetectorSampleBatch> {
        let measurements = self.sample_measurements_packed(num_shots)?;
        let detectors = measurements.parity_rows(&self.detector_rows)?;
        let observables = measurements.parity_rows(&self.observable_rows)?;
        Ok(DetectorSampleBatch {
            measurements,
            detectors,
            observables,
        })
    }

    pub fn sample_detectors_chunked<A: ShotAccumulator>(
        &mut self,
        total_shots: usize,
        acc: &mut A,
    ) -> Result<()> {
        let chunk_size = self.detector_chunk_size();
        let mut remaining = total_shots;
        while remaining > 0 {
            let batch = remaining.min(chunk_size);
            let packed = self.sample_detectors_packed(batch)?;
            acc.accumulate(&packed);
            remaining -= batch;
        }
        Ok(())
    }

    pub(super) fn detector_chunk_size(&self) -> usize {
        default_chunk_size(self.num_measurements.max(self.detector_rows.len()))
    }

    pub fn sample_detector_counts(
        &mut self,
        total_shots: usize,
    ) -> Result<std::collections::HashMap<Vec<u64>, u64>> {
        let mut acc = HistogramAccumulator::new();
        self.sample_detectors_chunked(total_shots, &mut acc)?;
        Ok(acc.into_counts())
    }
}
