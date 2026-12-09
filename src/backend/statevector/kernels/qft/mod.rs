//! QFT engine: twiddle caches, bit reversal, radix-2 and radix-4 butterflies and the
//! gathered high-stage passes.

mod bit_reverse;
mod gather;
mod radix2;
mod radix4;

use super::*;

pub(crate) use bit_reverse::reverse_low_bits;
#[cfg(any(test, feature = "bench-internal"))]
pub(crate) use gather::qft_gather_max_bits;
pub(crate) use gather::{QFT_GATHER_MIN_QUBITS, QFT_GATHER_MIN_STAGES};

use bit_reverse::apply_bit_reverse_chunks;
use gather::qft_gather_high_stages;
#[cfg(feature = "parallel")]
use radix2::fft_stage_par;
use radix2::run_radix2_stage_seq;
use radix4::{fft_stage_pair_in_slice, fft_stage_pair_par};

#[cfg(test)]
use bit_reverse::apply_bit_reverse_permutation;
#[cfg(test)]
use gather::{QftGatherPass, qft_gather_pass, with_qft_gather_buf};
#[cfg(all(test, target_arch = "x86_64"))]
use gather::{
    qft_gather_phases, qft_scatter_row_avx2fma, qft_scatter_row_avx512, radix2_rows_avx2fma,
    radix2_rows_avx512, radix4_rows_avx2fma, radix4_rows_avx512,
};
#[cfg(test)]
use radix2::{apply_radix2_span, radix2_butterfly_values};
#[cfg(all(test, target_arch = "x86_64"))]
use radix2::{
    radix2_groups_avx2fma, radix2_groups_avx512, radix2_span_avx2fma, radix2_span_avx512,
    radix2_stride1_avx2fma, radix2_stride1_avx512, radix2_stride2_avx2fma, radix2_stride2_avx512,
};
#[cfg(all(test, target_arch = "x86_64"))]
use radix4::{
    Radix4TwiddlePair, radix4_butterfly_pair_avx2fma, radix4_butterfly_pair_slices_avx2fma,
    radix4_butterfly_quad_avx512, radix4_butterfly_values, radix4_groups_avx2fma,
    radix4_groups_avx512,
};
#[cfg(all(test, feature = "parallel"))]
use radix4::{Radix4Twiddles, radix4_butterfly_quartet_scalar, radix4_runs};
#[cfg(test)]
use radix4::{apply_radix4_groups, radix4_butterfly_scalar};

type QftTwiddleTable = Arc<[Complex64]>;

struct CachedQftTwiddles {
    table: QftTwiddleTable,
    last_used: AtomicU64,
}

// Hits take the read lock only: the LRU stamp and the tick are atomics so a
// lookup never needs exclusive access. Misses build the table outside any lock
// and take the write lock to insert and evict. Relaxed suffices on the atomics
// because the write guard excludes every reader: the guard's release/acquire
// pair orders each stamp before the eviction scan that reads it.
struct QftTwiddleCache {
    entries: Vec<Option<CachedQftTwiddles>>,
    bytes: usize,
    limit_bytes: usize,
    tick: AtomicU64,
    /// Holds the conjugate tables the inverse transform reads.
    inverse: bool,
}

impl QftTwiddleCache {
    fn new(limit_bytes: usize) -> Self {
        Self {
            entries: Vec::new(),
            bytes: 0,
            limit_bytes,
            tick: AtomicU64::new(0),
            inverse: false,
        }
    }

    #[inline]
    fn next_tick(&self) -> u64 {
        self.tick.fetch_add(1, Ordering::Relaxed).wrapping_add(1)
    }
}

const INV_SQRT2: f64 = std::f64::consts::FRAC_1_SQRT_2;

const QFT_TWIDDLE_CACHE_DEFAULT_LIMIT_MB: usize = 256;

// Soft LRU cap for QFT twiddles. One oversized table may occupy the cache
// alone, which keeps large repeated QFT runs from rebuilding twiddles every
// sample. `PRISM_QFT_TWIDDLE_CACHE_LIMIT_MB=0` disables caching.
#[inline]
fn qft_twiddle_cache_limit_bytes() -> usize {
    static CACHED: OnceLock<usize> = OnceLock::new();
    *CACHED.get_or_init(|| {
        crate::env_knobs::usize_knob(
            "PRISM_QFT_TWIDDLE_CACHE_LIMIT_MB",
            QFT_TWIDDLE_CACHE_DEFAULT_LIMIT_MB,
            0,
        )
        .saturating_mul(1024 * 1024)
    })
}

#[inline(always)]
fn qft_twiddle_table_bytes(table_len: usize) -> usize {
    table_len.saturating_mul(std::mem::size_of::<Complex64>())
}

/// DIF twiddles `exp(2 pi i k / 2^n) / sqrt(2)`, conjugated for `inverse`.
fn qft_twiddles_scaled(n: usize, inverse: bool) -> QftTwiddleTable {
    static FORWARD: OnceLock<RwLock<QftTwiddleCache>> = OnceLock::new();
    static INVERSE: OnceLock<RwLock<QftTwiddleCache>> = OnceLock::new();
    let cache = if inverse {
        INVERSE.get_or_init(|| {
            RwLock::new(QftTwiddleCache {
                inverse: true,
                ..QftTwiddleCache::new(qft_twiddle_cache_limit_bytes())
            })
        })
    } else {
        FORWARD.get_or_init(|| RwLock::new(QftTwiddleCache::new(qft_twiddle_cache_limit_bytes())))
    };
    cached_qft_twiddles(cache, n)
}

fn cached_qft_twiddles(cache: &RwLock<QftTwiddleCache>, n: usize) -> QftTwiddleTable {
    let (cache_limit, inverse) = {
        let guard = cache.read().unwrap();
        if let Some(Some(entry)) = guard.entries.get(n) {
            entry
                .last_used
                .fetch_max(guard.next_tick(), Ordering::Relaxed);
            return Arc::clone(&entry.table);
        }
        (guard.limit_bytes, guard.inverse)
    };

    let qft_size = 1usize << n;
    let mut twiddles = Vec::with_capacity(qft_size / 2);
    for k in 0..qft_size / 2 {
        let angle = std::f64::consts::TAU * k as f64 / qft_size as f64;
        let w = Complex64::from_polar(INV_SQRT2, angle);
        twiddles.push(if inverse { w.conj() } else { w });
    }
    let twiddles: Arc<[Complex64]> = twiddles.into();
    let table_bytes = qft_twiddle_table_bytes(twiddles.len());
    if cache_limit == 0 {
        return twiddles;
    }

    let mut guard = cache.write().unwrap();
    let tick = guard.next_tick();
    if guard.entries.len() <= n {
        guard.entries.resize_with(n + 1, || None);
    }
    if let Some(existing) = &guard.entries[n] {
        existing.last_used.fetch_max(tick, Ordering::Relaxed);
        return Arc::clone(&existing.table);
    }

    while guard.bytes.saturating_add(table_bytes) > cache_limit {
        let Some((idx, _)) = guard
            .entries
            .iter()
            .enumerate()
            .filter_map(|(idx, entry)| {
                entry
                    .as_ref()
                    .map(|entry| (idx, entry.last_used.load(Ordering::Relaxed)))
            })
            .min_by_key(|&(_, last_used)| last_used)
        else {
            break;
        };
        if let Some(evicted) = guard.entries[idx].take() {
            guard.bytes = guard
                .bytes
                .saturating_sub(qft_twiddle_table_bytes(evicted.table.len()));
        }
    }

    guard.entries[n] = Some(CachedQftTwiddles {
        table: Arc::clone(&twiddles),
        last_used: AtomicU64::new(tick),
    });
    guard.bytes = guard.bytes.saturating_add(table_bytes);
    twiddles
}

/// Fewest low qubits [`StatevectorBackend::apply_qft_block`] runs together in one tile.
const QFT_MIN_TILE_BITS: usize = 13;

/// Most low qubits per tile: twice the tile budget, 512 KiB on the x86 cores measured.
#[inline(always)]
pub(crate) fn qft_max_tile_bits() -> usize {
    (2 * cache::tile_budget_bytes() / size_of::<Complex64>()).ilog2() as usize
}

/// Tile width for an `n`-qubit QFT over a `state_bits`-qubit state: as wide as leaves
/// the pool its tile count ([`cache::min_parallel_tiles`]), and above the minimum one
/// bit narrower where that leaves an even count of stages above the tile, which then
/// all run as radix-4 pairs instead of paying a radix-2 pass.
pub(crate) fn qft_tile_bits(n: usize, state_bits: usize) -> usize {
    qft_tile_bits_for(n, qft_max_tile_bits(), qft_min_tiles_log2(n, state_bits))
}

/// Log2 of the tiles each `2^n` chunk of a `state_bits`-qubit state owes the pool.
pub(crate) fn qft_min_tiles_log2(n: usize, state_bits: usize) -> usize {
    (cache::min_parallel_tiles().ilog2() as usize).saturating_sub(state_bits - n)
}

/// Tile width before the radix-4 pairing adjustment of [`qft_tile_bits_for`], which
/// the gathered high-stage passes do not need.
pub(crate) fn qft_widest_tile_bits_for(
    n: usize,
    max_tile_bits: usize,
    min_tiles_log2: usize,
) -> usize {
    max_tile_bits
        .min(n.saturating_sub(min_tiles_log2))
        .max(QFT_MIN_TILE_BITS.min(n))
}

fn qft_tile_bits_for(n: usize, max_tile_bits: usize, min_tiles_log2: usize) -> usize {
    let widest = qft_widest_tile_bits_for(n, max_tile_bits, min_tiles_log2);
    if widest > QFT_MIN_TILE_BITS && (n - widest) % 2 == 1 {
        widest - 1
    } else {
        widest
    }
}

/// Per-stride QFT twiddles for the in-tile stages: entries `[s, 2s)` hold
/// `exp(2 pi i k / 2s) / sqrt(2)` for each power of two `s`, conjugated for `inverse`.
/// They are bit-identical to the whole-state table's entries `k * total / 2s`, which a
/// small stride would read one page apart.
fn qft_compact_twiddles(inverse: bool) -> &'static [Complex64] {
    static FORWARD: OnceLock<Box<[Complex64]>> = OnceLock::new();
    static INVERSE: OnceLock<Box<[Complex64]>> = OnceLock::new();
    let build = || {
        let mut table = vec![Complex64::new(0.0, 0.0); 1 << qft_max_tile_bits()];
        let mut s = 1;
        while s < table.len() {
            for k in 0..s {
                let angle = std::f64::consts::TAU * k as f64 / (2 * s) as f64;
                let w = Complex64::from_polar(INV_SQRT2, angle);
                table[s + k] = if inverse { w.conj() } else { w };
            }
            s <<= 1;
        }
        table.into_boxed_slice()
    };
    if inverse {
        INVERSE.get_or_init(build)
    } else {
        FORWARD.get_or_init(build)
    }
}

impl StatevectorBackend {
    /// Apply a QFT on qubits `0..num`, a tiled DIF FFT over every `2^num` amplitude
    /// chunk, in the [`Gate::QftBlock`] form the flags name.
    ///
    /// With `D` the DIF network and `P` the chunk bit reversal, the forward swap form is
    /// `P D` and the forward no-swap form `D`. Conjugate twiddles turn `D` into
    /// `conj(D)`, giving `P conj(D)` for the inverse swap form and `P conj(D) P` for the
    /// inverse no-swap form. Mirroring the labels conjugates each form by `P`.
    pub(in crate::backend::statevector) fn apply_qft_block(
        &mut self,
        num: usize,
        inverse: bool,
        swaps: bool,
        big_endian: bool,
    ) {
        let gather = num >= QFT_GATHER_MIN_QUBITS;
        self.apply_qft_block_with(num, inverse, swaps, big_endian, gather);
    }

    /// [`Self::apply_qft_block`] with the high-stage route chosen: `gather` runs the
    /// stages above the tile as gathered passes when at least [`QFT_GATHER_MIN_STAGES`]
    /// of them sit there, and otherwise they run as full-state radix-4 pairs.
    fn apply_qft_block_with(
        &mut self,
        num: usize,
        inverse: bool,
        swaps: bool,
        big_endian: bool,
        gather: bool,
    ) {
        assert!(num >= 1 && num <= self.num_qubits);
        let reverse_input = big_endian != (inverse && !swaps);
        let reverse_output = big_endian != (swaps || inverse);

        let n = num;

        if reverse_input {
            apply_bit_reverse_chunks(&mut self.state, n);
        }

        // Cache-tiled DIF FFT:
        //   - High-stride stages run as gathered passes or full-state passes.
        //   - Low-stride stages run together inside each cache-sized tile.
        let widest = qft_widest_tile_bits_for(
            n,
            qft_max_tile_bits(),
            qft_min_tiles_log2(n, self.num_qubits),
        );
        let tile_bits = if gather && n - widest >= QFT_GATHER_MIN_STAGES {
            qft_gather_high_stages(&mut self.state, n, widest, inverse);
            widest
        } else {
            let tile_bits = qft_tile_bits(n, self.num_qubits);
            self.qft_high_stage_pairs(n, tile_bits, inverse);
            tile_bits
        };

        // Phase 2: low-stride stages on cache-resident tiles.
        let tile_size = 1usize << tile_bits;

        let compact = qft_compact_twiddles(inverse);
        let apply_low_stages_in_tile = |tile: &mut [Complex64]| {
            let mut stage_top = tile_bits;
            let mut stages_left = tile_bits;
            if stages_left % 2 == 1 {
                stage_top -= 1;
                let stride = 1usize << stage_top;
                run_radix2_stage_seq(tile, stride, &compact[stride..stride << 1], 1);
                stages_left -= 1;
            }
            while stages_left > 0 {
                let inner_stride = 1usize << (stage_top - 2);
                fft_stage_pair_in_slice(tile, inner_stride, compact);
                stage_top -= 2;
                stages_left -= 2;
            }
        };

        #[cfg(test)]
        crate::backend::statevector::sweeps::tick();
        #[cfg(feature = "parallel")]
        let low_done_parallel =
            if self.num_qubits >= kernel_parallel_qubits() && self.state.len() / tile_size >= 4 {
                self.state
                    .par_chunks_mut(tile_size)
                    .for_each(apply_low_stages_in_tile);
                true
            } else {
                false
            };
        #[cfg(not(feature = "parallel"))]
        let low_done_parallel = false;

        if !low_done_parallel {
            for tile in self.state.chunks_mut(tile_size) {
                apply_low_stages_in_tile(tile);
            }
        }

        if reverse_output {
            apply_bit_reverse_chunks(&mut self.state, n);
        }
    }

    /// Run the DIF stages above `tile_bits` as full-state passes: radix-4 pairs, after
    /// one radix-2 stage when the count is odd.
    fn qft_high_stage_pairs(&mut self, n: usize, tile_bits: usize, inverse: bool) {
        let fft_len = 1usize << n;
        let twiddles_scaled = qft_twiddles_scaled(n, inverse);
        let twiddles_scaled = twiddles_scaled.as_ref();

        let high_stride_count = n - tile_bits;
        let mut stage_top = n;
        let mut stages_left = high_stride_count;

        let run_radix2_stage = |state: &mut Vec<Complex64>, stage: usize| {
            #[cfg(test)]
            crate::backend::statevector::sweeps::tick();
            let stride = 1usize << stage;
            let block_size = stride << 1;
            let twiddle_step = fft_len / block_size;

            #[cfg(feature = "parallel")]
            if state.len() >= 1usize << kernel_parallel_qubits() {
                fft_stage_par(state, stride, block_size, twiddle_step, twiddles_scaled);
                return;
            }

            run_radix2_stage_seq(state, stride, twiddles_scaled, twiddle_step);
        };

        if stages_left % 2 == 1 {
            stage_top -= 1;
            run_radix2_stage(&mut self.state, stage_top);
            stages_left -= 1;
        }

        while stages_left > 0 {
            // Fuse pair (stage_top - 1, stage_top - 2): outer stride
            // = 2^(stage_top - 1), inner stride = 2^(stage_top - 2).
            #[cfg(test)]
            crate::backend::statevector::sweeps::tick();
            let inner_stride = 1usize << (stage_top - 2);
            fft_stage_pair_par(&mut self.state, inner_stride, twiddles_scaled);
            stage_top -= 2;
            stages_left -= 2;
        }
    }

    #[inline]
    pub(in crate::backend::statevector) fn apply_qft_block_textbook(
        &mut self,
        start: usize,
        num: usize,
        inverse: bool,
        swaps: bool,
        big_endian: bool,
    ) {
        assert!(start + num <= self.num_qubits);
        assert!(num >= 1);

        let h = Gate::H.matrix_2x2();
        for step in qft_textbook_steps(start, num, inverse, swaps, big_endian) {
            match step {
                QftTextbookStep::Hadamard(q) => self.apply_single_gate(q, h),
                QftTextbookStep::CPhase {
                    control,
                    target,
                    theta,
                } => self.apply_cu_phase(control, target, Complex64::from_polar(1.0, theta)),
                QftTextbookStep::Swap(a, b) => self.apply_swap(a, b),
            }
        }
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod qft_gather_tests;
