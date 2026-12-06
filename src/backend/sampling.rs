//! Deterministic CDF and shot-block sampling primitives shared across backends
//! and the simulation shot layer.

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

pub(crate) fn build_cdf(probs: &[f64]) -> Vec<f64> {
    let mut cdf = Vec::with_capacity(probs.len());
    let mut acc = 0.0;
    for &p in probs {
        acc += p;
        cdf.push(acc);
    }
    if let Some(last) = cdf.last_mut() {
        *last = 1.0;
    }
    cdf
}

/// Shots drawn per ChaCha8 substream by the block samplers. One stream per
/// block rather than per shot: cipher setup and the first keystream block cost
/// more than a whole draw when the per-shot work is short.
pub(crate) const SHOTS_PER_STREAM: usize = 256;

/// Shot count below which a block sampler stays on the calling thread.
pub(crate) const MIN_SHOTS_FOR_PAR: usize = 32;

/// Draws a call must make before the product and factored samplers split their
/// blocks across workers: 2000 factored draws (1000 shots over two sub-states)
/// ran 18% slower forked than serial.
const MIN_DRAWS_FOR_PAR: usize = 1 << 14;

/// Whether `num_shots` shots of `draws_per_shot` draws each carry enough work
/// to fill their blocks in parallel. The blocks draw the same values either way.
pub(crate) fn draws_split_across_workers(num_shots: usize, draws_per_shot: usize) -> bool {
    num_shots >= MIN_SHOTS_FOR_PAR && num_shots.saturating_mul(draws_per_shot) >= MIN_DRAWS_FOR_PAR
}

/// Fill `rows`, `per_shot` entries to a shot, one block of [`SHOTS_PER_STREAM`]
/// shots at a time. Block `b` draws from stream `b + 2` of the ChaCha8 generator
/// seeded with `seed`, so the partition, and with it every draw, is a function
/// of the shot count alone: `parallel` moves the schedule, never a value.
pub(crate) fn sample_in_shot_blocks<T: Send>(
    rows: &mut [T],
    per_shot: usize,
    seed: u64,
    parallel: bool,
    sample_block: impl Fn(&mut ChaCha8Rng, &mut [T]) + Sync,
) {
    let block_len = SHOTS_PER_STREAM * per_shot;
    let run = |block: usize, rows: &mut [T]| {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        rng.set_stream(block as u64 + 2);
        sample_block(&mut rng, rows);
    };

    #[cfg(feature = "parallel")]
    if parallel {
        use rayon::prelude::*;
        rows.par_chunks_mut(block_len)
            .enumerate()
            .for_each(|(block, rows)| run(block, rows));
        return;
    }
    #[cfg(not(feature = "parallel"))]
    let _ = parallel;

    for (block, rows) in rows.chunks_mut(block_len).enumerate() {
        run(block, rows);
    }
}

pub(crate) fn sample_from_cdf(cdf: &[f64], r: f64) -> usize {
    match cdf.binary_search_by(|p| p.partial_cmp(&r).unwrap_or(std::cmp::Ordering::Equal)) {
        Ok(i) => i,
        Err(i) => i.min(cdf.len() - 1),
    }
}
