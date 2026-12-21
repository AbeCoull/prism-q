//! Dense expansion of the MPS chain into amplitudes and the conditional site weights
//! native sampling draws from.

use num_complex::Complex64;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[cfg(feature = "parallel")]
use crate::backend::SendMutPtr;
use crate::backend::gemm::gemm_nn_seq;
use crate::backend::{BasisSamples, NORM_CLAMP_MIN};

#[cfg(feature = "parallel")]
use super::MIN_SHOTS_FOR_PAR;
use super::{MpsBackend, ONE, ZERO};

/// Choose a deterministic shot batch size from `(num_shots, max_bond)`.
///
/// Uses `64..=256` shots per batch at high shot counts so `[B, 2 * chi]` working sets stay
/// L2-resident and amortize BLAS-3 GEMM packing, while scaling down to `4..64` at smaller
/// shot counts so parallel Rayon workers stay busy. Independent of thread count so batched
/// sampling produces bit-identical outputs across any worker count.
pub(crate) const fn sampling_batch_size(num_shots: usize, max_bond: usize) -> usize {
    if num_shots < 64 {
        return if num_shots == 0 { 1 } else { num_shots };
    }
    let cap = if num_shots < 2048 || max_bond >= 128 {
        64
    } else if num_shots >= 8192 && max_bond <= 32 {
        256
    } else {
        128
    };
    let target = (num_shots / 16).next_power_of_two();
    if target < 4 {
        4
    } else if target > cap {
        cap
    } else {
        target
    }
}

/// Leaves per Rayon task in the dense expansion, as a bit count. The split
/// depth is chosen to leave at least `2^6` amplitudes under each prefix, so
/// the gate is per-task work rather than total element count: each element
/// here costs a site contraction, not the few flops a statevector sweep pays.
#[cfg(feature = "parallel")]
const MIN_LEAVES_PER_TASK_BITS: usize = 6;
/// Cap on the split depth, bounding the serial prefix walk and the number of
/// scratch stacks allocated.
#[cfg(feature = "parallel")]
const MAX_SPLIT_BITS: usize = 6;

impl MpsBackend {
    /// Conditional outcome weights at `site` on a canonical chain with
    /// orthogonality center at site 0, where every right environment is the
    /// identity.
    ///
    /// Writes `w[i * bond_right + β] = Σ_α left[α] · A[α, i, β]` into `w` and
    /// returns `[‖w₀‖², ‖w₁‖²]` in `O(bl · br)` work without contracting a
    /// right environment matrix.
    pub(super) fn site_conditional_weights_canonical(
        &self,
        site: usize,
        left: &[Complex64],
        w: &mut [Complex64],
    ) -> [f64; 2] {
        let t = &self.sites[site];
        let bl = t.bond_left;
        let br = t.bond_right;

        let w = &mut w[..2 * br];
        w.fill(ZERO);
        for (alpha, &l) in left[..bl].iter().enumerate() {
            if l == ZERO {
                continue;
            }
            let row = &t.data[alpha * (2 * br)..(alpha + 1) * (2 * br)];
            for (dst, &src) in w.iter_mut().zip(row) {
                *dst += l * src;
            }
        }

        let p0 = w[..br].iter().map(|v| v.norm_sqr()).sum();
        let p1 = w[br..2 * br].iter().map(|v| v.norm_sqr()).sum();
        [p0, p1]
    }

    /// Site-outer, shot-batch inner BLAS-3 conditional Born sampler over a
    /// right-canonical chain (`center == Some(0)`).
    ///
    /// Processes batches of `B in 64..=256` shots via contiguous `[B, bl] * [bl, 2*br]`
    /// `gemm_nn_seq` products, parallelized across batches while assigning each shot
    /// its own ChaCha8 substream `(seed, shot + 2)` so results are bit-exact across
    /// thread counts.
    pub(super) fn sample_basis_states_batched(&self, samples: &mut BasisSamples, seed: u64) {
        let n = self.num_qubits;
        let num_shots = samples.num_shots();
        if n == 0 || num_shots == 0 {
            return;
        }
        let max_bond = self
            .sites
            .iter()
            .map(|site| site.bond_left.max(site.bond_right))
            .max()
            .unwrap_or(1);
        let batch_size = sampling_batch_size(num_shots, max_bond);
        let words_per_shot = samples.words_per_shot();
        let batch_words_len = batch_size * words_per_shot;

        let sample_batch = |batch_idx: usize,
                            batch_words: &mut [u64],
                            left: &mut Vec<Complex64>,
                            next_left: &mut Vec<Complex64>,
                            w: &mut Vec<Complex64>,
                            rngs: &mut Vec<ChaCha8Rng>| {
            let b_len = batch_words.len() / words_per_shot;
            let batch_start = batch_idx * batch_size;
            rngs.clear();
            for r in 0..b_len {
                let mut rng = ChaCha8Rng::seed_from_u64(seed);
                rng.set_stream((batch_start + r) as u64 + 2);
                rngs.push(rng);
            }

            left.resize(b_len, ONE);
            left[..b_len].fill(ONE);

            for (site_idx, site) in self.sites.iter().enumerate() {
                let bl = site.bond_left;
                let br = site.bond_right;
                let width = 2 * br;
                w.resize(b_len * width, ZERO);
                gemm_nn_seq(
                    &mut w[..b_len * width],
                    &left[..b_len * bl],
                    &site.data,
                    b_len,
                    bl,
                    width,
                );
                next_left.resize(b_len * br, ZERO);
                let qubit = self.logical_for_site(site_idx);
                let q_word = qubit / 64;
                let q_mask = 1u64 << (qubit % 64);

                for (r, rng) in rngs.iter_mut().enumerate().take(b_len) {
                    let w_row = &w[r * width..(r + 1) * width];
                    let p0: f64 = w_row[..br].iter().map(Complex64::norm_sqr).sum();
                    let p1: f64 = w_row[br..width].iter().map(Complex64::norm_sqr).sum();
                    let total = p0 + p1;
                    let prob_one = if total > 0.0 {
                        (p1 / total).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let outcome = usize::from(rng.random::<f64>() < prob_one);
                    if outcome == 1 {
                        batch_words[r * words_per_shot + q_word] |= q_mask;
                    }
                    let chosen_p = if outcome == 0 { p0 } else { p1 };
                    let scale = 1.0 / chosen_p.max(NORM_CLAMP_MIN).sqrt();
                    let src = &w_row[outcome * br..(outcome + 1) * br];
                    let dst = &mut next_left[r * br..(r + 1) * br];
                    for (d, &val) in dst.iter_mut().zip(src) {
                        *d = val * scale;
                    }
                }
                std::mem::swap(left, next_left);
            }
        };

        #[cfg(feature = "parallel")]
        if num_shots >= MIN_SHOTS_FOR_PAR && num_shots > batch_size {
            samples
                .words_mut()
                .par_chunks_mut(batch_words_len)
                .enumerate()
                .for_each_init(
                    || {
                        (
                            Vec::with_capacity(batch_size * max_bond),
                            Vec::with_capacity(batch_size * max_bond),
                            Vec::with_capacity(batch_size * 2 * max_bond),
                            Vec::with_capacity(batch_size),
                        )
                    },
                    |(left, next_left, w, rngs), (batch_idx, batch_words)| {
                        sample_batch(batch_idx, batch_words, left, next_left, w, rngs);
                    },
                );
            return;
        }

        let mut left = Vec::with_capacity(batch_size * max_bond);
        let mut next_left = Vec::with_capacity(batch_size * max_bond);
        let mut w = Vec::with_capacity(batch_size * 2 * max_bond);
        let mut rngs = Vec::with_capacity(batch_size);
        for (batch_idx, batch_words) in samples.words_mut().chunks_mut(batch_words_len).enumerate()
        {
            sample_batch(
                batch_idx,
                batch_words,
                &mut left,
                &mut next_left,
                &mut w,
                &mut rngs,
            );
        }
    }

    /// Sample local Pauli shadow outcomes directly from a prepared MPS without
    /// cloning the chain. Moves the orthogonality center to site 0 once, then
    /// runs site-outer, shot-batch inner BLAS-3 `gemm_nn_seq` with per-snapshot
    /// Pauli basis folding and per-shot ChaCha8 substream determinism.
    pub(crate) fn sample_local_pauli_shadows(
        &mut self,
        basis_x: &[u64],
        basis_z: &[u64],
        num_snapshots: usize,
        seed: u64,
    ) -> crate::error::Result<Vec<u64>> {
        use crate::pauli::PauliAxis;

        let n = self.num_qubits;
        let n_words = n.div_ceil(64);
        let mut outcomes = vec![0u64; num_snapshots * n_words];
        if n == 0 || num_snapshots == 0 {
            return Ok(outcomes);
        }

        if self.center.is_some() {
            self.move_center(0);
        } else {
            self.establish_center(0);
        }
        let mut first = vec![ZERO; 2 * self.sites[0].bond_right];
        super::require_weight(self.site_conditional_weights_canonical(0, &[ONE], &mut first))?;

        let max_bond = self
            .sites
            .iter()
            .map(|site| site.bond_left.max(site.bond_right))
            .max()
            .unwrap_or(1);

        let batch_size = sampling_batch_size(num_snapshots, max_bond);
        let batch_words_len = batch_size * n_words;
        let shadow_seed = seed ^ 0x5A17_0001_u64;
        let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;

        let sample_batch = |batch_idx: usize,
                            batch_words: &mut [u64],
                            left: &mut Vec<Complex64>,
                            next_left: &mut Vec<Complex64>,
                            w: &mut Vec<Complex64>,
                            rngs: &mut Vec<ChaCha8Rng>| {
            let b_len = batch_words.len() / n_words;
            let batch_start = batch_idx * batch_size;
            rngs.clear();
            for r in 0..b_len {
                let mut rng = ChaCha8Rng::seed_from_u64(shadow_seed);
                rng.set_stream((batch_start + r) as u64 + 2);
                rngs.push(rng);
            }
            left.resize(b_len, ONE);
            left[..b_len].fill(ONE);

            for (site_idx, site) in self.sites.iter().enumerate() {
                let bl = site.bond_left;
                let br = site.bond_right;
                let width = 2 * br;
                w.resize(b_len * width, ZERO);
                gemm_nn_seq(
                    &mut w[..b_len * width],
                    &left[..b_len * bl],
                    &site.data,
                    b_len,
                    bl,
                    width,
                );
                next_left.resize(b_len * br, ZERO);
                let qubit = self.logical_for_site(site_idx);
                let q_word = qubit / 64;
                let q_mask = 1u64 << (qubit % 64);

                for (r, rng) in rngs.iter_mut().enumerate().take(b_len) {
                    let snap = batch_start + r;
                    let bx = (basis_x[snap * n_words + q_word] & q_mask) != 0;
                    let bz = (basis_z[snap * n_words + q_word] & q_mask) != 0;
                    let axis = match (bx, bz) {
                        (true, false) => PauliAxis::X,
                        (true, true) => PauliAxis::Y,
                        _ => PauliAxis::Z,
                    };

                    let w_row = &mut w[r * width..(r + 1) * width];
                    match axis {
                        PauliAxis::Z => {}
                        PauliAxis::X => {
                            let (w0, w1) = w_row.split_at_mut(br);
                            for (a, b) in w0.iter_mut().zip(w1.iter_mut()) {
                                let (a0, b0) = (*a, *b);
                                *a = (a0 + b0) * inv_sqrt2;
                                *b = (a0 - b0) * inv_sqrt2;
                            }
                        }
                        PauliAxis::Y => {
                            let (w0, w1) = w_row.split_at_mut(br);
                            for (a, b) in w0.iter_mut().zip(w1.iter_mut()) {
                                let (a0, b0) = (*a, *b);
                                let neg_i_b = Complex64::new(b0.im, -b0.re);
                                *a = (a0 + neg_i_b) * inv_sqrt2;
                                *b = (a0 - neg_i_b) * inv_sqrt2;
                            }
                        }
                    }

                    let p0: f64 = w_row[..br].iter().map(Complex64::norm_sqr).sum();
                    let p1: f64 = w_row[br..width].iter().map(Complex64::norm_sqr).sum();
                    let total = p0 + p1;
                    let prob_one = if total > 0.0 {
                        (p1 / total).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let outcome = usize::from(rng.random::<f64>() < prob_one);
                    if outcome == 1 {
                        batch_words[r * n_words + q_word] |= q_mask;
                    }
                    let chosen_p = if outcome == 0 { p0 } else { p1 };
                    let scale = 1.0 / chosen_p.max(NORM_CLAMP_MIN).sqrt();
                    let src = &w_row[outcome * br..(outcome + 1) * br];
                    let dst = &mut next_left[r * br..(r + 1) * br];
                    for (d, &val) in dst.iter_mut().zip(src) {
                        *d = val * scale;
                    }
                }
                std::mem::swap(left, next_left);
            }
        };

        #[cfg(feature = "parallel")]
        if num_snapshots >= MIN_SHOTS_FOR_PAR && num_snapshots > batch_size {
            outcomes
                .par_chunks_mut(batch_words_len)
                .enumerate()
                .for_each_init(
                    || {
                        (
                            Vec::with_capacity(batch_size * max_bond),
                            Vec::with_capacity(batch_size * max_bond),
                            Vec::with_capacity(batch_size * 2 * max_bond),
                            Vec::with_capacity(batch_size),
                        )
                    },
                    |(left, next_left, w, rngs), (batch_idx, batch_words)| {
                        sample_batch(batch_idx, batch_words, left, next_left, w, rngs);
                    },
                );
            return Ok(outcomes);
        }

        let mut left = Vec::with_capacity(batch_size * max_bond);
        let mut next_left = Vec::with_capacity(batch_size * max_bond);
        let mut w = Vec::with_capacity(batch_size * 2 * max_bond);
        let mut rngs = Vec::with_capacity(batch_size);
        for (batch_idx, batch_words) in outcomes.chunks_mut(batch_words_len).enumerate() {
            sample_batch(
                batch_idx,
                batch_words,
                &mut left,
                &mut next_left,
                &mut w,
                &mut rngs,
            );
        }

        Ok(outcomes)
    }

    /// Conditional outcome weights at `site`, given the boundary vector `left`
    /// that carries the bits already fixed to its left.
    ///
    /// Writes `w[i * bond_right + β] = Σ_α left[α] · A[α, i, β]` into `w` and
    /// returns the unnormalized weight of each outcome. The conditioned left
    /// environment is the rank-one `left[α]·conj(left[α'])`, which collapses
    /// the four-index contraction a general environment owes to `O(χ²)`.
    #[cfg(test)]
    pub(super) fn site_conditional_weights(
        &self,
        site: usize,
        left: &[Complex64],
        right: &[Complex64],
        w: &mut [Complex64],
    ) -> [f64; 2] {
        let t = &self.sites[site];
        let bl = t.bond_left;
        let br = t.bond_right;

        let w = &mut w[..2 * br];
        w.fill(ZERO);
        for (alpha, &l) in left[..bl].iter().enumerate() {
            if l == ZERO {
                continue;
            }
            let row = &t.data[alpha * (2 * br)..(alpha + 1) * (2 * br)];
            for (dst, &src) in w.iter_mut().zip(row) {
                *dst += l * src;
            }
        }

        let mut prob = [0.0f64; 2];
        for (i, prob_out) in prob.iter_mut().enumerate() {
            let wi = &w[i * br..(i + 1) * br];
            let mut acc = ZERO;
            for (beta, &w_beta) in wi.iter().enumerate() {
                if w_beta == ZERO {
                    continue;
                }
                let row = &right[beta * br..(beta + 1) * br];
                let inner: Complex64 = row.iter().zip(wi).map(|(&r, &v)| r * v.conj()).sum();
                acc += w_beta * inner;
            }
            *prob_out = acc.re;
        }
        prob
    }

    /// Contract site `site` against the right-side vector `src`, selecting
    /// physical index `bit`, into `dst` of length `bond_left`.
    #[inline(always)]
    fn contract_site_right(
        &self,
        site: usize,
        bit: usize,
        src: &[Complex64],
        dst: &mut [Complex64],
    ) {
        let t = &self.sites[site];
        debug_assert_eq!(src.len(), t.bond_right);
        debug_assert_eq!(dst.len(), t.bond_left);
        for (alpha, slot) in dst.iter_mut().enumerate() {
            let mut acc = ZERO;
            for (beta, &v) in src.iter().enumerate() {
                acc += t.data[t.idx(alpha, bit, beta)] * v;
            }
            *slot = acc;
        }
    }

    /// Depth-first expansion of the subtree below `depth`, writing one
    /// amplitude per leaf through `store`.
    ///
    /// Sites are consumed right to left, so `scratch[d]` holds the vector on
    /// the left bond of site `n - d` and the deepest level decides site 0.
    /// With an unpermuted layout that makes consecutive leaves differ in the
    /// lowest basis bit, so leaf writes run in address order.
    fn expand_subtree(
        &self,
        depth: usize,
        basis: usize,
        scratch: &mut [Vec<Complex64>],
        store: &mut impl FnMut(usize, Complex64),
    ) {
        let n = self.num_qubits;
        if depth == n {
            store(basis, scratch[n][0]);
            return;
        }
        let site = n - 1 - depth;
        let logical = self.site_to_logical[site];
        for bit in 0..2 {
            let (lo, hi) = scratch.split_at_mut(depth + 1);
            self.contract_site_right(site, bit, &lo[depth], &mut hi[0]);
            self.expand_subtree(depth + 1, basis | (bit << logical), scratch, store);
        }
    }

    /// Scratch stack for [`MpsBackend::expand_subtree`], one buffer per depth.
    fn expansion_scratch(&self) -> Vec<Vec<Complex64>> {
        let n = self.num_qubits;
        let mut scratch = Vec::with_capacity(n + 1);
        scratch.push(vec![ONE]);
        for depth in 1..=n {
            scratch.push(vec![ZERO; self.sites[n - depth].bond_left]);
        }
        scratch
    }

    /// Every `(basis prefix, left-bond vector)` pair at `depth`, in DFS order,
    /// grown from `root`.
    #[cfg(feature = "parallel")]
    fn expansion_prefixes(&self, depth: usize, root: Complex64) -> Vec<(usize, Vec<Complex64>)> {
        let mut scratch = self.expansion_scratch();
        scratch[0][0] = root;
        let mut out = Vec::with_capacity(1 << depth);
        self.collect_prefixes(0, depth, 0, &mut scratch, &mut out);
        out
    }

    #[cfg(feature = "parallel")]
    fn collect_prefixes(
        &self,
        depth: usize,
        stop: usize,
        basis: usize,
        scratch: &mut [Vec<Complex64>],
        out: &mut Vec<(usize, Vec<Complex64>)>,
    ) {
        if depth == stop {
            out.push((basis, scratch[depth].clone()));
            return;
        }
        let site = self.num_qubits - 1 - depth;
        let logical = self.site_to_logical[site];
        for bit in 0..2 {
            let (lo, hi) = scratch.split_at_mut(depth + 1);
            self.contract_site_right(site, bit, &lo[depth], &mut hi[0]);
            self.collect_prefixes(depth + 1, stop, basis | (bit << logical), scratch, out);
        }
    }

    /// Fill `out` with `convert(amplitude)` per basis index, sharing every
    /// prefix contraction across the `2^(n-k)` basis states below it.
    ///
    /// [`MpsBackend::chain_amplitude`] recomputes that prefix per amplitude and
    /// allocates once per site, so a dense fill costs `2^n * sum_k bl_k*br_k`
    /// against `sum_k 2^(k+1)*bl_k*br_k` here. The parallel split fixes the top
    /// `m` sites, whose basis-bit sets are disjoint across prefixes.
    ///
    /// The root vector carries `1/sqrt(⟨ψ|ψ⟩)`, so a truncated chain expands to
    /// the normalized state at no cost per leaf.
    pub(super) fn expand_dense<T: Copy + Send>(
        &self,
        out: &mut [T],
        convert: impl Fn(Complex64) -> T + Sync,
    ) {
        let root = self.normalized_root();
        #[cfg(feature = "parallel")]
        {
            let split = self
                .num_qubits
                .saturating_sub(MIN_LEAVES_PER_TASK_BITS)
                .min(MAX_SPLIT_BITS);
            if split > 0 {
                let ptr = SendMutPtr(out.as_mut_ptr());
                self.expansion_prefixes(split, root)
                    .into_par_iter()
                    .for_each(|(basis, vector)| {
                        let mut scratch = self.expansion_scratch();
                        scratch[split].copy_from_slice(&vector);
                        self.expand_subtree(split, basis, &mut scratch, &mut |idx, amp| {
                            // SAFETY: this task owns every basis index whose top
                            // `split` site bits match its prefix, and those sets
                            // partition the output, so no two tasks reach the
                            // same element.
                            unsafe { ptr.store(idx, convert(amp)) }
                        });
                    });
                return;
            }
        }

        let mut scratch = self.expansion_scratch();
        scratch[0][0] = root;
        self.expand_subtree(0, 0, &mut scratch, &mut |idx, amp| out[idx] = convert(amp));
    }

    /// A zero-norm chain keeps the unit root, the same guard
    /// [`Backend::pauli_expectations`](crate::backend::Backend::pauli_expectations)
    /// applies.
    fn normalized_root(&self) -> Complex64 {
        let norm = self.pauli_env_prefixes()[self.num_qubits][0].re;
        if norm > 0.0 {
            Complex64::new(1.0 / norm.sqrt(), 0.0)
        } else {
            ONE
        }
    }
}
