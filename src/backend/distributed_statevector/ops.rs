//! Distributed gate execution, sampling, expectations, and GPU synchronization.

use num_complex::Complex64;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::backend::Backend;
use crate::backend::statevector::StatevectorBackend;
use crate::circuit::Instruction;
use crate::error::{PrismError, Result};

pub(crate) const BACKEND_NAME: &str = "distributed_statevector";

/// Amplitudes per message when a rank-bit qubit's coherence is read in place, which
/// bounds the receive buffer a per-event noise read allocates (1 MiB).
use super::*;

impl DistributedStatevectorBackend {
    /// Seed the measurement stream the next `init` starts, so one backend can
    /// replay what a backend built from `seed` would draw.
    pub(crate) fn set_seed(&mut self, seed: u64) {
        self.seed = seed;
    }

    /// Return `local`'s error on every rank it failed on and a matching error on
    /// the rest, so a failure read from rank-local state, such as a limit each
    /// rank resolves for itself, stops every rank instead of leaving the others
    /// waiting at a collective the failed rank never enters. `fingerprint` folds
    /// the inputs the ranks must share, and a rank holding another value fails
    /// every rank the same way.
    ///
    /// Collective: one gather of two words per rank.
    pub(crate) fn fail_together(&self, fingerprint: u64, local: Result<()>) -> Result<()> {
        let words = self
            .context
            .comm()
            .allgather_u64(&[fingerprint, u64::from(local.is_err())]);
        let mut ranks = words.as_chunks::<2>().0.iter();
        if let Some(other) = ranks.clone().position(|w| w[0] != fingerprint) {
            return Err(self.unsupported(&format!(
                "the run on rank {} differs from rank {other}: every rank must run the \
                 same circuit, noise model, shot count, and seed",
                self.context.rank()
            )));
        }
        local?;
        match ranks.position(|w| w[1] != 0) {
            None => Ok(()),
            Some(failed) => Err(self.unsupported(&format!(
                "rank {failed} rejected the run, so every rank stops with it"
            ))),
        }
    }

    /// Propagate a local failure across all ranks so no peer enters a later
    /// collective alone.
    pub(crate) fn fail_together_local(&self, local: Result<()>) -> Result<()> {
        if self.context.size() <= 1 {
            return local;
        }
        let flags = self
            .context
            .comm()
            .allgather_u64(&[u64::from(local.is_err())]);
        local?;
        match flags.iter().position(|&failed| failed != 0) {
            None => Ok(()),
            Some(failed) => Err(self.unsupported(&format!(
                "rank {failed} rejected the run, so every rank stops with it"
            ))),
        }
    }

    pub(super) fn amplitudes_fingerprint(amplitudes: &[Complex64]) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::hash::DefaultHasher::new();
        amplitudes.len().hash(&mut hasher);
        for amp in amplitudes {
            amp.re.to_bits().hash(&mut hasher);
            amp.im.to_bits().hash(&mut hasher);
        }
        hasher.finish()
    }

    pub(super) fn fail_together_amplitudes(
        &self,
        fingerprint: u64,
        local: Result<()>,
    ) -> Result<()> {
        if self.context.size() <= 1 {
            return local;
        }
        let words = self
            .context
            .comm()
            .allgather_u64(&[fingerprint, u64::from(local.is_err())]);
        let chunks = words.as_chunks::<2>().0;
        local?;
        if let Some(failed) = chunks.iter().position(|w| w[1] != 0) {
            return Err(self.unsupported(&format!(
                "rank {failed} rejected the run, so every rank stops with it"
            )));
        }
        if let Some(other) = chunks.iter().position(|w| w[0] != fingerprint) {
            return Err(self.unsupported(&format!(
                "the initial state on rank {} differs from rank {other}: every rank must load \
                 the same start state",
                self.context.rank()
            )));
        }
        Ok(())
    }

    pub(super) fn tile_geometry_fingerprint(num_qubits: usize) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::hash::DefaultHasher::new();
        (
            crate::gates::multi_2q_tile_bits_for(num_qubits),
            crate::gates::multi_2q_low_bits(),
            crate::circuit::fusion::stage::stages_at(num_qubits, num_qubits),
        )
            .hash(&mut hasher);
        hasher.finish()
    }

    pub(super) fn check_agreement_words(
        &self,
        circuit_fp: u64,
        geometry_fp: u64,
        fused_fp: u64,
    ) -> Result<()> {
        let words = self
            .context
            .comm()
            .allgather_u64(&[circuit_fp, geometry_fp, fused_fp]);
        let chunks = words.as_chunks::<3>().0;
        if let Some(other) = chunks.iter().position(|w| w[0] != circuit_fp) {
            return Err(PrismError::BackendUnsupported {
                backend: BACKEND_NAME.to_string(),
                operation: format!(
                    "the circuit on rank {} differs from rank {other}: every rank enters every \
                     collective, so every rank must run the same circuit",
                    self.context.rank()
                ),
            });
        }
        if let Some(other) = chunks
            .iter()
            .position(|w| w[1] != geometry_fp || w[2] != fused_fp)
        {
            return Err(PrismError::BackendUnsupported {
                backend: BACKEND_NAME.to_string(),
                operation: format!(
                    "tile geometry on rank {} differs from rank {other}: ranks fused the same \
                     circuit differently; align PRISM_TILE_KB, PRISM_MULTI_2Q_TILE_BITS, \
                     PRISM_MULTI_2Q_LOW_BITS, PRISM_MIN_TILES_PER_CPU, and host cache or thread \
                     topology",
                    self.context.rank()
                ),
            });
        }
        Ok(())
    }

    /// Check unfused circuit and tile geometry agreement across ranks before save
    /// splitting, disarming the batch fallback check in `apply_instructions`.
    pub(crate) fn check_stream_agreement(
        &self,
        unfused: &[Instruction],
        fused: &[Instruction],
        num_qubits: usize,
    ) -> Result<()> {
        if !self.circuit_check_pending.replace(false) || self.context.size() <= 1 {
            return Ok(());
        }
        let circuit_fp = Self::debug_fingerprint(&unfused);
        let geometry_fp = Self::tile_geometry_fingerprint(num_qubits);
        let fused_fp = Self::debug_fingerprint(&fused);
        self.check_agreement_words(circuit_fp, geometry_fp, fused_fp)
    }

    /// Reinitialize shard amplitudes, RNG, and qubit map for the next shot on a
    /// held backend without repeating config or circuit agreement collectives.
    pub(crate) fn reset_for_shot(
        &mut self,
        num_qubits: usize,
        num_classical_bits: usize,
    ) -> Result<()> {
        let local_qubits = num_qubits - self.global_qubits;
        self.meas_rng = ChaCha8Rng::seed_from_u64(self.seed);
        self.exchange_messages = 0;
        self.exchange_amplitudes = 0;
        self.qubit_map.clear();
        self.qubit_map.extend(0..num_qubits);
        self.phys_map.clear();
        self.phys_map.extend(0..num_qubits);
        self.map_identity = true;
        self.last_used.fill(0);
        self.tick = 0;
        #[cfg(feature = "gpu")]
        if self.gpu_context.is_some() && self.context.rank() != 0 {
            return self.inner.init_gpu_zeros(local_qubits, num_classical_bits);
        }
        self.inner.init_unpinned(local_qubits, num_classical_bits)?;
        if self.context.rank() != 0
            && let Some(amp) = self.inner.state.get_mut(0)
        {
            *amp = Complex64::new(0.0, 0.0);
        }
        Ok(())
    }

    /// Number of `sendrecv` messages this rank has issued since `init`, gate and
    /// relabel exchanges only: the `&self` query paths cannot record theirs.
    pub fn exchange_messages(&self) -> u64 {
        self.exchange_messages
    }

    /// Total amplitudes this rank has sent across all exchanges since `init`.
    pub fn exchange_amplitudes(&self) -> u64 {
        self.exchange_amplitudes
    }

    /// Record a pairwise exchange of `amplitudes` for the cost counters.
    #[inline]
    pub(super) fn count_exchange(&mut self, amplitudes: usize) {
        self.exchange_messages += 1;
        self.exchange_amplitudes += amplitudes as u64;
    }

    /// Grow `recv` to at least `len` amplitudes. Never shrinks, so paths that
    /// alternate between chunk and slice lengths reuse one allocation and skip
    /// the refill.
    #[inline]
    pub(super) fn ensure_recv(&mut self, len: usize) {
        if self.recv.len() < len {
            self.recv.resize(len, Complex64::new(0.0, 0.0));
        }
    }

    /// `pack` counterpart of [`Self::ensure_recv`].
    #[inline]
    pub(super) fn ensure_pack(&mut self, len: usize) {
        if self.pack.len() < len {
            self.pack.resize(len, Complex64::new(0.0, 0.0));
        }
    }

    /// Exchange chunk rounded down to whole `2^block_bits` blocks, at least one
    /// block and at most `len`, so a tile holds complete pair blocks.
    #[inline]
    pub(super) fn block_chunk(&self, block_bits: usize, len: usize) -> usize {
        let block = 1usize << block_bits;
        ((self.exchange_chunk / block).max(1) * block).min(len)
    }

    /// Fingerprint of every setting the collective sequence assumes is shared.
    /// Rank id and rank count are excluded; they legitimately differ.
    pub(super) fn config_fingerprint(&self, num_qubits: usize, num_classical_bits: usize) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::hash::DefaultHasher::new();
        (
            self.seed,
            self.exchange_chunk,
            self.relabel,
            crate::distributed::min_local_qubits(),
            num_qubits,
            num_classical_bits,
        )
            .hash(&mut hasher);
        hasher.finish()
    }

    /// Fold an instruction stream, or any value ranks must share, into the value
    /// ranks compare.
    ///
    /// Hashes the `Debug` rendering rather than walking the structure. `Gate`
    /// has variants carrying dense matrices and no fingerprint of its own, and
    /// `f64`'s `Debug` round-trips, so ranks differing in any field of any
    /// instruction hash differently and a new variant is covered without being
    /// listed here. Runs once per multi-rank run, not per gate.
    pub(crate) fn debug_fingerprint(value: &dyn std::fmt::Debug) -> u64 {
        use std::fmt::Write as _;
        use std::hash::Hasher;

        struct HashSink<'a>(&'a mut std::hash::DefaultHasher);
        impl std::fmt::Write for HashSink<'_> {
            fn write_str(&mut self, s: &str) -> std::fmt::Result {
                self.0.write(s.as_bytes());
                Ok(())
            }
        }

        let mut hasher = std::hash::DefaultHasher::new();
        let _ = write!(HashSink(&mut hasher), "{value:?}");
        hasher.finish()
    }

    /// Reject a run whose ranks were handed different circuits.
    ///
    /// [`Self::check_config_agreement`] compares seed, register shape, and the
    /// tuning knobs, all of which two ranks can agree on while still executing
    /// different gate streams. That desynchronizes the exchange sequence and
    /// hangs the job at the first collective the two streams disagree about.
    ///
    /// One collective, on the first instruction batch of a run. It cannot catch
    /// a rank that never reaches the run at all: that one hangs in this
    /// allgather instead of a later one.
    pub(super) fn check_circuit_agreement(&self, instructions: &[Instruction]) -> Result<()> {
        let local = Self::debug_fingerprint(&instructions);
        let all = self.context.comm().allgather_u64(&[local]);
        match all.iter().position(|&other| other != local) {
            None => Ok(()),
            Some(other) => Err(PrismError::BackendUnsupported {
                backend: BACKEND_NAME.to_string(),
                operation: format!(
                    "the circuit on rank {} differs from rank {other}: every rank enters every \
                     collective, so every rank must run the same circuit",
                    self.context.rank()
                ),
            }),
        }
    }

    /// Reject a run whose ranks disagree about anything the collective sequence
    /// depends on.
    ///
    /// Without this the mismatch surfaces as a hang (a diverging collective
    /// order) or as silently wrong amplitudes (measurement branches drawn from
    /// different seeds), both far from the setting that caused them.
    pub(super) fn check_config_agreement(
        &self,
        num_qubits: usize,
        num_classical_bits: usize,
    ) -> Result<()> {
        let local = self.config_fingerprint(num_qubits, num_classical_bits);
        let all = self.context.comm().allgather_u64(&[local]);
        match all.iter().position(|&other| other != local) {
            None => Ok(()),
            Some(other) => Err(PrismError::BackendUnsupported {
                backend: BACKEND_NAME.to_string(),
                operation: format!(
                    "configuration on rank {} differs from rank {other}: seed, relabel mode, \
                     exchange chunk, local qubit floor, and register shape must be identical \
                     on every rank",
                    self.context.rank()
                ),
            }),
        }
    }

    /// Shared prologue of `init` and `init_from_amplitudes`: agree the register
    /// shape across ranks, check the rank count against it, and reset the qubit
    /// map to the identity. Returns the local qubit count for the shard the
    /// caller loads next.
    pub(super) fn prepare_shard(
        &mut self,
        num_qubits: usize,
        num_classical_bits: usize,
    ) -> Result<usize> {
        let size = self.context.size();
        // Before the local validations: those read `num_qubits`, so ranks given
        // different circuits could disagree about whether to reject and leave
        // one side alone at the next collective.
        if size > 1 {
            self.check_config_agreement(num_qubits, num_classical_bits)?;
        }
        self.circuit_check_pending.set(true);
        if !size.is_power_of_two() {
            return Err(PrismError::BackendUnsupported {
                backend: BACKEND_NAME.to_string(),
                operation: format!("rank count {size} is not a power of two"),
            });
        }
        let p = size.trailing_zeros() as usize;
        let min_local = crate::distributed::min_local_qubits();
        if size > 1 && num_qubits < p + min_local {
            return Err(PrismError::BackendUnsupported {
                backend: BACKEND_NAME.to_string(),
                operation: format!(
                    "{num_qubits} qubits across {size} ranks leaves fewer than \
                     {min_local} local qubits per rank"
                ),
            });
        }

        self.num_qubits = num_qubits;
        self.global_qubits = p;
        self.meas_rng = ChaCha8Rng::seed_from_u64(self.seed);
        self.exchange_messages = 0;
        self.exchange_amplitudes = 0;
        self.qubit_map = (0..num_qubits).collect();
        self.phys_map = (0..num_qubits).collect();
        self.map_identity = true;
        self.last_used = vec![0; num_qubits];
        self.tick = 0;
        Ok(num_qubits - p)
    }

    /// Sample `num_shots` basis state indices across ranks without gathering the
    /// full probability distribution on one host.
    ///
    /// Collective: every rank must call this with identical `num_shots` and `seed`.
    pub fn sample_state_indices(&mut self, num_shots: usize, seed: u64) -> Result<Vec<u64>> {
        self.sample_state_indices_impl(num_shots, seed)
    }

    /// Raw shard amplitudes on the host (borrowing on CPU, downloading on GPU).
    pub(super) fn shard_host_cow(&self) -> Result<std::borrow::Cow<'_, [Complex64]>> {
        #[cfg(feature = "gpu")]
        if self.is_on_gpu() {
            return Ok(std::borrow::Cow::Owned(self.download_raw_gpu_shard()?));
        }
        Ok(std::borrow::Cow::Borrowed(self.inner.state.as_slice()))
    }

    /// Evaluate Pauli expectations from pre-validated circuit-qubit `(xmask, zmask, num_y)`
    /// tuples, grouping terms by partner rank so each distinct non-zero `partner_bits`
    /// exchanges this rank's slice at most once.
    ///
    /// Collective: every rank must call it with identical `masks`.
    pub(crate) fn pauli_expectations_from_masks(
        &self,
        masks: &[(usize, usize, u32)],
    ) -> Result<Vec<f64>> {
        if masks.is_empty() {
            return Ok(Vec::new());
        }
        let comm = self.context.comm();
        let rank = self.context.rank();
        let local_qubits = self.local_qubits();
        let local_mask = (1usize << local_qubits) - 1;

        type RemoteTerm = (usize, usize, usize, u32, bool);
        let mut local_indices = Vec::new();
        let mut local_masks = Vec::new();
        let mut local_flips = Vec::new();
        let mut remote_groups: std::collections::BTreeMap<usize, Vec<RemoteTerm>> =
            std::collections::BTreeMap::new();

        for (idx, &(xmask, zmask, num_y)) in masks.iter().enumerate() {
            let xphys = self.to_physical_mask(xmask);
            let zphys = self.to_physical_mask(zmask);
            let (xlocal, zlocal) = (xphys & local_mask, zphys & local_mask);
            let partner_bits = xphys >> local_qubits;
            let flip = ((rank & (zphys >> local_qubits)).count_ones() & 1) == 1;
            if partner_bits == 0 {
                local_indices.push(idx);
                local_masks.push((xlocal, zlocal, num_y));
                local_flips.push(flip);
            } else {
                remote_groups
                    .entry(partner_bits)
                    .or_default()
                    .push((idx, xlocal, zlocal, num_y, flip));
            }
        }

        let stride = 1 + masks.len();
        let mut partials = vec![0.0f64; stride];

        #[cfg(feature = "gpu")]
        if remote_groups.is_empty() && self.is_on_gpu() {
            let request: Vec<(u64, u64)> = local_masks
                .iter()
                .map(|&(xl, zl, _)| (xl as u64, zl as u64))
                .chain(std::iter::once((0, 0)))
                .collect();
            let sums = self
                .inner
                .gpu_pauli_sums(&request)
                .expect("gpu_pauli_sums on GPU shard")?;
            partials[0] = sums[local_masks.len()].re;
            for (((&orig_idx, &(_, _, num_y)), &flip), sum) in local_indices
                .iter()
                .zip(local_masks.iter())
                .zip(local_flips.iter())
                .zip(sums.iter())
            {
                let raw = (*sum * crate::observable::i_pow(num_y)).re;
                partials[1 + orig_idx] = if flip { -raw } else { raw };
            }
            let gathered = comm.allgather_f64(&partials);
            let mut totals = vec![0.0f64; stride];
            for chunk in gathered.chunks_exact(stride) {
                for (total, &part) in totals.iter_mut().zip(chunk) {
                    *total += part;
                }
            }
            let norm = totals[0];
            return Ok(totals[1..]
                .iter()
                .map(|&total| if norm == 0.0 { 0.0 } else { total / norm })
                .collect());
        }

        let state_cow = self.shard_host_cow()?;
        let state = state_cow.as_ref();
        let tile = 1usize << self.exchange_chunk.min(state.len()).ilog2();
        let tile_mask = tile - 1;
        if local_masks.is_empty() {
            partials[0] = crate::backend::state_norm_sqr(state);
        } else {
            let (local_vals, norm) =
                crate::backend::pauli_eval::pauli_expectation_partials(state, &local_masks);
            partials[0] = norm;
            for ((&orig_idx, raw), &flip) in
                local_indices.iter().zip(local_vals).zip(local_flips.iter())
            {
                partials[1 + orig_idx] = if flip { -raw } else { raw };
            }
        }

        let mut recv: Vec<Complex64> = Vec::new();
        for (partner_bits, group) in remote_groups {
            let partner = rank ^ partner_bits;
            let first_xhigh = group[0].1 & !tile_mask;
            let uniform_xhigh = group
                .iter()
                .all(|&(_, xl, _, _, _)| (xl & !tile_mask) == first_xhigh);

            if tile == state.len() {
                recv.resize(state.len(), Complex64::new(0.0, 0.0));
                comm.sendrecv_c64(partner, state, &mut recv[..state.len()]);
                let group_masks: Vec<(usize, usize, u32)> = group
                    .iter()
                    .map(|&(_, xl, zl, ny, _)| (xl, zl, ny))
                    .collect();
                let sandwiches = crate::backend::pauli_eval::pauli_sandwiches_from_masks(
                    &recv[..state.len()],
                    state,
                    &group_masks,
                );
                for (&(orig_idx, _, _, _, flip), sandwich) in group.iter().zip(sandwiches) {
                    partials[1 + orig_idx] = if flip { -sandwich.re } else { sandwich.re };
                }
            } else if uniform_xhigh {
                // Every term in this partner group reads the same partner tile `base ^ first_xhigh`,
                // so the exchange streams in a single `tile`-sized buffer without growing `recv`.
                recv.resize(tile, Complex64::new(0.0, 0.0));
                let tile_masks: Vec<(usize, usize, u32)> = group
                    .iter()
                    .map(|&(_, xl, zl, ny, _)| (xl & tile_mask, zl & tile_mask, ny))
                    .collect();
                let mut sums = vec![Complex64::new(0.0, 0.0); group.len()];
                for base in (0..state.len()).step_by(tile) {
                    let src = base ^ first_xhigh;
                    comm.sendrecv_c64(partner, &state[src..src + tile], &mut recv[..tile]);
                    let parts = crate::backend::pauli_eval::pauli_sandwiches_from_masks(
                        &recv[..tile],
                        &state[base..base + tile],
                        &tile_masks,
                    );
                    for ((sum, part), &(_, _, zl, _, _)) in
                        sums.iter_mut().zip(parts).zip(group.iter())
                    {
                        if (base & zl).count_ones() & 1 == 1 {
                            *sum -= part;
                        } else {
                            *sum += part;
                        }
                    }
                }
                for (&(orig_idx, _, _, _, flip), sum) in group.iter().zip(sums) {
                    partials[1 + orig_idx] = if flip { -sum.re } else { sum.re };
                }
            } else {
                // Terms need distinct partner tiles; assemble the partner slice in chunked
                // messages so every transfer respects `exchange_chunk` while still moving
                // the slice only once for this partner rank.
                recv.resize(state.len(), Complex64::new(0.0, 0.0));
                for base in (0..state.len()).step_by(tile) {
                    comm.sendrecv_c64(
                        partner,
                        &state[base..base + tile],
                        &mut recv[base..base + tile],
                    );
                }
                let group_masks: Vec<(usize, usize, u32)> = group
                    .iter()
                    .map(|&(_, xl, zl, ny, _)| (xl, zl, ny))
                    .collect();
                let sandwiches = crate::backend::pauli_eval::pauli_sandwiches_from_masks(
                    &recv[..state.len()],
                    state,
                    &group_masks,
                );
                for (&(orig_idx, _, _, _, flip), sandwich) in group.iter().zip(sandwiches) {
                    partials[1 + orig_idx] = if flip { -sandwich.re } else { sandwich.re };
                }
            }
        }

        let gathered = comm.allgather_f64(&partials);
        let mut totals = vec![0.0f64; stride];
        for chunk in gathered.chunks_exact(stride) {
            for (total, &part) in totals.iter_mut().zip(chunk) {
                *total += part;
            }
        }
        let norm = totals[0];
        Ok(totals[1..]
            .iter()
            .map(|&total| if norm == 0.0 { 0.0 } else { total / norm })
            .collect())
    }

    /// Compute this rank's shard of `H |psi>` for a weighted Pauli sum, exchanging
    /// each distinct partner rank's slice at most once in deterministic order.
    ///
    /// Collective: every rank must call it with identical `terms`.
    pub(super) fn apply_pauli_sum_with_state(
        &self,
        state: &[Complex64],
        terms: &[(f64, (usize, usize, u32))],
    ) -> Vec<Complex64> {
        let mut out = vec![Complex64::new(0.0, 0.0); state.len()];
        if terms.is_empty() {
            return out;
        }
        let comm = self.context.comm();
        let rank = self.context.rank();
        let local_qubits = self.local_qubits();
        let local_mask = (1usize << local_qubits) - 1;
        let tile = 1usize << self.exchange_chunk.min(state.len()).ilog2();

        type WeightedMask = (f64, (usize, usize, u32));
        let mut by_partner: std::collections::BTreeMap<usize, Vec<WeightedMask>> =
            std::collections::BTreeMap::new();
        for &(c, (xmask, zmask, num_y)) in terms {
            let xphys = self.to_physical_mask(xmask);
            let zphys = self.to_physical_mask(zmask);
            let (xlocal, zlocal) = (xphys & local_mask, zphys & local_mask);
            let partner_bits = xphys >> local_qubits;
            let zglobal = zphys >> local_qubits;
            let source_rank = rank ^ partner_bits;
            let signed_c = if (source_rank & zglobal).count_ones() & 1 == 1 {
                -c
            } else {
                c
            };
            by_partner
                .entry(partner_bits)
                .or_default()
                .push((signed_c, (xlocal, zlocal, num_y)));
        }

        if let Some(local_terms) = by_partner.remove(&0) {
            let table = crate::observable::OperatorTable::new(&local_terms);
            crate::backend::pauli_eval::accumulate_operator_into(state, &mut out, &table);
        }

        let mut recv: Vec<Complex64> = Vec::new();
        for (partner_bits, group_terms) in by_partner {
            let partner = rank ^ partner_bits;
            recv.resize(state.len(), Complex64::new(0.0, 0.0));
            for base in (0..state.len()).step_by(tile) {
                comm.sendrecv_c64(
                    partner,
                    &state[base..base + tile],
                    &mut recv[base..base + tile],
                );
            }
            let table = crate::observable::OperatorTable::new(&group_terms);
            crate::backend::pauli_eval::accumulate_operator_into(
                &recv[..state.len()],
                &mut out,
                &table,
            );
        }
        out
    }

    /// `(<H>, <H^2>)` of a weighted Pauli sum on the distributed state in one
    /// pass without expanding `H^2`.
    ///
    /// Collective: every rank must call it with identical `terms`.
    pub(crate) fn operator_moments(
        &self,
        terms: &[(f64, (usize, usize, u32))],
    ) -> Result<(f64, f64)> {
        if terms.is_empty() {
            return Ok((0.0, 0.0));
        }
        let comm = self.context.comm();
        let rank = self.context.rank();
        let local_qubits = self.local_qubits();
        let local_mask = (1usize << local_qubits) - 1;

        let all_local = terms
            .iter()
            .all(|&(_, (xmask, _, _))| (self.to_physical_mask(xmask) >> local_qubits) == 0);
        #[cfg(feature = "gpu")]
        if self.is_single_rank() && all_local && self.is_on_gpu() {
            let local_terms: Vec<(f64, (usize, usize, u32))> = terms
                .iter()
                .map(|&(c, (xmask, zmask, num_y))| {
                    let xphys = self.to_physical_mask(xmask);
                    let zphys = self.to_physical_mask(zmask);
                    (c, (xphys & local_mask, zphys & local_mask, num_y))
                })
                .collect();
            let table = crate::observable::OperatorTable::new(&local_terms);
            return self.inner.operator_moments(&table);
        }
        let state_cow = self.shard_host_cow()?;
        let state = state_cow.as_ref();
        let (s0, s1, s2) = if all_local {
            let local_terms: Vec<(f64, (usize, usize, u32))> = terms
                .iter()
                .map(|&(c, (xmask, zmask, num_y))| {
                    let xphys = self.to_physical_mask(xmask);
                    let zphys = self.to_physical_mask(zmask);
                    let zglobal = zphys >> local_qubits;
                    let signed_c = if (rank & zglobal).count_ones() & 1 == 1 {
                        -c
                    } else {
                        c
                    };
                    (signed_c, (xphys & local_mask, zphys & local_mask, num_y))
                })
                .collect();
            let table = crate::observable::OperatorTable::new(&local_terms);
            crate::backend::pauli_eval::operator_moment_partials(state, &table)
        } else {
            let applied = self.apply_pauli_sum_with_state(state, terms);
            crate::backend::pauli_eval::moment_partials_with_applied(state, &applied)
        };

        let gathered = comm.allgather_f64(&[s0, s1, s2]);
        let mut total = [0.0f64; 3];
        for chunk in gathered.as_chunks::<3>().0 {
            total[0] += chunk[0];
            total[1] += chunk[1];
            total[2] += chunk[2];
        }
        if total[0] == 0.0 {
            Ok((0.0, 0.0))
        } else {
            Ok((total[1] / total[0], total[2] / total[0]))
        }
    }

    /// Build a sibling backend holding `shard` with the exact same physical
    /// qubit map, relabeling state, and exchange settings as `self`, so forward
    /// and adjoint states stay in lockstep across inverse instruction batches.
    pub(crate) fn clone_with_shard(&self, shard: Vec<Complex64>) -> Result<Self> {
        let inner = StatevectorBackend::with_limits(self.seed, &self.inner.limits);
        #[cfg(feature = "gpu")]
        let mut inner = match self.gpu_context.as_ref() {
            Some(gpu) => inner.with_gpu(gpu.clone()),
            None => inner,
        };
        #[cfg(not(feature = "gpu"))]
        let mut inner = inner;
        let ready = inner.init_from_state(shard, self.inner.classical_results().len());
        self.fail_together_local(ready)?;
        Ok(Self {
            context: self.context.clone(),
            inner,
            num_qubits: self.num_qubits,
            global_qubits: self.global_qubits,
            recv: Vec::new(),
            seed: self.seed,
            exchange_chunk: self.exchange_chunk,
            exchange_messages: 0,
            exchange_amplitudes: 0,
            meas_rng: self.meas_rng.clone(),
            qubit_map: self.qubit_map.clone(),
            phys_map: self.phys_map.clone(),
            map_identity: self.map_identity,
            relabel: self.relabel,
            last_used: self.last_used.clone(),
            tick: self.tick,
            pack: Vec::new(),
            circuit_check_pending: std::cell::Cell::new(false),
            #[cfg(feature = "gpu")]
            gpu_context: self.gpu_context.clone(),
            #[cfg(feature = "gpu")]
            gpu_recv: None,
            #[cfg(feature = "gpu")]
            gpu_stage: gpu_shard::GpuStageBuffers::default(),
        })
    }

    /// Compute `<H>` and this rank's shard of `|lambda> = H |phi>` for adjoint
    /// backpropagation, exchanging each distinct partner slice at most once.
    ///
    /// Collective: every rank must call it with identical `terms`.
    pub(crate) fn expectation_value_and_lambda_shard(
        &self,
        terms: &[(f64, (usize, usize, u32))],
    ) -> Result<(f64, Vec<Complex64>)> {
        let state_cow = self.shard_host_cow()?;
        let state = state_cow.as_ref();
        let lambda_shard = self.apply_pauli_sum_with_state(state, terms);
        let (local_norm, local_val, _) =
            crate::backend::pauli_eval::moment_partials_with_applied(state, &lambda_shard);
        let gathered = self.context.comm().allgather_f64(&[local_norm, local_val]);
        let mut total_norm = 0.0;
        let mut total_val = 0.0;
        for pair in gathered.as_chunks::<2>().0 {
            total_norm += pair[0];
            total_val += pair[1];
        }
        let value = if total_norm == 0.0 {
            0.0
        } else {
            total_val / total_norm
        };
        Ok((value, lambda_shard))
    }

    /// Imaginary parts `Im <lambda | P_m | phi>` for every generator mask in
    /// `masks`, grouping by partner rank in ascending order so `lambda`'s slice
    /// is exchanged at most once per distinct partner rank.
    ///
    /// `lambda` and `phi` must share the same physical qubit map and rank split.
    /// Collective: every rank must call it with identical `masks`.
    pub(crate) fn pauli_sandwiches_im(
        lambda: &Self,
        phi: &Self,
        masks: &[(usize, usize, u32)],
    ) -> Result<Vec<f64>> {
        debug_assert_eq!(lambda.qubit_map, phi.qubit_map);
        debug_assert_eq!(lambda.local_qubits(), phi.local_qubits());
        if masks.is_empty() {
            return Ok(Vec::new());
        }
        let comm = phi.context.comm();
        let rank = phi.context.rank();
        let local_qubits = phi.local_qubits();
        let local_mask = (1usize << local_qubits) - 1;
        let phi_cow = phi.shard_host_cow()?;
        let lam_cow = lambda.shard_host_cow()?;
        let phi_state = phi_cow.as_ref();
        let lam_state = lam_cow.as_ref();
        let tile = 1usize << phi.exchange_chunk.min(phi_state.len()).ilog2();
        let tile_mask = tile - 1;

        type RemoteTerm = (usize, usize, usize, u32, bool);
        let mut local_indices = Vec::new();
        let mut local_masks = Vec::new();
        let mut local_flips = Vec::new();
        let mut remote_groups: std::collections::BTreeMap<usize, Vec<RemoteTerm>> =
            std::collections::BTreeMap::new();

        for (idx, &(xmask, zmask, num_y)) in masks.iter().enumerate() {
            let xphys = phi.to_physical_mask(xmask);
            let zphys = phi.to_physical_mask(zmask);
            let (xlocal, zlocal) = (xphys & local_mask, zphys & local_mask);
            let partner_bits = xphys >> local_qubits;
            let flip = ((rank & (zphys >> local_qubits)).count_ones() & 1) == 1;
            if partner_bits == 0 {
                local_indices.push(idx);
                local_masks.push((xlocal, zlocal, num_y));
                local_flips.push(flip);
            } else {
                remote_groups
                    .entry(partner_bits)
                    .or_default()
                    .push((idx, xlocal, zlocal, num_y, flip));
            }
        }

        let mut partials = vec![0.0f64; masks.len()];
        if !local_masks.is_empty() {
            let local_vals = crate::backend::pauli_eval::pauli_sandwiches_from_masks(
                lam_state,
                phi_state,
                &local_masks,
            );
            for ((&orig_idx, val), &flip) in
                local_indices.iter().zip(local_vals).zip(local_flips.iter())
            {
                partials[orig_idx] = if flip { -val.im } else { val.im };
            }
        }

        let mut recv: Vec<Complex64> = Vec::new();
        for (partner_bits, group) in remote_groups {
            let partner = rank ^ partner_bits;
            let first_xhigh = group[0].1 & !tile_mask;
            let uniform_xhigh = group
                .iter()
                .all(|&(_, xl, _, _, _)| (xl & !tile_mask) == first_xhigh);

            if tile == phi_state.len() {
                recv.resize(lam_state.len(), Complex64::new(0.0, 0.0));
                comm.sendrecv_c64(partner, lam_state, &mut recv[..lam_state.len()]);
                let group_masks: Vec<(usize, usize, u32)> = group
                    .iter()
                    .map(|&(_, xl, zl, ny, _)| (xl, zl, ny))
                    .collect();
                let sandwiches = crate::backend::pauli_eval::pauli_sandwiches_from_masks(
                    &recv[..lam_state.len()],
                    phi_state,
                    &group_masks,
                );
                for (&(orig_idx, _, _, _, flip), sandwich) in group.iter().zip(sandwiches) {
                    partials[orig_idx] = if flip { -sandwich.im } else { sandwich.im };
                }
            } else if uniform_xhigh {
                recv.resize(tile, Complex64::new(0.0, 0.0));
                let tile_masks: Vec<(usize, usize, u32)> = group
                    .iter()
                    .map(|&(_, xl, zl, ny, _)| (xl & tile_mask, zl & tile_mask, ny))
                    .collect();
                let mut sums = vec![Complex64::new(0.0, 0.0); group.len()];
                for base in (0..phi_state.len()).step_by(tile) {
                    let src = base ^ first_xhigh;
                    comm.sendrecv_c64(partner, &lam_state[src..src + tile], &mut recv[..tile]);
                    let parts = crate::backend::pauli_eval::pauli_sandwiches_from_masks(
                        &recv[..tile],
                        &phi_state[base..base + tile],
                        &tile_masks,
                    );
                    for ((sum, part), &(_, _, zl, _, _)) in
                        sums.iter_mut().zip(parts).zip(group.iter())
                    {
                        if (base & zl).count_ones() & 1 == 1 {
                            *sum -= part;
                        } else {
                            *sum += part;
                        }
                    }
                }
                for (&(orig_idx, _, _, _, flip), sum) in group.iter().zip(sums) {
                    partials[orig_idx] = if flip { -sum.im } else { sum.im };
                }
            } else {
                recv.resize(lam_state.len(), Complex64::new(0.0, 0.0));
                for base in (0..lam_state.len()).step_by(tile) {
                    comm.sendrecv_c64(
                        partner,
                        &lam_state[base..base + tile],
                        &mut recv[base..base + tile],
                    );
                }
                let group_masks: Vec<(usize, usize, u32)> = group
                    .iter()
                    .map(|&(_, xl, zl, ny, _)| (xl, zl, ny))
                    .collect();
                let sandwiches = crate::backend::pauli_eval::pauli_sandwiches_from_masks(
                    &recv[..lam_state.len()],
                    phi_state,
                    &group_masks,
                );
                for (&(orig_idx, _, _, _, flip), sandwich) in group.iter().zip(sandwiches) {
                    partials[orig_idx] = if flip { -sandwich.im } else { sandwich.im };
                }
            }
        }

        let stride = masks.len();
        let gathered = comm.allgather_f64(&partials);
        let mut totals = vec![0.0f64; stride];
        for chunk in gathered.chunks_exact(stride) {
            for (total, &part) in totals.iter_mut().zip(chunk) {
                *total += part;
            }
        }
        Ok(totals)
    }

    /// Apply a one qubit gate whose target is stored in the rank id.
    ///
    /// Exchange with the partner rank, then write this rank's half of the 2x2
    /// result. The combine is elementwise, so the exchange is tiled in chunks of
    /// [`crate::distributed::exchange_chunk`] amplitudes, bounding the receive
    /// buffer to one chunk instead of a full slice copy.
    pub(super) fn unsupported(&self, operation: &str) -> PrismError {
        PrismError::BackendUnsupported {
            backend: BACKEND_NAME.to_string(),
            operation: operation.to_string(),
        }
    }
}
