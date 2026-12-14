//! Distributed state vector backend.
//!
//! Splits the `2^n` amplitude vector across `P = 2^p` ranks. The low `n - p`
//! qubits index the local slice. The top `p` qubits select the rank. Each rank
//! stores `2^(n - p)` amplitudes in an inner [`StatevectorBackend`].
//!
//! # Memory layout
//!
//! Global index: `rank * 2^(n - p) + local_index`. If `q < n - p`, qubit `q` is
//! bit `q` of `local_index`; otherwise it is bit `q - (n - p)` of the rank id.
//! Qubit 0 is the least significant bit. `|0...0>` is index 0 on rank 0.
//!
//! # Gate support
//!
//! Implemented: local gates, rank bit one qubit gates, two qubit gates, controlled
//! gates across rank bits, `probabilities`, and `export_statevector`. A global
//! control is constant on a rank, so it gates the whole slice with no
//! communication. Diagonal controlled gates never communicate. With one rank
//! ([`SerialComm`](crate::distributed::SerialComm)), every qubit is local.
//!
//! Fusion runs in every mode. Local fused gates dispatch to the inner SIMD
//! kernels. Fused or batched gates that span rank bits are decomposed into the
//! paths above. A general two qubit gate over one global qubit needs one
//! pairwise exchange; over two global qubits it runs a two step butterfly
//! across the group of four ranks that share the other rank bits.
//!
//! Once a rank resolves its global qubit bits, the remaining gate is local and
//! dispatches to the inner backend. The only manual amplitude loops combine the
//! received buffers after communication.
//!
//! Measurement, reset, and classical conditionals are supported. Measurement
//! probabilities gather one scalar per rank and sum in rank order. Each rank uses the
//! same seeded RNG, so ranks agree without exchanging the draw. Reset runs one
//! trajectory of the reset channel, as [`Backend::reset`] specifies: sample the
//! outcome, collapse onto it, and apply X when it is 1.
//!
//! Per-qubit probabilities, Pauli expectation values, and reduced density
//! matrices answer from rank-local sums plus one reduction, at any register
//! width. A reduced density matrix relabels its kept qubits into local
//! positions first; one wider than the local slice reads the gathered state
//! instead. `probabilities` and `export_statevector` are the other queries that
//! gather, so they carry the dense output cap; `Simulate::run` rejects a
//! beyond-cap register before the run rather than returning no distribution
//! after it.
//!
//! # When to prefer this backend
//!
//! - Amplitude vectors too large for one host, split across MPI ranks.
//!   Requested via `BackendKind::StatevectorDistributed`; Auto never selects it.
//! - Evaluating qubit routing strategies through the exchange counters, on one
//!   host via the serial or loopback transports.
//!
//! # When NOT to use this backend
//!
//! - Circuits that fit one host; the inner statevector backend does the same
//!   work without collectives.
//! - Many noisy shots of a circuit that fits one host. Trajectories here run one
//!   shot at a time across every rank, where the host engine spreads shots over
//!   threads and shares Pauli error prefixes between them.
//!
//! # Qubit relabeling
//!
//! At more than one rank the backend keeps a circuit-to-physical qubit map
//! (on by default, see [`crate::distributed::relabel_enabled`]). SWAP becomes a
//! map update: no amplitudes move and no rank communicates, at any local or
//! global split. Before a gate applies non-diagonal action to a qubit in a rank
//! bit position, the qubit is relabeled into a local position by exchanging the
//! half slice whose local bit differs from the rank bit, evicting the least
//! recently used local qubit. The gate and every later gate on that qubit then
//! run on the inner SIMD kernels with no further communication, until the qubit
//! is evicted again. Diagonal action and control bits stay free on global
//! qubits, so they never trigger a relabel.
//!
//! Gate targets and the qubit indices inside batched gate data (`MultiFused`,
//! `Multi2q`, `BatchPhase`, `BatchRzz`, `DiagonalBatch`) are translated through
//! the map at apply time. `probabilities` and `export_statevector` reorder the
//! gathered vector back to circuit qubit order; measurement, reset, and
//! `qubit_probability` translate the qubit index. The direct per-gate exchange
//! paths remain for relabeling disabled and for instructions whose qubits
//! cannot all be made local (no eviction victim).
//!
//! Relabeling wins whenever gate activity has qubit locality: SWAP networks,
//! repeated gates on the same qubits, and working sets that fit the local
//! positions. A cyclic scan, a gate wall over more hot qubits than local
//! positions repeated layer after layer, defeats least recently used eviction,
//! so `apply_instructions` plans ahead: it cuts the stream into windows whose
//! non-diagonal targets fit the local positions, relabels each window's
//! global targets before its first gate, and evicts the local qubits whose
//! next required use is furthest away. Gates inside a window then dispatch
//! locally. A gate applied on its own through `apply` keeps the per-gate
//! relabel with least recently used eviction. `PRISM_DIST_RELABEL=0` restores
//! direct exchange.
//!
//! # Communication cost
//!
//! Only gates that are not diagonal and touch a global target communicate. With
//! relabeling, a global SWAP costs nothing and the first non-diagonal gate on a
//! global qubit costs a half-slice relabel exchange that also makes later gates
//! on that qubit local. On the direct paths, a global one qubit gate, or a two
//! qubit gate over one global qubit, costs one pairwise exchange of the local
//! slice; a two qubit gate over two global qubits costs two, one per rank bit.
//! Every direct exchange and the relabel exchange are tiled by
//! [`crate::distributed::exchange_chunk`], which bounds the transfer buffers.
//!
//! [`DistributedStatevectorBackend::exchange_messages`] and
//! [`DistributedStatevectorBackend::exchange_amplitudes`] expose rank local
//! communication volume. Use these counters to evaluate qubit reordering and
//! routing, since one host cannot measure real network latency.
//!
//! # Shot sampling
//!
//! Circuits whose measurements are terminal sample shots without gathering the
//! dense state or probability vector on any rank; communication scales with
//! the rank count and shot count, never with the state size. See
//! [`DistributedStatevectorBackend::sample_state_indices`] for the algorithm,
//! which [`Backend::sample_basis_states`] exposes at the trait level. Circuits
//! with mid-circuit measurements fall back to one lockstep run per shot.
//!
//! Noisy shots run as trajectories in shot order on every rank, one backend
//! re-initialized per shot. Each shot seeds its noise stream from the run seed
//! and the shot index, so ranks draw the same branches without exchanging them.
//! A damping or thermal event weighs its branches by `qubit_probability`, and a Kraus
//! channel by a reduced density matrix, both gathered and summed in rank order, so
//! every rank compares its draw against the same value.

mod apply;
#[cfg(feature = "gpu")]
mod gpu_shard;
mod layout;
#[cfg(test)]
mod loopback_fuzz_tests;
mod plan;
mod shard;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tiled;

use std::sync::Arc;

use num_complex::Complex64;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::backend::reduced_density::{dense_reduced_density, normalize_trace};
use crate::backend::statevector::StatevectorBackend;
use crate::backend::{Backend, BasisSamples, dense_probability_len, dense_statevector_len};
use crate::circuit::{Instruction, SmallVec};
use crate::distributed::DistributedContext;
use crate::error::{PrismError, Result};
use crate::gates::is_diagonal_2x2;
use crate::pauli::PauliTerm;

#[cfg(test)]
use shard::for_each_gate_qubit;
use shard::{add_shard, pair_rdm_sums, required_local_qubits};

pub(crate) const BACKEND_NAME: &str = "distributed_statevector";

/// Amplitudes per message when a rank-bit qubit's coherence is read in place, which
/// bounds the receive buffer a per-event noise read allocates (1 MiB).
const RDM_READ_CHUNK: usize = 1 << 16;

/// Distributed state vector backend over an `Arc`-shared [`DistributedContext`].
pub struct DistributedStatevectorBackend {
    pub(super) context: Arc<DistributedContext>,
    pub(super) inner: StatevectorBackend,
    pub(super) num_qubits: usize,
    pub(super) global_qubits: usize,
    /// Receive buffer for the direct exchange paths. Grows to the largest tile
    /// requested and never shrinks; callers take a `[..len]` view.
    pub(super) recv: Vec<Complex64>,
    pub(super) seed: u64,
    /// Max amplitudes exchanged per message on the direct exchange paths.
    /// Tiling bounds `recv` and `pack` to one tile; the two qubit paths round
    /// the tile down to whole pair blocks.
    pub(super) exchange_chunk: usize,
    /// Count of `sendrecv` messages issued by this rank, and the total
    /// amplitudes exchanged.
    pub(super) exchange_messages: u64,
    pub(super) exchange_amplitudes: u64,
    /// RNG for measurement decisions, seeded identically on every rank and
    /// advanced in lockstep. Outcomes are derived from global probabilities summed in
    /// rank order, so all ranks agree without exchanging the draw.
    pub(super) meas_rng: ChaCha8Rng,
    /// Circuit qubit to physical position. Positions below `local_qubits()`
    /// index the local slice; the rest are rank bits. Identity until a SWAP or
    /// a relabel exchange moves a qubit.
    pub(super) qubit_map: Vec<usize>,
    /// Physical position to circuit qubit. Inverse of `qubit_map`.
    pub(super) phys_map: Vec<usize>,
    /// True while `qubit_map` is the identity.
    pub(super) map_identity: bool,
    /// Whether gates relabel global qubits into local positions instead of
    /// exchanging amplitudes per gate.
    pub(super) relabel: bool,
    /// Instruction tick at which each circuit qubit was last referenced.
    /// Drives least recently used eviction for relabel victims.
    pub(super) last_used: Vec<u64>,
    pub(super) tick: u64,
    /// Send-side buffer for the indexed exchanges and the forwarded partial of
    /// the two global butterfly. Grow-only like `recv`.
    pub(super) pack: Vec<Complex64>,
    /// Armed by `init`, spent by the first instruction batch or full stream check,
    /// which verifies the circuit fingerprint across ranks.
    pub(super) circuit_check_pending: std::cell::Cell<bool>,
    /// Shared CUDA context when shards live in device memory.
    #[cfg(feature = "gpu")]
    pub(super) gpu_context: Option<Arc<crate::gpu::GpuContext>>,
    /// Device receive scratch buffer for CUDA-aware exchanges.
    #[cfg(feature = "gpu")]
    pub(super) gpu_recv: Option<crate::gpu::GpuBuffer<f64>>,
    /// Grow-only host staging buffers for double-buffered GPU shard exchanges.
    #[cfg(feature = "gpu")]
    gpu_stage: gpu_shard::GpuStageBuffers,
}

impl DistributedStatevectorBackend {
    /// Backend under the process default [`Limits`](crate::Limits).
    pub fn new(context: Arc<DistributedContext>, seed: u64) -> Self {
        Self::with_limits(
            context,
            seed,
            &crate::limits::ResolvedLimits::process_default(),
        )
    }

    pub(crate) fn with_limits(
        context: Arc<DistributedContext>,
        seed: u64,
        limits: &crate::limits::ResolvedLimits,
    ) -> Self {
        Self {
            context,
            inner: StatevectorBackend::with_limits(seed, limits),
            num_qubits: 0,
            global_qubits: 0,
            recv: Vec::new(),
            seed,
            exchange_chunk: crate::distributed::exchange_chunk(),
            exchange_messages: 0,
            exchange_amplitudes: 0,
            meas_rng: ChaCha8Rng::seed_from_u64(seed),
            qubit_map: Vec::new(),
            phys_map: Vec::new(),
            map_identity: true,
            relabel: crate::distributed::relabel_enabled(),
            last_used: Vec::new(),
            tick: 0,
            pack: Vec::new(),
            circuit_check_pending: std::cell::Cell::new(true),
            #[cfg(feature = "gpu")]
            gpu_context: None,
            #[cfg(feature = "gpu")]
            gpu_recv: None,
            #[cfg(feature = "gpu")]
            gpu_stage: gpu_shard::GpuStageBuffers::default(),
        }
    }

    /// Opt into CUDA device-resident shards using the given shared execution context.
    #[cfg(feature = "gpu")]
    pub fn with_gpu(mut self, gpu: Arc<crate::gpu::GpuContext>) -> Self {
        self.inner = self.inner.with_gpu(gpu.clone());
        self.gpu_context = Some(gpu);
        self
    }

    /// Override the exchange chunk size in amplitudes. Tests use this to cover
    /// the tiled path without using the process environment.
    #[cfg(test)]
    pub(crate) fn set_exchange_chunk(&mut self, chunk: usize) {
        self.exchange_chunk = chunk.max(1);
    }

    /// Enable or disable qubit relabeling for this backend instance, overriding
    /// the `PRISM_DIST_RELABEL` default. With relabeling off, every gate on a
    /// global qubit uses the direct per-gate exchange paths.
    pub fn set_relabel(&mut self, enabled: bool) {
        self.relabel = enabled;
    }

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

    fn amplitudes_fingerprint(amplitudes: &[Complex64]) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::hash::DefaultHasher::new();
        amplitudes.len().hash(&mut hasher);
        for amp in amplitudes {
            amp.re.to_bits().hash(&mut hasher);
            amp.im.to_bits().hash(&mut hasher);
        }
        hasher.finish()
    }

    fn fail_together_amplitudes(&self, fingerprint: u64, local: Result<()>) -> Result<()> {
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

    fn tile_geometry_fingerprint(num_qubits: usize) -> u64 {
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

    fn check_agreement_words(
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
        self.inner.init(local_qubits, num_classical_bits)?;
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
    fn config_fingerprint(&self, num_qubits: usize, num_classical_bits: usize) -> u64 {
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
    fn check_circuit_agreement(&self, instructions: &[Instruction]) -> Result<()> {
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
    fn check_config_agreement(&self, num_qubits: usize, num_classical_bits: usize) -> Result<()> {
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
    pub(super) fn shard_host_cow(&self) -> std::borrow::Cow<'_, [Complex64]> {
        #[cfg(feature = "gpu")]
        if self.is_on_gpu() {
            return std::borrow::Cow::Owned(
                self.download_raw_gpu_shard()
                    .expect("gpu shard download failed"),
            );
        }
        std::borrow::Cow::Borrowed(self.inner.state.as_slice())
    }

    /// Evaluate Pauli expectations from pre-validated circuit-qubit `(xmask, zmask, num_y)`
    /// tuples, grouping terms by partner rank so each distinct non-zero `partner_bits`
    /// exchanges this rank's slice at most once.
    ///
    /// Collective: every rank must call it with identical `masks`.
    pub(crate) fn pauli_expectations_from_masks(&self, masks: &[(usize, usize, u32)]) -> Vec<f64> {
        if masks.is_empty() {
            return Vec::new();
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
                .expect("gpu_pauli_sums on GPU shard")
                .expect("gpu_pauli_sums launch failed");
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
            return totals[1..]
                .iter()
                .map(|&total| if norm == 0.0 { 0.0 } else { total / norm })
                .collect();
        }

        let state_cow = self.shard_host_cow();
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
        totals[1..]
            .iter()
            .map(|&total| if norm == 0.0 { 0.0 } else { total / norm })
            .collect()
    }

    /// Compute this rank's shard of `H |psi>` for a weighted Pauli sum, exchanging
    /// each distinct partner rank's slice at most once in deterministic order.
    ///
    /// Collective: every rank must call it with identical `terms`.
    fn apply_pauli_sum_with_state(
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
    pub(crate) fn operator_moments(&self, terms: &[(f64, (usize, usize, u32))]) -> (f64, f64) {
        if terms.is_empty() {
            return (0.0, 0.0);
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
            return self
                .inner
                .operator_moments(&table)
                .expect("gpu operator_moments failed");
        }
        let state_cow = self.shard_host_cow();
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
            (0.0, 0.0)
        } else {
            (total[1] / total[0], total[2] / total[0])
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
    ) -> (f64, Vec<Complex64>) {
        let state_cow = self.shard_host_cow();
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
        (value, lambda_shard)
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
    ) -> Vec<f64> {
        debug_assert_eq!(lambda.qubit_map, phi.qubit_map);
        debug_assert_eq!(lambda.local_qubits(), phi.local_qubits());
        if masks.is_empty() {
            return Vec::new();
        }
        let comm = phi.context.comm();
        let rank = phi.context.rank();
        let local_qubits = phi.local_qubits();
        let local_mask = (1usize << local_qubits) - 1;
        let phi_cow = phi.shard_host_cow();
        let lam_cow = lambda.shard_host_cow();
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
        totals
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

impl crate::backend::sealed::Sealed for DistributedStatevectorBackend {
    fn limits(&self) -> crate::limits::ResolvedLimits {
        self.inner.limits
    }

    fn capabilities(&self) -> crate::backend::BackendCapabilities {
        let inner = crate::backend::sealed::Sealed::capabilities(&self.inner);
        crate::backend::BackendCapabilities {
            initial_state: true,
            fused_gates: true,
            qft_block: self.is_single_rank() && inner.qft_block,
            pauli_rotation: self.is_single_rank() && inner.pauli_rotation,
            two_qubit_kraus: true,
            native_sampling: true,
            pauli_expectation: true,
            ..crate::backend::BackendCapabilities::DEFAULT
        }
    }

    fn check_stream_agreement(
        &self,
        raw: &[Instruction],
        fused: &[Instruction],
        num_qubits: usize,
    ) -> Result<()> {
        DistributedStatevectorBackend::check_stream_agreement(self, raw, fused, num_qubits)
    }

    fn prepare_window(&mut self, instructions: &[Instruction], start: usize) -> usize {
        if self.relabel && self.global_qubits > 0 {
            self.plan_window(instructions, start)
        } else {
            instructions.len()
        }
    }

    fn prepare_kraus_1q(&mut self, qubit: usize) {
        if self.relabel && self.global_qubits > 0 {
            self.make_local(&[qubit]);
        }
    }
}

impl Backend for DistributedStatevectorBackend {
    fn name(&self) -> &'static str {
        BACKEND_NAME
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn resolved(&self) -> crate::metadata::ResolvedBackend {
        crate::metadata::ResolvedBackend::Distributed
    }

    fn placement(&self) -> crate::metadata::Placement {
        #[cfg(feature = "gpu")]
        if self.is_on_gpu() {
            return crate::metadata::Placement::Device;
        }
        crate::metadata::Placement::Host
    }

    fn apply_instructions(&mut self, instructions: &[Instruction]) -> Result<()> {
        if self.circuit_check_pending.replace(false) && self.context.size() > 1 {
            self.check_circuit_agreement(instructions)?;
        }
        if self.relabel && self.global_qubits > 0 {
            return self.apply_planned(instructions);
        }
        #[cfg(feature = "gpu")]
        if self.is_on_gpu() {
            return self.apply_slice_gpu(instructions);
        }
        for instruction in instructions {
            self.apply(instruction)?;
        }
        Ok(())
    }

    fn init(&mut self, num_qubits: usize, num_classical_bits: usize) -> Result<()> {
        let local_qubits = self.prepare_shard(num_qubits, num_classical_bits)?;
        #[cfg(feature = "gpu")]
        let ready = if self.gpu_context.is_some() && self.context.rank() != 0 {
            self.inner.init_gpu_zeros(local_qubits, num_classical_bits)
        } else {
            self.inner.init(local_qubits, num_classical_bits)
        };
        #[cfg(not(feature = "gpu"))]
        let ready = self.inner.init(local_qubits, num_classical_bits);
        self.fail_together_local(ready)?;

        // inner.init seeds index 0 on every rank; only rank 0 owns |0...0>.
        if self.context.rank() != 0
            && let Some(amp) = self.inner.state.get_mut(0)
        {
            *amp = Complex64::new(0.0, 0.0);
        }
        Ok(())
    }

    /// Load this rank's shard from the full `2^n` vector.
    ///
    /// Every rank receives the whole vector and keeps the `2^(n - p)` amplitudes
    /// from `rank * 2^(n - p)`, the identity layout `init` establishes; a map
    /// left permuted by an earlier relabeled run is reset, not written into.
    /// Collective: every rank must call it with an identical vector.
    fn init_from_amplitudes(
        &mut self,
        amplitudes: Vec<Complex64>,
        num_classical_bits: usize,
    ) -> Result<()> {
        let valid = crate::backend::validate_initial_amplitudes(&amplitudes);
        let fp = if valid.is_ok() && self.context.size() > 1 {
            Self::amplitudes_fingerprint(&amplitudes)
        } else {
            0
        };
        self.fail_together_amplitudes(fp, valid)?;
        let num_qubits = amplitudes.len().trailing_zeros() as usize;
        let local_qubits = self.prepare_shard(num_qubits, num_classical_bits)?;
        if self.is_single_rank() {
            return self.inner.init_from_state(amplitudes, num_classical_bits);
        }
        let len = 1usize << local_qubits;
        let start = self.context.rank() * len;
        #[cfg(feature = "gpu")]
        if self.gpu_context.is_some() {
            let ready = self
                .inner
                .init_from_state(amplitudes[start..start + len].to_vec(), num_classical_bits);
            return self.fail_together_local(ready);
        }
        let ready = self.inner.init(local_qubits, num_classical_bits);
        self.fail_together_local(ready)?;
        self.inner
            .state
            .copy_from_slice(&amplitudes[start..start + len]);
        Ok(())
    }

    fn apply(&mut self, instruction: &Instruction) -> Result<()> {
        match instruction {
            // Measurement routes through the distributed path even at a single
            // rank, so `meas_rng` is the sole measurement RNG and one seed
            // draws one outcome stream. Outcomes then agree across rank counts
            // except where the summation order moves a summed probability
            // across the drawn value, the caveat
            // `sample_state_indices` documents for the same reason.
            Instruction::Measure {
                qubit,
                classical_bit,
            } => {
                self.measure_dist(*qubit, *classical_bit);
                Ok(())
            }
            Instruction::Reset { qubit } => self.reset_dist(*qubit),
            Instruction::Barrier { .. } => Ok(()),
            Instruction::Save { label, .. } => Err(crate::backend::save_not_applied(
                "StatevectorDistributed",
                label,
            )),
            Instruction::Conditional {
                condition,
                gate,
                targets,
            } => {
                if condition.evaluate(self.inner.classical_results()) {
                    self.apply_gate(gate, targets)
                } else {
                    Ok(())
                }
            }
            Instruction::Gate { gate, targets } => self.apply_gate(gate, targets),
            // Every rank draws measurement outcomes from the same seeded RNG
            // against a probability summed in rank order, so every rank holds the same
            // classical bits and takes the same branch without a consensus
            // exchange.
            Instruction::Region(region) => self.apply_region(region),
        }
    }

    fn classical_results(&self) -> &[bool] {
        self.inner.classical_results()
    }

    fn set_classical_bit(&mut self, bit: usize, value: bool) -> Result<()> {
        self.inner.set_classical_bit(bit, value)
    }

    fn probabilities(&self) -> Result<Vec<f64>> {
        if self.global_qubits == 0 {
            return self.inner.probabilities();
        }
        let cap =
            dense_probability_len(BACKEND_NAME, self.num_qubits, &self.inner.limits).map(|_| ());
        self.fail_together_local(cap)?;
        let local = self.inner.probabilities()?;
        let gathered = self.context.comm().allgather_f64(&local);
        Ok(self.unpermuted(gathered))
    }

    fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    fn export_statevector(&self) -> Result<Vec<Complex64>> {
        if self.global_qubits == 0 {
            return self.inner.export_statevector();
        }
        let cap = dense_statevector_len(
            BACKEND_NAME,
            "statevector export",
            self.num_qubits,
            &self.inner.limits,
        )
        .map(|_| ());
        self.fail_together_local(cap)?;
        let local = self.inner.export_statevector()?;
        let gathered = self.context.comm().allgather_c64(&local);
        Ok(self.unpermuted(gathered))
    }

    fn qubit_probability(&self, qubit: usize) -> Result<f64> {
        Ok(self.prob_one_global(self.physical_qubit(qubit)))
    }

    /// Trait-level entry to [`DistributedStatevectorBackend::sample_state_indices`],
    /// so a caller holding a `dyn Backend` gets the same rank-local draw the
    /// shot route takes instead of falling back to the dense vector.
    ///
    /// Collective: every rank must call it with identical `num_shots` and
    /// `seed`.
    fn sample_basis_states(&mut self, num_shots: usize, seed: u64) -> Result<BasisSamples> {
        let indices = self.sample_state_indices(num_shots, seed)?;
        let mut samples = BasisSamples::new(num_shots, self.num_qubits);
        for (shot, &index) in indices.iter().enumerate() {
            samples.set_index(shot, index as usize);
        }
        Ok(samples)
    }

    /// Evaluate each observable on the sharded state with no dense gather.
    ///
    /// Observables are grouped by `partner_bits = xphys >> local_qubits` in
    /// ascending order. Terms with `partner_bits == 0` evaluate together with the
    /// local norm in a single slice pass. Each distinct non-zero `partner_bits`
    /// exchanges the partner slice at most once (`<= 2^p - 1` exchanges for an
    /// `M`-term Hamiltonian), respecting `exchange_chunk` message sizing. Partial
    /// norm and observable terms gather in one collective and sum in rank order so
    /// every rank gets identical bits.
    ///
    /// Collective: every rank must call it with identical observables.
    fn pauli_expectations(&self, observables: &[Vec<PauliTerm>]) -> Result<Vec<f64>> {
        let mut masks = Vec::with_capacity(observables.len());
        for observable in observables {
            masks.push(crate::observable::pauli_masks(observable, self.num_qubits)?);
        }
        Ok(self.pauli_expectations_from_masks(&masks))
    }

    /// Read in place, since `&self` cannot relabel. A local qubit folds the
    /// rank's own slice. A qubit on a rank bit pairs each rank with the partner
    /// across that bit: each keeps one half of its slice and sends the other, so
    /// each of the pair sums the coherence over half the local indices for one
    /// half-slice exchange, the volume a relabel would move. One gather of four
    /// scalars per rank sums the parts in rank order.
    ///
    /// Collective: every rank must call it with the same qubit.
    fn reduced_density_matrix_1q(&self, qubit: usize) -> Result<[[Complex64; 2]; 2]> {
        let pos = self.physical_qubit(qubit);
        let (p0, p1, r) = if pos < self.local_qubits() {
            let rho = self.inner.reduced_density_matrix_1q(pos)?;
            (rho[0][0].re, rho[1][1].re, rho[1][0])
        } else {
            let comm = self.context.comm();
            let partner = self.context.rank() ^ (1usize << self.global_bit(pos));
            let high = self.rank_bit_set(pos);
            let state_cow = self.shard_host_cow();
            let state = state_cow.as_ref();
            let half = state.len() / 2;
            let (keep, send) = if high {
                (&state[half..], &state[..half])
            } else {
                (&state[..half], &state[half..])
            };
            let chunk = self.exchange_chunk.min(half).clamp(1, RDM_READ_CHUNK);
            let mut recv = vec![Complex64::new(0.0, 0.0); chunk];
            let mut sums = (0.0, 0.0, Complex64::new(0.0, 0.0));
            let mut off = 0;
            while off < half {
                let count = (off + chunk).min(half) - off;
                comm.sendrecv_c64(partner, &send[off..off + count], &mut recv[..count]);
                let kept = &keep[off..off + count];
                let (b0, b1, br) = if high {
                    pair_rdm_sums(&recv[..count], kept)
                } else {
                    pair_rdm_sums(kept, &recv[..count])
                };
                sums = (sums.0 + b0, sums.1 + b1, sums.2 + br);
                off += count;
            }
            #[cfg(feature = "gpu")]
            let pending = self
                .inner
                .gpu_state()
                .map_or(self.inner.pending_norm, |g| g.pending_norm());
            #[cfg(not(feature = "gpu"))]
            let pending = self.inner.pending_norm;
            let norm_sq = pending * pending;
            (sums.0 * norm_sq, sums.1 * norm_sq, sums.2 * norm_sq)
        };
        let parts = self.context.comm().allgather_f64(&[p0, p1, r.re, r.im]);
        let mut total = [0.0f64; 4];
        for part in parts.as_chunks::<4>().0 {
            for (t, &v) in total.iter_mut().zip(part) {
                *t += v;
            }
        }
        let r = Complex64::new(total[2], total[3]);
        Ok([
            [Complex64::new(total[0], 0.0), r.conj()],
            [r, Complex64::new(total[1], 0.0)],
        ])
    }

    /// Partial trace with every kept qubit in a local position: each rank folds
    /// its slice into a partial `2^k x 2^k` block, which already traces the rank
    /// bits it holds fixed, and the blocks are summed in rank order, so every
    /// rank returns the same matrix.
    ///
    /// A kept qubit on a rank bit is relabeled into a local position first, one
    /// half-slice exchange each, evicting the least recently used local qubit
    /// outside the subsystem. With relabeling on, the map keeps that layout for
    /// the gates that follow; with it off, the map is restored to the identity
    /// before returning. A subsystem wider than the local positions cannot be
    /// made local and reads the gathered state instead, under the dense export
    /// cap.
    ///
    /// Collective: every rank must call it with an identical subsystem.
    fn reduced_density_matrix(&mut self, subsystem: &[usize]) -> Result<Vec<Complex64>> {
        crate::backend::schmidt::validate_qubit_set(subsystem, self.num_qubits)?;
        let dim = crate::backend::reduced_density::reduced_density_side(
            BACKEND_NAME,
            subsystem.len(),
            &self.inner.limits,
        )?;
        if subsystem.len() > self.local_qubits() {
            let state = self.export_statevector()?;
            let mut rho = dense_reduced_density(&state, self.num_qubits, subsystem);
            normalize_trace(&mut rho, dim);
            return Ok(rho);
        }

        self.tick += 1;
        for &q in subsystem {
            self.last_used[q] = self.tick;
        }
        self.make_local(subsystem);
        let positions: SmallVec<[usize; 8]> =
            subsystem.iter().map(|&q| self.qubit_map[q]).collect();
        let state_cow = self.shard_host_cow();
        let block = dense_reduced_density(state_cow.as_ref(), self.local_qubits(), &positions);
        if !self.relabel {
            self.restore_identity_map();
        }

        let gathered = self.context.comm().allgather_c64(&block);
        let mut parts = gathered.chunks_exact(dim * dim);
        let mut rho = parts.next().expect("rank 0 block").to_vec();
        for part in parts {
            add_shard(&mut rho, part);
        }
        normalize_trace(&mut rho, dim);
        Ok(rho)
    }

    fn schmidt_values(&mut self, subsystem: &[usize]) -> Result<Vec<f64>> {
        crate::backend::schmidt::validate_subsystem(subsystem, self.num_qubits)?;
        let side = crate::backend::schmidt::smaller_side(subsystem, self.num_qubits);
        crate::backend::schmidt::check_schmidt_side(
            BACKEND_NAME,
            "Schmidt values",
            side.len(),
            &self.inner.limits,
        )?;
        let rho = self.reduced_density_matrix(&side)?;
        Ok(crate::backend::schmidt::schmidt_values_from_density(
            &rho,
            1usize << side.len(),
        ))
    }

    /// The pair's block reads through [`Backend::reduced_density_matrix`], and
    /// `Gate::Fused2q` runs at any rank split.
    fn reset(&mut self, qubit: usize) -> Result<()> {
        self.reset_dist(qubit)
    }

    /// Apply a 2x2 matrix to one circuit qubit across the rank split, on the same
    /// route `apply_gate` takes for a one-qubit gate: relabel a non-diagonal
    /// target into a local position when a victim exists, apply locally when the
    /// physical position is local, otherwise exchange with the partner rank.
    ///
    /// Collective when the target is global, so every rank must call it with the
    /// same qubit.
    fn apply_1q_matrix(&mut self, qubit: usize, matrix: &[[Complex64; 2]; 2]) -> Result<()> {
        if self.global_qubits == 0 {
            return self.inner.apply_1q_matrix(qubit, matrix);
        }

        let diagonal = is_diagonal_2x2(matrix);
        if self.relabel {
            self.tick += 1;
            self.last_used[qubit] = self.tick;
            if !diagonal {
                self.make_local(&[qubit]);
            }
        }

        let target = self.physical_qubit(qubit);
        if target < self.local_qubits() {
            return self.inner.apply_1q_matrix(target, matrix);
        }
        if diagonal {
            self.apply_global_diagonal_1q(target, matrix[0][0], matrix[1][1]);
        } else {
            self.apply_global_1q(target, *matrix);
        }
        Ok(())
    }
}
