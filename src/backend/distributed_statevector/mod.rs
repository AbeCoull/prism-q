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

mod layout;
#[cfg(test)]
mod loopback_fuzz_tests;
mod plan;
mod shard;
#[cfg(test)]
mod tests;
#[cfg(any(test, feature = "bench-internal"))]
pub mod tiled;

use std::sync::Arc;

use num_complex::Complex64;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::backend::reduced_density::{dense_reduced_density, normalize_trace};
use crate::backend::simd;
use crate::backend::statevector::StatevectorBackend;
use crate::backend::statevector::kernels::apply_parity2q;
use crate::backend::{
    Backend, BasisSamples, dense_probability_len, dense_statevector_len, measurement_inv_norm,
};
#[cfg(feature = "parallel")]
use crate::backend::{MIN_PAR_ELEMS, chunk_min_len};
use crate::circuit::{Instruction, SmallVec, smallvec};
use crate::distributed::DistributedContext;
use crate::error::{PrismError, Result};
use crate::gates::{Gate, is_diagonal_2x2};
use crate::pauli::PauliTerm;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[cfg(feature = "parallel")]
use shard::PAR_SHARD_LEN;
#[cfg(any(test, feature = "bench-internal"))]
use shard::for_each_gate_qubit;
use shard::{
    add_shard, apply_batch_phase_local, apply_batch_rzz_local, apply_diagonal_batch_local,
    apply_multi_fused_local, butterfly_shard, combine_shard, for_each_pair_tile, gather_indexed,
    half_norm_sqr, pair_rdm_sums, required_local_qubits, scale_shard, scale_shard_masked,
    scatter_indexed, zero_shard,
};

pub(crate) const BACKEND_NAME: &str = "distributed_statevector";

/// Amplitudes per message when a rank-bit qubit's coherence is read in place, which
/// bounds the receive buffer a per-event noise read allocates (1 MiB).
const RDM_READ_CHUNK: usize = 1 << 16;

/// Distributed state vector backend over an `Arc`-shared [`DistributedContext`].
pub struct DistributedStatevectorBackend {
    context: Arc<DistributedContext>,
    inner: StatevectorBackend,
    num_qubits: usize,
    global_qubits: usize,
    /// Receive buffer for the direct exchange paths. Grows to the largest tile
    /// requested and never shrinks; callers take a `[..len]` view.
    recv: Vec<Complex64>,
    seed: u64,
    /// Max amplitudes exchanged per message on the direct exchange paths.
    /// Tiling bounds `recv` and `pack` to one tile; the two qubit paths round
    /// the tile down to whole pair blocks.
    exchange_chunk: usize,
    /// Count of `sendrecv` messages issued by this rank, and the total
    /// amplitudes exchanged.
    exchange_messages: u64,
    exchange_amplitudes: u64,
    /// RNG for measurement decisions, seeded identically on every rank and
    /// advanced in lockstep. Outcomes are derived from global probabilities summed in
    /// rank order, so all ranks agree without exchanging the draw.
    meas_rng: ChaCha8Rng,
    /// Circuit qubit to physical position. Positions below `local_qubits()`
    /// index the local slice; the rest are rank bits. Identity until a SWAP or
    /// a relabel exchange moves a qubit.
    qubit_map: Vec<usize>,
    /// Physical position to circuit qubit. Inverse of `qubit_map`.
    phys_map: Vec<usize>,
    /// True while `qubit_map` is the identity.
    map_identity: bool,
    /// Whether gates relabel global qubits into local positions instead of
    /// exchanging amplitudes per gate.
    relabel: bool,
    /// Instruction tick at which each circuit qubit was last referenced.
    /// Drives least recently used eviction for relabel victims.
    last_used: Vec<u64>,
    tick: u64,
    /// Send-side buffer for the indexed exchanges and the forwarded partial of
    /// the two global butterfly. Grow-only like `recv`.
    pack: Vec<Complex64>,
    /// Armed by `init`, spent by the first instruction batch or full stream check,
    /// which verifies the circuit fingerprint across ranks.
    circuit_check_pending: std::cell::Cell<bool>,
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
        }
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
            crate::circuit::fusion_stage::stages_at(num_qubits, num_qubits),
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
    fn count_exchange(&mut self, amplitudes: usize) {
        self.exchange_messages += 1;
        self.exchange_amplitudes += amplitudes as u64;
    }

    /// Grow `recv` to at least `len` amplitudes. Never shrinks, so paths that
    /// alternate between chunk and slice lengths reuse one allocation and skip
    /// the refill.
    #[inline]
    fn ensure_recv(&mut self, len: usize) {
        if self.recv.len() < len {
            self.recv.resize(len, Complex64::new(0.0, 0.0));
        }
    }

    /// `pack` counterpart of [`Self::ensure_recv`].
    #[inline]
    fn ensure_pack(&mut self, len: usize) {
        if self.pack.len() < len {
            self.pack.resize(len, Complex64::new(0.0, 0.0));
        }
    }

    /// Exchange chunk rounded down to whole `2^block_bits` blocks, at least one
    /// block and at most `len`, so a tile holds complete pair blocks.
    #[inline]
    fn block_chunk(&self, block_bits: usize, len: usize) -> usize {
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
    fn prepare_shard(&mut self, num_qubits: usize, num_classical_bits: usize) -> Result<usize> {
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

    /// Apply a one qubit gate whose target is stored in the rank id.
    ///
    /// Exchange with the partner rank, then write this rank's half of the 2x2
    /// result. The combine is elementwise, so the exchange is tiled in chunks of
    /// [`crate::distributed::exchange_chunk`] amplitudes, bounding the receive
    /// buffer to one chunk instead of a full slice copy.
    fn apply_global_1q(&mut self, target: usize, mat: [[Complex64; 2]; 2]) {
        let partner = self.context.rank() ^ (1usize << self.global_bit(target));
        let (c_self, c_remote) = if self.rank_bit_set(target) {
            (mat[1][1], mat[1][0])
        } else {
            (mat[0][0], mat[0][1])
        };
        let len = self.inner.state.len();
        let chunk = self.exchange_chunk.min(len).max(1);
        self.ensure_recv(chunk);
        let mut off = 0;
        while off < len {
            let end = (off + chunk).min(len);
            self.count_exchange(end - off);
            let recv = &mut self.recv[..end - off];
            self.context
                .comm()
                .sendrecv_c64(partner, &self.inner.state[off..end], recv);
            combine_shard(&mut self.inner.state[off..end], recv, c_self, c_remote);
            off = end;
        }
    }

    /// Apply a diagonal one qubit gate whose target is stored in the rank id,
    /// which scales the whole slice by `d0` or `d1`.
    fn apply_global_diagonal_1q(&mut self, target: usize, d0: Complex64, d1: Complex64) {
        let factor = if self.rank_bit_set(target) { d1 } else { d0 };
        scale_shard(&mut self.inner.state, factor);
    }

    /// Apply a 2x2 matrix to a local target under local controls, through the
    /// inner backend's controlled kernels.
    fn apply_local_controlled_1q(
        &mut self,
        local_controls: &[usize],
        target: usize,
        mat: [[Complex64; 2]; 2],
    ) {
        let gate = match local_controls.len() {
            0 => {
                self.inner
                    .apply_1q_matrix(target, &mat)
                    .expect("local 1q matrix");
                return;
            }
            1 => Gate::cu(mat),
            n => Gate::mcu(mat, n as u8),
        };
        let mut targets: SmallVec<[usize; 4]> = local_controls.iter().copied().collect();
        targets.push(target);
        self.inner
            .apply(&Instruction::Gate { gate, targets })
            .expect("local controlled 1q");
    }

    /// Apply a 2x2 matrix to a global target qubit, gated by local control
    /// qubits (all must be 1). Only the control-selected sublattice is
    /// consumed, so with `k` controls each rank packs and exchanges `len / 2^k`
    /// amplitudes instead of the full slice. Both ranks enumerate the same
    /// sublattice in ascending index order, so the exchange stays aligned.
    /// Tiled by `exchange_chunk` like the direct global exchange.
    fn apply_global_controlled_1q(
        &mut self,
        local_controls: &[usize],
        target: usize,
        mat: [[Complex64; 2]; 2],
    ) {
        if local_controls.is_empty() {
            self.apply_global_1q(target, mat);
            return;
        }
        let partner = self.context.rank() ^ (1usize << self.global_bit(target));
        let (c_self, c_remote) = if self.rank_bit_set(target) {
            (mat[1][1], mat[1][0])
        } else {
            (mat[0][0], mat[0][1])
        };

        let mut ctrl_pos: SmallVec<[usize; 4]> = local_controls.iter().copied().collect();
        ctrl_pos.sort_unstable();
        let index_of = |flat: usize| {
            let mut i = flat;
            for &p in &ctrl_pos {
                let low = i & ((1usize << p) - 1);
                i = ((i >> p) << (p + 1)) | (1usize << p) | low;
            }
            i
        };
        let moving = self.inner.state.len() >> ctrl_pos.len();
        let chunk = self.exchange_chunk.min(moving).max(1);
        self.ensure_pack(chunk);
        self.ensure_recv(chunk);
        let mut off = 0;
        while off < moving {
            let count = (off + chunk).min(moving) - off;
            gather_indexed(&mut self.pack[..count], &self.inner.state, |k| {
                index_of(off + k)
            });
            self.count_exchange(count);
            self.context
                .comm()
                .sendrecv_c64(partner, &self.pack[..count], &mut self.recv[..count]);
            scatter_indexed(
                &mut self.inner.state,
                &self.recv[..count],
                |k| index_of(off + k),
                |own, remote| c_self * own + c_remote * remote,
            );
            off += count;
        }
    }

    /// Apply a controlled gate (one target, zero or more controls) whose qubit
    /// set may span local and global qubits. Covers Cx, Cu, and Mcu uniformly.
    /// A diagonal target matrix needs no communication regardless of the split.
    fn apply_controlled_dist(
        &mut self,
        controls: &[usize],
        target: usize,
        mat: [[Complex64; 2]; 2],
    ) {
        let local = self.local_qubits();
        let mut local_controls: SmallVec<[usize; 4]> = SmallVec::new();
        for &c in controls {
            if c < local {
                local_controls.push(c);
            } else if !self.rank_bit_set(c) {
                // A zero global control disables the gate on this rank.
                return;
            }
        }

        if target < local {
            self.apply_local_controlled_1q(&local_controls, target, mat);
        } else if is_diagonal_2x2(&mat) {
            // A global diagonal target contributes its rank bit: scale the
            // control-selected sublattice by the selected diagonal entry.
            let d = if self.rank_bit_set(target) {
                mat[1][1]
            } else {
                mat[0][0]
            };
            if local_controls.is_empty() {
                scale_shard(&mut self.inner.state, d);
                return;
            }
            let ctrl_mask: usize = local_controls.iter().map(|&c| 1usize << c).sum();
            scale_shard_masked(&mut self.inner.state, ctrl_mask, d);
        } else {
            self.apply_global_controlled_1q(&local_controls, target, mat);
        }
    }

    /// Apply a controlled diagonal gate `diag(1, phase)` on the all ones corner
    /// of its qubit set. Covers Cz, controlled phase, and diagonal Mcu with no
    /// communication: a global qubit contributes a constant rank bit, and
    /// local qubits restrict which slice indices receive the phase.
    ///
    /// The residual on local qubits is another controlled phase gate, so it uses
    /// the inner backend kernels.
    fn apply_controlled_phase_dist(&mut self, qubits: &[usize], phase: Complex64) {
        let local = self.local_qubits();
        let mut local_qubits: SmallVec<[usize; 8]> = SmallVec::new();
        for &q in qubits {
            if q < local {
                local_qubits.push(q);
            } else if !self.rank_bit_set(q) {
                // A zero global corner bit makes the gate inactive on this rank.
                return;
            }
        }
        self.apply_local_corner_phase(&local_qubits, phase);
    }

    /// Apply `phase` on the all ones corner through the inner backend.
    fn apply_local_corner_phase(&mut self, local_qubits: &[usize], phase: Complex64) {
        let z = Complex64::new(0.0, 0.0);
        let one = Complex64::new(1.0, 0.0);
        match local_qubits.len() {
            0 => scale_shard(&mut self.inner.state, phase),
            1 => self
                .inner
                .apply_1q_matrix(local_qubits[0], &[[one, z], [z, phase]])
                .expect("local diagonal phase"),
            n => {
                let mat = [[one, z], [z, phase]];
                let gate = if n == 2 {
                    Gate::cu(mat)
                } else {
                    Gate::mcu(mat, (n - 1) as u8)
                };
                self.inner
                    .apply(&Instruction::Gate {
                        gate,
                        targets: local_qubits.iter().copied().collect(),
                    })
                    .expect("local controlled phase");
            }
        }
    }

    /// Apply `Rzz(theta)` across any local or global split. Rzz is diagonal,
    /// `phase = exp(-i theta/2)` when the two qubit bits agree and
    /// `exp(i theta/2)` when they differ, so no communication is needed: a
    /// global qubit contributes a constant rank bit to the parity.
    fn apply_rzz_dist(&mut self, q0: usize, q1: usize, theta: f64) {
        let phase_same = Complex64::from_polar(1.0, -theta / 2.0);
        let phase_diff = Complex64::from_polar(1.0, theta / 2.0);
        self.apply_rzz_phases_dist(q0, q1, phase_same, phase_diff);
    }

    /// Apply a parity diagonal two qubit phase. Shared by `Rzz` and
    /// `Parity2q`; it needs no communication.
    fn apply_rzz_phases_dist(
        &mut self,
        q0: usize,
        q1: usize,
        phase_same: Complex64,
        phase_diff: Complex64,
    ) {
        let local = self.local_qubits();

        match (q0 < local, q1 < local) {
            (true, true) => {
                apply_parity2q(
                    &mut self.inner.state,
                    self.inner.num_qubits,
                    q0,
                    q1,
                    phase_same,
                    phase_diff,
                );
            }
            (false, false) => {
                let parity =
                    ((self.rank_bit_set(q0) as usize) ^ (self.rank_bit_set(q1) as usize)) & 1;
                let factor = [phase_same, phase_diff][parity];
                scale_shard(&mut self.inner.state, factor);
            }
            (true, false) | (false, true) => {
                // One global qubit is fixed on this rank. The residual is a
                // diagonal one qubit gate.
                let (local_q, global_q) = if q0 < local { (q0, q1) } else { (q1, q0) };
                let gbit = self.rank_bit_set(global_q) as usize;
                // Local bit 0 uses parity gbit. Local bit 1 uses gbit ^ 1.
                let d0 = [phase_same, phase_diff][gbit];
                let d1 = [phase_same, phase_diff][gbit ^ 1];
                let z = Complex64::new(0.0, 0.0);
                self.inner
                    .apply_1q_matrix(local_q, &[[d0, z], [z, d1]])
                    .expect("local parity residual");
            }
        }
    }

    /// Apply `SWAP(a, b)` across any local or global split.
    ///
    /// Local pairs delegate to the inner kernel. With a global qubit, only the
    /// `|01>` and `|10>` amplitudes move.
    fn apply_swap_dist(&mut self, a: usize, b: usize) {
        let local = self.local_qubits();
        match (a < local, b < local) {
            (true, true) => {
                self.inner
                    .apply(&Instruction::Gate {
                        gate: Gate::Swap,
                        targets: smallvec![a, b],
                    })
                    .expect("local swap");
            }
            (false, false) => self.swap_global_slices(a, b),
            (true, false) | (false, true) => {
                let (local_q, global_q) = if a < local { (a, b) } else { (b, a) };
                self.half_slice_swap(local_q, global_q);
            }
        }
    }

    /// Exchange whole slices between the rank pairs whose bits at global
    /// positions `a` and `b` differ; a rank with equal bits holds fixed points
    /// of the SWAP and skips. The copy is elementwise, so the exchange streams
    /// in `exchange_chunk` tiles.
    fn swap_global_slices(&mut self, a: usize, b: usize) {
        if self.rank_bit_set(a) == self.rank_bit_set(b) {
            return;
        }
        let partner =
            self.context.rank() ^ (1usize << self.global_bit(a)) ^ (1usize << self.global_bit(b));
        let len = self.inner.state.len();
        let chunk = self.exchange_chunk.min(len).max(1);
        self.ensure_recv(chunk);
        let mut off = 0;
        while off < len {
            let end = (off + chunk).min(len);
            self.count_exchange(end - off);
            let recv = &mut self.recv[..end - off];
            self.context
                .comm()
                .sendrecv_c64(partner, &self.inner.state[off..end], recv);
            self.inner.state[off..end].copy_from_slice(recv);
            off = end;
        }
    }

    /// Apply a general 4x4 two qubit unitary across any local or global split.
    ///
    /// `mat` uses basis index `2*b0 + b1`, with `q0` as the high bit. Local
    /// pairs delegate to the inner kernel. One global qubit needs one exchange;
    /// two global qubits gather the rank group that shares both rank bits.
    fn apply_2q_dist(&mut self, q0: usize, q1: usize, mat: &[[Complex64; 4]; 4]) {
        let local = self.local_qubits();
        match (q0 < local, q1 < local) {
            (true, true) => self.apply_local_fused_2q(q0, q1, mat),
            (true, false) | (false, true) => self.apply_2q_one_global(q0, q1, mat),
            (false, false) => self.apply_2q_two_global(q0, q1, mat),
        }
    }

    /// Apply a fully local 4x4 gate through the inner backend's tiled kernel.
    fn apply_local_fused_2q(&mut self, q0: usize, q1: usize, mat: &[[Complex64; 4]; 4]) {
        self.inner.apply_fused_2q(q0, q1, mat);
    }

    /// One qubit is local and one is global. Exchange with the partner rank,
    /// then recompute each amplitude from the four inputs of the 2x2 block.
    /// Each pair block of `2^(local_q + 1)` amplitudes is self-contained, so the
    /// exchange streams in tiles of whole blocks.
    fn apply_2q_one_global(&mut self, q0: usize, q1: usize, mat: &[[Complex64; 4]; 4]) {
        let local = self.local_qubits();
        let (local_q, global_q, global_is_q0) = if q0 < local {
            (q0, q1, false)
        } else {
            (q1, q0, true)
        };
        let partner = self.context.rank() ^ (1usize << self.global_bit(global_q));
        let len = self.inner.state.len();
        let chunk = self.block_chunk(local_q + 1, len);
        self.ensure_recv(chunk);

        let g = self.rank_bit_set(global_q) as usize;
        // Basis index in `mat` is `2*b_q0 + b_q1`.
        let basis = |gbit: usize, lbit: usize| -> usize {
            if global_is_q0 {
                (gbit << 1) | lbit
            } else {
                (lbit << 1) | gbit
            }
        };
        // Columns in input order: own lo, own hi, partner lo, partner hi.
        let cols = [basis(g, 0), basis(g, 1), basis(1 - g, 0), basis(1 - g, 1)];
        let coeffs = |row: usize| cols.map(|c| mat[row][c]);
        let (m_lo, m_hi) = (coeffs(basis(g, 0)), coeffs(basis(g, 1)));
        let mut off = 0;
        while off < len {
            let end = (off + chunk).min(len);
            self.count_exchange(end - off);
            let recv = &mut self.recv[..end - off];
            self.context
                .comm()
                .sendrecv_c64(partner, &self.inner.state[off..end], recv);
            // Both outputs of a pair read both inputs, so each pair is finished
            // before either slot is written.
            for_each_pair_tile(
                &mut self.inner.state[off..end],
                recv,
                local_q,
                |lo, hi, rlo, rhi| {
                    for (((s0, s1), &r0), &r1) in
                        lo.iter_mut().zip(hi).zip(rlo.iter()).zip(rhi.iter())
                    {
                        let (own0, own1) = (*s0, *s1);
                        *s0 = m_lo[0] * own0 + m_lo[1] * own1 + m_lo[2] * r0 + m_lo[3] * r1;
                        *s1 = m_hi[0] * own0 + m_hi[1] * own1 + m_hi[2] * r0 + m_hi[3] * r1;
                    }
                },
            );
            off = end;
        }
    }

    /// Apply a run of two qubit gates that all pair a local qubit with the same
    /// global qubit. One exchange serves the whole run: after it this rank holds
    /// both halves of the pair subspace, so each entry updates the local slice
    /// and the mirrored partner copy together, exactly as the partner does with
    /// the roles flipped. Sums run in canonical basis order so both ranks
    /// produce bit-identical copies and stay in lockstep without further
    /// communication. Every entry's pair block fits inside a tile of whole
    /// blocks of the widest entry, so the exchange streams in such tiles and
    /// the run is applied tile by tile.
    fn apply_2q_run_one_global(
        &mut self,
        global_q: usize,
        entries: &[(usize, usize, [[Complex64; 4]; 4])],
    ) {
        let partner = self.context.rank() ^ (1usize << self.global_bit(global_q));
        let local_of = |q0: usize, q1: usize| if q0 == global_q { q1 } else { q0 };
        let widest = entries
            .iter()
            .map(|&(q0, q1, _)| local_of(q0, q1))
            .max()
            .expect("a run has at least one entry");
        let len = self.inner.state.len();
        let chunk = self.block_chunk(widest + 1, len);
        self.ensure_recv(chunk);

        let g = self.rank_bit_set(global_q) as usize;
        let zero = Complex64::new(0.0, 0.0);
        let mut off = 0;
        while off < len {
            let end = (off + chunk).min(len);
            self.count_exchange(end - off);
            let recv = &mut self.recv[..end - off];
            self.context
                .comm()
                .sendrecv_c64(partner, &self.inner.state[off..end], recv);
            for &(q0, q1, ref mat) in entries {
                let (local_q, global_is_q0) = (local_of(q0, q1), q0 == global_q);
                let basis = |gbit: usize, lbit: usize| -> usize {
                    if global_is_q0 {
                        (gbit << 1) | lbit
                    } else {
                        (lbit << 1) | gbit
                    }
                };
                // Slot order: state lo, state hi, recv lo, recv hi.
                let slots = [basis(g, 0), basis(g, 1), basis(1 - g, 0), basis(1 - g, 1)];
                for_each_pair_tile(
                    &mut self.inner.state[off..end],
                    recv,
                    local_q,
                    |lo, hi, rlo, rhi| {
                        for (((s0, s1), r0), r1) in lo.iter_mut().zip(hi).zip(rlo).zip(rhi) {
                            let mut by_col = [zero; 4];
                            by_col[slots[0]] = *s0;
                            by_col[slots[1]] = *s1;
                            by_col[slots[2]] = *r0;
                            by_col[slots[3]] = *r1;
                            let mut outs = [zero; 4];
                            for (out, &row) in outs.iter_mut().zip(slots.iter()) {
                                for (c, &amp) in by_col.iter().enumerate() {
                                    *out += mat[row][c] * amp;
                                }
                            }
                            *s0 = outs[0];
                            *s1 = outs[1];
                            *r0 = outs[2];
                            *r1 = outs[3];
                        }
                    },
                );
            }
            off = end;
        }
    }

    /// Both qubits global. The four `(q0, q1)` slices live on four ranks that
    /// share every other rank bit. Two pairwise exchanges of one slice each
    /// replace a gather of the other three. Write `a(c0, c1)` for the slice on
    /// the rank whose bits are `(c0, c1)`, `b(c0, c1) = 2 c0 + c1` for the basis
    /// index, `m = mat[b(g0, g1)]` for this rank's row, and `m' = mat[b(g0, 1 - g1)]`
    /// for the row of the partner across `q1`:
    ///
    /// 1. Exchange with `rank ^ bit(q0)`: send `a(g0, g1)`, receive `a(1 - g0, g1)`.
    ///    Form in place `p = m[b(g0, g1)] a(g0, g1) + m[b(1 - g0, g1)] a(1 - g0, g1)`
    ///    and, into the pack buffer, the partial the `q1` partner needs,
    ///    `u = m'[b(g0, g1)] a(g0, g1) + m'[b(1 - g0, g1)] a(1 - g0, g1)`.
    /// 2. Exchange with `rank ^ bit(q1)`: send `u`, receive the mirrored partial
    ///    `t = m[b(g0, 1 - g1)] a(g0, 1 - g1) + m[b(1 - g0, 1 - g1)] a(1 - g0, 1 - g1)`.
    ///    The output row is `p + t`.
    ///
    /// Both steps are elementwise, so each `exchange_chunk` tile runs through
    /// both exchanges before the next tile starts; the transient buffers are
    /// two tiles rather than three slices. Volume is `2 len` amplitudes per rank
    /// against `3 len` for the gather. The association `(own + q0 partner) +
    /// (q1 partner + diagonal partner)` differs from the gather's left to right
    /// sum by rounding only.
    fn apply_2q_two_global(&mut self, q0: usize, q1: usize, mat: &[[Complex64; 4]; 4]) {
        let rank = self.context.rank();
        let bit0 = 1usize << self.global_bit(q0);
        let bit1 = 1usize << self.global_bit(q1);
        let g0 = (rank & bit0 != 0) as usize;
        let g1 = (rank & bit1 != 0) as usize;
        let basis = |c0: usize, c1: usize| (c0 << 1) | c1;
        let (row, forward_row) = (basis(g0, g1), basis(g0, 1 - g1));
        let (own, across) = (basis(g0, g1), basis(1 - g0, g1));
        let keep = [mat[row][own], mat[row][across]];
        let forward = [mat[forward_row][own], mat[forward_row][across]];

        let len = self.inner.state.len();
        let chunk = self.exchange_chunk.min(len).max(1);
        self.ensure_recv(chunk);
        self.ensure_pack(chunk);
        let mut off = 0;
        while off < len {
            let end = (off + chunk).min(len);
            let count = end - off;
            self.count_exchange(count);
            self.context.comm().sendrecv_c64(
                rank ^ bit0,
                &self.inner.state[off..end],
                &mut self.recv[..count],
            );
            butterfly_shard(
                &mut self.inner.state[off..end],
                &self.recv[..count],
                &mut self.pack[..count],
                keep,
                forward,
            );
            self.count_exchange(count);
            self.context.comm().sendrecv_c64(
                rank ^ bit1,
                &self.pack[..count],
                &mut self.recv[..count],
            );
            add_shard(&mut self.inner.state[off..end], &self.recv[..count]);
            off = end;
        }
    }

    /// Dispatch a gate that spans at least one global qubit.
    fn apply_global_multi_qubit(&mut self, gate: &Gate, targets: &[usize]) -> Result<()> {
        match gate {
            Gate::Cx => {
                self.apply_controlled_dist(&targets[..1], targets[1], Gate::X.matrix_2x2());
                Ok(())
            }
            Gate::Cz => {
                self.apply_controlled_phase_dist(
                    &[targets[0], targets[1]],
                    -Complex64::new(1.0, 0.0),
                );
                Ok(())
            }
            Gate::Swap => {
                self.apply_swap_dist(targets[0], targets[1]);
                Ok(())
            }
            Gate::Rzz(theta) => {
                self.apply_rzz_dist(targets[0], targets[1], *theta);
                Ok(())
            }
            Gate::Cu(mat) => {
                if let Some(phase) = gate.controlled_phase() {
                    self.apply_controlled_phase_dist(&[targets[0], targets[1]], phase);
                } else {
                    self.apply_controlled_dist(&targets[..1], targets[1], **mat);
                }
                Ok(())
            }
            Gate::Mcu(data) => {
                let num_ctrl = data.num_controls as usize;
                let controls = &targets[..num_ctrl];
                let target = targets[num_ctrl];
                if let Some(phase) = gate.controlled_phase() {
                    let mut corner: Vec<usize> = controls.to_vec();
                    corner.push(target);
                    self.apply_controlled_phase_dist(&corner, phase);
                } else {
                    self.apply_controlled_dist(controls, target, data.mat);
                }
                Ok(())
            }
            Gate::Fused2q(mat) => {
                self.apply_2q_dist(targets[0], targets[1], mat);
                Ok(())
            }
            Gate::Multi2q(data) => {
                // Consecutive entries sharing one global qubit have the same
                // partner (a CNOT star onto one qubit); one exchange serves
                // the whole run.
                let local = self.local_qubits();
                let one_global_on = |entry: &(usize, usize, [[Complex64; 4]; 4])| {
                    let (q0, q1, _) = *entry;
                    match (q0 < local, q1 < local) {
                        (true, false) => Some(q1),
                        (false, true) => Some(q0),
                        _ => None,
                    }
                };
                let mut i = 0;
                while i < data.gates.len() {
                    let Some(g) = one_global_on(&data.gates[i]) else {
                        let (q0, q1, ref mat) = data.gates[i];
                        self.apply_2q_dist(q0, q1, mat);
                        i += 1;
                        continue;
                    };
                    let mut end = i + 1;
                    while end < data.gates.len() && one_global_on(&data.gates[end]) == Some(g) {
                        end += 1;
                    }
                    if end - i == 1 {
                        let (q0, q1, ref mat) = data.gates[i];
                        self.apply_2q_one_global(q0, q1, mat);
                    } else {
                        self.apply_2q_run_one_global(g, &data.gates[i..end]);
                    }
                    i = end;
                }
                Ok(())
            }
            Gate::MultiFused(data) => {
                let local = self.local_qubits();
                let rank = self.context.rank();
                let global_nondiag = apply_multi_fused_local(&mut self.inner, data, local, rank);
                for (q, mat) in global_nondiag {
                    self.apply_global_1q(q, mat);
                }
                Ok(())
            }
            Gate::BatchPhase(data) => {
                let local = self.local_qubits();
                let rank = self.context.rank();
                apply_batch_phase_local(&mut self.inner, targets[0], &data.phases, local, rank);
                Ok(())
            }
            Gate::BatchRzz(data) => {
                let local = self.local_qubits();
                let rank = self.context.rank();
                apply_batch_rzz_local(&mut self.inner, &data.edges, local, rank);
                Ok(())
            }
            Gate::DiagonalBatch(data) => {
                let local = self.local_qubits();
                let rank = self.context.rank();
                apply_diagonal_batch_local(&mut self.inner, &data.entries, local, rank);
                Ok(())
            }
            Gate::Unitary(_) => Err(self.unsupported(&format!(
                "dense multi-qubit gate `{}` on more qubits than one rank holds locally",
                gate.name()
            ))),
            _ => Err(self.unsupported("gate spanning a global qubit")),
        }
    }

    /// Total scaled weight of the `qubit == outcome` subspace across ranks, summed in
    /// rank order so every rank compares its draws against the same bits; an MPI
    /// reduction need not return identical bits on every rank.
    fn prob_outcome_global(&self, qubit: usize, outcome: bool) -> f64 {
        let norm_sq = self.inner.pending_norm * self.inner.pending_norm;
        let local_prob = if qubit < self.local_qubits() {
            half_norm_sqr(&self.inner.state, qubit, outcome)
        } else if self.rank_bit_set(qubit) == outcome {
            crate::backend::state_norm_sqr(&self.inner.state)
        } else {
            0.0
        };
        let parts = self.context.comm().allgather_f64(&[local_prob]);
        parts.iter().sum::<f64>() * norm_sq
    }

    /// Total weight of the `qubit == 1` subspace across all ranks. Used by
    /// measurement and as `P(qubit = 1)`.
    fn prob_one_global(&self, qubit: usize) -> f64 {
        self.prob_outcome_global(qubit, true)
    }

    /// Measure `qubit`, collapse the state, and record the bit. Deterministic
    /// across ranks: the outcome is drawn from the lockstep `meas_rng` against a
    /// probability summed in rank order, so every rank collapses to the same branch.
    fn measure_dist(&mut self, qubit: usize, classical_bit: usize) {
        let qubit = self.physical_qubit(qubit);
        let prob_one = self.prob_one_global(qubit);
        let outcome = self.meas_rng.random::<f64>() < prob_one;
        self.inner.classical_bits[classical_bit] = outcome;
        self.collapse(qubit, outcome);
        self.inner.pending_norm *= measurement_inv_norm(outcome, prob_one);
    }

    /// Sample `num_shots` computational basis indices in circuit qubit order
    /// without gathering the dense state or probability vector on any rank.
    ///
    /// Relabeled qubits are first restored to their circuit positions with
    /// bounded exchanges, so each rank owns a contiguous slice in circuit
    /// order. Each rank then builds a cumulative distribution for its local
    /// slice. One gather shares a single mass value from each rank. Every rank
    /// assigns each shot to an owning rank from the same seeded draw stream, so
    /// every rank knows the owner sequence. Each owner samples its local
    /// distribution for its shots, one variable-count gather concatenates the
    /// owned indices in rank order, and each rank scatters them back into shot
    /// order. Buffers scale with the rank count and shot count, not the global
    /// state size.
    ///
    /// Collective: every rank must call this with identical `num_shots` and
    /// `seed`. The result is identical on every rank and reproduces the dense
    /// sampling path draw for draw, independent of the rank count, except
    /// when accumulated rounding differences move a draw across an interval
    /// edge in the cumulative distribution.
    pub fn sample_state_indices(&mut self, num_shots: usize, seed: u64) -> Result<Vec<u64>> {
        if num_shots == 0 {
            return Ok(Vec::new());
        }
        self.restore_identity_map();
        debug_assert!(self.map_identity);

        // The rank-local CDF is a working buffer half the size of the slice
        // this rank already holds, so the dense output cap does not gate it.
        let mut local_cdf = self.inner.host_probability_vector();
        let mut acc = 0.0f64;
        for p in &mut local_cdf {
            acc += *p;
            *p = acc;
        }

        let masses = self.context.comm().allgather_f64(&[acc]);
        let mut rank_cdf = Vec::with_capacity(masses.len());
        let mut total = 0.0f64;
        for &m in &masses {
            total += m;
            rank_cdf.push(total);
        }
        if let Some(last) = rank_cdf.last_mut() {
            *last = 1.0;
        }

        let rank = self.context.rank();
        let size = self.context.size();
        let local_qubits = self.local_qubits();
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut owners = Vec::with_capacity(num_shots);
        let mut counts = vec![0usize; size];
        let mut owned = Vec::new();
        for _ in 0..num_shots {
            let r: f64 = rng.random();
            // First rank whose cumulative mass reaches r. The strict
            // comparison matches the dense binary search at exact boundary
            // hits and never selects an empty interval.
            let owner = rank_cdf.partition_point(|&c| c < r);
            owners.push(owner);
            counts[owner] += 1;
            if owner != rank {
                continue;
            }
            let residual = if owner == 0 {
                r
            } else {
                r - rank_cdf[owner - 1]
            };
            let local_idx = crate::backend::sampling::sample_from_cdf(&local_cdf, residual);
            owned.push(((rank as u64) << local_qubits) | local_idx as u64);
        }

        let gathered = self.context.comm().allgatherv_u64(&owned, &counts);
        let mut next = vec![0usize; size];
        for r in 1..size {
            next[r] = next[r - 1] + counts[r - 1];
        }
        let indices = owners
            .iter()
            .map(|&owner| {
                let i = next[owner];
                next[owner] += 1;
                gathered[i]
            })
            .collect();
        Ok(indices)
    }

    /// Zero the amplitudes inconsistent with `qubit == outcome`.
    fn collapse(&mut self, qubit: usize, outcome: bool) {
        if qubit < self.local_qubits() {
            fn dropped(block: &mut [Complex64], half: usize, outcome: bool) -> &mut [Complex64] {
                let (lo, hi) = block.split_at_mut(half);
                if outcome { lo } else { hi }
            }
            let half = 1usize << qubit;
            let block_size = half << 1;
            #[cfg(feature = "parallel")]
            if self.inner.state.len() >= PAR_SHARD_LEN {
                if self.inner.state.len() / block_size >= 4 {
                    self.inner
                        .state
                        .par_chunks_mut(block_size)
                        .with_min_len(chunk_min_len(block_size))
                        .for_each(|block| simd::zero_slice(dropped(block, half, outcome)));
                } else {
                    for block in self.inner.state.chunks_mut(block_size) {
                        dropped(block, half, outcome)
                            .par_chunks_mut(MIN_PAR_ELEMS)
                            .for_each(simd::zero_slice);
                    }
                }
                return;
            }
            for block in self.inner.state.chunks_mut(block_size) {
                simd::zero_slice(dropped(block, half, outcome));
            }
        } else if self.rank_bit_set(qubit) != outcome {
            // This rank holds the eliminated branch entirely.
            zero_shard(&mut self.inner.state);
        }
    }

    /// Reset `qubit` to `|0>` as one trajectory of the reset channel: sample
    /// the outcome, collapse onto it, then apply X when it is 1. The draw
    /// comes from the rank-replicated measurement stream, so every rank
    /// selects the same branch.
    fn reset_dist(&mut self, qubit: usize) -> Result<()> {
        let physical = self.physical_qubit(qubit);
        let prob_one = self.prob_one_global(physical);
        let outcome = self.meas_rng.random::<f64>() < prob_one;
        self.collapse(physical, outcome);
        self.inner.pending_norm *= measurement_inv_norm(outcome, prob_one);
        if outcome {
            self.apply_gate(&Gate::X, &[qubit])?;
        }
        Ok(())
    }

    /// Route a gate to the local fast path or the distributed paths.
    ///
    /// With relabeling on, SWAP becomes a map update, and qubits that need
    /// non-diagonal application are moved into local positions first, so the
    /// per-gate exchange paths below only fire when no eviction victim exists
    /// or relabeling is disabled.
    fn apply_gate(&mut self, gate: &Gate, targets: &[usize]) -> Result<()> {
        if self.global_qubits == 0 {
            self.inner.dispatch_gate(gate, targets);
            return Ok(());
        }
        if matches!(gate, Gate::MultiPauliRot(_)) {
            return Err(self.unsupported("Pauli rotation batch over a sharded state"));
        }
        if self.relabel {
            self.touch_instruction(gate, targets);
            if matches!(gate, Gate::Swap) {
                self.swap_circuit_qubits(targets[0], targets[1]);
                return Ok(());
            }
            let req = required_local_qubits(gate, targets);
            if !req.is_empty() {
                self.make_local(&req);
            }
        }
        if matches!(gate, Gate::QftBlock { .. }) && !self.map_identity {
            return Err(self.unsupported("QftBlock with a permuted qubit map"));
        }
        let (pgate, ptargets) = self.to_physical(gate, targets);
        if self.instruction_qubits_local(&pgate, &ptargets) {
            self.inner.dispatch_gate(pgate.as_ref(), &ptargets);
            return Ok(());
        }
        let pgate = pgate.as_ref();
        if matches!(
            pgate,
            Gate::Id
                | Gate::X
                | Gate::Y
                | Gate::Z
                | Gate::H
                | Gate::S
                | Gate::Sdg
                | Gate::T
                | Gate::Tdg
                | Gate::SX
                | Gate::SXdg
                | Gate::Rx(_)
                | Gate::Ry(_)
                | Gate::Rz(_)
                | Gate::P(_)
                | Gate::Fused(_)
        ) || matches!(pgate, Gate::PauliRot(data) if data.axes.len() == 1)
        {
            let target = ptargets[0];
            let mat = pgate.matrix_2x2();
            if pgate.is_diagonal_1q() {
                self.apply_global_diagonal_1q(target, mat[0][0], mat[1][1]);
            } else {
                self.apply_global_1q(target, mat);
            }
            return Ok(());
        }
        self.apply_global_multi_qubit(pgate, &ptargets)
    }

    fn unsupported(&self, operation: &str) -> PrismError {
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

    fn apply_instructions(&mut self, instructions: &[Instruction]) -> Result<()> {
        if self.circuit_check_pending.replace(false) && self.context.size() > 1 {
            self.check_circuit_agreement(instructions)?;
        }
        if self.relabel && self.global_qubits > 0 {
            return self.apply_planned(instructions);
        }
        for instruction in instructions {
            self.apply(instruction)?;
        }
        Ok(())
    }

    fn init(&mut self, num_qubits: usize, num_classical_bits: usize) -> Result<()> {
        let local_qubits = self.prepare_shard(num_qubits, num_classical_bits)?;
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
        let ready = self.inner.init(local_qubits, num_classical_bits);
        self.fail_together_local(ready)?;
        let len = 1usize << local_qubits;
        let start = self.context.rank() * len;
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
    /// A Z factor on a rank bit is a constant sign for the whole slice, so
    /// observables whose X and Y factors are all local need no slice exchange.
    /// X and Y factors on rank bits displace the bra by the same rank offset for
    /// every amplitude, so however many there are they name one partner rank, and
    /// one slice exchange covers them. That is the direct route rather than a
    /// relabel because relabeling mutates the state, which a `&self` query cannot
    /// do. The exchange streams in power of two tiles within `exchange_chunk`, so
    /// the receive buffer is one tile. Partial norm and observable terms from
    /// each rank gather in one collective and sum in rank order so every rank gets
    /// identical bits.
    ///
    /// Collective: every rank must call it with identical observables.
    fn pauli_expectations(&self, observables: &[Vec<PauliTerm>]) -> Result<Vec<f64>> {
        let comm = self.context.comm();
        let local_qubits = self.local_qubits();
        let local_mask = (1usize << local_qubits) - 1;
        let state = self.inner.state.as_slice();
        let tile = 1usize << self.exchange_chunk.min(state.len()).ilog2();
        let tile_mask = tile - 1;
        let mut recv: Vec<Complex64> = Vec::new();

        let mut masks = Vec::with_capacity(observables.len());
        for observable in observables {
            masks.push(crate::observable::pauli_masks(observable, self.num_qubits)?);
        }

        let stride = 1 + observables.len();
        let mut partials = Vec::with_capacity(stride);
        partials.push(crate::backend::state_norm_sqr(state));
        for &(xmask, zmask, num_y) in &masks {
            let xphys = self.to_physical_mask(xmask);
            let zphys = self.to_physical_mask(zmask);
            let (xlocal, zlocal) = (xphys & local_mask, zphys & local_mask);
            let partner_bits = xphys >> local_qubits;
            let sandwich = if partner_bits == 0 {
                crate::backend::pauli_eval::pauli_sandwich(state, state, xlocal, zlocal, num_y)
            } else {
                // The tile at `base` pairs with the partner tile at `base ^ xhigh`,
                // XORed within by `xlow`; the Z sign splits the same way, so each
                // tile is one exchange and one sandwich.
                let partner = self.context.rank() ^ partner_bits;
                let (xhigh, xlow, zlow) =
                    (xlocal & !tile_mask, xlocal & tile_mask, zlocal & tile_mask);
                recv.resize(tile, Complex64::new(0.0, 0.0));
                let mut sum = Complex64::new(0.0, 0.0);
                for base in (0..state.len()).step_by(tile) {
                    let src = base ^ xhigh;
                    comm.sendrecv_c64(partner, &state[src..src + tile], &mut recv);
                    let part = crate::backend::pauli_eval::pauli_sandwich(
                        &recv,
                        &state[base..base + tile],
                        xlow,
                        zlow,
                        num_y,
                    );
                    if (base & zlocal).count_ones() & 1 == 1 {
                        sum -= part;
                    } else {
                        sum += part;
                    }
                }
                sum
            };
            let rank_parity = (self.context.rank() & (zphys >> local_qubits)).count_ones() & 1;
            let signed = if rank_parity == 1 {
                -sandwich.re
            } else {
                sandwich.re
            };
            partials.push(signed);
        }

        let gathered = comm.allgather_f64(&partials);
        let mut totals = vec![0.0f64; stride];
        for chunk in gathered.chunks_exact(stride) {
            for (total, &part) in totals.iter_mut().zip(chunk) {
                *total += part;
            }
        }
        let norm = totals[0];
        let values = totals[1..]
            .iter()
            .map(|&total| if norm == 0.0 { 0.0 } else { total / norm })
            .collect();
        Ok(values)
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
            let state = self.inner.state.as_slice();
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
            let norm_sq = self.inner.pending_norm * self.inner.pending_norm;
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
        let block = dense_reduced_density(&self.inner.state, self.local_qubits(), &positions);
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
