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
//! trajectory of the reset channel, as [`Backend::reset`](crate::backend::Backend::reset) specifies: sample the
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
//! which [`Backend::sample_basis_states`](crate::backend::Backend::sample_basis_states) exposes at the trait level. Circuits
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

mod backend_impl;
mod ops;

use std::sync::Arc;

use num_complex::Complex64;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::backend::statevector::StatevectorBackend;
use crate::distributed::DistributedContext;

#[cfg(test)]
use shard::for_each_gate_qubit;
use shard::required_local_qubits;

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
}
