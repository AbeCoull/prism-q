//! Backend selection and execution planning.
//!
//! Resolves a [`BackendKind`] against a circuit into a buildable plan,
//! including the CPU-vs-GPU accel verdict and the temporal-Clifford split.

mod cost;
mod plan_build;
mod resolve;
mod validate;

use crate::backend::camps::CampsBackend;
use crate::backend::density_matrix::DensityMatrixBackend;
use crate::backend::mps::MpsBackend;
use crate::backend::product::ProductStateBackend;
use crate::backend::sparse::SparseBackend;
use crate::backend::stabilizer::StabilizerBackend;
use crate::backend::statevector::StatevectorBackend;
use crate::backend::tensornetwork::TensorNetworkBackend;
use crate::backend::tn_bp::TensorNetworkBpBackend;
use crate::backend::{Backend, check_state_allocation};
use crate::circuit::{Circuit, Instruction};
use crate::error::{PrismError, Result};
use crate::gates::Gate;
use crate::limits::{LimitKnob, ResolvedLimits};
use crate::sim::unified_pauli::SpdTruncation;

#[cfg(any(feature = "gpu", feature = "distributed"))]
use std::sync::Arc;

#[cfg(feature = "gpu")]
use crate::gpu::GpuContext;

#[cfg(feature = "distributed")]
use crate::backend::distributed_statevector::DistributedStatevectorBackend;
#[cfg(feature = "distributed")]
use crate::distributed::DistributedContext;

use super::metadata::ResolvedBackend;
pub(super) use super::thresholds::{
    AUTO_NOISY_EXACT_MPS_MAX_BOND, AUTO_NOISY_MPS_CAP_HEADROOM, AUTO_NOISY_MPS_FIDELITY_FLOOR,
    AUTO_SPARSE_HIGH_MPS_COST, AUTO_SPARSE_MAX_PROBED_SUPPORT, AUTO_SPARSE_MAX_SCALED_SUPPORT,
    AUTO_SPARSE_MAX_SUPPORT, AUTO_SPARSE_PROBE_MPS_SHARE, AUTO_SPD_AMPLITUDES_PER_TERM,
    MIN_NOISY_EXACT_MPS_DAMPING_QUBITS, MIN_NOISY_EXACT_MPS_JUMP_RATE,
    MIN_NOISY_EXACT_MPS_PAULI_QUBITS, MPS_GATE_CUT_OVERHEAD,
};

pub(crate) use cost::auto_spd_work_budget;
pub(super) use cost::*;
pub(super) use resolve::*;
pub(super) use validate::*;

/// Backend selection for a simulation run.
///
/// `Auto` resolves per call from circuit shape and terminal. Structural
/// pre-passes run before the main family waterfall: independent blocks run per
/// block (Clifford-only circuits from 16 qubits with a block of 2 or more use
/// `FactoredStabilizer`), unitary Clifford+T circuits use the Clifford register
/// or `StabilizerRank` (with bounded ZX phase teleportation when it simplifies
/// the circuit), hypergraph cubic-phase (`CCZ`) circuits route to `CubicPhase`
/// for expectations and marginals, permutation-symmetric circuits route to
/// `OrbitQuotient` for shots, Z/ZZ expectations, and marginals, and damped
/// noisy expectations from 10 qubits route to `PauliPath` when channel damping
/// outpaces non-Clifford rotations and the L1 truncation bound holds. Marginal
/// queries on Clifford+T circuits from 12 qubits that the register declines try
/// Sparse Pauli Dynamics with a work budget below the statevector cap.
///
/// The pruned stabilizer-rank expansion is reachable only through
/// [`run_stabilizer_rank_approx`], never from `Auto`.
///
/// Remaining circuits pass through one shared waterfall:
///
/// 1. No entangling gates -> `ProductState` (`O(n)`)
/// 2. All Clifford gates -> `Stabilizer` (`O(n^2)`), or exact
///    `DeterministicPauli` for unitary expectations
/// 3. Above the statevector memory cap:
///    - `Sparse` when sparse-friendly, structurally bounded within the scaled
///      support cap, or fitting the small-support probe
///    - GPU `RealStatevector` under `AutoGpu` when structurally real and VRAM fits
///    - Local scalar `TensorNetwork` for expectations and marginals when cheaper
///      than MPS
///    - `Sparse` when the scaled support probe fits
///    - CPU `RealStatevector` at `cap + 1` for structurally real circuits without
///      a low-bond exact 1D MPS bound
///    - Otherwise -> `Mps` (bounded bond dimension)
/// 4. At or below the statevector memory cap:
///    - `Sparse` from 16 qubits with exact small support or fitting the
///      small-support probe
///    - Local scalar `TensorNetwork` for expectations and marginals from 18 qubits
///    - Partial independence -> `Factored`
///    - GPU `RealStatevector` or GPU `Statevector` under `AutoGpu` when crossing
///      the device threshold with VRAM to spare
///    - Exact 1D `Mps` (from 20 qubits, nearest-neighbor exact bond at most 16)
///      for shots, expectations, and marginals
///    - CPU `RealStatevector` (from 20 qubits) for eligible dense real circuits
///    - Otherwise -> `Statevector` (with temporal-Clifford prefix split when a
///      long Clifford prefix precedes a non-Clifford tail)
///
/// [`run_stabilizer_rank_approx`]: crate::sim::stabilizer_rank::run_stabilizer_rank_approx
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum BackendKind {
    Auto,
    Statevector,
    /// Tableau simulation for Clifford-only circuits.
    Stabilizer,
    /// Sparse state vector holding only nonzero amplitudes.
    Sparse,
    /// Matrix Product State simulation with a bounded bond dimension.
    Mps {
        max_bond_dim: usize,
    },
    /// Matrix Product Operator mixed-state simulation with a bounded operator
    /// bond dimension.
    ///
    /// Explicit-dispatch only: [`BackendKind::Auto`] never selects it. Evolves
    /// the density operator directly in the real Pauli basis under noiseless
    /// circuits and memoryless 1-qubit and 2-qubit noise channels past the
    /// dense [`BackendKind::DensityMatrix`] qubit ceiling.
    Mpo {
        max_bond_dim: usize,
    },
    /// Clifford-Augmented Matrix Product State simulation with OFD and 20-coset
    /// local-Clifford 2-Renyi disentangling.
    ///
    /// Explicit-dispatch only: [`BackendKind::Auto`] never selects it. Tracks
    /// Clifford layers in an inverse tableau while bounding non-Clifford magic in
    /// an MPS capped at `max_bond_dim`, targeting Clifford-heavy and moderate-magic
    /// circuits where plain MPS saturates.
    Camps {
        max_bond_dim: usize,
    },
    /// Per-qubit product state for circuits without entangling gates.
    ProductState,
    /// Deferred-contraction tensor network for low-treewidth circuits.
    TensorNetwork,
    /// The tensor network with bond truncation at the peak cap.
    ///
    /// An intermediate over the tensor-network peak cap is factored and the
    /// new bond kept only as far as discarding at most `tolerance` of that
    /// cut's squared weight allows; index slicing covers whatever stays above
    /// the cap. `tolerance` must be finite and above zero, since zero is
    /// [`BackendKind::TensorNetwork`]. The run is approximate, so
    /// [`Simulate::require_exact`] rejects it.
    ///
    /// [`Simulate::require_exact`]: crate::sim::Simulate::require_exact
    TensorNetworkBounded {
        tolerance: f64,
    },
    /// Tensor network with Complex Tensor-Cross Interpolation (PRRLU) MPS surrogate
    /// sampling past the dense probability cap.
    ///
    /// Explicit dispatch only: [`BackendKind::Auto`] never selects it. Activates for
    /// batches of at least 200 shots past the dense probability ceiling, builds a
    /// right-canonical MPS up to `max_bond_dim`, and rejects underconverged or
    /// missed needle states when the exact squared norm or 200-sample validation
    /// residual violates the `tolerance` guard. Approximate, so
    /// [`Simulate::require_exact`] rejects it.
    ///
    /// [`Simulate::require_exact`]: crate::sim::Simulate::require_exact
    TensorNetworkTci {
        max_bond_dim: usize,
        tolerance: f64,
    },
    /// Graph-native tensor-network belief propagation with a bounded bond dimension.
    ///
    /// Explicit-dispatch only: [`BackendKind::Auto`] never selects it. Represents the
    /// state directly on the circuit's interaction graph with simple-update SVD
    /// truncation and belief-propagation message passing, plus optional 2x2 plaquette
    /// 1-loop readout. Exact on trees and suited for 25 to 127+ qubit high-girth
    /// heavy-hex and sparse-graph approximate simulation; approximate on loopy girth-4
    /// 2D grids at deep circuits.
    TensorNetworkBp {
        max_bond_dim: usize,
    },
    /// Dynamic split-state simulation for sparse-entanglement circuits.
    Factored,
    /// Clifford+T decomposition into weighted stabilizer branches.
    StabilizerRank,
    /// Superposition of pivoted-Thouless fermionic Gaussian states with rank cap `max_rank`.
    ///
    /// Exact in polynomial `O(depth * n^2)` time for free-fermion circuits (`M_int = 0`)
    /// and when `2^{M_int} <= max_rank`; reports a certified Fubini-Study fidelity lower
    /// bound when quartic interactions trigger rank compression.
    FermionicGaussian {
        max_rank: usize,
    },
    /// Independent Clifford blocks, each on its own tableau.
    FactoredStabilizer,
    /// Exact density-matrix backend for mixed-state evolution.
    ///
    /// Explicit-dispatch only: [`BackendKind::Auto`] never selects it. Stores
    /// `4^n` `Complex64` amplitudes, so the qubit ceiling is roughly half the
    /// statevector cap (14 on a 16 GiB host); `PRISM_MAX_DM_QUBITS` moves it
    /// within that bound. Fused payloads are accepted, with every fusion floor
    /// gated on the `2n`-qubit buffer the backend sweeps rather than on the
    /// circuit width.
    ///
    /// Under an attached noise model this is the exact route: the mixture is
    /// evolved once and every terminal reads it, so shot counts carry sampling
    /// noise only and observables carry none.
    DensityMatrix,
    /// Stochastic Pauli propagation (SPP); serves marginal and observable
    /// queries only.
    StochasticPauli {
        num_samples: usize,
    },
    /// Deterministic sparse Pauli dynamics (SPD); serves marginal and
    /// observable queries only. [`SpdTruncation`] picks between the threshold
    /// policy and the budget one, which holds a fixed term count and so cannot
    /// die at the internal ceiling on growth the budget already caps.
    DeterministicPauli {
        truncation: SpdTruncation,
    },
    /// Heisenberg Pauli propagation through a noise model; serves expectation
    /// values and observable expectations only.
    ///
    /// [`BackendKind::Auto`] also selects this engine for damped noisy expectation
    /// queries from 10 qubits when channel damping outpaces non-Clifford rotations
    /// and the L1 truncation error stays within the target tolerance. Noise
    /// enters as the channel's action on the Pauli basis, which shrinks
    /// coefficients while the circuit's rotations grow the term count, so the
    /// weighted sum stays small exactly when noise outpaces the branching
    /// rotations. Terms below `epsilon` are dropped once the sum exceeds
    /// `max_terms` (0 disables truncation and makes the run exact).
    ///
    /// All standard single-qubit and two-qubit noise channels are supported,
    /// including `Custom` and `Kraus2q` (evaluated through sparse adjoint Pauli
    /// transfer matrices). Channels with no computational Pauli-basis form
    /// (`Leakage`, `Seepage`, and readout error) are rejected.
    PauliPath {
        epsilon: f64,
        max_terms: usize,
    },
    /// Automatic backend selection with GPU acceleration opted in.
    ///
    /// Makes the same shape-based routing decisions as [`BackendKind::Auto`],
    /// but when the selected family (per sub-block, after subsystem
    /// decomposition) has a device capability row and the block clears the
    /// qubit-count crossover with VRAM to spare, that block runs on the
    /// supplied context. Every other choice, and every block that fails the
    /// crossover or VRAM check, runs on the identical CPU path Auto would
    /// take. Device paths resolve soft: an allocation that fails after the
    /// VRAM check degrades to the host, so a missing, unfit, or racing device
    /// stays on CPU rather than erroring.
    ///
    /// Applies to single runs, terminal shot and counts sampling, expectation
    /// values, temporal-Clifford tails, and non-Pauli noisy trajectories.
    #[cfg(feature = "gpu")]
    AutoGpu {
        context: Arc<GpuContext>,
    },
    /// Statevector backed by a CUDA GPU execution context.
    ///
    /// Circuits (or decomposed sub-blocks) with fewer than
    /// [`crate::gpu::min_qubits()`] qubits (tunable via
    /// `PRISM_GPU_MIN_QUBITS`, default [`crate::gpu::MIN_QUBITS_DEFAULT`])
    /// fall back to the host statevector path, since small states do not
    /// survive PCIe and launch-latency overhead.
    ///
    /// Compose with `simulate(...).backend(...).seed(...).run()` to get fusion
    /// plus independent-subsystem decomposition; each sub-block is evaluated
    /// against the crossover independently.
    #[cfg(feature = "gpu")]
    StatevectorGpu {
        context: Arc<GpuContext>,
    },
    /// Density matrix held in device memory on the supplied context.
    ///
    /// Explicit-dispatch only: neither [`BackendKind::Auto`] nor
    /// [`BackendKind::AutoGpu`] selects it. There is no crossover and no host
    /// fallback: every run allocates the `4^n` mixture on the device, after a
    /// budget check against the free VRAM that errors before allocating. An
    /// 11 GiB card holds 14 qubits (4 GiB at 14 plus a `2^n` diagonal scratch;
    /// 15 needs 16 GiB).
    /// Every channel, measurement, and readout sweep runs as a kernel; the
    /// noisy terminals answer from the exact mixture as
    /// [`BackendKind::DensityMatrix`] does.
    #[cfg(feature = "gpu")]
    DensityMatrixGpu {
        context: Arc<GpuContext>,
    },
    /// Stabilizer backend backed by a CUDA GPU tableau.
    ///
    /// Circuits (or decomposed sub-blocks) with fewer than
    /// [`crate::gpu::stabilizer_min_qubits()`] qubits (tunable via
    /// `PRISM_STABILIZER_GPU_MIN_QUBITS`, default
    /// [`crate::gpu::STABILIZER_MIN_QUBITS_DEFAULT`]) fall back to the CPU
    /// stabilizer path, as do circuits with a measurement group shorter than eight, a
    /// reset or a guarded region. Measurement and reset stay on device; probabilities
    /// and exports read back to the CPU algorithms.
    ///
    /// Compose with `simulate(...).backend(...).seed(...).run()` to pick up
    /// independent-subsystem decomposition; non-Clifford circuits are rejected
    /// at dispatch time with the same error shape as [`BackendKind::Stabilizer`].
    #[cfg(feature = "gpu")]
    StabilizerGpu {
        context: Arc<GpuContext>,
    },
    /// Exact state vector distributed across `2^p` ranks via a
    /// [`DistributedContext`]. The low `n - p` qubits are simulated locally with
    /// the standard SIMD kernels; the top `p` qubits select the rank.
    ///
    /// Results are independent of the rank count. With a single rank the path is
    /// identical to [`BackendKind::Statevector`].
    #[cfg(feature = "distributed")]
    StatevectorDistributed {
        context: Arc<DistributedContext>,
    },
    /// Distribute the exact state vector across the ranks of `context`, with each
    /// rank's local shard resident on the CUDA device in `gpu`.
    ///
    /// Exchanges use CUDA-aware MPI when enabled or double-buffered host staging
    /// overlapped with transport progress otherwise.
    #[cfg(all(feature = "distributed", feature = "gpu"))]
    StatevectorDistributedGpu {
        context: Arc<DistributedContext>,
        gpu: Arc<GpuContext>,
    },
}

/// Distributed execution target carrying the rank transport and optional CUDA
/// context for device-resident shards.
#[cfg(feature = "distributed")]
#[derive(Debug, Clone)]
pub(super) struct DistributedTarget {
    pub(super) context: Arc<DistributedContext>,
    #[cfg(feature = "gpu")]
    pub(super) gpu: Option<Arc<GpuContext>>,
}

#[cfg(feature = "distributed")]
impl DistributedTarget {
    pub(super) fn build(
        &self,
        seed: u64,
        limits: &ResolvedLimits,
    ) -> DistributedStatevectorBackend {
        let backend =
            DistributedStatevectorBackend::with_limits(self.context.clone(), seed, limits);
        #[cfg(feature = "gpu")]
        if let Some(gpu) = self.gpu.as_ref() {
            return backend.with_gpu(gpu.clone());
        }
        backend
    }

    #[cfg(feature = "gpu")]
    pub(super) fn is_gpu(&self) -> bool {
        self.gpu.is_some()
    }
}

impl BackendKind {
    /// Distributed execution target carried by this kind, if any.
    #[cfg(feature = "distributed")]
    pub(super) fn distributed_target(&self) -> Option<DistributedTarget> {
        match self {
            BackendKind::StatevectorDistributed { context } => Some(DistributedTarget {
                context: context.clone(),
                #[cfg(feature = "gpu")]
                gpu: None,
            }),
            #[cfg(feature = "gpu")]
            BackendKind::StatevectorDistributedGpu { context, gpu } => Some(DistributedTarget {
                context: context.clone(),
                gpu: Some(gpu.clone()),
            }),
            _ => None,
        }
    }
    /// Whether this kind uses automatic shape-based routing. True for
    /// [`BackendKind::Auto`] and its GPU-accelerated sibling
    /// [`BackendKind::AutoGpu`], which make identical routing decisions and
    /// differ only in whether a cleared statevector or stabilizer block runs on
    /// the device.
    #[inline]
    pub(crate) fn is_auto(&self) -> bool {
        match self {
            BackendKind::Auto => true,
            #[cfg(feature = "gpu")]
            BackendKind::AutoGpu { .. } => true,
            _ => false,
        }
    }

    /// False for the engines without a per-shot pure state: stabilizer rank,
    /// Pauli propagation, density matrix. The density matrix still serves a
    /// noise model, by evolving the mixture once and sampling the exact
    /// distribution, so its noisy terminals route around the trajectory engine
    /// rather than through it.
    pub(crate) fn supports_noisy_per_shot(&self) -> bool {
        !matches!(
            self,
            BackendKind::StabilizerRank
                | BackendKind::FermionicGaussian { .. }
                | BackendKind::StochasticPauli { .. }
                | BackendKind::DeterministicPauli { .. }
                | BackendKind::PauliPath { .. }
                | BackendKind::Mpo { .. }
        ) && !self.is_density_matrix()
    }

    /// True for the two kinds that hold the exact mixture, host or device.
    pub(crate) fn is_density_matrix(&self) -> bool {
        match self {
            BackendKind::DensityMatrix => true,
            #[cfg(feature = "gpu")]
            BackendKind::DensityMatrixGpu { .. } => true,
            _ => false,
        }
    }

    /// True for kinds that can run non-Pauli channels (damping, thermal
    /// relaxation, custom Kraus): the trajectory engine everywhere except the
    /// density matrix, which applies the channel to the mixture instead.
    pub(crate) fn supports_general_noise(&self) -> bool {
        match self {
            BackendKind::Auto
            | BackendKind::Statevector
            | BackendKind::Sparse
            | BackendKind::Mps { .. }
            | BackendKind::Mpo { .. }
            | BackendKind::Camps { .. }
            | BackendKind::ProductState
            | BackendKind::Factored
            | BackendKind::TensorNetwork
            | BackendKind::TensorNetworkBounded { .. }
            | BackendKind::TensorNetworkTci { .. }
            | BackendKind::TensorNetworkBp { .. }
            | BackendKind::DensityMatrix => true,
            #[cfg(feature = "gpu")]
            BackendKind::AutoGpu { .. }
            | BackendKind::StatevectorGpu { .. }
            | BackendKind::DensityMatrixGpu { .. } => true,
            #[cfg(feature = "distributed")]
            BackendKind::StatevectorDistributed { .. } => true,
            #[cfg(all(feature = "distributed", feature = "gpu"))]
            BackendKind::StatevectorDistributedGpu { .. } => true,
            _ => false,
        }
    }

    pub(crate) fn is_stabilizer_family(&self) -> bool {
        matches!(
            self,
            BackendKind::Stabilizer | BackendKind::FactoredStabilizer
        ) || {
            #[cfg(feature = "gpu")]
            {
                matches!(self, BackendKind::StabilizerGpu { .. })
            }
            #[cfg(not(feature = "gpu"))]
            {
                false
            }
        }
    }

    pub(crate) fn general_noise_backend_names() -> String {
        let mut names = vec!["Auto"];
        #[cfg(feature = "gpu")]
        names.push("AutoGpu");
        names.push("Statevector");
        #[cfg(feature = "gpu")]
        names.push("StatevectorGpu");
        #[cfg(feature = "distributed")]
        names.push("StatevectorDistributed");
        #[cfg(all(feature = "distributed", feature = "gpu"))]
        names.push("StatevectorDistributedGpu");
        names.extend([
            "Sparse",
            "Mps",
            "Mpo",
            "Camps",
            "ProductState",
            "Factored",
            "TensorNetwork",
            "TensorNetworkBounded",
            "TensorNetworkTci",
            "TensorNetworkBp",
            "DensityMatrix",
        ]);
        #[cfg(feature = "gpu")]
        names.push("DensityMatrixGpu");
        let last = names.pop().expect("at least one name");
        format!("{}, or {last}", names.join(", "))
    }
}

#[cfg(all(test, feature = "gpu"))]
mod gpu_tests;

#[cfg(test)]
mod matrix_tests;
