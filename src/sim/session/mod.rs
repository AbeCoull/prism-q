//! Persistent simulation sessions with incremental execution, native
//! projection/measurement/reset, exact backend migration, and checkpointing.

mod checkpoint;
mod migrate;
mod ops;

pub use checkpoint::SessionCheckpoint;

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::backend::Backend;
use crate::backend::density_matrix::DensityMatrixBackend;
use crate::backend::mps::MpsBackend;
use crate::backend::product::ProductStateBackend;
use crate::backend::sparse::SparseBackend;
use crate::backend::stabilizer::StabilizerBackend;
use crate::backend::statevector::StatevectorBackend;
use crate::error::{PrismError, Result};
use crate::limits::{Limits, ResolvedLimits};
use crate::metadata::ResolvedBackend;
use crate::sim::BackendKind;

pub(super) enum SessionState {
    Statevector(Box<StatevectorBackend>),
    DensityMatrix(Box<DensityMatrixBackend>),
    Stabilizer(Box<StabilizerBackend>),
    Product(Box<ProductStateBackend>),
    Sparse(Box<SparseBackend>),
    Mps(Box<MpsBackend>),
}

macro_rules! dispatch_state {
    ($self:expr, $b:ident => $body:expr) => {
        match $self {
            SessionState::Statevector($b) => $body,
            SessionState::DensityMatrix($b) => $body,
            SessionState::Stabilizer($b) => $body,
            SessionState::Product($b) => $body,
            SessionState::Sparse($b) => $body,
            SessionState::Mps($b) => $body,
        }
    };
}

impl SessionState {
    pub(super) fn resolved_backend(&self) -> ResolvedBackend {
        match self {
            Self::Statevector(_) => ResolvedBackend::Statevector,
            Self::DensityMatrix(_) => ResolvedBackend::DensityMatrix,
            Self::Stabilizer(_) => ResolvedBackend::Stabilizer,
            Self::Product(_) => ResolvedBackend::ProductState,
            Self::Sparse(_) => ResolvedBackend::Sparse,
            Self::Mps(_) => ResolvedBackend::Mps,
        }
    }

    pub(super) fn is_gpu_resident(&self) -> bool {
        #[cfg(feature = "gpu")]
        {
            match self {
                Self::Statevector(sv) => sv.is_gpu_resident(),
                Self::DensityMatrix(dm) => dm.is_gpu_resident(),
                _ => false,
            }
        }
        #[cfg(not(feature = "gpu"))]
        {
            false
        }
    }

    pub(super) fn as_backend(&self) -> &dyn Backend {
        dispatch_state!(self, b => b.as_ref())
    }

    pub(super) fn as_backend_mut(&mut self) -> &mut dyn Backend {
        dispatch_state!(self, b => b.as_mut())
    }

    pub(super) fn rng(&self) -> &ChaCha8Rng {
        dispatch_state!(self, b => b.rng())
    }

    pub(super) fn rng_mut(&mut self) -> &mut ChaCha8Rng {
        dispatch_state!(self, b => b.rng_mut())
    }

    pub(super) fn set_rng(&mut self, rng: ChaCha8Rng) {
        dispatch_state!(self, b => b.set_rng(rng))
    }

    pub(super) fn memory_usage_bytes(&self) -> usize {
        dispatch_state!(self, b => b.memory_usage_bytes())
    }
}

/// Persistent stateful quantum execution session.
///
/// Retains the active backend, quantum state, RNG stream, classical register,
/// and resource limits across incremental circuit, gate, unitary, channel,
/// measurement, projection, reset, and checkpoint operations.
///
/// With [`BackendKind::Auto`], a session starts in [`ProductStateBackend`]
/// (`O(n)` memory) and performs exact, resource-checked migrations only when an
/// operation requires a richer representation (`Product -> Stabilizer` for
/// Clifford entangling gates, `-> Statevector` for general pure evolution, and
/// `-> DensityMatrix` for exact mixed-state channels). Explicit backends stay
/// pinned and return [`PrismError::BackendUnsupported`] on incompatible operations.
pub struct Session {
    pub(super) num_qubits: usize,
    pub(super) requested_kind: BackendKind,
    pub(super) state: SessionState,
    pub(super) classical_bits: Vec<bool>,
    pub(super) limits: ResolvedLimits,
    pub(super) normalized: bool,
    pub(super) product_clifford_only: bool,
    pub(super) initial_seed: u64,
    /// Deferred immutable host statevector checkpoint awaiting either a read-only
    /// query (zero copy), a fused first single-qubit gate pass, or materialization.
    pub(super) pending_restore: Option<SessionCheckpoint>,
}

impl Session {
    /// Create a persistent simulation session initialized in `|0...0>`.
    ///
    /// # Errors
    /// Returns `InvalidParameter` if `num_qubits == 0`.
    /// Returns `BackendUnsupported` if `backend` is not supported for persistent
    /// sessions.
    /// Returns `ResourceLimit` if the requested explicit backend exceeds host
    /// memory limits.
    pub fn new(num_qubits: usize, backend: BackendKind, seed: u64) -> Result<Self> {
        Self::with_limits(num_qubits, backend, seed, &Limits::default())
    }

    /// Create a persistent simulation session with explicit [`Limits`].
    pub fn with_limits(
        num_qubits: usize,
        backend: BackendKind,
        seed: u64,
        limits: &Limits,
    ) -> Result<Self> {
        if num_qubits == 0 {
            return Err(PrismError::InvalidParameter {
                message: "session requires at least one qubit".into(),
            });
        }
        let resolved_limits = ResolvedLimits::resolve(Some(limits));
        let state = init_session_state(num_qubits, &backend, seed, &resolved_limits)?;
        Ok(Self {
            num_qubits,
            requested_kind: backend,
            state,
            classical_bits: Vec::new(),
            limits: resolved_limits,
            normalized: true,
            product_clifford_only: true,
            initial_seed: seed,
            pending_restore: None,
        })
    }

    /// Number of qubits managed by this session.
    pub fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// Current classical register width.
    pub fn num_classical_bits(&self) -> usize {
        self.classical_bits.len()
    }

    /// Classical bit values recorded by measurements in this session.
    pub fn classical_results(&self) -> &[bool] {
        &self.classical_bits
    }

    /// Active simulation backend representation.
    pub fn backend(&self) -> ResolvedBackend {
        self.state.resolved_backend()
    }

    /// Approximate host memory footprint of the active session state in bytes.
    pub fn memory_usage(&self) -> usize {
        self.state.memory_usage_bytes()
            + self.classical_bits.capacity() * std::mem::size_of::<bool>()
    }

    /// Whether the quantum state is currently normalized.
    ///
    /// Becomes `false` after `project(qubit, outcome, false)` and returns to
    /// `true` after `normalize()` or `reset_all()`.
    pub fn is_normalized(&self) -> bool {
        self.normalized
    }

    /// Reset the entire quantum state to `|0...0>`, clear classical bits, and
    /// restore unit normalization while keeping existing allocations where possible.
    ///
    /// RNG state is preserved across `reset_all` so repeated trajectories advance
    /// the stream deterministically; use [`Self::reseed`] to rewind the RNG.
    pub fn reset_all(&mut self) -> Result<()> {
        self.pending_restore = None;
        let saved_rng = self.state.rng().clone();
        self.state.as_backend_mut().init(self.num_qubits, 0)?;
        self.state.set_rng(saved_rng);
        self.classical_bits.fill(false);
        self.normalized = true;
        self.product_clifford_only = true;
        Ok(())
    }

    /// Re-seed the session's RNG stream.
    pub fn reseed(&mut self, seed: u64) {
        self.state.set_rng(ChaCha8Rng::seed_from_u64(seed));
    }

    pub(super) fn require_normalized(&self, op: &str) -> Result<()> {
        if !self.normalized {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "session state is unnormalized after project(..., normalize=false); \
                     call normalize() before `{op}`"
                ),
            });
        }
        Ok(())
    }

    pub(super) fn check_qubit(&self, qubit: usize) -> Result<()> {
        if qubit >= self.num_qubits {
            return Err(PrismError::InvalidQubit {
                index: qubit,
                register_size: self.num_qubits,
            });
        }
        Ok(())
    }
}

pub(super) fn init_session_state(
    num_qubits: usize,
    kind: &BackendKind,
    seed: u64,
    limits: &ResolvedLimits,
) -> Result<SessionState> {
    match kind {
        BackendKind::Auto => {
            let mut b = ProductStateBackend::with_limits(seed, limits);
            b.init(num_qubits, 0)?;
            Ok(SessionState::Product(Box::new(b)))
        }
        BackendKind::Statevector => {
            let mut b = StatevectorBackend::with_limits(seed, limits);
            b.init(num_qubits, 0)?;
            Ok(SessionState::Statevector(Box::new(b)))
        }
        #[cfg(feature = "gpu")]
        BackendKind::StatevectorGpu { context } => {
            let mut b = StatevectorBackend::with_limits(seed, limits).with_gpu(context.clone());
            b.init(num_qubits, 0)?;
            Ok(SessionState::Statevector(Box::new(b)))
        }
        BackendKind::DensityMatrix => {
            let mut b = DensityMatrixBackend::with_limits(seed, limits);
            b.init(num_qubits, 0)?;
            Ok(SessionState::DensityMatrix(Box::new(b)))
        }
        #[cfg(feature = "gpu")]
        BackendKind::DensityMatrixGpu { context } => {
            let mut b = DensityMatrixBackend::with_limits(seed, limits).with_gpu(context.clone());
            b.init(num_qubits, 0)?;
            Ok(SessionState::DensityMatrix(Box::new(b)))
        }
        BackendKind::Stabilizer => {
            let mut b = StabilizerBackend::with_limits(seed, limits);
            b.init(num_qubits, 0)?;
            Ok(SessionState::Stabilizer(Box::new(b)))
        }
        BackendKind::ProductState => {
            let mut b = ProductStateBackend::with_limits(seed, limits);
            b.init(num_qubits, 0)?;
            Ok(SessionState::Product(Box::new(b)))
        }
        BackendKind::Sparse => {
            let mut b = SparseBackend::with_limits(seed, limits);
            b.init(num_qubits, 0)?;
            Ok(SessionState::Sparse(Box::new(b)))
        }
        BackendKind::Mps { max_bond_dim } => {
            if *max_bond_dim == 0 {
                return Err(PrismError::InvalidParameter {
                    message: "MPS max_bond_dim must be at least 1".into(),
                });
            }
            let mut b = MpsBackend::with_limits(seed, *max_bond_dim, limits);
            b.init(num_qubits, 0)?;
            Ok(SessionState::Mps(Box::new(b)))
        }
        other => Err(PrismError::BackendUnsupported {
            backend: format!("{other:?}"),
            operation: "persistent Session".into(),
        }),
    }
}
