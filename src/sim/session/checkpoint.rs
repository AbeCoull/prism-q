//! Immutable, representation-aware simulation checkpoints, fast in-place
//! restoration, and independent session branching.

use std::sync::Arc;

use num_complex::Complex64;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use super::{Session, SessionState};
use crate::backend::density_matrix::DensityMatrixBackend;
use crate::backend::mps::MpsBackend;
use crate::backend::product::ProductStateBackend;
use crate::backend::sparse::SparseBackend;
use crate::backend::stabilizer::StabilizerBackend;
use crate::backend::statevector::StatevectorBackend;
use crate::error::{PrismError, Result};
#[cfg(feature = "gpu")]
use crate::gpu::{GpuBuffer, GpuContext};
use crate::limits::{LimitKnob, ResolvedLimits};
use crate::metadata::ResolvedBackend;
use crate::sim::BackendKind;

/// Minimum qubit width for deferred host statevector restoration (`pending_restore`).
const DEFER_RESTORE_MIN_QUBITS: usize = 14;

enum CheckpointPayload {
    Statevector(Arc<Vec<Complex64>>),
    DensityMatrix(Vec<Complex64>),
    #[cfg(feature = "gpu")]
    GpuStatevector {
        ctx: Arc<GpuContext>,
        buffer: GpuBuffer<f64>,
        pending_norm: f64,
    },
    #[cfg(feature = "gpu")]
    GpuDensityMatrix {
        ctx: Arc<GpuContext>,
        buffer: GpuBuffer<f64>,
    },
    Stabilizer(Box<StabilizerBackend>),
    Product(Box<ProductStateBackend>),
    Sparse(Box<SparseBackend>),
    Mps(Box<MpsBackend>),
}

struct CheckpointInner {
    num_qubits: usize,
    requested_kind: BackendKind,
    resolved_backend: ResolvedBackend,
    is_gpu: bool,
    payload: CheckpointPayload,
    classical_bits: Vec<bool>,
    rng: ChaCha8Rng,
    limits: ResolvedLimits,
    normalized: bool,
    product_clifford_only: bool,
    initial_seed: u64,
    logical_bytes: usize,
}

/// Immutable, representation-aware snapshot of a [`Session`].
///
/// Captures the quantum state in its native backend representation, classical
/// register, RNG stream, normalization state, and resource limits, while
/// excluding transient execution scratch buffers.
///
/// Cloning a `SessionCheckpoint` increments an `Arc` reference count (`O(1)`).
/// Restoring into a compatible [`Session`] copies directly into the session's
/// existing uniquely-owned state buffer without heap reallocation.
#[derive(Clone)]
pub struct SessionCheckpoint {
    inner: Arc<CheckpointInner>,
}

const _: () = {
    fn assert_send_sync<T: Send + Sync>() {}
    let _ = assert_send_sync::<SessionCheckpoint>;
};

impl SessionCheckpoint {
    pub(super) fn host_sv_slice(&self) -> Option<&[Complex64]> {
        match &self.inner.payload {
            CheckpointPayload::Statevector(buf) => Some(buf.as_slice()),
            _ => None,
        }
    }

    pub(super) fn host_sv_arc(&self) -> Option<&Arc<Vec<Complex64>>> {
        match &self.inner.payload {
            CheckpointPayload::Statevector(buf) => Some(buf),
            _ => None,
        }
    }

    /// Number of qubits stored in this checkpoint.
    pub fn num_qubits(&self) -> usize {
        self.inner.num_qubits
    }

    /// Active backend representation captured by this checkpoint.
    pub fn backend(&self) -> ResolvedBackend {
        self.inner.resolved_backend
    }

    /// Logical memory owned by the checkpoint's saved state in bytes.
    pub fn memory_usage(&self) -> usize {
        self.inner.logical_bytes
    }

    /// Whether the saved state was normalized when checkpointed.
    pub fn is_normalized(&self) -> bool {
        self.inner.normalized
    }

    /// Number of classical bits captured by this checkpoint.
    pub fn num_classical_bits(&self) -> usize {
        self.inner.classical_bits.len()
    }
}

fn clone_vec_checked(
    src: &[Complex64],
    num_qubits: usize,
    is_density_matrix: bool,
    limits: &ResolvedLimits,
) -> Result<Vec<Complex64>> {
    if is_density_matrix {
        crate::backend::check_state_allocation(
            "SessionCheckpoint",
            num_qubits,
            limits.density_matrix_qubits,
            LimitKnob::DensityMatrixQubits,
        )?;
    } else {
        crate::backend::check_state_allocation(
            "SessionCheckpoint",
            num_qubits,
            limits.statevector_qubits,
            LimitKnob::StatevectorQubits,
        )?;
    }
    let mut buf = Vec::new();
    crate::backend::reserve_dense_output(&mut buf, src.len(), "SessionCheckpoint", "state copy")?;
    buf.extend_from_slice(src);
    Ok(buf)
}

impl Session {
    /// Flush any deferred host statevector restore into the session's reusable
    /// uniquely-owned buffer.
    pub(super) fn materialize_pending_restore(&mut self) -> Result<()> {
        let Some(cp) = self.pending_restore.take() else {
            return Ok(());
        };
        let Some(slice) = cp.host_sv_slice() else {
            return Ok(());
        };
        if let SessionState::Statevector(sv) = &mut self.state {
            sv.load_host_state_in_place(slice, self.num_qubits, 0)?;
        }
        Ok(())
    }

    /// Capture an immutable checkpoint of the session's logical state.
    ///
    /// Preserves the native backend representation (including device-resident
    /// GPU buffers via D2D copy with zero PCIe transfer, and no dense
    /// materialization for stabilizer, product, sparse, or MPS sessions) and
    /// excludes transient kernel scratch buffers.
    ///
    /// # Errors
    /// Returns `ResourceLimit` if allocating the checkpoint copy would exceed
    /// the session's memory or VRAM limits, leaving the session unchanged.
    pub fn checkpoint(&mut self) -> Result<SessionCheckpoint> {
        let resolved_backend = self.state.resolved_backend();
        let rng = self.state.rng().clone();
        if let Some(cp) = &self.pending_restore
            && let Some(buf_arc) = cp.host_sv_arc()
        {
            let state_bytes = buf_arc.len() * std::mem::size_of::<Complex64>();
            let logical_bytes =
                state_bytes + self.classical_bits.len() * std::mem::size_of::<bool>();
            return Ok(SessionCheckpoint {
                inner: Arc::new(CheckpointInner {
                    num_qubits: self.num_qubits,
                    requested_kind: self.requested_kind.clone(),
                    resolved_backend,
                    is_gpu: false,
                    payload: CheckpointPayload::Statevector(Arc::clone(buf_arc)),
                    classical_bits: self.classical_bits.clone(),
                    rng,
                    limits: self.limits,
                    normalized: self.normalized,
                    product_clifford_only: self.product_clifford_only,
                    initial_seed: self.initial_seed,
                    logical_bytes,
                }),
            });
        }

        let (payload, state_bytes) = match &mut self.state {
            SessionState::Statevector(sv) => {
                #[cfg(feature = "gpu")]
                if sv.is_gpu_resident() {
                    let (ctx, buffer, pending_norm) =
                        sv.duplicate_gpu_buffer("SessionCheckpoint")?;
                    let bytes = buffer.len() * std::mem::size_of::<f64>();
                    (
                        CheckpointPayload::GpuStatevector {
                            ctx,
                            buffer,
                            pending_norm,
                        },
                        bytes,
                    )
                } else {
                    let slice = sv.ensure_folded_state();
                    let copy = clone_vec_checked(slice, self.num_qubits, false, &self.limits)?;
                    let bytes = copy.len() * std::mem::size_of::<Complex64>();
                    (CheckpointPayload::Statevector(Arc::new(copy)), bytes)
                }
                #[cfg(not(feature = "gpu"))]
                {
                    let slice = sv.ensure_folded_state();
                    let copy = clone_vec_checked(slice, self.num_qubits, false, &self.limits)?;
                    let bytes = copy.len() * std::mem::size_of::<Complex64>();
                    (CheckpointPayload::Statevector(Arc::new(copy)), bytes)
                }
            }
            SessionState::DensityMatrix(dm) => {
                #[cfg(feature = "gpu")]
                if dm.is_gpu_resident() {
                    let (ctx, buffer) = dm.duplicate_gpu_buffer("SessionCheckpoint")?;
                    let bytes = buffer.len() * std::mem::size_of::<f64>();
                    (CheckpointPayload::GpuDensityMatrix { ctx, buffer }, bytes)
                } else {
                    let slice = dm.raw_rho_slice();
                    let copy = clone_vec_checked(slice, self.num_qubits, true, &self.limits)?;
                    let bytes = copy.len() * std::mem::size_of::<Complex64>();
                    (CheckpointPayload::DensityMatrix(copy), bytes)
                }
                #[cfg(not(feature = "gpu"))]
                {
                    let slice = dm.raw_rho_slice();
                    let copy = clone_vec_checked(slice, self.num_qubits, true, &self.limits)?;
                    let bytes = copy.len() * std::mem::size_of::<Complex64>();
                    (CheckpointPayload::DensityMatrix(copy), bytes)
                }
            }
            SessionState::Stabilizer(stab) => {
                let bytes = stab.memory_usage_bytes();
                (CheckpointPayload::Stabilizer(stab.clone()), bytes)
            }
            SessionState::Product(prod) => {
                let bytes = prod.memory_usage_bytes();
                (CheckpointPayload::Product(prod.clone()), bytes)
            }
            SessionState::Sparse(sparse) => {
                let bytes = sparse.memory_usage_bytes();
                (
                    CheckpointPayload::Sparse(Box::new(sparse.clone_logical())),
                    bytes,
                )
            }
            SessionState::Mps(mps) => {
                let bytes = mps.memory_usage_bytes();
                (CheckpointPayload::Mps(mps.clone()), bytes)
            }
        };

        let is_gpu = self.state.is_gpu_resident();
        let logical_bytes = state_bytes + self.classical_bits.len() * std::mem::size_of::<bool>();
        Ok(SessionCheckpoint {
            inner: Arc::new(CheckpointInner {
                num_qubits: self.num_qubits,
                requested_kind: self.requested_kind.clone(),
                resolved_backend,
                is_gpu,
                payload,
                classical_bits: self.classical_bits.clone(),
                rng,
                limits: self.limits,
                normalized: self.normalized,
                product_clifford_only: self.product_clifford_only,
                initial_seed: self.initial_seed,
                logical_bytes,
            }),
        })
    }

    /// Restore this session's state from `checkpoint`, rewinding the RNG stream
    /// so subsequent execution replays deterministically.
    ///
    /// On host CPU `Statevector` sessions (`num_qubits >= 14`), restoration is
    /// deferred until mutation so read-only queries avoid copying and a leading
    /// single-qubit gate fuses restoration with the first gate pass. On smaller
    /// host states, `DensityMatrix`, and GPU sessions, restoration overwrites the
    /// existing buffer in place with zero heap or VRAM reallocation.
    ///
    /// # Errors
    /// Returns `InvalidParameter` if `checkpoint.num_qubits() != self.num_qubits`,
    /// leaving the session unchanged.
    pub fn restore(&mut self, checkpoint: &SessionCheckpoint) -> Result<()> {
        self.restore_with_rng(checkpoint, true)
    }

    /// Restore this session's state from `checkpoint`, optionally preserving the
    /// session's current RNG stream (`restore_rng = false`) for independent
    /// stochastic trajectories.
    pub fn restore_with_rng(
        &mut self,
        checkpoint: &SessionCheckpoint,
        restore_rng: bool,
    ) -> Result<()> {
        let inner = &checkpoint.inner;
        if inner.num_qubits != self.num_qubits {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "checkpoint width ({} qubits) does not match session width ({} qubits)",
                    inner.num_qubits, self.num_qubits
                ),
            });
        }
        if !self.is_auto()
            && (inner.resolved_backend != self.state.resolved_backend()
                || inner.is_gpu != self.state.is_gpu_resident())
        {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "checkpoint backend {:?} (gpu={}) does not match explicit session backend {:?} (gpu={})",
                    inner.resolved_backend,
                    inner.is_gpu,
                    self.state.resolved_backend(),
                    self.state.is_gpu_resident()
                ),
            });
        }

        let target_rng = if restore_rng {
            inner.rng.clone()
        } else {
            self.state.rng().clone()
        };

        self.pending_restore = None;
        match (&mut self.state, &inner.payload) {
            (SessionState::Statevector(sv), CheckpointPayload::Statevector(buf)) => {
                #[cfg(feature = "gpu")]
                let is_gpu = sv.is_gpu_resident();
                #[cfg(not(feature = "gpu"))]
                let is_gpu = false;
                if !is_gpu && self.num_qubits >= DEFER_RESTORE_MIN_QUBITS {
                    sv.set_rng(target_rng);
                    self.pending_restore = Some(checkpoint.clone());
                } else {
                    sv.load_host_state_in_place(buf, self.num_qubits, 0)?;
                    sv.set_rng(target_rng);
                }
            }
            (SessionState::DensityMatrix(dm), CheckpointPayload::DensityMatrix(buf)) => {
                dm.load_host_rho_in_place(buf, self.num_qubits, 0)?;
                dm.set_rng(target_rng);
            }
            #[cfg(feature = "gpu")]
            (
                SessionState::Statevector(sv),
                CheckpointPayload::GpuStatevector {
                    buffer,
                    pending_norm,
                    ..
                },
            ) if sv.is_gpu_resident() => {
                sv.restore_gpu_buffer(buffer, *pending_norm)?;
                sv.set_rng(target_rng);
            }
            #[cfg(feature = "gpu")]
            (
                SessionState::DensityMatrix(dm),
                CheckpointPayload::GpuDensityMatrix { buffer, .. },
            ) if dm.is_gpu_resident() => {
                dm.restore_gpu_buffer(buffer)?;
                dm.set_rng(target_rng);
            }
            (_, payload) => {
                let restored = materialize_state_from_payload(
                    payload,
                    self.num_qubits,
                    &self.limits,
                    target_rng,
                )?;
                self.state = restored;
            }
        }

        self.classical_bits.clear();
        self.classical_bits.extend_from_slice(&inner.classical_bits);
        self.normalized = inner.normalized;
        self.product_clifford_only = inner.product_clifford_only;
        Ok(())
    }

    /// Create an independent branch of this session starting from its current state.
    ///
    /// Allocates the branch state directly in a single copy (no intermediate
    /// checkpoint buffer). Pass `Some(seed)` to give the branch an independent RNG
    /// stream, or `None` to clone the exact current RNG state for deterministic replay.
    pub fn fork(&mut self, seed: Option<u64>) -> Result<Session> {
        let rng = match seed {
            Some(s) => ChaCha8Rng::seed_from_u64(s),
            None => self.state.rng().clone(),
        };
        let state = if let Some(cp) = &self.pending_restore {
            materialize_state_from_payload(&cp.inner.payload, self.num_qubits, &self.limits, rng)?
        } else {
            clone_session_state(&mut self.state, self.num_qubits, &self.limits, rng)?
        };
        Ok(Session {
            num_qubits: self.num_qubits,
            requested_kind: self.requested_kind.clone(),
            state,
            classical_bits: self.classical_bits.clone(),
            limits: self.limits,
            normalized: self.normalized,
            product_clifford_only: self.product_clifford_only,
            initial_seed: seed.unwrap_or(self.initial_seed),
            pending_restore: None,
        })
    }

    /// Construct a fresh, independent [`Session`] from an immutable
    /// [`SessionCheckpoint`]. Valid even after the original session is dropped.
    ///
    /// Pass `Some(seed)` for an independent RNG stream or `None` to inherit the
    /// checkpoint's saved RNG state.
    pub fn from_checkpoint(checkpoint: &SessionCheckpoint, seed: Option<u64>) -> Result<Session> {
        let inner = &checkpoint.inner;
        let rng = match seed {
            Some(s) => ChaCha8Rng::seed_from_u64(s),
            None => inner.rng.clone(),
        };
        let state =
            materialize_state_from_payload(&inner.payload, inner.num_qubits, &inner.limits, rng)?;
        Ok(Session {
            num_qubits: inner.num_qubits,
            requested_kind: inner.requested_kind.clone(),
            state,
            classical_bits: inner.classical_bits.clone(),
            limits: inner.limits,
            normalized: inner.normalized,
            product_clifford_only: inner.product_clifford_only,
            initial_seed: seed.unwrap_or(inner.initial_seed),
            pending_restore: None,
        })
    }
}

fn clone_session_state(
    state: &mut SessionState,
    num_qubits: usize,
    limits: &ResolvedLimits,
    rng: ChaCha8Rng,
) -> Result<SessionState> {
    match state {
        SessionState::Statevector(sv) => {
            #[cfg(feature = "gpu")]
            if sv.is_gpu_resident() {
                let (ctx, buffer, pending_norm) = sv.duplicate_gpu_buffer("Session::fork")?;
                let mut copy = StatevectorBackend::with_limits(0, limits);
                copy.init_from_gpu_buffer(ctx, &buffer, num_qubits, pending_norm)?;
                copy.set_rng(rng);
                return Ok(SessionState::Statevector(Box::new(copy)));
            }
            crate::backend::check_state_allocation(
                "Session::fork",
                num_qubits,
                limits.statevector_qubits,
                LimitKnob::StatevectorQubits,
            )?;
            let slice = sv.ensure_folded_state();
            let mut copy = StatevectorBackend::with_limits(0, limits);
            copy.load_host_state_in_place(slice, num_qubits, 0)?;
            copy.set_rng(rng);
            Ok(SessionState::Statevector(Box::new(copy)))
        }
        SessionState::DensityMatrix(dm) => {
            #[cfg(feature = "gpu")]
            if dm.is_gpu_resident() {
                let (ctx, buffer) = dm.duplicate_gpu_buffer("Session::fork")?;
                let mut copy = DensityMatrixBackend::with_limits(0, limits);
                copy.init_from_gpu_buffer(ctx, &buffer, num_qubits)?;
                copy.set_rng(rng);
                return Ok(SessionState::DensityMatrix(Box::new(copy)));
            }
            crate::backend::check_state_allocation(
                "Session::fork",
                num_qubits,
                limits.density_matrix_qubits,
                LimitKnob::DensityMatrixQubits,
            )?;
            let slice = dm.raw_rho_slice();
            let mut copy = DensityMatrixBackend::with_limits(0, limits);
            copy.load_host_rho_in_place(slice, num_qubits, 0)?;
            copy.set_rng(rng);
            Ok(SessionState::DensityMatrix(Box::new(copy)))
        }
        SessionState::Stabilizer(stab) => {
            let mut copy = stab.clone();
            copy.set_rng(rng);
            Ok(SessionState::Stabilizer(copy))
        }
        SessionState::Product(prod) => {
            let mut copy = prod.clone();
            copy.set_rng(rng);
            Ok(SessionState::Product(copy))
        }
        SessionState::Sparse(sparse) => {
            let mut copy = sparse.clone_logical();
            copy.set_rng(rng);
            Ok(SessionState::Sparse(Box::new(copy)))
        }
        SessionState::Mps(mps) => {
            let mut copy = mps.clone();
            copy.set_rng(rng);
            Ok(SessionState::Mps(copy))
        }
    }
}

fn materialize_state_from_payload(
    payload: &CheckpointPayload,
    num_qubits: usize,
    limits: &ResolvedLimits,
    rng: ChaCha8Rng,
) -> Result<SessionState> {
    match payload {
        CheckpointPayload::Statevector(buf) => {
            crate::backend::check_state_allocation(
                "Session",
                num_qubits,
                limits.statevector_qubits,
                LimitKnob::StatevectorQubits,
            )?;
            let mut sv = StatevectorBackend::with_limits(0, limits);
            sv.load_host_state_in_place(buf, num_qubits, 0)?;
            sv.set_rng(rng);
            Ok(SessionState::Statevector(Box::new(sv)))
        }
        CheckpointPayload::DensityMatrix(buf) => {
            crate::backend::check_state_allocation(
                "Session",
                num_qubits,
                limits.density_matrix_qubits,
                LimitKnob::DensityMatrixQubits,
            )?;
            let mut dm = DensityMatrixBackend::with_limits(0, limits);
            dm.load_host_rho_in_place(buf, num_qubits, 0)?;
            dm.set_rng(rng);
            Ok(SessionState::DensityMatrix(Box::new(dm)))
        }
        #[cfg(feature = "gpu")]
        CheckpointPayload::GpuStatevector {
            ctx,
            buffer,
            pending_norm,
        } => {
            let mut sv = StatevectorBackend::with_limits(0, limits);
            sv.init_from_gpu_buffer(ctx.clone(), buffer, num_qubits, *pending_norm)?;
            sv.set_rng(rng);
            Ok(SessionState::Statevector(Box::new(sv)))
        }
        #[cfg(feature = "gpu")]
        CheckpointPayload::GpuDensityMatrix { ctx, buffer } => {
            let mut dm = DensityMatrixBackend::with_limits(0, limits);
            dm.init_from_gpu_buffer(ctx.clone(), buffer, num_qubits)?;
            dm.set_rng(rng);
            Ok(SessionState::DensityMatrix(Box::new(dm)))
        }
        CheckpointPayload::Stabilizer(stab) => {
            let mut copy = stab.clone();
            copy.set_rng(rng);
            Ok(SessionState::Stabilizer(copy))
        }
        CheckpointPayload::Product(prod) => {
            let mut copy = prod.clone();
            copy.set_rng(rng);
            Ok(SessionState::Product(copy))
        }
        CheckpointPayload::Sparse(sparse) => {
            let mut copy = sparse.clone_logical();
            copy.set_rng(rng);
            Ok(SessionState::Sparse(Box::new(copy)))
        }
        CheckpointPayload::Mps(mps) => {
            let mut copy = mps.clone();
            copy.set_rng(rng);
            Ok(SessionState::Mps(copy))
        }
    }
}
