//! Real IEEE-754 `f64` statevector simulation backend.
//!
//! Stores a contiguous `Vec<f64>` of length `2^n` (8 bytes per amplitude) for circuits
//! whose gate matrices are strictly real (`H`, `X`, `Z`, `Ry`, `Cx`, `Cz`, `Swap`, odd Y
//! Pauli rotations, and real fused, controlled, or dense unitaries).
//!
//! # Memory layout
//!
//! State is a contiguous `Vec<f64>` of length `2^n` on the host (or a `2^n` `f64` device
//! buffer when attached to a CUDA context via `with_gpu` or `with_gpu_auto`), indexed with
//! qubit 0 as the least significant bit. Footprint is half that of [`StatevectorBackend`](crate::backend::statevector::StatevectorBackend),
//! fitting one additional qubit in host RAM or VRAM and packing 2^15 amplitudes into a
//! 256 KiB L2 tile (or 2^12 amplitudes into a 32 KiB GPU shared-memory tile).
//!
//! # Gate support
//!
//! Supports all real gates natively, including `Fused`, `Fused2q`, `MultiFused`,
//! `Multi2q`, `Cu`, `Mcu`, `Unitary`, `BatchPhase`, `DiagonalBatch`, and odd `Y`
//! `PauliRot`. Gates with nonzero imaginary matrix entries return `BackendUnsupported`.
//! Use [`RealStatevectorBackend::promote_to_complex`]
//! to hand off to [`StatevectorBackend`](crate::backend::statevector::StatevectorBackend).
//!
//! # When to prefer this backend
//!
//! - Real amplitude variational ansatze (`RealAmplitudes`, `Ry + Cx`), Grover search,
//!   and time reversal symmetric quantum chemistry circuits at 20 qubits and up.
//! - Workloads near the memory limit that benefit from half the amplitude footprint.
//!
//! # When NOT to use this backend
//!
//! - Circuits containing complex gates (`S`, `T`, `Rx`, `Rz`, `Rzz`, `P`, `QftBlock`,
//!   or general complex unitaries).

#[cfg(feature = "gpu")]
mod gpu;
pub(crate) mod kernels;
mod schedule;
#[cfg(test)]
mod tests;

mod backend_impl;
mod ops;
mod snap;

#[cfg(feature = "gpu")]
use std::sync::Arc;

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

#[cfg(feature = "gpu")]
use crate::gpu::GpuContext;
#[cfg(feature = "gpu")]
use crate::gpu::real_state::GpuRealState;
use crate::limits::ResolvedLimits;

pub(crate) use crate::gates::{REAL_EPS, SPECIALIZE_EPS, c_to_real, mat2_to_real, mat4_to_real};

use snap::*;
pub(crate) use snap::{
    circuit_is_real, conjugate_circuit_by_s_gauge, conjugate_pauli_by_s_gauge, detect_s_gauge_real,
    gate_is_structurally_real,
};

/// Real `f64` statevector backend.
pub struct RealStatevectorBackend {
    num_qubits: usize,
    amps: Vec<f64>,
    classical_bits: Vec<bool>,
    rng: ChaCha8Rng,
    limits: ResolvedLimits,
    schedule: crate::backend::statevector::schedule::Schedule,
    #[cfg(feature = "gpu")]
    gpu_context: Option<Arc<GpuContext>>,
    #[cfg(feature = "gpu")]
    gpu_state: Option<GpuRealState>,
    #[cfg(feature = "gpu")]
    gpu_soft: bool,
    #[cfg(feature = "gpu")]
    measure_defer: Option<crate::gpu::MeasureDefer>,
}

impl RealStatevectorBackend {
    /// Backend under the process default [`Limits`](crate::Limits).
    pub fn new(seed: u64) -> Self {
        Self::with_limits(seed, &ResolvedLimits::process_default())
    }

    pub(crate) fn with_limits(seed: u64, limits: &ResolvedLimits) -> Self {
        Self {
            num_qubits: 0,
            amps: Vec::new(),
            classical_bits: Vec::new(),
            rng: ChaCha8Rng::seed_from_u64(seed),
            limits: *limits,
            schedule: crate::backend::statevector::schedule::Schedule::default(),
            #[cfg(feature = "gpu")]
            gpu_context: None,
            #[cfg(feature = "gpu")]
            gpu_state: None,
            #[cfg(feature = "gpu")]
            gpu_soft: false,
            #[cfg(feature = "gpu")]
            measure_defer: None,
        }
    }

    /// True when the state currently lives in CUDA device memory.
    #[inline]
    pub(crate) fn is_gpu_resident(&self) -> bool {
        #[cfg(feature = "gpu")]
        {
            self.gpu_state.is_some()
        }
        #[cfg(not(feature = "gpu"))]
        {
            false
        }
    }
}
