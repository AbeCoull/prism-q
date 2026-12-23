//! Low-rank spectral density-matrix evolution and noisy reverse-mode adjoint gradients.
//!
//! Represents a mixed state as a sum of weighted orthonormal kets `rho = sum_k |phi_k><phi_k|`
//! with `r <= max_rank` columns.

use std::borrow::Cow;

use num_complex::Complex64;

use crate::backend::statevector::StatevectorBackend;
use crate::engines::noise::{NoiseChannel, kraus_1q};
use crate::error::{PrismError, Result};
use crate::limits::ResolvedLimits;

mod evolve;
#[cfg(feature = "gpu")]
mod gpu;
#[cfg(feature = "gpu")]
mod gpu_real;
#[cfg(feature = "gpu")]
mod gpu_real_grad;
mod gradient;
mod linalg;
#[cfg(feature = "gpu")]
mod linalg_real;
#[cfg(test)]
mod tests;
mod validate;

#[cfg(test)]
use linalg::hermitian_jacobi_evd_descending;

#[inline]
fn with_spectral_pool<R: Send>(num_qubits: usize, f: impl FnOnce() -> R + Send) -> R {
    #[cfg(feature = "parallel")]
    {
        crate::backend::hybrid::on_narrow_pool(num_qubits >= 10, f)
    }
    #[cfg(not(feature = "parallel"))]
    {
        let _ = num_qubits;
        f()
    }
}

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
const ONE: Complex64 = Complex64::new(1.0, 0.0);

pub(super) enum ChannelKraus<'a> {
    Identity,
    OneQ(usize, Vec<[[Complex64; 2]; 2]>),
    TwoQ(usize, usize, Cow<'a, [[[Complex64; 4]; 4]]>),
}

pub(super) fn resolve_channel_kraus<'a>(
    targets: &[usize],
    channel: &'a NoiseChannel,
    num_qubits: usize,
) -> Result<ChannelKraus<'a>> {
    validate_channel_targets(targets, channel, num_qubits)?;
    match channel {
        NoiseChannel::Pauli { px, py, pz } if *px == 0.0 && *py == 0.0 && *pz == 0.0 => {
            Ok(ChannelKraus::Identity)
        }
        NoiseChannel::Depolarizing { p } if *p == 0.0 => Ok(ChannelKraus::Identity),
        NoiseChannel::AmplitudeDamping { gamma } | NoiseChannel::PhaseDamping { gamma }
            if *gamma == 0.0 =>
        {
            Ok(ChannelKraus::Identity)
        }
        NoiseChannel::TwoQubitDepolarizing { p } if *p == 0.0 => Ok(ChannelKraus::Identity),
        NoiseChannel::Pauli { .. }
        | NoiseChannel::Depolarizing { .. }
        | NoiseChannel::AmplitudeDamping { .. }
        | NoiseChannel::PhaseDamping { .. }
        | NoiseChannel::ThermalRelaxation { .. }
        | NoiseChannel::Custom { .. } => Ok(ChannelKraus::OneQ(targets[0], kraus_1q(channel))),
        NoiseChannel::TwoQubitDepolarizing { p } => Ok(ChannelKraus::TwoQ(
            targets[0],
            targets[1],
            Cow::Owned(depolarizing_2q_kraus(*p)),
        )),
        NoiseChannel::Kraus2q { kraus } => Ok(ChannelKraus::TwoQ(
            targets[0],
            targets[1],
            Cow::Borrowed(kraus),
        )),
        NoiseChannel::Kraus { num_qubits, .. } => Err(PrismError::BackendUnsupported {
            backend: "spectral_dm".into(),
            operation: format!("{num_qubits}-qubit Kraus channel"),
        }),
        NoiseChannel::Leakage { .. }
        | NoiseChannel::Seepage { .. }
        | NoiseChannel::LeakageTransport { .. }
        | NoiseChannel::QuasiStatic { .. } => unreachable!("validated above"),
    }
}

/// Largest qubit count admitted by [`SpectralDmState`].
const MAX_SPECTRAL_DM_QUBITS: usize = 26;

/// Largest qubit count admitted by [`SpectralDmState::export_density_matrix`].
const MAX_EXPORT_DM_QUBITS: usize = 12;

/// Configuration for [`SpectralDmState`] evolution and truncation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpectralDmOptions {
    /// Maximum number of retained spectral eigenkets.
    pub max_rank: usize,
    /// Minimum eigenvalue retained after Kraus compression; smaller weights are dropped
    /// and accumulated into the discarded trace bound.
    pub eigen_cutoff: f64,
    /// Fuse contiguous unitary segments between noise and reset barriers.
    pub fuse_unitary_runs: bool,
}

impl Default for SpectralDmOptions {
    fn default() -> Self {
        Self {
            max_rank: 32,
            eigen_cutoff: 1e-14,
            fuse_unitary_runs: true,
        }
    }
}

impl SpectralDmOptions {
    fn validate(&self) -> Result<()> {
        if self.max_rank == 0 {
            return Err(PrismError::InvalidParameter {
                message: "spectral density matrix max_rank must be at least 1".into(),
            });
        }
        if !self.eigen_cutoff.is_finite() || self.eigen_cutoff < 0.0 {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "spectral density matrix eigen_cutoff must be finite and >= 0, got {}",
                    self.eigen_cutoff
                ),
            });
        }
        Ok(())
    }
}

/// Diagnostic summary of a [`SpectralDmState`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpectralDmReport {
    pub rank: usize,
    pub max_rank_seen: usize,
    pub trace: f64,
    /// Unnormalized purity `Tr(rho_tilde^2)` of the retained spectral state.
    pub purity: f64,
    /// Sum of dropped positive eigenvalues across all compressions.
    ///
    /// Under CPTP evolution, equals `||rho - rho_tilde||_1 = 1 - Tr(rho_tilde)`. Bounds
    /// unnormalized Pauli expectation error by `discarded_trace` (factor 1) and the trace
    /// distance of the renormalized state `rho_tilde / trace` by `discarded_trace` (Pauli
    /// error factor 2).
    pub discarded_trace: f64,
    pub compression_steps: usize,
}

/// Expectation value, reverse-mode gradient, and truncation diagnostics under noise.
#[derive(Debug, Clone, PartialEq)]
pub struct SpectralDmGradient {
    pub value: f64,
    pub gradient: Vec<f64>,
    pub report: SpectralDmReport,
}

/// Low-rank spectral representation of an `n`-qubit mixed state.
pub struct SpectralDmState {
    num_qubits: usize,
    options: SpectralDmOptions,
    limits: ResolvedLimits,
    kets: Vec<StatevectorBackend>,
    ket_pool: Vec<StatevectorBackend>,
    #[cfg(feature = "gpu")]
    gpu: Option<gpu::GpuSpectralState>,
    scratch_s: Vec<Complex64>,
    scratch_out: Vec<Complex64>,
    scratch_a: Vec<Complex64>,
    scratch_g: Vec<Complex64>,
    scratch_c: Vec<Complex64>,
    scratch_evals: Vec<f64>,
    scratch_evecs: Vec<Complex64>,
    scratch_order: Vec<(usize, f64)>,
    discarded_trace: f64,
    max_rank_seen: usize,
    compression_steps: usize,
}

#[cfg(feature = "gpu")]
pub(crate) use gpu::apply_gate_to_buffer;
use gradient::apply_gate_to_kets;
pub use gradient::run_spectral_dm_gradient;
#[cfg(feature = "gpu")]
pub use gradient::run_spectral_dm_gradient_with_gpu;
use validate::*;

impl SpectralDmState {
    /// Allocate a pure `|0...0>` spectral density matrix on `num_qubits` qubits.
    pub fn new(num_qubits: usize, options: SpectralDmOptions) -> Result<Self> {
        Self::new_with_limits(num_qubits, options, &ResolvedLimits::process_default())
    }

    pub(crate) fn new_with_limits(
        num_qubits: usize,
        options: SpectralDmOptions,
        limits: &ResolvedLimits,
    ) -> Result<Self> {
        #[cfg(feature = "parallel")]
        crate::backend::init_thread_pool();
        validate_qubit_count(num_qubits)?;
        options.validate()?;
        check_spectral_budget(num_qubits, 1, limits, "init")?;
        let mut state = alloc_complex_buf(1usize << num_qubits, "init")?;
        state[0] = ONE;
        Ok(Self {
            num_qubits,
            options,
            limits: *limits,
            kets: vec![new_ket_with_limits(num_qubits, state, limits)],
            ket_pool: Vec::new(),
            #[cfg(feature = "gpu")]
            gpu: None,
            scratch_s: Vec::new(),
            scratch_out: Vec::new(),
            scratch_a: Vec::new(),
            scratch_g: Vec::new(),
            scratch_c: Vec::new(),
            scratch_evals: Vec::new(),
            scratch_evecs: Vec::new(),
            scratch_order: Vec::new(),
            discarded_trace: 0.0,
            max_rank_seen: 1,
            compression_steps: 0,
        })
    }

    /// Allocate a pure `|0...0>` spectral density matrix on `num_qubits` qubits on `ctx`.
    #[cfg(feature = "gpu")]
    pub fn new_with_gpu(
        num_qubits: usize,
        options: SpectralDmOptions,
        ctx: std::sync::Arc<crate::gpu::GpuContext>,
    ) -> Result<Self> {
        #[cfg(feature = "parallel")]
        crate::backend::init_thread_pool();
        validate_qubit_count(num_qubits)?;
        options.validate()?;
        let limits = ResolvedLimits::process_default();
        let gpu_state = gpu::GpuSpectralState::new(ctx, num_qubits, options)?;
        Ok(Self {
            num_qubits,
            options,
            limits,
            kets: Vec::new(),
            ket_pool: Vec::new(),
            gpu: Some(gpu_state),
            scratch_s: Vec::new(),
            scratch_out: Vec::new(),
            scratch_a: Vec::new(),
            scratch_g: Vec::new(),
            scratch_c: Vec::new(),
            scratch_evals: Vec::new(),
            scratch_evecs: Vec::new(),
            scratch_order: Vec::new(),
            discarded_trace: 0.0,
            max_rank_seen: 1,
            compression_steps: 0,
        })
    }

    /// Initialize from a normalized `2^n` pure state vector.
    pub fn from_pure_state(
        num_qubits: usize,
        amplitudes: &[Complex64],
        options: SpectralDmOptions,
    ) -> Result<Self> {
        #[cfg(feature = "parallel")]
        crate::backend::init_thread_pool();
        let limits = ResolvedLimits::process_default();
        validate_qubit_count(num_qubits)?;
        options.validate()?;
        check_spectral_budget(num_qubits, 1, &limits, "from_pure_state")?;
        let dim = 1usize << num_qubits;
        if amplitudes.len() != dim {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "expected {dim} amplitudes for {num_qubits} qubits, got {}",
                    amplitudes.len()
                ),
            });
        }
        crate::backend::validate_initial_amplitudes(amplitudes)?;
        let mut state = alloc_complex_buf(dim, "from_pure_state")?;
        state.copy_from_slice(amplitudes);
        Ok(Self {
            num_qubits,
            options,
            limits,
            kets: vec![new_ket_with_limits(num_qubits, state, &limits)],
            ket_pool: Vec::new(),
            #[cfg(feature = "gpu")]
            gpu: None,
            scratch_s: Vec::new(),
            scratch_out: Vec::new(),
            scratch_a: Vec::new(),
            scratch_g: Vec::new(),
            scratch_c: Vec::new(),
            scratch_evals: Vec::new(),
            scratch_evecs: Vec::new(),
            scratch_order: Vec::new(),
            discarded_trace: 0.0,
            max_rank_seen: 1,
            compression_steps: 0,
        })
    }

    /// Initialize a spectral density matrix on `ctx` from a normalized `2^n` pure state.
    #[cfg(feature = "gpu")]
    pub fn from_pure_state_with_gpu(
        num_qubits: usize,
        amplitudes: &[Complex64],
        options: SpectralDmOptions,
        ctx: std::sync::Arc<crate::gpu::GpuContext>,
    ) -> Result<Self> {
        #[cfg(feature = "parallel")]
        crate::backend::init_thread_pool();
        let limits = ResolvedLimits::process_default();
        validate_qubit_count(num_qubits)?;
        options.validate()?;
        let dim = 1usize << num_qubits;
        if amplitudes.len() != dim {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "expected {dim} amplitudes for {num_qubits} qubits, got {}",
                    amplitudes.len()
                ),
            });
        }
        crate::backend::validate_initial_amplitudes(amplitudes)?;
        let gpu_state =
            gpu::GpuSpectralState::from_pure_state(ctx, num_qubits, amplitudes, options)?;
        Ok(Self {
            num_qubits,
            options,
            limits,
            kets: Vec::new(),
            ket_pool: Vec::new(),
            gpu: Some(gpu_state),
            scratch_s: Vec::new(),
            scratch_out: Vec::new(),
            scratch_a: Vec::new(),
            scratch_g: Vec::new(),
            scratch_c: Vec::new(),
            scratch_evals: Vec::new(),
            scratch_evecs: Vec::new(),
            scratch_order: Vec::new(),
            discarded_trace: 0.0,
            max_rank_seen: 1,
            compression_steps: 0,
        })
    }
}
