//! Low-rank spectral density-matrix evolution and noisy reverse-mode adjoint gradients.
//!
//! Represents a mixed state as a sum of weighted orthonormal kets `rho = sum_k |phi_k><phi_k|`
//! with `r <= max_rank` columns.

use std::borrow::Cow;

use num_complex::Complex64;

#[cfg(feature = "parallel")]
use crate::backend::kernel_parallel_qubits;
use crate::backend::pauli_eval::pauli_sandwiches_from_masks;
use crate::backend::statevector::StatevectorBackend;
use crate::backend::{check_state_allocation, reserve_dense_output, statevector_probability_len};
use crate::circuit::fusion::{FusionProfile, fuse_circuit_for_profile};
use crate::circuit::parameter::Parameters;
use crate::circuit::{Circuit, Instruction};
use crate::engines::adjoint_gradient::{build_lambda_and_value, generator_masks};
use crate::engines::noise::{NoiseChannel, NoiseEvent, NoiseModel, kraus_1q};
use crate::engines::unified_pauli::PauliTerm;
use crate::error::{PrismError, ResourceKind, Result};
use crate::gates::Gate;
use crate::limits::{LimitKnob, ResolvedLimits, resource_limit_error};
use crate::observable::{
    PauliObservable, pauli_masks, validate_observable, validate_observables,
    validate_weighted_observable,
};

#[cfg(feature = "gpu")]
mod gpu;
mod linalg;
#[cfg(test)]
mod tests;

#[cfg(test)]
use linalg::hermitian_jacobi_evd_descending;
use linalg::{
    colmajor_matmul, gram_hermitian_into, hermitian_evd_descending_into, pack_1q_sectors,
    pack_2q_sectors, unpack_1q_sectors, unpack_2q_sectors,
};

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

/// Recorded linear compression step for reverse-mode noisy adjoint backpropagation.
enum CompressionKind {
    OneQubit(usize),
    TwoQubit(usize, usize),
}

struct RecordedCompression {
    kind: CompressionKind,
    r_in: usize,
    r_out: usize,
    /// Column-major `(d * r_in) x (d * r_out)` effective operator matrix `C`.
    c_mat: Vec<Complex64>,
}

fn new_ket_with_limits(
    num_qubits: usize,
    state: Vec<Complex64>,
    limits: &ResolvedLimits,
) -> StatevectorBackend {
    let mut sv = StatevectorBackend::with_limits(0, limits);
    sv.num_qubits = num_qubits;
    sv.state = state;
    sv
}

fn check_spectral_budget(
    num_qubits: usize,
    rank: usize,
    limits: &ResolvedLimits,
    operation: &str,
) -> Result<()> {
    check_state_allocation(
        "spectral_dm",
        num_qubits,
        limits.statevector_qubits,
        LimitKnob::StatevectorQubits,
    )?;
    let cap_q = limits.statevector_qubits.value;
    if cap_q < usize::BITS as usize {
        let cap_amps = 1u128 << cap_q;
        let required = (rank as u128).saturating_mul(1u128 << num_qubits);
        if required > cap_amps {
            return Err(resource_limit_error(
                "spectral_dm",
                operation,
                ResourceKind::Amplitudes,
                required,
                cap_amps,
                LimitKnob::StatevectorQubits,
                limits.statevector_qubits.source,
            ));
        }
    }
    Ok(())
}

fn alloc_complex_buf(len: usize, operation: &str) -> Result<Vec<Complex64>> {
    let mut buf = Vec::new();
    reserve_dense_output(&mut buf, len, "spectral_dm", operation)?;
    buf.resize(len, ZERO);
    Ok(buf)
}

fn ensure_complex_scratch(buf: &mut Vec<Complex64>, len: usize, operation: &str) -> Result<()> {
    if buf.len() < len {
        reserve_dense_output(buf, len - buf.len(), "spectral_dm", operation)?;
        buf.resize(len, ZERO);
    }
    Ok(())
}

fn zero_ket_with_limits(num_qubits: usize, limits: &ResolvedLimits) -> Result<StatevectorBackend> {
    let state = alloc_complex_buf(1usize << num_qubits, "spectral ket")?;
    Ok(new_ket_with_limits(num_qubits, state, limits))
}

fn validate_kraus_finite<const D: usize>(kraus: &[[[Complex64; D]; D]], label: &str) -> Result<()> {
    for op in kraus {
        for row in op {
            for c in row {
                if !c.re.is_finite() || !c.im.is_finite() {
                    return Err(PrismError::InvalidParameter {
                        message: format!("{label} Kraus operator contains an invalid entry"),
                    });
                }
            }
        }
    }
    Ok(())
}

fn select_retained_rank(evals: &[f64], options: SpectralDmOptions) -> (usize, f64) {
    let mut keep = 0usize;
    let mut dropped = 0.0f64;
    for (idx, &ev) in evals.iter().enumerate() {
        if idx == 0 || (keep < options.max_rank && ev > options.eigen_cutoff) {
            keep += 1;
        } else if ev > 0.0 {
            dropped += ev;
        }
    }
    (keep, dropped)
}

fn validate_channel_targets(
    targets: &[usize],
    channel: &NoiseChannel,
    num_qubits: usize,
) -> Result<()> {
    channel.validate()?;
    if targets.len() != channel.num_qubits() {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "channel expects {} targets, got {}",
                channel.num_qubits(),
                targets.len()
            ),
        });
    }
    for &q in targets {
        validate_target(q, num_qubits)?;
    }
    if targets.len() == 2 && targets[0] == targets[1] {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "two-qubit channel targets must be distinct, got ({}, {})",
                targets[0], targets[1]
            ),
        });
    }
    if matches!(
        channel,
        NoiseChannel::Leakage { .. }
            | NoiseChannel::Seepage { .. }
            | NoiseChannel::LeakageTransport { .. }
            | NoiseChannel::QuasiStatic { .. }
    ) {
        return Err(PrismError::IncompatibleBackend {
            backend: "SpectralDm".into(),
            reason: "leakage and quasi-static channels require sampled shot trajectories".into(),
        });
    }
    Ok(())
}

fn validate_evolution_inputs(
    circuit: &Circuit,
    noise: Option<&NoiseModel>,
    num_qubits: usize,
    allow_qft_block: bool,
) -> Result<()> {
    if circuit.num_qubits != num_qubits {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "circuit has {} qubits but spectral state has {num_qubits}",
                circuit.num_qubits
            ),
        });
    }
    if let Some(model) = noise {
        model.validate_for(circuit)?;
        if !model.readout.is_empty() {
            return Err(PrismError::IncompatibleBackend {
                backend: "SpectralDm".into(),
                reason: "readout error applies to sampled shots, not the mixed state".into(),
            });
        }
        for events in &model.after_gate {
            for ev in events {
                validate_channel_targets(&ev.qubits, &ev.channel, num_qubits)?;
            }
        }
    }
    for inst in &circuit.instructions {
        match inst {
            Instruction::Gate { gate, targets } => {
                gate.validate_targets(targets, num_qubits)?;
                if !allow_qft_block && matches!(gate, Gate::QftBlock { .. }) {
                    return Err(PrismError::IncompatibleBackend {
                        backend: "SpectralDm".into(),
                        reason:
                            "adjoint gradients do not support QftBlock; expand it to primitive gates"
                                .into(),
                    });
                }
            }
            Instruction::Reset { qubit } => validate_target(*qubit, num_qubits)?,
            Instruction::Barrier { .. } => {}
            Instruction::Measure { .. }
            | Instruction::Conditional { .. }
            | Instruction::Region(_)
            | Instruction::Save { .. } => {
                return Err(PrismError::IncompatibleBackend {
                    backend: "SpectralDm".into(),
                    reason:
                        "spectral density matrix supports unitary gates, resets, and CPTP channels only"
                            .into(),
                });
            }
        }
    }
    Ok(())
}

fn validate_qubit_count(num_qubits: usize) -> Result<()> {
    if num_qubits == 0 || num_qubits > MAX_SPECTRAL_DM_QUBITS {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "spectral density matrix requires 1..={MAX_SPECTRAL_DM_QUBITS} qubits, got {num_qubits}"
            ),
        });
    }
    Ok(())
}

fn validate_target(qubit: usize, num_qubits: usize) -> Result<()> {
    if qubit >= num_qubits {
        return Err(PrismError::InvalidQubit {
            index: qubit,
            register_size: num_qubits,
        });
    }
    Ok(())
}

/// Build the 16 Kraus operators of symmetric two-qubit depolarizing noise of rate `p`,
/// omitting branches with zero weight.
fn depolarizing_2q_kraus(p: f64) -> Vec<[[Complex64; 4]; 4]> {
    let mut out = Vec::with_capacity(16);
    let c0 = (1.0 - p).max(0.0).sqrt();
    if c0 > 0.0 {
        let mut id = [[ZERO; 4]; 4];
        for (i, row) in id.iter_mut().enumerate() {
            row[i] = Complex64::new(c0, 0.0);
        }
        out.push(id);
    }
    let cp = (p / 15.0).max(0.0).sqrt();
    if cp == 0.0 {
        return out;
    }
    let paulis: [[[Complex64; 2]; 2]; 4] = [
        [[ONE, ZERO], [ZERO, ONE]],
        [[ZERO, ONE], [ONE, ZERO]],
        [
            [ZERO, Complex64::new(0.0, -1.0)],
            [Complex64::new(0.0, 1.0), ZERO],
        ],
        [[ONE, ZERO], [ZERO, Complex64::new(-1.0, 0.0)]],
    ];
    let s = Complex64::new(cp, 0.0);
    for a in 0..4 {
        for b in 0..4 {
            if a == 0 && b == 0 {
                continue;
            }
            let pa = &paulis[a];
            let pb = &paulis[b];
            let mut m = [[ZERO; 4]; 4];
            for r0 in 0..2 {
                for r1 in 0..2 {
                    for c0 in 0..2 {
                        for c1 in 0..2 {
                            m[(r0 << 1) | r1][(c0 << 1) | c1] = s * pa[r0][c0] * pb[r1][c1];
                        }
                    }
                }
            }
            out.push(m);
        }
    }
    out
}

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

    pub fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    pub fn rank(&self) -> usize {
        #[cfg(feature = "gpu")]
        if let Some(ref g) = self.gpu {
            return g.rank();
        }
        self.kets.len()
    }

    pub fn discarded_trace(&self) -> f64 {
        self.discarded_trace
    }

    pub fn trace(&self) -> f64 {
        #[cfg(feature = "gpu")]
        if let Some(ref g) = self.gpu {
            return g.trace().expect("GPU spectral trace readback failed");
        }
        let mut tr = 0.0;
        for ket in &self.kets {
            tr += crate::backend::state_norm_sqr(ket.state_vector());
        }
        tr
    }

    /// Unnormalized purity `Tr(rho_tilde^2) = ||Phi^H Phi||_F^2` of the retained state.
    pub fn purity(&self) -> f64 {
        #[cfg(feature = "gpu")]
        if let Some(ref g) = self.gpu {
            return g.purity().expect("GPU spectral purity readback failed");
        }
        let r = self.kets.len();
        if r == 1 {
            let tr = crate::backend::state_norm_sqr(self.kets[0].state_vector());
            return tr * tr;
        }
        let dim = 1usize << self.num_qubits;
        let mut sum = 0.0;
        for a in 0..r {
            let sa = self.kets[a].state_vector();
            let diag = crate::backend::state_norm_sqr(sa);
            sum += diag * diag;
            for b in (a + 1)..r {
                let sb = self.kets[b].state_vector();
                #[cfg(feature = "parallel")]
                let inner = if dim >= (1 << 14) {
                    use rayon::prelude::*;
                    sa.par_chunks(4096)
                        .zip(sb.par_chunks(4096))
                        .map(|(ca, cb)| {
                            ca.iter()
                                .zip(cb.iter())
                                .fold(ZERO, |acc, (&za, &zb)| acc + za.conj() * zb)
                        })
                        .reduce(|| ZERO, |x, y| x + y)
                } else {
                    sa.iter()
                        .zip(sb.iter())
                        .fold(ZERO, |acc, (&za, &zb)| acc + za.conj() * zb)
                };
                #[cfg(not(feature = "parallel"))]
                let inner = {
                    let _ = dim;
                    sa.iter()
                        .zip(sb.iter())
                        .fold(ZERO, |acc, (&za, &zb)| acc + za.conj() * zb)
                };
                sum += 2.0 * inner.norm_sqr();
            }
        }
        sum
    }

    pub fn report(&self) -> SpectralDmReport {
        SpectralDmReport {
            rank: self.rank(),
            max_rank_seen: self.max_rank_seen,
            trace: self.trace(),
            purity: self.purity(),
            discarded_trace: self.discarded_trace,
            compression_steps: self.compression_steps,
        }
    }

    /// Apply a unitary gate to every spectral eigenket.
    pub fn apply_gate(&mut self, gate: &Gate, targets: &[usize]) -> Result<()> {
        gate.validate_targets(targets, self.num_qubits)?;
        self.apply_gate_unchecked(gate, targets)
    }

    fn apply_gate_unchecked(&mut self, gate: &Gate, targets: &[usize]) -> Result<()> {
        #[cfg(feature = "gpu")]
        if let Some(ref mut g) = self.gpu {
            return g.apply_gate_unchecked(gate, targets);
        }
        apply_gate_to_kets(&mut self.kets, self.num_qubits, gate, targets);
        Ok(())
    }

    fn apply_unitary_stretch(&mut self, instructions: &[Instruction]) -> Result<()> {
        if instructions.is_empty() {
            return Ok(());
        }
        #[cfg(feature = "gpu")]
        if let Some(ref mut g) = self.gpu {
            return g.apply_unitary_stretch(instructions, self.options.fuse_unitary_runs);
        }
        let stream: Cow<'_, [Instruction]> =
            if self.options.fuse_unitary_runs && instructions.len() > 1 {
                let mut sub = Circuit::new(self.num_qubits, 0);
                sub.instructions = instructions.to_vec();
                match fuse_circuit_for_profile(&sub, true, self.num_qubits, FusionProfile::Host) {
                    Cow::Borrowed(_) => Cow::Borrowed(instructions),
                    Cow::Owned(fused) => Cow::Owned(fused.instructions),
                }
            } else {
                Cow::Borrowed(instructions)
            };

        #[cfg(feature = "parallel")]
        if self.num_qubits < kernel_parallel_qubits() && self.kets.len() > 1 {
            use rayon::prelude::*;
            let slice = stream.as_ref();
            self.kets.par_iter_mut().for_each(|ket| {
                for inst in slice {
                    if let Instruction::Gate { gate, targets } = inst {
                        ket.dispatch_gate(gate, targets);
                    }
                }
            });
            return Ok(());
        }

        for ket in &mut self.kets {
            for inst in stream.as_ref() {
                if let Instruction::Gate { gate, targets } = inst {
                    ket.dispatch_gate(gate, targets);
                }
            }
        }
        Ok(())
    }

    /// Apply a general single-qubit Kraus channel with matrix-free Gram compression.
    pub fn apply_1q_kraus(&mut self, qubit: usize, kraus: &[[[Complex64; 2]; 2]]) -> Result<()> {
        validate_target(qubit, self.num_qubits)?;
        self.apply_1q_kraus_recorded(qubit, kraus, None)
    }

    fn apply_1q_kraus_recorded(
        &mut self,
        qubit: usize,
        kraus: &[[[Complex64; 2]; 2]],
        mut tape: Option<&mut Vec<RecordedCompression>>,
    ) -> Result<()> {
        #[cfg(feature = "gpu")]
        if let Some(ref mut g) = self.gpu {
            let (r_new, dropped, compressed) =
                g.apply_1q_kraus_recorded(qubit, kraus, self.options, tape)?;
            self.discarded_trace += dropped;
            self.max_rank_seen = self.max_rank_seen.max(r_new);
            if compressed {
                self.compression_steps += 1;
            }
            return Ok(());
        }
        validate_target(qubit, self.num_qubits)?;
        if kraus.is_empty() {
            return Err(PrismError::InvalidParameter {
                message: "single-qubit Kraus set must not be empty".into(),
            });
        }
        validate_kraus_finite(kraus, "single-qubit")?;
        if kraus.len() == 1 {
            // Single Kraus op: apply directly without eigendecomposition.
            let op = kraus[0];
            let r = self.kets.len();
            if let Some(ref mut log) = tape {
                let mut c_mat = vec![ZERO; (2 * r) * (2 * r)];
                for a in 0..r {
                    c_mat[a * (2 * r) + a] = op[0][0];
                    c_mat[a * (2 * r) + (r + a)] = op[0][1];
                    c_mat[(r + a) * (2 * r) + a] = op[1][0];
                    c_mat[(r + a) * (2 * r) + (r + a)] = op[1][1];
                }
                log.push(RecordedCompression {
                    kind: CompressionKind::OneQubit(qubit),
                    r_in: r,
                    r_out: r,
                    c_mat,
                });
            }
            self.apply_gate_unchecked(&Gate::Fused(Box::new(op)), &[qubit])?;
            return Ok(());
        }

        with_spectral_pool(self.num_qubits, || {
            let r = self.kets.len();
            let m = kraus.len();
            let half = 1usize << (self.num_qubits - 1);

            check_spectral_budget(self.num_qubits, r, &self.limits, "apply_1q_kraus")?;
            pack_1q_sectors(&self.kets, self.num_qubits, qubit, &mut self.scratch_s)?;
            let s_len = half * 2 * r;
            gram_hermitian_into(&self.scratch_s[..s_len], half, 2 * r, &mut self.scratch_a)?;
            let a_mat = &self.scratch_a[..(2 * r) * (2 * r)];

            let mr = m * r;
            let g_len = mr * mr;
            ensure_complex_scratch(&mut self.scratch_g, g_len, "apply_1q_kraus")?;
            let g = &mut self.scratch_g[..g_len];
            for c in 0..m {
                for d in c..m {
                    let kc = &kraus[c];
                    let kd = &kraus[d];
                    let mut mcd = [[ZERO; 2]; 2];
                    for u in 0..2 {
                        for v in 0..2 {
                            mcd[u][v] = kc[0][u].conj() * kd[0][v] + kc[1][u].conj() * kd[1][v];
                        }
                    }
                    for a in 0..r {
                        let b_start = if c == d { a } else { 0 };
                        for b in b_start..r {
                            let a00 = a_mat[b * (2 * r) + a];
                            let a01 = a_mat[(r + b) * (2 * r) + a];
                            let a10 = a_mat[b * (2 * r) + (r + a)];
                            let a11 = a_mat[(r + b) * (2 * r) + (r + a)];
                            let val = mcd[0][0] * a00
                                + mcd[0][1] * a01
                                + mcd[1][0] * a10
                                + mcd[1][1] * a11;
                            let i = c * r + a;
                            let j = d * r + b;
                            if i == j {
                                g[j * mr + i] = Complex64::new(val.re, 0.0);
                            } else {
                                g[j * mr + i] = val;
                                g[i * mr + j] = val.conj();
                            }
                        }
                    }
                }
            }

            hermitian_evd_descending_into(
                &self.scratch_g[..g_len],
                mr,
                &mut self.scratch_evals,
                &mut self.scratch_evecs,
                &mut self.scratch_order,
            )?;
            let (r_new, dropped) = select_retained_rank(&self.scratch_evals[..mr], self.options);
            check_spectral_budget(self.num_qubits, r_new, &self.limits, "apply_1q_kraus")?;

            // Column-major (2r x 2r_new) effective operator matrix C.
            let rows_c = 2 * r;
            let cols_c = 2 * r_new;
            let c_len = rows_c * cols_c;
            ensure_complex_scratch(&mut self.scratch_c, c_len, "apply_1q_kraus")?;
            let c_mat = &mut self.scratch_c[..c_len];
            let evecs = &self.scratch_evecs[..mr * mr];
            for a in 0..r {
                for j in 0..r_new {
                    let mut s00 = ZERO;
                    let mut s01 = ZERO;
                    let mut s10 = ZERO;
                    let mut s11 = ZERO;
                    for c in 0..m {
                        let w = evecs[j * mr + (c * r + a)];
                        s00 += w * kraus[c][0][0];
                        s01 += w * kraus[c][0][1];
                        s10 += w * kraus[c][1][0];
                        s11 += w * kraus[c][1][1];
                    }
                    c_mat[j * rows_c + a] = s00;
                    c_mat[j * rows_c + (r + a)] = s01;
                    c_mat[(r_new + j) * rows_c + a] = s10;
                    c_mat[(r_new + j) * rows_c + (r + a)] = s11;
                }
            }

            colmajor_matmul(
                &self.scratch_s[..s_len],
                &self.scratch_c[..c_len],
                half,
                rows_c,
                cols_c,
                false,
                &mut self.scratch_out,
            )?;

            self.resize_kets(r_new)?;
            self.discarded_trace += dropped;
            self.max_rank_seen = self.max_rank_seen.max(r_new);
            self.compression_steps += 1;
            unpack_1q_sectors(
                &self.scratch_out[..half * cols_c],
                self.num_qubits,
                qubit,
                &mut self.kets,
            );

            if let Some(log) = tape {
                log.push(RecordedCompression {
                    kind: CompressionKind::OneQubit(qubit),
                    r_in: r,
                    r_out: r_new,
                    c_mat: self.scratch_c[..c_len].to_vec(),
                });
            }
            Ok(())
        })
    }

    /// Apply a general two-qubit Kraus channel on `(q0, q1)` with matrix-free Gram compression.
    pub fn apply_2q_kraus(
        &mut self,
        q0: usize,
        q1: usize,
        kraus: &[[[Complex64; 4]; 4]],
    ) -> Result<()> {
        self.apply_2q_kraus_recorded(q0, q1, kraus, None)
    }

    fn apply_2q_kraus_recorded(
        &mut self,
        q0: usize,
        q1: usize,
        kraus: &[[[Complex64; 4]; 4]],
        mut tape: Option<&mut Vec<RecordedCompression>>,
    ) -> Result<()> {
        #[cfg(feature = "gpu")]
        if let Some(ref mut g) = self.gpu {
            let (r_new, dropped, compressed) =
                g.apply_2q_kraus_recorded(q0, q1, kraus, self.options, tape)?;
            self.discarded_trace += dropped;
            self.max_rank_seen = self.max_rank_seen.max(r_new);
            if compressed {
                self.compression_steps += 1;
            }
            return Ok(());
        }
        validate_target(q0, self.num_qubits)?;
        validate_target(q1, self.num_qubits)?;
        if q0 == q1 {
            return Err(PrismError::InvalidParameter {
                message: format!("two-qubit Kraus targets must be distinct, got ({q0}, {q1})"),
            });
        }
        if kraus.is_empty() {
            return Err(PrismError::InvalidParameter {
                message: "two-qubit Kraus set must not be empty".into(),
            });
        }
        validate_kraus_finite(kraus, "two-qubit")?;
        if kraus.len() == 1 {
            let op = kraus[0];
            let r = self.kets.len();
            if let Some(ref mut log) = tape {
                let rows_c = 4 * r;
                let mut c_mat = vec![ZERO; rows_c * rows_c];
                for out_s in 0..4 {
                    for in_s in 0..4 {
                        let v = op[out_s][in_s];
                        if v == ZERO {
                            continue;
                        }
                        for a in 0..r {
                            c_mat[(out_s * r + a) * rows_c + (in_s * r + a)] = v;
                        }
                    }
                }
                log.push(RecordedCompression {
                    kind: CompressionKind::TwoQubit(q0, q1),
                    r_in: r,
                    r_out: r,
                    c_mat,
                });
            }
            self.apply_gate_unchecked(&Gate::Fused2q(Box::new(op)), &[q0, q1])?;
            return Ok(());
        }

        with_spectral_pool(self.num_qubits, || {
            let r = self.kets.len();
            let m = kraus.len();
            let quarter = 1usize << (self.num_qubits - 2);

            check_spectral_budget(self.num_qubits, r, &self.limits, "apply_2q_kraus")?;
            pack_2q_sectors(&self.kets, self.num_qubits, q0, q1, &mut self.scratch_s)?;
            let s_len = quarter * 4 * r;
            gram_hermitian_into(
                &self.scratch_s[..s_len],
                quarter,
                4 * r,
                &mut self.scratch_a,
            )?;
            let a_mat = &self.scratch_a[..(4 * r) * (4 * r)];

            let mr = m * r;
            let g_len = mr * mr;
            ensure_complex_scratch(&mut self.scratch_g, g_len, "apply_2q_kraus")?;
            let g = &mut self.scratch_g[..g_len];
            for c in 0..m {
                for d in c..m {
                    let kc = &kraus[c];
                    let kd = &kraus[d];
                    let mut mcd = [[ZERO; 4]; 4];
                    for u in 0..4 {
                        for v in 0..4 {
                            let mut acc = ZERO;
                            for w in 0..4 {
                                acc += kc[w][u].conj() * kd[w][v];
                            }
                            mcd[u][v] = acc;
                        }
                    }
                    for a in 0..r {
                        let b_start = if c == d { a } else { 0 };
                        for b in b_start..r {
                            let mut val = ZERO;
                            for (u, mcd_row) in mcd.iter().enumerate() {
                                let row_a = u * r + a;
                                for (v, &coeff) in mcd_row.iter().enumerate() {
                                    if coeff != ZERO {
                                        val += coeff * a_mat[(v * r + b) * (4 * r) + row_a];
                                    }
                                }
                            }
                            let i = c * r + a;
                            let j = d * r + b;
                            if i == j {
                                g[j * mr + i] = Complex64::new(val.re, 0.0);
                            } else {
                                g[j * mr + i] = val;
                                g[i * mr + j] = val.conj();
                            }
                        }
                    }
                }
            }

            hermitian_evd_descending_into(
                &self.scratch_g[..g_len],
                mr,
                &mut self.scratch_evals,
                &mut self.scratch_evecs,
                &mut self.scratch_order,
            )?;
            let (r_new, dropped) = select_retained_rank(&self.scratch_evals[..mr], self.options);
            check_spectral_budget(self.num_qubits, r_new, &self.limits, "apply_2q_kraus")?;

            let rows_c = 4 * r;
            let cols_c = 4 * r_new;
            let c_len = rows_c * cols_c;
            ensure_complex_scratch(&mut self.scratch_c, c_len, "apply_2q_kraus")?;
            let c_mat = &mut self.scratch_c[..c_len];
            let evecs = &self.scratch_evecs[..mr * mr];
            for a in 0..r {
                for j in 0..r_new {
                    let mut blk = [[ZERO; 4]; 4];
                    for c in 0..m {
                        let w = evecs[j * mr + (c * r + a)];
                        if w == ZERO {
                            continue;
                        }
                        let kc = &kraus[c];
                        for u in 0..4 {
                            for v in 0..4 {
                                blk[u][v] += w * kc[u][v];
                            }
                        }
                    }
                    for (out_s, blk_row) in blk.iter().enumerate() {
                        let dst_col = out_s * r_new + j;
                        for (in_s, &entry) in blk_row.iter().enumerate() {
                            c_mat[dst_col * rows_c + (in_s * r + a)] = entry;
                        }
                    }
                }
            }

            colmajor_matmul(
                &self.scratch_s[..s_len],
                &self.scratch_c[..c_len],
                quarter,
                rows_c,
                cols_c,
                false,
                &mut self.scratch_out,
            )?;

            self.resize_kets(r_new)?;
            self.discarded_trace += dropped;
            self.max_rank_seen = self.max_rank_seen.max(r_new);
            self.compression_steps += 1;
            unpack_2q_sectors(
                &self.scratch_out[..quarter * cols_c],
                self.num_qubits,
                q0,
                q1,
                &mut self.kets,
            );

            if let Some(log) = tape {
                log.push(RecordedCompression {
                    kind: CompressionKind::TwoQubit(q0, q1),
                    r_in: r,
                    r_out: r_new,
                    c_mat: self.scratch_c[..c_len].to_vec(),
                });
            }
            Ok(())
        })
    }

    fn resize_kets(&mut self, r_new: usize) -> Result<()> {
        if r_new < self.kets.len() {
            let cap = self.options.max_rank.saturating_sub(r_new);
            for ket in self.kets.drain(r_new..) {
                if self.ket_pool.len() < cap {
                    self.ket_pool.push(ket);
                }
            }
            self.ket_pool.truncate(cap);
        } else if r_new > self.kets.len() {
            let need = r_new - self.kets.len();
            let from_pool = need.min(self.ket_pool.len());
            let alloc_count = need - from_pool;
            let mut fresh = Vec::with_capacity(alloc_count);
            for _ in 0..alloc_count {
                fresh.push(zero_ket_with_limits(self.num_qubits, &self.limits)?);
            }
            for _ in 0..from_pool {
                self.kets.push(self.ket_pool.pop().unwrap());
            }
            self.kets.extend(fresh);
        }
        Ok(())
    }

    /// Apply a deterministic reset channel `|0><0| rho |0><0| + |0><1| rho |1><0|` on `qubit`.
    pub fn apply_reset(&mut self, qubit: usize) -> Result<()> {
        validate_target(qubit, self.num_qubits)?;
        let kraus = [[[ONE, ZERO], [ZERO, ZERO]], [[ZERO, ONE], [ZERO, ZERO]]];
        self.apply_1q_kraus_recorded(qubit, &kraus, None)
    }

    /// Apply a CPTP [`NoiseChannel`] on `targets`.
    pub fn apply_channel(&mut self, targets: &[usize], channel: &NoiseChannel) -> Result<()> {
        self.apply_channel_recorded(targets, channel, None)
    }

    fn apply_channel_recorded(
        &mut self,
        targets: &[usize],
        channel: &NoiseChannel,
        tape: Option<&mut Vec<RecordedCompression>>,
    ) -> Result<()> {
        validate_channel_targets(targets, channel, self.num_qubits)?;

        match channel {
            NoiseChannel::Pauli { px, py, pz } if *px == 0.0 && *py == 0.0 && *pz == 0.0 => Ok(()),
            NoiseChannel::Depolarizing { p } if *p == 0.0 => Ok(()),
            NoiseChannel::AmplitudeDamping { gamma } | NoiseChannel::PhaseDamping { gamma }
                if *gamma == 0.0 =>
            {
                Ok(())
            }
            NoiseChannel::TwoQubitDepolarizing { p } if *p == 0.0 => Ok(()),
            NoiseChannel::Pauli { .. }
            | NoiseChannel::Depolarizing { .. }
            | NoiseChannel::AmplitudeDamping { .. }
            | NoiseChannel::PhaseDamping { .. }
            | NoiseChannel::ThermalRelaxation { .. }
            | NoiseChannel::Custom { .. } => {
                let ops = kraus_1q(channel);
                self.apply_1q_kraus_recorded(targets[0], &ops, tape)
            }
            NoiseChannel::TwoQubitDepolarizing { p } => {
                let ops = depolarizing_2q_kraus(*p);
                self.apply_2q_kraus_recorded(targets[0], targets[1], &ops, tape)
            }
            NoiseChannel::Kraus2q { kraus } => {
                self.apply_2q_kraus_recorded(targets[0], targets[1], kraus, tape)
            }
            NoiseChannel::Leakage { .. }
            | NoiseChannel::Seepage { .. }
            | NoiseChannel::LeakageTransport { .. }
            | NoiseChannel::QuasiStatic { .. } => unreachable!("validated above"),
        }
    }

    /// Evolve the state through `circuit` under optional CPTP `noise`.
    ///
    /// Rejects measurements, classical conditionals, guarded regions, save instructions,
    /// readout error, leakage, and quasi-static channels before mutating state.
    pub fn evolve(&mut self, circuit: &Circuit, noise: Option<&NoiseModel>) -> Result<()> {
        validate_evolution_inputs(circuit, noise, self.num_qubits, true)?;

        with_spectral_pool(self.num_qubits, || {
            let mut pending: Vec<Instruction> = Vec::new();
            for (idx, inst) in circuit.instructions.iter().enumerate() {
                let events: &[NoiseEvent] = noise
                    .and_then(|m| m.after_gate.get(idx))
                    .map_or(&[], Vec::as_slice);
                match inst {
                    Instruction::Gate { .. } => {
                        pending.push(inst.clone());
                        if !events.is_empty() {
                            self.apply_unitary_stretch(&pending)?;
                            pending.clear();
                            for ev in events {
                                self.apply_channel(&ev.qubits, &ev.channel)?;
                            }
                        }
                    }
                    Instruction::Reset { qubit } => {
                        self.apply_unitary_stretch(&pending)?;
                        pending.clear();
                        self.apply_reset(*qubit)?;
                        for ev in events {
                            self.apply_channel(&ev.qubits, &ev.channel)?;
                        }
                    }
                    Instruction::Barrier { .. } => {
                        self.apply_unitary_stretch(&pending)?;
                        pending.clear();
                        for ev in events {
                            self.apply_channel(&ev.qubits, &ev.channel)?;
                        }
                    }
                    Instruction::Measure { .. }
                    | Instruction::Conditional { .. }
                    | Instruction::Region(_)
                    | Instruction::Save { .. } => unreachable!("validated above"),
                }
            }
            self.apply_unitary_stretch(&pending)?;
            Ok(())
        })
    }

    /// Computational basis diagonal `P(x) = <x|rho_tilde|x> = sum_k |phi_k[x]|^2`.
    pub fn probabilities(&self) -> Result<Vec<f64>> {
        let dim = statevector_probability_len("spectral_dm", self.num_qubits, &self.limits)?;
        let mut probs = Vec::new();
        reserve_dense_output(&mut probs, dim, "spectral_dm", "probabilities")?;
        probs.resize(dim, 0.0);
        #[cfg(feature = "gpu")]
        if let Some(ref g) = self.gpu {
            g.probabilities(&mut probs)?;
            return Ok(probs);
        }
        for ket in &self.kets {
            for (p, &z) in probs.iter_mut().zip(ket.state_vector().iter()) {
                *p += z.norm_sqr();
            }
        }
        Ok(probs)
    }

    /// Expectation `Tr(rho_tilde P)` on the unnormalized retained spectral state.
    ///
    /// Under CPTP evolution, differs from the exact mixed-state expectation by at most
    /// `discarded_trace()`.
    pub fn pauli_expectation(&self, terms: &[PauliTerm]) -> Result<f64> {
        validate_observable(terms, self.num_qubits)?;
        let (xmask, zmask, num_y) = pauli_masks(terms, self.num_qubits)?;
        let mask = [(xmask, zmask, num_y)];
        #[cfg(feature = "gpu")]
        if let Some(ref g) = self.gpu {
            return Ok(g.pauli_expectations(&mask)?[0]);
        }
        let mut total = 0.0;
        for ket in &self.kets {
            let s = ket.state_vector();
            total += pauli_sandwiches_from_masks(s, s, &mask)[0].re;
        }
        Ok(total)
    }

    /// Expectations `Tr(rho_tilde P_k)` on the unnormalized retained spectral state.
    pub fn pauli_expectations(&self, observables: &[Vec<PauliTerm>]) -> Result<Vec<f64>> {
        validate_observables(observables, self.num_qubits)?;
        let masks: Vec<(usize, usize, u32)> = observables
            .iter()
            .map(|terms| pauli_masks(terms, self.num_qubits))
            .collect::<Result<_>>()?;
        #[cfg(feature = "gpu")]
        if let Some(ref g) = self.gpu {
            return g.pauli_expectations(&masks);
        }
        let mut totals = vec![0.0f64; observables.len()];
        for ket in &self.kets {
            let s = ket.state_vector();
            let vals = pauli_sandwiches_from_masks(s, s, &masks);
            for (acc, v) in totals.iter_mut().zip(vals) {
                *acc += v.re;
            }
        }
        Ok(totals)
    }

    /// Expectation `Tr(rho_tilde H)` on the unnormalized retained spectral state for a
    /// weighted [`PauliObservable`].
    pub fn observable_expectation(&self, observable: &PauliObservable) -> Result<f64> {
        validate_weighted_observable(observable.terms(), self.num_qubits)?;
        let masks: Vec<(usize, usize, u32)> = observable
            .terms()
            .iter()
            .map(|(_, terms)| pauli_masks(terms, self.num_qubits))
            .collect::<Result<_>>()?;
        #[cfg(feature = "gpu")]
        if let Some(ref g) = self.gpu {
            let vals = g.pauli_expectations(&masks)?;
            return Ok(observable
                .terms()
                .iter()
                .zip(vals)
                .map(|((coeff, _), v)| coeff * v)
                .sum());
        }
        let mut total = 0.0;
        for ket in &self.kets {
            let s = ket.state_vector();
            let vals = pauli_sandwiches_from_masks(s, s, &masks);
            for ((coeff, _), v) in observable.terms().iter().zip(vals) {
                total += coeff * v.re;
            }
        }
        Ok(total)
    }

    /// Materialize the dense `2^n x 2^n` row-major density matrix `sum_k |phi_k><phi_k|`.
    pub fn export_density_matrix(&self) -> Result<Vec<Complex64>> {
        if self.num_qubits > MAX_EXPORT_DM_QUBITS {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "export_density_matrix caps at {MAX_EXPORT_DM_QUBITS} qubits, got {}",
                    self.num_qubits
                ),
            });
        }
        #[cfg(feature = "gpu")]
        if let Some(ref g) = self.gpu {
            return g.export_density_matrix();
        }
        let dim = 1usize << self.num_qubits;
        let mut rho = alloc_complex_buf(dim * dim, "export_density_matrix")?;
        for ket in &self.kets {
            let s = ket.state_vector();
            for r in 0..dim {
                let sr = s[r];
                if sr == ZERO {
                    continue;
                }
                let row = &mut rho[r * dim..(r + 1) * dim];
                for c in 0..dim {
                    row[c] += sr * s[c].conj();
                }
            }
        }
        Ok(rho)
    }

    fn snapshot_kets(&self) -> Result<Vec<Vec<Complex64>>> {
        let mut out = Vec::with_capacity(self.kets.len());
        for k in &self.kets {
            let mut copy = alloc_complex_buf(k.state.len(), "adjoint checkpoint")?;
            copy.copy_from_slice(&k.state);
            out.push(copy);
        }
        Ok(out)
    }

    fn restore_kets_clone(&mut self, snap: &[Vec<Complex64>]) -> Result<()> {
        self.kets.truncate(snap.len());
        for (i, s) in snap.iter().enumerate() {
            if i < self.kets.len() {
                self.kets[i].state.copy_from_slice(s);
            } else if let Some(mut pooled) = self.ket_pool.pop() {
                pooled.state.copy_from_slice(s);
                self.kets.push(pooled);
            } else {
                let mut copy = alloc_complex_buf(s.len(), "restore checkpoint")?;
                copy.copy_from_slice(s);
                self.kets
                    .push(new_ket_with_limits(self.num_qubits, copy, &self.limits));
            }
        }
        self.ket_pool
            .truncate(self.options.max_rank.saturating_sub(self.kets.len()));
        Ok(())
    }

    fn restore_kets_owned(&mut self, snap: Vec<Vec<Complex64>>) {
        self.kets.truncate(snap.len());
        for (i, s) in snap.into_iter().enumerate() {
            if i < self.kets.len() {
                self.kets[i].state = s;
            } else {
                self.kets
                    .push(new_ket_with_limits(self.num_qubits, s, &self.limits));
            }
        }
        self.ket_pool
            .truncate(self.options.max_rank.saturating_sub(self.kets.len()));
    }
}

/// Backpropagate the adjoint state `lambda` through a recorded compression step
/// `S_new = S * C` via the exact adjoint `L_in = L_out * C^H`.
fn backprop_compression(
    lambda: &mut Vec<StatevectorBackend>,
    n: usize,
    limits: &ResolvedLimits,
    rec: &RecordedCompression,
    scratch_l: &mut Vec<Complex64>,
    scratch_out: &mut Vec<Complex64>,
) -> Result<()> {
    match rec.kind {
        CompressionKind::OneQubit(q) => {
            let half = 1usize << (n - 1);
            pack_1q_sectors(lambda, n, q, scratch_l)?;
            let k = 2 * rec.r_out;
            let cols = 2 * rec.r_in;
            colmajor_matmul(
                &scratch_l[..half * k],
                &rec.c_mat,
                half,
                k,
                cols,
                true,
                scratch_out,
            )?;
            resize_vec_kets(lambda, n, limits, rec.r_in)?;
            unpack_1q_sectors(&scratch_out[..half * cols], n, q, lambda);
        }
        CompressionKind::TwoQubit(q0, q1) => {
            let quarter = 1usize << (n - 2);
            pack_2q_sectors(lambda, n, q0, q1, scratch_l)?;
            let k = 4 * rec.r_out;
            let cols = 4 * rec.r_in;
            colmajor_matmul(
                &scratch_l[..quarter * k],
                &rec.c_mat,
                quarter,
                k,
                cols,
                true,
                scratch_out,
            )?;
            resize_vec_kets(lambda, n, limits, rec.r_in)?;
            unpack_2q_sectors(&scratch_out[..quarter * cols], n, q0, q1, lambda);
        }
    }
    Ok(())
}

fn resize_vec_kets(
    kets: &mut Vec<StatevectorBackend>,
    n: usize,
    limits: &ResolvedLimits,
    r_new: usize,
) -> Result<()> {
    if r_new < kets.len() {
        kets.truncate(r_new);
    } else {
        while kets.len() < r_new {
            kets.push(zero_ket_with_limits(n, limits)?);
        }
    }
    Ok(())
}

/// Replay a recorded linear compression step forward without rerunning eigendecomposition.
fn replay_compression_forward(phi: &mut SpectralDmState, rec: &RecordedCompression) -> Result<()> {
    match rec.kind {
        CompressionKind::OneQubit(q) => {
            let half = 1usize << (phi.num_qubits - 1);
            pack_1q_sectors(&phi.kets, phi.num_qubits, q, &mut phi.scratch_s)?;
            let k = 2 * rec.r_in;
            let cols = 2 * rec.r_out;
            colmajor_matmul(
                &phi.scratch_s[..half * k],
                &rec.c_mat,
                half,
                k,
                cols,
                false,
                &mut phi.scratch_out,
            )?;
            phi.resize_kets(rec.r_out)?;
            unpack_1q_sectors(
                &phi.scratch_out[..half * cols],
                phi.num_qubits,
                q,
                &mut phi.kets,
            );
        }
        CompressionKind::TwoQubit(q0, q1) => {
            let quarter = 1usize << (phi.num_qubits - 2);
            pack_2q_sectors(&phi.kets, phi.num_qubits, q0, q1, &mut phi.scratch_s)?;
            let k = 4 * rec.r_in;
            let cols = 4 * rec.r_out;
            colmajor_matmul(
                &phi.scratch_s[..quarter * k],
                &rec.c_mat,
                quarter,
                k,
                cols,
                false,
                &mut phi.scratch_out,
            )?;
            phi.resize_kets(rec.r_out)?;
            unpack_2q_sectors(
                &phi.scratch_out[..quarter * cols],
                phi.num_qubits,
                q0,
                q1,
                &mut phi.kets,
            );
        }
    }
    Ok(())
}

/// Compute `Tr(rho_tilde H)` and its reverse-mode adjoint gradient on [`SpectralDmState`]
/// under optional CPTP noise.
///
/// Exact when no eigenvalues are dropped (`report.discarded_trace == 0.0`). When modes are
/// truncated, evaluates the frozen subspace reverse-mode adjoint (error against the exact
/// noisy gradient scales as `O(||H||_inf * sqrt(discarded_trace))` and omits the derivative
/// of the truncation projector). Identity terms in `hamiltonian` contribute zero to the
/// gradient. Uses `O(sqrt(M))` segmented checkpointing across `M` non-unitary steps;
/// `options.fuse_unitary_runs` is not used during gradient replay. Rejects `QftBlock`,
/// measurements, conditionals, guarded regions, save instructions, readout error, leakage,
/// and quasi-static channels.
///
/// # Examples
///
/// ```
/// use prism_q::circuit::{Circuit, Parameters};
/// use prism_q::gates::Gate;
/// use prism_q::sim::spectral_dm::{SpectralDmOptions, run_spectral_dm_gradient};
/// use prism_q::{PauliObservable, PauliTerm};
///
/// let mut c = Circuit::new(2, 0);
/// c.add_gate(Gate::Ry(0.4), &[0]);
/// c.add_gate(Gate::Cx, &[0, 1]);
/// let params = Parameters::all_rotations(&c);
/// let ham = PauliObservable::from_terms([(1.0, vec![PauliTerm::z(0)])]).unwrap();
/// let out = run_spectral_dm_gradient(&c, None, &ham, &params, SpectralDmOptions::default())
///     .unwrap();
/// assert!((out.value - 0.4_f64.cos()).abs() < 1e-12);
/// assert!((out.gradient[0] + 0.4_f64.sin()).abs() < 1e-12);
/// ```
pub fn run_spectral_dm_gradient(
    circuit: &Circuit,
    noise: Option<&NoiseModel>,
    hamiltonian: &PauliObservable,
    params: &Parameters,
    options: SpectralDmOptions,
) -> Result<SpectralDmGradient> {
    validate_qubit_count(circuit.num_qubits)?;
    options.validate()?;
    validate_evolution_inputs(circuit, noise, circuit.num_qubits, false)?;
    validate_weighted_observable(hamiltonian.terms(), circuit.num_qubits)?;
    params.validate(circuit)?;

    let n = circuit.num_qubits;
    with_spectral_pool(n, || {
        run_spectral_dm_gradient_inner(circuit, noise, hamiltonian, params, options)
    })
}

/// Device variant of [`run_spectral_dm_gradient`].
///
/// Keeps spectral eigenkets, adjoint states, and Kraus Gram and recombination steps on
/// `ctx`, spilling checkpoints to host memory when free VRAM falls below headroom.
#[cfg(feature = "gpu")]
pub fn run_spectral_dm_gradient_with_gpu(
    circuit: &Circuit,
    noise: Option<&NoiseModel>,
    hamiltonian: &PauliObservable,
    params: &Parameters,
    options: SpectralDmOptions,
    ctx: std::sync::Arc<crate::gpu::GpuContext>,
) -> Result<SpectralDmGradient> {
    validate_qubit_count(circuit.num_qubits)?;
    options.validate()?;
    validate_evolution_inputs(circuit, noise, circuit.num_qubits, false)?;
    validate_weighted_observable(hamiltonian.terms(), circuit.num_qubits)?;
    params.validate(circuit)?;
    #[cfg(feature = "parallel")]
    crate::backend::init_thread_pool();
    gpu::run_spectral_dm_gradient_gpu(circuit, noise, hamiltonian, params, options, ctx)
}

fn run_spectral_dm_gradient_inner(
    circuit: &Circuit,
    noise: Option<&NoiseModel>,
    hamiltonian: &PauliObservable,
    params: &Parameters,
    options: SpectralDmOptions,
) -> Result<SpectralDmGradient> {
    let n = circuit.num_qubits;
    let num_inst = circuit.instructions.len();
    let mut links_by_inst: Vec<Vec<(usize, f64)>> = vec![Vec::new(); num_inst];
    for link in params.links() {
        links_by_inst[link.instruction].push((link.slot, link.scale));
    }

    // Count instructions carrying non-unitary operations to size O(sqrt(M)) checkpoint stride.
    let nonunitary_insts: Vec<usize> = (0..num_inst)
        .filter(|&i| {
            matches!(circuit.instructions[i], Instruction::Reset { .. })
                || noise
                    .and_then(|m| m.after_gate.get(i))
                    .is_some_and(|evs| !evs.is_empty())
        })
        .collect();
    let stride = (nonunitary_insts.len() as f64).sqrt().ceil().max(1.0) as usize;

    // Forward pass: evolve state, record linear compression maps and segment checkpoints.
    let mut phi = SpectralDmState::new(n, options)?;
    let limits = phi.limits;
    let mut tape: Vec<RecordedCompression> = Vec::new();
    let mut tape_range: Vec<(usize, usize)> = Vec::with_capacity(num_inst);
    let mut checkpoints: Vec<(usize, Vec<Vec<Complex64>>)> = Vec::new();
    let mut nonunitary_seen = 0usize;

    for (idx, inst) in circuit.instructions.iter().enumerate() {
        let events: &[NoiseEvent] = noise
            .and_then(|m| m.after_gate.get(idx))
            .map_or(&[], Vec::as_slice);
        let is_nonunitary = matches!(inst, Instruction::Reset { .. }) || !events.is_empty();
        if is_nonunitary {
            if nonunitary_seen.is_multiple_of(stride) {
                checkpoints.push((idx, phi.snapshot_kets()?));
            }
            nonunitary_seen += 1;
        }

        let t_start = tape.len();
        match inst {
            Instruction::Gate { gate, targets } => {
                phi.apply_gate_unchecked(gate, targets)?;
                for ev in events {
                    phi.apply_channel_recorded(&ev.qubits, &ev.channel, Some(&mut tape))?;
                }
            }
            Instruction::Reset { qubit } => {
                let reset_kraus = [[[ONE, ZERO], [ZERO, ZERO]], [[ZERO, ONE], [ZERO, ZERO]]];
                phi.apply_1q_kraus_recorded(*qubit, &reset_kraus, Some(&mut tape))?;
                for ev in events {
                    phi.apply_channel_recorded(&ev.qubits, &ev.channel, Some(&mut tape))?;
                }
            }
            Instruction::Barrier { .. } => {
                for ev in events {
                    phi.apply_channel_recorded(&ev.qubits, &ev.channel, Some(&mut tape))?;
                }
            }
            Instruction::Measure { .. }
            | Instruction::Conditional { .. }
            | Instruction::Region(_)
            | Instruction::Save { .. } => unreachable!("validated above"),
        }
        tape_range.push((t_start, tape.len()));
    }

    let report = phi.report();

    // Split out the constant identity term so c_0 * I contributes exact 0.0 to gradient
    // even when truncation makes Tr(rho_tilde(theta)) vary with theta.
    let (id_offset, traceless) = hamiltonian.split_identity();
    let masked: Vec<(f64, usize, usize, u32)> = traceless
        .terms()
        .iter()
        .map(|(coeff, terms)| {
            let (xm, zm, ny) = pauli_masks(terms, n)?;
            Ok((*coeff, xm, zm, ny))
        })
        .collect::<Result<_>>()?;

    let mut traceless_value = 0.0f64;
    let mut lambda: Vec<StatevectorBackend> = Vec::with_capacity(phi.rank());
    for ket in &phi.kets {
        let (v, lam_state) = build_lambda_and_value(ket.state_vector(), &masked)?;
        traceless_value += v;
        lambda.push(new_ket_with_limits(n, lam_state, &limits));
    }
    let value = id_offset * report.trace + traceless_value;

    let mut gradient = vec![0.0f64; params.num_slots()];
    let earliest = match params.links().iter().map(|l| l.instruction).min() {
        Some(e) => e,
        None => {
            return Ok(SpectralDmGradient {
                value,
                gradient,
                report,
            });
        }
    };

    // Purely unitary circuit or all trainable gates sit strictly after the last non-unitary op:
    // `phi` is already at `num_inst`, so walk backward in place without replaying any segment.
    let last_nonunitary = nonunitary_insts.last().copied();
    if checkpoints.is_empty() || last_nonunitary.is_some_and(|last_nu| earliest > last_nu) {
        for idx in (earliest..num_inst).rev() {
            step_backward_gate(
                &mut phi,
                &mut lambda,
                &circuit.instructions[idx],
                &links_by_inst[idx],
                idx > earliest,
                &mut gradient,
            );
        }
        return Ok(SpectralDmGradient {
            value,
            gradient,
            report,
        });
    }

    // Build segment boundaries: `[start_idx, end_idx)` where `end_idx` is exclusive.
    let num_segs = checkpoints.len();
    let mut seg_starts: Vec<usize> = checkpoints.iter().map(|&(i, _)| i).collect();
    seg_starts.push(num_inst);
    let first_cp_idx = checkpoints[0].0;

    for seg in (0..num_segs).rev() {
        let s_start = seg_starts[seg];
        let s_end = seg_starts[seg + 1];
        if s_end <= earliest {
            break;
        }

        // Release finished checkpoint buffers; keep checkpoint 0 only if needed for a prefix.
        if seg > 0 || earliest >= first_cp_idx {
            let (_, cp_snap) = checkpoints.pop().expect("checkpoint exists for segment");
            phi.restore_kets_owned(cp_snap);
        } else {
            phi.restore_kets_clone(&checkpoints[0].1)?;
        }

        let mut post_gate_snaps: Vec<(usize, Vec<Vec<Complex64>>)> = Vec::new();
        for (idx, inst) in circuit.instructions[s_start..s_end].iter().enumerate() {
            let abs_idx = s_start + idx;
            let (t0, t1) = tape_range[abs_idx];
            if let Instruction::Gate { gate, targets } = inst {
                phi.apply_gate_unchecked(gate, targets)?;
            }
            if t0 < t1 {
                post_gate_snaps.push((abs_idx, phi.snapshot_kets()?));
                for rec in &tape[t0..t1] {
                    replay_compression_forward(&mut phi, rec)?;
                }
            }
        }

        let stop = s_start.max(earliest);
        for abs_idx in (stop..s_end).rev() {
            let (t0, t1) = tape_range[abs_idx];
            if t0 < t1 {
                for rec in tape[t0..t1].iter().rev() {
                    backprop_compression(
                        &mut lambda,
                        n,
                        &limits,
                        rec,
                        &mut phi.scratch_s,
                        &mut phi.scratch_out,
                    )?;
                }
                let (snap_idx, snap) = post_gate_snaps
                    .pop()
                    .expect("non-unitary snapshot recorded during replay");
                debug_assert_eq!(snap_idx, abs_idx);
                phi.restore_kets_owned(snap);
            }

            step_backward_gate(
                &mut phi,
                &mut lambda,
                &circuit.instructions[abs_idx],
                &links_by_inst[abs_idx],
                abs_idx > earliest,
                &mut gradient,
            );
        }
    }

    // Finish the unitary prefix `[earliest, first_cp_idx)` if any trainable gate lies there.
    if earliest < first_cp_idx {
        let (_, cp0) = checkpoints.pop().expect("checkpoint 0 retained for prefix");
        phi.restore_kets_owned(cp0);
        for abs_idx in (earliest..first_cp_idx).rev() {
            step_backward_gate(
                &mut phi,
                &mut lambda,
                &circuit.instructions[abs_idx],
                &links_by_inst[abs_idx],
                abs_idx > earliest,
                &mut gradient,
            );
        }
    }

    Ok(SpectralDmGradient {
        value,
        gradient,
        report,
    })
}

fn step_backward_gate(
    phi: &mut SpectralDmState,
    lambda: &mut [StatevectorBackend],
    inst: &Instruction,
    links: &[(usize, f64)],
    invert: bool,
    gradient: &mut [f64],
) {
    if let Instruction::Gate { gate, targets } = inst {
        if !links.is_empty() {
            accumulate_gate_gradient(&phi.kets, lambda, gate, targets, links, gradient);
        }
        if invert {
            let inv_g = gate.inverse();
            let _ = phi.apply_gate_unchecked(&inv_g, targets);
            apply_gate_to_kets(lambda, phi.num_qubits, &inv_g, targets);
        }
    }
}

fn apply_gate_to_kets(kets: &mut [StatevectorBackend], n: usize, gate: &Gate, targets: &[usize]) {
    #[cfg(feature = "parallel")]
    if n < kernel_parallel_qubits() && kets.len() > 1 {
        use rayon::prelude::*;
        kets.par_iter_mut()
            .for_each(|ket| ket.dispatch_gate(gate, targets));
        return;
    }
    let _ = n;
    for ket in kets {
        ket.dispatch_gate(gate, targets);
    }
}

fn accumulate_gate_gradient(
    phi_kets: &[StatevectorBackend],
    lambda_kets: &[StatevectorBackend],
    gate: &Gate,
    targets: &[usize],
    links: &[(usize, f64)],
    gradient: &mut [f64],
) {
    if links.is_empty() {
        return;
    }
    let Some(kind) = gate.pauli_generator() else {
        return;
    };
    let mask = [generator_masks(kind, targets)];
    let mut sum_im = 0.0f64;
    for (p, l) in phi_kets.iter().zip(lambda_kets.iter()) {
        let val = pauli_sandwiches_from_masks(l.state_vector(), p.state_vector(), &mask)[0];
        sum_im += val.im;
    }
    for &(slot, scale) in links {
        gradient[slot] += scale * sum_im;
    }
}
