//! Real-symmetric GPU spectral density-matrix state (`8 B/amp`) and on-demand complex promotion.

use std::sync::{Arc, Mutex};

use num_complex::Complex64;

use crate::backend::reserve_dense_output;
use crate::circuit::fusion::{FusionProfile, fuse_circuit_for_profile};
use crate::circuit::{Circuit, Instruction};
use crate::error::{PrismError, ResourceKind, ResourceLimit, Result};
use crate::gates::{Gate, REAL_EPS, mat2_to_real, mat4_to_real, pauli_rot_masks};
use crate::gpu::kernels::spectral::SpectralScratch;
use crate::gpu::kernels::spectral_real::{
    gram_real_device, launch_real_apply_1q, launch_real_apply_2q, launch_real_apply_cx,
    launch_real_apply_cz, launch_real_apply_diag_1q, launch_real_apply_mcu,
    launch_real_apply_pauli_rot, launch_real_apply_swap, launch_real_apply_unitary_nq,
    launch_real_pack_1q, launch_real_pack_2q, launch_real_set_initial_state,
    launch_real_to_complex, launch_real_unpack_1q, launch_real_unpack_2q,
    pauli_expectations_real_device, probabilities_real_device, recomb_real_device,
    trace_real_device,
};
use crate::gpu::{GpuBuffer, GpuContext};
use crate::limits::LimitSource;

#[cfg(feature = "parallel")]
use super::gpu::SVD_FALLBACK_MAX_ELEMS;
use super::gpu::{
    CHECKPOINT_VRAM_HEADROOM, GpuComplexSpectralState, ensure_sector_buf, lock_scratch,
    require_ket_slab_bytes,
};
use super::linalg_real::{
    RecordedRealCompression, build_1q_kraus_gram_real, build_1q_kraus_recomb_real,
    build_2q_kraus_gram_real, build_2q_kraus_recomb_real, dephase_kraus_1q, dephase_kraus_2q,
    dephase_kraus_matrix, ensure_real_scratch, push_single_kraus_tape_real,
    symmetric_evd_descending_into,
};
#[cfg(feature = "parallel")]
use super::linalg_real::{
    needs_svd_guard, qr_svd_kraus_1q_real, qr_svd_kraus_2q_real, try_certified_top_symmetric_evd,
};
use super::{
    CompressionKind, RecordedCompression, SpectralDmOptions, ZERO, select_retained_rank,
    validate_kraus_finite, validate_target,
};

const SQRT_HALF: f64 = std::f64::consts::FRAC_1_SQRT_2;

enum GpuSpectralInner {
    Real(GpuRealSpectralState),
    Complex(GpuComplexSpectralState),
}

/// Device-resident ket slab for [`super::SpectralDmState`], staying in `8 B/amp` real mode
/// while every gate and Kraus channel preserves real symmetry and promoting on demand.
pub(super) struct GpuSpectralState {
    inner: Option<GpuSpectralInner>,
}

impl GpuSpectralState {
    pub(super) fn new(
        ctx: Arc<GpuContext>,
        num_qubits: usize,
        options: SpectralDmOptions,
    ) -> Result<Self> {
        Ok(Self {
            inner: Some(GpuSpectralInner::Real(GpuRealSpectralState::new(
                ctx, num_qubits, options,
            )?)),
        })
    }

    pub(super) fn from_pure_state(
        ctx: Arc<GpuContext>,
        num_qubits: usize,
        amplitudes: &[Complex64],
        options: SpectralDmOptions,
    ) -> Result<Self> {
        let inner = if amplitudes.iter().all(|z| z.im.abs() <= REAL_EPS) {
            GpuSpectralInner::Real(GpuRealSpectralState::from_real_pure_state(
                ctx, num_qubits, amplitudes, options,
            )?)
        } else {
            GpuSpectralInner::Complex(GpuComplexSpectralState::from_pure_state(
                ctx, num_qubits, amplitudes, options,
            )?)
        };
        Ok(Self { inner: Some(inner) })
    }

    #[cfg(test)]
    pub(super) fn is_real(&self) -> bool {
        matches!(self.inner, Some(GpuSpectralInner::Real(_)))
    }

    fn inner(&self) -> &GpuSpectralInner {
        self.inner.as_ref().expect("gpu spectral state live")
    }

    fn inner_mut(&mut self) -> &mut GpuSpectralInner {
        self.inner.as_mut().expect("gpu spectral state live")
    }

    fn promote_to_complex(&mut self) -> Result<&mut GpuComplexSpectralState> {
        if matches!(self.inner, Some(GpuSpectralInner::Real(_))) {
            let Some(GpuSpectralInner::Real(real)) = self.inner.take() else {
                unreachable!()
            };
            match real.promote_to_complex() {
                Ok(complex) => self.inner = Some(GpuSpectralInner::Complex(complex)),
                Err(boxed) => {
                    let (real, err) = *boxed;
                    self.inner = Some(GpuSpectralInner::Real(real));
                    return Err(err);
                }
            }
        }
        let GpuSpectralInner::Complex(complex) = self.inner_mut() else {
            unreachable!()
        };
        Ok(complex)
    }

    pub(super) fn rank(&self) -> usize {
        match self.inner() {
            GpuSpectralInner::Real(r) => r.rank(),
            GpuSpectralInner::Complex(c) => c.rank(),
        }
    }

    pub(super) fn apply_gate_unchecked(&mut self, gate: &Gate, targets: &[usize]) -> Result<()> {
        if let GpuSpectralInner::Real(real) = self.inner_mut() {
            if real.try_apply_gate_unchecked(gate, targets, true)? {
                return Ok(());
            }
            return self
                .promote_to_complex()?
                .apply_gate_unchecked(gate, targets);
        }
        let GpuSpectralInner::Complex(complex) = self.inner_mut() else {
            unreachable!()
        };
        complex.apply_gate_unchecked(gate, targets)
    }

    pub(super) fn apply_unitary_stretch(
        &mut self,
        instructions: &[Instruction],
        fuse_unitary_runs: bool,
    ) -> Result<()> {
        if instructions.is_empty() {
            return Ok(());
        }
        let n = match self.inner() {
            GpuSpectralInner::Real(r) => r.num_qubits,
            GpuSpectralInner::Complex(_) => {
                let GpuSpectralInner::Complex(c) = self.inner_mut() else {
                    unreachable!()
                };
                return c.apply_unitary_stretch(instructions, fuse_unitary_runs);
            }
        };
        let stream: std::borrow::Cow<'_, [Instruction]> =
            if fuse_unitary_runs && instructions.len() > 1 {
                let mut sub = Circuit::new(n, 0);
                sub.instructions = instructions.to_vec();
                match fuse_circuit_for_profile(&sub, true, n, FusionProfile::Host) {
                    std::borrow::Cow::Borrowed(_) => std::borrow::Cow::Borrowed(instructions),
                    std::borrow::Cow::Owned(fused) => std::borrow::Cow::Owned(fused.instructions),
                }
            } else {
                std::borrow::Cow::Borrowed(instructions)
            };
        for inst in stream.as_ref() {
            if let Instruction::Gate { gate, targets } = inst {
                self.apply_gate_unchecked(gate, targets)?;
            }
        }
        Ok(())
    }

    pub(super) fn apply_1q_kraus_recorded(
        &mut self,
        qubit: usize,
        kraus: &[[[Complex64; 2]; 2]],
        options: SpectralDmOptions,
        tape: Option<&mut Vec<RecordedCompression>>,
    ) -> Result<(usize, f64, bool)> {
        if tape.is_none()
            && let GpuSpectralInner::Real(real) = self.inner_mut()
        {
            if let Some(res) = real.try_apply_1q_kraus(qubit, kraus, options)? {
                return Ok(res);
            }
            return self
                .promote_to_complex()?
                .apply_1q_kraus_recorded(qubit, kraus, options, None);
        }
        self.promote_to_complex()?
            .apply_1q_kraus_recorded(qubit, kraus, options, tape)
    }

    pub(super) fn apply_2q_kraus_recorded(
        &mut self,
        q0: usize,
        q1: usize,
        kraus: &[[[Complex64; 4]; 4]],
        options: SpectralDmOptions,
        tape: Option<&mut Vec<RecordedCompression>>,
    ) -> Result<(usize, f64, bool)> {
        if tape.is_none()
            && let GpuSpectralInner::Real(real) = self.inner_mut()
        {
            if let Some(res) = real.try_apply_2q_kraus(q0, q1, kraus, options)? {
                return Ok(res);
            }
            return self
                .promote_to_complex()?
                .apply_2q_kraus_recorded(q0, q1, kraus, options, None);
        }
        self.promote_to_complex()?
            .apply_2q_kraus_recorded(q0, q1, kraus, options, tape)
    }

    pub(super) fn trace(&self) -> Result<f64> {
        match self.inner() {
            GpuSpectralInner::Real(r) => r.trace(),
            GpuSpectralInner::Complex(c) => c.trace(),
        }
    }

    pub(super) fn purity(&self) -> Result<f64> {
        match self.inner() {
            GpuSpectralInner::Real(r) => r.purity(),
            GpuSpectralInner::Complex(c) => c.purity(),
        }
    }

    pub(super) fn probabilities(&self, out: &mut [f64]) -> Result<()> {
        match self.inner() {
            GpuSpectralInner::Real(r) => r.probabilities(out),
            GpuSpectralInner::Complex(c) => c.probabilities(out),
        }
    }

    pub(super) fn pauli_expectations(&self, masks: &[(usize, usize, u32)]) -> Result<Vec<f64>> {
        match self.inner() {
            GpuSpectralInner::Real(r) => r.pauli_expectations(masks),
            GpuSpectralInner::Complex(c) => c.pauli_expectations(masks),
        }
    }

    pub(super) fn export_density_matrix(&self) -> Result<Vec<Complex64>> {
        match self.inner() {
            GpuSpectralInner::Real(r) => r.export_density_matrix(),
            GpuSpectralInner::Complex(c) => c.export_density_matrix(),
        }
    }
}

/// Real `f64` ket slab (`8 B/amp`) and host scratch for [`super::SpectralDmState`] on the GPU.
pub(super) struct GpuRealSpectralState {
    // Device allocations declared before `ctx` so they drop while the CUDA context is live.
    pub(super) kets: GpuBuffer<f64>,
    pub(super) scratch: Mutex<SpectralScratch>,
    pub(super) ctx: Arc<GpuContext>,
    pub(super) num_qubits: usize,
    pub(super) rank: usize,
    cap_rank: usize,
    host_a: Vec<f64>,
    host_g: Vec<f64>,
    host_c: Vec<f64>,
    host_evals: Vec<f64>,
    host_evecs: Vec<f64>,
    host_order: Vec<(usize, f64)>,
}

pub(super) enum GpuRealCheckpoint {
    Device { buf: GpuBuffer<f64>, rank: usize },
    Host { data: Vec<f64>, rank: usize },
}

fn real_ket_slab_bytes(num_qubits: usize, rank: usize) -> Option<usize> {
    (1usize << num_qubits)
        .checked_mul(rank)
        .and_then(|amps| amps.checked_mul(8))
}

pub(super) fn require_real_ket_slab_bytes(
    ctx: &GpuContext,
    num_qubits: usize,
    rank: usize,
    operation: String,
) -> Result<()> {
    let Some(bytes) = real_ket_slab_bytes(num_qubits, rank) else {
        let required = (1u128 << num_qubits)
            .saturating_mul(rank as u128)
            .saturating_mul(8);
        let limit = ctx.vram_available().unwrap_or(0) as u128;
        return Err(PrismError::ResourceLimit(Box::new(ResourceLimit {
            backend: "spectral_dm-gpu".to_string(),
            operation,
            resource: ResourceKind::DeviceBytes,
            required,
            limit,
            env_var: None,
            knob: None,
            limit_source: LimitSource::Detected,
        })));
    };
    ctx.require_device_bytes("spectral_dm-gpu", operation, Some(bytes))
}

fn dephase_dense_matrix(mat: &[Complex64]) -> Option<Vec<f64>> {
    let mut best = Complex64::new(0.0, 0.0);
    let mut best_sq = 0.0f64;
    for &z in mat {
        let sq = z.norm_sqr();
        if sq > best_sq {
            best_sq = sq;
            best = z;
        }
    }
    if best_sq == 0.0 {
        return Some(vec![0.0; mat.len()]);
    }
    let scale = best_sq.sqrt();
    let inv_phase = best.conj() / scale;
    let tol = 1e-13 * scale;
    let mut out = Vec::with_capacity(mat.len());
    for &z in mat {
        let rot = z * inv_phase;
        if rot.im.abs() > tol {
            return None;
        }
        out.push(rot.re);
    }
    Some(out)
}

fn strict_dense_real(mat: &[Complex64]) -> Option<Vec<f64>> {
    let mut out = Vec::with_capacity(mat.len());
    for &z in mat {
        if z.im.abs() > REAL_EPS {
            return None;
        }
        out.push(z.re);
    }
    Some(out)
}

fn is_diag_real_2x2(m: &[[f64; 2]; 2]) -> bool {
    m[0][1].abs() <= REAL_EPS && m[1][0].abs() <= REAL_EPS
}

/// Apply `gate` to the real ket slab when `gate` preserves `rho = rho^*` (up to global
/// phase when `allow_global_dephase` is true). Atomic: leaves `kets` untouched and returns
/// `Ok(false)` whenever any sub-operation is complex.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_apply_real_gate_to_buffer(
    ctx: &GpuContext,
    kets: &mut GpuBuffer<f64>,
    scratch: &mut SpectralScratch,
    num_qubits: usize,
    rank: usize,
    gate: &Gate,
    targets: &[usize],
    allow_global_dephase: bool,
) -> Result<bool> {
    let convert_2x2 = |mat: &[[Complex64; 2]; 2]| -> Option<[[f64; 2]; 2]> {
        if allow_global_dephase {
            dephase_kraus_matrix(mat)
        } else {
            mat2_to_real(mat)
        }
    };
    let convert_4x4 = |mat: &[[Complex64; 4]; 4]| -> Option<[[f64; 4]; 4]> {
        if allow_global_dephase {
            dephase_kraus_matrix(mat)
        } else {
            mat4_to_real(mat)
        }
    };

    match gate {
        Gate::Id => Ok(true),
        Gate::Z => {
            launch_real_apply_diag_1q(ctx, kets, num_qubits, rank, targets[0], 1.0, -1.0)?;
            Ok(true)
        }
        Gate::X => {
            launch_real_apply_1q(
                ctx,
                kets,
                num_qubits,
                rank,
                targets[0],
                &[[0.0, 1.0], [1.0, 0.0]],
            )?;
            Ok(true)
        }
        Gate::Y => {
            if !allow_global_dephase {
                return Ok(false);
            }
            launch_real_apply_1q(
                ctx,
                kets,
                num_qubits,
                rank,
                targets[0],
                &[[0.0, -1.0], [1.0, 0.0]],
            )?;
            Ok(true)
        }
        Gate::H => {
            launch_real_apply_1q(
                ctx,
                kets,
                num_qubits,
                rank,
                targets[0],
                &[[SQRT_HALF, SQRT_HALF], [SQRT_HALF, -SQRT_HALF]],
            )?;
            Ok(true)
        }
        Gate::Ry(theta) => {
            let (s, c) = (0.5 * theta).sin_cos();
            launch_real_apply_1q(ctx, kets, num_qubits, rank, targets[0], &[[c, -s], [s, c]])?;
            Ok(true)
        }
        Gate::S
        | Gate::Sdg
        | Gate::T
        | Gate::Tdg
        | Gate::SX
        | Gate::SXdg
        | Gate::QftBlock { .. } => Ok(false),
        Gate::Rx(_) | Gate::Rz(_) | Gate::P(_) => {
            let m = gate.matrix_2x2();
            let Some(rm) = convert_2x2(&m) else {
                return Ok(false);
            };
            if is_diag_real_2x2(&rm) {
                launch_real_apply_diag_1q(
                    ctx, kets, num_qubits, rank, targets[0], rm[0][0], rm[1][1],
                )?;
            } else {
                launch_real_apply_1q(ctx, kets, num_qubits, rank, targets[0], &rm)?;
            }
            Ok(true)
        }
        Gate::Fused(mat) => {
            let Some(rm) = convert_2x2(mat) else {
                return Ok(false);
            };
            if is_diag_real_2x2(&rm) {
                launch_real_apply_diag_1q(
                    ctx, kets, num_qubits, rank, targets[0], rm[0][0], rm[1][1],
                )?;
            } else {
                launch_real_apply_1q(ctx, kets, num_qubits, rank, targets[0], &rm)?;
            }
            Ok(true)
        }
        Gate::Cx => {
            launch_real_apply_cx(ctx, kets, num_qubits, rank, targets[0], targets[1])?;
            Ok(true)
        }
        Gate::Cz => {
            launch_real_apply_cz(ctx, kets, num_qubits, rank, targets[0], targets[1])?;
            Ok(true)
        }
        Gate::Swap => {
            launch_real_apply_swap(ctx, kets, num_qubits, rank, targets[0], targets[1])?;
            Ok(true)
        }
        Gate::Rzz(theta) => {
            let s = (0.5 * theta).sin();
            if s.abs() <= REAL_EPS {
                return Ok(true);
            }
            if allow_global_dephase && (0.5 * theta).cos().abs() <= REAL_EPS {
                let diag = [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, -1.0, 0.0, 0.0],
                    [0.0, 0.0, -1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ];
                launch_real_apply_2q(ctx, kets, num_qubits, rank, targets[0], targets[1], &diag)?;
                return Ok(true);
            }
            Ok(false)
        }
        Gate::Cu(mat) => {
            // Controlled target phase is relative against control=0: require strictly real.
            let Some(rm) = mat2_to_real(mat) else {
                return Ok(false);
            };
            launch_real_apply_mcu(ctx, kets, num_qubits, rank, &[targets[0]], targets[1], &rm)?;
            Ok(true)
        }
        Gate::Mcu(data) => {
            let Some(rm) = mat2_to_real(data.mat()) else {
                return Ok(false);
            };
            let n_ctrl = data.num_controls() as usize;
            launch_real_apply_mcu(
                ctx,
                kets,
                num_qubits,
                rank,
                &targets[..n_ctrl],
                targets[n_ctrl],
                &rm,
            )?;
            Ok(true)
        }
        Gate::Fused2q(mat) => {
            let Some(rm) = convert_4x4(mat) else {
                return Ok(false);
            };
            launch_real_apply_2q(ctx, kets, num_qubits, rank, targets[0], targets[1], &rm)?;
            Ok(true)
        }
        Gate::BatchPhase(data) => {
            if !data.phases().iter().all(|&(_, p)| p.im.abs() <= REAL_EPS) {
                return Ok(false);
            }
            let ctrl = targets[0];
            for &(tgt, phase) in data.phases() {
                let u = [[1.0, 0.0], [0.0, phase.re]];
                launch_real_apply_mcu(ctx, kets, num_qubits, rank, &[ctrl], tgt, &u)?;
            }
            Ok(true)
        }
        Gate::BatchRzz(data) => {
            let all_real = data.edges().iter().all(|&(_, _, theta)| {
                (0.5 * theta).sin().abs() <= REAL_EPS
                    || (allow_global_dephase && (0.5 * theta).cos().abs() <= REAL_EPS)
            });
            if !all_real {
                return Ok(false);
            }
            for &(q0, q1, theta) in data.edges() {
                if (0.5 * theta).sin().abs() > REAL_EPS {
                    let diag = [
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0, -1.0, 0.0, 0.0],
                        [0.0, 0.0, -1.0, 0.0],
                        [0.0, 0.0, 0.0, 1.0],
                    ];
                    launch_real_apply_2q(ctx, kets, num_qubits, rank, q0, q1, &diag)?;
                }
            }
            Ok(true)
        }
        Gate::DiagonalBatch(data) => {
            let mut ops_1q = Vec::new();
            let mut ops_2q = Vec::new();
            for entry in data.entries() {
                if let Some((q, mat)) = entry.as_1q_matrix() {
                    let Some(rm) = convert_2x2(&mat) else {
                        return Ok(false);
                    };
                    ops_1q.push((q, rm[0][0], rm[1][1]));
                } else if let Some((q0, q1, mat)) = entry.as_2q_matrix() {
                    let Some(rm) = convert_4x4(&mat) else {
                        return Ok(false);
                    };
                    ops_2q.push((q0, q1, rm));
                }
            }
            for (q, d0, d1) in ops_1q {
                launch_real_apply_diag_1q(ctx, kets, num_qubits, rank, q, d0, d1)?;
            }
            for (q0, q1, rm) in ops_2q {
                launch_real_apply_2q(ctx, kets, num_qubits, rank, q0, q1, &rm)?;
            }
            Ok(true)
        }
        Gate::MultiFused(data) => {
            let mut converted = Vec::with_capacity(data.gates().len());
            for &(q, ref mat) in data.gates() {
                let Some(rm) = convert_2x2(mat) else {
                    return Ok(false);
                };
                converted.push((q, rm));
            }
            for (q, rm) in converted {
                if is_diag_real_2x2(&rm) {
                    launch_real_apply_diag_1q(ctx, kets, num_qubits, rank, q, rm[0][0], rm[1][1])?;
                } else {
                    launch_real_apply_1q(ctx, kets, num_qubits, rank, q, &rm)?;
                }
            }
            Ok(true)
        }
        Gate::Multi2q(data) => {
            let mut converted = Vec::with_capacity(data.gates().len());
            for &(q0, q1, ref mat) in data.gates() {
                let Some(rm) = convert_4x4(mat) else {
                    return Ok(false);
                };
                converted.push((q0, q1, rm));
            }
            for (q0, q1, rm) in converted {
                launch_real_apply_2q(ctx, kets, num_qubits, rank, q0, q1, &rm)?;
            }
            Ok(true)
        }
        Gate::PauliRot(data) => {
            let (xm, zm, ny) = pauli_rot_masks(targets, data.axes());
            if (0.5 * data.theta()).sin().abs() <= REAL_EPS {
                return Ok(true);
            }
            if (ny & 1) == 0 {
                return Ok(false);
            }
            launch_real_apply_pauli_rot(ctx, kets, num_qubits, rank, xm, zm, ny, data.theta())?;
            Ok(true)
        }
        Gate::MultiPauliRot(data) => {
            let all_real = data.rotations().iter().all(|&(xm, zm, theta)| {
                (0.5 * theta).sin().abs() <= REAL_EPS || ((xm & zm).count_ones() & 1) == 1
            });
            if !all_real {
                return Ok(false);
            }
            for &(xm, zm, theta) in data.rotations() {
                if (0.5 * theta).sin().abs() > REAL_EPS {
                    let ny = (xm & zm).count_ones();
                    launch_real_apply_pauli_rot(ctx, kets, num_qubits, rank, xm, zm, ny, theta)?;
                }
            }
            Ok(true)
        }
        Gate::Unitary(data) => {
            if targets.is_empty() || targets.len() > 4 {
                return Ok(false);
            }
            let mat = if allow_global_dephase {
                dephase_dense_matrix(data.matrix())
            } else {
                strict_dense_real(data.matrix())
            };
            let Some(rm) = mat else {
                return Ok(false);
            };
            launch_real_apply_unitary_nq(ctx, kets, scratch, num_qubits, rank, targets, &rm)?;
            Ok(true)
        }
    }
}

pub(super) fn gate_is_strictly_real_for_gradient(gate: &Gate, targets: &[usize]) -> bool {
    match gate {
        Gate::Id | Gate::X | Gate::Z | Gate::H | Gate::Ry(_) | Gate::Cx | Gate::Cz | Gate::Swap => {
            true
        }
        Gate::S
        | Gate::Sdg
        | Gate::T
        | Gate::Tdg
        | Gate::SX
        | Gate::SXdg
        | Gate::Y
        | Gate::QftBlock { .. } => false,
        Gate::Rx(_) | Gate::Rz(_) | Gate::P(_) => mat2_to_real(&gate.matrix_2x2()).is_some(),
        Gate::Fused(mat) | Gate::Cu(mat) => mat2_to_real(mat).is_some(),
        Gate::Mcu(data) => mat2_to_real(data.mat()).is_some(),
        Gate::Fused2q(mat) => mat4_to_real(mat).is_some(),
        Gate::Rzz(theta) => (0.5 * theta).sin().abs() <= REAL_EPS,
        Gate::BatchPhase(data) => data.phases().iter().all(|&(_, p)| p.im.abs() <= REAL_EPS),
        Gate::BatchRzz(data) => data
            .edges()
            .iter()
            .all(|&(_, _, theta)| (0.5 * theta).sin().abs() <= REAL_EPS),
        Gate::DiagonalBatch(data) => data.entries().iter().all(|entry| {
            if let Some((_, mat)) = entry.as_1q_matrix() {
                mat2_to_real(&mat).is_some()
            } else if let Some((_, _, mat)) = entry.as_2q_matrix() {
                mat4_to_real(&mat).is_some()
            } else {
                true
            }
        }),
        Gate::MultiFused(data) => data
            .gates()
            .iter()
            .all(|(_, mat)| mat2_to_real(mat).is_some()),
        Gate::Multi2q(data) => data
            .gates()
            .iter()
            .all(|(_, _, mat)| mat4_to_real(mat).is_some()),
        Gate::PauliRot(data) => {
            let (_, _, ny) = pauli_rot_masks(targets, data.axes());
            (ny & 1) == 1 || (0.5 * data.theta()).sin().abs() <= REAL_EPS
        }
        Gate::MultiPauliRot(data) => data.rotations().iter().all(|&(xm, zm, theta)| {
            ((xm & zm).count_ones() & 1) == 1 || (0.5 * theta).sin().abs() <= REAL_EPS
        }),
        Gate::Unitary(data) => {
            !targets.is_empty() && targets.len() <= 4 && strict_dense_real(data.matrix()).is_some()
        }
    }
}

impl GpuRealSpectralState {
    pub(super) fn new(
        ctx: Arc<GpuContext>,
        num_qubits: usize,
        options: SpectralDmOptions,
    ) -> Result<Self> {
        // Reserve `2 * 8 * dim * max_rank` (`kets + s_buf`), matching `16 * dim * max_rank`
        // while keeping live allocations at 8 B/amp (`2x` lower peak VRAM across slabs).
        require_ket_slab_bytes(
            &ctx,
            num_qubits,
            options.max_rank,
            format!("init ({num_qubits} qubits, max_rank={})", options.max_rank),
        )?;
        let dim = 1usize << num_qubits;
        let mut kets = GpuBuffer::<f64>::alloc_zeros(ctx.device(), dim)?;
        launch_real_set_initial_state(&ctx, &mut kets)?;
        Ok(Self {
            kets,
            scratch: Mutex::new(SpectralScratch::default()),
            ctx,
            num_qubits,
            rank: 1,
            cap_rank: 1,
            host_a: Vec::new(),
            host_g: Vec::new(),
            host_c: Vec::new(),
            host_evals: Vec::new(),
            host_evecs: Vec::new(),
            host_order: Vec::new(),
        })
    }

    pub(super) fn from_real_pure_state(
        ctx: Arc<GpuContext>,
        num_qubits: usize,
        amplitudes: &[Complex64],
        options: SpectralDmOptions,
    ) -> Result<Self> {
        require_ket_slab_bytes(
            &ctx,
            num_qubits,
            options.max_rank,
            format!(
                "from_pure_state ({num_qubits} qubits, max_rank={})",
                options.max_rank
            ),
        )?;
        let real_amps: Vec<f64> = amplitudes.iter().map(|z| z.re).collect();
        let kets = GpuBuffer::<f64>::from_host(ctx.device(), &real_amps)?;
        Ok(Self {
            kets,
            scratch: Mutex::new(SpectralScratch::default()),
            ctx,
            num_qubits,
            rank: 1,
            cap_rank: 1,
            host_a: Vec::new(),
            host_g: Vec::new(),
            host_c: Vec::new(),
            host_evals: Vec::new(),
            host_evecs: Vec::new(),
            host_order: Vec::new(),
        })
    }

    pub(super) fn rank(&self) -> usize {
        self.rank
    }

    pub(super) fn promote_to_complex(
        self,
    ) -> std::result::Result<GpuComplexSpectralState, Box<(Self, PrismError)>> {
        if let Err(err) = require_ket_slab_bytes(
            &self.ctx,
            self.num_qubits,
            self.cap_rank,
            format!(
                "promote_to_complex ({} qubits, rank={})",
                self.num_qubits, self.cap_rank
            ),
        ) {
            return Err(Box::new((self, err)));
        }
        let dim = 1usize << self.num_qubits;
        let mut complex_kets =
            match GpuBuffer::<f64>::alloc_zeros(self.ctx.device(), 2 * dim * self.cap_rank) {
                Ok(buf) => buf,
                Err(err) => return Err(Box::new((self, err))),
            };
        if let Err(err) =
            launch_real_to_complex(&self.ctx, &self.kets, &mut complex_kets, dim * self.rank)
        {
            return Err(Box::new((self, err)));
        }
        Ok(GpuComplexSpectralState::from_promoted(
            complex_kets,
            self.scratch,
            self.ctx,
            self.num_qubits,
            self.rank,
            self.cap_rank,
        ))
    }

    pub(super) fn ensure_ket_capacity(
        &mut self,
        needed_rank: usize,
        max_rank: usize,
    ) -> Result<()> {
        if needed_rank <= self.cap_rank {
            return Ok(());
        }
        let target_cap = needed_rank
            .next_power_of_two()
            .min(max_rank.max(needed_rank));
        require_real_ket_slab_bytes(
            &self.ctx,
            self.num_qubits,
            target_cap,
            format!("grow kets ({} qubits, rank={target_cap})", self.num_qubits),
        )?;
        let dim = 1usize << self.num_qubits;
        let mut new_buf = GpuBuffer::<f64>::alloc_zeros(self.ctx.device(), dim * target_cap)?;
        if self.rank > 0 {
            new_buf.copy_prefix_from_device(self.ctx.device(), &self.kets, dim * self.rank)?;
        }
        self.kets = new_buf;
        self.cap_rank = target_cap;
        Ok(())
    }

    pub(super) fn try_apply_gate_unchecked(
        &mut self,
        gate: &Gate,
        targets: &[usize],
        allow_global_dephase: bool,
    ) -> Result<bool> {
        let mut scratch = lock_scratch(&self.scratch);
        try_apply_real_gate_to_buffer(
            &self.ctx,
            &mut self.kets,
            &mut scratch,
            self.num_qubits,
            self.rank,
            gate,
            targets,
            allow_global_dephase,
        )
    }

    pub(super) fn apply_1q_kraus_real(
        &mut self,
        qubit: usize,
        kraus: &[[[f64; 2]; 2]],
        options: SpectralDmOptions,
        mut tape: Option<&mut Vec<RecordedRealCompression>>,
    ) -> Result<(usize, f64, bool)> {
        let r = self.rank;
        if kraus.len() == 1 {
            let op = kraus[0];
            push_single_kraus_tape_real(&mut tape, CompressionKind::OneQubit(qubit), r, &op);
            launch_real_apply_1q(&self.ctx, &mut self.kets, self.num_qubits, r, qubit, &op)?;
            return Ok((r, 0.0, false));
        }

        let m = kraus.len();
        let half = 1usize << (self.num_qubits - 1);
        let cols_s = 2 * r;
        let s_f64_len = half * cols_s;

        {
            let mut scratch = lock_scratch(&self.scratch);
            ensure_sector_buf(&self.ctx, &mut scratch.s_buf, s_f64_len, "apply_1q_kraus")?;
            let s_buf = scratch.s_buf.as_mut().unwrap();
            launch_real_pack_1q(&self.ctx, &self.kets, s_buf, self.num_qubits, r, qubit)?;
            let s_owned = scratch.s_buf.take().unwrap();
            let res = gram_real_device(
                &self.ctx,
                &s_owned,
                half,
                cols_s,
                &mut scratch,
                &mut self.host_a,
            );
            scratch.s_buf = Some(s_owned);
            res?;
        }

        let mr = m * r;
        let g_len = mr * mr;
        ensure_real_scratch(&mut self.host_g, g_len, "apply_1q_kraus")?;
        build_1q_kraus_gram_real(
            &self.host_a[..cols_s * cols_s],
            r,
            kraus,
            &mut self.host_g[..g_len],
        );

        symmetric_evd_descending_into(
            &self.host_g[..g_len],
            mr,
            &mut self.host_evals,
            &mut self.host_evecs,
            &mut self.host_order,
        )?;

        #[cfg(feature = "parallel")]
        if needs_svd_guard(&self.host_evals[..mr], options)
            && half * cols_s <= SVD_FALLBACK_MAX_ELEMS
        {
            let mut s_host = vec![0.0f64; s_f64_len];
            {
                let scratch = lock_scratch(&self.scratch);
                scratch
                    .s_buf
                    .as_ref()
                    .unwrap()
                    .copy_prefix_to_host(self.ctx.device(), &mut s_host)?;
            }
            qr_svd_kraus_1q_real(
                &s_host,
                half,
                r,
                kraus,
                &mut self.host_evals,
                &mut self.host_evecs,
            );
        }

        let (r_new, dropped) = select_retained_rank(&self.host_evals[..mr], options);
        let rows_c = 2 * r;
        let cols_c = 2 * r_new;
        let c_len = rows_c * cols_c;
        ensure_real_scratch(&mut self.host_c, c_len, "apply_1q_kraus")?;
        build_1q_kraus_recomb_real(
            &self.host_evecs[..mr * mr],
            r,
            r_new,
            kraus,
            &mut self.host_c[..c_len],
        );

        self.ensure_ket_capacity(r_new, options.max_rank)?;
        {
            let mut scratch = lock_scratch(&self.scratch);
            ensure_sector_buf(
                &self.ctx,
                &mut scratch.out_buf,
                half * cols_c,
                "apply_1q_kraus",
            )?;
            let s_owned = scratch.s_buf.take().unwrap();
            let res = recomb_real_device(
                &self.ctx,
                &s_owned,
                &self.host_c[..c_len],
                half,
                rows_c,
                cols_c,
                false,
                &mut scratch,
            );
            scratch.s_buf = Some(s_owned);
            res?;
            let out_buf = scratch.out_buf.as_ref().unwrap();
            launch_real_unpack_1q(
                &self.ctx,
                out_buf,
                &mut self.kets,
                self.num_qubits,
                r_new,
                qubit,
            )?;
        }
        self.rank = r_new;

        if let Some(log) = tape {
            log.push(RecordedRealCompression {
                kind: CompressionKind::OneQubit(qubit),
                r_in: r,
                r_out: r_new,
                c_mat: self.host_c[..c_len].to_vec(),
            });
        }
        Ok((r_new, dropped, true))
    }

    pub(super) fn try_apply_1q_kraus(
        &mut self,
        qubit: usize,
        kraus: &[[[Complex64; 2]; 2]],
        options: SpectralDmOptions,
    ) -> Result<Option<(usize, f64, bool)>> {
        validate_target(qubit, self.num_qubits)?;
        if kraus.is_empty() {
            return Err(PrismError::InvalidParameter {
                message: "single-qubit Kraus set must not be empty".into(),
            });
        }
        validate_kraus_finite(kraus, "single-qubit")?;
        let Some(real_kraus) = dephase_kraus_1q(kraus) else {
            return Ok(None);
        };
        Ok(Some(self.apply_1q_kraus_real(
            qubit,
            &real_kraus,
            options,
            None,
        )?))
    }

    pub(super) fn apply_2q_kraus_real(
        &mut self,
        q0: usize,
        q1: usize,
        kraus: &[[[f64; 4]; 4]],
        options: SpectralDmOptions,
        mut tape: Option<&mut Vec<RecordedRealCompression>>,
    ) -> Result<(usize, f64, bool)> {
        let r = self.rank;
        if kraus.len() == 1 {
            let op = kraus[0];
            push_single_kraus_tape_real(&mut tape, CompressionKind::TwoQubit(q0, q1), r, &op);
            launch_real_apply_2q(&self.ctx, &mut self.kets, self.num_qubits, r, q0, q1, &op)?;
            return Ok((r, 0.0, false));
        }

        let m = kraus.len();
        let quarter = 1usize << (self.num_qubits - 2);
        let cols_s = 4 * r;
        let s_f64_len = quarter * cols_s;

        {
            let mut scratch = lock_scratch(&self.scratch);
            ensure_sector_buf(&self.ctx, &mut scratch.s_buf, s_f64_len, "apply_2q_kraus")?;
            let s_buf = scratch.s_buf.as_mut().unwrap();
            launch_real_pack_2q(&self.ctx, &self.kets, s_buf, self.num_qubits, r, q0, q1)?;
            let s_owned = scratch.s_buf.take().unwrap();
            let res = gram_real_device(
                &self.ctx,
                &s_owned,
                quarter,
                cols_s,
                &mut scratch,
                &mut self.host_a,
            );
            scratch.s_buf = Some(s_owned);
            res?;
        }

        let mr = m * r;
        let g_len = mr * mr;
        ensure_real_scratch(&mut self.host_g, g_len, "apply_2q_kraus")?;
        build_2q_kraus_gram_real(
            &self.host_a[..cols_s * cols_s],
            r,
            kraus,
            &mut self.host_g[..g_len],
        );

        #[cfg(feature = "parallel")]
        let fast_evd = try_certified_top_symmetric_evd(
            &self.host_g[..g_len],
            mr,
            options,
            &mut self.host_evals,
            &mut self.host_evecs,
            &mut self.host_order,
        );
        #[cfg(not(feature = "parallel"))]
        let fast_evd: Option<(usize, f64)> = None;

        let (r_new, dropped) = if let Some(res) = fast_evd {
            res
        } else {
            symmetric_evd_descending_into(
                &self.host_g[..g_len],
                mr,
                &mut self.host_evals,
                &mut self.host_evecs,
                &mut self.host_order,
            )?;

            #[cfg(feature = "parallel")]
            if needs_svd_guard(&self.host_evals[..mr], options)
                && quarter * cols_s <= SVD_FALLBACK_MAX_ELEMS
            {
                let mut s_host = vec![0.0f64; s_f64_len];
                {
                    let scratch = lock_scratch(&self.scratch);
                    scratch
                        .s_buf
                        .as_ref()
                        .unwrap()
                        .copy_prefix_to_host(self.ctx.device(), &mut s_host)?;
                }
                qr_svd_kraus_2q_real(
                    &s_host,
                    quarter,
                    r,
                    kraus,
                    &mut self.host_evals,
                    &mut self.host_evecs,
                );
            }

            select_retained_rank(&self.host_evals[..mr], options)
        };
        let rows_c = 4 * r;
        let cols_c = 4 * r_new;
        let c_len = rows_c * cols_c;
        ensure_real_scratch(&mut self.host_c, c_len, "apply_2q_kraus")?;
        build_2q_kraus_recomb_real(
            &self.host_evecs[..mr * r_new],
            r,
            r_new,
            kraus,
            &mut self.host_c[..c_len],
        );

        self.ensure_ket_capacity(r_new, options.max_rank)?;
        {
            let mut scratch = lock_scratch(&self.scratch);
            ensure_sector_buf(
                &self.ctx,
                &mut scratch.out_buf,
                quarter * cols_c,
                "apply_2q_kraus",
            )?;
            let s_owned = scratch.s_buf.take().unwrap();
            let res = recomb_real_device(
                &self.ctx,
                &s_owned,
                &self.host_c[..c_len],
                quarter,
                rows_c,
                cols_c,
                false,
                &mut scratch,
            );
            scratch.s_buf = Some(s_owned);
            res?;
            let out_buf = scratch.out_buf.as_ref().unwrap();
            launch_real_unpack_2q(
                &self.ctx,
                out_buf,
                &mut self.kets,
                self.num_qubits,
                r_new,
                q0,
                q1,
            )?;
        }
        self.rank = r_new;

        if let Some(log) = tape {
            log.push(RecordedRealCompression {
                kind: CompressionKind::TwoQubit(q0, q1),
                r_in: r,
                r_out: r_new,
                c_mat: self.host_c[..c_len].to_vec(),
            });
        }
        Ok((r_new, dropped, true))
    }

    pub(super) fn try_apply_2q_kraus(
        &mut self,
        q0: usize,
        q1: usize,
        kraus: &[[[Complex64; 4]; 4]],
        options: SpectralDmOptions,
    ) -> Result<Option<(usize, f64, bool)>> {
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
        let Some(real_kraus) = dephase_kraus_2q(kraus) else {
            return Ok(None);
        };
        Ok(Some(self.apply_2q_kraus_real(
            q0,
            q1,
            &real_kraus,
            options,
            None,
        )?))
    }

    pub(super) fn trace(&self) -> Result<f64> {
        let mut scratch = lock_scratch(&self.scratch);
        trace_real_device(
            &self.ctx,
            &self.kets,
            self.num_qubits,
            self.rank,
            &mut scratch,
        )
    }

    pub(super) fn purity(&self) -> Result<f64> {
        if self.rank == 1 {
            let t = self.trace()?;
            return Ok(t * t);
        }
        let dim = 1usize << self.num_qubits;
        let mut gram = Vec::new();
        {
            let mut scratch = lock_scratch(&self.scratch);
            gram_real_device(
                &self.ctx,
                &self.kets,
                dim,
                self.rank,
                &mut scratch,
                &mut gram,
            )?;
        }
        Ok(gram.iter().map(|&v| v * v).sum())
    }

    pub(super) fn probabilities(&self, out: &mut [f64]) -> Result<()> {
        let mut scratch = lock_scratch(&self.scratch);
        probabilities_real_device(
            &self.ctx,
            &self.kets,
            self.num_qubits,
            self.rank,
            &mut scratch,
            out,
        )
    }

    pub(super) fn pauli_expectations(&self, masks: &[(usize, usize, u32)]) -> Result<Vec<f64>> {
        let mut scratch = lock_scratch(&self.scratch);
        pauli_expectations_real_device(
            &self.ctx,
            &self.kets,
            self.num_qubits,
            self.rank,
            masks,
            &mut scratch,
        )
    }

    pub(super) fn export_density_matrix(&self) -> Result<Vec<Complex64>> {
        let dim = 1usize << self.num_qubits;
        let mut raw = vec![0.0f64; dim * self.rank];
        self.kets.copy_prefix_to_host(self.ctx.device(), &mut raw)?;
        let mut rho = Vec::new();
        reserve_dense_output(&mut rho, dim * dim, "spectral_dm", "export_density_matrix")?;
        rho.resize(dim * dim, ZERO);
        for k in 0..self.rank {
            let ket = &raw[k * dim..(k + 1) * dim];
            for (r, &sr) in ket.iter().enumerate() {
                if sr == 0.0 {
                    continue;
                }
                let row = &mut rho[r * dim..(r + 1) * dim];
                for (slot, &sc) in row.iter_mut().zip(ket.iter()) {
                    slot.re += sr * sc;
                }
            }
        }
        Ok(rho)
    }

    pub(super) fn snapshot_checkpoint(
        &self,
        dev_pool: &mut Vec<GpuBuffer<f64>>,
    ) -> Result<GpuRealCheckpoint> {
        let dim = 1usize << self.num_qubits;
        let f64_len = dim * self.rank;
        let device = self.ctx.device();
        if let Some(pos) = dev_pool.iter().position(|b| b.len() >= f64_len) {
            let mut buf = dev_pool.swap_remove(pos);
            buf.copy_prefix_from_device(device, &self.kets, f64_len)?;
            return Ok(GpuRealCheckpoint::Device {
                buf,
                rank: self.rank,
            });
        }
        let needed_bytes = f64_len * std::mem::size_of::<f64>();
        let can_alloc_dev = self
            .ctx
            .vram_available()
            .is_ok_and(|free| free >= needed_bytes.saturating_add(CHECKPOINT_VRAM_HEADROOM));
        if can_alloc_dev {
            let mut buf = GpuBuffer::<f64>::alloc_zeros(device, f64_len)?;
            buf.copy_prefix_from_device(device, &self.kets, f64_len)?;
            return Ok(GpuRealCheckpoint::Device {
                buf,
                rank: self.rank,
            });
        }
        let mut data = vec![0.0f64; f64_len];
        self.kets.copy_prefix_to_host(device, &mut data)?;
        Ok(GpuRealCheckpoint::Host {
            data,
            rank: self.rank,
        })
    }

    pub(super) fn restore_checkpoint_owned(
        &mut self,
        cp: GpuRealCheckpoint,
        max_rank: usize,
        dev_pool: &mut Vec<GpuBuffer<f64>>,
    ) -> Result<()> {
        let dim = 1usize << self.num_qubits;
        match cp {
            GpuRealCheckpoint::Device { buf, rank } => {
                self.ensure_ket_capacity(rank, max_rank)?;
                self.kets
                    .copy_prefix_from_device(self.ctx.device(), &buf, dim * rank)?;
                self.rank = rank;
                dev_pool.push(buf);
            }
            GpuRealCheckpoint::Host { data, rank } => {
                self.ensure_ket_capacity(rank, max_rank)?;
                self.kets.copy_prefix_from_host(self.ctx.device(), &data)?;
                self.rank = rank;
            }
        }
        Ok(())
    }

    pub(super) fn restore_checkpoint_ref(
        &mut self,
        cp: &GpuRealCheckpoint,
        max_rank: usize,
    ) -> Result<()> {
        let dim = 1usize << self.num_qubits;
        match cp {
            GpuRealCheckpoint::Device { buf, rank } => {
                self.ensure_ket_capacity(*rank, max_rank)?;
                self.kets
                    .copy_prefix_from_device(self.ctx.device(), buf, dim * (*rank))?;
                self.rank = *rank;
            }
            GpuRealCheckpoint::Host { data, rank } => {
                self.ensure_ket_capacity(*rank, max_rank)?;
                self.kets.copy_prefix_from_host(self.ctx.device(), data)?;
                self.rank = *rank;
            }
        }
        Ok(())
    }
}
