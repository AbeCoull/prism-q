//! CUDA GPU adjoint gradients: complex wave adjoint on `StatevectorBackend` and
//! 11-qubit real adjoint tiling on `RealStatevectorBackend`.

use std::collections::VecDeque;
use std::f64::consts::FRAC_1_SQRT_2;
use std::sync::Arc;

use num_complex::Complex64;

use crate::backend::Backend;
use crate::backend::real_statevector::{RealStatevectorBackend, mat2_to_real, mat4_to_real};
use crate::backend::statevector::StatevectorBackend;
use crate::circuit::parameter::Parameters;
use crate::circuit::{Circuit, Instruction};
use crate::engines::adjoint_gradient::{
    ExpectationGradient, ExpectationJacobian, ExpectationVjp, Footprint, SweepSetup, TermGroup,
    adjoint_is_real_eligible, build_vjp_masked, expectation_gradient_within,
    expectation_jacobian_within, expectation_vjp_within, group_real_terms_by_xmask,
    group_terms_by_xmask, initial_state_is_real, inverse_instruction, multi_observables_are_real,
    reduce_adjoint_observable, reduce_multi_observables, run_forward_pass_from,
    run_forward_pass_real_from, run_planned_backward_sweep, validate_adjoint_circuit,
    validate_vjp_cotangents,
};
use crate::engines::unified_pauli::PauliTerm;
use crate::error::Result;
use crate::gates::Gate;
use crate::gpu::kernels::adjoint as ak;
use crate::gpu::{GpuBuffer, GpuContext};
use crate::limits::ResolvedLimits;
use crate::observable::{PauliObservable, validate_weighted_observable};

const ADJOINT_SCRATCH_BYTES: usize = 16 * 1024 * 1024;
pub(crate) const RADJ_MAX_TILE_GRADS: usize = 64;

/// Device VRAM required for `num_states` adjoint statevectors plus reduction and
/// tile-partial scratch. Returns `None` on `usize` overflow.
fn adjoint_gpu_states_required_bytes(
    num_qubits: usize,
    num_states: usize,
    real: bool,
) -> Option<usize> {
    if num_qubits >= usize::BITS as usize {
        return None;
    }
    let bytes_per_amp = (if real { 8usize } else { 16usize }).checked_mul(num_states)?;
    (1usize << num_qubits)
        .checked_mul(bytes_per_amp)
        .and_then(|b| b.checked_add(ADJOINT_SCRATCH_BYTES))
}

/// Device VRAM required for two adjoint statevectors (`phi` and `lambda`) plus
/// reduction and tile-partial scratch. Returns `None` on `usize` overflow.
pub(crate) fn adjoint_gpu_required_bytes(num_qubits: usize, real: bool) -> Option<usize> {
    adjoint_gpu_states_required_bytes(num_qubits, 2, real)
}

/// Compute `<H>` and its exact gradient on a CUDA device, selecting the 11-qubit
/// co-tiled real adjoint engine when the kept circuit and Hamiltonian are real, and
/// the wave-based complex GPU adjoint engine otherwise.
///
/// When `soft` is true (`AutoGpu`), widths below `gpu::min_qubits()` or larger than
/// free VRAM fall back to the CPU adjoint engine. When `soft` is false
/// (`StatevectorGpu`), widths below `gpu::min_qubits()` still fall back to host while
/// an oversized VRAM request returns `PrismError::ResourceLimit`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn expectation_gradient_with_gpu(
    ctx: &Arc<GpuContext>,
    soft: bool,
    circuit: &Circuit,
    hamiltonian: &[(f64, Vec<PauliTerm>)],
    params: &Parameters,
    seed: u64,
    limits: &ResolvedLimits,
    initial_state: Option<&[Complex64]>,
) -> Result<ExpectationGradient> {
    validate_adjoint_circuit(circuit, params, limits)?;
    if let Some(amps) = initial_state {
        crate::backend::validate_initial_amplitudes(amps)?;
    }

    if soft
        && initial_state.is_none()
        && let Some(grad) = crate::engines::subspace::try_subspace_adjoint_gradient(
            circuit,
            hamiltonian,
            params,
            limits,
        )?
    {
        return Ok(grad);
    }

    let tapered_owned = if initial_state.is_none() {
        super::adjoint_gradient::try_taper_adjoint(circuit, hamiltonian, params, limits)
    } else {
        None
    };
    let (circuit, hamiltonian, params) = match &tapered_owned {
        Some(t) => (&t.circuit, t.hamiltonian.as_slice(), &t.params),
        None => (circuit, hamiltonian, params),
    };
    let n = circuit.num_qubits;

    if n < crate::gpu::min_qubits() {
        return expectation_gradient_within(
            circuit,
            hamiltonian,
            params,
            seed,
            limits,
            None,
            initial_state,
        );
    }

    let real =
        initial_state_is_real(initial_state) && adjoint_is_real_eligible(circuit, hamiltonian);
    let needed = adjoint_gpu_required_bytes(n, real);

    if soft {
        let fits = match (needed, ctx.vram_available()) {
            (Some(req), Ok(free)) => req <= free,
            _ => false,
        };
        if !fits {
            return expectation_gradient_within(
                circuit,
                hamiltonian,
                params,
                seed,
                limits,
                None,
                initial_state,
            );
        }
    } else {
        ctx.require_device_bytes(
            if real {
                "real-statevector-gpu"
            } else {
                "statevector-gpu"
            },
            format!("the {n}-qubit adjoint state pair on the device"),
            needed,
        )?;
    }

    let (masked, in_cone, kept) = reduce_adjoint_observable(circuit, hamiltonian)?;

    if real {
        expectation_gradient_real_gpu(
            ctx,
            circuit,
            &masked,
            &in_cone,
            &kept,
            params,
            seed,
            limits,
            initial_state,
        )
    } else {
        expectation_gradient_complex_gpu(
            ctx,
            circuit,
            &masked,
            &in_cone,
            &kept,
            params,
            seed,
            limits,
            initial_state,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn expectation_gradient_complex_gpu(
    ctx: &Arc<GpuContext>,
    circuit: &Circuit,
    masked: &[(f64, usize, usize, u32)],
    in_cone: &[bool],
    kept: &[usize],
    params: &Parameters,
    seed: u64,
    limits: &ResolvedLimits,
    initial_state: Option<&[Complex64]>,
) -> Result<ExpectationGradient> {
    let n = circuit.num_qubits;
    let dim = 1usize << n;

    let mut phi = StatevectorBackend::with_limits(seed, limits).with_gpu(ctx.clone());
    run_forward_pass_from(&mut phi, circuit, kept, None, initial_state)?;

    let mut lambda = StatevectorBackend::with_limits(seed, limits).with_gpu(ctx.clone());
    lambda.init_gpu_zeros(n, circuit.num_classical_bits)?;

    let value = build_complex_lambda_gpu(ctx, &phi, &mut lambda, dim, masked)?;

    let mut gradient = vec![0.0; params.num_slots()];
    let Some(setup) = SweepSetup::build(params, in_cone, kept) else {
        return Ok(ExpectationGradient { value, gradient });
    };

    run_complex_gpu_backward(ctx, circuit, &setup, &mut phi, &mut lambda, &mut gradient)?;

    Ok(ExpectationGradient { value, gradient })
}

fn run_complex_gpu_backward(
    ctx: &Arc<GpuContext>,
    circuit: &Circuit,
    setup: &SweepSetup<'_>,
    phi: &mut StatevectorBackend,
    lambda: &mut StatevectorBackend,
    gradient: &mut [f64],
) -> Result<()> {
    let dim = 1usize << circuit.num_qubits;
    run_planned_backward_sweep(circuit, setup, phi, lambda, gradient, |lam, st, masks| {
        let lam_buf = lam.gpu_buffer().expect("lambda lives on GPU");
        let phi_buf = st.gpu_buffer().expect("phi lives on GPU");
        ak::launch_complex_pauli_sandwiches_im(ctx, lam_buf, phi_buf, dim, masks)
    })
}

pub(crate) struct PackedTermGroups {
    pub(crate) d_gx: GpuBuffer<u64>,
    pub(crate) d_go: GpuBuffer<u32>,
    pub(crate) d_tz: GpuBuffer<u64>,
    pub(crate) d_tr: GpuBuffer<f64>,
}

pub(crate) fn upload_term_groups<T>(
    ctx: &GpuContext,
    groups: &[TermGroup<T>],
    mut on_factor: impl FnMut(&T) -> f64,
) -> Result<PackedTermGroups> {
    let mut group_xmasks = Vec::with_capacity(groups.len());
    let mut group_offsets = Vec::with_capacity(groups.len() + 1);
    let mut term_zmasks = Vec::new();
    let mut term_re = Vec::new();
    group_offsets.push(0u32);
    for g in groups {
        group_xmasks.push(g.xmask as u64);
        for (zmask, factor) in &g.terms {
            term_zmasks.push(*zmask as u64);
            term_re.push(on_factor(factor));
        }
        group_offsets.push(term_zmasks.len() as u32);
    }
    let dev = ctx.device();
    Ok(PackedTermGroups {
        d_gx: GpuBuffer::from_host(dev, &group_xmasks)?,
        d_go: GpuBuffer::from_host(dev, &group_offsets)?,
        d_tz: GpuBuffer::from_host(dev, &term_zmasks)?,
        d_tr: GpuBuffer::from_host(dev, &term_re)?,
    })
}

fn build_complex_lambda_gpu(
    ctx: &GpuContext,
    phi: &StatevectorBackend,
    lambda: &mut StatevectorBackend,
    dim: usize,
    masked: &[(f64, usize, usize, u32)],
) -> Result<f64> {
    if masked.is_empty() {
        lambda
            .gpu_buffer_mut()
            .expect("lambda lives on GPU")
            .zero(ctx.device())?;
        return Ok(0.0);
    }
    if dim >= ak::MIN_GPU_TILED_DIM && masked.len() >= ak::MIN_GPU_TILED_TERMS {
        let raw_terms: Vec<(u64, u64, f64, f64)> = masked
            .iter()
            .map(|&(coeff, xmask, zmask, num_y)| {
                let factor = crate::observable::i_pow(num_y) * coeff;
                (xmask as u64, zmask as u64, factor.re, factor.im)
            })
            .collect();
        let phi_buf = phi.gpu_buffer().expect("phi lives on GPU");
        let lam_buf = lambda.gpu_buffer_mut().expect("lambda lives on GPU");
        let (_, val, _) =
            ak::launch_complex_tiled_operator(ctx, phi_buf, Some(lam_buf), dim, &raw_terms)?;
        return Ok(val);
    }
    let groups = group_terms_by_xmask(masked);
    if groups.is_empty() {
        lambda
            .gpu_buffer_mut()
            .expect("lambda lives on GPU")
            .zero(ctx.device())?;
        return Ok(0.0);
    }
    let mut term_im = Vec::new();
    let packed = upload_term_groups(ctx, &groups, |factor| {
        term_im.push(factor.im);
        factor.re
    })?;
    let d_ti = GpuBuffer::from_host(ctx.device(), &term_im)?;
    let phi_buf = phi.gpu_buffer().expect("phi lives on GPU");
    let lam_buf = lambda.gpu_buffer_mut().expect("lambda lives on GPU");
    ak::launch_complex_build_lambda_and_value(
        ctx,
        phi_buf,
        lam_buf,
        dim,
        &packed.d_gx,
        &packed.d_go,
        &packed.d_tz,
        &packed.d_tr,
        &d_ti,
        groups.len(),
    )
}

pub(crate) enum GpuComplexHam {
    Empty,
    Groups {
        packed: Box<PackedTermGroups>,
        d_ti: GpuBuffer<f64>,
        num_groups: usize,
    },
    Tiled {
        packed: Box<ak::PackedTiledComplexOp>,
    },
}

impl GpuComplexHam {
    pub(crate) fn build(
        ctx: &Arc<GpuContext>,
        dim: usize,
        masked: &[(f64, usize, usize, u32)],
    ) -> Result<Self> {
        if masked.is_empty() {
            return Ok(Self::Empty);
        }
        if dim >= ak::MIN_GPU_TILED_DIM && masked.len() >= ak::MIN_GPU_TILED_TERMS {
            let raw_terms: Vec<(u64, u64, f64, f64)> = masked
                .iter()
                .map(|&(coeff, xmask, zmask, num_y)| {
                    let factor = crate::observable::i_pow(num_y) * coeff;
                    (xmask as u64, zmask as u64, factor.re, factor.im)
                })
                .collect();
            return Ok(
                match ak::PackedTiledComplexOp::upload(ctx, dim, &raw_terms)? {
                    Some(packed) => Self::Tiled {
                        packed: Box::new(packed),
                    },
                    None => Self::Empty,
                },
            );
        }
        let groups = group_terms_by_xmask(masked);
        if groups.is_empty() {
            return Ok(Self::Empty);
        }
        let mut term_im = Vec::new();
        let packed = upload_term_groups(ctx, &groups, |factor| {
            term_im.push(factor.im);
            factor.re
        })?;
        let d_ti = GpuBuffer::from_host(ctx.device(), &term_im)?;
        Ok(Self::Groups {
            packed: Box::new(packed),
            d_ti,
            num_groups: groups.len(),
        })
    }

    pub(crate) fn apply(
        &mut self,
        ctx: &Arc<GpuContext>,
        phi: &StatevectorBackend,
        lambda: &mut StatevectorBackend,
        dim: usize,
    ) -> Result<f64> {
        match self {
            Self::Empty => {
                lambda
                    .gpu_buffer_mut()
                    .expect("lambda lives on GPU")
                    .zero(ctx.device())?;
                Ok(0.0)
            }
            Self::Tiled { packed } => {
                let phi_buf = phi.gpu_buffer().expect("phi lives on GPU");
                let lam_buf = lambda.gpu_buffer_mut().expect("lambda lives on GPU");
                let (_, val, _) = packed.launch(ctx, phi_buf, Some(lam_buf), dim)?;
                Ok(val)
            }
            Self::Groups {
                packed,
                d_ti,
                num_groups,
            } => {
                let phi_buf = phi.gpu_buffer().expect("phi lives on GPU");
                let lam_buf = lambda.gpu_buffer_mut().expect("lambda lives on GPU");
                ak::launch_complex_build_lambda_and_value(
                    ctx,
                    phi_buf,
                    lam_buf,
                    dim,
                    &packed.d_gx,
                    &packed.d_go,
                    &packed.d_tz,
                    &packed.d_tr,
                    d_ti,
                    *num_groups,
                )
            }
        }
    }
}

fn build_real_lambda_gpu(
    ctx: &GpuContext,
    phi: &RealStatevectorBackend,
    lambda: &mut RealStatevectorBackend,
    dim: usize,
    masked: &[(f64, usize, usize, u32)],
) -> Result<f64> {
    if masked.is_empty() {
        lambda
            .gpu_buffer_mut()
            .expect("lambda lives on GPU")
            .zero(ctx.device())?;
        return Ok(0.0);
    }
    if dim >= ak::MIN_GPU_REAL_TILED_DIM && masked.len() >= ak::MIN_GPU_TILED_TERMS {
        let raw_terms: Vec<(u64, u64, f64)> = masked
            .iter()
            .filter_map(|&(coeff, xmask, zmask, num_y)| {
                if coeff == 0.0 {
                    return None;
                }
                debug_assert!(num_y.is_multiple_of(2));
                let sign = if (num_y & 3) == 2 { -1.0 } else { 1.0 };
                Some((xmask as u64, zmask as u64, coeff * sign))
            })
            .collect();
        let phi_buf = phi.gpu_buffer().expect("phi lives on GPU");
        let lam_buf = lambda.gpu_buffer_mut().expect("lambda lives on GPU");
        let (_, val, _) =
            ak::launch_real_tiled_operator(ctx, phi_buf, Some(lam_buf), dim, &raw_terms)?;
        return Ok(val);
    }
    let groups = group_real_terms_by_xmask(masked);
    if groups.is_empty() {
        lambda
            .gpu_buffer_mut()
            .expect("lambda lives on GPU")
            .zero(ctx.device())?;
        return Ok(0.0);
    }
    let packed = upload_term_groups(ctx, &groups, |&factor| factor)?;
    let phi_buf = phi.gpu_buffer().expect("phi lives on GPU");
    let lam_buf = lambda.gpu_buffer_mut().expect("lambda lives on GPU");
    ak::launch_real_build_lambda_and_value(
        ctx,
        phi_buf,
        lam_buf,
        dim,
        &packed.d_gx,
        &packed.d_go,
        &packed.d_tz,
        &packed.d_tr,
        groups.len(),
    )
}

pub(crate) enum GpuRealHam {
    Empty,
    Groups {
        packed: Box<PackedTermGroups>,
        num_groups: usize,
    },
    Tiled {
        raw_terms: Vec<(u64, u64, f64)>,
    },
}

impl GpuRealHam {
    pub(crate) fn build(
        ctx: &Arc<GpuContext>,
        dim: usize,
        masked: &[(f64, usize, usize, u32)],
    ) -> Result<Self> {
        if masked.is_empty() {
            return Ok(Self::Empty);
        }
        if dim >= ak::MIN_GPU_REAL_TILED_DIM && masked.len() >= ak::MIN_GPU_TILED_TERMS {
            let raw_terms: Vec<(u64, u64, f64)> = masked
                .iter()
                .filter_map(|&(coeff, xmask, zmask, num_y)| {
                    if coeff == 0.0 {
                        return None;
                    }
                    debug_assert!(num_y.is_multiple_of(2));
                    let sign = if (num_y & 3) == 2 { -1.0 } else { 1.0 };
                    Some((xmask as u64, zmask as u64, coeff * sign))
                })
                .collect();
            return Ok(if raw_terms.is_empty() {
                Self::Empty
            } else {
                Self::Tiled { raw_terms }
            });
        }
        let groups = group_real_terms_by_xmask(masked);
        if groups.is_empty() {
            return Ok(Self::Empty);
        }
        let packed = upload_term_groups(ctx, &groups, |&factor| factor)?;
        Ok(Self::Groups {
            packed: Box::new(packed),
            num_groups: groups.len(),
        })
    }

    pub(crate) fn apply(
        &self,
        ctx: &Arc<GpuContext>,
        phi: &RealStatevectorBackend,
        lambda: &mut RealStatevectorBackend,
        dim: usize,
    ) -> Result<f64> {
        match self {
            Self::Empty => {
                lambda
                    .gpu_buffer_mut()
                    .expect("lambda lives on GPU")
                    .zero(ctx.device())?;
                Ok(0.0)
            }
            Self::Tiled { raw_terms } => {
                let phi_buf = phi.gpu_buffer().expect("phi lives on GPU");
                let lam_buf = lambda.gpu_buffer_mut().expect("lambda lives on GPU");
                let (_, val, _) =
                    ak::launch_real_tiled_operator(ctx, phi_buf, Some(lam_buf), dim, raw_terms)?;
                Ok(val)
            }
            Self::Groups { packed, num_groups } => {
                let phi_buf = phi.gpu_buffer().expect("phi lives on GPU");
                let lam_buf = lambda.gpu_buffer_mut().expect("lambda lives on GPU");
                ak::launch_real_build_lambda_and_value(
                    ctx,
                    phi_buf,
                    lam_buf,
                    dim,
                    &packed.d_gx,
                    &packed.d_go,
                    &packed.d_tz,
                    &packed.d_tr,
                    *num_groups,
                )
            }
        }
    }
}

pub(crate) enum RealTileStep {
    Tile {
        ops: Box<ak::RealAdjTileOps>,
        tile_q: usize,
        op_indices: Vec<u32>,
        /// `(sweep_idx, coef_index)` for each non-`grad_only` `RyGrad` whose `(cos, sin)`
        /// coefficients are updated when parameter bindings change.
        angle_patches: Vec<(usize, usize)>,
    },
    Global {
        sweep_idx: usize,
        trainable: bool,
    },
}

#[derive(Clone, Copy)]
enum TileableRealOp {
    Id,
    Mat1([f64; 4]),
    RyGrad { theta: f64 },
    Cx,
    Cz,
    Swap,
    Dense2q([f64; 16]),
}

fn classify_real_tile_op(gate: &Gate, trainable: bool) -> Option<TileableRealOp> {
    if trainable {
        return match *gate {
            Gate::Ry(theta) => Some(TileableRealOp::RyGrad { theta }),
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
            | Gate::Rz(_)
            | Gate::P(_)
            | Gate::Rzz(_)
            | Gate::Cx
            | Gate::Cz
            | Gate::Swap
            | Gate::Cu(_)
            | Gate::Mcu(_)
            | Gate::Fused(_)
            | Gate::Fused2q(_)
            | Gate::BatchPhase(_)
            | Gate::BatchRzz(_)
            | Gate::DiagonalBatch(_)
            | Gate::MultiFused(_)
            | Gate::Multi2q(_)
            | Gate::QftBlock { .. }
            | Gate::PauliRot(_)
            | Gate::MultiPauliRot(_)
            | Gate::Unitary(_) => None,
        };
    }
    match gate {
        Gate::Id => Some(TileableRealOp::Id),
        Gate::H => Some(TileableRealOp::Mat1([
            FRAC_1_SQRT_2,
            FRAC_1_SQRT_2,
            FRAC_1_SQRT_2,
            -FRAC_1_SQRT_2,
        ])),
        Gate::X => Some(TileableRealOp::Mat1([0.0, 1.0, 1.0, 0.0])),
        Gate::Z => Some(TileableRealOp::Mat1([1.0, 0.0, 0.0, -1.0])),
        Gate::Ry(theta) => {
            let (s, c) = (-theta * 0.5).sin_cos();
            Some(TileableRealOp::Mat1([c, -s, s, c]))
        }
        Gate::Cx => Some(TileableRealOp::Cx),
        Gate::Cz => Some(TileableRealOp::Cz),
        Gate::Swap => Some(TileableRealOp::Swap),
        Gate::Fused(m) => {
            let rm = mat2_to_real(m)?;
            // Inverse of real orthogonal 2x2 is its transpose.
            Some(TileableRealOp::Mat1([
                rm[0][0], rm[1][0], rm[0][1], rm[1][1],
            ]))
        }
        Gate::Fused2q(m) => {
            let rm = mat4_to_real(m)?;
            let mut inv = [0.0f64; 16];
            for r in 0..4 {
                for c in 0..4 {
                    inv[r * 4 + c] = rm[c][r];
                }
            }
            Some(TileableRealOp::Dense2q(inv))
        }
        Gate::Cu(m) => {
            let rm = mat2_to_real(m)?;
            // Inverse of real controlled U (control=q0, target=q1) is diag(I, rm^T).
            let mut inv = [0.0f64; 16];
            inv[0] = 1.0;
            inv[5] = 1.0;
            inv[10] = rm[0][0];
            inv[11] = rm[1][0];
            inv[14] = rm[0][1];
            inv[15] = rm[1][1];
            Some(TileableRealOp::Dense2q(inv))
        }
        Gate::Y
        | Gate::S
        | Gate::Sdg
        | Gate::T
        | Gate::Tdg
        | Gate::SX
        | Gate::SXdg
        | Gate::Rx(_)
        | Gate::Rz(_)
        | Gate::P(_)
        | Gate::Rzz(_)
        | Gate::Mcu(_)
        | Gate::BatchPhase(_)
        | Gate::BatchRzz(_)
        | Gate::DiagonalBatch(_)
        | Gate::MultiFused(_)
        | Gate::Multi2q(_)
        | Gate::QftBlock { .. }
        | Gate::PauliRot(_)
        | Gate::MultiPauliRot(_)
        | Gate::Unitary(_) => None,
    }
}

fn op_coef_count(op: TileableRealOp) -> usize {
    match op {
        TileableRealOp::Id | TileableRealOp::Cx | TileableRealOp::Cz | TileableRealOp::Swap => 0,
        TileableRealOp::RyGrad { .. } => 2,
        TileableRealOp::Mat1(_) => 4,
        TileableRealOp::Dense2q(_) => 16,
    }
}

/// Partition the reverse sweep into 11-qubit co-tiles (respecting qubit-chain DAG
/// dependencies) with global fallback steps for wide or multi-controlled real gates.
pub(crate) fn plan_real_reverse_tiles(
    circuit: &Circuit,
    sweep: &[usize],
    trainable: &[bool],
    num_qubits: usize,
) -> Vec<RealTileStep> {
    let len = sweep.len();
    let tile_q = num_qubits.min(ak::RADJ_TILE_Q);

    let mut targets_of: Vec<&[usize]> = Vec::with_capacity(len);
    let mut tile_ops: Vec<Option<TileableRealOp>> = Vec::with_capacity(len);
    let mut queues: Vec<VecDeque<usize>> = vec![VecDeque::new(); num_qubits];

    for (s, &inst_idx) in sweep.iter().enumerate() {
        let Instruction::Gate { gate, targets } = &circuit.instructions[inst_idx] else {
            unreachable!("the light cone keeps gate instructions only")
        };
        targets_of.push(targets.as_slice());
        tile_ops.push(classify_real_tile_op(gate, trainable[s]));
    }
    // Reverse order: highest index sits at the front of each qubit's queue.
    for s in (0..len).rev() {
        for &q in targets_of[s] {
            queues[q].push_back(s);
        }
    }

    let mut scheduled = vec![false; len];
    let mut remaining = len;
    let mut remaining_trainable = trainable.iter().filter(|&&t| t).count();
    let mut steps = Vec::new();

    let is_ready = |s: usize, queues: &[VecDeque<usize>], targets_of: &[&[usize]]| -> bool {
        targets_of[s].iter().all(|&q| queues[q].front() == Some(&s))
    };

    let mut ready_candidates: Vec<usize> = Vec::new();
    let refresh_ready = |queues: &[VecDeque<usize>], scheduled: &[bool], out: &mut Vec<usize>| {
        out.clear();
        for q_deque in queues {
            if let Some(&s) = q_deque.front()
                && !scheduled[s]
                && is_ready(s, queues, &targets_of)
                && !out.contains(&s)
            {
                out.push(s);
            }
        }
        out.sort_unstable_by(|a, b| b.cmp(a));
    };

    while remaining > 0 {
        if remaining_trainable == 0 {
            break;
        }
        refresh_ready(&queues, &scheduled, &mut ready_candidates);

        // Drain any ready Id gates immediately.
        let mut drained_id = false;
        for &s in &ready_candidates {
            if matches!(tile_ops[s], Some(TileableRealOp::Id)) {
                scheduled[s] = true;
                remaining -= 1;
                for &q in targets_of[s] {
                    queues[q].pop_front();
                }
                drained_id = true;
            }
        }
        if drained_id {
            continue;
        }

        // Find highest-index ready tileable op; if none, execute one ready global op.
        let Some(&seed_op) = ready_candidates.iter().find(|&&s| tile_ops[s].is_some()) else {
            let s = ready_candidates[0];
            scheduled[s] = true;
            remaining -= 1;
            if trainable[s] {
                remaining_trainable -= 1;
            }
            for &q in targets_of[s] {
                queues[q].pop_front();
            }
            steps.push(RealTileStep::Global {
                sweep_idx: s,
                trainable: trainable[s],
            });
            continue;
        };

        let mut tile_mask = 0u64;
        for &q in targets_of[seed_op] {
            tile_mask |= 1u64 << q;
        }

        let mut packed_s: Vec<(usize, TileableRealOp, bool)> = Vec::new();
        let mut coef_used = 0usize;
        let mut grad_used = 0usize;

        loop {
            if remaining_trainable == 0 || packed_s.len() >= ak::RADJ_MAX_OPS {
                break;
            }
            refresh_ready(&queues, &scheduled, &mut ready_candidates);

            // Pick best ready tileable op: prioritize 0 added qubits, then fewest added qubits.
            let mut best: Option<(usize, u32)> = None;
            for &s in &ready_candidates {
                let Some(top) = tile_ops[s] else { continue };
                if matches!(top, TileableRealOp::Id) {
                    best = Some((s, 0));
                    break;
                }
                let need_coefs = op_coef_count(top);
                if coef_used + need_coefs > ak::RADJ_MAX_COEFS {
                    continue;
                }
                if matches!(top, TileableRealOp::RyGrad { .. }) && grad_used >= RADJ_MAX_TILE_GRADS
                {
                    continue;
                }
                let mut op_mask = 0u64;
                for &q in targets_of[s] {
                    op_mask |= 1u64 << q;
                }
                let added = (op_mask & !tile_mask).count_ones();
                if tile_mask.count_ones() + added > tile_q as u32 {
                    continue;
                }
                if best.is_none_or(|(_, best_added)| added < best_added) {
                    best = Some((s, added));
                    if added == 0 {
                        break;
                    }
                }
            }

            let Some((chosen, _)) = best else {
                break;
            };
            let top = tile_ops[chosen].expect("chosen op is tileable");
            scheduled[chosen] = true;
            remaining -= 1;
            for &q in targets_of[chosen] {
                queues[q].pop_front();
                tile_mask |= 1u64 << q;
            }
            if matches!(top, TileableRealOp::Id) {
                continue;
            }
            let grad_only = if matches!(top, TileableRealOp::RyGrad { .. }) {
                remaining_trainable -= 1;
                grad_used += 1;
                remaining_trainable == 0
            } else {
                false
            };
            coef_used += if grad_only { 0 } else { op_coef_count(top) };
            packed_s.push((chosen, top, grad_only));
        }

        // Pad tile_mask to `tile_q` qubits with lowest unused qubits for memory coalescing.
        for q in 0..num_qubits {
            if (tile_mask.count_ones() as usize) >= tile_q {
                break;
            }
            tile_mask |= 1u64 << q;
        }

        let mut ops = Box::new(ak::RealAdjTileOps::default());
        let mut q_to_local = [0u8; 64];
        let mut local_idx = 0usize;
        for (q, slot) in q_to_local.iter_mut().enumerate().take(num_qubits) {
            if ((tile_mask >> q) & 1) != 0 {
                ops.q[local_idx] = q as u8;
                *slot = local_idx as u8;
                local_idx += 1;
            }
        }
        debug_assert_eq!(local_idx, tile_q);
        ops.low_contig = i32::from((0..tile_q).all(|b| ops.q[b] as usize == b));

        let mut op_indices: Vec<u32> = Vec::with_capacity(grad_used);
        let mut angle_patches: Vec<(usize, usize)> = Vec::with_capacity(grad_used);
        let mut ci = 0usize;
        let mut oi = 0usize;
        for (s, top, grad_only) in packed_s {
            let tgts = targets_of[s];
            match top {
                TileableRealOp::Id => {}
                TileableRealOp::Mat1(m) => {
                    let tq = u32::from(q_to_local[tgts[0]]);
                    ops.c[ci..ci + 4].copy_from_slice(&m);
                    ops.op[oi] = ak::RADJ_MAT1 | (tq << 4) | ((ci as u32) << 16);
                    ci += 4;
                    oi += 1;
                }
                TileableRealOp::RyGrad { theta } => {
                    let tq = u32::from(q_to_local[tgts[0]]);
                    let g_slot = op_indices.len() as u32;
                    op_indices.push(s as u32);
                    if grad_only {
                        ops.op[oi] = ak::RADJ_RY_GRAD_ONLY | (tq << 4) | (g_slot << 8);
                    } else {
                        let (sn, cs) = (-theta * 0.5).sin_cos();
                        ops.c[ci] = cs;
                        ops.c[ci + 1] = sn;
                        ops.op[oi] =
                            ak::RADJ_RY_GRAD | (tq << 4) | (g_slot << 8) | ((ci as u32) << 16);
                        angle_patches.push((s, ci));
                        ci += 2;
                    }
                    oi += 1;
                }
                TileableRealOp::Cx => {
                    let c = u32::from(q_to_local[tgts[0]]);
                    let t = u32::from(q_to_local[tgts[1]]);
                    ops.op[oi] = ak::RADJ_CX | (c << 4) | (t << 8);
                    oi += 1;
                }
                TileableRealOp::Cz => {
                    let q0 = u32::from(q_to_local[tgts[0]]);
                    let q1 = u32::from(q_to_local[tgts[1]]);
                    ops.op[oi] = ak::RADJ_CZ | (q0 << 4) | (q1 << 8);
                    oi += 1;
                }
                TileableRealOp::Swap => {
                    let q0 = u32::from(q_to_local[tgts[0]]);
                    let q1 = u32::from(q_to_local[tgts[1]]);
                    ops.op[oi] = ak::RADJ_SWAP | (q0 << 4) | (q1 << 8);
                    oi += 1;
                }
                TileableRealOp::Dense2q(m) => {
                    let q0 = u32::from(q_to_local[tgts[0]]);
                    let q1 = u32::from(q_to_local[tgts[1]]);
                    ops.c[ci..ci + 16].copy_from_slice(&m);
                    ops.op[oi] = ak::RADJ_DENSE2Q | (q0 << 4) | (q1 << 8) | ((ci as u32) << 16);
                    ci += 16;
                    oi += 1;
                }
            }
        }
        ops.num_ops = oi as i32;
        if oi > 0 {
            steps.push(RealTileStep::Tile {
                ops,
                tile_q,
                op_indices,
                angle_patches,
            });
        }
    }

    steps
}

#[allow(clippy::too_many_arguments)]
fn expectation_gradient_real_gpu(
    ctx: &Arc<GpuContext>,
    circuit: &Circuit,
    masked: &[(f64, usize, usize, u32)],
    in_cone: &[bool],
    kept: &[usize],
    params: &Parameters,
    seed: u64,
    limits: &ResolvedLimits,
    initial_state: Option<&[Complex64]>,
) -> Result<ExpectationGradient> {
    let n = circuit.num_qubits;
    let dim = 1usize << n;

    let mut phi = RealStatevectorBackend::with_limits(seed, limits).with_gpu(ctx.clone());
    run_forward_pass_real_from(&mut phi, circuit, kept, initial_state)?;

    let mut lambda = RealStatevectorBackend::with_limits(seed, limits).with_gpu(ctx.clone());
    lambda.init_gpu_zeros(n, circuit.num_classical_bits)?;

    let value = build_real_lambda_gpu(ctx, &phi, &mut lambda, dim, masked)?;

    let mut gradient = vec![0.0; params.num_slots()];
    let Some(setup) = SweepSetup::build(params, in_cone, kept) else {
        return Ok(ExpectationGradient { value, gradient });
    };

    run_real_gpu_backward(ctx, circuit, &setup, &mut phi, &mut lambda, &mut gradient)?;

    Ok(ExpectationGradient { value, gradient })
}

pub(crate) fn pack_real_tile_op_indices(steps: &[RealTileStep]) -> (Vec<u32>, Vec<usize>) {
    let mut flat = Vec::new();
    let mut offsets = Vec::with_capacity(steps.len());
    for step in steps {
        match step {
            RealTileStep::Tile { op_indices, .. } => {
                offsets.push(flat.len());
                flat.extend_from_slice(op_indices);
            }
            RealTileStep::Global { .. } => offsets.push(0),
        }
    }
    (flat, offsets)
}

fn run_real_gpu_backward(
    ctx: &Arc<GpuContext>,
    circuit: &Circuit,
    setup: &SweepSetup<'_>,
    phi: &mut RealStatevectorBackend,
    lambda: &mut RealStatevectorBackend,
    gradient: &mut [f64],
) -> Result<()> {
    let n = circuit.num_qubits;
    let dim = 1usize << n;
    let steps = plan_real_reverse_tiles(circuit, setup.sweep, &setup.trainable, n);
    let (flat_op_indices, op_indices_offsets) = pack_real_tile_op_indices(&steps);
    let any_tile_grads = !flat_op_indices.is_empty();

    let dev = ctx.device();
    let max_warps = ak::RADJ_MAX_PERSISTENT_BLOCKS * 8;
    let partials_len = if any_tile_grads {
        max_warps * RADJ_MAX_TILE_GRADS
    } else {
        1
    };
    let mut d_grad_partials = GpuBuffer::<f64>::alloc_zeros(dev, partials_len)?;
    let mut d_grad_out = GpuBuffer::<f64>::alloc_zeros(dev, setup.sweep.len().max(1))?;
    let d_op_indices = if flat_op_indices.is_empty() {
        GpuBuffer::<u32>::alloc_zeros(dev, 1)?
    } else {
        GpuBuffer::<u32>::from_host(dev, &flat_op_indices)?
    };
    let mut host_global_im: Vec<(usize, f64)> = Vec::new();

    for (step, &op_indices_offset) in steps.iter().zip(&op_indices_offsets) {
        match step {
            RealTileStep::Tile {
                ops,
                tile_q,
                op_indices,
                ..
            } => {
                let phi_buf = phi.gpu_buffer_mut().expect("phi lives on GPU");
                let lam_buf = lambda.gpu_buffer_mut().expect("lambda lives on GPU");
                ak::launch_real_adjoint_reverse_tile(
                    ctx,
                    phi_buf,
                    lam_buf,
                    n,
                    *tile_q,
                    op_indices.len(),
                    ops,
                    &mut d_grad_partials,
                    &d_op_indices,
                    op_indices_offset,
                    &mut d_grad_out,
                )?;
            }
            RealTileStep::Global {
                sweep_idx,
                trainable: is_tr,
            } => {
                let s = *sweep_idx;
                let inst = &circuit.instructions[setup.sweep[s]];
                if *is_tr {
                    let Instruction::Gate { gate, targets } = inst else {
                        unreachable!("the light cone keeps gate instructions only")
                    };
                    let f = Footprint::of(gate, targets);
                    let lam_buf = lambda.gpu_buffer().expect("lambda lives on GPU");
                    let phi_buf = phi.gpu_buffer().expect("phi lives on GPU");
                    let vals = ak::launch_real_pauli_sandwiches_im(
                        ctx,
                        lam_buf,
                        phi_buf,
                        dim,
                        &[(f.xmask, f.zmask, f.num_y)],
                    )?;
                    host_global_im.push((s, vals[0]));
                }
                let inv = inverse_instruction(inst);
                let inv_slice = [inv];
                phi.apply_instructions(&inv_slice)?;
                lambda.apply_instructions(&inv_slice)?;
            }
        }
    }

    if any_tile_grads {
        let mut raw_im = vec![0.0f64; setup.sweep.len()];
        d_grad_out.copy_prefix_to_host(dev, &mut raw_im)?;
        for (s, &im_val) in raw_im.iter().enumerate() {
            if setup.trainable[s] {
                setup.accumulate(s, im_val, gradient);
            }
        }
    }
    for (s, im_val) in host_global_im {
        setup.accumulate(s, im_val, gradient);
    }

    Ok(())
}

struct TaperedMultiAdjoint {
    circuit: Circuit,
    observables: Vec<PauliObservable>,
    params: Parameters,
}

fn try_taper_adjoint_observables(
    circuit: &Circuit,
    observables: &[PauliObservable],
    params: &Parameters,
    limits: &ResolvedLimits,
) -> Option<TaperedMultiAdjoint> {
    let (tapered, t_params) = crate::circuit::tapering::taper_circuit(
        circuit,
        Some(params),
        None,
        crate::circuit::tapering::TaperOptions::for_statevector(limits.statevector_qubits.value),
    )?;
    let t_params = t_params?;
    let t_obs = observables
        .iter()
        .map(|obs| tapered.taper_observable(obs))
        .collect();
    Some(TaperedMultiAdjoint {
        circuit: tapered.circuit,
        observables: t_obs,
        params: t_params,
    })
}

/// GPU multi-observable VJP: one forward pass and one backward sweep on device.
#[allow(clippy::too_many_arguments)]
pub(crate) fn expectation_vjp_with_gpu(
    ctx: &Arc<GpuContext>,
    soft: bool,
    circuit: &Circuit,
    observables: &[PauliObservable],
    cotangents: &[f64],
    params: &Parameters,
    seed: u64,
    limits: &ResolvedLimits,
    initial_state: Option<&[Complex64]>,
) -> Result<ExpectationVjp> {
    validate_adjoint_circuit(circuit, params, limits)?;
    validate_vjp_cotangents(observables.len(), cotangents)?;
    if let Some(amps) = initial_state {
        crate::backend::validate_initial_amplitudes(amps)?;
    }
    for obs in observables {
        validate_weighted_observable(obs.terms(), circuit.num_qubits)?;
    }
    if observables.is_empty() {
        return Ok(ExpectationVjp {
            values: Vec::new(),
            gradient: vec![0.0; params.num_slots()],
        });
    }

    let tapered_owned = if initial_state.is_none() {
        try_taper_adjoint_observables(circuit, observables, params, limits)
    } else {
        None
    };
    let (circuit, observables, params) = match &tapered_owned {
        Some(t) => (&t.circuit, t.observables.as_slice(), &t.params),
        None => (circuit, observables, params),
    };

    let n = circuit.num_qubits;
    if n < crate::gpu::min_qubits() {
        return expectation_vjp_within(
            circuit,
            observables,
            cotangents,
            params,
            seed,
            limits,
            initial_state,
        );
    }

    let real_budget = initial_state_is_real(initial_state)
        && observables
            .iter()
            .all(|obs| adjoint_is_real_eligible(circuit, obs.terms()));
    let needed = adjoint_gpu_required_bytes(n, real_budget);
    if soft {
        let fits = match (needed, ctx.vram_available()) {
            (Some(req), Ok(free)) => req <= free,
            _ => false,
        };
        if !fits {
            return expectation_vjp_within(
                circuit,
                observables,
                cotangents,
                params,
                seed,
                limits,
                initial_state,
            );
        }
    } else {
        ctx.require_device_bytes(
            if real_budget {
                "real-statevector-gpu"
            } else {
                "statevector-gpu"
            },
            format!("the {n}-qubit adjoint state pair on the device"),
            needed,
        )?;
    }

    let reduced = reduce_multi_observables(circuit, observables)?;
    let real = multi_observables_are_real(circuit, &reduced, initial_state);
    let vjp_masked = build_vjp_masked(&reduced.per_obs_masks, cotangents);

    let dim = 1usize << n;
    if real {
        let mut phi = RealStatevectorBackend::with_limits(seed, limits).with_gpu(ctx.clone());
        run_forward_pass_real_from(&mut phi, circuit, &reduced.union_kept, initial_state)?;
        let mut flat_terms: Vec<Vec<PauliTerm>> = Vec::new();
        for obs in observables {
            for (_, terms) in obs.terms() {
                flat_terms.push(terms.clone());
            }
        }
        let exps = if flat_terms.is_empty() {
            Vec::new()
        } else {
            phi.pauli_expectations(&flat_terms)?
        };
        let mut values = Vec::with_capacity(observables.len());
        let mut cursor = 0usize;
        for obs in observables {
            let mut sum = 0.0;
            for &(coeff, _) in obs.terms() {
                sum += coeff * exps[cursor];
                cursor += 1;
            }
            values.push(sum);
        }
        let mut gradient = vec![0.0; params.num_slots()];
        if vjp_masked.is_empty() {
            return Ok(ExpectationVjp { values, gradient });
        }
        let Some(setup) = SweepSetup::build(params, &reduced.union_in_cone, &reduced.union_kept)
        else {
            return Ok(ExpectationVjp { values, gradient });
        };
        let mut lambda = RealStatevectorBackend::with_limits(seed, limits).with_gpu(ctx.clone());
        lambda.init_gpu_zeros(n, circuit.num_classical_bits)?;
        let _ = build_real_lambda_gpu(ctx, &phi, &mut lambda, dim, &vjp_masked)?;
        run_real_gpu_backward(ctx, circuit, &setup, &mut phi, &mut lambda, &mut gradient)?;
        return Ok(ExpectationVjp { values, gradient });
    }

    let mut phi = StatevectorBackend::with_limits(seed, limits).with_gpu(ctx.clone());
    run_forward_pass_from(&mut phi, circuit, &reduced.union_kept, None, initial_state)?;
    let mut flat_masks: Vec<(usize, usize, u32)> = Vec::new();
    for masks in &reduced.per_obs_masks {
        for &(_, x, z, y) in masks {
            flat_masks.push((x, z, y));
        }
    }
    let exps = if flat_masks.is_empty() {
        Vec::new()
    } else {
        phi.pauli_expectations_on_device(&flat_masks)
            .expect("phi lives on GPU")?
    };
    let mut values = Vec::with_capacity(observables.len());
    let mut cursor = 0usize;
    for masks in &reduced.per_obs_masks {
        let mut sum = 0.0;
        for &(coeff, _, _, _) in masks {
            sum += coeff * exps[cursor];
            cursor += 1;
        }
        values.push(sum);
    }
    let mut gradient = vec![0.0; params.num_slots()];
    if vjp_masked.is_empty() {
        return Ok(ExpectationVjp { values, gradient });
    }
    let Some(setup) = SweepSetup::build(params, &reduced.union_in_cone, &reduced.union_kept) else {
        return Ok(ExpectationVjp { values, gradient });
    };
    let mut lambda = StatevectorBackend::with_limits(seed, limits).with_gpu(ctx.clone());
    lambda.init_gpu_zeros(n, circuit.num_classical_bits)?;
    let _ = build_complex_lambda_gpu(ctx, &phi, &mut lambda, dim, &vjp_masked)?;
    run_complex_gpu_backward(ctx, circuit, &setup, &mut phi, &mut lambda, &mut gradient)?;
    Ok(ExpectationVjp { values, gradient })
}

/// GPU multi-observable Jacobian: one shared forward pass on device plus one backward sweep
/// per observable reusing device buffers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn expectation_jacobian_with_gpu(
    ctx: &Arc<GpuContext>,
    soft: bool,
    circuit: &Circuit,
    observables: &[PauliObservable],
    params: &Parameters,
    seed: u64,
    limits: &ResolvedLimits,
    initial_state: Option<&[Complex64]>,
) -> Result<ExpectationJacobian> {
    validate_adjoint_circuit(circuit, params, limits)?;
    if let Some(amps) = initial_state {
        crate::backend::validate_initial_amplitudes(amps)?;
    }
    for obs in observables {
        validate_weighted_observable(obs.terms(), circuit.num_qubits)?;
    }
    if observables.is_empty() {
        return Ok(ExpectationJacobian {
            values: Vec::new(),
            jacobian: Vec::new(),
        });
    }

    let tapered_owned = if initial_state.is_none() {
        try_taper_adjoint_observables(circuit, observables, params, limits)
    } else {
        None
    };
    let (circuit, observables, params) = match &tapered_owned {
        Some(t) => (&t.circuit, t.observables.as_slice(), &t.params),
        None => (circuit, observables, params),
    };

    let n = circuit.num_qubits;
    if n < crate::gpu::min_qubits() {
        return expectation_jacobian_within(
            circuit,
            observables,
            params,
            seed,
            limits,
            initial_state,
        );
    }

    let m = observables.len();
    let real_budget = initial_state_is_real(initial_state)
        && observables
            .iter()
            .all(|obs| adjoint_is_real_eligible(circuit, obs.terms()));
    // Jacobian with m > 1 needs a third state buffer on device to hold the saved forward state.
    let needed = adjoint_gpu_states_required_bytes(n, if m > 1 { 3 } else { 2 }, real_budget);

    if soft {
        let fits = match (needed, ctx.vram_available()) {
            (Some(req), Ok(free)) => req <= free,
            _ => false,
        };
        if !fits {
            return expectation_jacobian_within(
                circuit,
                observables,
                params,
                seed,
                limits,
                initial_state,
            );
        }
    } else {
        ctx.require_device_bytes(
            if real_budget {
                "real-statevector-gpu"
            } else {
                "statevector-gpu"
            },
            format!("the {n}-qubit adjoint Jacobian buffers on the device"),
            needed,
        )?;
    }

    let reduced = reduce_multi_observables(circuit, observables)?;
    let real = multi_observables_are_real(circuit, &reduced, initial_state);

    let dim = 1usize << n;
    let cbits = circuit.num_classical_bits;
    let mut values = Vec::with_capacity(m);
    let mut jacobian = Vec::with_capacity(m);

    if real {
        let mut phi = RealStatevectorBackend::with_limits(seed, limits).with_gpu(ctx.clone());
        run_forward_pass_real_from(&mut phi, circuit, &reduced.union_kept, initial_state)?;
        let saved = if m > 1 {
            let mut copy = GpuBuffer::<f64>::alloc_zeros(ctx.device(), dim)?;
            let phi_buf = phi.gpu_buffer().expect("phi lives on GPU");
            copy.copy_from_device(ctx.device(), phi_buf)?;
            Some(copy)
        } else {
            None
        };
        let mut lambda = RealStatevectorBackend::with_limits(seed, limits).with_gpu(ctx.clone());
        lambda.init_gpu_zeros(n, cbits)?;
        for (k, (masks, in_cone)) in reduced
            .per_obs_masks
            .iter()
            .zip(&reduced.per_obs_cones)
            .enumerate()
        {
            let mut grad = vec![0.0; params.num_slots()];
            if masks.iter().all(|&(c, ..)| c == 0.0) {
                values.push(0.0);
                jacobian.push(grad);
                continue;
            }
            if k > 0
                && let Some(ref base) = saved
            {
                let phi_buf = phi.gpu_buffer_mut().expect("phi lives on GPU");
                phi_buf.copy_from_device(ctx.device(), base)?;
            }
            let val = build_real_lambda_gpu(ctx, &phi, &mut lambda, dim, masks)?;
            values.push(val);
            if let Some(setup) = SweepSetup::build(params, in_cone, &reduced.union_kept) {
                run_real_gpu_backward(ctx, circuit, &setup, &mut phi, &mut lambda, &mut grad)?;
            }
            jacobian.push(grad);
        }
        return Ok(ExpectationJacobian { values, jacobian });
    }

    let mut phi = StatevectorBackend::with_limits(seed, limits).with_gpu(ctx.clone());
    run_forward_pass_from(&mut phi, circuit, &reduced.union_kept, None, initial_state)?;
    let saved = if m > 1 {
        let mut copy = GpuBuffer::<f64>::alloc_zeros(ctx.device(), dim * 2)?;
        let phi_buf = phi.gpu_buffer().expect("phi lives on GPU");
        copy.copy_from_device(ctx.device(), phi_buf)?;
        Some(copy)
    } else {
        None
    };
    let mut lambda = StatevectorBackend::with_limits(seed, limits).with_gpu(ctx.clone());
    lambda.init_gpu_zeros(n, cbits)?;
    for (k, (masks, in_cone)) in reduced
        .per_obs_masks
        .iter()
        .zip(&reduced.per_obs_cones)
        .enumerate()
    {
        let mut grad = vec![0.0; params.num_slots()];
        if masks.iter().all(|&(c, ..)| c == 0.0) {
            values.push(0.0);
            jacobian.push(grad);
            continue;
        }
        if k > 0
            && let Some(ref base) = saved
        {
            let phi_buf = phi.gpu_buffer_mut().expect("phi lives on GPU");
            phi_buf.copy_from_device(ctx.device(), base)?;
        }
        let val = build_complex_lambda_gpu(ctx, &phi, &mut lambda, dim, masks)?;
        values.push(val);
        if let Some(setup) = SweepSetup::build(params, in_cone, &reduced.union_kept) {
            run_complex_gpu_backward(ctx, circuit, &setup, &mut phi, &mut lambda, &mut grad)?;
        }
        jacobian.push(grad);
    }
    Ok(ExpectationJacobian { values, jacobian })
}
