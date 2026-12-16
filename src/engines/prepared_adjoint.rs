//! Reusable reverse-mode adjoint gradient handle for a parameterized circuit and
//! Hamiltonian.

use std::borrow::Cow;
#[cfg(feature = "gpu")]
use std::sync::Arc;

use num_complex::Complex64;

use crate::backend::pauli_eval::{pauli_sandwiches_from_masks, pauli_sandwiches_real_im};
use crate::backend::real_statevector::RealStatevectorBackend;
use crate::backend::statevector::StatevectorBackend;
use crate::backend::tiled_pauli::{MIN_TILED_TERMS, TILE_LEN, TiledComplexPlan, TiledRealPlan};
use crate::backend::{Backend, expand_for_backend, fuse_for_backend};
use crate::circuit::Circuit;
#[cfg(feature = "gpu")]
use crate::circuit::Instruction;
use crate::circuit::fusion::{FusionProfile, fuse_circuit_for_backend};
#[cfg(feature = "gpu")]
use crate::circuit::parameter::angle_of;
use crate::circuit::parameter::{
    ParamLink, Parameters, check_parameter_values, probe_binding_values,
};
use crate::circuit::replay::FusionPlan;
use crate::engines::adjoint_cotile::{
    ComplexCoTilePlan, RealCoTilePlan, should_cotile_complex, should_cotile_real,
};
#[cfg(feature = "gpu")]
use crate::engines::adjoint_gradient::Footprint;
use crate::engines::adjoint_gradient::{
    ExpectationGradient, SweepPlan, SweepSetup, TermGroup, adjoint_kept_and_masks_are_real,
    build_lambda_into_with, gather_lambda_chunk, gather_real_lambda_chunk,
    group_real_terms_by_xmask, group_terms_by_xmask, initial_state_is_real, inverse_instruction,
    kept_subcircuit, plan_sweep, reduce_adjoint_observable, try_taper_adjoint,
    validate_adjoint_circuit, with_adjoint_pool,
};
#[cfg(feature = "gpu")]
use crate::engines::adjoint_gradient_gpu::{
    PackedTermGroups, RADJ_MAX_TILE_GRADS, RealTileStep, adjoint_gpu_required_bytes,
    plan_real_reverse_tiles, upload_term_groups,
};
use crate::engines::subspace::{can_run_subspace_adjoint, try_subspace_adjoint_gradient};
use crate::engines::unified_pauli::PauliTerm;
use crate::error::{PrismError, Result};
#[cfg(feature = "gpu")]
use crate::gpu::kernels::adjoint as ak;
#[cfg(feature = "gpu")]
use crate::gpu::{GpuBuffer, GpuContext};
use crate::limits::{Limits, ResolvedLimits};
use crate::observable::{PauliObservable, validate_weighted_observable};
use crate::sim::BackendKind;

#[cfg(feature = "gpu")]
const GPU_PREFIX_HEADROOM_BYTES: usize = 64 * 1024 * 1024;

/// A parameterized circuit and Hamiltonian compiled once for repeated adjoint gradient
/// evaluations across parameter bindings.
///
/// Built through [`PreparedCircuit::prepare_adjoint`](crate::PreparedCircuit::prepare_adjoint),
/// it keeps the forward and adjoint state buffers (`phi` and `lambda`), any cached
/// non-trainable prefix state, forward and backward fusion plans, and compiled
/// Hamiltonian tables resident across calls.
pub struct PreparedAdjoint {
    num_slots: usize,
    /// Active simulation width used for parallel batch splitting decisions.
    #[cfg(feature = "parallel")]
    split_qubits: usize,
    #[cfg(feature = "parallel")]
    kind: BackendKind,
    inner: PreparedAdjointInner,
    #[cfg(feature = "parallel")]
    workers: Vec<PreparedAdjoint>,
}

enum PreparedAdjointInner {
    Subspace(Box<SubspaceAdjointState>),
    CpuComplex(Box<CpuComplexState>),
    CpuReal(Box<CpuRealState>),
    #[cfg(feature = "gpu")]
    GpuComplex(Box<GpuComplexState>),
    #[cfg(feature = "gpu")]
    GpuReal(Box<GpuRealState>),
}

/// A circuit segment (forward tail or backward inverse stretch) whose fused stream is
/// updated in place via `FusionPlan::replay` on each parameter binding.
#[derive(Clone)]
struct SegmentReplay {
    params: Parameters,
    bound: Circuit,
    skeleton: Circuit,
    fused: Circuit,
    plan: Option<FusionPlan>,
    fused_off_plan: bool,
    state_qubits: usize,
    profile: FusionProfile,
    batching: bool,
    needs_expand: bool,
}

impl SegmentReplay {
    fn capture(template: Circuit, params: Parameters, backend: &dyn Backend) -> Self {
        let expanded = expand_for_backend(backend, &template);
        let needs_expand = matches!(expanded, Cow::Owned(_));
        let state_qubits = backend.fusion_state_qubits(template.num_qubits);
        let profile = backend.fusion_profile(template.num_qubits);
        let batching = backend.uses_statevector_batching();
        let (skeleton, plan) = if needs_expand {
            (template.clone(), None)
        } else {
            FusionPlan::capture_with_params(&template, &params, state_qubits, profile, batching)
        };
        let fused = skeleton.clone();
        Self {
            params,
            bound: template,
            skeleton,
            fused,
            plan,
            fused_off_plan: false,
            state_qubits,
            profile,
            batching,
            needs_expand,
        }
    }

    fn replay_for<B: Backend>(&mut self, values: &[f64], backend: &B) -> &Circuit {
        self.params.write_angles(&mut self.bound, values);
        if self.needs_expand {
            let expanded = expand_for_backend(backend, &self.bound);
            self.fused = fuse_for_backend(backend, &expanded).into_owned();
            return &self.fused;
        }
        if let Some(plan) = &self.plan {
            if self.fused_off_plan {
                self.fused.clone_from(&self.skeleton);
                self.fused_off_plan = false;
            }
            if plan.replay(&self.bound, &mut self.fused) {
                return &self.fused;
            }
            self.fused_off_plan = true;
        }
        self.fused = fuse_circuit_for_backend(
            &self.bound,
            true,
            self.state_qubits,
            self.profile,
            self.batching,
        )
        .into_owned();
        &self.fused
    }
}

/// Owned version of `SweepSetup` that lives inside `PreparedAdjoint`.
#[derive(Clone)]
struct OwnedSweepSetup {
    links: Vec<ParamLink>,
    #[cfg(feature = "gpu")]
    sweep: Vec<usize>,
    first_link: Vec<usize>,
    #[cfg(feature = "gpu")]
    trainable: Vec<bool>,
}

impl OwnedSweepSetup {
    fn from_setup(setup: SweepSetup<'_>) -> Self {
        Self {
            links: setup.links,
            #[cfg(feature = "gpu")]
            sweep: setup.sweep.to_vec(),
            first_link: setup.first_link,
            #[cfg(feature = "gpu")]
            trainable: setup.trainable,
        }
    }

    #[inline]
    fn accumulate(&self, s: usize, im_val: f64, gradient: &mut [f64]) {
        for link in &self.links[self.first_link[s]..self.first_link[s + 1]] {
            gradient[link.slot] += link.scale * im_val;
        }
    }
}

#[derive(Clone)]
struct PreparedBackwardStep {
    eval_masks: Vec<(usize, usize, u32)>,
    eval_sites: Vec<usize>,
    invert: Option<SegmentReplay>,
}

/// Precomputed forward tail and backward sweep schedule shared by CPU complex, CPU real,
/// and GPU complex adjoint engines.
#[derive(Clone)]
struct PreparedSweep {
    num_qubits: usize,
    num_classical_bits: usize,
    setup: Option<OwnedSweepSetup>,
    forward_tail: Option<SegmentReplay>,
    backward_steps: Vec<PreparedBackwardStep>,
    /// Constant expectation value when no trainable gate lies in the observable's cone.
    constant_value: Option<f64>,
}

#[derive(Clone)]
struct SubspaceAdjointState {
    params: Parameters,
    bound: Circuit,
    hamiltonian: Vec<(f64, Vec<PauliTerm>)>,
    limits: ResolvedLimits,
}

#[derive(Clone)]
enum CpuComplexHam {
    Empty,
    Groups(Vec<TermGroup<Complex64>>),
    Tiled(TiledComplexPlan),
}

impl CpuComplexHam {
    fn build(dim: usize, masked: &[(f64, usize, usize, u32)]) -> Self {
        if masked.is_empty() {
            return Self::Empty;
        }
        if dim >= TILE_LEN && masked.len() >= MIN_TILED_TERMS {
            Self::Tiled(TiledComplexPlan::from_masked(masked))
        } else {
            Self::Groups(group_terms_by_xmask(masked))
        }
    }

    fn apply_into(&self, phi: &[Complex64], lambda: &mut [Complex64]) -> f64 {
        match self {
            Self::Empty => {
                lambda.fill(Complex64::new(0.0, 0.0));
                0.0
            }
            Self::Groups(groups) => {
                build_lambda_into_with(phi, groups, lambda, gather_lambda_chunk)
            }
            Self::Tiled(plan) => plan.apply_lambda_into(phi, lambda),
        }
    }
}

#[derive(Clone)]
enum CpuRealHam {
    Empty,
    Groups(Vec<TermGroup<f64>>),
    Tiled(TiledRealPlan),
}

impl CpuRealHam {
    fn build(dim: usize, masked: &[(f64, usize, usize, u32)]) -> Self {
        if masked.is_empty() {
            return Self::Empty;
        }
        if dim >= TILE_LEN && masked.len() >= MIN_TILED_TERMS {
            Self::Tiled(TiledRealPlan::from_masked(masked))
        } else {
            Self::Groups(group_real_terms_by_xmask(masked))
        }
    }

    fn apply_into(&self, phi: &[f64], lambda: &mut [f64]) -> f64 {
        match self {
            Self::Empty => {
                lambda.fill(0.0);
                0.0
            }
            Self::Groups(groups) => {
                build_lambda_into_with(phi, groups, lambda, gather_real_lambda_chunk)
            }
            Self::Tiled(plan) => plan.apply_lambda_into(phi, lambda),
        }
    }
}

#[derive(Clone)]
struct CpuCoTile<P> {
    plan: P,
    params: Parameters,
    bound: Circuit,
}

struct CpuComplexState {
    sweep: PreparedSweep,
    cotile: Option<CpuCoTile<ComplexCoTilePlan>>,
    ham: CpuComplexHam,
    prefix_state: Option<Vec<Complex64>>,
    phi: StatevectorBackend,
    lambda: StatevectorBackend,
    #[cfg(feature = "parallel")]
    limits: ResolvedLimits,
}

#[cfg(feature = "parallel")]
impl CpuComplexState {
    fn clone_shell(&self) -> Self {
        Self {
            sweep: self.sweep.clone(),
            cotile: self.cotile.clone(),
            ham: self.ham.clone(),
            prefix_state: self.prefix_state.clone(),
            phi: StatevectorBackend::with_limits(0, &self.limits),
            lambda: StatevectorBackend::with_limits(0, &self.limits),
            limits: self.limits,
        }
    }
}

struct CpuRealState {
    sweep: PreparedSweep,
    cotile: Option<CpuCoTile<RealCoTilePlan>>,
    ham: CpuRealHam,
    prefix_state: Option<Vec<f64>>,
    phi: RealStatevectorBackend,
    lambda: RealStatevectorBackend,
    #[cfg(feature = "parallel")]
    limits: ResolvedLimits,
}

#[cfg(feature = "parallel")]
impl CpuRealState {
    fn clone_shell(&self) -> Self {
        Self {
            sweep: self.sweep.clone(),
            cotile: self.cotile.clone(),
            ham: self.ham.clone(),
            prefix_state: self.prefix_state.clone(),
            phi: RealStatevectorBackend::with_limits(0, &self.limits),
            lambda: RealStatevectorBackend::with_limits(0, &self.limits),
            limits: self.limits,
        }
    }
}

#[cfg(feature = "gpu")]
enum GpuComplexHam {
    Empty,
    Groups {
        packed: Box<PackedTermGroups>,
        d_ti: GpuBuffer<f64>,
        num_groups: usize,
    },
    Tiled {
        raw_terms: Vec<(u64, u64, f64, f64)>,
    },
}

#[cfg(feature = "gpu")]
struct GpuComplexState {
    ctx: Arc<GpuContext>,
    sweep: PreparedSweep,
    ham: GpuComplexHam,
    prefix_gpu: Option<GpuBuffer<f64>>,
    initial_fallback: Option<Vec<Complex64>>,
    prefix_fallback: Option<Circuit>,
    phi: StatevectorBackend,
    lambda: StatevectorBackend,
}

#[cfg(feature = "gpu")]
enum GpuRealHam {
    Empty,
    Groups {
        packed: Box<PackedTermGroups>,
        num_groups: usize,
    },
}

#[cfg(feature = "gpu")]
struct GpuRealState {
    ctx: Arc<GpuContext>,
    num_qubits: usize,
    num_classical_bits: usize,
    params: Parameters,
    bound: Circuit,
    setup: Option<OwnedSweepSetup>,
    forward_tail: Option<SegmentReplay>,
    prefix_gpu: Option<GpuBuffer<f64>>,
    initial_fallback: Option<Vec<f64>>,
    prefix_fallback: Option<Circuit>,
    constant_value: Option<f64>,
    ham: GpuRealHam,
    tile_steps: Vec<RealTileStep>,
    any_tile_grads: bool,
    d_grad_partials: GpuBuffer<f64>,
    d_grad_out: GpuBuffer<f64>,
    d_op_indices: GpuBuffer<u32>,
    raw_im: Vec<f64>,
    phi: RealStatevectorBackend,
    lambda: RealStatevectorBackend,
}

/// Build a `SegmentReplay` for a subset of instructions (`indices`) from `circuit`,
/// optionally inverting every instruction and negating linked `(scale, offset)`.
fn build_segment_replay(
    circuit: &Circuit,
    indices: &[usize],
    links_by_inst: &[Vec<ParamLink>],
    num_slots: usize,
    invert: bool,
    backend: &dyn Backend,
) -> SegmentReplay {
    let mut insts = Vec::with_capacity(indices.len());
    let mut seg_links = Vec::new();
    for (pos, &orig_idx) in indices.iter().enumerate() {
        let inst = if invert {
            inverse_instruction(&circuit.instructions[orig_idx])
        } else {
            circuit.instructions[orig_idx].clone()
        };
        insts.push(inst);
        for &link in &links_by_inst[orig_idx] {
            let (scale, offset) = if invert {
                (-link.scale, -link.offset)
            } else {
                (link.scale, link.offset)
            };
            seg_links.push(ParamLink {
                instruction: pos,
                slot: link.slot,
                scale,
                offset,
            });
        }
    }
    let seg_circuit = circuit.with_instructions(insts);
    let seg_params = Parameters::from_links(seg_links, num_slots);
    SegmentReplay::capture(seg_circuit, seg_params, backend)
}

fn index_links_by_instruction(num_insts: usize, params: &Parameters) -> Vec<Vec<ParamLink>> {
    let mut out = vec![Vec::new(); num_insts];
    for &link in params.links() {
        out[link.instruction].push(link);
    }
    out
}

fn build_prepared_sweep<T>(
    circuit: &Circuit,
    params: &Parameters,
    in_cone: &[bool],
    kept: &[usize],
    backend: &dyn Backend,
    build_cotile: impl FnOnce(&SweepSetup<'_>) -> Option<T>,
) -> (PreparedSweep, Vec<usize>, Option<T>) {
    let num_qubits = circuit.num_qubits;
    let num_classical_bits = circuit.num_classical_bits;
    let links_by_inst = index_links_by_instruction(circuit.instructions.len(), params);

    let Some(setup) = SweepSetup::build(params, in_cone, kept) else {
        // No in-cone trainable gates: the entire kept cone is a frozen prefix.
        let sweep = PreparedSweep {
            num_qubits,
            num_classical_bits,
            setup: None,
            forward_tail: None,
            backward_steps: Vec::new(),
            constant_value: None,
        };
        return (sweep, kept.to_vec(), None);
    };

    let earliest = setup.sweep[0];
    let prefix_len = kept.partition_point(|&i| i < earliest);
    let prefix_kept = kept[..prefix_len].to_vec();
    let tail_kept = &kept[prefix_len..];

    let forward_tail = Some(build_segment_replay(
        circuit,
        tail_kept,
        &links_by_inst,
        params.num_slots(),
        false,
        backend,
    ));

    let cotile = build_cotile(&setup);
    let backward_steps = if cotile.is_some() {
        Vec::new()
    } else {
        let footprints = setup.footprints(circuit);
        let plan: SweepPlan = plan_sweep(&footprints, &setup.trainable, num_qubits);
        let mut steps = Vec::with_capacity(plan.last_step + 1);
        let (mut evaluated, mut inverted) = (0usize, 0usize);
        for step in 0..=plan.last_step {
            let eval_end = plan.evaluate.partition_point(|&(t, _)| t <= step);
            let mut eval_masks = Vec::with_capacity(eval_end - evaluated);
            let mut eval_sites = Vec::with_capacity(eval_end - evaluated);
            for &(_, s) in &plan.evaluate[evaluated..eval_end] {
                let f = &footprints[s];
                eval_masks.push((f.xmask, f.zmask, f.num_y));
                eval_sites.push(s);
            }
            evaluated = eval_end;

            let inv_end = plan.invert.partition_point(|&(t, _)| t <= step);
            let invert_replay = if inv_end > inverted {
                let orig_indices: Vec<usize> = plan.invert[inverted..inv_end]
                    .iter()
                    .map(|&(_, s)| setup.sweep[s])
                    .collect();
                Some(build_segment_replay(
                    circuit,
                    &orig_indices,
                    &links_by_inst,
                    params.num_slots(),
                    true,
                    backend,
                ))
            } else {
                None
            };
            inverted = inv_end;

            steps.push(PreparedBackwardStep {
                eval_masks,
                eval_sites,
                invert: invert_replay,
            });
        }
        steps
    };

    let sweep = PreparedSweep {
        num_qubits,
        num_classical_bits,
        setup: Some(OwnedSweepSetup::from_setup(setup)),
        forward_tail,
        backward_steps,
        constant_value: None,
    };
    (sweep, prefix_kept, cotile)
}

fn validate_kind_for_prepared_adjoint(kind: &BackendKind) -> Result<()> {
    let allowed = match kind {
        BackendKind::Statevector => true,
        #[cfg(feature = "gpu")]
        BackendKind::StatevectorGpu { .. } => true,
        _ => kind.is_auto(),
    };
    if !allowed {
        return Err(PrismError::IncompatibleBackend {
            backend: format!("{kind:?}"),
            reason: "prepared adjoint gradients run on Auto, Statevector, AutoGpu, or \
                     StatevectorGpu"
                .into(),
        });
    }
    Ok(())
}

impl PreparedAdjoint {
    pub(crate) fn build(
        template: &Circuit,
        params: &Parameters,
        observable: &PauliObservable,
        kind: &BackendKind,
        limits_opt: Option<&Limits>,
        initial_state: Option<&[Complex64]>,
    ) -> Result<Self> {
        let limits = ResolvedLimits::resolve(limits_opt);
        validate_weighted_observable(observable.terms(), template.num_qubits)?;
        validate_kind_for_prepared_adjoint(kind)?;
        validate_adjoint_circuit(template, params, &limits)?;
        if let Some(amps) = initial_state {
            crate::backend::validate_initial_amplitudes(amps)?;
            let want =
                (template.num_qubits < usize::BITS as usize).then(|| 1usize << template.num_qubits);
            if want != Some(amps.len()) {
                return Err(PrismError::InvalidParameter {
                    message: format!(
                        "start state has {} amplitudes, but a {}-qubit circuit needs 2^{}",
                        amps.len(),
                        template.num_qubits,
                        template.num_qubits
                    ),
                });
            }
        }
        if template.save_count() != 0 {
            return Err(PrismError::IncompatibleBackend {
                backend: format!("{kind:?}"),
                reason: "adjoint gradients do not support mid-circuit saves".into(),
            });
        }

        let probed = if !params.is_empty() {
            params.bind(template, &probe_binding_values(params.num_slots()))?
        } else {
            template.clone()
        };

        // Check GPU path first when requested.
        #[cfg(feature = "gpu")]
        let gpu_ctx: Option<(Arc<GpuContext>, bool)> = match kind {
            BackendKind::StatevectorGpu { context } => Some((context.clone(), false)),
            BackendKind::AutoGpu { context } => Some((context.clone(), true)),
            _ => None,
        };

        // Bipartite U(1) subspace fast path (CPU / Auto / AutoGpu fallback, |0...0> start).
        #[cfg(feature = "gpu")]
        let try_subspace =
            initial_state.is_none() && !matches!(kind, BackendKind::StatevectorGpu { .. });
        #[cfg(not(feature = "gpu"))]
        let try_subspace = initial_state.is_none();
        if try_subspace && can_run_subspace_adjoint(&probed, observable.terms(), params, &limits) {
            return Ok(Self {
                num_slots: params.num_slots(),
                #[cfg(feature = "parallel")]
                split_qubits: template.num_qubits,
                #[cfg(feature = "parallel")]
                kind: kind.clone(),
                inner: PreparedAdjointInner::Subspace(Box::new(SubspaceAdjointState {
                    params: params.clone(),
                    bound: template.clone(),
                    hamiltonian: observable.terms().to_vec(),
                    limits,
                })),
                #[cfg(feature = "parallel")]
                workers: Vec::new(),
            });
        }

        // Apply automatic Z2 qubit tapering once on the probed template when starting from |0...0>.
        let tapered_owned = if initial_state.is_none() {
            try_taper_adjoint(&probed, observable.terms(), params, &limits)
        } else {
            None
        };
        let (work_circuit, work_ham, work_params): (
            &Circuit,
            &[(f64, Vec<PauliTerm>)],
            &Parameters,
        ) = match &tapered_owned {
            Some(t) => (&t.circuit, t.hamiltonian.as_slice(), &t.params),
            None => (&probed, observable.terms(), params),
        };

        let n = work_circuit.num_qubits;
        let start_real = initial_state_is_real(initial_state);

        #[cfg(feature = "gpu")]
        if let Some((ctx, soft)) = gpu_ctx
            && n >= crate::gpu::min_qubits()
        {
            let (masked, in_cone, kept) = reduce_adjoint_observable(work_circuit, work_ham)?;
            let real = start_real && adjoint_kept_and_masks_are_real(work_circuit, &kept, &masked);
            let needed = adjoint_gpu_required_bytes(n, real);
            let fits = if soft {
                match (needed, ctx.vram_available()) {
                    (Some(req), Ok(free)) => req <= free,
                    _ => false,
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
                true
            };
            if fits {
                let inner = if real {
                    build_gpu_real_state(
                        ctx,
                        work_circuit,
                        work_params,
                        &masked,
                        &in_cone,
                        &kept,
                        &limits,
                        initial_state,
                    )?
                } else {
                    build_gpu_complex_state(
                        ctx,
                        work_circuit,
                        work_params,
                        &masked,
                        &in_cone,
                        &kept,
                        &limits,
                        initial_state,
                    )?
                };
                return Ok(Self {
                    num_slots: params.num_slots(),
                    #[cfg(feature = "parallel")]
                    split_qubits: n,
                    #[cfg(feature = "parallel")]
                    kind: kind.clone(),
                    inner,
                    #[cfg(feature = "parallel")]
                    workers: Vec::new(),
                });
            }
        }

        let cap = limits.statevector_qubits;
        if n > cap.value {
            return Err(crate::limits::resource_limit_error(
                "Statevector",
                "adjoint gradients, which hold two statevectors,",
                crate::error::ResourceKind::Qubits,
                n as u128,
                cap.value as u128,
                crate::limits::LimitKnob::StatevectorQubits,
                cap.source,
            ));
        }

        let (masked, in_cone, kept) = reduce_adjoint_observable(work_circuit, work_ham)?;
        let real = start_real && adjoint_kept_and_masks_are_real(work_circuit, &kept, &masked);

        let inner = if real {
            build_cpu_real_state(
                work_circuit,
                work_params,
                &masked,
                &in_cone,
                &kept,
                &limits,
                initial_state,
            )?
        } else {
            build_cpu_complex_state(
                work_circuit,
                work_params,
                &masked,
                &in_cone,
                &kept,
                &limits,
                initial_state,
            )?
        };

        Ok(Self {
            num_slots: params.num_slots(),
            #[cfg(feature = "parallel")]
            split_qubits: n,
            #[cfg(feature = "parallel")]
            kind: kind.clone(),
            inner,
            #[cfg(feature = "parallel")]
            workers: Vec::new(),
        })
    }

    /// Number of parameter slots expected by [`evaluate`](Self::evaluate).
    pub fn num_params(&self) -> usize {
        self.num_slots
    }

    /// True when a frozen prefix state was precomputed and cached.
    pub fn has_cached_prefix(&self) -> bool {
        match &self.inner {
            PreparedAdjointInner::Subspace(_) => false,
            PreparedAdjointInner::CpuComplex(s) => s.prefix_state.is_some(),
            PreparedAdjointInner::CpuReal(s) => s.prefix_state.is_some(),
            #[cfg(feature = "gpu")]
            PreparedAdjointInner::GpuComplex(s) => s.prefix_gpu.is_some(),
            #[cfg(feature = "gpu")]
            PreparedAdjointInner::GpuReal(s) => s.prefix_gpu.is_some(),
        }
    }

    /// True when this handle executes on a real amplitude statevector path.
    pub fn is_real(&self) -> bool {
        match &self.inner {
            PreparedAdjointInner::CpuReal(_) => true,
            #[cfg(feature = "gpu")]
            PreparedAdjointInner::GpuReal(_) => true,
            _ => false,
        }
    }

    /// Bind `values` and compute `<H>` and its exact gradient, reusing held buffers and
    /// precomputed plans.
    pub fn evaluate(&mut self, values: &[f64]) -> Result<ExpectationGradient> {
        let mut gradient = vec![0.0; self.num_slots];
        let value = self.evaluate_into(values, &mut gradient)?;
        Ok(ExpectationGradient { value, gradient })
    }

    /// Bind `values`, write `d<H>/dtheta` into `grad_out`, and return `<H>`.
    ///
    /// # Errors
    /// Rejects a `values` or `grad_out` slice whose length differs from
    /// [`num_params`](Self::num_params) or a `values` slice containing non-finite entries.
    pub fn evaluate_into(&mut self, values: &[f64], grad_out: &mut [f64]) -> Result<f64> {
        check_parameter_values(values, self.num_slots)?;
        if grad_out.len() != self.num_slots {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "expected gradient buffer of length {}, got {}",
                    self.num_slots,
                    grad_out.len()
                ),
            });
        }
        grad_out.fill(0.0);
        match &mut self.inner {
            PreparedAdjointInner::Subspace(s) => eval_subspace(s, values, grad_out),
            PreparedAdjointInner::CpuComplex(s) => eval_cpu_complex(s, values, grad_out),
            PreparedAdjointInner::CpuReal(s) => eval_cpu_real(s, values, grad_out),
            #[cfg(feature = "gpu")]
            PreparedAdjointInner::GpuComplex(s) => eval_gpu_complex(s, values, grad_out),
            #[cfg(feature = "gpu")]
            PreparedAdjointInner::GpuReal(s) => eval_gpu_real(s, values, grad_out),
        }
    }

    /// Evaluate `<H>` and its gradient for each binding in order.
    ///
    /// Under the `parallel` feature, CPU handles below `PARALLEL_THRESHOLD_QUBITS` split
    /// bindings across persistent worker handles.
    pub fn evaluate_many<V: AsRef<[f64]> + Sync>(
        &mut self,
        bindings: &[V],
    ) -> Result<Vec<ExpectationGradient>> {
        #[cfg(feature = "parallel")]
        {
            let can_split = bindings.len() > 1
                && self.split_qubits < crate::platform::PARALLEL_THRESHOLD_QUBITS
                && crate::sim::runs_split_across_workers(&self.kind, self.split_qubits)
                && matches!(
                    self.inner,
                    PreparedAdjointInner::CpuComplex(_)
                        | PreparedAdjointInner::CpuReal(_)
                        | PreparedAdjointInner::Subspace(_)
                );
            if can_split {
                use rayon::prelude::*;
                use std::sync::atomic::{AtomicUsize, Ordering};
                let num_workers = rayon::current_num_threads().max(1).min(bindings.len());
                while self.workers.len() < num_workers {
                    let shell = self.clone_cpu_shell();
                    self.workers.push(shell);
                }
                let next = AtomicUsize::new(0);
                let claimed: Vec<Vec<(usize, Result<ExpectationGradient>)>> = self.workers
                    [..num_workers]
                    .par_iter_mut()
                    .map(|worker| {
                        let mut local = Vec::new();
                        loop {
                            let k = next.fetch_add(1, Ordering::Relaxed);
                            let Some(item) = bindings.get(k) else {
                                return local;
                            };
                            let res = crate::backend::with_serial_kernels(|| {
                                worker.evaluate(item.as_ref())
                            });
                            local.push((k, res));
                        }
                    })
                    .collect();
                let mut results: Vec<(usize, Result<ExpectationGradient>)> =
                    claimed.into_iter().flatten().collect();
                results.sort_unstable_by_key(|&(k, _)| k);
                return results.into_iter().map(|(_, r)| r).collect();
            }
        }
        bindings.iter().map(|v| self.evaluate(v.as_ref())).collect()
    }

    #[cfg(feature = "parallel")]
    fn clone_cpu_shell(&self) -> Self {
        let inner = match &self.inner {
            PreparedAdjointInner::Subspace(s) => PreparedAdjointInner::Subspace(s.clone()),
            PreparedAdjointInner::CpuComplex(s) => {
                PreparedAdjointInner::CpuComplex(Box::new(s.clone_shell()))
            }
            PreparedAdjointInner::CpuReal(s) => {
                PreparedAdjointInner::CpuReal(Box::new(s.clone_shell()))
            }
            #[cfg(feature = "gpu")]
            PreparedAdjointInner::GpuComplex(_) | PreparedAdjointInner::GpuReal(_) => {
                unreachable!("GPU handles never split across CPU workers")
            }
        };
        Self {
            num_slots: self.num_slots,
            split_qubits: self.split_qubits,
            kind: self.kind.clone(),
            inner,
            workers: Vec::new(),
        }
    }
}

fn build_cpu_complex_state(
    circuit: &Circuit,
    params: &Parameters,
    masked: &[(f64, usize, usize, u32)],
    in_cone: &[bool],
    kept: &[usize],
    limits: &ResolvedLimits,
    initial_state: Option<&[Complex64]>,
) -> Result<PreparedAdjointInner> {
    let n = circuit.num_qubits;
    let dim = 1usize << n;
    let mut phi = StatevectorBackend::with_limits(0, limits);
    let (mut sweep, prefix_kept, cotile) =
        build_prepared_sweep(circuit, params, in_cone, kept, &phi, |setup| {
            should_cotile_complex(n).then(|| CpuCoTile {
                plan: ComplexCoTilePlan::build(circuit, setup.sweep, &setup.trainable),
                params: params.clone(),
                bound: circuit.clone(),
            })
        });
    let ham = CpuComplexHam::build(dim, masked);
    let mut lambda = StatevectorBackend::with_limits(0, limits);

    let has_start_or_prefix = !prefix_kept.is_empty() || initial_state.is_some();
    let prefix_state = if has_start_or_prefix {
        match initial_state {
            Some(amps) => phi.load_host_state_in_place(amps, n, circuit.num_classical_bits)?,
            None => phi.init(n, circuit.num_classical_bits)?,
        }
        if !prefix_kept.is_empty() {
            let prefix_circ = kept_subcircuit(circuit, &prefix_kept);
            let expanded = expand_for_backend(&phi, &prefix_circ);
            let fused = fuse_for_backend(&phi, &expanded);
            phi.apply_instructions(&fused.instructions)?;
        }
        if sweep.setup.is_none() {
            let lam = lambda.ensure_host_state_mut(n, circuit.num_classical_bits)?;
            let val = ham.apply_into(phi.state_vector(), lam);
            sweep.constant_value = Some(val);
            phi = StatevectorBackend::with_limits(0, limits);
            lambda = StatevectorBackend::with_limits(0, limits);
            None
        } else {
            Some(phi.state_vector().to_vec())
        }
    } else if sweep.setup.is_none() {
        phi.init(n, circuit.num_classical_bits)?;
        let lam = lambda.ensure_host_state_mut(n, circuit.num_classical_bits)?;
        let val = ham.apply_into(phi.state_vector(), lam);
        sweep.constant_value = Some(val);
        phi = StatevectorBackend::with_limits(0, limits);
        lambda = StatevectorBackend::with_limits(0, limits);
        None
    } else {
        None
    };

    Ok(PreparedAdjointInner::CpuComplex(Box::new(
        CpuComplexState {
            sweep,
            cotile,
            ham,
            prefix_state,
            phi,
            lambda,
            #[cfg(feature = "parallel")]
            limits: *limits,
        },
    )))
}

fn build_cpu_real_state(
    circuit: &Circuit,
    params: &Parameters,
    masked: &[(f64, usize, usize, u32)],
    in_cone: &[bool],
    kept: &[usize],
    limits: &ResolvedLimits,
    initial_state: Option<&[Complex64]>,
) -> Result<PreparedAdjointInner> {
    let n = circuit.num_qubits;
    let dim = 1usize << n;
    let mut phi = RealStatevectorBackend::with_limits(0, limits);
    let (mut sweep, prefix_kept, cotile) =
        build_prepared_sweep(circuit, params, in_cone, kept, &phi, |setup| {
            should_cotile_real(n).then(|| CpuCoTile {
                plan: RealCoTilePlan::build(circuit, setup.sweep, &setup.trainable),
                params: params.clone(),
                bound: circuit.clone(),
            })
        });
    let ham = CpuRealHam::build(dim, masked);
    let mut lambda = RealStatevectorBackend::with_limits(0, limits);

    let has_start_or_prefix = !prefix_kept.is_empty() || initial_state.is_some();
    let prefix_state = if has_start_or_prefix {
        match initial_state {
            Some(amps) => {
                let real_amps: Vec<f64> = amps.iter().map(|z| z.re).collect();
                phi.load_host_real_state_in_place(&real_amps, n, circuit.num_classical_bits)?;
            }
            None => phi.init(n, circuit.num_classical_bits)?,
        }
        if !prefix_kept.is_empty() {
            let prefix_circ = kept_subcircuit(circuit, &prefix_kept);
            let expanded = expand_for_backend(&phi, &prefix_circ);
            let fused = fuse_for_backend(&phi, &expanded);
            phi.apply_instructions(&fused.instructions)?;
        }
        if sweep.setup.is_none() {
            let lam = lambda.ensure_host_real_state_mut(n, circuit.num_classical_bits)?;
            let val = ham.apply_into(phi.real_state_vector(), lam);
            sweep.constant_value = Some(val);
            phi = RealStatevectorBackend::with_limits(0, limits);
            lambda = RealStatevectorBackend::with_limits(0, limits);
            None
        } else {
            Some(phi.real_state_vector().to_vec())
        }
    } else if sweep.setup.is_none() {
        phi.init(n, circuit.num_classical_bits)?;
        let lam = lambda.ensure_host_real_state_mut(n, circuit.num_classical_bits)?;
        let val = ham.apply_into(phi.real_state_vector(), lam);
        sweep.constant_value = Some(val);
        phi = RealStatevectorBackend::with_limits(0, limits);
        lambda = RealStatevectorBackend::with_limits(0, limits);
        None
    } else {
        None
    };

    Ok(PreparedAdjointInner::CpuReal(Box::new(CpuRealState {
        sweep,
        cotile,
        ham,
        prefix_state,
        phi,
        lambda,
        #[cfg(feature = "parallel")]
        limits: *limits,
    })))
}

#[cfg(feature = "gpu")]
#[allow(clippy::too_many_arguments)]
fn build_gpu_complex_state(
    ctx: Arc<GpuContext>,
    circuit: &Circuit,
    params: &Parameters,
    masked: &[(f64, usize, usize, u32)],
    in_cone: &[bool],
    kept: &[usize],
    limits: &ResolvedLimits,
    initial_state: Option<&[Complex64]>,
) -> Result<PreparedAdjointInner> {
    let n = circuit.num_qubits;
    let dim = 1usize << n;
    let mut phi = StatevectorBackend::with_limits(0, limits).with_gpu(ctx.clone());
    let mut lambda = StatevectorBackend::with_limits(0, limits).with_gpu(ctx.clone());
    let (mut sweep, prefix_kept, _) =
        build_prepared_sweep(circuit, params, in_cone, kept, &phi, |_| None::<()>);

    let ham = if masked.is_empty() {
        GpuComplexHam::Empty
    } else if dim >= ak::MIN_GPU_TILED_DIM && masked.len() >= ak::MIN_GPU_TILED_TERMS {
        let raw_terms: Vec<(u64, u64, f64, f64)> = masked
            .iter()
            .map(|&(coeff, xmask, zmask, num_y)| {
                let factor = crate::observable::i_pow(num_y) * coeff;
                (xmask as u64, zmask as u64, factor.re, factor.im)
            })
            .collect();
        GpuComplexHam::Tiled { raw_terms }
    } else {
        let groups = group_terms_by_xmask(masked);
        if groups.is_empty() {
            GpuComplexHam::Empty
        } else {
            let mut term_im = Vec::new();
            let packed = upload_term_groups(&ctx, &groups, |factor| {
                term_im.push(factor.im);
                factor.re
            })?;
            let d_ti = GpuBuffer::from_host(ctx.device(), &term_im)?;
            GpuComplexHam::Groups {
                packed: Box::new(packed),
                d_ti,
                num_groups: groups.len(),
            }
        }
    };

    // Allocate persistent phi and lambda buffers upfront so prefix headroom check sees
    // remaining free VRAM accurately.
    match initial_state {
        Some(amps) => phi.init_from_amplitudes(amps.to_vec(), circuit.num_classical_bits)?,
        None => phi.init(n, circuit.num_classical_bits)?,
    }
    lambda.init_gpu_zeros(n, circuit.num_classical_bits)?;

    let mut prefix_gpu = None;
    let mut initial_fallback = None;
    let mut prefix_fallback = None;
    let has_start_or_prefix = !prefix_kept.is_empty() || initial_state.is_some();
    if has_start_or_prefix {
        let fused_prefix = if !prefix_kept.is_empty() {
            let prefix_circ = kept_subcircuit(circuit, &prefix_kept);
            let expanded = expand_for_backend(&phi, &prefix_circ);
            Some(fuse_for_backend(&phi, &expanded).into_owned())
        } else {
            None
        };
        if sweep.setup.is_none() {
            if let Some(ref fused) = fused_prefix {
                phi.apply_instructions(&fused.instructions)?;
            }
            let val = apply_gpu_complex_ham(&ctx, &ham, &phi, &mut lambda, dim)?;
            sweep.constant_value = Some(val);
            phi = StatevectorBackend::with_limits(0, limits).with_gpu(ctx.clone());
            lambda = StatevectorBackend::with_limits(0, limits).with_gpu(ctx.clone());
        } else {
            let state_bytes = dim.saturating_mul(16);
            let can_cache = ctx
                .vram_available()
                .is_ok_and(|free| free >= state_bytes.saturating_add(GPU_PREFIX_HEADROOM_BYTES));
            if can_cache {
                if let Some(ref fused) = fused_prefix {
                    phi.apply_instructions(&fused.instructions)?;
                }
                let mut cached = GpuBuffer::<f64>::alloc_zeros(ctx.device(), dim * 2)?;
                let phi_buf = phi.gpu_buffer().expect("phi lives on GPU");
                cached.copy_from_device(ctx.device(), phi_buf)?;
                prefix_gpu = Some(cached);
            } else {
                initial_fallback = initial_state.map(|s| s.to_vec());
                prefix_fallback = fused_prefix;
            }
        }
    } else if sweep.setup.is_none() {
        let val = apply_gpu_complex_ham(&ctx, &ham, &phi, &mut lambda, dim)?;
        sweep.constant_value = Some(val);
        phi = StatevectorBackend::with_limits(0, limits).with_gpu(ctx.clone());
        lambda = StatevectorBackend::with_limits(0, limits).with_gpu(ctx.clone());
    }

    Ok(PreparedAdjointInner::GpuComplex(Box::new(
        GpuComplexState {
            ctx,
            sweep,
            ham,
            prefix_gpu,
            initial_fallback,
            prefix_fallback,
            phi,
            lambda,
        },
    )))
}

#[cfg(feature = "gpu")]
#[allow(clippy::too_many_arguments)]
fn build_gpu_real_state(
    ctx: Arc<GpuContext>,
    circuit: &Circuit,
    params: &Parameters,
    masked: &[(f64, usize, usize, u32)],
    in_cone: &[bool],
    kept: &[usize],
    limits: &ResolvedLimits,
    initial_state: Option<&[Complex64]>,
) -> Result<PreparedAdjointInner> {
    let n = circuit.num_qubits;
    let dim = 1usize << n;
    let mut phi = RealStatevectorBackend::with_limits(0, limits).with_gpu(ctx.clone());
    let mut lambda = RealStatevectorBackend::with_limits(0, limits).with_gpu(ctx.clone());

    let groups = group_real_terms_by_xmask(masked);
    let ham = if groups.is_empty() {
        GpuRealHam::Empty
    } else {
        let packed = upload_term_groups(&ctx, &groups, |&factor| factor)?;
        GpuRealHam::Groups {
            packed: Box::new(packed),
            num_groups: groups.len(),
        }
    };

    let real_init: Option<Vec<f64>> = initial_state.map(|amps| amps.iter().map(|z| z.re).collect());
    match &real_init {
        Some(amps) => phi.init_from_real_state(amps.clone(), circuit.num_classical_bits)?,
        None => phi.init(n, circuit.num_classical_bits)?,
    }
    lambda.init_gpu_zeros(n, circuit.num_classical_bits)?;

    let links_by_inst = index_links_by_instruction(circuit.instructions.len(), params);
    let setup = SweepSetup::build(params, in_cone, kept).map(OwnedSweepSetup::from_setup);

    let (prefix_kept, forward_tail, tile_steps, any_tile_grads, sweep_len) =
        if let Some(setup_ref) = &setup {
            let earliest = setup_ref.sweep[0];
            let prefix_len = kept.partition_point(|&i| i < earliest);
            let prefix_kept = kept[..prefix_len].to_vec();
            let tail_kept = &kept[prefix_len..];
            let forward_tail = Some(build_segment_replay(
                circuit,
                tail_kept,
                &links_by_inst,
                params.num_slots(),
                false,
                &phi,
            ));
            let steps = plan_real_reverse_tiles(circuit, &setup_ref.sweep, &setup_ref.trainable, n);
            let any_tile_grads = steps.iter().any(
                |s| matches!(s, RealTileStep::Tile { op_indices, .. } if !op_indices.is_empty()),
            );
            (
                prefix_kept,
                forward_tail,
                steps,
                any_tile_grads,
                setup_ref.sweep.len(),
            )
        } else {
            (kept.to_vec(), None, Vec::new(), false, 0)
        };

    let has_start_or_prefix = !prefix_kept.is_empty() || real_init.is_some();
    let mut constant_value = None;
    let mut prefix_gpu = None;
    let mut initial_fallback = None;
    let mut prefix_fallback = None;
    if has_start_or_prefix {
        let fused_prefix = if !prefix_kept.is_empty() {
            let prefix_circ = kept_subcircuit(circuit, &prefix_kept);
            let expanded = expand_for_backend(&phi, &prefix_circ);
            Some(fuse_for_backend(&phi, &expanded).into_owned())
        } else {
            None
        };
        if setup.is_none() {
            if let Some(ref fused) = fused_prefix {
                phi.apply_instructions(&fused.instructions)?;
            }
            constant_value = Some(apply_gpu_real_ham(&ctx, &ham, &phi, &mut lambda, dim)?);
            phi = RealStatevectorBackend::with_limits(0, limits).with_gpu(ctx.clone());
            lambda = RealStatevectorBackend::with_limits(0, limits).with_gpu(ctx.clone());
        } else {
            let state_bytes = dim.saturating_mul(8);
            let can_cache = ctx
                .vram_available()
                .is_ok_and(|free| free >= state_bytes.saturating_add(GPU_PREFIX_HEADROOM_BYTES));
            if can_cache {
                if let Some(ref fused) = fused_prefix {
                    phi.apply_instructions(&fused.instructions)?;
                }
                let mut cached = GpuBuffer::<f64>::alloc_zeros(ctx.device(), dim)?;
                let phi_buf = phi.gpu_buffer().expect("phi lives on GPU");
                cached.copy_from_device(ctx.device(), phi_buf)?;
                prefix_gpu = Some(cached);
            } else {
                initial_fallback = real_init;
                prefix_fallback = fused_prefix;
            }
        }
    } else if setup.is_none() {
        constant_value = Some(apply_gpu_real_ham(&ctx, &ham, &phi, &mut lambda, dim)?);
        phi = RealStatevectorBackend::with_limits(0, limits).with_gpu(ctx.clone());
        lambda = RealStatevectorBackend::with_limits(0, limits).with_gpu(ctx.clone());
    }

    let dev = ctx.device();
    let max_warps = ak::RADJ_MAX_PERSISTENT_BLOCKS * 8;
    let partials_len = if any_tile_grads {
        max_warps * RADJ_MAX_TILE_GRADS
    } else {
        1
    };
    let d_grad_partials = GpuBuffer::<f64>::alloc_zeros(dev, partials_len)?;
    let d_grad_out = GpuBuffer::<f64>::alloc_zeros(dev, sweep_len.max(1))?;
    let d_op_indices = GpuBuffer::<u32>::alloc_zeros(dev, RADJ_MAX_TILE_GRADS)?;

    Ok(PreparedAdjointInner::GpuReal(Box::new(GpuRealState {
        ctx,
        num_qubits: n,
        num_classical_bits: circuit.num_classical_bits,
        params: params.clone(),
        bound: circuit.clone(),
        setup,
        forward_tail,
        prefix_gpu,
        initial_fallback,
        prefix_fallback,
        constant_value,
        ham,
        tile_steps,
        any_tile_grads,
        d_grad_partials,
        d_grad_out,
        d_op_indices,
        raw_im: vec![0.0f64; sweep_len],
        phi,
        lambda,
    })))
}

fn eval_subspace(
    state: &mut SubspaceAdjointState,
    values: &[f64],
    grad_out: &mut [f64],
) -> Result<f64> {
    state.params.write_angles(&mut state.bound, values);
    if let Some(res) = try_subspace_adjoint_gradient(
        &state.bound,
        &state.hamiltonian,
        &state.params,
        &state.limits,
    )? {
        grad_out.copy_from_slice(&res.gradient);
        return Ok(res.value);
    }
    let res = crate::engines::adjoint_gradient::expectation_gradient_within(
        &state.bound,
        &state.hamiltonian,
        &state.params,
        0,
        &state.limits,
        None,
        None,
    )?;
    grad_out.copy_from_slice(&res.gradient);
    Ok(res.value)
}

fn eval_cpu_complex(
    state: &mut CpuComplexState,
    values: &[f64],
    grad_out: &mut [f64],
) -> Result<f64> {
    if let Some(val) = state.sweep.constant_value {
        return Ok(val);
    }
    let n = state.sweep.num_qubits;
    let cbits = state.sweep.num_classical_bits;
    with_adjoint_pool(n, || {
        match &state.prefix_state {
            Some(prefix) => state.phi.load_host_state_in_place(prefix, n, cbits)?,
            None => state.phi.init(n, cbits)?,
        }
        if let Some(tail) = state.sweep.forward_tail.as_mut() {
            let fused = tail.replay_for(values, &state.phi);
            state.phi.apply_instructions(&fused.instructions)?;
        }
        let lam_buf = state.lambda.ensure_host_state_mut(n, cbits)?;
        let value = state.ham.apply_into(state.phi.state_vector(), lam_buf);

        let Some(setup) = state.sweep.setup.as_ref() else {
            return Ok(value);
        };
        if let Some(cotile) = state.cotile.as_mut() {
            cotile.params.write_angles(&mut cotile.bound, values);
            cotile.plan.patch_angles(&cotile.bound);
            cotile
                .plan
                .execute(&cotile.bound, &mut state.phi, &mut state.lambda, |s, im| {
                    setup.accumulate(s, im, grad_out)
                })?;
            return Ok(value);
        }
        for step in &mut state.sweep.backward_steps {
            if !step.eval_masks.is_empty() {
                let vals = pauli_sandwiches_from_masks(
                    state.lambda.state_vector(),
                    state.phi.state_vector(),
                    &step.eval_masks,
                );
                for (&s, &v) in step.eval_sites.iter().zip(&vals) {
                    setup.accumulate(s, v.im, grad_out);
                }
            }
            if let Some(invert) = step.invert.as_mut() {
                let fused = invert.replay_for(values, &state.phi);
                state.phi.apply_instructions(&fused.instructions)?;
                state.lambda.apply_instructions(&fused.instructions)?;
            }
        }
        Ok(value)
    })
}

fn eval_cpu_real(state: &mut CpuRealState, values: &[f64], grad_out: &mut [f64]) -> Result<f64> {
    if let Some(val) = state.sweep.constant_value {
        return Ok(val);
    }
    let n = state.sweep.num_qubits;
    let cbits = state.sweep.num_classical_bits;
    with_adjoint_pool(n, || {
        match &state.prefix_state {
            Some(prefix) => state.phi.load_host_real_state_in_place(prefix, n, cbits)?,
            None => state.phi.init(n, cbits)?,
        }
        if let Some(tail) = state.sweep.forward_tail.as_mut() {
            let fused = tail.replay_for(values, &state.phi);
            state.phi.apply_instructions(&fused.instructions)?;
        }
        let lam_buf = state.lambda.ensure_host_real_state_mut(n, cbits)?;
        let value = state.ham.apply_into(state.phi.real_state_vector(), lam_buf);

        let Some(setup) = state.sweep.setup.as_ref() else {
            return Ok(value);
        };
        if let Some(cotile) = state.cotile.as_mut() {
            cotile.params.write_angles(&mut cotile.bound, values);
            cotile.plan.patch_angles(&cotile.bound);
            cotile
                .plan
                .execute(&cotile.bound, &mut state.phi, &mut state.lambda, |s, im| {
                    setup.accumulate(s, im, grad_out)
                })?;
            return Ok(value);
        }
        for step in &mut state.sweep.backward_steps {
            if !step.eval_masks.is_empty() {
                let vals = pauli_sandwiches_real_im(
                    state.lambda.real_state_vector(),
                    state.phi.real_state_vector(),
                    &step.eval_masks,
                );
                for (&s, &v) in step.eval_sites.iter().zip(&vals) {
                    setup.accumulate(s, v, grad_out);
                }
            }
            if let Some(invert) = step.invert.as_mut() {
                let fused = invert.replay_for(values, &state.phi);
                state.phi.apply_instructions(&fused.instructions)?;
                state.lambda.apply_instructions(&fused.instructions)?;
            }
        }
        Ok(value)
    })
}

#[cfg(feature = "gpu")]
fn apply_gpu_complex_ham(
    ctx: &Arc<GpuContext>,
    ham: &GpuComplexHam,
    phi: &StatevectorBackend,
    lambda: &mut StatevectorBackend,
    dim: usize,
) -> Result<f64> {
    match ham {
        GpuComplexHam::Empty => {
            lambda
                .gpu_buffer_mut()
                .expect("lambda lives on GPU")
                .zero(ctx.device())?;
            Ok(0.0)
        }
        GpuComplexHam::Tiled { raw_terms } => {
            let phi_buf = phi.gpu_buffer().expect("phi lives on GPU");
            let lam_buf = lambda.gpu_buffer_mut().expect("lambda lives on GPU");
            let (_, val, _) =
                ak::launch_complex_tiled_operator(ctx, phi_buf, Some(lam_buf), dim, raw_terms)?;
            Ok(val)
        }
        GpuComplexHam::Groups {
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

#[cfg(feature = "gpu")]
fn apply_gpu_real_ham(
    ctx: &Arc<GpuContext>,
    ham: &GpuRealHam,
    phi: &RealStatevectorBackend,
    lambda: &mut RealStatevectorBackend,
    dim: usize,
) -> Result<f64> {
    match ham {
        GpuRealHam::Empty => {
            lambda
                .gpu_buffer_mut()
                .expect("lambda lives on GPU")
                .zero(ctx.device())?;
            Ok(0.0)
        }
        GpuRealHam::Groups { packed, num_groups } => {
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

#[cfg(feature = "gpu")]
fn eval_gpu_complex(
    state: &mut GpuComplexState,
    values: &[f64],
    grad_out: &mut [f64],
) -> Result<f64> {
    if let Some(val) = state.sweep.constant_value {
        return Ok(val);
    }
    let n = state.sweep.num_qubits;
    let dim = 1usize << n;
    let cbits = state.sweep.num_classical_bits;
    if let Some(prefix_gpu) = &state.prefix_gpu {
        let phi_buf = state.phi.gpu_buffer_mut().expect("phi lives on GPU");
        phi_buf.copy_from_device(state.ctx.device(), prefix_gpu)?;
    } else {
        match &state.initial_fallback {
            Some(amps) => {
                let phi_buf = state.phi.gpu_buffer_mut().expect("phi lives on GPU");
                phi_buf
                    .copy_from_host(state.ctx.device(), crate::gpu::complex_as_interleaved(amps))?;
            }
            None => state.phi.init(n, cbits)?,
        }
        if let Some(prefix_circ) = &state.prefix_fallback {
            state.phi.apply_instructions(&prefix_circ.instructions)?;
        }
    }
    if let Some(tail) = state.sweep.forward_tail.as_mut() {
        let fused = tail.replay_for(values, &state.phi);
        state.phi.apply_instructions(&fused.instructions)?;
    }

    let value = apply_gpu_complex_ham(&state.ctx, &state.ham, &state.phi, &mut state.lambda, dim)?;
    let Some(setup) = state.sweep.setup.as_ref() else {
        return Ok(value);
    };

    for step in &mut state.sweep.backward_steps {
        if !step.eval_masks.is_empty() {
            let lam_buf = state.lambda.gpu_buffer().expect("lambda lives on GPU");
            let phi_buf = state.phi.gpu_buffer().expect("phi lives on GPU");
            let vals = ak::launch_complex_pauli_sandwiches_im(
                &state.ctx,
                lam_buf,
                phi_buf,
                dim,
                &step.eval_masks,
            )?;
            for (&s, &v) in step.eval_sites.iter().zip(&vals) {
                setup.accumulate(s, v, grad_out);
            }
        }
        if let Some(invert) = step.invert.as_mut() {
            let fused = invert.replay_for(values, &state.phi);
            state.phi.apply_instructions(&fused.instructions)?;
            state.lambda.apply_instructions(&fused.instructions)?;
        }
    }
    Ok(value)
}

#[cfg(feature = "gpu")]
fn eval_gpu_real(state: &mut GpuRealState, values: &[f64], grad_out: &mut [f64]) -> Result<f64> {
    if let Some(val) = state.constant_value {
        return Ok(val);
    }
    let n = state.num_qubits;
    let dim = 1usize << n;
    let cbits = state.num_classical_bits;
    state.params.write_angles(&mut state.bound, values);

    if let Some(prefix_gpu) = &state.prefix_gpu {
        let phi_buf = state.phi.gpu_buffer_mut().expect("phi lives on GPU");
        phi_buf.copy_from_device(state.ctx.device(), prefix_gpu)?;
    } else {
        match &state.initial_fallback {
            Some(amps) => {
                let phi_buf = state.phi.gpu_buffer_mut().expect("phi lives on GPU");
                phi_buf.copy_from_host(state.ctx.device(), amps)?;
            }
            None => state.phi.init(n, cbits)?,
        }
        if let Some(prefix_circ) = &state.prefix_fallback {
            state.phi.apply_instructions(&prefix_circ.instructions)?;
        }
    }
    if let Some(tail) = state.forward_tail.as_mut() {
        let fused = tail.replay_for(values, &state.phi);
        state.phi.apply_instructions(&fused.instructions)?;
    }

    let value = apply_gpu_real_ham(&state.ctx, &state.ham, &state.phi, &mut state.lambda, dim)?;
    let Some(setup) = state.setup.as_ref() else {
        return Ok(value);
    };

    let dev = state.ctx.device();
    if state.any_tile_grads {
        state.d_grad_out.zero(dev)?;
    }
    let mut host_global_im: Vec<(usize, f64)> = Vec::new();

    for step in &mut state.tile_steps {
        match step {
            RealTileStep::Tile {
                ops,
                tile_q,
                op_indices,
                angle_patches,
            } => {
                for &(s, ci) in angle_patches.iter() {
                    let theta = angle_of(&state.bound.instructions[setup.sweep[s]]);
                    let (sn, cs) = (-theta * 0.5).sin_cos();
                    ops.c[ci] = cs;
                    ops.c[ci + 1] = sn;
                }
                if !op_indices.is_empty() {
                    state.d_op_indices.copy_prefix_from_host(dev, op_indices)?;
                }
                let phi_buf = state.phi.gpu_buffer_mut().expect("phi lives on GPU");
                let lam_buf = state.lambda.gpu_buffer_mut().expect("lambda lives on GPU");
                ak::launch_real_adjoint_reverse_tile(
                    &state.ctx,
                    phi_buf,
                    lam_buf,
                    n,
                    *tile_q,
                    op_indices.len(),
                    ops,
                    &mut state.d_grad_partials,
                    &state.d_op_indices,
                    &mut state.d_grad_out,
                )?;
            }
            RealTileStep::Global {
                sweep_idx,
                trainable: is_tr,
            } => {
                let s = *sweep_idx;
                let inst = &state.bound.instructions[setup.sweep[s]];
                if *is_tr {
                    let Instruction::Gate { gate, targets } = inst else {
                        unreachable!("the light cone keeps gate instructions only")
                    };
                    let f = Footprint::of(gate, targets);
                    let lam_buf = state.lambda.gpu_buffer().expect("lambda lives on GPU");
                    let phi_buf = state.phi.gpu_buffer().expect("phi lives on GPU");
                    let vals = ak::launch_real_pauli_sandwiches_im(
                        &state.ctx,
                        lam_buf,
                        phi_buf,
                        dim,
                        &[(f.xmask, f.zmask, f.num_y)],
                    )?;
                    host_global_im.push((s, vals[0]));
                }
                let inv = inverse_instruction(inst);
                let inv_slice = [inv];
                state.phi.apply_instructions(&inv_slice)?;
                state.lambda.apply_instructions(&inv_slice)?;
            }
        }
    }

    if state.any_tile_grads {
        state
            .d_grad_out
            .copy_prefix_to_host(dev, &mut state.raw_im)?;
        for (s, &im_val) in state.raw_im.iter().enumerate() {
            if setup.trainable[s] {
                setup.accumulate(s, im_val, grad_out);
            }
        }
    }
    for (s, im_val) in host_global_im {
        setup.accumulate(s, im_val, grad_out);
    }

    Ok(value)
}
