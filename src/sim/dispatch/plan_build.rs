//! Concrete backend plan construction, GPU accel selection, and backend builders.

use std::sync::Arc;

use super::*;
use crate::circuit::reorder::LinearOrder1d;

/// allocation fails at `init`; hard builds surface the error.
#[derive(Clone)]
pub(in crate::sim) enum Accel {
    Cpu,
    #[cfg(feature = "gpu")]
    Gpu {
        context: Arc<GpuContext>,
        soft: bool,
    },
}

/// Device eligibility for one family: the qubit crossover and the VRAM-fit
/// predicate, owned together. Families without device kernels are `None` rows
/// in [`gpu_capability`]; adding a device path for a family means adding its
/// row there, not touching dispatch.
#[cfg(feature = "gpu")]
pub(super) struct GpuCapability {
    min_qubits: fn() -> usize,
    fits: fn(&Arc<GpuContext>, usize) -> bool,
}

/// Families with a `gpu_capability` row. Keep in sync with the match below;
/// a new device family needs an entry in both.
#[cfg(feature = "gpu")]
const GPU_CAPABLE_FAMILIES: [Family; 4] = [
    Family::Statevector,
    Family::RealStatevector,
    Family::Stabilizer,
    Family::DensityMatrix,
];

#[cfg(feature = "gpu")]
pub(super) fn gpu_capability(family: Family) -> Option<GpuCapability> {
    match family {
        Family::Statevector => Some(GpuCapability {
            min_qubits: crate::gpu::min_qubits,
            fits: |ctx, n| ctx.fits_statevector_with_scratch(n).unwrap_or(false),
        }),
        Family::RealStatevector => Some(GpuCapability {
            min_qubits: crate::gpu::real_min_qubits,
            fits: |ctx, n| ctx.fits_real_statevector_with_scratch(n).unwrap_or(false),
        }),
        Family::Stabilizer => Some(GpuCapability {
            min_qubits: crate::gpu::stabilizer_min_qubits,
            fits: |ctx, n| ctx.fits_tableau(n).unwrap_or(false),
        }),
        // Explicit-only: no crossover, and the `Auto` tree never selects the
        // family, so the soft fit gate is never consulted. The hard path budgets
        // the `4^n` buffer at `init`.
        Family::DensityMatrix => Some(GpuCapability {
            min_qubits: || 0,
            fits: |ctx, n| ctx.fits_statevector_with_scratch(2 * n).unwrap_or(false),
        }),
        Family::ProductState
        | Family::Sparse
        | Family::Mps
        | Family::Factored
        | Family::FactoredStabilizer
        | Family::TensorNetwork => None,
    }
}

/// The one decision point for CPU vs GPU execution of a family.
///
/// `AutoGpu` requires the family's capability row, the qubit crossover, and the
/// VRAM-fit gate, and resolves soft so an allocation race still degrades to the
/// host. An explicit GPU kind applies only the crossover for its own family and
/// resolves hard: the user asked for the device, so an unfit device errors
/// loudly. Every other kind, and every family without a capability row,
/// resolves to the host.
///
/// The verdict (including the VRAM query) is intended to be taken once per
/// user-level call and reused across shots; soft-mode init fallback covers
/// VRAM shrinking after the fact.
#[cfg(feature = "gpu")]
pub(in crate::sim) fn accel_for(kind: &BackendKind, family: Family, num_qubits: usize) -> Accel {
    let Some((context, soft)) = gpu_request(kind, family) else {
        return Accel::Cpu;
    };
    let Some(cap) = gpu_capability(family) else {
        return Accel::Cpu;
    };
    if num_qubits < (cap.min_qubits)() {
        return Accel::Cpu;
    }
    if soft && !(cap.fits)(context, num_qubits) {
        return Accel::Cpu;
    }
    Accel::Gpu {
        context: context.clone(),
        soft,
    }
}

/// Which (kind, family) pairs request device execution, and whether the
/// request resolves soft. Shared by [`accel_for`] and [`may_resolve_to_gpu`]
/// so the kind-to-family matching lives in one place.
#[cfg(feature = "gpu")]
pub(in crate::sim) fn gpu_request(
    kind: &BackendKind,
    family: Family,
) -> Option<(&Arc<GpuContext>, bool)> {
    match (kind, family) {
        (BackendKind::AutoGpu { context }, _) => Some((context, true)),
        (BackendKind::StatevectorGpu { context }, Family::Statevector) => Some((context, false)),
        (BackendKind::StabilizerGpu { context }, Family::Stabilizer) => Some((context, false)),
        (BackendKind::DensityMatrixGpu { context }, Family::DensityMatrix) => {
            Some((context, false))
        }
        _ => None,
    }
}

/// Whether this kind could resolve any family to the device at the given
/// width. Over-approximates [`accel_for`]: it applies only the qubit
/// crossover and skips the VRAM-fit gate, so the verdict cannot flip between
/// a scheduling decision and the later per-block resolution. Multi-block
/// drivers consult it before spreading work across threads; GPU backends
/// share one CUDA stream per context and must not execute concurrently.
///
/// The density matrix has no crossover, and `AutoGpu` reaches it only through
/// `classical_shadows` from a start mixture. No driver that asks here runs one:
/// noise, reset channels and start mixtures elsewhere need a density-matrix kind.
#[cfg(feature = "gpu")]
pub(in crate::sim) fn may_resolve_to_gpu(kind: &BackendKind, num_qubits: usize) -> bool {
    GPU_CAPABLE_FAMILIES.into_iter().any(|family| {
        !(kind.is_auto() && family == Family::DensityMatrix)
            && gpu_request(kind, family).is_some()
            && gpu_capability(family).is_some_and(|cap| num_qubits >= (cap.min_qubits)())
    })
}

#[cfg(not(feature = "gpu"))]
pub(in crate::sim) fn accel_for(_kind: &BackendKind, _family: Family, _num_qubits: usize) -> Accel {
    Accel::Cpu
}

pub(in crate::sim) fn build_statevector(
    accel: &Accel,
    seed: u64,
    limits: &ResolvedLimits,
) -> StatevectorBackend {
    let sv = StatevectorBackend::with_limits(seed, limits);
    match accel {
        Accel::Cpu => sv,
        #[cfg(feature = "gpu")]
        Accel::Gpu {
            context,
            soft: true,
        } => sv.with_gpu_auto(context.clone()),
        #[cfg(feature = "gpu")]
        Accel::Gpu {
            context,
            soft: false,
        } => sv.with_gpu(context.clone()),
    }
}

pub(in crate::sim) fn build_real_statevector(
    accel: &Accel,
    seed: u64,
    limits: &ResolvedLimits,
) -> crate::backend::real_statevector::RealStatevectorBackend {
    let rsv = crate::backend::real_statevector::RealStatevectorBackend::with_limits(seed, limits);
    match accel {
        Accel::Cpu => rsv,
        #[cfg(feature = "gpu")]
        Accel::Gpu {
            context,
            soft: true,
        } => rsv.with_gpu_auto(context.clone()),
        #[cfg(feature = "gpu")]
        Accel::Gpu {
            context,
            soft: false,
        } => rsv.with_gpu(context.clone()),
    }
}

/// Promote `AutoGpu` onto GPU `RealStatevectorBackend` when `circuit` is structurally real,
/// clears the GPU real crossover, and fits in VRAM with scratch.
#[cfg(feature = "gpu")]
pub(in crate::sim) fn try_auto_gpu_real_plan(
    kind: &BackendKind,
    circuit: &Circuit,
    above_cap: bool,
    limits: &ResolvedLimits,
) -> Option<BackendPlan> {
    if !matches!(kind, BackendKind::AutoGpu { .. }) {
        return None;
    }
    let n = circuit.num_qubits;
    if n < crate::gpu::real_min_qubits() {
        return None;
    }
    if above_cap {
        if limits.statevector_qubits.source != crate::limits::LimitSource::Detected {
            return None;
        }
        if !crate::sim::specialized::auto_real_statevector_eligible(circuit, limits) {
            return None;
        }
    } else if !crate::sim::specialized::auto_gpu_real_statevector_eligible(circuit) {
        return None;
    }
    let accel = accel_for(kind, Family::RealStatevector, n);
    if matches!(accel, Accel::Cpu) {
        return None;
    }
    Some(BackendPlan::RealStatevector { accel })
}

#[cfg(not(feature = "gpu"))]
pub(in crate::sim) fn try_auto_gpu_real_plan(
    _kind: &BackendKind,
    _circuit: &Circuit,
    _above_cap: bool,
    _limits: &ResolvedLimits,
) -> Option<BackendPlan> {
    None
}

pub(in crate::sim) fn build_density_matrix(
    accel: &Accel,
    seed: u64,
    limits: &ResolvedLimits,
) -> DensityMatrixBackend {
    let dm = DensityMatrixBackend::with_limits(seed, limits);
    match accel {
        Accel::Cpu => dm,
        #[cfg(feature = "gpu")]
        Accel::Gpu { context, .. } => dm.with_gpu(context.clone()),
    }
}

/// True when no instruction can force destabilizer materialization: gates,
/// satisfied conditionals, and barriers only. Measurements, resets, and
/// guarded regions (whose bodies can hold either) all disqualify.
pub(in crate::sim) fn stabilizer_can_run_lazy(circuit: &Circuit) -> bool {
    circuit.instructions.iter().all(|inst| {
        matches!(
            inst,
            Instruction::Gate { .. }
                | Instruction::Conditional { .. }
                | Instruction::Barrier { .. }
        )
    })
}

pub(in crate::sim) fn build_stabilizer(
    accel: &Accel,
    lazy: bool,
    seed: u64,
    limits: &ResolvedLimits,
) -> StabilizerBackend {
    // Lazy destabilizers: gates touch half the tableau on both host and device.
    // The plan sets `lazy` only for circuits that never measure, reset, or enter
    // a guarded region, so materialization is never paid.
    let stab = StabilizerBackend::with_limits(seed, limits);
    let stab = if lazy { stab.with_lazy_destab() } else { stab };
    match accel {
        Accel::Cpu => stab,
        #[cfg(feature = "gpu")]
        Accel::Gpu {
            context,
            soft: true,
        } => stab.with_gpu_auto(context.clone()),
        #[cfg(feature = "gpu")]
        Accel::Gpu {
            context,
            soft: false,
        } => stab.with_gpu(context.clone()),
    }
}

/// Resolved family plus acceleration for one user-level call. `build` is
/// cheap enough to call once per shot or per trajectory: a constructor, a
/// `Box::new`, and at most one `Arc` clone. All circuit analysis and every
/// driver VRAM query happen earlier, in [`resolve`].
#[derive(Clone)]
pub(in crate::sim) enum BackendPlan {
    ProductState,
    Sparse,
    TensorNetwork {
        tolerance: Option<f64>,
        tci: Option<crate::backend::tensornetwork::TciConfig>,
    },
    TensorNetworkBp {
        max_bond_dim: usize,
    },
    Factored,
    FactoredStabilizer,
    Mps {
        max_bond_dim: usize,
        /// When true, the caller proved no cut can exceed `max_bond_dim`, so the built
        /// backend disables SVD threshold truncation (`svd_epsilon = 0.0`) for zero loss.
        exact: bool,
    },
    Mpo {
        max_bond_dim: usize,
    },
    Camps {
        max_bond_dim: usize,
    },
    Stabilizer {
        accel: Accel,
        lazy: bool,
    },
    Statevector {
        accel: Accel,
    },
    RealStatevector {
        accel: Accel,
    },
    DensityMatrix {
        accel: Accel,
    },
    #[cfg(feature = "distributed")]
    Distributed(DistributedTarget),
}

/// True when two accelerator targets are the same device with the same failure
/// mode. A soft and a hard build of one context differ, because a device
/// allocation failure sends them to different places.
pub(in crate::sim) fn same_accel(a: &Accel, b: &Accel) -> bool {
    match (a, b) {
        (Accel::Cpu, Accel::Cpu) => true,
        #[cfg(feature = "gpu")]
        (
            Accel::Gpu {
                context: cx,
                soft: sx,
            },
            Accel::Gpu {
                context: cy,
                soft: sy,
            },
        ) => Arc::ptr_eq(cx, cy) && sx == sy,
        #[cfg(feature = "gpu")]
        _ => false,
    }
}

/// True when two plans build the same engine with the same settings, so one
/// backend can serve both.
///
/// Written out rather than derived because the distributed variant holds a
/// context that has no equality, and sharing a rank's backend across circuits
/// is not something this answers yes to.
pub(in crate::sim) fn same_plan(a: &BackendPlan, b: &BackendPlan) -> bool {
    match (a, b) {
        (BackendPlan::ProductState, BackendPlan::ProductState)
        | (BackendPlan::Sparse, BackendPlan::Sparse)
        | (BackendPlan::Factored, BackendPlan::Factored)
        | (BackendPlan::FactoredStabilizer, BackendPlan::FactoredStabilizer) => true,
        (
            BackendPlan::TensorNetwork {
                tolerance: x,
                tci: tx,
            },
            BackendPlan::TensorNetwork {
                tolerance: y,
                tci: ty,
            },
        ) => x == y && tx == ty,
        (
            BackendPlan::TensorNetworkBp { max_bond_dim: x },
            BackendPlan::TensorNetworkBp { max_bond_dim: y },
        ) => x == y,
        (
            BackendPlan::Mps {
                max_bond_dim: x,
                exact: ex,
            },
            BackendPlan::Mps {
                max_bond_dim: y,
                exact: ey,
            },
        ) => x == y && ex == ey,
        (BackendPlan::Mpo { max_bond_dim: x }, BackendPlan::Mpo { max_bond_dim: y }) => x == y,
        (BackendPlan::Camps { max_bond_dim: x }, BackendPlan::Camps { max_bond_dim: y }) => x == y,
        (
            BackendPlan::Stabilizer {
                accel: ax,
                lazy: lx,
            },
            BackendPlan::Stabilizer {
                accel: ay,
                lazy: ly,
            },
        ) => same_accel(ax, ay) && lx == ly,
        (BackendPlan::Statevector { accel: x }, BackendPlan::Statevector { accel: y })
        | (BackendPlan::RealStatevector { accel: x }, BackendPlan::RealStatevector { accel: y })
        | (BackendPlan::DensityMatrix { accel: x }, BackendPlan::DensityMatrix { accel: y }) => {
            same_accel(x, y)
        }
        _ => false,
    }
}

impl BackendPlan {
    pub(in crate::sim) fn supports_native_sampling(&self) -> bool {
        match self {
            Self::ProductState
            | Self::Sparse
            | Self::TensorNetwork { .. }
            | Self::TensorNetworkBp { .. }
            | Self::Factored
            | Self::Mps { .. }
            | Self::Mpo { .. }
            | Self::Camps { .. }
            | Self::RealStatevector { .. } => true,
            #[cfg(feature = "distributed")]
            Self::Distributed(_) => true,
            _ => false,
        }
    }

    /// Engine this plan builds, for a shot request that runs the plan zero
    /// times and so has no backend to read provenance off.
    pub(in crate::sim) fn resolved(&self) -> ResolvedBackend {
        match self {
            BackendPlan::ProductState => ResolvedBackend::ProductState,
            BackendPlan::Sparse => ResolvedBackend::Sparse,
            BackendPlan::TensorNetwork { .. } => ResolvedBackend::TensorNetwork,
            BackendPlan::TensorNetworkBp { .. } => ResolvedBackend::TensorNetworkBp,
            BackendPlan::Factored => ResolvedBackend::Factored,
            BackendPlan::FactoredStabilizer => ResolvedBackend::FactoredStabilizer,
            BackendPlan::Mps { .. } => ResolvedBackend::Mps,
            BackendPlan::Mpo { .. } => ResolvedBackend::Mpo,
            BackendPlan::Camps { .. } => ResolvedBackend::Camps,
            BackendPlan::Stabilizer { .. } => ResolvedBackend::Stabilizer,
            BackendPlan::Statevector { .. } => ResolvedBackend::Statevector,
            BackendPlan::RealStatevector { .. } => ResolvedBackend::RealStatevector,
            BackendPlan::DensityMatrix { .. } => ResolvedBackend::DensityMatrix,
            #[cfg(feature = "distributed")]
            BackendPlan::Distributed(_) => ResolvedBackend::Distributed,
        }
    }

    pub(in crate::sim) fn build(
        &self,
        seed: u64,
        limits: &ResolvedLimits,
    ) -> Box<dyn Backend + Send> {
        self.build_in_order(seed, limits, None)
    }

    /// Chain order the trajectories of `circuit` run in, to compute once per plan and hand
    /// to [`BackendPlan::build_in_order`]. `None` off the MPS and when the native order
    /// stands. Trajectories apply gates singly, so the backend cannot recover it itself.
    pub(in crate::sim) fn trajectory_site_order(
        &self,
        circuit: &Circuit,
    ) -> Option<Arc<LinearOrder1d>> {
        if !matches!(self, BackendPlan::Mps { .. }) {
            return None;
        }
        crate::circuit::reorder::recover_1d_order(circuit.num_qubits, &circuit.instructions, None)
            .map(Arc::new)
    }

    /// [`BackendPlan::build`] with an MPS whose chain starts in `site_order`.
    pub(in crate::sim) fn build_in_order(
        &self,
        seed: u64,
        limits: &ResolvedLimits,
        site_order: Option<&Arc<LinearOrder1d>>,
    ) -> Box<dyn Backend + Send> {
        match self {
            BackendPlan::ProductState => Box::new(ProductStateBackend::with_limits(seed, limits)),
            BackendPlan::Sparse => Box::new(SparseBackend::with_limits(seed, limits)),
            BackendPlan::TensorNetwork { tolerance, tci } => match tci {
                Some(config) => {
                    Box::new(TensorNetworkBackend::with_tci_limits(seed, *config, limits))
                }
                None => Box::new(TensorNetworkBackend::with_limits(seed, *tolerance, limits)),
            },
            BackendPlan::TensorNetworkBp { max_bond_dim } => Box::new(
                TensorNetworkBpBackend::with_limits(seed, *max_bond_dim, limits),
            ),
            BackendPlan::Factored => Box::new(
                crate::backend::factored::FactoredBackend::with_limits(seed, limits),
            ),
            BackendPlan::FactoredStabilizer => Box::new(
                crate::backend::factored_stabilizer::FactoredStabilizerBackend::with_limits(
                    seed, limits,
                ),
            ),
            BackendPlan::Mps {
                max_bond_dim,
                exact,
            } => {
                let mut mps = MpsBackend::with_limits(seed, *max_bond_dim, limits);
                if *exact {
                    mps.set_svd_epsilon(0.0);
                }
                if let Some(order) = site_order {
                    mps.set_site_order(order.clone());
                }
                Box::new(mps)
            }
            BackendPlan::Mpo { max_bond_dim } => Box::new(
                crate::backend::mpo::MpoBackend::with_limits(seed, *max_bond_dim, limits),
            ),
            BackendPlan::Camps { max_bond_dim } => {
                Box::new(CampsBackend::with_limits(seed, *max_bond_dim, limits))
            }
            BackendPlan::Stabilizer { accel, lazy } => {
                Box::new(build_stabilizer(accel, *lazy, seed, limits))
            }
            BackendPlan::Statevector { accel } => Box::new(build_statevector(accel, seed, limits)),
            BackendPlan::RealStatevector { accel } => {
                Box::new(build_real_statevector(accel, seed, limits))
            }
            BackendPlan::DensityMatrix { accel } => {
                Box::new(build_density_matrix(accel, seed, limits))
            }
            #[cfg(feature = "distributed")]
            BackendPlan::Distributed(target) => Box::new(target.build(seed, limits)),
        }
    }

    /// Ask the backend this plan builds, built without state, whether it runs a
    /// two-qubit Kraus branch.
    pub(in crate::sim) fn supports_two_qubit_kraus(&self, limits: &ResolvedLimits) -> bool {
        self.build(0, limits).supports_two_qubit_kraus()
    }

    pub(in crate::sim) fn is_host_statevector(&self) -> bool {
        matches!(self, BackendPlan::Statevector { accel: Accel::Cpu })
    }

    pub(in crate::sim) fn host_stabilizer_lazy(&self) -> Option<bool> {
        match self {
            BackendPlan::Stabilizer {
                accel: Accel::Cpu,
                lazy,
            } => Some(*lazy),
            _ => None,
        }
    }

    pub(in crate::sim) fn is_gpu(&self) -> bool {
        match self {
            BackendPlan::Stabilizer { accel, .. }
            | BackendPlan::Statevector { accel }
            | BackendPlan::RealStatevector { accel }
            | BackendPlan::DensityMatrix { accel } => !matches!(accel, Accel::Cpu),
            #[cfg(all(feature = "distributed", feature = "gpu"))]
            BackendPlan::Distributed(target) => target.is_gpu(),
            _ => false,
        }
    }

    #[cfg(test)]
    pub(in crate::sim) fn family(&self) -> Family {
        match self {
            BackendPlan::ProductState => Family::ProductState,
            BackendPlan::Sparse => Family::Sparse,
            BackendPlan::TensorNetwork { .. } => Family::TensorNetwork,
            BackendPlan::TensorNetworkBp { .. } => Family::TensorNetwork,
            BackendPlan::Factored => Family::Factored,
            BackendPlan::FactoredStabilizer => Family::FactoredStabilizer,
            BackendPlan::Mps { .. } | BackendPlan::Camps { .. } => Family::Mps,
            BackendPlan::Mpo { .. } => Family::DensityMatrix,
            BackendPlan::Stabilizer { .. } => Family::Stabilizer,
            BackendPlan::Statevector { .. } => Family::Statevector,
            BackendPlan::RealStatevector { .. } => Family::RealStatevector,
            BackendPlan::DensityMatrix { .. } => Family::DensityMatrix,
            #[cfg(feature = "distributed")]
            BackendPlan::Distributed(_) => Family::Statevector,
        }
    }

    #[cfg(test)]
    pub(in crate::sim) fn accel(&self) -> &Accel {
        match self {
            BackendPlan::Stabilizer { accel, .. }
            | BackendPlan::Statevector { accel }
            | BackendPlan::RealStatevector { accel }
            | BackendPlan::DensityMatrix { accel } => accel,
            _ => &Accel::Cpu,
        }
    }
}
