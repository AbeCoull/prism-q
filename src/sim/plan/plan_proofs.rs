//! Kani proofs and unit tests for simulation plan, exactness enforcement, and dispatch contracts.

use super::caps::estimate_buffers;
use super::{MemoryEstimateKind, Plan, PlannedExactness, Query};
use crate::circuit::Circuit;
use crate::limits::{Limits, ResolvedLimits};
use crate::metadata::{ResolvedBackend, RouteRule};
use crate::sim::StartState;
use crate::sim::dispatch::{
    Accel, BackendKind, BackendPlan, initial_state_plan, same_plan, statevector_work,
};
use crate::sim::request_route::reject_if_inexact;

fn exactness_from_code(code: u8) -> PlannedExactness {
    match code % 3 {
        0 => PlannedExactness::Exact,
        1 => PlannedExactness::Approximate {
            bound_reported: (code & 4) != 0,
        },
        _ => PlannedExactness::Estimated {
            samples: (code as usize) + 1,
        },
    }
}

fn non_float_kind_from_code(code: u8) -> BackendKind {
    match code % 11 {
        0 => BackendKind::Auto,
        1 => BackendKind::Statevector,
        2 => BackendKind::Stabilizer,
        3 => BackendKind::Sparse,
        4 => BackendKind::Mps { max_bond_dim: 8 },
        5 => BackendKind::Mpo { max_bond_dim: 8 },
        6 => BackendKind::Camps { max_bond_dim: 8 },
        7 => BackendKind::ProductState,
        8 => BackendKind::Factored,
        9 => BackendKind::FermionicGaussian { max_rank: 8 },
        _ => BackendKind::DensityMatrix,
    }
}

fn plan_from_code(code: u8) -> BackendPlan {
    match code % 9 {
        0 => BackendPlan::Statevector { accel: Accel::Cpu },
        1 => BackendPlan::Stabilizer {
            accel: Accel::Cpu,
            lazy: (code & 16) != 0,
        },
        2 => BackendPlan::Sparse,
        3 => BackendPlan::Mps {
            max_bond_dim: 8,
            exact: (code & 16) != 0,
        },
        4 => BackendPlan::Mpo { max_bond_dim: 8 },
        5 => BackendPlan::Camps { max_bond_dim: 8 },
        6 => BackendPlan::ProductState,
        7 => BackendPlan::Factored,
        _ => BackendPlan::DensityMatrix { accel: Accel::Cpu },
    }
}

fn check_reject_if_inexact(
    require_exact: bool,
    kind: &BackendKind,
    backend: ResolvedBackend,
    exactness: PlannedExactness,
) {
    let res = reject_if_inexact(require_exact, kind, || (backend, exactness));
    if !require_exact {
        assert!(res.is_ok());
    } else {
        assert_eq!(res.is_ok(), exactness == PlannedExactness::Exact);
    }
}

fn check_same_plan_equivalence(a: &BackendPlan, b: &BackendPlan, c: &BackendPlan) {
    assert!(same_plan(a, a));
    assert_eq!(same_plan(a, b), same_plan(b, a));
    if same_plan(a, b) && same_plan(b, c) {
        assert!(same_plan(a, c));
    }
    if same_plan(a, b) {
        let ra = a.resolved();
        let rb = b.resolved();
        assert!(!matches!(ra, ResolvedBackend::Other(_)));
        assert!(!matches!(rb, ResolvedBackend::Other(_)));
        assert!(std::mem::discriminant(&ra) == std::mem::discriminant(&rb));
    }
}

fn check_initial_state_exclusivity(kind: &BackendKind, num_qubits: usize) {
    let limits = ResolvedLimits::from_budget(None, &Limits::new());
    let dm_res = initial_state_plan(kind, num_qubits, StartState::DensityMatrix(&[]), &limits);
    match kind {
        BackendKind::DensityMatrix => {
            assert!(matches!(dm_res, Ok(BackendPlan::DensityMatrix { .. })));
        }
        _ => assert!(dm_res.is_err()),
    }

    let sv_res = initial_state_plan(kind, num_qubits, StartState::Amplitudes(&[]), &limits);
    match kind {
        BackendKind::Auto | BackendKind::Statevector => {
            assert!(matches!(sv_res, Ok(BackendPlan::Statevector { .. })));
        }
        BackendKind::DensityMatrix => {
            assert!(matches!(sv_res, Ok(BackendPlan::DensityMatrix { .. })));
        }
        _ => assert!(sv_res.is_err()),
    }
}

fn check_estimate_buffers_sound(num_qubits: usize, noisy: bool) {
    let circuit = Circuit::new(num_qubits, num_qubits);
    let plan = Plan::new(ResolvedBackend::Statevector, RouteRule::ExplicitBackend);
    let est = estimate_buffers(&plan, &circuit, Query::Run, noisy);
    if noisy {
        assert_eq!(est.kind, MemoryEstimateKind::Unknown);
        assert_eq!(est.bytes, None);
    } else if est.kind == MemoryEstimateKind::Unknown {
        assert_eq!(est.bytes, None);
    } else {
        assert!(est.bytes.is_some());
    }
}

#[cfg(kani)]
mod proofs {
    use super::*;

    fn stub_approximation_name(_kind: &BackendKind, _backend: ResolvedBackend) -> String {
        String::new()
    }

    fn stub_reject_predicted_route(engine: Option<&str>) -> crate::error::Result<()> {
        match engine {
            Some(_) => Err(crate::error::PrismError::IncompatibleBackend {
                backend: String::new(),
                reason: String::new(),
            }),
            None => Ok(()),
        }
    }

    fn stub_incompatible_initial_state_error(
        _kind: &BackendKind,
        _reason: &'static str,
    ) -> crate::error::PrismError {
        crate::error::PrismError::IncompatibleBackend {
            backend: String::new(),
            reason: String::new(),
        }
    }

    #[kani::proof]
    #[kani::stub(crate::sim::request_route::approximation_name, stub_approximation_name)]
    #[kani::stub(crate::sim::run::reject_predicted_route, stub_reject_predicted_route)]
    fn plan_reject_if_inexact_enforces_require_exact() {
        let require_exact: bool = kani::any();
        let kind = non_float_kind_from_code(kani::any());
        let exactness = exactness_from_code(kani::any());
        check_reject_if_inexact(require_exact, &kind, ResolvedBackend::Mps, exactness);
    }

    #[kani::proof]
    fn plan_same_plan_equivalence_and_resolved_agreement() {
        let a = plan_from_code(kani::any());
        let b = plan_from_code(kani::any());
        let c = plan_from_code(kani::any());
        check_same_plan_equivalence(&a, &b, &c);
    }

    #[kani::proof]
    #[kani::stub(
        crate::sim::dispatch::incompatible_initial_state_error,
        stub_incompatible_initial_state_error
    )]
    fn plan_initial_state_exclusivity() {
        let kind = non_float_kind_from_code(kani::any());
        let num_qubits: usize = kani::any();
        kani::assume((1..=8).contains(&num_qubits));
        check_initial_state_exclusivity(&kind, num_qubits);
    }

    #[kani::proof]
    fn plan_statevector_work_no_overflow() {
        let instructions: usize = kani::any();
        let width: usize = kani::any();
        kani::assume(width <= 64);
        let work = statevector_work(instructions, width);
        if instructions == 0 {
            assert_eq!(work, 0);
        } else if width >= usize::BITS as usize {
            assert_eq!(work, usize::MAX);
        }
    }

    #[kani::proof]
    #[kani::unwind(6)]
    fn plan_estimate_buffers_no_overflow_and_unknown_soundness() {
        let num_qubits: usize = kani::any();
        let noisy: bool = kani::any();
        kani::assume(num_qubits <= 128);
        check_estimate_buffers_sound(num_qubits, noisy);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::SpdTruncation;

    fn assert_backend_kind_exhaustive(kind: &BackendKind) {
        match kind {
            BackendKind::Auto
            | BackendKind::Statevector
            | BackendKind::Stabilizer
            | BackendKind::Sparse
            | BackendKind::Mps { .. }
            | BackendKind::Mpo { .. }
            | BackendKind::Camps { .. }
            | BackendKind::ProductState
            | BackendKind::TensorNetwork
            | BackendKind::TensorNetworkBounded { .. }
            | BackendKind::TensorNetworkTci { .. }
            | BackendKind::TensorNetworkBp { .. }
            | BackendKind::Factored
            | BackendKind::StabilizerRank
            | BackendKind::FermionicGaussian { .. }
            | BackendKind::FactoredStabilizer
            | BackendKind::DensityMatrix
            | BackendKind::StochasticPauli { .. }
            | BackendKind::DeterministicPauli { .. }
            | BackendKind::PauliPath { .. } => {}
            #[cfg(feature = "gpu")]
            BackendKind::AutoGpu { .. }
            | BackendKind::StatevectorGpu { .. }
            | BackendKind::DensityMatrixGpu { .. }
            | BackendKind::StabilizerGpu { .. } => {}
            #[cfg(feature = "distributed")]
            BackendKind::StatevectorDistributed { .. } => {}
            #[cfg(all(feature = "distributed", feature = "gpu"))]
            BackendKind::StatevectorDistributedGpu { .. } => {}
        }
    }

    fn assert_backend_plan_exhaustive(plan: &BackendPlan) {
        match plan {
            BackendPlan::ProductState
            | BackendPlan::Sparse
            | BackendPlan::TensorNetwork { .. }
            | BackendPlan::TensorNetworkBp { .. }
            | BackendPlan::Factored
            | BackendPlan::FactoredStabilizer
            | BackendPlan::Mps { .. }
            | BackendPlan::Mpo { .. }
            | BackendPlan::Camps { .. }
            | BackendPlan::Stabilizer { .. }
            | BackendPlan::Statevector { .. }
            | BackendPlan::RealStatevector { .. }
            | BackendPlan::DensityMatrix { .. } => {}
            #[cfg(feature = "distributed")]
            BackendPlan::Distributed(_) => {}
        }
    }

    fn assert_resolved_backend_exhaustive(backend: ResolvedBackend) {
        match backend {
            ResolvedBackend::ProductState
            | ResolvedBackend::Stabilizer
            | ResolvedBackend::FactoredStabilizer
            | ResolvedBackend::Sparse
            | ResolvedBackend::Mps
            | ResolvedBackend::Mpo
            | ResolvedBackend::Camps
            | ResolvedBackend::Factored
            | ResolvedBackend::TensorNetwork
            | ResolvedBackend::TensorNetworkBp
            | ResolvedBackend::Statevector
            | ResolvedBackend::RealStatevector
            | ResolvedBackend::CubicPhase
            | ResolvedBackend::OrbitQuotient
            | ResolvedBackend::DensityMatrix
            | ResolvedBackend::Distributed
            | ResolvedBackend::StabilizerRank
            | ResolvedBackend::FermionicGaussian
            | ResolvedBackend::StochasticPauli
            | ResolvedBackend::DeterministicPauli
            | ResolvedBackend::PauliPath
            | ResolvedBackend::CompiledStabilizer
            | ResolvedBackend::Decomposed
            | ResolvedBackend::Other(_) => {}
        }
    }

    #[test]
    fn plan_dispatch_proof_invariants() {
        let all_kinds = [
            BackendKind::Auto,
            BackendKind::Statevector,
            BackendKind::Stabilizer,
            BackendKind::Sparse,
            BackendKind::Mps { max_bond_dim: 8 },
            BackendKind::Mpo { max_bond_dim: 8 },
            BackendKind::Camps { max_bond_dim: 8 },
            BackendKind::ProductState,
            BackendKind::TensorNetwork,
            BackendKind::TensorNetworkBounded { tolerance: 1e-6 },
            BackendKind::TensorNetworkTci {
                max_bond_dim: 16,
                tolerance: 1e-4,
            },
            BackendKind::TensorNetworkBp { max_bond_dim: 8 },
            BackendKind::Factored,
            BackendKind::StabilizerRank,
            BackendKind::FermionicGaussian { max_rank: 16 },
            BackendKind::FactoredStabilizer,
            BackendKind::DensityMatrix,
            BackendKind::StochasticPauli { num_samples: 64 },
            BackendKind::DeterministicPauli {
                truncation: SpdTruncation::Threshold {
                    epsilon: 1e-4,
                    max_terms: 1024,
                },
            },
            BackendKind::PauliPath {
                epsilon: 1e-4,
                max_terms: 1024,
            },
        ];
        let all_resolved = [
            ResolvedBackend::ProductState,
            ResolvedBackend::Stabilizer,
            ResolvedBackend::FactoredStabilizer,
            ResolvedBackend::Sparse,
            ResolvedBackend::Mps,
            ResolvedBackend::Mpo,
            ResolvedBackend::Camps,
            ResolvedBackend::Factored,
            ResolvedBackend::TensorNetwork,
            ResolvedBackend::TensorNetworkBp,
            ResolvedBackend::Statevector,
            ResolvedBackend::RealStatevector,
            ResolvedBackend::CubicPhase,
            ResolvedBackend::OrbitQuotient,
            ResolvedBackend::DensityMatrix,
            ResolvedBackend::Distributed,
            ResolvedBackend::StabilizerRank,
            ResolvedBackend::FermionicGaussian,
            ResolvedBackend::StochasticPauli,
            ResolvedBackend::DeterministicPauli,
            ResolvedBackend::PauliPath,
            ResolvedBackend::CompiledStabilizer,
            ResolvedBackend::Decomposed,
            ResolvedBackend::Other("custom"),
        ];
        let all_exactness = [
            PlannedExactness::Exact,
            PlannedExactness::Approximate {
                bound_reported: false,
            },
            PlannedExactness::Approximate {
                bound_reported: true,
            },
            PlannedExactness::Estimated { samples: 0 },
            PlannedExactness::Estimated { samples: 1 },
            PlannedExactness::Estimated {
                samples: usize::MAX,
            },
        ];
        for kind in &all_kinds {
            assert_backend_kind_exhaustive(kind);
            check_initial_state_exclusivity(kind, 4);
            for &backend in &all_resolved {
                assert_resolved_backend_exhaustive(backend);
                for &exactness in &all_exactness {
                    check_reject_if_inexact(false, kind, backend, exactness);
                    check_reject_if_inexact(true, kind, backend, exactness);
                }
            }
        }

        // Cover all non-float Kani helper codes as well.
        for kc in 0..11u8 {
            check_initial_state_exclusivity(&non_float_kind_from_code(kc), 4);
            let _ = exactness_from_code(kc);
            let _ = plan_from_code(kc);
        }

        // Exhaustive 3-way reflexivity, symmetry, transitivity, and resolved agreement
        // over all 13 CPU BackendPlan variants (including distinct parameter payloads).
        let all_plans = [
            BackendPlan::ProductState,
            BackendPlan::Sparse,
            BackendPlan::TensorNetwork {
                tolerance: None,
                tci: None,
            },
            BackendPlan::TensorNetwork {
                tolerance: Some(1e-6),
                tci: None,
            },
            BackendPlan::TensorNetwork {
                tolerance: Some(1e-3),
                tci: None,
            },
            BackendPlan::TensorNetwork {
                tolerance: None,
                tci: Some(crate::backend::tensornetwork::TciConfig {
                    max_bond_dim: 16,
                    tolerance: 1e-4,
                }),
            },
            BackendPlan::TensorNetworkBp { max_bond_dim: 8 },
            BackendPlan::TensorNetworkBp { max_bond_dim: 16 },
            BackendPlan::Factored,
            BackendPlan::FactoredStabilizer,
            BackendPlan::Mps {
                max_bond_dim: 8,
                exact: false,
            },
            BackendPlan::Mps {
                max_bond_dim: 8,
                exact: true,
            },
            BackendPlan::Mps {
                max_bond_dim: 16,
                exact: false,
            },
            BackendPlan::Mpo { max_bond_dim: 8 },
            BackendPlan::Mpo { max_bond_dim: 16 },
            BackendPlan::Camps { max_bond_dim: 8 },
            BackendPlan::Stabilizer {
                accel: Accel::Cpu,
                lazy: false,
            },
            BackendPlan::Stabilizer {
                accel: Accel::Cpu,
                lazy: true,
            },
            BackendPlan::Statevector { accel: Accel::Cpu },
            BackendPlan::RealStatevector { accel: Accel::Cpu },
            BackendPlan::DensityMatrix { accel: Accel::Cpu },
        ];
        for a in &all_plans {
            assert_backend_plan_exhaustive(a);
            for b in &all_plans {
                for c in &all_plans {
                    check_same_plan_equivalence(a, b, c);
                }
            }
        }

        for w in [0usize, 1, 10, 62, 63, 64, 128, usize::MAX] {
            assert_eq!(statevector_work(0, w), 0);
            let _ = statevector_work(usize::MAX, w);
        }
        for q in [0usize, 1, 8, 24, 64, 128] {
            check_estimate_buffers_sound(q, false);
            check_estimate_buffers_sound(q, true);
        }
    }
}
