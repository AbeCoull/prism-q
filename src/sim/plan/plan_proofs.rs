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

#[cfg(test)]
fn non_float_kind_from_code(code: u8) -> BackendKind {
    match code % 10 {
        0 => BackendKind::Auto,
        1 => BackendKind::Statevector,
        2 => BackendKind::Stabilizer,
        3 => BackendKind::Sparse,
        4 => BackendKind::Mps { max_bond_dim: 8 },
        5 => BackendKind::Mpo { max_bond_dim: 8 },
        6 => BackendKind::Camps { max_bond_dim: 8 },
        7 => BackendKind::ProductState,
        8 => BackendKind::Factored,
        _ => BackendKind::DensityMatrix,
    }
}

#[cfg(kani)]
fn unit_kind_from_code(code: u8) -> BackendKind {
    match code % 5 {
        0 => BackendKind::Auto,
        1 => BackendKind::Statevector,
        2 => BackendKind::Stabilizer,
        3 => BackendKind::Sparse,
        _ => BackendKind::DensityMatrix,
    }
}

#[cfg(test)]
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

#[cfg(kani)]
fn small_plan_from_code(code: u8) -> BackendPlan {
    match code % 5 {
        0 => BackendPlan::Statevector { accel: Accel::Cpu },
        1 => BackendPlan::Stabilizer {
            accel: Accel::Cpu,
            lazy: (code & 8) != 0,
        },
        2 => BackendPlan::Sparse,
        3 => BackendPlan::Mps {
            max_bond_dim: 8,
            exact: (code & 8) != 0,
        },
        _ => BackendPlan::DensityMatrix { accel: Accel::Cpu },
    }
}

fn check_reject_if_inexact(require_exact: bool, kind: &BackendKind, exactness: PlannedExactness) {
    let res = reject_if_inexact(require_exact, kind, || (ResolvedBackend::Mps, exactness));
    if !require_exact {
        assert!(res.is_ok());
    } else {
        assert_eq!(res.is_ok(), exactness == PlannedExactness::Exact);
    }
}

#[cfg(test)]
fn check_same_plan_equivalence(a: &BackendPlan, b: &BackendPlan, c: &BackendPlan) {
    assert!(same_plan(a, a));
    assert_eq!(same_plan(a, b), same_plan(b, a));
    if same_plan(a, b) && same_plan(b, c) {
        assert!(same_plan(a, c));
    }
    if same_plan(a, b) {
        assert_eq!(a.resolved(), b.resolved());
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

    #[kani::proof]
    #[kani::unwind(8)]
    fn plan_reject_if_inexact_enforces_require_exact() {
        let require_exact: bool = kani::any();
        let kind = if kani::any() {
            BackendKind::Auto
        } else {
            BackendKind::Mps { max_bond_dim: 8 }
        };
        let exactness = exactness_from_code(kani::any());
        check_reject_if_inexact(require_exact, &kind, exactness);
    }

    #[kani::proof]
    fn plan_same_plan_equivalence_and_resolved_agreement() {
        let a = small_plan_from_code(kani::any());
        let b = small_plan_from_code(kani::any());
        assert!(same_plan(&a, &a));
        assert_eq!(same_plan(&a, &b), same_plan(&b, &a));
        if same_plan(&a, &b) {
            assert_eq!(a.resolved(), b.resolved());
        }
    }

    #[kani::proof]
    #[kani::unwind(16)]
    fn plan_initial_state_exclusivity() {
        let kind = unit_kind_from_code(kani::any());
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

    #[test]
    fn plan_dispatch_proof_invariants() {
        for req in [false, true] {
            for kc in 0..10u8 {
                let kind = non_float_kind_from_code(kc);
                for ec in 0..12u8 {
                    check_reject_if_inexact(req, &kind, exactness_from_code(ec));
                }
                check_initial_state_exclusivity(&kind, 4);
            }
        }
        for ac in 0..18u8 {
            let a = plan_from_code(ac);
            for bc in 0..18u8 {
                let b = plan_from_code(bc);
                check_same_plan_equivalence(&a, &b, &plan_from_code(ac ^ bc));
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
