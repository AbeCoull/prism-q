//! The scalar network's light cone against the statevector and the touch-only cone.

use num_complex::Complex64;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

#[cfg(feature = "parallel")]
use super::expectation::{Draft, MIN_PAR_PLAN_WORK, settle_drafts};
use super::expectation::{
    ScalarExpectationNetwork, expectation_zero_state, plan_bounded_expectations, plan_expectations,
};
use crate::backend::Backend;
use crate::backend::statevector::StatevectorBackend;
use crate::circuit::Circuit;
use crate::error::PrismError;
use crate::gates::{BatchRzzData, Gate, McuData};
use crate::limits::ResolvedLimits;
use crate::pauli::{PauliAxis, PauliTerm};

const EPS: f64 = 1e-10;

fn statevector_values(circuit: &Circuit, observables: &[Vec<PauliTerm>]) -> Vec<f64> {
    let mut sv = StatevectorBackend::new(42);
    sv.init(circuit.num_qubits, 0).unwrap();
    sv.apply_instructions(&circuit.instructions).unwrap();
    sv.pauli_expectations(observables).unwrap()
}

fn assert_every_entry_point_matches(
    circuit: &Circuit,
    observables: &[Vec<PauliTerm>],
    label: &str,
) {
    let limits = ResolvedLimits::process_default();
    let expected = statevector_values(circuit, observables);
    let explicit = plan_expectations(circuit, observables, &limits)
        .unwrap()
        .contract(&limits)
        .unwrap();
    let bounded = plan_bounded_expectations(circuit, observables, usize::MAX, usize::MAX)
        .unwrap()
        .unwrap()
        .contract(&limits)
        .unwrap();
    for (i, observable) in observables.iter().enumerate() {
        let single = expectation_zero_state(circuit, observable, &limits).unwrap();
        for (entry, got) in [
            ("single", single),
            ("explicit", explicit[i]),
            ("bounded", bounded[i]),
        ] {
            assert!(
                (got - expected[i]).abs() < EPS,
                "{label} {entry} {observable:?}: {got} vs {}",
                expected[i]
            );
        }
    }
}

fn unitary_2x2(rng: &mut ChaCha8Rng) -> [[Complex64; 2]; 2] {
    let (a, b): (f64, f64) = (rng.random(), rng.random());
    let ry = Gate::Ry(a * 6.0).matrix_2x2();
    let phase = Complex64::from_polar(1.0, b * 6.0);
    [ry[0], [phase * ry[1][0], phase * ry[1][1]]]
}

fn random_gate(circuit: &mut Circuit, rng: &mut ChaCha8Rng) {
    let n = circuit.num_qubits;
    let a = rng.random_range(0..n);
    let b = (a + rng.random_range(1..n)) % n;
    let c = (0..n).find(|q| ![a, b].contains(q)).unwrap();
    let theta = rng.random::<f64>() * 6.0;
    let diagonal = Gate::P(theta).matrix_2x2();
    match rng.random_range(0..22) {
        0 => circuit.add_gate(Gate::H, &[a]),
        1 => circuit.add_gate(Gate::S, &[a]),
        2 => circuit.add_gate(Gate::SX, &[a]),
        3 => circuit.add_gate(Gate::T, &[a]),
        4 => circuit.add_gate(Gate::Rx(theta), &[a]),
        5 => circuit.add_gate(Gate::Ry(theta), &[a]),
        6 => circuit.add_gate(Gate::Rz(theta), &[a]),
        7 => circuit.add_gate(Gate::X, &[a]),
        8 => circuit.add_gate(Gate::Y, &[a]),
        9 => circuit.add_gate(Gate::Fused(Box::new(unitary_2x2(rng))), &[a]),
        10 | 11 => circuit.add_gate(Gate::Cx, &[a, b]),
        12 => circuit.add_gate(Gate::Cz, &[a, b]),
        13 => circuit.add_gate(Gate::Swap, &[a, b]),
        14 | 15 => circuit.add_gate(Gate::Rzz(theta), &[a, b]),
        16 => circuit.add_gate(Gate::Cu(Box::new(diagonal)), &[a, b]),
        17 => circuit.add_gate(Gate::Cu(Box::new(unitary_2x2(rng))), &[a, b]),
        18 => circuit.add_gate(Gate::Mcu(Box::new(McuData::new(diagonal, 2))), &[a, b, c]),
        19 => circuit.add_gate(
            Gate::Mcu(Box::new(McuData::new(unitary_2x2(rng), 2))),
            &[a, b, c],
        ),
        20 => circuit.add_gate(
            Gate::BatchRzz(Box::new(BatchRzzData::new(vec![
                (a, b, theta),
                (b, c, 0.4),
                (a, b, 0.9),
            ]))),
            &[a, b, c],
        ),
        _ => {
            circuit.add_pauli_rotation(theta, &[PauliTerm::x(a), PauliTerm::y(b), PauliTerm::z(c)])
        }
    }
}

#[test]
fn random_circuits_match_the_statevector_for_mixed_axes_on_shared_supports() {
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let axes = [PauliAxis::X, PauliAxis::Y, PauliAxis::Z];
    for case in 0..150 {
        let mut circuit = Circuit::new(5, 0);
        for _ in 0..rng.random_range(4..22) {
            random_gate(&mut circuit, &mut rng);
        }
        let a = rng.random_range(0..5);
        let b = (a + rng.random_range(1..5)) % 5;
        let mut observables: Vec<Vec<PauliTerm>> =
            axes.map(|axis| vec![PauliTerm::new(a, axis)]).to_vec();
        for _ in 0..3 {
            let (p, q) = (axes[rng.random_range(0..3)], axes[rng.random_range(0..3)]);
            observables.push(vec![PauliTerm::new(a, p), PauliTerm::new(b, q)]);
        }
        assert_every_entry_point_matches(&circuit, &observables, &format!("case {case}"));
        let fused = crate::circuit::fusion::fuse_circuit(&circuit, true);
        assert_every_entry_point_matches(&fused, &observables, &format!("fused case {case}"));
    }
}

// A cone that kept every gate it touches would run along each Rzz layer to the ends of
// the line. Dropping the edges that commute leaves one more neighbour a side per layer.
#[test]
fn diagonal_layers_that_commute_with_zz_never_enter_the_network() {
    let zz = [PauliTerm::z(50), PauliTerm::z(51)];
    for layers in 1..=3 {
        let mut circuit = Circuit::new(100, 0);
        for q in 0..100 {
            circuit.add_gate(Gate::H, &[q]);
        }
        let qaoa = crate::circuits::qaoa_circuit(100, layers, 42);
        circuit.instructions.extend(qaoa.instructions);
        for q in 0..99 {
            circuit.add_gate(Gate::Rzz(0.3), &[q, q + 1]);
        }
        let network = ScalarExpectationNetwork::for_observable(&circuit, &zz).unwrap();
        let live = network
            .ket_legs
            .iter()
            .filter(|&&leg| leg != usize::MAX)
            .count();
        assert_eq!(live, 2 + 2 * layers, "{layers} layers");
    }
}

#[test]
fn an_observable_the_whole_circuit_commutes_with_needs_no_gate() {
    let mut circuit = Circuit::new(4, 0);
    circuit.add_gate(Gate::Cz, &[0, 1]);
    circuit.add_gate(Gate::Cx, &[1, 2]);
    circuit.add_gate(Gate::Rzz(0.7), &[1, 3]);
    let observables = [vec![PauliTerm::z(1)], vec![PauliTerm::x(1)]];
    let network = ScalarExpectationNetwork::for_observable(&circuit, &observables[0]).unwrap();
    assert_eq!(network.tensors.len(), 3, "ket, bra and Z on qubit 1");
    assert_every_entry_point_matches(&circuit, &observables, "commuting");
}

#[test]
fn malformed_gates_return_typed_errors() {
    let limits = ResolvedLimits::process_default();
    let observable = [PauliTerm::x(0)];
    let malformed = |gate: Gate, targets: &[usize]| {
        let mut circuit = Circuit::new(2, 0);
        circuit
            .instructions
            .push(crate::circuit::Instruction::Gate {
                gate,
                targets: targets.iter().copied().collect(),
            });
        expectation_zero_state(&circuit, &observable, &limits).unwrap_err()
    };
    assert!(matches!(
        malformed(Gate::Cx, &[0]),
        PrismError::GateArity { .. }
    ));
    assert!(matches!(
        malformed(Gate::Cx, &[0, 7]),
        PrismError::InvalidQubit { index: 7, .. }
    ));
}

#[cfg(feature = "parallel")]
pub(super) fn on_threads<R: Send>(threads: usize, f: impl FnOnce() -> R + Send) -> R {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
        .install(f)
}

/// Locals, repeated supports, an identity, long-range pairs and one string of `wide` Zs.
#[cfg(feature = "parallel")]
fn mixed_observables(n: usize, wide: usize) -> Vec<Vec<PauliTerm>> {
    let mut observables: Vec<Vec<PauliTerm>> = (0..n).map(|q| vec![PauliTerm::z(q)]).collect();
    observables.extend((0..n).step_by(5).map(|q| vec![PauliTerm::x(q)]));
    observables.push(Vec::new());
    observables.extend((0..n / 2).map(|q| vec![PauliTerm::z(q), PauliTerm::y(q + n / 2)]));
    observables.push((0..wide).map(PauliTerm::z).collect());
    observables.push(vec![PauliTerm::z(0)]);
    observables
}

#[cfg(feature = "parallel")]
#[test]
fn observable_sets_are_bit_identical_at_every_thread_count() {
    let limits = ResolvedLimits::process_default();
    for (n, depth, wide) in [
        (12, 14, 12),
        (63, 6, 63),
        (64, 6, 64),
        (65, 6, 65),
        (24, 14, 2),
    ] {
        let circuit = crate::circuits::brickwork_circuit(n, depth, 42);
        let observables = mixed_observables(n, wide);
        assert!(n * circuit.instructions.len() >= MIN_PAR_PLAN_WORK);
        let explicit = || {
            plan_expectations(&circuit, &observables, &limits)
                .unwrap()
                .contract(&limits)
                .unwrap()
        };
        // Products from 2^20 elements can round differently under parallel kernels.
        let bounded = || {
            plan_bounded_expectations(&circuit, &observables, 1 << 19, usize::MAX)
                .map(|planned| planned.unwrap().contract(&limits).unwrap())
        };
        let serial = crate::backend::with_serial_kernels(|| (explicit(), bounded()));
        for (i, observable) in observables.iter().enumerate() {
            let single = expectation_zero_state(&circuit, observable, &limits).unwrap();
            assert!((serial.0[i] - single).abs() < 1e-12, "{n} {observable:?}");
            if let Some(bounded) = &serial.1 {
                assert!((bounded[i] - single).abs() < 1e-12, "{n} {observable:?}");
            }
        }
        for threads in [1, 3, 8, 24] {
            let got = on_threads(threads, || (explicit(), bounded()));
            assert_eq!(got, serial, "{n} qubits on {threads} threads");
        }
    }
}

#[cfg(feature = "parallel")]
#[test]
fn contested_drafts_settle_to_the_same_plans_side_by_side() {
    let circuit = crate::circuits::hardware_efficient_ansatz(60, 6, 0xDEAD_BEEF);
    let settled = || {
        let drafts: Vec<_> = (24..28)
            .map(|q| {
                let terms = [PauliTerm::z(q)];
                let network = ScalarExpectationNetwork::for_observable(&circuit, &terms).unwrap();
                Draft::new(network, q, || Ok(None)).unwrap()
            })
            .collect();
        assert!(drafts.iter().all(|d| matches!(d, Draft::Contested(..))));
        let plans = settle_drafts(drafts).into_iter();
        plans
            .map(|(_, q, plan)| (q, plan.pairs, plan.peak, plan.total))
            .collect::<Vec<_>>()
    };
    let serial = crate::backend::with_serial_kernels(settled);
    for threads in [1, 3, 8] {
        assert_eq!(on_threads(threads, settled), serial, "{threads} threads");
    }
}

#[cfg(feature = "parallel")]
#[test]
fn bounded_budget_declines_at_the_same_total_on_every_thread_count() {
    let circuit = crate::circuits::brickwork_circuit(64, 4, 42);
    let observables = mixed_observables(64, 64);
    let accepts = |budget: usize| {
        plan_bounded_expectations(&circuit, &observables, usize::MAX, budget).is_some()
    };
    let (mut low, mut high) = (0usize, 1 << 24);
    assert!(accepts(high));
    crate::backend::with_serial_kernels(|| {
        while low + 1 < high {
            let mid = low.midpoint(high);
            if accepts(mid) {
                high = mid;
            } else {
                low = mid;
            }
        }
    });
    for threads in [1, 3, 8, 24] {
        assert!(on_threads(threads, || accepts(high)));
        assert!(!on_threads(threads, || accepts(high - 1)));
    }
}
