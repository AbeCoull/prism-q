use std::cmp::Reverse;

use super::expectation::{FUSED_PLAN_TOTAL, ScalarExpectationNetwork};
use super::expectation::{for_each_gate_tensor, observable_axes, pauli_tensor};
use super::plan::{
    PLANNER_CALLS, RESTART_PEAK_THRESHOLD, TensorMeta, contract_meta, contraction_result_size,
    plan_pairs, plan_with_restarts,
};
use super::slice::{CachedPlan, ContractionLimits, contract_cached};
use super::slice::{
    SLICE_SEARCHES, cached_plan, choose_slices, contract_slices, contract_within, kept_rank,
    pin_axes, preflight_peak, replay_plan, split_bond,
};
use super::tensor::{contract, transpose};
use super::*;
use crate::backend::Backend;
use crate::backend::BasisSamples;
use crate::backend::statevector::StatevectorBackend;
use crate::circuit::Circuit;
use crate::circuit::Instruction;
use crate::circuit::prepass::cone::ObservableCone;
use crate::gates::{Gate, MultiFusedData};
use crate::limits::LimitSource;
use crate::pauli::{PauliAxis, PauliTerm};
use crate::test_support::assert_probs_close;
use num_complex::Complex64;
use smallvec::SmallVec;

const EPS: f64 = 1e-10;

#[test]
fn test_init_zero_state() {
    let mut tn = TensorNetworkBackend::new(42);
    tn.init(3, 0).unwrap();
    let probs = tn.probabilities().unwrap();
    assert_eq!(probs.len(), 8);
    assert!((probs[0] - 1.0).abs() < EPS);
    for &p in &probs[1..] {
        assert!(p.abs() < EPS);
    }
}

#[test]
fn test_single_qubit_h() {
    let mut tn = TensorNetworkBackend::new(42);
    tn.init(1, 0).unwrap();
    tn.apply(&Instruction::Gate {
        gate: Gate::H,
        targets: smallvec::smallvec![0],
    })
    .unwrap();
    let probs = tn.probabilities().unwrap();
    assert!((probs[0] - 0.5).abs() < EPS);
    assert!((probs[1] - 0.5).abs() < EPS);
}

#[test]
fn test_single_qubit_x() {
    let mut tn = TensorNetworkBackend::new(42);
    tn.init(1, 0).unwrap();
    tn.apply(&Instruction::Gate {
        gate: Gate::X,
        targets: smallvec::smallvec![0],
    })
    .unwrap();
    let probs = tn.probabilities().unwrap();
    assert!(probs[0].abs() < EPS);
    assert!((probs[1] - 1.0).abs() < EPS);
}

#[test]
fn test_two_qubit_cx_bell() {
    let mut tn = TensorNetworkBackend::new(42);
    tn.init(2, 0).unwrap();
    tn.apply(&Instruction::Gate {
        gate: Gate::H,
        targets: smallvec::smallvec![0],
    })
    .unwrap();
    tn.apply(&Instruction::Gate {
        gate: Gate::Cx,
        targets: smallvec::smallvec![0, 1],
    })
    .unwrap();
    let probs = tn.probabilities().unwrap();
    assert!((probs[0] - 0.5).abs() < EPS);
    assert!(probs[1].abs() < EPS);
    assert!(probs[2].abs() < EPS);
    assert!((probs[3] - 0.5).abs() < EPS);
}

#[test]
fn test_parametric_rx() {
    let mut tn = TensorNetworkBackend::new(42);
    tn.init(1, 0).unwrap();
    tn.apply(&Instruction::Gate {
        gate: Gate::Rx(std::f64::consts::PI),
        targets: smallvec::smallvec![0],
    })
    .unwrap();
    let probs = tn.probabilities().unwrap();
    assert!(probs[0].abs() < EPS);
    assert!((probs[1] - 1.0).abs() < EPS);
}

#[test]
fn test_measure_deterministic() {
    let mut tn = TensorNetworkBackend::new(42);
    tn.init(1, 1).unwrap();
    tn.apply(&Instruction::Gate {
        gate: Gate::X,
        targets: smallvec::smallvec![0],
    })
    .unwrap();
    tn.apply(&Instruction::Measure {
        qubit: 0,
        classical_bit: 0,
    })
    .unwrap();
    assert!(tn.classical_results()[0]);
}

#[test]
fn test_measure_seeded() {
    let run = |seed| {
        let mut tn = TensorNetworkBackend::new(seed);
        tn.init(1, 1).unwrap();
        tn.apply(&Instruction::Gate {
            gate: Gate::H,
            targets: smallvec::smallvec![0],
        })
        .unwrap();
        tn.apply(&Instruction::Measure {
            qubit: 0,
            classical_bit: 0,
        })
        .unwrap();
        tn.classical_results()[0]
    };
    let r1 = run(42);
    let r2 = run(42);
    assert_eq!(r1, r2);
}

#[test]
fn test_fused_gate() {
    let ht_mat = crate::gates::mat_mul_2x2(&Gate::T.matrix_2x2(), &Gate::H.matrix_2x2());
    let mut tn_fused = TensorNetworkBackend::new(42);
    tn_fused.init(1, 0).unwrap();
    tn_fused
        .apply(&Instruction::Gate {
            gate: Gate::Fused(Box::new(ht_mat)),
            targets: smallvec::smallvec![0],
        })
        .unwrap();

    let mut tn_individual = TensorNetworkBackend::new(42);
    tn_individual.init(1, 0).unwrap();
    tn_individual
        .apply(&Instruction::Gate {
            gate: Gate::H,
            targets: smallvec::smallvec![0],
        })
        .unwrap();
    tn_individual
        .apply(&Instruction::Gate {
            gate: Gate::T,
            targets: smallvec::smallvec![0],
        })
        .unwrap();

    assert_probs_close(
        &tn_fused.probabilities().unwrap(),
        &tn_individual.probabilities().unwrap(),
        EPS,
    );
}

#[test]
fn test_multi_fused() {
    let h_mat = Gate::H.matrix_2x2();
    let t_mat = Gate::T.matrix_2x2();
    let x_mat = Gate::X.matrix_2x2();

    let mut tn_mf = TensorNetworkBackend::new(42);
    tn_mf.init(3, 0).unwrap();
    tn_mf
        .apply(&Instruction::Gate {
            gate: Gate::MultiFused(Box::new(MultiFusedData {
                gates: vec![(0, h_mat), (1, t_mat), (2, x_mat)],
                all_diagonal: false,
            })),
            targets: smallvec::smallvec![0, 1, 2],
        })
        .unwrap();

    let mut tn_ind = TensorNetworkBackend::new(42);
    tn_ind.init(3, 0).unwrap();
    tn_ind
        .apply(&Instruction::Gate {
            gate: Gate::H,
            targets: smallvec::smallvec![0],
        })
        .unwrap();
    tn_ind
        .apply(&Instruction::Gate {
            gate: Gate::T,
            targets: smallvec::smallvec![1],
        })
        .unwrap();
    tn_ind
        .apply(&Instruction::Gate {
            gate: Gate::X,
            targets: smallvec::smallvec![2],
        })
        .unwrap();

    assert_probs_close(
        &tn_mf.probabilities().unwrap(),
        &tn_ind.probabilities().unwrap(),
        EPS,
    );
}

#[test]
fn test_golden_vs_statevector() {
    let mut c = Circuit::new(4, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::T, &[1]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Ry(0.7), &[2]);
    c.add_gate(Gate::Cz, &[1, 2]);
    c.add_gate(Gate::Rx(1.2), &[3]);
    c.add_gate(Gate::Cx, &[2, 3]);
    c.add_gate(Gate::S, &[0]);
    c.add_gate(Gate::H, &[3]);

    let mut sv = StatevectorBackend::new(42);
    sv.init(4, 0).unwrap();
    for inst in &c.instructions {
        sv.apply(inst).unwrap();
    }
    let sv_probs = sv.probabilities().unwrap();

    let mut tn = TensorNetworkBackend::new(42);
    tn.init(4, 0).unwrap();
    for inst in &c.instructions {
        tn.apply(inst).unwrap();
    }
    let tn_probs = tn.probabilities().unwrap();

    assert_probs_close(&tn_probs, &sv_probs, EPS);
}

#[test]
fn test_export_statevector() {
    let mut tn = TensorNetworkBackend::new(42);
    tn.init(2, 0).unwrap();
    tn.apply(&Instruction::Gate {
        gate: Gate::H,
        targets: smallvec::smallvec![0],
    })
    .unwrap();
    tn.apply(&Instruction::Gate {
        gate: Gate::Cx,
        targets: smallvec::smallvec![0, 1],
    })
    .unwrap();

    let sv = tn.export_statevector().unwrap();
    assert_eq!(sv.len(), 4);
    let h = std::f64::consts::FRAC_1_SQRT_2;
    assert!((sv[0].re - h).abs() < EPS);
    assert!(sv[1].norm() < EPS);
    assert!(sv[2].norm() < EPS);
    assert!((sv[3].re - h).abs() < EPS);
}

#[test]
fn test_cu_gate() {
    let rz_mat = Gate::Rz(0.5).matrix_2x2();

    let mut tn = TensorNetworkBackend::new(42);
    tn.init(2, 0).unwrap();
    tn.apply(&Instruction::Gate {
        gate: Gate::H,
        targets: smallvec::smallvec![0],
    })
    .unwrap();
    tn.apply(&Instruction::Gate {
        gate: Gate::Cu(Box::new(rz_mat)),
        targets: smallvec::smallvec![0, 1],
    })
    .unwrap();

    let mut sv = StatevectorBackend::new(42);
    sv.init(2, 0).unwrap();
    sv.apply(&Instruction::Gate {
        gate: Gate::H,
        targets: smallvec::smallvec![0],
    })
    .unwrap();
    sv.apply(&Instruction::Gate {
        gate: Gate::Cu(Box::new(rz_mat)),
        targets: smallvec::smallvec![0, 1],
    })
    .unwrap();

    assert_probs_close(
        &tn.probabilities().unwrap(),
        &sv.probabilities().unwrap(),
        EPS,
    );
}

#[test]
fn test_scalar_expectation_matches_statevector() {
    let circuit = crate::circuits::hardware_efficient_ansatz(8, 2, 42);
    let terms = [PauliTerm::z(1), PauliTerm::x(5)];

    let expected = crate::sim::run_expectation_values(&circuit, &[terms.to_vec()], 42).unwrap()[0];
    let actual =
        expectation_zero_state(&circuit, &terms, &ResolvedLimits::process_default()).unwrap();
    assert!((actual - expected).abs() < EPS, "{actual} vs {expected}");
}

// Four brickwork layers confine Z on qubit 0 to the first few qubits, so
// the gates at the far end never enter the network.
#[test]
fn test_scalar_expectation_prunes_to_the_light_cone() {
    let circuit = crate::circuits::brickwork_circuit(14, 4, 42);
    let local = [PauliTerm::z(0)];
    let global: Vec<PauliTerm> = (0..14).map(PauliTerm::z).collect();

    let expected = crate::sim::run_expectation_values(&circuit, &[local.to_vec()], 42).unwrap()[0];
    let actual =
        expectation_zero_state(&circuit, &local, &ResolvedLimits::process_default()).unwrap();
    assert!((actual - expected).abs() < EPS, "{actual} vs {expected}");

    let pruned = ScalarExpectationNetwork::for_observable(&circuit, &local).unwrap();
    let full = ScalarExpectationNetwork::for_observable(&circuit, &global).unwrap();
    assert!(
        2 * pruned.tensors.len() < full.tensors.len(),
        "{} tensors against {} over the whole circuit",
        pruned.tensors.len(),
        full.tensors.len()
    );
}

// Idle qubits leave one disconnected component each, which is what
// join_disjoint exists for.
#[test]
fn test_scalar_expectation_with_idle_qubits() {
    let mut circuit = Circuit::new(9, 0);
    circuit.add_gate(Gate::H, &[2]);
    circuit.add_gate(Gate::Cx, &[2, 3]);
    circuit.add_gate(Gate::Ry(0.7), &[6]);
    let terms = [PauliTerm::z(2), PauliTerm::z(3), PauliTerm::x(6)];

    let expected = crate::sim::run_expectation_values(&circuit, &[terms.to_vec()], 42).unwrap()[0];
    let actual =
        expectation_zero_state(&circuit, &terms, &ResolvedLimits::process_default()).unwrap();
    assert!((actual - expected).abs() < EPS, "{actual} vs {expected}");
}

// Fourteen brickwork layers on 14 qubits under X on every qubit stay below
// `HYPERCUT_PEAK_THRESHOLD` and `PARALLEL_THRESHOLD_QUBITS` while planning
// lower fused (total 381897 against 398793 at peak 65536), so the fused
// network is the one contracted across all derived host tile budgets.
#[test]
fn test_scalar_expectation_takes_the_fused_network_when_it_plans_lower() {
    let circuit = crate::circuits::brickwork_circuit(14, 14, 42);
    let terms: Vec<PauliTerm> = (0..14).map(PauliTerm::x).collect();

    let unfused = plan_with_restarts(&scalar_network(&circuit, &terms).tensors);
    let fused_circuit = crate::circuit::fusion::fuse_circuit(&circuit, true);
    let fused = plan_with_restarts(&scalar_network(&fused_circuit, &terms).tensors);
    assert!(unfused.total >= FUSED_PLAN_TOTAL);
    assert!((fused.peak, fused.total) < (unfused.peak, unfused.total));

    let expected =
        crate::sim::run_expectation_values(&circuit, std::slice::from_ref(&terms), 42).unwrap()[0];
    let actual =
        expectation_zero_state(&circuit, &terms, &ResolvedLimits::process_default()).unwrap();
    assert!((actual - expected).abs() < EPS, "{actual} vs {expected}");
}

// The build before gates were screened by the cone: every op of the gates the
// observable does not commute with, then the cone over ops, then idle tensors
// dropped from a network over every qubit.
fn unscreened_network(circuit: &Circuit, terms: &[PauliTerm]) -> ScalarExpectationNetwork {
    let cone = ObservableCone::new(circuit, [terms]).unwrap();
    let n = circuit.num_qubits;
    let mut axes = vec![None; n];
    observable_axes(terms, &mut axes, "test").unwrap();
    let mut ops = Vec::new();
    for (index, instruction) in circuit.instructions.iter().enumerate() {
        if let Instruction::Gate { gate, targets } = instruction
            && cone.keeps(index)
        {
            for_each_gate_tensor(gate, targets, n, |op| {
                ops.push(op);
                Ok(())
            })
            .unwrap();
        }
    }
    let mut in_cone: Vec<bool> = axes.iter().map(Option::is_some).collect();
    let mut keep = vec![false; ops.len()];
    for (kept, op) in keep.iter_mut().zip(&ops).rev() {
        let qubits = op.qubits();
        if qubits.iter().any(|&q| in_cone[q]) {
            *kept = true;
            for q in qubits {
                in_cone[q] = true;
            }
        }
    }
    let mut network = ScalarExpectationNetwork::new(n, &vec![true; n]);
    let mut idle_legs = vec![false; network.next_leg];
    for q in (0..n).filter(|&q| !in_cone[q]) {
        idle_legs[network.ket_legs[q]] = true;
        idle_legs[network.bra_legs[q]] = true;
    }
    for (op, kept) in ops.into_iter().zip(keep) {
        if kept {
            network.append_op(op);
        }
    }
    for (qubit, axis) in axes.into_iter().enumerate() {
        let tensor = pauli_tensor(axis, network.bra_legs[qubit], network.ket_legs[qubit]);
        network.tensors.push(tensor);
    }
    network
        .tensors
        .retain(|t| !t.legs.iter().all(|&leg| idle_legs.get(leg) == Some(&true)));
    network
}

// Screening gates by the cone before building them keeps the same tensors in
// the same order, with legs renumbered in order, so the greedy plan and the
// value are unchanged; the fused QFT carries BatchPhase, whose targets omit
// the phase qubits.
#[test]
fn test_scalar_network_screened_by_the_cone_matches_the_unscreened_build() {
    let mut prepared_qft = crate::circuits::hardware_efficient_ansatz(16, 1, 42);
    let qft = crate::circuits::qft_circuit(16);
    prepared_qft.instructions.extend(
        crate::circuit::expand_qft_blocks(&qft)
            .instructions
            .iter()
            .cloned(),
    );
    let fused_qft = crate::circuit::fusion::fuse_circuit(&prepared_qft, true).into_owned();
    assert!(fused_qft.instructions.iter().any(|i| matches!(
        i,
        Instruction::Gate {
            gate: Gate::BatchPhase(_),
            ..
        }
    )));
    let cases: Vec<(Circuit, Vec<PauliTerm>)> = vec![
        (
            crate::circuits::brickwork_circuit(14, 4, 42),
            vec![PauliTerm::z(0)],
        ),
        (
            crate::circuits::hardware_efficient_ansatz(12, 3, 42),
            vec![PauliTerm::z(4), PauliTerm::x(5)],
        ),
        (
            crate::circuits::quantum_volume_circuit(10, 3, 42),
            vec![PauliTerm::y(2)],
        ),
        (fused_qft.clone(), vec![PauliTerm::z(3)]),
        (fused_qft, vec![PauliTerm::x(9), PauliTerm::z(15)]),
    ];
    for (circuit, terms) in cases {
        let screened = scalar_network(&circuit, &terms);
        let reference = unscreened_network(&circuit, &terms);
        assert_eq!(screened.tensors.len(), reference.tensors.len());
        let mut leg_map = std::collections::BTreeMap::new();
        for (a, b) in screened.tensors.iter().zip(&reference.tensors) {
            assert_eq!(a.shape, b.shape);
            assert_eq!(a.data, b.data);
            for (&la, &lb) in a.legs.iter().zip(&b.legs) {
                assert_eq!(*leg_map.entry(lb).or_insert(la), la);
            }
        }
        let renumbered: Vec<_> = leg_map.values().collect();
        assert!(renumbered.windows(2).all(|w| w[0] < w[1]));

        let plan = |network: &ScalarExpectationNetwork| {
            let slots = network.tensors.iter().map(TensorMeta::of).collect();
            plan_pairs(slots, None, usize::MAX, usize::MAX).unwrap()
        };
        let (a, b) = (plan(&screened), plan(&reference));
        assert_eq!((a.pairs, a.peak, a.total), (b.pairs, b.peak, b.total));

        let mut sv = StatevectorBackend::new(42);
        sv.init(circuit.num_qubits, circuit.num_classical_bits)
            .unwrap();
        for instruction in &circuit.instructions {
            sv.apply(instruction).unwrap();
        }
        let expected = sv.pauli_expectations(std::slice::from_ref(&terms)).unwrap()[0];
        let actual =
            expectation_zero_state(&circuit, &terms, &ResolvedLimits::process_default()).unwrap();
        assert!((actual - expected).abs() < EPS, "{actual} vs {expected}");
    }
}

fn scalar_network(circuit: &Circuit, terms: &[PauliTerm]) -> ScalarExpectationNetwork {
    ScalarExpectationNetwork::for_observable(circuit, terms).unwrap()
}

// hardware_efficient_ansatz(30, 7) is a recorded case of the greedy tree
// peaking at 4.2M elements, past RESTART_PEAK_THRESHOLD, so the restart
// arm runs. Planning walks metadata only, so no contraction executes here.
#[test]
fn transpose_matches_an_index_by_index_permutation() {
    let cases: [(&[usize], &[usize]); 6] = [
        (&[2, 3, 4], &[2, 0, 1]),
        (&[5, 1, 3], &[1, 2, 0]),
        (&[64, 2, 2, 2, 2, 16], &[1, 2, 0, 3, 4, 5]),
        (&[16, 2, 4, 2, 64, 2], &[3, 1, 5, 0, 2, 4]),
        (&[8, 2, 2, 8, 2, 2, 2, 16], &[1, 7, 2, 4, 0, 6, 3, 5]),
        (&[3, 16, 2, 2, 7, 32], &[4, 0, 2, 5, 3, 1]),
    ];
    for (shape, perm) in cases {
        let total: usize = shape.iter().product();
        let tensor = Tensor {
            data: (0..total)
                .map(|i| Complex64::new(i as f64, -(i as f64)))
                .collect(),
            shape: SmallVec::from_slice(shape),
            legs: (0..shape.len()).collect(),
        };
        let out = transpose(&tensor, perm);
        let mut index: SmallVec<[usize; 8]> = SmallVec::from_elem(0, shape.len());
        for (flat, value) in out.data.iter().enumerate() {
            let mut rem = flat;
            for axis in (0..perm.len()).rev() {
                index[perm[axis]] = rem % shape[perm[axis]];
                rem /= shape[perm[axis]];
            }
            let src = index.iter().zip(shape).fold(0, |acc, (&i, &e)| acc * e + i);
            assert_eq!(
                value.re, src as f64,
                "shape {shape:?} perm {perm:?} at {flat}"
            );
        }
        assert_eq!(out.legs.as_slice(), perm);
    }
}

#[test]
fn test_plan_restarts_deterministic_and_never_worse() {
    let circuit = crate::circuits::hardware_efficient_ansatz(30, 7, 42);
    let terms = [PauliTerm::z(0), PauliTerm::z(15)];
    let network = scalar_network(&circuit, &terms);
    let slots: Vec<TensorMeta> = network.tensors.iter().map(TensorMeta::of).collect();

    let greedy = plan_pairs(slots, None, usize::MAX, usize::MAX).unwrap();
    assert!(
        greedy.peak >= RESTART_PEAK_THRESHOLD,
        "fixture no longer reaches the restart arm: greedy peak {}",
        greedy.peak
    );

    let best_a = plan_with_restarts(&network.tensors);
    let best_b = plan_with_restarts(&network.tensors);
    assert_eq!(best_a.pairs, best_b.pairs);
    assert!(best_a.peak <= greedy.peak);
    println!(
        "greedy peak {} restart peak {} ({} pairs)",
        greedy.peak,
        best_a.peak,
        best_a.pairs.len()
    );
}

#[test]
fn test_slices_sum_to_the_unsliced_contraction() {
    let circuit = crate::circuits::hardware_efficient_ansatz(12, 4, 42);
    let terms = [PauliTerm::z(0), PauliTerm::z(6)];
    let exact =
        expectation_zero_state(&circuit, &terms, &ResolvedLimits::process_default()).unwrap();

    let network = scalar_network(&circuit, &terms);
    let plan = plan_with_restarts(&network.tensors);
    let limits = ContractionLimits {
        peak_cap: 1 << 8,
        peak_source: LimitSource::Request,
        slice_budget: 1 << 10,
        tolerance: None,
    };
    assert!(
        plan.peak > limits.peak_cap,
        "fixture plans {} elements, already under the cap",
        plan.peak
    );

    let metas: Vec<TensorMeta> = network.tensors.iter().map(TensorMeta::of).collect();
    let slice = choose_slices(&metas, &plan, limits).expect("the fixture slices");
    assert!(slice.count > 1, "the fixture did not slice");
    assert!(slice.peak <= limits.peak_cap);
    // One slice per wave, three per wave, and every slice in one wave.
    for cap in [slice.peak, slice.peak * 3, usize::MAX] {
        let summed = contract_slices(&network.tensors, &plan, &slice, cap);
        assert!(
            (summed.data[0].re - exact).abs() < 1e-10,
            "{} vs {exact} over {} slices at cap {cap}",
            summed.data[0].re,
            slice.count
        );
    }
}

#[test]
fn test_slice_choice_refuses_what_the_budget_cannot_reach() {
    let circuit = crate::circuits::hardware_efficient_ansatz(12, 4, 42);
    let terms = [PauliTerm::z(0), PauliTerm::z(6)];
    let network = scalar_network(&circuit, &terms);
    let plan = plan_with_restarts(&network.tensors);
    let metas: Vec<TensorMeta> = network.tensors.iter().map(TensorMeta::of).collect();

    let limits = ContractionLimits {
        peak_cap: 1 << 8,
        peak_source: LimitSource::Request,
        slice_budget: 2,
        tolerance: None,
    };
    assert!(choose_slices(&metas, &plan, limits).is_none());
}

#[test]
fn test_cached_slice_choice_matches_the_uncached_search() {
    let circuit = crate::circuits::hardware_efficient_ansatz(12, 4, 42);
    let terms = [PauliTerm::z(0), PauliTerm::z(6)];
    let network = scalar_network(&circuit, &terms);
    let plan = plan_with_restarts(&network.tensors);
    let metas: Vec<TensorMeta> = network.tensors.iter().map(TensorMeta::of).collect();
    let limits = ContractionLimits {
        peak_cap: 1 << 8,
        peak_source: LimitSource::Request,
        slice_budget: 1 << 10,
        tolerance: None,
    };
    assert!(plan.peak > limits.peak_cap, "the fixture never slices");
    let uncached = choose_slices(&metas, &plan, limits).expect("the budget reaches the cap");

    let mut tensors = network.tensors.clone();
    let direct = contract_within(&mut tensors, &plan, limits, "tn", "test").unwrap();

    let mut slot = None;
    for expected_searches in [1, 0] {
        let before = slice_searches();
        let mut tensors = network.tensors.clone();
        let cached = contract_cached(&mut tensors, &mut slot, limits, "tn", "test").unwrap();
        assert_eq!(slot.as_ref().unwrap().cached_slice(), Some(Some(&uncached)));
        assert_eq!(slice_searches() - before, expected_searches);
        crate::test_support::assert_amps_close(&cached.data, &direct.data, 1e-12);
    }
}

#[test]
fn test_pinned_axes_keep_their_extent_at_one() {
    let tensor = Tensor {
        data: (0..6).map(|i| Complex64::new(i as f64, 0.0)).collect(),
        shape: smallvec::smallvec![2, 3],
        legs: smallvec::smallvec![7, 8],
    };

    let rows = pin_axes(&tensor, &[(0, 1)]);
    assert_eq!(rows.shape.as_slice(), &[1, 3]);
    assert_eq!(rows.data, vec_of(&[3.0, 4.0, 5.0]));

    let cols = pin_axes(&tensor, &[(1, 2)]);
    assert_eq!(cols.shape.as_slice(), &[2, 1]);
    assert_eq!(cols.data, vec_of(&[2.0, 5.0]));

    let one = pin_axes(&tensor, &[(0, 1), (1, 0)]);
    assert_eq!(one.shape.as_slice(), &[1, 1]);
    assert_eq!(one.data, vec_of(&[3.0]));
}

#[test]
fn test_kept_rank_drops_only_what_the_budget_covers() {
    // Squared weights 1, 0.25, 0.01 and 0.0001, and the budget is an
    // absolute squared weight, not a fraction.
    let values = [1.0, 0.5, 0.1, 0.01];
    assert_eq!(kept_rank(&values, 0.0), 4);
    assert_eq!(kept_rank(&values, 0.0001), 3);
    assert_eq!(kept_rank(&values, 0.011), 2);
    assert_eq!(kept_rank(&values, 10.0), 1, "never fewer than one");
}

// A cut at zero tolerance keeps the full rank, so contracting the halves
// back has to reproduce the tensor: the split is exact and the only
// thing a tolerance buys is a shorter bond.
#[test]
fn test_a_zero_tolerance_cut_reconstructs_the_tensor() {
    let mut rng = ChaCha8Rng::seed_from_u64(7);
    let tensor = Tensor {
        data: (0..32)
            .map(|_| {
                use rand::RngExt;
                Complex64::new(rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5)
            })
            .collect(),
        shape: smallvec::smallvec![2, 2, 2, 4],
        legs: smallvec::smallvec![10, 11, 12, 13],
    };

    let (far, near, discarded) = split_bond(&tensor, &[13], 99, 0.0).expect("the cut applies");
    assert_eq!(discarded, 0.0);
    assert!(far.legs.contains(&99) && near.legs.contains(&99));

    let rebuilt = contract(&far, &near);
    let perm: SmallVec<[usize; 6]> = tensor
        .legs
        .iter()
        .map(|leg| {
            rebuilt
                .legs
                .iter()
                .position(|held| held == leg)
                .expect("the halves carry every original leg")
        })
        .collect();
    let ordered = transpose(&rebuilt, &perm);
    assert_eq!(ordered.shape, tensor.shape);
    for (got, want) in ordered.data.iter().zip(&tensor.data) {
        assert!((got - want).norm() < 1e-12, "{got} vs {want}");
    }
}

// A cut that cannot shrink the blocked contraction declines, so the
// caller holds the tensor whole rather than paying for an SVD and two
// factors that buy nothing.
#[test]
fn test_a_cut_that_cannot_shrink_declines() {
    let tensor = Tensor {
        data: vec![Complex64::new(1.0, 0.0); 8],
        shape: smallvec::smallvec![2, 4],
        legs: smallvec::smallvec![10, 11],
    };
    assert!(
        split_bond(&tensor, &[10, 11], 99, 0.5).is_none(),
        "no far side"
    );
    assert!(split_bond(&tensor, &[], 99, 0.5).is_none(), "no near side");
}

fn vec_of(values: &[f64]) -> Vec<Complex64> {
    values.iter().map(|&v| Complex64::new(v, 0.0)).collect()
}

// Every noise stream must land on the same scalar: replay correctness for
// arbitrary plan orders is the risk the planner split introduces.
#[test]
fn test_noisy_plans_execute_to_the_same_scalar() {
    let circuit = crate::circuits::hardware_efficient_ansatz(8, 3, 42);
    let terms = [PauliTerm::z(0), PauliTerm::x(4)];
    let expected =
        expectation_zero_state(&circuit, &terms, &ResolvedLimits::process_default()).unwrap();

    for seed in 0..5u64 {
        let mut network = scalar_network(&circuit, &terms);
        let slots: Vec<TensorMeta> = network.tensors.iter().map(TensorMeta::of).collect();
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let plan = plan_pairs(slots, Some((&mut rng, 1.0)), usize::MAX, usize::MAX).unwrap();

        let result = replay_plan(&mut network.tensors, &plan);
        assert_eq!(result.data.len(), 1);
        assert!(
            (result.data[0].re - expected).abs() < EPS,
            "seed {seed}: {} vs {expected}",
            result.data[0].re
        );
    }
}

// Extents of 1 to 3, a few open legs, and endpoints drawn with repeats, so the
// exact queue meets sizes off the powers of two and pairs sharing several legs.
fn random_network(seed: u64) -> Vec<TensorMeta> {
    use rand::RngExt;
    let tensors = 20;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut metas = vec![
        TensorMeta {
            shape: SmallVec::new(),
            legs: SmallVec::new(),
        };
        tensors
    ];
    for leg in 0..36 {
        let extent = rng.random_range(1..=3);
        let a = rng.random_range(0..tensors);
        let b = (a + rng.random_range(1..tensors)) % tensors;
        let ends: &[usize] = if leg % 9 == 0 { &[a] } else { &[a, b] };
        for &end in ends {
            metas[end].shape.push(extent);
            metas[end].legs.push(leg);
        }
    }
    metas
}

// At temperature zero the noisy key is the result size itself, so the heap arm
// pops in the order the exact pass's size stacks have to reproduce.
#[test]
fn test_exact_plans_match_the_heap_order() {
    let mut networks: Vec<Vec<TensorMeta>> = (0..4).map(random_network).collect();
    for (n, layers) in [(20, 2), (50, 2), (30, 7)] {
        let circuit = crate::circuits::hardware_efficient_ansatz(n, layers, 42);
        let terms = [PauliTerm::z(0), PauliTerm::z(n / 2)];
        let network = scalar_network(&circuit, &terms);
        networks.push(network.tensors.iter().map(TensorMeta::of).collect());
    }
    let chain = loaded_backend(&crate::circuits::cz_chain_circuit(40, 8, 42));
    let doubled = chain.double_for_partial_trace(&[20]);
    networks.push(doubled.iter().map(TensorMeta::of).collect());

    for metas in &networks {
        let exact = plan_pairs(metas.clone(), None, usize::MAX, usize::MAX).unwrap();
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let heap =
            plan_pairs(metas.clone(), Some((&mut rng, 0.0)), usize::MAX, usize::MAX).unwrap();
        assert_eq!(exact.pairs, heap.pairs);
        assert_eq!((exact.peak, exact.total), (heap.peak, heap.total));
    }
}

// Every live pair sharing a leg sits in the queue under a key fixed at push
// time, so the exact pass must pick what a rescan of all live pairs picks:
// smallest result, then the higher slot descending, then the lower.
#[test]
fn test_exact_plans_match_a_rescanning_greedy() {
    let mut networks: Vec<Vec<TensorMeta>> = (0..40).map(random_network).collect();
    for n in [20, 50] {
        let circuit = crate::circuits::hardware_efficient_ansatz(n, 2, 0xDEAD_BEEF);
        let terms = [PauliTerm::z(0), PauliTerm::z(n / 2)];
        let network = scalar_network(&circuit, &terms);
        networks.push(network.tensors.iter().map(TensorMeta::of).collect());
    }
    for depth in [4, 8] {
        let chain = loaded_backend(&crate::circuits::cz_chain_circuit(40, depth, 0xDEAD_BEEF));
        let doubled = chain.double_for_partial_trace(&[20]);
        networks.push(doubled.iter().map(TensorMeta::of).collect());
    }

    for metas in &networks {
        let mut slots: Vec<Option<TensorMeta>> = metas.iter().cloned().map(Some).collect();
        let mut pairs = Vec::new();
        loop {
            let mut best: Option<(usize, Reverse<usize>, Reverse<usize>)> = None;
            for j in 0..slots.len() {
                for i in 0..j {
                    let (Some(a), Some(b)) = (&slots[i], &slots[j]) else {
                        continue;
                    };
                    if a.legs.iter().any(|leg| b.legs.contains(leg)) {
                        let key = (contraction_result_size(a, b), Reverse(j), Reverse(i));
                        best = Some(best.map_or(key, |held| held.min(key)));
                    }
                }
            }
            let Some((_, Reverse(j), Reverse(i))) = best else {
                break;
            };
            let a = slots[i].take().unwrap();
            let b = slots[j].take().unwrap();
            slots.push(Some(contract_meta(&a, &b)));
            pairs.push((i, j));
        }
        let plan = plan_pairs(metas.clone(), None, usize::MAX, usize::MAX).unwrap();
        assert_eq!(plan.pairs, pairs);
    }
}

// Mid-circuit measure and reset must agree with the statevector on the
// seeded outcome stream, not just on the marginals, and on the final
// distribution after further gates.
#[test]
fn test_mid_circuit_measure_reset_matches_statevector() {
    let mut c = Circuit::new(5, 2);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Ry(0.7), &[2]);
    c.add_measure(1, 0);
    c.add_gate(Gate::Cx, &[1, 2]);
    c.add_gate(Gate::H, &[1]);
    c.add_reset(0);
    c.add_gate(Gate::Cx, &[0, 3]);
    c.add_measure(2, 1);
    c.add_gate(Gate::Ry(0.3), &[4]);

    for seed in [42u64, 7, 12345] {
        let mut sv = StatevectorBackend::new(seed);
        sv.init(5, 2).unwrap();
        let mut tn = TensorNetworkBackend::new(seed);
        tn.init(5, 2).unwrap();
        for inst in &c.instructions {
            sv.apply(inst).unwrap();
            tn.apply(inst).unwrap();
        }
        assert_eq!(
            tn.classical_results(),
            sv.classical_results(),
            "seed {seed}"
        );
        assert_probs_close(
            &tn.probabilities().unwrap(),
            &sv.probabilities().unwrap(),
            EPS,
        );
    }
}

// A measurement past the dense query ceiling must succeed and keep the
// deferred form: no rank-n tensor, and the network still answers
// expectation queries that never build a 2^n vector.
#[test]
fn test_measurement_past_dense_ceiling_keeps_network() {
    let n = 30;
    let mut tn = TensorNetworkBackend::new(42);
    tn.init(n, 1).unwrap();
    tn.apply(&Instruction::Gate {
        gate: Gate::H,
        targets: smallvec::smallvec![0],
    })
    .unwrap();
    tn.apply(&Instruction::Gate {
        gate: Gate::Cx,
        targets: smallvec::smallvec![0, 1],
    })
    .unwrap();
    tn.apply(&Instruction::Gate {
        gate: Gate::Cx,
        targets: smallvec::smallvec![1, 2],
    })
    .unwrap();
    tn.apply(&Instruction::Measure {
        qubit: 1,
        classical_bit: 0,
    })
    .unwrap();

    assert!(tn.tensors.len() > 1);
    assert!(tn.tensors.iter().all(|t| t.rank() < 6));

    let outcome = tn.classical_results()[0];
    let expected = if outcome { -1.0 } else { 1.0 };
    let exps = tn
        .pauli_expectations(&[vec![PauliTerm::z(0)], vec![PauliTerm::z(2)]])
        .unwrap();
    assert!(
        (exps[0] - expected).abs() < EPS,
        "{} vs {expected}",
        exps[0]
    );
    assert!(
        (exps[1] - expected).abs() < EPS,
        "{} vs {expected}",
        exps[1]
    );
}

// Joint distribution check for the conditional sweep against the dense
// route with per-outcome binomial bands, plus the contract that sampling
// leaves the state untouched. Calls the sweep directly: the public path
// takes the dense arm at this width.
#[test]
fn test_native_sampling_matches_dense_distribution() {
    let circuit = crate::circuits::cz_chain_circuit(6, 3, 42);
    let mut tn = TensorNetworkBackend::new(42);
    tn.init(6, 0).unwrap();
    for inst in &circuit.instructions {
        tn.apply(inst).unwrap();
    }
    let probs_before = tn.probabilities().unwrap();

    let shots = 2000usize;
    let samples = tn.sample_native(shots, 42).unwrap();

    let mut counts = vec![0usize; 1 << 6];
    for shot in 0..shots {
        let mut index = 0usize;
        for q in 0..6 {
            if samples.bit(shot, q) {
                index |= 1 << q;
            }
        }
        counts[index] += 1;
    }
    for (index, (&count, &p)) in counts.iter().zip(&probs_before).enumerate() {
        let freq = count as f64 / shots as f64;
        let sigma = (p * (1.0 - p) / shots as f64).sqrt().max(1e-3);
        assert!(
            (freq - p).abs() < 6.0 * sigma,
            "outcome {index}: {freq} vs {p}"
        );
    }

    assert_probs_close(&tn.probabilities().unwrap(), &probs_before, EPS);
}

// Per-qubit counts convergence where the dense route cannot answer at
// all: 30 independent rotations, marginals known analytically.
#[test]
fn test_native_sampling_past_dense_ceiling() {
    let n = 30;
    let mut tn = TensorNetworkBackend::new(42);
    tn.init(n, 0).unwrap();
    for q in 0..n {
        tn.apply(&Instruction::Gate {
            gate: Gate::Ry(0.9),
            targets: smallvec::smallvec![q],
        })
        .unwrap();
    }

    let shots = 500usize;
    let samples = tn.sample_basis_states(shots, 42).unwrap();
    let p_one = (0.45f64).sin().powi(2);
    let sigma = (p_one * (1.0 - p_one) / shots as f64).sqrt();
    for q in [0usize, 7, 15, 29] {
        let count = (0..shots).filter(|&shot| samples.bit(shot, q)).count();
        let freq = count as f64 / shots as f64;
        assert!(
            (freq - p_one).abs() < 5.0 * sigma,
            "qubit {q}: {freq} vs {p_one}"
        );
    }
}

fn loaded_backend(circuit: &Circuit) -> TensorNetworkBackend {
    let mut tn = TensorNetworkBackend::new(42);
    tn.init(circuit.num_qubits, 0).unwrap();
    for inst in &circuit.instructions {
        tn.apply(inst).unwrap();
    }
    tn
}

fn planner_calls() -> usize {
    PLANNER_CALLS.with(|calls| calls.get())
}

fn assert_plan_cache_transparent(circuit: &Circuit, shots: usize) {
    let mut tn = loaded_backend(circuit);
    let cached = tn.sample_native(shots, 42).unwrap();
    let uncached = tn.sample_sweep(shots, 42, None).unwrap();
    assert_eq!(cached.words(), uncached.words());
}

#[test]
fn test_plan_cache_shots_match_uncached_sweep_on_chain() {
    assert_plan_cache_transparent(&crate::circuits::cz_chain_circuit(12, 4, 42), 8);
}

#[test]
fn test_plan_cache_shots_match_uncached_sweep_on_random_circuit() {
    assert_plan_cache_transparent(&crate::circuits::random_circuit(8, 5, 42), 8);
}

#[test]
fn test_plan_cache_recomputes_on_fingerprint_mismatch() {
    let circuit = crate::circuits::cz_chain_circuit(8, 3, 42);
    let mut tn = loaded_backend(&circuit);
    let mut plans: Vec<Option<CachedPlan>> = std::iter::repeat_with(|| None).take(8).collect();
    tn.sample_sweep(1, 42, Some(&mut plans)).unwrap();
    let genuine = plans[3].as_ref().unwrap().fingerprint;
    plans[3].as_mut().unwrap().fingerprint = !genuine;

    let before = planner_calls();
    tn.sample_sweep(1, 42, Some(&mut plans)).unwrap();
    assert_eq!(planner_calls() - before, 1);
    assert_eq!(plans[3].as_ref().unwrap().fingerprint, genuine);
}

fn leg_network(legs: &[[LegId; 2]]) -> Vec<Tensor> {
    legs.iter()
        .map(|pair| Tensor {
            data: vec![Complex64::new(1.0, 0.0); 4],
            shape: smallvec::smallvec![2, 2],
            legs: pair.iter().copied().collect(),
        })
        .collect()
}

#[test]
fn test_cached_plan_replans_when_only_leg_ids_differ() {
    let first = leg_network(&[[0, 1], [1, 2]]);
    let second = leg_network(&[[0, 1], [1, 3]]);
    let mut slot = None;
    let before = planner_calls();
    cached_plan(&first, &mut slot);
    let stored = slot.as_ref().unwrap().fingerprint;
    cached_plan(&first, &mut slot);
    assert_eq!(planner_calls() - before, 1);
    cached_plan(&second, &mut slot);
    assert_eq!(planner_calls() - before, 2);
    assert_ne!(slot.as_ref().unwrap().fingerprint, stored);
}

#[test]
fn test_plan_cache_plans_each_position_once() {
    let n = 12;
    let mut tn = loaded_backend(&crate::circuits::cz_chain_circuit(n, 4, 42));
    let before = planner_calls();
    tn.sample_native(8, 42).unwrap();
    assert_eq!(planner_calls() - before, n);
}

#[test]
fn test_clean_frontier_cache_skips_clean_pairs_on_sample_chain_40() {
    let n = 40;
    let circuit = crate::circuits::cz_chain_circuit(n, 4, 0xDEAD_BEEF);
    let mut tn = loaded_backend(&circuit);
    let mut plans: Vec<Option<CachedPlan>> = std::iter::repeat_with(|| None).take(n).collect();
    let cached = tn.sample_sweep(4, 42, Some(&mut plans)).unwrap();
    let uncached = tn.sample_sweep(4, 42, None).unwrap();
    assert_eq!(cached.words(), uncached.words());

    let (mut clean_total, mut dirty_total) = (0usize, 0usize);
    for (q, slot) in plans.iter().enumerate() {
        let (clean, dirty) = slot
            .as_ref()
            .and_then(CachedPlan::frontier_pair_counts)
            .unwrap_or_else(|| panic!("position {q} missing clean frontier"));
        if q == 0 {
            assert_eq!(dirty, 0, "position 0 must be completely clean");
        }
        clean_total += clean;
        dirty_total += dirty;
    }
    assert_eq!(
        (clean_total, dirty_total),
        (8474, 4058),
        "sample_chain/40 clean frontier should skip 67.6% of pairs on repeat shots"
    );
}

fn slice_searches() -> usize {
    SLICE_SEARCHES.with(|calls| calls.get())
}

// Sample hardware_efficient_ansatz(8, 3) through the sweep at a 2^7 peak cap,
// once searching on every contraction and once through the cache, and count
// the slice searches of each run.
fn sample_capped_with_and_without_cache(tolerance: Option<f64>, shots: usize) -> (usize, usize) {
    let n = 8;
    let limits = ResolvedLimits::resolve(Some(&crate::Limits::new().max_tn_peak_qubits(7)));
    let mut tn = TensorNetworkBackend::with_limits(42, tolerance, &limits);
    tn.init(n, 0).unwrap();
    for inst in &crate::circuits::hardware_efficient_ansatz(n, 3, 42).instructions {
        tn.apply(inst).unwrap();
    }

    let before = slice_searches();
    let uncached = tn.sample_sweep(shots, 42, None).unwrap();
    let uncached_searches = slice_searches() - before;
    assert!(uncached_searches >= shots, "the fixture never sliced");

    let before = slice_searches();
    let cached = tn.sample_native(shots, 42).unwrap();
    assert_eq!(cached.words(), uncached.words());
    (slice_searches() - before, uncached_searches)
}

#[test]
fn test_slice_cache_searches_each_position_once() {
    let shots = 4;
    let (cached, uncached) = sample_capped_with_and_without_cache(None, shots);
    assert_eq!(cached * shots, uncached);
}

// Truncation picks its kept rank from the data, so the network it leaves to
// slicing can change between shots; the cache only has to stay transparent
// and reuse a choice where the shape repeats.
#[test]
fn test_slice_cache_matches_uncached_truncated_sweep() {
    let (cached, uncached) = sample_capped_with_and_without_cache(Some(1e-3), 4);
    assert!(cached < uncached, "{cached} searches against {uncached}");
}

#[test]
fn test_sample_basis_states_repeats_from_the_seed() {
    let circuit = crate::circuits::cz_chain_circuit(6, 3, 42);
    let mut tn = TensorNetworkBackend::new(42);
    tn.init(6, 0).unwrap();
    for inst in &circuit.instructions {
        tn.apply(inst).unwrap();
    }

    let first = tn.sample_basis_states(64, 42).unwrap();
    let second = tn.sample_basis_states(64, 42).unwrap();
    let other = tn.sample_basis_states(64, 43).unwrap();

    let bits = |s: &BasisSamples| -> Vec<bool> {
        (0..64)
            .flat_map(|shot| (0..6).map(move |q| (shot, q)))
            .map(|(shot, q)| s.bit(shot, q))
            .collect()
    };
    assert_eq!(bits(&first), bits(&second));
    assert_ne!(bits(&first), bits(&other));
}

// Two entangled components of unequal size, so join_disjoint merges tensors
// rather than bare scalars and its smallest-first order is observable.
#[test]
fn test_scalar_expectation_unequal_disjoint_components() {
    let mut circuit = Circuit::new(10, 0);
    for &q in &[0usize, 1, 2, 3, 4] {
        circuit.add_gate(Gate::Ry(0.3 + q as f64 * 0.1), &[q]);
    }
    for &(a, b) in &[(0usize, 1usize), (1, 2), (2, 3), (3, 4)] {
        circuit.add_gate(Gate::Cx, &[a, b]);
    }
    circuit.add_gate(Gate::H, &[7]);
    circuit.add_gate(Gate::Cx, &[7, 8]);
    let terms = [PauliTerm::z(0), PauliTerm::x(4), PauliTerm::z(7)];

    let expected = crate::sim::run_expectation_values(&circuit, &[terms.to_vec()], 42).unwrap()[0];
    let actual =
        expectation_zero_state(&circuit, &terms, &ResolvedLimits::process_default()).unwrap();
    assert!((actual - expected).abs() < EPS, "{actual} vs {expected}");
}

fn pauli_2x2(letter: usize) -> [[Complex64; 2]; 2] {
    let (o, l, i) = (
        Complex64::new(0.0, 0.0),
        Complex64::new(1.0, 0.0),
        Complex64::new(0.0, 1.0),
    );
    match letter {
        0 => [[l, o], [o, l]],
        1 => [[o, l], [l, o]],
        2 => [[o, -i], [i, o]],
        _ => [[l, o], [o, -l]],
    }
}

// Tr(rho P) for every Pauli string on the subsystem, against the sandwich
// contraction, at a width where no dense kernel is consulted: a swapped bit
// order or a conjugated ket and bra moves a Y string's sign.
#[test]
fn rdm_traces_against_pauli_strings_match_pauli_expectations() {
    let mut tn = loaded_backend(&crate::circuits::cz_chain_circuit(24, 4, 42));
    for subsystem in [vec![11usize, 12], vec![20, 3], vec![2, 13, 21]] {
        let k = subsystem.len();
        let dim = 1usize << k;
        let rho = tn.reduced_density_matrix(&subsystem).unwrap();
        for word in 1..1usize << (2 * k) {
            let letters: Vec<usize> = (0..k).map(|i| (word >> (2 * i)) & 3).collect();
            let terms: Vec<PauliTerm> = subsystem
                .iter()
                .zip(&letters)
                .filter_map(|(&q, &letter)| match letter {
                    1 => Some(PauliTerm::x(q)),
                    2 => Some(PauliTerm::y(q)),
                    3 => Some(PauliTerm::z(q)),
                    _ => None,
                })
                .collect();
            let mut trace = Complex64::new(0.0, 0.0);
            for t in 0..dim {
                for tp in 0..dim {
                    let p = (0..k).fold(Complex64::new(1.0, 0.0), |acc, i| {
                        acc * pauli_2x2(letters[i])[(tp >> i) & 1][(t >> i) & 1]
                    });
                    trace += rho[t * dim + tp] * p;
                }
            }
            let expected = tn.pauli_expectations(&[terms]).unwrap()[0];
            assert!(
                (trace.re - expected).abs() < 1e-10 && trace.im.abs() < 1e-10,
                "{subsystem:?} word {word}: {trace} against {expected}"
            );
        }
    }
}

#[test]
fn one_qubit_general_matches_marginal_1q() {
    let mut tn = loaded_backend(&crate::circuits::random_circuit(8, 4, 42));
    for q in 0..8 {
        let one = tn.reduced_density_matrix_1q(q).unwrap();
        let rho = tn.reduced_density_matrix(&[q]).unwrap();
        for (a, b) in rho.iter().zip(one.iter().flatten()) {
            assert!((a - b).norm() < 1e-12, "qubit {q}: {a} against {b}");
        }
    }
}

// A Bell pair on (0, 1), Ry(theta) on 3, nothing on 2 and 4: the kept qubits
// sit in disconnected components, so the result is an outer product of the
// pair's projector onto |00> + |11>, the pure Ry state, and |0><0|.
#[test]
fn rdm_with_idle_and_disconnected_qubits() {
    let theta = 0.7f64;
    let mut circuit = Circuit::new(5, 0);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    circuit.add_gate(Gate::Ry(theta), &[3]);
    let mut tn = loaded_backend(&circuit);
    let (c, s) = ((theta / 2.0).cos(), (theta / 2.0).sin());
    let amp = |q: usize, bit: usize| match (q, bit) {
        (3, 0) => c,
        (3, _) => s,
        (_, 0) => 1.0,
        _ => 0.0,
    };
    for subsystem in [vec![2usize, 0], vec![4, 3], vec![1, 0, 3]] {
        let k = subsystem.len();
        let dim = 1usize << k;
        let rho = tn.reduced_density_matrix(&subsystem).unwrap();
        for t in 0..dim {
            for tp in 0..dim {
                let bit = |i: usize, x: usize| (x >> i) & 1;
                let mut expected = 1.0;
                let mut pair = [None, None];
                for (i, &q) in subsystem.iter().enumerate() {
                    if q < 2 {
                        pair[q] = Some((bit(i, t), bit(i, tp)));
                    } else {
                        expected *= amp(q, bit(i, t)) * amp(q, bit(i, tp));
                    }
                }
                expected *= match pair {
                    [Some((a, ap)), Some((b, bp))] if a == b && ap == bp => 0.5,
                    [Some(_), Some(_)] => 0.0,
                    [Some((a, ap)), None] | [None, Some((a, ap))] if a == ap => 0.5,
                    [Some(_), None] | [None, Some(_)] => 0.0,
                    [None, None] => 1.0,
                };
                let entry = rho[t * dim + tp];
                assert!(
                    (entry - Complex64::new(expected, 0.0)).norm() < 1e-12,
                    "{subsystem:?} ({t}, {tp}): {entry} against {expected}"
                );
            }
        }
    }
}

#[test]
fn test_double_cone_prunes_inactive_unitary_components() {
    let mut circuit = Circuit::new(10, 0);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    for q in 2..10 {
        circuit.add_gate(Gate::Ry(0.3 + q as f64 * 0.1), &[q]);
    }
    for q in 2..9 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }

    let tn = loaded_backend(&circuit);
    // Component {0, 1} has 2 kets + H(0) + Cx(0, 1) = 4 tensors (8 doubled).
    let partial = tn.double_for_partial_trace(&[0]);
    assert_eq!(partial.len(), 8);
    assert!(partial.len() < tn.tensors.len() * 2);

    let mut axes = [None; 10];
    axes[1] = Some(PauliAxis::Z);
    let sandwich = tn.double_cone(|q| axes[q].is_some());
    assert_eq!(sandwich.len(), 8);
}

#[test]
fn test_pauli_expectations_skips_norm_when_unitary_and_handles_identity_and_empty() {
    let circuit = crate::circuits::cz_chain_circuit(6, 3, 42);
    let tn = loaded_backend(&circuit);

    let before = planner_calls();
    let exps = tn
        .pauli_expectations(&[vec![PauliTerm::z(0)], vec![PauliTerm::x(3)]])
        .unwrap();
    assert_eq!(planner_calls() - before, 2);

    let mut sv = StatevectorBackend::new(42);
    sv.init(6, 0).unwrap();
    for inst in &circuit.instructions {
        sv.apply(inst).unwrap();
    }
    let sv_exps = sv
        .pauli_expectations(&[vec![PauliTerm::z(0)], vec![PauliTerm::x(3)]])
        .unwrap();
    for (got, want) in exps.iter().zip(&sv_exps) {
        assert!((got - want).abs() < EPS, "{got} vs {want}");
    }

    let before = planner_calls();
    let id_exp = tn.pauli_expectations(&[Vec::new()]).unwrap();
    assert_eq!(planner_calls() - before, 0);
    assert!((id_exp[0] - 1.0).abs() < EPS);

    let mut empty = TensorNetworkBackend::new(42);
    empty.init(0, 0).unwrap();
    let before = planner_calls();
    let empty_exp = empty.pauli_expectations(&[Vec::new()]).unwrap();
    assert_eq!(planner_calls() - before, 0);
    assert!((empty_exp[0] - 1.0).abs() < EPS);
}

#[test]
fn test_non_unitary_reset_after_entangler_is_never_pruned() {
    let mut circuit = Circuit::new(2, 0);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_reset(0);

    for seed in [42u64, 7, 99] {
        let mut sv = StatevectorBackend::new(seed);
        sv.init(2, 0).unwrap();
        let mut tn = TensorNetworkBackend::new(seed);
        tn.init(2, 0).unwrap();
        for inst in &circuit.instructions {
            sv.apply(inst).unwrap();
            tn.apply(inst).unwrap();
        }
        assert!(!tn.is_unitary[0]);
        assert!(tn.is_unitary[1]);

        let sv_rdm = sv.reduced_density_matrix_1q(1).unwrap();
        let tn_rdm = tn.reduced_density_matrix_1q(1).unwrap();
        for (row_a, row_b) in tn_rdm.iter().zip(&sv_rdm) {
            for (a, b) in row_a.iter().zip(row_b) {
                assert!((a - b).norm() < EPS, "seed {seed}: {a} vs {b}");
            }
        }

        let obs = [vec![PauliTerm::x(1)], vec![PauliTerm::z(1)]];
        let sv_exp = sv.pauli_expectations(&obs).unwrap();
        let tn_exp = tn.pauli_expectations(&obs).unwrap();
        for (a, b) in tn_exp.iter().zip(&sv_exp) {
            assert!((a - b).abs() < EPS, "seed {seed}: {a} vs {b}");
        }
    }
}

#[test]
fn test_downstream_unitary_pruned_after_measure_closes_internal_leg() {
    let mut circuit = Circuit::new(6, 1);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    circuit.add_measure(0, 0);
    circuit.add_gate(Gate::H, &[1]);
    circuit.add_gate(Gate::Rz(0.5), &[1]);
    circuit.add_gate(Gate::H, &[2]);
    circuit.add_gate(Gate::Cx, &[2, 3]);
    circuit.add_gate(Gate::Ry(0.8), &[4]);
    circuit.add_gate(Gate::Cx, &[4, 5]);

    for seed in [42u64, 17] {
        let mut sv = StatevectorBackend::new(seed);
        sv.init(6, 1).unwrap();
        let mut tn = TensorNetworkBackend::new(seed);
        tn.init(6, 1).unwrap();
        for inst in &circuit.instructions {
            sv.apply(inst).unwrap();
            tn.apply(inst).unwrap();
        }
        assert!(!tn.is_unitary[0]);
        assert!(tn.is_unitary[1]);

        // Only |0>_0, |0>_1, H(0), Cx(0, 1)+Measure(0) are in the doubled cone;
        // H(1), Rz(0.5, 1), and qubits 2..6 are pruned.
        let doubled = tn.double_for_partial_trace(&[0]);
        assert_eq!(doubled.len(), 8);

        let mut leg_counts = std::collections::HashMap::<LegId, usize>::new();
        for tensor in &doubled {
            for &leg in &tensor.legs {
                *leg_counts.entry(leg).or_insert(0) += 1;
            }
        }
        let open_ket = tn.output_legs[0];
        let open_bra = open_ket + tn.next_leg;
        for (leg, count) in leg_counts {
            let expected_count = if leg == open_ket || leg == open_bra {
                1
            } else {
                2
            };
            assert_eq!(count, expected_count, "leg {leg} count");
        }

        let obs = [vec![PauliTerm::z(0)], vec![PauliTerm::z(1)]];
        let sv_exp = sv.pauli_expectations(&obs).unwrap();
        let tn_exp = tn.pauli_expectations(&obs).unwrap();
        for (a, b) in tn_exp.iter().zip(&sv_exp) {
            assert!((a - b).abs() < EPS, "seed {seed}: {a} vs {b}");
        }
    }
}

#[test]
fn test_apply_1q_matrix_shrink_entangled_and_disconnected() {
    let proj_half = [
        [Complex64::new(0.5, 0.0), Complex64::new(0.0, 0.0)],
        [Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0)],
    ];

    // Entangled: H(0) -> Cx(0, 1) -> shrink(0)
    let mut tn = TensorNetworkBackend::new(42);
    tn.init(2, 0).unwrap();
    tn.apply(&Instruction::Gate {
        gate: Gate::H,
        targets: smallvec::smallvec![0],
    })
    .unwrap();
    tn.apply(&Instruction::Gate {
        gate: Gate::Cx,
        targets: smallvec::smallvec![0, 1],
    })
    .unwrap();
    tn.apply_1q_matrix(0, &proj_half).unwrap();
    assert!(!tn.is_unitary[0]);
    assert!(tn.is_unitary[1]);

    let exps = tn
        .pauli_expectations(&[vec![PauliTerm::z(0)], vec![PauliTerm::z(1)]])
        .unwrap();
    assert!((exps[0] - 1.0).abs() < EPS, "{}", exps[0]);
    assert!((exps[1] - 1.0).abs() < EPS, "{}", exps[1]);
    let rdm1 = tn.reduced_density_matrix(&[1]).unwrap();
    assert!((rdm1[0].re - 1.0).abs() < EPS);
    assert!(rdm1[3].re.abs() < EPS);

    // Disconnected: shrink(0), H(1), and unitary component (2, 3)
    let mut disc = TensorNetworkBackend::new(42);
    disc.init(4, 0).unwrap();
    disc.apply_1q_matrix(0, &proj_half).unwrap();
    disc.apply(&Instruction::Gate {
        gate: Gate::H,
        targets: smallvec::smallvec![1],
    })
    .unwrap();
    disc.apply(&Instruction::Gate {
        gate: Gate::H,
        targets: smallvec::smallvec![2],
    })
    .unwrap();
    disc.apply(&Instruction::Gate {
        gate: Gate::Cx,
        targets: smallvec::smallvec![2, 3],
    })
    .unwrap();

    // Querying X(1) keeps non-unitary qubit 0 (2 tensors) and open qubit 1 (2 tensors),
    // pruning (2, 3), so 4 ket tensors double to 8.
    let mut axes = [None; 4];
    axes[1] = Some(PauliAxis::X);
    assert_eq!(disc.double_cone(|q| axes[q].is_some()).len(), 8);

    let disc_exps = disc
        .pauli_expectations(&[vec![PauliTerm::x(1)], vec![PauliTerm::z(1)]])
        .unwrap();
    assert!((disc_exps[0] - 1.0).abs() < EPS, "{}", disc_exps[0]);
    assert!(disc_exps[1].abs() < EPS, "{}", disc_exps[1]);
}

#[test]
fn test_non_unitary_gate_variants_track_unitarity() {
    use crate::gates::{BatchPhaseData, DiagEntry, DiagonalBatchData, McuData, Multi2qData};

    let zero = Complex64::new(0.0, 0.0);
    let one = Complex64::new(1.0, 0.0);

    // Non-unitary Gate::Fused2q (Kraus 2q style) on (0, 1), entangled with qubit 2.
    let mut tn = TensorNetworkBackend::new(42);
    tn.init(3, 0).unwrap();
    tn.apply(&Instruction::Gate {
        gate: Gate::H,
        targets: smallvec::smallvec![0],
    })
    .unwrap();
    tn.apply(&Instruction::Gate {
        gate: Gate::H,
        targets: smallvec::smallvec![1],
    })
    .unwrap();
    tn.apply(&Instruction::Gate {
        gate: Gate::Cx,
        targets: smallvec::smallvec![1, 2],
    })
    .unwrap();
    let kraus_2q = [
        [Complex64::new(0.6, 0.0), zero, zero, zero],
        [zero, Complex64::new(0.6, 0.0), zero, zero],
        [zero, zero, zero, zero],
        [zero, zero, zero, zero],
    ];
    tn.apply(&Instruction::Gate {
        gate: Gate::Fused2q(Box::new(kraus_2q)),
        targets: smallvec::smallvec![0, 1],
    })
    .unwrap();
    assert!(!tn.is_unitary[0]);
    assert!(!tn.is_unitary[1]);
    assert!(tn.is_unitary[2]);

    // After projecting qubit 0 to |0>, qubit 1 stays in |0>+|1> and qubit 2 is
    // maximally mixed via Cx(1, 2): <Z(0)> = 1, <Z(1)> = 0, <Z(2)> = 0, <Z(1)Z(2)> = 1.
    let exps = tn
        .pauli_expectations(&[
            vec![PauliTerm::z(0)],
            vec![PauliTerm::z(1)],
            vec![PauliTerm::z(2)],
            vec![PauliTerm::z(1), PauliTerm::z(2)],
        ])
        .unwrap();
    assert!((exps[0] - 1.0).abs() < EPS, "{}", exps[0]);
    assert!(exps[1].abs() < EPS, "{}", exps[1]);
    assert!(exps[2].abs() < EPS, "{}", exps[2]);
    assert!((exps[3] - 1.0).abs() < EPS, "{}", exps[3]);

    // Check remaining matrix/phase variants including NaN handling.
    let mut variants = TensorNetworkBackend::new(42);
    variants.init(11, 0).unwrap();
    let nan_mat_2 = [[Complex64::new(f64::NAN, 0.0), zero], [zero, one]];
    let bad_mat_2 = [[Complex64::new(0.5, 0.0), zero], [zero, one]];
    let mut bad_mat_4 = Gate::Cx.matrix_4x4();
    bad_mat_4[0][0] = Complex64::new(0.5, 0.0);

    // Unitary Fused & Cu keep unitarity true.
    variants
        .apply(&Instruction::Gate {
            gate: Gate::Fused(Box::new(Gate::H.matrix_2x2())),
            targets: smallvec::smallvec![10],
        })
        .unwrap();
    variants
        .apply(&Instruction::Gate {
            gate: Gate::Cu(Box::new(Gate::X.matrix_2x2())),
            targets: smallvec::smallvec![9, 10],
        })
        .unwrap();
    assert!(variants.is_unitary[9] && variants.is_unitary[10]);

    // Non-unitary / NaN payloads clear only their affected qubits.
    variants
        .apply(&Instruction::Gate {
            gate: Gate::Fused(Box::new(nan_mat_2)),
            targets: smallvec::smallvec![0],
        })
        .unwrap();
    variants
        .apply(&Instruction::Gate {
            gate: Gate::Cu(Box::new(bad_mat_2)),
            targets: smallvec::smallvec![1, 2],
        })
        .unwrap();
    variants
        .apply(&Instruction::Gate {
            gate: Gate::Mcu(Box::new(McuData::new(bad_mat_2, 2))),
            targets: smallvec::smallvec![3, 4, 5],
        })
        .unwrap();
    variants
        .apply(&Instruction::Gate {
            gate: Gate::MultiFused(Box::new(MultiFusedData::new(vec![
                (6, Gate::H.matrix_2x2()),
                (7, bad_mat_2),
            ]))),
            targets: smallvec::smallvec![6, 7],
        })
        .unwrap();
    variants
        .apply(&Instruction::Gate {
            gate: Gate::Multi2q(Box::new(Multi2qData::new(vec![(8, 9, bad_mat_4)]))),
            targets: smallvec::smallvec![8, 9],
        })
        .unwrap();
    assert!(!variants.is_unitary[0]);
    assert!(!variants.is_unitary[1] && !variants.is_unitary[2]);
    assert!(!variants.is_unitary[3] && !variants.is_unitary[4] && !variants.is_unitary[5]);
    assert!(variants.is_unitary[6]);
    assert!(!variants.is_unitary[7]);
    assert!(!variants.is_unitary[8] && !variants.is_unitary[9]);
    assert!(variants.is_unitary[10]);

    let mut diag = TensorNetworkBackend::new(42);
    diag.init(5, 0).unwrap();
    diag.apply(&Instruction::Gate {
        gate: Gate::BatchPhase(Box::new(BatchPhaseData::new([
            (1, Complex64::new(0.0, 1.0)),
            (2, Complex64::new(2.0, 0.0)),
        ]))),
        targets: smallvec::smallvec![0],
    })
    .unwrap();
    assert!(!diag.is_unitary[0] && diag.is_unitary[1] && !diag.is_unitary[2]);

    diag.apply(&Instruction::Gate {
        gate: Gate::DiagonalBatch(Box::new(DiagonalBatchData::new(vec![
            DiagEntry::Phase1q {
                qubit: 3,
                d0: one,
                d1: Complex64::new(0.0, -1.0),
            },
            DiagEntry::Parity2q {
                q0: 1,
                q1: 4,
                same: one,
                diff: Complex64::new(f64::NAN, 0.0),
            },
        ]))),
        targets: smallvec::smallvec![1, 3, 4],
    })
    .unwrap();
    assert!(diag.is_unitary[3]);
    assert!(!diag.is_unitary[1] && !diag.is_unitary[4]);
}

#[test]
fn test_sample_native_restores_is_unitary_across_shots() {
    let n = 8;
    let mut tn = loaded_backend(&crate::circuits::cz_chain_circuit(n, 3, 42));
    assert!(tn.is_unitary.iter().all(|&u| u));

    let before = planner_calls();
    let _ = tn.sample_native(4, 42).unwrap();
    assert_eq!(planner_calls() - before, n);
    assert!(tn.is_unitary.iter().all(|&u| u));
}

#[test]
fn test_sample_sweep_preflight_respects_cap_slices_and_tolerance() {
    let n = 6;
    let circuit = crate::circuits::hardware_efficient_ansatz(n, 4, 42);

    // Find the unsliced peak of qubit 0's marginal and pick a cap strictly below it.
    let base = loaded_backend(&circuit);
    let network = base.double_for_partial_trace(&[0]);
    let unsliced_peak = plan_with_restarts(&network).peak;
    let cap_qubits = (unsliced_peak.ilog2() as usize) - 1;
    assert!(
        unsliced_peak > (1 << cap_qubits),
        "unsliced peak {unsliced_peak}"
    );

    // 1. Exact with enough slice budget: preflight computes the sliced peak (<= cap).
    let sliced_limits = ResolvedLimits::resolve(Some(
        &crate::Limits::new()
            .max_tn_peak_qubits(cap_qubits)
            .max_tn_slices(1024),
    ));
    let mut sliced_tn = TensorNetworkBackend::with_limits(42, None, &sliced_limits);
    sliced_tn.init(n, 0).unwrap();
    for inst in &circuit.instructions {
        sliced_tn.apply(inst).unwrap();
    }
    let mut slot = None;
    let sliced_probe = preflight_peak(
        &network,
        Some(&mut slot),
        sliced_tn.contraction_limits(),
        sliced_tn.name(),
        "native sampling",
    )
    .expect("sliceable marginal passes preflight");
    assert!(sliced_probe <= sliced_limits.tn_peak_elements());
    assert!(sliced_probe < unsliced_peak);
    assert!(sliced_tn.sample_native(2, 42).is_ok());

    // 2. Exact with slice budget 1 (cannot slice): preflight fails with ResourceLimit.
    let unsliced_limits = ResolvedLimits::resolve(Some(
        &crate::Limits::new()
            .max_tn_peak_qubits(cap_qubits)
            .max_tn_slices(1),
    ));
    let mut unsliced_tn = TensorNetworkBackend::with_limits(42, None, &unsliced_limits);
    unsliced_tn.init(n, 0).unwrap();
    for inst in &circuit.instructions {
        unsliced_tn.apply(inst).unwrap();
    }
    let err = unsliced_tn.sample_native(2, 42).unwrap_err();
    match err {
        crate::error::PrismError::ResourceLimit(data) => {
            assert_eq!(data.knob, Some(crate::limits::LimitKnob::TnPeakQubits));
            assert!(data.operation.contains("native sampling"));
        }
        other => panic!("expected TnPeakQubits ResourceLimit, got {other:?}"),
    }

    // 3. Bounded with tolerance and slice budget 1: preflight respects tolerance and
    // caps the reservation at peak_cap rather than rejecting on slice budget.
    let mut bounded_tn = TensorNetworkBackend::with_limits(42, Some(0.5), &unsliced_limits);
    bounded_tn.init(n, 0).unwrap();
    for inst in &circuit.instructions {
        bounded_tn.apply(inst).unwrap();
    }
    let bounded_probe = preflight_peak(
        &network,
        None,
        bounded_tn.contraction_limits(),
        bounded_tn.name(),
        "native sampling",
    )
    .expect("bounded contraction passes preflight");
    assert_eq!(bounded_probe, unsliced_limits.tn_peak_elements());
    bounded_tn.sample_native(2, 42).unwrap();
}

fn has_statevector_batch_gate(insts: &[Instruction]) -> bool {
    insts.iter().any(|inst| match inst {
        Instruction::Gate { gate, .. } => matches!(
            gate,
            Gate::MultiFused(_)
                | Gate::Multi2q(_)
                | Gate::MultiPauliRot(_)
                | Gate::BatchRzz(_)
                | Gate::BatchPhase(_)
                | Gate::DiagonalBatch(_)
        ),
        Instruction::Region(region) => has_statevector_batch_gate(region.body()),
        _ => false,
    })
}

#[test]
fn test_capped_hea_sampling_skips_host_tile_reordering() {
    let raw = crate::circuits::hardware_efficient_ansatz(16, 4, 0xDEAD_BEEF);
    let mut circuit = raw.clone();
    circuit.measure_all();

    let tn = TensorNetworkBackend::new(42);
    let fused = crate::sim::fuse_for_backend(&tn, &raw);
    assert!(
        !has_statevector_batch_gate(&fused.instructions),
        "TensorNetwork fusion must not emit host-tiled or diagonal batches"
    );
    let pairs: Vec<(usize, usize)> = fused
        .instructions
        .iter()
        .filter_map(|inst| match inst {
            Instruction::Gate { targets, .. } if targets.len() == 2 => {
                Some((targets[0], targets[1]))
            }
            _ => None,
        })
        .collect();
    let expected_pairs: Vec<(usize, usize)> =
        (0..4).flat_map(|_| (0..15).map(|q| (q, q + 1))).collect();
    assert_eq!(pairs, expected_pairs);

    // Unconditioned marginal peaks stay deterministic and <= 2^14 regardless of host tile size.
    let loaded = loaded_backend(&fused);
    let peaks: Vec<usize> = (0..16)
        .map(|q| plan_with_restarts(&loaded.double_for_partial_trace(&[q])).peak)
        .collect();
    assert_eq!(
        peaks,
        vec![
            64, 256, 256, 1024, 1024, 4096, 1024, 4096, 1024, 16384, 1024, 16384, 4096, 16384,
            4096, 4096,
        ]
    );

    // Exact capped sampling succeeds deterministically at cap 11 and matches statevector marginals.
    let limits = crate::Limits::new()
        .max_probability_qubits(8)
        .max_tn_peak_qubits(11);
    let shots = crate::sim::simulate(&circuit)
        .backend(crate::BackendKind::TensorNetwork)
        .limits(limits)
        .seed(42)
        .shots(8)
        .unwrap();
    assert_eq!(shots.shots.len(), 8);
    assert_eq!(shots.metadata.exactness, crate::metadata::Exactness::Exact);

    let mut sv = StatevectorBackend::new(42);
    sv.init(16, 0).unwrap();
    sv.apply_instructions(&raw.instructions).unwrap();
    for q in [0, 8, 15] {
        let tn_p1 = loaded.reduced_density_matrix_1q(q).unwrap()[1][1].re;
        let sv_p1 = sv.reduced_density_matrix_1q(q).unwrap()[1][1].re;
        assert!(
            (tn_p1 - sv_p1).abs() < EPS,
            "qubit {q} marginal mismatch: tn={tn_p1}, sv={sv_p1}"
        );
    }
}

#[test]
fn test_tensor_network_fusion_skips_staging_and_region_batches() {
    let n = 24;
    let mut circuit = crate::circuits::hardware_efficient_ansatz(n, 2, 42);
    circuit.num_classical_bits = 1;
    let mut body = Vec::new();
    for q in 0..n {
        body.push(Instruction::Gate {
            gate: Gate::Ry(0.3),
            targets: smallvec::smallvec![q],
        });
        body.push(Instruction::Gate {
            gate: Gate::Rz(0.4),
            targets: smallvec::smallvec![q],
        });
    }
    for q in 0..n - 1 {
        body.push(Instruction::Gate {
            gate: Gate::Cx,
            targets: smallvec::smallvec![q, q + 1],
        });
    }
    circuit.instructions.push(Instruction::Region(Box::new(
        crate::circuit::GuardedRegion::new(crate::circuit::ClassicalCondition::BitIsOne(0), body),
    )));
    circuit.add_gate(Gate::Cu(Box::new(Gate::H.matrix_2x2())), &[0, 1]);

    let tn = TensorNetworkBackend::new(42);
    let fused = crate::sim::fuse_for_backend(&tn, &circuit);
    assert!(!has_statevector_batch_gate(&fused.instructions));
    assert!(fused.instructions.len() < circuit.instructions.len());
}

#[test]
fn test_prepared_circuit_tensor_network_skips_statevector_batching() {
    let template = crate::circuits::hardware_efficient_ansatz(16, 4, 0xDEAD_BEEF);
    let params = crate::circuit::Parameters::all_rotations(&template);
    let values: Vec<f64> = (0..params.num_slots())
        .map(|i| 0.1 + 0.03 * (i as f64))
        .collect();

    let mut prepared = crate::PreparedCircuit::with_backend(
        template.clone(),
        params.clone(),
        crate::BackendKind::TensorNetwork,
    )
    .unwrap();
    assert!(prepared.reuses_fusion_plan());

    let bound = params.bind(&template, &values).unwrap();
    let direct_fused = crate::sim::fuse_for_backend(&TensorNetworkBackend::new(42), &bound);
    let prepared_fused = prepared.bind_fused(&values).unwrap();
    assert!(!has_statevector_batch_gate(&prepared_fused.instructions));
    assert_eq!(
        prepared_fused.instructions.len(),
        direct_fused.instructions.len()
    );

    let obs = [
        vec![crate::PauliTerm::z(0)],
        vec![crate::PauliTerm::z(8)],
        vec![crate::PauliTerm::z(15)],
    ];
    let tn_vals = prepared.expectation_values(&values, &obs, 42).unwrap();
    let sv_vals = crate::sim::simulate(&bound)
        .backend(crate::BackendKind::Statevector)
        .seed(42)
        .expectation_values(&obs)
        .unwrap();
    for (q_idx, (&tn_v, &sv_v)) in tn_vals.iter().zip(&sv_vals).enumerate() {
        assert!(
            (tn_v - sv_v).abs() < EPS,
            "observable {q_idx} mismatch: tn={tn_v}, sv={sv_v}"
        );
    }
}

#[test]
fn plan_bounded_expectations_declines_wide_mcu_without_allocating() {
    let n = 18;
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::H, &[q]);
    }
    let z_mat = [
        [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
        [Complex64::new(0.0, 0.0), Complex64::new(-1.0, 0.0)],
    ];
    let targets: Vec<usize> = (0..n).collect();
    c.add_gate(
        Gate::Mcu(Box::new(crate::gates::McuData::new(z_mat, (n - 1) as u8))),
        &targets,
    );
    let obs = [vec![crate::PauliTerm::x(0)]];
    assert!(plan_bounded_expectations(&c, &obs, AUTO_EXPECTATION_PEAK_BOUND, usize::MAX).is_none());
}

#[test]
fn planner_and_slicer_saturate_on_64_plus_binary_legs() {
    use super::plan::{TensorMeta, contraction_result_size, plan_pairs};
    use super::slice::sliced_cost;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;
    use smallvec::SmallVec;

    let big = TensorMeta {
        shape: SmallVec::from_elem(2, 64),
        legs: (0..64).collect(),
    };
    assert_eq!(big.num_elements(), usize::MAX);

    let bigger = TensorMeta {
        shape: SmallVec::from_elem(2, 70),
        legs: (0..70).collect(),
    };
    assert_eq!(bigger.num_elements(), usize::MAX);

    let a = TensorMeta {
        shape: SmallVec::from_elem(2, 34),
        legs: (0..34).collect(),
    };
    let b = TensorMeta {
        shape: SmallVec::from_elem(2, 34),
        legs: (33..67).collect(),
    };
    let c = TensorMeta {
        shape: SmallVec::from_elem(2, 3),
        legs: smallvec::smallvec![66, 67, 68],
    };
    assert_eq!(contraction_result_size(&a, &b), usize::MAX);

    let metas = vec![a, b, c];
    let exact = plan_pairs(metas.clone(), None, usize::MAX, usize::MAX)
        .expect("saturating exact plan completes");
    assert_eq!(exact.peak, usize::MAX);
    assert_eq!(exact.total, usize::MAX);

    let mut rng = ChaCha8Rng::seed_from_u64(7);
    let noisy = plan_pairs(metas.clone(), Some((&mut rng, 0.5)), usize::MAX, usize::MAX)
        .expect("saturating noisy plan completes");
    assert_eq!(noisy.peak, usize::MAX);
    assert_eq!(noisy.total, usize::MAX);

    let cost = sliced_cost(&metas, &exact, &[], 1 << 20);
    assert_eq!(cost.peak, usize::MAX);
    assert_eq!(cost.total, usize::MAX);
}

#[test]
fn scalar_expectations_support_multi_qubit_pauli_rot_and_qft_block() {
    use crate::gates::{MultiPauliRotData, PauliRotData, pauli_rot_masks};
    use crate::pauli::PauliAxis;

    let mut c = Circuit::new(4, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Ry(0.45), &[1]);
    c.add_gate(Gate::Rx(-0.3), &[2]);
    c.add_gate(Gate::H, &[3]);
    c.add_gate(
        Gate::PauliRot(Box::new(PauliRotData {
            theta: 0.72,
            axes: vec![PauliAxis::X, PauliAxis::Y, PauliAxis::Z],
        })),
        &[0, 1, 2],
    );
    let (x0, z0, _) = pauli_rot_masks(&[0, 2, 3], &[PauliAxis::Y, PauliAxis::X, PauliAxis::Z]);
    let (x1, z1, _) = pauli_rot_masks(&[1, 2, 3], &[PauliAxis::Z, PauliAxis::Y, PauliAxis::X]);
    let multi = MultiPauliRotData {
        rotations: vec![(x0, z0, 0.53), (x1, z1, -0.41)],
    };
    c.add_gate(Gate::MultiPauliRot(Box::new(multi)), &[0, 1, 2, 3]);
    c.add_gate(
        Gate::QftBlock {
            start: 0,
            num: 3,
            inverse: false,
            swaps: true,
            big_endian: false,
        },
        &[0, 1, 2],
    );

    let observables = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::x(1), PauliTerm::z(2)],
        vec![PauliTerm::y(0), PauliTerm::z(3)],
    ];
    let limits = ResolvedLimits::process_default();

    let mut sv = StatevectorBackend::new(42);
    sv.init(c.num_qubits, 0).unwrap();
    sv.apply_instructions(&c.instructions).unwrap();
    let expected = sv.pauli_expectations(&observables).unwrap();

    let planned = plan_expectations(&c, &observables, &limits)
        .unwrap()
        .contract(&limits)
        .unwrap();
    let bounded = plan_bounded_expectations(&c, &observables, 1 << 16, usize::MAX)
        .unwrap()
        .unwrap()
        .contract(&limits)
        .unwrap();

    let sim_vals = crate::sim::simulate(&c)
        .backend(crate::BackendKind::TensorNetwork)
        .seed(42)
        .expectation_values(&observables)
        .unwrap();

    for (i, obs) in observables.iter().enumerate() {
        let single = expectation_zero_state(&c, obs, &limits).unwrap();
        assert!(
            (single - expected[i]).abs() < EPS,
            "expectation_zero_state[{i}]: got {single} vs {}",
            expected[i]
        );
        assert!(
            (planned[i] - expected[i]).abs() < EPS,
            "plan_expectations[{i}]: got {} vs {}",
            planned[i],
            expected[i]
        );
        assert!(
            (bounded[i] - expected[i]).abs() < EPS,
            "plan_bounded_expectations[{i}]: got {} vs {}",
            bounded[i],
            expected[i]
        );
        assert!(
            (sim_vals[i] - expected[i]).abs() < EPS,
            "simulate::expectation_values[{i}]: got {} vs {}",
            sim_vals[i],
            expected[i]
        );
    }
}

#[test]
fn buffer_pool_reuses_capacity_after_shorter_take() {
    use super::tensor::BufferPool;

    let mut pool = BufferPool::default();
    let big = 1 << 16;
    let med = 1 << 15;
    let buf = vec![Complex64::new(1.0, 0.0); big];
    let ptr = buf.as_ptr();
    pool.give(buf);

    let shrunk = pool.take(med);
    assert_eq!(shrunk.len(), med);
    assert_eq!(shrunk.as_ptr(), ptr);
    pool.give(shrunk);

    let full = pool.take(big);
    assert_eq!(full.len(), big);
    assert_eq!(full.as_ptr(), ptr);
}

#[test]
fn transpose_tiled_and_peeled_paths_match_reference() {
    use super::tensor::{Tensor, transpose};

    fn ref_transpose(t: &Tensor, perm: &[usize]) -> Vec<Complex64> {
        let rank = t.rank();
        let mut src_strides = vec![1usize; rank];
        for i in (0..rank.saturating_sub(1)).rev() {
            src_strides[i] = src_strides[i + 1] * t.shape[i + 1];
        }
        let out_shape: Vec<usize> = perm.iter().map(|&p| t.shape[p]).collect();
        let total: usize = out_shape.iter().product();
        let mut out = vec![Complex64::new(0.0, 0.0); total];
        let mut coords = vec![0usize; rank];
        for slot in &mut out {
            let mut src_idx = 0usize;
            for (new_ax, &old_ax) in perm.iter().enumerate() {
                src_idx += coords[new_ax] * src_strides[old_ax];
            }
            *slot = t.data[src_idx];
            for ax in (0..rank).rev() {
                coords[ax] += 1;
                if coords[ax] < out_shape[ax] {
                    break;
                }
                coords[ax] = 0;
            }
        }
        out
    }

    let cases: &[(&[usize], &[usize])] = &[
        (&[3, 2], &[1, 0]),
        (&[4, 5, 2], &[2, 0, 1]),
        (&[2, 3, 5, 4], &[0, 3, 1, 2]),
        (&[2, 3, 2, 5, 2], &[4, 1, 3, 0, 2]),
        (&[64, 256, 2], &[2, 0, 1]),
        (&[64, 128, 4], &[0, 2, 1]),
        (&[32, 128, 8], &[2, 0, 1]),
    ];

    for &(shape, perm) in cases {
        let n: usize = shape.iter().product();
        let data: Vec<Complex64> = (0..n)
            .map(|i| Complex64::new((i as f64) * 0.25, -((i % 17) as f64)))
            .collect();
        let tensor = Tensor {
            data,
            shape: smallvec::SmallVec::from_slice(shape),
            legs: (0..shape.len()).collect(),
        };
        let got = transpose(&tensor, perm);
        let want = ref_transpose(&tensor, perm);
        assert_eq!(got.data, want, "shape={shape:?} perm={perm:?}");
    }
}

#[test]
fn contract_mid_size_matches_naive_product() {
    use super::tensor::{Tensor, contract};

    let (m, k, n) = (32usize, 16usize, 32usize);
    let a = Tensor {
        data: (0..m * k)
            .map(|i| Complex64::new(((i % 13) as f64) - 6.0, ((i % 7) as f64) - 3.0))
            .collect(),
        shape: smallvec::smallvec![m, k],
        legs: smallvec::smallvec![0, 1],
    };
    let b = Tensor {
        data: (0..k * n)
            .map(|i| Complex64::new(((i % 11) as f64) - 5.0, ((i % 5) as f64) - 2.0))
            .collect(),
        shape: smallvec::smallvec![k, n],
        legs: smallvec::smallvec![1, 2],
    };
    let got = contract(&a, &b);
    for i in 0..m {
        for j in 0..n {
            let mut sum = Complex64::new(0.0, 0.0);
            for p in 0..k {
                sum += a.data[i * k + p] * b.data[p * n + j];
            }
            assert!(
                (got.data[i * n + j] - sum).norm() < 1e-10,
                "mismatch at ({i}, {j})"
            );
        }
    }
}

#[test]
fn partial_trace_drops_disconnected_collapsed_components() {
    let mut c = Circuit::new(4, 1);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::H, &[2]);
    c.add_gate(Gate::Cx, &[2, 3]);
    c.add_measure(0, 0);

    let mut tn = TensorNetworkBackend::new(42);
    tn.init(4, 1).unwrap();
    for inst in &c.instructions {
        tn.apply(inst).unwrap();
    }

    let kept = tn.double_for_partial_trace(&[2]);
    assert_eq!(kept.len(), 8, "only block [2, 3] doubled (4 ket + 4 bra)");

    let rho = tn.reduced_density_matrix_1q(2).unwrap();
    assert!((rho[0][0].re - 0.5).abs() < EPS);
    assert!((rho[1][1].re - 0.5).abs() < EPS);
}

#[test]
fn parallel_sample_sweep_matches_uncached_on_disjoint_and_shared_owner() {
    let mut c = Circuit::new(8, 0);
    for block in 0..4 {
        let q = block * 2;
        c.add_gate(Gate::Ry(0.7 + 0.2 * block as f64), &[q]);
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    let mut tn = loaded_backend(&c);
    let cached = tn.sample_native(16, 42).unwrap();
    let uncached = tn.sample_sweep(16, 42, None).unwrap();
    assert_eq!(cached.words(), uncached.words());
}

#[test]
fn split_diagonal_rank4_preserves_slot_indices_and_contraction_value() {
    use super::plan::split_diagonal_rank4;

    let mut c = Circuit::new(4, 0);
    for q in 0..4 {
        c.add_gate(Gate::H, &[q]);
    }
    c.add_gate(Gate::Cz, &[0, 1]);
    c.add_gate(Gate::Rzz(0.65), &[1, 2]);
    c.add_gate(Gate::Cx, &[2, 3]);
    c.add_gate(Gate::Rx(0.4), &[1]);
    c.add_gate(Gate::Cz, &[2, 3]);

    let obs = [PauliTerm::z(0), PauliTerm::x(2)];
    let orig = ScalarExpectationNetwork::for_observable(&c, &obs).unwrap();
    let orig_len = orig.tensors.len();
    let orig_plan = plan_with_restarts(&orig.tensors);
    let mut orig_work = orig.tensors.clone();
    let orig_val = replay_plan(&mut orig_work, &orig_plan).data[0];

    let mut split = orig.tensors.clone();
    assert!(split_diagonal_rank4(&mut split) > 0);
    assert!(split.len() > orig_len);
    // Pauli tensors sit at the tail of the original network; replacing the left
    // factor in place and pushing the right keeps their original slot indices.
    assert_eq!(split[orig_len - 1].shape, orig.tensors[orig_len - 1].shape);
    assert_eq!(split[orig_len - 1].legs, orig.tensors[orig_len - 1].legs);

    let split_plan = plan_with_restarts(&split);
    let split_val = replay_plan(&mut split, &split_plan).data[0];
    assert!(
        (orig_val - split_val).norm() < EPS,
        "split value {split_val} differs from dense {orig_val}"
    );
}

#[test]
fn diagonal_split_reduces_qaoa_amplitude_peak_and_matches_dense() {
    use super::plan::split_diagonal_rank4;
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    let n = 16usize;
    let mut rng = ChaCha8Rng::seed_from_u64(0xDEAD_BEEF);
    let mut edges = Vec::new();
    for i in 0..n {
        edges.push((i, (i + 1) % n));
    }
    let mut perm: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        let j = rng.random_range(0..=i);
        perm.swap(i, j);
    }
    for &[a, b] in perm.as_chunks::<2>().0 {
        let (u, v) = (a.min(b), a.max(b));
        if v != (u + 1) % n && !(u == 0 && v == n - 1) {
            edges.push((u, v));
        }
    }
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::H, &[q]);
    }
    for layer in 0..3 {
        for &(u, v) in &edges {
            c.add_gate(Gate::Rzz(0.3 + 0.2 * layer as f64), &[u, v]);
        }
        for q in 0..n {
            c.add_gate(Gate::Rx(0.4 + 0.15 * layer as f64), &[q]);
        }
    }

    let mut sv = StatevectorBackend::new(42);
    sv.init(n, 0).unwrap();
    for inst in &c.instructions {
        sv.apply(inst).unwrap();
    }
    let sv_amp = sv.export_statevector().unwrap()[0];

    let mut tn = TensorNetworkBackend::new(42);
    tn.init(n, 0).unwrap();
    for inst in &c.instructions {
        tn.apply(inst).unwrap();
    }
    let tn_amp = tn.amplitudes_of(&[vec![false; n]]).unwrap()[0];
    assert!(
        (tn_amp - sv_amp).norm() < 1e-10,
        "tn amplitude {tn_amp} vs statevector {sv_amp}"
    );

    // Also verify split directly lowers peak on a 4x5 depth-8 CZ grid.
    let mut grid = Circuit::new(20, 0);
    let mut grng = ChaCha8Rng::seed_from_u64(0xDEAD_BEEF);
    let hp = std::f64::consts::FRAC_PI_2;
    for cyc in 0..8 {
        for q in 0..20 {
            let g = match grng.random_range(0..3) {
                0 => Gate::Rx(hp),
                1 => Gate::Ry(hp),
                _ => Gate::T,
            };
            grid.add_gate(g, &[q]);
        }
        let kind = cyc % 4;
        for r in 0..4 {
            for col in 0..5 {
                let q = r * 5 + col;
                if kind < 2 && col % 2 == kind && col + 1 < 5 {
                    grid.add_gate(Gate::Cz, &[q, q + 1]);
                }
                if kind >= 2 && r % 2 == kind - 2 && r + 1 < 4 {
                    grid.add_gate(Gate::Cz, &[q, q + 5]);
                }
            }
        }
    }
    let all_z: Vec<PauliTerm> = (0..20).map(PauliTerm::z).collect();
    let dense_net = ScalarExpectationNetwork::for_observable(&grid, &all_z).unwrap();
    let dense_peak = plan_with_restarts(&dense_net.tensors).peak;
    let mut split_tensors = dense_net.tensors.clone();
    assert!(split_diagonal_rank4(&mut split_tensors) > 0);
    let split_peak = plan_with_restarts(&split_tensors).peak;
    assert!(
        split_peak * 4 <= dense_peak,
        "expected >=4x peak drop on 4x5 CZ grid: split={split_peak} dense={dense_peak}"
    );
}

#[test]
fn memory_removed_greedy_reduces_high_depth_peak_and_matches_sv() {
    use super::expectation::ScalarExpectationNetwork;
    use super::plan::{
        HYPERCUT_CALLS, RESTART_CALLS, RESTART_PEAK_THRESHOLD, TensorMeta, greedy_plan,
        plan_mem_removed, plan_with_restarts,
    };
    use super::slice::replay_plan;

    let circuit = crate::circuits::brickwork_circuit(14, 14, 0xDEAD_BEEF);
    let terms = [PauliTerm::z(7)];
    let mut net = ScalarExpectationNetwork::for_observable(&circuit, &terms).unwrap();
    let greedy = greedy_plan(&net.tensors);
    let metas: Vec<TensorMeta> = net.tensors.iter().map(TensorMeta::of).collect();
    let mr =
        plan_mem_removed(metas, greedy.peak, greedy.total).expect("net size change pass completes");
    assert!(
        mr.peak < greedy.peak && mr.total < greedy.total,
        "expected net size change greedy to beat result size greedy: mr=({}, {}) vs greedy=({}, {})",
        mr.peak,
        mr.total,
        greedy.peak,
        greedy.total
    );

    let planned = plan_with_restarts(&net.tensors);
    assert_eq!((planned.peak, planned.total), (mr.peak, mr.total));
    let got = replay_plan(&mut net.tensors, &planned).data[0].re;
    let mut sv = StatevectorBackend::new(42);
    sv.init(14, 0).unwrap();
    sv.apply_instructions(&circuit.instructions).unwrap();
    let want = sv.pauli_expectations(&[terms.to_vec()]).unwrap()[0];
    assert!((got - want).abs() < EPS, "{got} vs {want}");

    // Deep 16-qubit brickwork probabilities stay at 2^16 instead of 2^18.
    let deep_brick = crate::circuits::brickwork_circuit(16, 8, 0xDEAD_BEEF);
    let tn = loaded_backend(&deep_brick);
    let brick_greedy = greedy_plan(&tn.tensors);
    let brick_plan = plan_with_restarts(&tn.tensors);
    assert!(brick_greedy.peak > (1 << 16));
    assert_eq!(brick_plan.peak, 1 << 16);

    // Wide deep HEA whose peak stays at or above RESTART_PEAK_THRESHOLD after
    // HyperCut skips the 64 noisy restarts once HyperCut completes.
    let hea = crate::circuits::hardware_efficient_ansatz(30, 10, 0xDEAD_BEEF);
    let hea_net =
        ScalarExpectationNetwork::for_observable(&hea, &[PauliTerm::z(0), PauliTerm::z(15)])
            .unwrap();
    HYPERCUT_CALLS.with(|calls| calls.set(0));
    RESTART_CALLS.with(|calls| calls.set(0));
    let hea_plan = plan_with_restarts(&hea_net.tensors);
    assert!(hea_plan.peak >= RESTART_PEAK_THRESHOLD);
    assert_eq!(HYPERCUT_CALLS.with(|calls| calls.get()), 1);
    assert_eq!(RESTART_CALLS.with(|calls| calls.get()), 0);
}

#[test]
fn compact_tensors_rules_match_statevector_across_circuit_families() {
    use super::fuse::compact_tensors;
    use super::slice::replay_plan;

    // 1. Random, brickwork, and CZ-chain circuits: Stage A and Stage B both
    //    reduce tensor count, stay idempotent, and match StatevectorBackend.
    let mut same_pair = Circuit::new(4, 0);
    same_pair.add_gate(Gate::Ry(0.3), &[0]);
    same_pair.add_gate(Gate::Rz(0.7), &[0]);
    same_pair.add_gate(Gate::H, &[1]);
    same_pair.add_gate(Gate::Cx, &[0, 1]);
    same_pair.add_gate(Gate::Rx(0.4), &[0]);
    same_pair.add_gate(Gate::Ry(0.5), &[1]);
    same_pair.add_gate(Gate::Cx, &[1, 0]);
    same_pair.add_gate(Gate::Cz, &[2, 3]);
    same_pair.add_gate(Gate::T, &[2]);
    same_pair.add_gate(Gate::Rzz(0.6), &[3, 2]);
    same_pair.add_gate(Gate::Cx, &[1, 2]);
    same_pair.add_gate(Gate::Rz(0.2), &[3]);

    let cases = [
        ("same_pair_r1_r2_r3_r4", same_pair),
        ("random_6q_d8", crate::circuits::random_circuit(6, 8, 42)),
        (
            "brickwork_6q_d6",
            crate::circuits::brickwork_circuit(6, 6, 42),
        ),
        (
            "cz_chain_6q_d5",
            crate::circuits::cz_chain_circuit(6, 5, 42),
        ),
    ];

    for (label, circuit) in &cases {
        let mut sv = StatevectorBackend::new(42);
        sv.init(circuit.num_qubits, 0).unwrap();
        sv.apply_instructions(&circuit.instructions).unwrap();
        let sv_probs = sv.probabilities().unwrap();
        let sv_rdm = sv.reduced_density_matrix_1q(0).unwrap();

        let tn = loaded_backend(circuit);
        let raw_len = tn.tensors.len();

        for preserve_diagonal in [true, false] {
            let mut compacted = tn.tensors.clone();
            assert!(
                compact_tensors(&mut compacted, preserve_diagonal).changed,
                "{label} preserve_diagonal={preserve_diagonal} should compact"
            );
            assert!(
                compacted.len() < raw_len,
                "{label} preserve_diagonal={preserve_diagonal}: {} vs {raw_len}",
                compacted.len()
            );
            assert!(
                !compact_tensors(&mut compacted, preserve_diagonal).changed,
                "{label} preserve_diagonal={preserve_diagonal} should be idempotent"
            );
            let plan = plan_with_restarts(&compacted);
            let contracted = replay_plan(&mut compacted, &plan);
            let target_order: Vec<LegId> = tn.output_legs.iter().rev().copied().collect();
            let perm: SmallVec<[usize; 6]> = target_order
                .iter()
                .map(|t| contracted.legs.iter().position(|l| l == t).unwrap())
                .collect();
            let ordered = super::tensor::transpose(&contracted, &perm);
            for (i, (amp, &want_p)) in ordered.data.iter().zip(&sv_probs).enumerate() {
                assert!(
                    (amp.norm_sqr() - want_p).abs() < 1e-10,
                    "{label} preserve_diagonal={preserve_diagonal} idx={i}: {} vs {want_p}",
                    amp.norm_sqr()
                );
            }
        }

        let tn_probs = tn.probabilities().unwrap();
        for (i, (&got, &want)) in tn_probs.iter().zip(&sv_probs).enumerate() {
            assert!(
                (got - want).abs() < 1e-10,
                "{label} probs[{i}]: {got} vs {want}"
            );
        }
        let tn_rdm = tn.reduced_density_matrix_1q(0).unwrap();
        for r in 0..2 {
            for c in 0..2 {
                assert!(
                    (tn_rdm[r][c] - sv_rdm[r][c]).norm() < 1e-10,
                    "{label} rdm[{r}][{c}]: {} vs {}",
                    tn_rdm[r][c],
                    sv_rdm[r][c]
                );
            }
        }
    }

    // 2. Mid-circuit measurement and reset: compaction stays exact across
    //    non-unitary collapses and matches StatevectorBackend for the same seed.
    let mut mid = Circuit::new(4, 2);
    mid.add_gate(Gate::H, &[0]);
    mid.add_gate(Gate::Ry(0.4), &[1]);
    mid.add_gate(Gate::Cz, &[0, 1]);
    mid.add_gate(Gate::Rx(0.7), &[1]);
    mid.add_gate(Gate::Cx, &[1, 2]);
    mid.add_measure(1, 0);
    mid.add_reset(0);
    mid.add_gate(Gate::H, &[0]);
    mid.add_gate(Gate::Rz(0.5), &[2]);
    mid.add_gate(Gate::Cz, &[0, 3]);
    mid.add_gate(Gate::Ry(0.9), &[3]);
    mid.add_measure(2, 1);

    for seed in [42u64, 7, 13] {
        let mut sv = StatevectorBackend::new(seed);
        sv.init(4, 2).unwrap();
        let mut tn = TensorNetworkBackend::new(seed);
        tn.init(4, 2).unwrap();
        for inst in &mid.instructions {
            sv.apply(inst).unwrap();
            tn.apply(inst).unwrap();
        }
        assert_eq!(tn.classical_results(), sv.classical_results());
        let sv_probs = sv.probabilities().unwrap();
        let tn_probs = tn.probabilities().unwrap();
        for (i, (&got, &want)) in tn_probs.iter().zip(&sv_probs).enumerate() {
            assert!(
                (got - want).abs() < 1e-10,
                "seed={seed} probs[{i}]: {got} vs {want}"
            );
        }
        let sv_rdm = sv.reduced_density_matrix_1q(3).unwrap();
        let tn_rdm = tn.reduced_density_matrix_1q(3).unwrap();
        for r in 0..2 {
            for c in 0..2 {
                assert!(
                    (tn_rdm[r][c] - sv_rdm[r][c]).norm() < 1e-10,
                    "seed={seed} rdm[{r}][{c}]"
                );
            }
        }
    }
}

#[test]
fn compact_tensors_preserve_diagonal_guards_cz_rzz_while_absorbing_diag_and_cx() {
    use super::fuse::compact_tensors;
    use super::plan::is_diagonal_rank4;

    let mut c = Circuit::new(4, 0);
    // Start with an entangler so initial |0> kets do not absorb the test 1q gates.
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Ry(0.3), &[0]);
    c.add_gate(Gate::Rz(0.5), &[1]);
    // Diagonal rank-4 gates with diagonal (Rz/T) and non-diagonal (H/Rx/Ry) neighbors.
    c.add_gate(Gate::Cz, &[1, 2]);
    c.add_gate(Gate::T, &[1]);
    c.add_gate(Gate::H, &[2]);
    c.add_gate(Gate::Rzz(0.4), &[2, 3]);
    c.add_gate(Gate::Rz(0.2), &[3]);
    c.add_gate(Gate::Rx(0.6), &[2]);
    // Non-diagonal CX absorbs adjacent non-diagonal 1q gates even in Stage A.
    c.add_gate(Gate::Cx, &[2, 3]);
    c.add_gate(Gate::Ry(0.8), &[3]);

    let tn = loaded_backend(&c);
    let mut stage_a = tn.tensors.clone();
    let res_a = compact_tensors(&mut stage_a, true);
    assert!(res_a.changed);

    // Both CZ and Rzz stay diagonal rank-4 in Stage A.
    let diag_count_a = stage_a.iter().filter(|t| is_diagonal_rank4(t)).count();
    assert_eq!(diag_count_a, 2);
    // Non-diagonal H/Rx between CZ/Rzz stay adjacent, so Stage B has work to do.
    assert!(res_a.has_stage_b_work);
    // T on q1 absorbed into CZ (no extra rank-2 left on q1's output).
    assert!(stage_a.len() < tn.tensors.len());

    let mut stage_b = stage_a.clone();
    let res_b = compact_tensors(&mut stage_b, false);
    assert!(res_b.changed);
    assert!(stage_b.len() < stage_a.len());
    assert!(!res_b.has_stage_b_work);

    // Pure CX circuit (HEA) has no diagonal rank-4 tensors, so Stage B is a no-op.
    let hea = crate::circuits::hardware_efficient_ansatz(6, 3, 42);
    let hea_tn = loaded_backend(&hea);
    let mut hea_stage_a = hea_tn.tensors.clone();
    let hea_res_a = compact_tensors(&mut hea_stage_a, true);
    assert!(hea_res_a.changed);
    assert!(!hea_res_a.has_stage_b_work);
    assert!(!compact_tensors(&mut hea_stage_a, false).changed);
}

#[test]
fn rdm_brick_14q_d40_matches_statevector_without_hypercut() {
    use super::plan::HYPERCUT_CALLS;

    let circuit = crate::circuits::brickwork_circuit(14, 40, 0xDEAD_BEEF);

    let mut sv = StatevectorBackend::new(42);
    sv.init(14, 0).unwrap();
    sv.apply_instructions(&circuit.instructions).unwrap();
    let want = sv.reduced_density_matrix_1q(7).unwrap();

    let tn = loaded_backend(&circuit);
    HYPERCUT_CALLS.with(|calls| calls.set(0));
    let got = tn.reduced_density_matrix_1q(7).unwrap();
    let hypercut_calls = HYPERCUT_CALLS.with(|calls| calls.get());

    assert_eq!(
        hypercut_calls, 0,
        "Stage B fusion should keep brick_14q_d40 RDM under HyperCut threshold"
    );
    for r in 0..2 {
        for c in 0..2 {
            assert!(
                (got[r][c] - want[r][c]).norm() < 1e-10,
                "rdm[{r}][{c}]: {} vs {}",
                got[r][c],
                want[r][c]
            );
        }
    }
}

#[test]
fn compact_tensors_direct_r3_all_axes_and_r4_branches_match_contract() {
    use super::fuse::compact_tensors;
    use super::tensor::{contract, transpose};

    let t_data: Vec<Complex64> = (0..16)
        .map(|i| Complex64::new(0.13 * (i as f64 + 1.0), -0.07 * ((i * 3 % 11) as f64 + 0.5)))
        .collect();
    let m_data: Vec<Complex64> = (0..4)
        .map(|i| Complex64::new(0.29 * (i as f64 + 1.0), 0.17 * ((i * 5 % 7) as f64 - 2.0)))
        .collect();
    let b_data: Vec<Complex64> = (0..16)
        .map(|i| Complex64::new(-0.11 * ((i * 7 % 13) as f64 + 1.0), 0.19 * (i as f64 + 0.3)))
        .collect();

    let assert_tensor_eq = |got: &Tensor, want: &Tensor, label: &str| {
        assert_eq!(got.rank(), want.rank(), "{label}: rank mismatch");
        let perm: SmallVec<[usize; 6]> = got
            .legs
            .iter()
            .map(|leg| {
                want.legs
                    .iter()
                    .position(|l| l == leg)
                    .expect("compacted legs match reference legs")
            })
            .collect();
        let aligned = transpose(want, &perm);
        assert_eq!(got.shape, aligned.shape, "{label}: shape mismatch");
        for (idx, (g, w)) in got.data.iter().zip(&aligned.data).enumerate() {
            assert!(
                (g - w).norm() < 1e-12,
                "{label} idx={idx}: got={g} want={w}"
            );
        }
    };

    // R3 across every rank-4 axis st in 0..4 and every rank-2 axis sm in 0..2.
    for st in 0..4 {
        for sm in 0..2 {
            let mut t_legs: SmallVec<[LegId; 6]> = smallvec::smallvec![10, 11, 12, 13];
            t_legs[st] = 0;
            let m_legs: SmallVec<[LegId; 6]> = if sm == 0 {
                smallvec::smallvec![0, 20]
            } else {
                smallvec::smallvec![20, 0]
            };
            let t = Tensor {
                data: t_data.clone(),
                shape: smallvec::smallvec![2, 2, 2, 2],
                legs: t_legs,
            };
            let m = Tensor {
                data: m_data.clone(),
                shape: smallvec::smallvec![2, 2],
                legs: m_legs,
            };
            let want = contract(&t, &m);
            let mut net = vec![t, m];
            assert!(compact_tensors(&mut net, false).changed);
            assert_eq!(net.len(), 1);
            assert_tensor_eq(&net[0], &want, &format!("R3 st={st} sm={sm}"));
        }
    }

    // R4 covering both sb0 ^ 2 != sb1 (normal & reversed qubit order) and sb0 ^ 2 == sb1.
    let r4_cases: [(&str, [LegId; 4], [LegId; 4]); 3] = [
        ("r4_normal", [0, 1, 10, 11], [20, 21, 0, 1]),
        ("r4_reversed", [0, 1, 10, 11], [21, 20, 1, 0]),
        ("r4_same_xor2_pair", [0, 10, 1, 11], [0, 20, 1, 21]),
    ];
    for (label, a_legs, b_legs) in r4_cases {
        let a = Tensor {
            data: t_data.clone(),
            shape: smallvec::smallvec![2, 2, 2, 2],
            legs: SmallVec::from_slice(&a_legs),
        };
        let b = Tensor {
            data: b_data.clone(),
            shape: smallvec::smallvec![2, 2, 2, 2],
            legs: SmallVec::from_slice(&b_legs),
        };
        let want = contract(&a, &b);
        let mut net = vec![a, b];
        assert!(compact_tensors(&mut net, false).changed);
        assert_eq!(net.len(), 1);
        assert_tensor_eq(&net[0], &want, label);
    }
}

#[test]
fn compact_tensors_skips_degenerate_and_unsupported_topologies() {
    use super::fuse::compact_tensors;

    let one = Complex64::new(1.0, 0.0);
    let r2 = |legs: [LegId; 2]| Tensor {
        data: vec![
            one,
            Complex64::new(0.5, 0.0),
            Complex64::new(-0.2, 0.1),
            one,
        ],
        shape: smallvec::smallvec![2, 2],
        legs: SmallVec::from_slice(&legs),
    };
    let r4 = |legs: [LegId; 4]| Tensor {
        data: vec![one; 16],
        shape: smallvec::smallvec![2, 2, 2, 2],
        legs: SmallVec::from_slice(&legs),
    };

    // Empty and single scalar networks.
    let mut empty: Vec<Tensor> = Vec::new();
    let res = compact_tensors(&mut empty, true);
    assert!(!res.changed && !res.has_stage_b_work);

    let mut scalar = vec![Tensor {
        data: vec![one],
        shape: smallvec::smallvec![1],
        legs: SmallVec::new(),
    }];
    let res = compact_tensors(&mut scalar, false);
    assert!(!res.changed && !res.has_stage_b_work);

    // Self-loop on rank-2.
    let mut self_loop = vec![r2([0, 0]), r2([1, 2])];
    assert!(!compact_tensors(&mut self_loop, false).changed);
    assert_eq!(self_loop.len(), 2);

    // R1 with 2 shared legs (closed loop).
    let mut r1_two_shared = vec![r2([0, 1]), r2([0, 1])];
    assert!(!compact_tensors(&mut r1_two_shared, false).changed);
    assert_eq!(r1_two_shared.len(), 2);

    // R3 with 2 shared legs between rank-2 and rank-4.
    let mut r3_two_shared = vec![r2([0, 1]), r4([0, 1, 2, 3])];
    assert!(!compact_tensors(&mut r3_two_shared, false).changed);
    assert_eq!(r3_two_shared.len(), 2);

    // R4 with 3 shared legs between two rank-4 tensors.
    let mut r4_three_shared = vec![r4([0, 1, 2, 3]), r4([0, 1, 2, 4])];
    assert!(!compact_tensors(&mut r4_three_shared, false).changed);
    assert_eq!(r4_three_shared.len(), 2);

    // Degree-3 hyperedge on leg 0.
    let mut hyperedge = vec![r2([0, 1]), r2([0, 2]), r2([0, 3])];
    assert!(!compact_tensors(&mut hyperedge, false).changed);
    assert_eq!(hyperedge.len(), 3);
}

#[test]
fn diagonal_split_preserved_on_qaoa_and_cz_grid_queries() {
    use super::fuse::plan_compacted_doubled;
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    // 1. 12q QAOA p=3: RDM and Pauli expectations match StatevectorBackend.
    let n = 12usize;
    let mut rng = ChaCha8Rng::seed_from_u64(0xDEAD_BEEF);
    let mut edges = Vec::new();
    for i in 0..n {
        edges.push((i, (i + 1) % n));
    }
    let mut perm: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        let j = rng.random_range(0..=i);
        perm.swap(i, j);
    }
    for &[a, b] in perm.as_chunks::<2>().0 {
        let (u, v) = (a.min(b), a.max(b));
        if v != (u + 1) % n && !(u == 0 && v == n - 1) {
            edges.push((u, v));
        }
    }
    let mut qaoa = Circuit::new(n, 0);
    for q in 0..n {
        qaoa.add_gate(Gate::H, &[q]);
    }
    for layer in 0..3 {
        for &(u, v) in &edges {
            qaoa.add_gate(Gate::Rzz(0.3 + 0.2 * layer as f64), &[u, v]);
        }
        for q in 0..n {
            qaoa.add_gate(Gate::Rx(0.4 + 0.15 * layer as f64), &[q]);
        }
    }

    let mut sv = StatevectorBackend::new(42);
    sv.init(n, 0).unwrap();
    sv.apply_instructions(&qaoa.instructions).unwrap();
    let tn = loaded_backend(&qaoa);

    let sv_rdm = sv.reduced_density_matrix_1q(0).unwrap();
    let tn_rdm = tn.reduced_density_matrix_1q(0).unwrap();
    for r in 0..2 {
        for c in 0..2 {
            assert!(
                (tn_rdm[r][c] - sv_rdm[r][c]).norm() < 1e-10,
                "qaoa rdm[{r}][{c}]: {} vs {}",
                tn_rdm[r][c],
                sv_rdm[r][c]
            );
        }
    }

    let observables = vec![
        vec![PauliTerm::z(0), PauliTerm::z(1)],
        vec![PauliTerm::x(5)],
    ];
    let sv_exps = sv.pauli_expectations(&observables).unwrap();
    let tn_exps = tn.pauli_expectations(&observables).unwrap();
    for (i, (&got, &want)) in tn_exps.iter().zip(&sv_exps).enumerate() {
        assert!((got - want).abs() < 1e-10, "qaoa exp[{i}]: {got} vs {want}");
    }

    // 2. 4x5 depth-8 CZ grid: Stage A + diagonal split beats unsplit dense peak.
    let mut grid = Circuit::new(20, 0);
    let mut grng = ChaCha8Rng::seed_from_u64(0xDEAD_BEEF);
    let hp = std::f64::consts::FRAC_PI_2;
    for cyc in 0..8 {
        for q in 0..20 {
            let g = match grng.random_range(0..3) {
                0 => Gate::Rx(hp),
                1 => Gate::Ry(hp),
                _ => Gate::T,
            };
            grid.add_gate(g, &[q]);
        }
        let kind = cyc % 4;
        for r in 0..4 {
            for col in 0..5 {
                let q = r * 5 + col;
                if kind < 2 && col % 2 == kind && col + 1 < 5 {
                    grid.add_gate(Gate::Cz, &[q, q + 1]);
                }
                if kind >= 2 && r % 2 == kind - 2 && r + 1 < 4 {
                    grid.add_gate(Gate::Cz, &[q, q + 5]);
                }
            }
        }
    }
    let grid_tn = loaded_backend(&grid);
    let raw_doubled = grid_tn.double_for_partial_trace(&[10]);
    let raw_unsplit_peak = plan_with_restarts(&raw_doubled).peak;
    let (ket, bra_legs) = grid_tn.extract_ket_cone(|q| q == 10, true);
    let (_, _, planned) = plan_compacted_doubled(ket, &bra_legs, |_| {}, None);
    assert!(
        planned.peak <= raw_unsplit_peak,
        "compacted doubled plan peak {} exceeded raw unsplit peak {}",
        planned.peak,
        raw_unsplit_peak
    );
}

#[test]
fn non_unitary_apply_1q_matrix_normalizes_probabilities_subset_and_sampling() {
    let theta = 0.6_f64;
    let mut tn = TensorNetworkBackend::new(42);
    tn.init(3, 0).unwrap();
    tn.apply(&Instruction::Gate {
        gate: Gate::H,
        targets: smallvec::smallvec![0],
    })
    .unwrap();
    tn.apply(&Instruction::Gate {
        gate: Gate::Cx,
        targets: smallvec::smallvec![0, 1],
    })
    .unwrap();
    tn.apply(&Instruction::Gate {
        gate: Gate::Ry(theta),
        targets: smallvec::smallvec![2],
    })
    .unwrap();

    // Shrink and project q0 onto |0>: kills q0 == 1 (so |111> has probability 0)
    // and leaves raw squared norm S = 0.125.
    let proj_half = [
        [Complex64::new(0.5, 0.0), Complex64::new(0.0, 0.0)],
        [Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0)],
    ];
    tn.apply_1q_matrix(0, &proj_half).unwrap();

    let raw_norm_sq: f64 = tn
        .export_statevector()
        .unwrap()
        .iter()
        .map(Complex64::norm_sqr)
        .sum();
    assert!((raw_norm_sq - 0.125).abs() < EPS, "raw norm {raw_norm_sq}");

    let p0 = (0.5 * theta).cos().powi(2);
    let p1 = (0.5 * theta).sin().powi(2);
    let expected = [p0, 0.0, 0.0, 0.0, p1, 0.0, 0.0, 0.0];

    let probs = tn.probabilities().unwrap();
    assert!((probs.iter().sum::<f64>() - 1.0).abs() < EPS);
    assert_probs_close(&probs, &expected, EPS);

    // Full-register subset_probabilities must normalize identically to probabilities().
    let full_id = tn.subset_probabilities(&[0, 1, 2]).unwrap();
    assert!((full_id.iter().sum::<f64>() - 1.0).abs() < EPS);
    assert_probs_close(&full_id, &expected, EPS);

    let full_rev = tn.subset_probabilities(&[2, 1, 0]).unwrap();
    let expected_rev = [p0, p1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    assert!((full_rev.iter().sum::<f64>() - 1.0).abs() < EPS);
    assert_probs_close(&full_rev, &expected_rev, EPS);

    // Sampling must not dump missing probability weight (1 - S) onto |111>.
    let samples = tn.sample_basis_states(500, 42).unwrap();
    for shot in 0..500 {
        assert!(
            !samples.bit(shot, 0) && !samples.bit(shot, 1),
            "shot {shot} sampled impossible state (q0={}, q1={}, q2={})",
            samples.bit(shot, 0),
            samples.bit(shot, 1),
            samples.bit(shot, 2)
        );
    }

    // Scaling above unit norm (S > 1) must also normalize to 1.
    let mut scaled = TensorNetworkBackend::new(42);
    scaled.init(2, 0).unwrap();
    scaled
        .apply(&Instruction::Gate {
            gate: Gate::H,
            targets: smallvec::smallvec![0],
        })
        .unwrap();
    let scale_two = [
        [Complex64::new(2.0, 0.0), Complex64::new(0.0, 0.0)],
        [Complex64::new(0.0, 0.0), Complex64::new(2.0, 0.0)],
    ];
    scaled.apply_1q_matrix(0, &scale_two).unwrap();
    let scaled_probs = scaled.probabilities().unwrap();
    assert!((scaled_probs.iter().sum::<f64>() - 1.0).abs() < EPS);
    assert_probs_close(&scaled_probs, &[0.5, 0.5, 0.0, 0.0], EPS);

    // Zero-norm state must return all zeros safely without NaN or Inf.
    let mut zeroed = TensorNetworkBackend::new(42);
    zeroed.init(2, 0).unwrap();
    let proj_one = [
        [Complex64::new(0.0, 0.0), Complex64::new(0.0, 0.0)],
        [Complex64::new(0.0, 0.0), Complex64::new(1.0, 0.0)],
    ];
    zeroed.apply_1q_matrix(0, &proj_one).unwrap();
    let zero_probs = zeroed.probabilities().unwrap();
    assert!(zero_probs.iter().all(|&p| p == 0.0));
    let zero_full = zeroed.subset_probabilities(&[0, 1]).unwrap();
    assert!(zero_full.iter().all(|&p| p == 0.0));
}

#[test]
fn bounded_truncation_normalizes_probabilities_subset_and_sampling() {
    // Two 2-qubit entangled pairs (0,1) and (2,3) joined by a 4-qubit unitary
    // U = cos(phi) I - i sin(phi) X^{\otimes 4}, plus an untouched qubit 4 in |0>.
    // Any first contraction of (0,1) or (2,3) with U has rank 6 (64 elements),
    // exceeding max_tn_peak_qubits(5) (32 elements), while the final 5-qubit
    // statevector fits in 32 elements. Bounded truncation splits U across the
    // cut, dropping singular weight (leaving raw ||psi||^2 < 1) while qubit 4
    // remains |0> so |11111> has zero true weight.
    let n = 5usize;
    let dim4 = 16usize;
    let phi = 0.7_f64;
    let mut u_mat = vec![Complex64::new(0.0, 0.0); dim4 * dim4];
    for row in 0..dim4 {
        u_mat[row * dim4 + row] = Complex64::new(phi.cos(), 0.0);
        u_mat[row * dim4 + (row ^ 0b1111)] = Complex64::new(0.0, -phi.sin());
    }
    let u_gate = Gate::unitary(u_mat, 4).unwrap();

    let mut c = Circuit::new(n, 0);
    // Put equal 1/4 probability on every basis state of (0,1) and (2,3) so any
    // rank-2 truncation across the cut preserves ~0.5 norm (strictly in (0, 1)).
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::H, &[1]);
    c.add_gate(Gate::Rzz(0.7), &[0, 1]);
    c.add_gate(Gate::H, &[2]);
    c.add_gate(Gate::H, &[3]);
    c.add_gate(Gate::Rzz(0.9), &[2, 3]);
    c.add_gate(u_gate, &[0, 1, 2, 3]);

    let limits = ResolvedLimits::resolve(Some(
        &crate::Limits::new()
            .max_tn_peak_qubits(5)
            .max_tn_slices(1024),
    ));
    let mut tn = TensorNetworkBackend::with_limits(42, Some(0.6), &limits);
    tn.init(n, 0).unwrap();
    for inst in &c.instructions {
        tn.apply(inst).unwrap();
    }
    assert!(
        tn.is_unitary.iter().all(|&u| u),
        "fixture must be purely unitary so norm loss comes strictly from truncation"
    );

    let raw_amps = tn.export_statevector().unwrap();
    let raw_norm_sq: f64 = raw_amps.iter().map(Complex64::norm_sqr).sum();
    assert!(
        tn.truncation_discarded() > 0.0,
        "fixture must truncate under bounded tolerance"
    );
    assert!(
        raw_norm_sq > 0.0 && raw_norm_sq < 0.99,
        "expected truncated squared norm strictly below 1, got {raw_norm_sq}"
    );

    let probs = tn.probabilities().unwrap();
    assert!(
        (probs.iter().sum::<f64>() - 1.0).abs() < EPS,
        "probabilities sum {} != 1",
        probs.iter().sum::<f64>()
    );
    let expected: Vec<f64> = raw_amps
        .iter()
        .map(|a| a.norm_sqr() / raw_norm_sq)
        .collect();
    assert_probs_close(&probs, &expected, EPS);

    let all_qubits: Vec<usize> = (0..n).collect();
    let full_subset = tn.subset_probabilities(&all_qubits).unwrap();
    assert!((full_subset.iter().sum::<f64>() - 1.0).abs() < EPS);
    assert_probs_close(&full_subset, &expected, EPS);

    // Without normalization, fraction (1 - raw_norm_sq) of shots would be
    // clamped onto |11...1>, setting the untouched top qubit to 1.
    let samples = tn.sample_basis_states(500, 42).unwrap();
    for shot in 0..500 {
        assert!(
            !samples.bit(shot, n - 1),
            "shot {shot} sampled impossible |1> on untouched qubit {}",
            n - 1
        );
    }
}
