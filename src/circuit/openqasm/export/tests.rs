use super::*;
use crate::circuit::openqasm;
use crate::circuit::{SmallVec, smallvec};

fn reparse(circuit: &Circuit) -> Circuit {
    openqasm::parse(&to_qasm3(circuit).expect("export")).expect("reparse")
}

fn one_gate(gate: Gate, targets: &[usize]) -> Circuit {
    let mut c = Circuit::new(targets.iter().max().unwrap() + 1, 0);
    c.add_gate(gate, targets);
    c
}

#[test]
fn named_gates_keep_their_name() {
    for gate in [Gate::H, Gate::T, Gate::Sdg, Gate::SX, Gate::Id] {
        assert_eq!(gate_head(&gate).unwrap(), gate.name());
    }
}

#[test]
fn angles_survive_exactly() {
    let round = reparse(&one_gate(Gate::Rx(0.735_193_628_1), &[0]));
    let Instruction::Gate { gate, .. } = &round.instructions[0] else {
        panic!("expected a gate");
    };
    assert_eq!(*gate, Gate::Rx(0.735_193_628_1));
}

#[test]
fn u3_matrix_round_trips() {
    for (theta, phi, lam) in [(0.7, -1.3, 2.1), (4.0, 0.5, -0.3), (-3.5, 1.1, 0.2)] {
        let mat = gate_library::u_matrix(theta, phi, lam);
        let round = reparse(&one_gate(Gate::Fused(Box::new(mat)), &[0]));
        let Instruction::Gate { gate, .. } = &round.instructions[0] else {
            panic!("expected a gate");
        };
        assert!(close_2x2(&gate.matrix_2x2(), &mat));
    }
}

#[test]
fn global_phase_on_a_fused_matrix_round_trips() {
    let phase = Complex64::from_polar(1.0, PI / 3.0);
    let h = Gate::H.matrix_2x2();
    let mat = [
        [phase * h[0][0], phase * h[0][1]],
        [phase * h[1][0], phase * h[1][1]],
    ];
    let circuit = one_gate(Gate::Fused(Box::new(mat)), &[0]);
    let qasm = to_qasm3(&circuit).expect("export");
    assert!(qasm.contains("gphase("), "{qasm}");
    let round = openqasm::parse(&qasm).expect("reparse");
    let orig_sv = crate::simulate(&circuit)
        .seed(42)
        .state_vector()
        .expect("orig sv");
    let round_sv = crate::simulate(&round)
        .seed(42)
        .state_vector()
        .expect("round sv");
    for (a, b) in orig_sv.iter().zip(&round_sv) {
        assert!((a - b).norm() < EPS, "state mismatch: {a} vs {b}");
    }
}

#[test]
fn pure_and_conditional_global_phase_round_trip() {
    let gamma = 0.73;
    let phase = Complex64::from_polar(1.0, gamma);
    let pure_mat = [
        [phase, Complex64::new(0.0, 0.0)],
        [Complex64::new(0.0, 0.0), phase],
    ];
    let mut pure = Circuit::new(2, 0);
    pure.add_gate(Gate::H, &[0]);
    pure.add_gate(Gate::Fused(Box::new(pure_mat)), &[1]);
    let pure_qasm = to_qasm3(&pure).expect("export pure gphase");
    assert!(pure_qasm.contains("gphase("), "{pure_qasm}");
    let pure_round = openqasm::parse(&pure_qasm).expect("reparse pure gphase");
    let orig_sv = crate::simulate(&pure).seed(42).state_vector().unwrap();
    let round_sv = crate::simulate(&pure_round)
        .seed(42)
        .state_vector()
        .unwrap();
    for (a, b) in orig_sv.iter().zip(&round_sv) {
        assert!((a - b).norm() < EPS, "pure gphase mismatch: {a} vs {b}");
    }

    let u = gate_library::u_matrix(0.7, -0.4, 1.2);
    let phased_u = [
        [phase * u[0][0], phase * u[0][1]],
        [phase * u[1][0], phase * u[1][1]],
    ];
    let mut cond = Circuit::new(2, 1);
    cond.add_gate(Gate::X, &[0]);
    cond.add_measure(0, 0);
    cond.instructions.push(Instruction::Conditional {
        condition: ClassicalCondition::BitIsOne(0),
        gate: Gate::Fused(Box::new(phased_u)),
        targets: smallvec![1],
    });
    let cond_qasm = to_qasm3(&cond).expect("export conditional gphase");
    assert!(cond_qasm.contains("gphase("), "{cond_qasm}");
    let cond_round = openqasm::parse(&cond_qasm).expect("reparse conditional gphase");
    use crate::backend::Backend;
    let mut sv_orig = crate::backend::statevector::StatevectorBackend::new(42);
    crate::run_on(&mut sv_orig, &cond).expect("run cond");
    let mut sv_rt = crate::backend::statevector::StatevectorBackend::new(42);
    crate::run_on(&mut sv_rt, &cond_round).expect("run cond round");
    for (a, b) in sv_orig
        .export_statevector()
        .unwrap()
        .iter()
        .zip(sv_rt.export_statevector().unwrap().iter())
    {
        assert!(
            (a - b).norm() < EPS,
            "conditional gphase mismatch: {a} vs {b}"
        );
    }
}

#[test]
fn sx_family_from_a_matrix_keeps_its_name() {
    assert_eq!(
        spell_1q(&Gate::SX.matrix_2x2()).unwrap(),
        GateSpelling::Head("sx".to_string())
    );
    assert_eq!(
        spell_1q(&Gate::SXdg.matrix_2x2()).unwrap(),
        GateSpelling::Head("sxdg".to_string())
    );
    let circuit = one_gate(Gate::Fused(Box::new(Gate::SXdg.matrix_2x2())), &[0]);
    assert!(matches!(
        reparse(&circuit).instructions[0],
        Instruction::Gate {
            gate: Gate::SXdg,
            ..
        }
    ));
}

#[test]
fn rz_carries_the_phase_u3_cannot() {
    assert_eq!(
        spell_1q(&Gate::Rz(0.9).matrix_2x2()).unwrap(),
        GateSpelling::Head(format!("rz({})", 0.9_f64))
    );
}

#[test]
fn controlled_unitary_keeps_its_global_phase() {
    let mat = Gate::Rz(1.1).matrix_2x2();
    let round = reparse(&one_gate(Gate::cu(mat), &[0, 1]));
    let Instruction::Gate { gate, .. } = &round.instructions[0] else {
        panic!("expected a gate");
    };
    assert!(close_4x4(&gate.matrix_4x4(), &Gate::cu(mat).matrix_4x4()));
}

#[test]
fn multi_controlled_x_uses_the_named_forms() {
    assert_eq!(
        gate_head(&Gate::mcu(Gate::X.matrix_2x2(), 2)).unwrap(),
        "ccx"
    );
    assert_eq!(
        gate_head(&Gate::mcu(Gate::X.matrix_2x2(), 4)).unwrap(),
        "mcx"
    );
}

#[test]
fn multi_controlled_unitary_chains_ctrl() {
    let head = gate_head(&Gate::mcu(Gate::H.matrix_2x2(), 3)).unwrap();
    assert!(head.starts_with("ctrl @ ctrl @ cu("), "{head}");
}

#[test]
fn fusion_payloads_are_rejected() {
    let mut circuit = Circuit::new(2, 0);
    circuit.instructions.push(Instruction::Gate {
        gate: Gate::Fused2q(Box::new(Gate::Cx.matrix_4x4())),
        targets: smallvec![0, 1],
    });
    assert!(matches!(
        to_qasm3(&circuit),
        Err(PrismError::ExportUnsupported { index: 0, .. })
    ));
}

#[test]
fn conditions_split_the_classical_register() {
    let mut circuit = Circuit::new(1, 4);
    circuit.add_measure(0, 0);
    circuit.instructions.push(Instruction::Conditional {
        condition: ClassicalCondition::RegisterEquals {
            offset: 2,
            size: 2,
            value: 3,
        },
        gate: Gate::X,
        targets: SmallVec::from_slice(&[0]),
    });
    let qasm = to_qasm3(&circuit).expect("export");
    assert!(qasm.contains("bit[2] c0;\nbit[2] c1;"), "{qasm}");
    assert!(qasm.contains("if (c1 == 3) x q[0];"), "{qasm}");
    assert_eq!(
        openqasm::parse(&qasm).expect("reparse").num_classical_bits,
        4
    );
}

fn assert_export_unsupported_without_panic(circuit: &Circuit, index: usize) {
    let result = std::panic::catch_unwind(|| to_qasm3(circuit))
        .expect("OpenQASM export should return an error instead of panicking");
    assert!(
        matches!(result, Err(PrismError::ExportUnsupported { index: actual, .. }) if actual == index),
        "unexpected export result: {result:?}"
    );
}

#[test]
fn bit_conditions_accept_the_last_classical_bit() {
    let mut circuit = Circuit::new(1, 3);
    circuit.instructions.extend([
        Instruction::Conditional {
            condition: ClassicalCondition::BitIsOne(2),
            gate: Gate::X,
            targets: SmallVec::from_slice(&[0]),
        },
        Instruction::Conditional {
            condition: ClassicalCondition::BitIsZero(2),
            gate: Gate::Z,
            targets: SmallVec::from_slice(&[0]),
        },
    ]);

    let qasm = to_qasm3(&circuit).expect("last classical bit is in bounds");
    assert!(qasm.contains("if (c[2]) x q[0];"), "{qasm}");
    assert!(qasm.contains("if (!c[2]) z q[0];"), "{qasm}");
}

#[test]
fn bit_conditions_at_classical_bit_count_return_export_unsupported() {
    for condition in [
        ClassicalCondition::BitIsOne(3),
        ClassicalCondition::BitIsZero(3),
    ] {
        let mut circuit = Circuit::new(1, 3);
        circuit.instructions.push(Instruction::Conditional {
            condition,
            gate: Gate::X,
            targets: SmallVec::from_slice(&[0]),
        });
        assert_export_unsupported_without_panic(&circuit, 0);
    }
}

#[test]
fn measurements_accept_the_last_classical_bit() {
    let mut circuit = Circuit::new(1, 3);
    circuit.instructions.push(Instruction::Measure {
        qubit: 0,
        classical_bit: 2,
    });

    let qasm = to_qasm3(&circuit).expect("last classical bit is in bounds");
    assert!(qasm.contains("c[2] = measure q[0];"), "{qasm}");
}

#[test]
fn measurements_at_classical_bit_count_return_export_unsupported() {
    let mut circuit = Circuit::new(1, 3);
    circuit.instructions.push(Instruction::Measure {
        qubit: 0,
        classical_bit: 3,
    });

    assert_export_unsupported_without_panic(&circuit, 0);
}

#[test]
fn multiple_conditions_keep_bit_and_register_layouts_consistent() {
    let mut circuit = Circuit::new(1, 4);
    circuit.instructions.extend([
        Instruction::Conditional {
            condition: ClassicalCondition::BitIsOne(0),
            gate: Gate::X,
            targets: SmallVec::from_slice(&[0]),
        },
        Instruction::Conditional {
            condition: ClassicalCondition::BitIsZero(3),
            gate: Gate::Z,
            targets: SmallVec::from_slice(&[0]),
        },
        Instruction::Conditional {
            condition: ClassicalCondition::RegisterEquals {
                offset: 2,
                size: 2,
                value: 3,
            },
            gate: Gate::H,
            targets: SmallVec::from_slice(&[0]),
        },
    ]);

    let qasm = to_qasm3(&circuit).expect("all conditions are in bounds");
    assert!(qasm.contains("if (c0[0]) x q[0];"), "{qasm}");
    assert!(qasm.contains("if (!c1[1]) z q[0];"), "{qasm}");
    assert!(qasm.contains("if (c1 == 3) h q[0];"), "{qasm}");
}

#[test]
fn nested_measurement_out_of_range_returns_export_unsupported() {
    let mut circuit = Circuit::new(1, 1);
    circuit.instructions.push(Instruction::Region(Box::new(
        crate::circuit::GuardedRegion::new(
            ClassicalCondition::BitIsOne(0),
            vec![Instruction::Measure {
                qubit: 0,
                classical_bit: 1,
            }],
        ),
    )));

    assert_export_unsupported_without_panic(&circuit, 0);
}

#[test]
fn empty_barrier_has_no_spelling() {
    let mut circuit = Circuit::new(2, 0);
    circuit.add_barrier(&[]);
    assert!(to_qasm3(&circuit).is_err());
}

#[test]
fn xx_plus_and_minus_yy_round_trip_with_beta() {
    for (theta, beta) in [(0.6, 0.3), (-0.6, -0.3), (1.1, -0.8)] {
        let plus_mat = gate_library::xx_plus_yy_matrix(theta, beta);
        let plus_round = reparse(&one_gate(Gate::Fused2q(Box::new(plus_mat)), &[0, 1]));
        let Instruction::Gate {
            gate: plus_gate, ..
        } = &plus_round.instructions[0]
        else {
            panic!("expected a gate");
        };
        assert!(close_4x4(&plus_gate.matrix_4x4(), &plus_mat));

        let minus_mat = gate_library::xx_minus_yy_matrix(theta, beta);
        let minus_round = reparse(&one_gate(Gate::Fused2q(Box::new(minus_mat)), &[0, 1]));
        let Instruction::Gate {
            gate: minus_gate, ..
        } = &minus_round.instructions[0]
        else {
            panic!("expected a gate");
        };
        assert!(close_4x4(&minus_gate.matrix_4x4(), &minus_mat));
    }
}
