use super::*;
use crate::backend::Backend;
use crate::backend::stabilizer::StabilizerBackend;
use crate::circuit::dynamic::{
    BinaryOp, ClassicalExpr, ClassicalType, DynamicProgramBuilder, UnaryOp,
};
use crate::circuit::{ClassicalCondition, GuardedRegion};

fn reference_circuit_shots(circuit: &Circuit, num_shots: usize, seed: u64) -> Vec<Vec<bool>> {
    let mut out = Vec::with_capacity(num_shots);
    for i in 0..num_shots {
        let mut backend = StabilizerBackend::new(mix_seed(seed, i));
        backend
            .init(circuit.num_qubits, circuit.num_classical_bits)
            .unwrap();
        backend.apply_instructions(&circuit.instructions).unwrap();
        out.push(backend.classical_results().to_vec());
    }
    out
}

fn push_cond(circuit: &mut Circuit, condition: ClassicalCondition, gate: Gate, targets: &[usize]) {
    circuit.instructions.push(Instruction::Conditional {
        condition,
        gate,
        targets: smallvec::SmallVec::from_slice(targets),
    });
}

#[test]
fn all_twelve_clifford_gates_and_conditions_match_stabilizer() {
    let mut circuit = Circuit::new(6, 6);
    circuit.add_gate(Gate::Id, &[0]);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::S, &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    circuit.add_gate(Gate::SX, &[2]);
    circuit.add_gate(Gate::Cz, &[1, 2]);
    circuit.add_gate(Gate::H, &[3]);
    circuit.add_gate(Gate::Sdg, &[3]);
    circuit.add_gate(Gate::SXdg, &[4]);
    circuit.add_gate(Gate::Swap, &[2, 4]);
    circuit.add_gate(Gate::X, &[5]);
    circuit.add_gate(Gate::Y, &[4]);
    circuit.add_gate(Gate::Z, &[3]);
    circuit.add_measure(0, 0);
    circuit.add_measure(1, 1);
    circuit.add_measure(2, 2);

    push_cond(&mut circuit, ClassicalCondition::BitIsOne(0), Gate::S, &[3]);
    push_cond(
        &mut circuit,
        ClassicalCondition::BitIsZero(1),
        Gate::H,
        &[4],
    );
    push_cond(
        &mut circuit,
        ClassicalCondition::RegisterEquals {
            offset: 0,
            size: 3,
            value: 5,
        },
        Gate::Cx,
        &[3, 5],
    );
    push_cond(
        &mut circuit,
        ClassicalCondition::RegisterNotEquals {
            offset: 0,
            size: 2,
            value: 1,
        },
        Gate::Cz,
        &[4, 5],
    );
    push_cond(
        &mut circuit,
        ClassicalCondition::Parity {
            bits: vec![0, 1, 2].into_boxed_slice(),
            expected: true,
        },
        Gate::SX,
        &[5],
    );

    let inner = GuardedRegion::new(
        ClassicalCondition::BitIsOne(2),
        vec![
            Instruction::Reset { qubit: 3 },
            Instruction::Gate {
                gate: Gate::H,
                targets: smallvec::smallvec![3],
            },
            Instruction::Measure {
                qubit: 3,
                classical_bit: 3,
            },
        ],
    );
    let outer = GuardedRegion::new(
        ClassicalCondition::BitIsOne(0),
        vec![
            Instruction::Gate {
                gate: Gate::Sdg,
                targets: smallvec::smallvec![4],
            },
            Instruction::Region(Box::new(inner)),
        ],
    );
    circuit
        .instructions
        .push(Instruction::Region(Box::new(outer)));

    circuit.add_reset(1);
    circuit.add_gate(Gate::H, &[1]);
    circuit.add_gate(Gate::Cx, &[1, 5]);
    circuit.add_measure(3, 3);
    circuit.add_measure(4, 4);
    circuit.add_measure(5, 5);

    let limits = ResolvedLimits::resolve(None);
    for num_shots in [16, 17, 63, 64, 65, 130] {
        let expected = reference_circuit_shots(&circuit, num_shots, 42);
        let actual = run_circuit_shots(&circuit, num_shots, 42, &limits).unwrap();
        assert_eq!(actual.shots, expected, "mismatch at shots={num_shots}");
        assert_eq!(actual.metadata.backend, ResolvedBackend::Stabilizer);
    }
}

#[test]
fn scalar_and_avx2_paths_agree_bit_for_bit() {
    let mut circuit = Circuit::new(12, 12);
    for q in 0..12 {
        circuit.add_gate(Gate::H, &[q]);
        if q % 2 == 0 {
            circuit.add_gate(Gate::S, &[q]);
        } else {
            circuit.add_gate(Gate::SX, &[q]);
        }
    }
    for q in 0..11 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
        circuit.add_gate(Gate::Cz, &[q, (q + 3) % 12]);
    }
    circuit.add_gate(Gate::Swap, &[0, 11]);
    for q in 0..6 {
        circuit.add_measure(q, q);
        push_cond(
            &mut circuit,
            ClassicalCondition::BitIsOne(q),
            Gate::H,
            &[q + 6],
        );
        push_cond(
            &mut circuit,
            ClassicalCondition::BitIsZero(q),
            Gate::Sdg,
            &[q + 6],
        );
    }
    for q in 6..12 {
        circuit.add_measure(q, q);
    }

    let mut scalar_ht = HyperTableau64::empty();
    #[cfg(target_arch = "x86_64")]
    {
        scalar_ht.use_avx2 = false;
    }
    let scalar_shots = run_circuit_wave(&mut scalar_ht, &circuit, 0xDEAD_BEEF, 0, 64);

    let mut default_ht = HyperTableau64::empty();
    let default_shots = run_circuit_wave(&mut default_ht, &circuit, 0xDEAD_BEEF, 0, 64);

    let reference = reference_circuit_shots(&circuit, 64, 0xDEAD_BEEF);
    assert_eq!(scalar_shots, reference);
    assert_eq!(default_shots, reference);
}

#[test]
fn mixed_random_and_deterministic_measurements_in_one_wave() {
    let mut circuit = Circuit::new(4, 4);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_measure(0, 0);
    // Only shots with bit 0 == 1 put qubit 1 in |+> (random); bit 0 == 0 leaves |0> (det).
    push_cond(&mut circuit, ClassicalCondition::BitIsOne(0), Gate::H, &[1]);
    push_cond(
        &mut circuit,
        ClassicalCondition::BitIsZero(0),
        Gate::X,
        &[2],
    );
    circuit.add_measure(1, 1);
    circuit.add_measure(2, 2);
    circuit.add_reset(1);
    circuit.add_measure(1, 3);

    let limits = ResolvedLimits::resolve(None);
    let expected = reference_circuit_shots(&circuit, 64, 42);
    let actual = run_circuit_shots(&circuit, 64, 42, &limits).unwrap();
    assert_eq!(actual.shots, expected);
}

#[test]
fn register_condition_overflow_and_wide_bits_match_stabilizer() {
    let mut circuit = Circuit::new(3, 70);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_measure(0, 66);
    push_cond(
        &mut circuit,
        ClassicalCondition::RegisterEquals {
            offset: 0,
            size: 70,
            value: 0,
        },
        Gate::X,
        &[1],
    );
    push_cond(
        &mut circuit,
        ClassicalCondition::RegisterEquals {
            offset: 0,
            size: 2,
            value: 8,
        },
        Gate::X,
        &[2],
    );
    circuit.add_measure(1, 1);
    circuit.add_measure(2, 2);

    let limits = ResolvedLimits::resolve(None);
    let expected = reference_circuit_shots(&circuit, 32, 42);
    let actual = run_circuit_shots(&circuit, 32, 42, &limits).unwrap();
    assert_eq!(actual.shots, expected);
}

#[test]
fn dynamic_program_with_variables_and_rus_loop_matches_stabilizer() {
    let mut b = DynamicProgramBuilder::new(2, 3);
    let count = b.declare(
        "count",
        ClassicalType::Uint { width: 8 },
        ClassicalValue::Int(0),
    );
    b.begin_while(
        "rus",
        ClassicalExpr::Binary {
            op: BinaryOp::And,
            lhs: Box::new(ClassicalExpr::Unary {
                op: UnaryOp::Not,
                operand: Box::new(ClassicalExpr::Bit(0)),
            }),
            rhs: Box::new(ClassicalExpr::Binary {
                op: BinaryOp::Lt,
                lhs: Box::new(ClassicalExpr::Var(count)),
                rhs: Box::new(ClassicalExpr::Const(ClassicalValue::Int(4))),
            }),
        },
    );
    b.add_reset(0)
        .add_gate(Gate::H, &[0])
        .add_measure(0, 0)
        .assign(
            count,
            ClassicalExpr::Binary {
                op: BinaryOp::Add,
                lhs: Box::new(ClassicalExpr::Var(count)),
                rhs: Box::new(ClassicalExpr::Const(ClassicalValue::Int(1))),
            },
        );
    b.end().unwrap();
    b.write_bits(&[1, 2], ClassicalExpr::Var(count));

    let program = b.build().unwrap();
    let blocks: Vec<&[Instruction]> = program
        .blocks()
        .iter()
        .map(|blk| blk.circuit.instructions.as_slice())
        .collect();
    let initial: Vec<ClassicalValue> = program.variables().iter().map(|v| v.initial).collect();
    let limits = ResolvedLimits::resolve(None);
    let actual = run_program_shots(&program, &blocks, &initial, 100, 128, 42, &limits).unwrap();
    let mut expected = Vec::with_capacity(128);
    let body_insts = [
        Instruction::Reset { qubit: 0 },
        Instruction::Gate {
            gate: Gate::H,
            targets: smallvec::smallvec![0],
        },
        Instruction::Measure {
            qubit: 0,
            classical_bit: 0,
        },
    ];
    for i in 0..128 {
        let mut backend = StabilizerBackend::new(mix_seed(42, i));
        backend.init(2, 3).unwrap();
        let mut count_val = 0i128;
        while !backend.classical_results()[0] && count_val < 4 {
            backend.apply_instructions(&body_insts).unwrap();
            count_val = (count_val + 1) & 0xFF;
        }
        backend.set_classical_bit(1, (count_val & 1) == 1).unwrap();
        backend
            .set_classical_bit(2, ((count_val >> 1) & 1) == 1)
            .unwrap();
        expected.push(backend.classical_results().to_vec());
    }
    assert_eq!(actual.shots, expected);
}

#[test]
fn eligibility_respects_width_shot_floor_and_memory_budget() {
    let mut c_ok = Circuit::new(64, 64);
    c_ok.add_gate(Gate::H, &[0]);
    c_ok.add_measure(0, 0);
    let limits = ResolvedLimits::resolve(None);
    assert!(circuit_eligible(&c_ok, 16, &limits));
    assert!(!circuit_eligible(&c_ok, 15, &limits));

    let tight = ResolvedLimits::resolve(Some(&crate::Limits {
        memory_budget_bytes: Some(1024),
        ..Default::default()
    }));
    assert!(!circuit_eligible(&c_ok, 64, &tight));

    let mut c_wide = Circuit::new(257, 1);
    c_wide.add_gate(Gate::H, &[0]);
    assert!(!circuit_eligible(&c_wide, 64, &limits));

    let mut c_non_cliff = Circuit::new(4, 1);
    c_non_cliff.add_gate(Gate::T, &[0]);
    assert!(!circuit_eligible(&c_non_cliff, 64, &limits));
}

#[test]
fn run_waves_256q_1024_shots_handles_uneven_chunk_split() {
    let mut circuit = Circuit::new(256, 2);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    circuit.add_measure(0, 0);
    circuit.add_measure(1, 1);
    let limits = ResolvedLimits::resolve(None);
    let res = run_circuit_shots(&circuit, 1024, 42, &limits).unwrap();
    assert_eq!(res.shots.len(), 1024);
    assert!(res.shots.iter().all(|s| s[0] == s[1]));
}

#[test]
fn dynamic_program_int_and_bitwise_exprs_match_across_wave_threshold() {
    use crate::sim::simulate_program;

    // 2q Clifford Bell preparation so Auto selects Stabilizer and crosses
    // into hyper_tableau at shots >= 16 (vs per-shot Stabilizer at shots == 15).
    let build_write_bits = |expr: ClassicalExpr| {
        let mut b = DynamicProgramBuilder::new(2, 3);
        b.add_gate(Gate::H, &[0])
            .add_gate(Gate::Cx, &[0, 1])
            .add_measure(0, 0)
            .add_measure(1, 1);
        b.write_bits(&[2], expr);
        b.build().unwrap()
    };

    let write_cases = [
        ("const_int_2", ClassicalExpr::Const(ClassicalValue::Int(2))),
        ("const_int_3", ClassicalExpr::Const(ClassicalValue::Int(3))),
        (
            "const_int_neg2",
            ClassicalExpr::Const(ClassicalValue::Int(-2)),
        ),
        (
            "const_int_neg1",
            ClassicalExpr::Const(ClassicalValue::Int(-1)),
        ),
        (
            "bit_bitor_2",
            ClassicalExpr::binary(
                BinaryOp::BitOr,
                ClassicalExpr::Bit(0),
                ClassicalExpr::Const(ClassicalValue::Int(2)),
            ),
        ),
        (
            "bit_bitxor_2",
            ClassicalExpr::binary(
                BinaryOp::BitXor,
                ClassicalExpr::Bit(0),
                ClassicalExpr::Const(ClassicalValue::Int(2)),
            ),
        ),
        (
            "bit_bitand_2",
            ClassicalExpr::binary(
                BinaryOp::BitAnd,
                ClassicalExpr::Bit(0),
                ClassicalExpr::Const(ClassicalValue::Int(2)),
            ),
        ),
    ];

    for (label, expr) in write_cases {
        let program = build_write_bits(expr);
        let s15 = simulate_program(&program).seed(42).shots(15).unwrap();
        let s16 = simulate_program(&program).seed(42).shots(16).unwrap();
        let s64 = simulate_program(&program).seed(42).shots(64).unwrap();
        assert_eq!(
            &s16.shots[..15],
            s15.shots.as_slice(),
            "{label}: shots(16) diverged from shots(15)"
        );
        assert_eq!(
            &s64.shots[..15],
            s15.shots.as_slice(),
            "{label}: shots(64) diverged from shots(15)"
        );
    }

    // Verify exact LSB semantics directly for key WriteBits cases.
    let p_int2 = build_write_bits(ClassicalExpr::Const(ClassicalValue::Int(2)));
    let r_int2 = simulate_program(&p_int2).seed(42).shots(32).unwrap();
    assert!(r_int2.shots.iter().all(|s| !s[2]));

    let p_xor2 = build_write_bits(ClassicalExpr::binary(
        BinaryOp::BitXor,
        ClassicalExpr::Bit(0),
        ClassicalExpr::Const(ClassicalValue::Int(2)),
    ));
    let r_xor2 = simulate_program(&p_xor2).seed(42).shots(32).unwrap();
    assert!(r_xor2.shots.iter().all(|s| s[2] == s[0]));

    // Branch cases with multi-bit integer constants under bitwise/logical ops.
    let build_branch = |cond: ClassicalExpr| {
        let mut b = DynamicProgramBuilder::new(2, 3);
        b.add_gate(Gate::H, &[0])
            .add_gate(Gate::Cx, &[0, 1])
            .add_measure(0, 0)
            .add_measure(1, 1);
        b.begin_if(cond);
        b.write_bits(&[2], ClassicalExpr::Const(ClassicalValue::Bool(true)));
        b.end().unwrap();
        b.build().unwrap()
    };

    let branch_cases = [
        (
            "branch_bit_bitand_2",
            ClassicalExpr::binary(
                BinaryOp::BitAnd,
                ClassicalExpr::Bit(0),
                ClassicalExpr::Const(ClassicalValue::Int(2)),
            ),
        ),
        (
            "branch_bit_bitxor_2",
            ClassicalExpr::binary(
                BinaryOp::BitXor,
                ClassicalExpr::Bit(0),
                ClassicalExpr::Const(ClassicalValue::Int(2)),
            ),
        ),
        (
            "branch_not_bit_bitand_2",
            ClassicalExpr::unary(
                UnaryOp::Not,
                ClassicalExpr::binary(
                    BinaryOp::BitAnd,
                    ClassicalExpr::Bit(0),
                    ClassicalExpr::Const(ClassicalValue::Int(2)),
                ),
            ),
        ),
        (
            "branch_bit_and_2",
            ClassicalExpr::binary(
                BinaryOp::And,
                ClassicalExpr::Bit(0),
                ClassicalExpr::Const(ClassicalValue::Int(2)),
            ),
        ),
        (
            "branch_bit_eq_2",
            ClassicalExpr::binary(
                BinaryOp::Eq,
                ClassicalExpr::Bit(0),
                ClassicalExpr::Const(ClassicalValue::Int(2)),
            ),
        ),
        (
            "branch_const_float_zero",
            ClassicalExpr::Const(ClassicalValue::Float(0.0)),
        ),
        (
            "branch_const_float_half",
            ClassicalExpr::Const(ClassicalValue::Float(0.5)),
        ),
    ];

    for (label, cond) in branch_cases {
        let program = build_branch(cond);
        let s15 = simulate_program(&program).seed(42).shots(15).unwrap();
        let s16 = simulate_program(&program).seed(42).shots(16).unwrap();
        let s64 = simulate_program(&program).seed(42).shots(64).unwrap();
        assert_eq!(
            &s16.shots[..15],
            s15.shots.as_slice(),
            "{label}: shots(16) diverged from shots(15)"
        );
        assert_eq!(
            &s64.shots[..15],
            s15.shots.as_slice(),
            "{label}: shots(64) diverged from shots(15)"
        );
    }

    // Branch(Bit(0) & 2) is always 0 (never taken), Branch(Bit(0) ^ 2) is always 2 or 3 (always taken).
    let p_and2 = build_branch(ClassicalExpr::binary(
        BinaryOp::BitAnd,
        ClassicalExpr::Bit(0),
        ClassicalExpr::Const(ClassicalValue::Int(2)),
    ));
    let r_and2 = simulate_program(&p_and2).seed(42).shots(32).unwrap();
    assert!(r_and2.shots.iter().all(|s| !s[2]));

    let p_bxor2 = build_branch(ClassicalExpr::binary(
        BinaryOp::BitXor,
        ClassicalExpr::Bit(0),
        ClassicalExpr::Const(ClassicalValue::Int(2)),
    ));
    let r_bxor2 = simulate_program(&p_bxor2).seed(42).shots(32).unwrap();
    assert!(r_bxor2.shots.iter().all(|s| s[2]));
}
