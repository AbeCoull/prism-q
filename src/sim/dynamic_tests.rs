use super::*;
use crate::circuit::dynamic::{BinaryOp, ClassicalExpr, ClassicalType, DynamicProgramBuilder};
use crate::gates::Gate;
use crate::sim::ResolvedBackend;

fn rus() -> DynamicProgram {
    let mut b = DynamicProgramBuilder::new(2, 1);
    b.add_gate(Gate::H, &[0]).add_gate(Gate::Cx, &[0, 1]);
    b.add_measure(0, 0);
    b.begin_while("retry", ClassicalExpr::Bit(0));
    b.add_reset(0).add_gate(Gate::H, &[0]).add_measure(0, 0);
    b.end().unwrap();
    b.build().unwrap()
}

#[test]
fn repeat_until_success_always_ends_on_zero() {
    let shots = simulate_program(&rus()).seed(7).shots(200).unwrap();
    assert!(shots.shots.iter().all(|shot| !shot[0]));
    assert_eq!(shots.metadata.backend, ResolvedBackend::Stabilizer);
}

#[test]
fn a_loop_past_the_step_bound_names_itself() {
    let mut b = DynamicProgramBuilder::new(1, 0);
    b.begin_while("forever", ClassicalExpr::from(true));
    b.add_gate(Gate::X, &[0]);
    b.end().unwrap();
    let program = b.build().unwrap();
    let err = simulate_program(&program)
        .max_steps(50)
        .seed(1)
        .shots(2)
        .unwrap_err();
    match err {
        PrismError::StepLimit { region, max_steps } => {
            assert_eq!(region, "loop `forever`");
            assert_eq!(max_steps, 50);
        }
        other => panic!("expected a step limit, got {other:?}"),
    }
}

#[test]
fn a_reused_statevector_matches_a_fresh_one_per_shot() {
    let mut b = DynamicProgramBuilder::new(2, 2);
    let n = b.declare("n", ClassicalType::Uint { width: 4 }, 0i64.into());
    b.add_gate(Gate::Ry(0.7), &[0]).add_gate(Gate::Cx, &[0, 1]);
    b.add_measure(0, 0);
    b.begin_while(
        "count",
        ClassicalExpr::binary(BinaryOp::Lt, n.into(), 3i64.into()),
    );
    b.add_gate(Gate::Ry(0.4), &[1]).add_measure(1, 1);
    b.assign(
        n,
        ClassicalExpr::binary(BinaryOp::Add, n.into(), 1i64.into()),
    );
    b.end().unwrap();
    let program = b.build().unwrap();
    let prepared = Prepared::new(
        &program,
        &BackendKind::Statevector,
        3,
        100,
        &ResolvedLimits::process_default(),
        None,
    )
    .unwrap();
    let reused = prepared
        .run_per_shot(&BackendKind::Statevector, 64, 3)
        .unwrap();
    let fresh: Vec<Vec<bool>> = (0..64)
        .map(|i| {
            let shot_seed = mix_seed(3, i);
            let mut backend = StatevectorBackend::new(shot_seed);
            prepared
                .run_shot(&mut backend, &mut Vec::new(), shot_seed)
                .unwrap()
                .0
        })
        .collect();
    assert_eq!(reused.shots, fresh);
}

#[test]
fn sparse_quasi_static_source_ids_compact_across_blocks_and_actions() {
    use crate::sim::noise::{GateFilter, NoiseBuilder, NoiseChannel};
    use crate::sim::unified_pauli::PauliAxis;

    let build_prog = || {
        let mut b = DynamicProgramBuilder::new(2, 2);
        let flag = b.declare("flag", ClassicalType::Bool, true.into());
        b.add_gate(Gate::H, &[0]);
        b.add_measure(0, 0);
        b.begin_if(ClassicalExpr::Var(flag));
        b.add_gate(Gate::H, &[1]);
        b.add_rotation(RotationKind::Rx, &[1], ClassicalExpr::from(0.5));
        b.add_measure(1, 1);
        b.end().unwrap();
        b.build().unwrap()
    };

    let program = build_prog();
    let sparse_rules = NoiseBuilder::new()
        .after_gates(
            GateFilter::all().named("h"),
            NoiseChannel::QuasiStatic {
                axis: PauliAxis::Z,
                weights: vec![(1usize << 61, 0.25)],
            },
        )
        .after_gates(
            GateFilter::all().named("rx"),
            NoiseChannel::QuasiStatic {
                axis: PauliAxis::X,
                weights: vec![(1usize << 61, 0.15), (usize::MAX, -0.2)],
            },
        );
    let dense_rules = NoiseBuilder::new()
        .after_gates(
            GateFilter::all().named("h"),
            NoiseChannel::QuasiStatic {
                axis: PauliAxis::Z,
                weights: vec![(0, 0.25)],
            },
        )
        .after_gates(
            GateFilter::all().named("rx"),
            NoiseChannel::QuasiStatic {
                axis: PauliAxis::X,
                weights: vec![(0, 0.15), (1, -0.2)],
            },
        );

    let (compiled, _) = ProgramNoise::compile(&program, &sparse_rules).unwrap();
    let memory = compiled
        .memory
        .expect("quasi-static sources require shot memory");
    assert_eq!(memory.source_count(), 2);

    let sparse_shots = simulate_program(&program)
        .noise(&sparse_rules)
        .seed(42)
        .shots(64)
        .unwrap();
    let dense_shots = simulate_program(&program)
        .noise(&dense_rules)
        .seed(42)
        .shots(64)
        .unwrap();
    assert_eq!(sparse_shots.shots, dense_shots.shots);
}

#[test]
fn a_reused_stabilizer_matches_a_fresh_one_per_shot() {
    use crate::circuit::ClassicalCondition;
    use crate::sim::simulate;

    for n in [128usize, 256, 260] {
        let mut b = DynamicProgramBuilder::new(n, 4);
        for q in (0..n).step_by(2) {
            b.add_gate(Gate::H, &[q]).add_gate(Gate::Cx, &[q, q + 1]);
        }
        b.add_measure(0, 0);
        b.begin_if(ClassicalExpr::Bit(0));
        b.add_gate(Gate::S, &[1]).add_gate(Gate::H, &[1]);
        b.end().unwrap();
        b.add_measure(1, 1);
        b.begin_while("retry", ClassicalExpr::Bit(1));
        b.add_reset(1).add_gate(Gate::H, &[1]).add_measure(1, 1);
        b.end().unwrap();
        b.add_measure(n - 2, 2).add_measure(n - 1, 3);
        let program = b.build().unwrap();

        let prepared = Prepared::new(
            &program,
            &BackendKind::Stabilizer,
            7,
            100,
            &ResolvedLimits::process_default(),
            None,
        )
        .unwrap();
        let reused = prepared
            .run_per_shot(&BackendKind::Stabilizer, 64, 7)
            .unwrap();
        let fresh: Vec<Vec<bool>> = (0..64)
            .map(|i| {
                let shot_seed = mix_seed(7, i);
                let mut backend = StabilizerBackend::new(shot_seed);
                prepared
                    .run_shot(&mut backend, &mut Vec::new(), shot_seed)
                    .unwrap()
                    .0
            })
            .collect();
        assert_eq!(reused.shots, fresh);
    }

    // Static conditional Clifford route (`shot_routes.rs`) at 128q and 256q.
    for n in [128usize, 256] {
        let mut c = Circuit::new(n, 2);
        for q in 0..n - 1 {
            c.add_gate(Gate::H, &[q]);
            c.add_gate(Gate::Cx, &[q, q + 1]);
        }
        c.add_measure(0, 0);
        c.instructions.push(Instruction::Conditional {
            condition: ClassicalCondition::BitIsOne(0),
            gate: Gate::S,
            targets: crate::circuit::smallvec![1],
        });
        c.instructions.push(Instruction::Conditional {
            condition: ClassicalCondition::BitIsOne(0),
            gate: Gate::H,
            targets: crate::circuit::smallvec![1],
        });
        c.add_measure(1, 1);

        let parallel = simulate(&c)
            .backend(BackendKind::Stabilizer)
            .seed(11)
            .shots(32)
            .unwrap();
        let fresh: Vec<Vec<bool>> = (0..32)
            .map(|i| {
                let mut b = StabilizerBackend::new(mix_seed(11, i));
                b.init(n, 2).unwrap();
                b.apply_instructions(&c.instructions).unwrap();
                b.classical_results().to_vec()
            })
            .collect();
        assert_eq!(parallel.shots, fresh);
    }

    // Lazy reuse across shots after destabilizer materialization and width changes.
    let mut reusable = StabilizerBackend::new(1);
    for &(n, lazy) in &[
        (260, true),
        (256, true),
        (128, true),
        (256, false),
        (0, true),
    ] {
        reusable.prepare_for_shot(19, lazy);
        reusable.init(n, usize::from(n > 0)).unwrap();
        if n >= 2 {
            reusable
                .apply(&Instruction::Gate {
                    gate: Gate::H,
                    targets: crate::circuit::smallvec![0],
                })
                .unwrap();
            reusable
                .apply(&Instruction::Gate {
                    gate: Gate::Cx,
                    targets: crate::circuit::smallvec![0, 1],
                })
                .unwrap();
            reusable
                .apply(&Instruction::Measure {
                    qubit: 0,
                    classical_bit: 0,
                })
                .unwrap();
            let mut fresh = StabilizerBackend::new(19);
            fresh.init(n, 1).unwrap();
            fresh
                .apply(&Instruction::Gate {
                    gate: Gate::H,
                    targets: crate::circuit::smallvec![0],
                })
                .unwrap();
            fresh
                .apply(&Instruction::Gate {
                    gate: Gate::Cx,
                    targets: crate::circuit::smallvec![0, 1],
                })
                .unwrap();
            fresh
                .apply(&Instruction::Measure {
                    qubit: 0,
                    classical_bit: 0,
                })
                .unwrap();
            assert_eq!(reusable.classical_results(), fresh.classical_results());
        }
    }

    #[cfg(feature = "parallel")]
    {
        use crate::backend::stabilizer::kernels::par_rows;
        use crate::backend::{MIN_QUBITS_FOR_PAR_GATES, with_serial_kernels};

        assert!(par_rows(MIN_QUBITS_FOR_PAR_GATES));
        with_serial_kernels(|| {
            assert!(!par_rows(MIN_QUBITS_FOR_PAR_GATES));
        });
        assert!(par_rows(MIN_QUBITS_FOR_PAR_GATES));

        let tight = ResolvedLimits::resolve(Some(&Limits {
            memory_budget_bytes: Some(1 << 20),
            ..Limits::default()
        }));
        assert!(super::super::batch::stabilizer_shots_split_across_workers(
            128, 32, &tight
        ));
        assert!(!super::super::batch::stabilizer_shots_split_across_workers(
            2048, 32, &tight
        ));
    }
}

#[test]
fn hyper_tableau_dynamic_program_parity_and_step_limit() {
    use crate::circuit::dynamic::{ClassicalExpr, ClassicalValue, DynamicProgramBuilder};

    let build_program = |n: usize| {
        let mut b = DynamicProgramBuilder::new(n, 2);
        b.add_gate(Gate::H, &[0]);
        for q in 1..n {
            b.add_gate(Gate::Cx, &[q - 1, q]);
        }
        b.add_measure(0, 0);
        b.begin_if(ClassicalExpr::Bit(0));
        for q in 0..n {
            b.add_gate(Gate::S, &[q]);
        }
        b.end().unwrap();
        b.begin_else().unwrap();
        for q in 0..n {
            b.add_gate(Gate::H, &[q]);
        }
        b.end().unwrap();
        b.add_measure(n - 1, 1);
        b.build().unwrap().with_private_bits(1)
    };

    let limits = ResolvedLimits::resolve(None);
    for (n, shots) in [(2, 65), (64, 130), (128, 64), (256, 70), (260, 20)] {
        let program = build_program(n);
        let got = simulate_program(&program)
            .backend(BackendKind::Auto)
            .seed(0xDEAD_BEEF)
            .shots(shots)
            .unwrap();
        assert_eq!(got.num_classical_bits(), 1);
        assert_eq!(got.metadata.backend, crate::ResolvedBackend::Stabilizer);

        let prepared = Prepared::new(
            &program,
            &BackendKind::Stabilizer,
            0xDEAD_BEEF,
            DEFAULT_MAX_STEPS,
            &limits,
            None,
        )
        .unwrap();
        let mut vars = Vec::new();
        for i in 0..shots {
            let shot_seed = mix_seed(0xDEAD_BEEF, i);
            let mut backend = StabilizerBackend::new(shot_seed);
            let (mut bits, _) = prepared
                .run_shot(&mut backend, &mut vars, shot_seed)
                .unwrap();
            bits.truncate(program.num_classical_bits());
            assert_eq!(got.shots[i], bits, "mismatch at n={n} shot={i}");
        }
    }

    // Step limit enforcement on a diverging loop.
    let mut lb = DynamicProgramBuilder::new(1, 1);
    lb.begin_while("spin", ClassicalExpr::Const(ClassicalValue::Bool(true)));
    lb.add_gate(Gate::H, &[0]).add_measure(0, 0);
    lb.end().unwrap();
    let spin_prog = lb.build().unwrap();
    let err = simulate_program(&spin_prog)
        .backend(BackendKind::Stabilizer)
        .seed(42)
        .max_steps(5)
        .shots(32)
        .unwrap_err();
    assert!(matches!(
        err,
        PrismError::StepLimit {
            ref region,
            max_steps: 5
        } if region == "loop `spin`"
    ));
}
