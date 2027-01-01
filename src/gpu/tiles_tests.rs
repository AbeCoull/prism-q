use super::*;
use crate::backend::Backend;
use crate::backend::statevector::StatevectorBackend;
use crate::circuit::Instruction;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

fn apply_op(state: &mut [Complex64], op: &TileOp<'_>) {
    let zero = Complex64::new(0.0, 0.0);
    let bit = |i: usize, q: usize| (i >> q) & 1;
    match *op {
        TileOp::Mat1 { q, m } => apply_1q(state, q, m),
        TileOp::Diag1 { q, d } => apply_1q(state, q, [[d[0], zero], [zero, d[1]]]),
        TileOp::Anti1 { q, d } => apply_1q(state, q, [[zero, d[0]], [d[1], zero]]),
        TileOp::Cx { control, target } => {
            for i in 0..state.len() {
                if bit(i, control) == 1 && bit(i, target) == 0 {
                    state.swap(i, i | 1 << target);
                }
            }
        }
        TileOp::Swap { a, b } => {
            for i in 0..state.len() {
                if bit(i, a) == 1 && bit(i, b) == 0 {
                    state.swap(i, i ^ (1 << a) ^ (1 << b));
                }
            }
        }
        TileOp::Diag2 { a, b, d } => {
            for (i, amp) in state.iter_mut().enumerate() {
                *amp *= d[2 * bit(i, a) + bit(i, b)];
            }
        }
        TileOp::Mono2q { hi, lo, src, scale } => {
            for i in 0..state.len() {
                if bit(i, hi) == 0 && bit(i, lo) == 0 {
                    let idx = [i, i | 1 << lo, i | 1 << hi, i | 1 << hi | 1 << lo];
                    let v = idx.map(|j| state[j]);
                    for (r, &j) in idx.iter().enumerate() {
                        state[j] = scale[r] * v[src[r] as usize];
                    }
                }
            }
        }
        TileOp::Block2q {
            hi,
            lo,
            pairing,
            b0,
            b1,
        } => {
            for i in 0..state.len() {
                if bit(i, hi) == 0 && bit(i, lo) == 0 {
                    let idx = [i, i | 1 << lo, i | 1 << hi, i | 1 << hi | 1 << lo];
                    let ((p0, p1), (q0, q1)) = match pairing {
                        Block2x2Pairing::Low => ((idx[0], idx[1]), (idx[2], idx[3])),
                        Block2x2Pairing::High => ((idx[0], idx[2]), (idx[1], idx[3])),
                        Block2x2Pairing::Fsim => ((idx[0], idx[3]), (idx[1], idx[2])),
                    };
                    let (a0, a1) = (state[p0], state[p1]);
                    state[p0] = b0[0][0] * a0 + b0[0][1] * a1;
                    state[p1] = b0[1][0] * a0 + b0[1][1] * a1;
                    let (c0, c1) = (state[q0], state[q1]);
                    state[q0] = b1[0][0] * c0 + b1[0][1] * c1;
                    state[q1] = b1[1][0] * c0 + b1[1][1] * c1;
                }
            }
        }
        TileOp::Dense2q { hi, lo, m } => {
            for i in 0..state.len() {
                if bit(i, hi) == 0 && bit(i, lo) == 0 {
                    let idx = [i, i | 1 << lo, i | 1 << hi, i | 1 << hi | 1 << lo];
                    let v = idx.map(|j| state[j]);
                    for (r, &j) in idx.iter().enumerate() {
                        state[j] = (0..4).map(|c| m[r][c] * v[c]).sum();
                    }
                }
            }
        }
        TileOp::PauliRot {
            xmask,
            zmask,
            theta,
        } => {
            let (sn, cs) = (theta * 0.5).sin_cos();
            let xm = xmask as usize;
            let zm = zmask as usize;
            if xm == 0 {
                let even = Complex64::new(cs, -sn);
                let odd = Complex64::new(cs, sn);
                for (i, amp) in state.iter_mut().enumerate() {
                    *amp *= if (i & zm).count_ones() & 1 == 0 {
                        even
                    } else {
                        odd
                    };
                }
            } else {
                let num_y = (xm & zm).count_ones();
                let factor = match (num_y + 3) & 3 {
                    0 => Complex64::new(sn, 0.0),
                    1 => Complex64::new(0.0, sn),
                    2 => Complex64::new(-sn, 0.0),
                    _ => Complex64::new(0.0, -sn),
                };
                let pivot_bit = 1usize << xm.trailing_zeros();
                for i in 0..state.len() {
                    if i & pivot_bit != 0 {
                        continue;
                    }
                    let j = i ^ xm;
                    let fi = if (j & zm).count_ones() & 1 == 0 {
                        factor
                    } else {
                        -factor
                    };
                    let fj = if (i & zm).count_ones() & 1 == 0 {
                        factor
                    } else {
                        -factor
                    };
                    let a = state[i];
                    let b = state[j];
                    state[i] = a * cs + fi * b;
                    state[j] = b * cs + fj * a;
                }
            }
        }
        TileOp::Gate { gate, targets } => {
            let mut host = StatevectorBackend::new(42);
            host.init_from_amplitudes(state.to_vec(), 0).unwrap();
            host.apply(&Instruction::Gate {
                gate: gate.clone(),
                targets: targets.iter().copied().collect(),
            })
            .unwrap();
            state.copy_from_slice(&host.export_statevector().unwrap());
        }
    }
}

fn apply_1q(state: &mut [Complex64], q: usize, m: [[Complex64; 2]; 2]) {
    for i in 0..state.len() {
        if (i >> q) & 1 == 0 {
            let (a, b) = (state[i], state[i | 1 << q]);
            state[i] = m[0][0] * a + m[0][1] * b;
            state[i | 1 << q] = m[1][0] * a + m[1][1] * b;
        }
    }
}

fn random_state(n: usize, rng: &mut ChaCha8Rng) -> Vec<Complex64> {
    (0..1 << n)
        .map(|_| Complex64::new(rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5))
        .collect()
}

fn random_1q(rng: &mut ChaCha8Rng) -> [[Complex64; 2]; 2] {
    let (a, b, c) = (
        rng.random::<f64>(),
        rng.random::<f64>(),
        rng.random::<f64>(),
    );
    crate::gates::mat_mul_2x2(&Gate::Ry(b).matrix_2x2(), &Gate::Rz(a + c).matrix_2x2())
}

fn random_ops<'a>(
    n: usize,
    count: usize,
    dense: &'a [[Complex64; 4]; 4],
    rng: &mut ChaCha8Rng,
) -> Vec<TileOp<'a>> {
    let phase = |rng: &mut ChaCha8Rng| Complex64::from_polar(1.0, rng.random::<f64>() * 6.0);
    (0..count)
        .map(|_| {
            let a = rng.random_range(0..n);
            let b = (a + rng.random_range(1..n)) % n;
            match rng.random_range(0..7) {
                0 => TileOp::Mat1 {
                    q: a,
                    m: random_1q(rng),
                },
                1 => TileOp::Diag1 {
                    q: a,
                    d: [phase(rng), phase(rng)],
                },
                2 => TileOp::Anti1 {
                    q: a,
                    d: [phase(rng), phase(rng)],
                },
                3 => TileOp::Cx {
                    control: a,
                    target: b,
                },
                4 => TileOp::Swap { a, b },
                5 => TileOp::Diag2 {
                    a,
                    b,
                    d: [phase(rng), phase(rng), phase(rng), phase(rng)],
                },
                _ => TileOp::Dense2q {
                    hi: a,
                    lo: b,
                    m: dense,
                },
            }
        })
        .collect()
}

fn assert_close(got: &[Complex64], want: &[Complex64]) {
    crate::test_support::assert_amps_close(got, want, 1e-12);
}

fn run_plan(state: &mut [Complex64], ops: &[TileOp<'_>], plan: &Plan) {
    for step in &plan.steps {
        match step {
            Step::Tile { ops: range, .. }
            | Step::Ozaki5q { ops: range, .. }
            | Step::Ozaki6q { ops: range, .. } => {
                for &i in &plan.order[range.clone()] {
                    apply_op(state, &ops[i as usize]);
                }
            }
            Step::Single(i) => apply_op(state, &ops[*i as usize]),
        }
    }
}

fn check_plan(ops: &[TileOp<'_>], n: usize, geometry: &Geometry, plan: &Plan) {
    let mut seen = vec![false; ops.len()];
    for &i in &plan.order {
        assert!(!seen[i as usize], "op {i} scheduled twice");
        seen[i as usize] = true;
    }
    assert!(seen.iter().all(|&s| s), "an op was dropped");
    let all = (1u64 << n) - 1;
    for step in &plan.steps {
        if let Step::Tile { qubits, ops: range } = step {
            assert_eq!(qubits & geometry.anchor, geometry.anchor);
            assert!((qubits & !geometry.anchor).count_ones() <= geometry.budget);
            assert_eq!(qubits & !all, 0);
            assert!(range.len() >= MIN_TILE_OPS && range.len() <= geometry.max_ops);
            let mut coefs = 0;
            for &i in &plan.order[range.clone()] {
                let op = &ops[i as usize];
                assert_eq!(op.masks().0 & !qubits, 0, "{op:?} outside tile {qubits:b}");
                coefs += op.coefs().expect("only tileable ops ride in a tile");
            }
            assert!(coefs <= geometry.max_coefs);
        }
        if let Step::Ozaki5q { qubits, ops: range } = step {
            assert!(qubits.windows(2).all(|w| w[0] < w[1]));
            let mask = qubits.iter().fold(0u64, |m, &q| m | (1u64 << q));
            assert_eq!(mask & !all, 0);
            for &i in &plan.order[range.clone()] {
                let op = &ops[i as usize];
                assert_eq!(op.masks().0 & !mask, 0, "{op:?} outside ozaki5q {mask:b}");
            }
        }
        if let Step::Ozaki6q { qubits, ops: range } = step {
            assert!(qubits.windows(2).all(|w| w[0] < w[1]));
            let mask = qubits.iter().fold(0u64, |m, &q| m | (1u64 << q));
            assert_eq!(mask & !all, 0);
            for &i in &plan.order[range.clone()] {
                let op = &ops[i as usize];
                assert_eq!(op.masks().0 & !mask, 0, "{op:?} outside ozaki6q {mask:b}");
            }
        }
    }
}

const SMALL: Geometry = Geometry {
    anchor: 0b11,
    budget: 3,
    max_ops: 12,
    max_coefs: 48,
};

#[test]
#[ignore = "deterministic schedule census"]
fn diagonal_run_census() {
    use crate::circuit::fusion::{FusionProfile, fuse_circuit_for_profile};
    let seed = 0xDEAD_BEEF;
    for n in [18, 20, 24] {
        for (name, circuit) in [
            (
                "hea_l5",
                crate::circuits::hardware_efficient_ansatz(n, 5, seed),
            ),
            ("qaoa_l3", crate::circuits::qaoa_circuit(n, 3, seed)),
            (
                "diag_mixed_l6",
                crate::circuits::diagonal_mixed_circuit(n, 6, seed),
            ),
            ("random_d10", crate::circuits::random_circuit(n, 10, seed)),
            ("qv", crate::circuits::quantum_volume_circuit(n, n, seed)),
        ] {
            let fused = fuse_circuit_for_profile(&circuit, true, n, FusionProfile::Device);
            let mut ops = Vec::new();
            for inst in &fused.instructions {
                if let Instruction::Gate { gate, targets } = inst {
                    lower(&mut ops, gate, targets);
                }
            }
            let mut schedule = Plan::default();
            plan(&ops, n, &k::MIXED_TILE_GEOMETRY, &mut schedule);
            let (mut diagonal_ops, mut runs, mut combined, mut longest) = (0, 0, 0, 0);
            for step in &schedule.steps {
                if let Step::Tile { ops: range, .. } = step {
                    let mut len = 0;
                    for i in schedule.order[range.clone()].iter().map(Some).chain([None]) {
                        if i.is_some_and(|&i| {
                            matches!(ops[i as usize], TileOp::Diag1 { .. } | TileOp::Diag2 { .. })
                        }) {
                            len += 1;
                            diagonal_ops += 1;
                        } else if len > 0 {
                            runs += 1;
                            combined += usize::from(len > 1);
                            longest = longest.max(len);
                            len = 0;
                        }
                    }
                }
            }
            println!(
                "{name}/{n}: launches={} diagonal_ops={diagonal_ops} runs={runs} combined_runs={combined} longest={longest} shared_access_upper_bound={}->{}",
                schedule.steps.len(),
                2 * diagonal_ops,
                2 * runs,
            );
        }
    }
}

#[test]
fn separated_diagonal_runs_survive_planning() {
    for n in [18, 21] {
        let mut ops = Vec::new();
        for q in 0..n {
            push_1q(&mut ops, q, Gate::H.matrix_2x2());
        }
        for _ in 0..4 {
            for k in 0..6 {
                let (a, b) = if k % 2 == 0 { (0, n - 1) } else { (n - 1, 0) };
                ops.extend([
                    TileOp::Diag1 { q: a, d: [ONE; 2] },
                    TileOp::Diag1 { q: b, d: [ONE; 2] },
                    TileOp::Diag2 { a, b, d: [ONE; 4] },
                    TileOp::Diag2 {
                        a: b,
                        b: a,
                        d: [ONE; 4],
                    },
                    TileOp::Diag2 { a, b, d: [ONE; 4] },
                ]);
            }
            push_1q(&mut ops, n - 1, Gate::H.matrix_2x2());
            push_1q(&mut ops, 0, Gate::Y.matrix_2x2());
            ops.push(TileOp::Cx {
                control: n - 1,
                target: 0,
            });
            ops.push(TileOp::Swap { a: 0, b: n - 2 });
        }
        let mut schedule = Plan::default();
        plan(&ops, n, &k::MIXED_TILE_GEOMETRY, &mut schedule);
        let (mut combined, mut longest) = (0, 0);
        for step in &schedule.steps {
            if let Step::Tile { ops: range, .. } = step {
                let mut len = 0;
                for i in schedule.order[range.clone()].iter().map(Some).chain([None]) {
                    if i.is_some_and(|&i| {
                        matches!(ops[i as usize], TileOp::Diag1 { .. } | TileOp::Diag2 { .. })
                    }) {
                        len += 1;
                    } else {
                        combined += usize::from(len > 1);
                        longest = longest.max(len);
                        len = 0;
                    }
                }
            }
        }
        assert!(combined >= 4 && longest >= 20);
        println!(
            "separated/{n}: launches={} combined_runs={combined} longest={longest}",
            schedule.steps.len()
        );
    }
}

#[test]
fn plan_matches_in_order_application_on_random_windows() {
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let dense = {
        let mut m = Gate::Cx.matrix_4x4();
        m = crate::gates::mat_mul_4x4(
            &m,
            &crate::gates::kron_2x2(&random_1q(&mut rng), &random_1q(&mut rng)),
        );
        m
    };
    let mut plan_out = Plan::default();
    for (n, count) in [(4, 30), (7, 60), (9, 120), (9, 400)] {
        let ops = random_ops(n, count, &dense, &mut rng);
        plan(&ops, n, &SMALL, &mut plan_out);
        check_plan(&ops, n, &SMALL, &plan_out);
        let start = random_state(n, &mut rng);
        let mut want = start.clone();
        for op in &ops {
            apply_op(&mut want, op);
        }
        let mut got = start;
        run_plan(&mut got, &ops, &plan_out);
        assert_close(&got, &want);
    }
}

#[test]
fn plan_tiles_a_ladder_in_a_few_passes() {
    let n = 12;
    let circuit = crate::circuits::hardware_efficient_ansatz(n, 3, 42);
    let fused = crate::circuit::fusion::fuse_circuit_for_profile(
        &circuit,
        true,
        n,
        crate::circuit::fusion::FusionProfile::Device,
    );
    let mut ops = Vec::new();
    for inst in &fused.instructions {
        if let Instruction::Gate { gate, targets } = inst {
            lower(&mut ops, gate, targets);
        }
    }
    assert!(ops.iter().all(|op| op.coefs().is_some()));
    let geometry = Geometry {
        anchor: 0b11,
        budget: 5,
        max_ops: 128,
        max_coefs: 440,
    };
    let mut out = Plan::default();
    plan(&ops, n, &geometry, &mut out);
    check_plan(&ops, n, &geometry, &out);
    assert!(
        out.steps.len() * 8 <= ops.len(),
        "{} steps for {} ops",
        out.steps.len(),
        ops.len()
    );
}

#[test]
fn lowering_matches_the_host_statevector() {
    let n = 6;
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let mut insts = Vec::new();
    let g = |gate: Gate, targets: &[usize]| Instruction::Gate {
        gate,
        targets: targets.iter().copied().collect(),
    };
    for q in 0..n {
        insts.push(g(Gate::Ry(0.3 + 0.2 * q as f64), &[q]));
        insts.push(g(Gate::Rz(0.1 * q as f64), &[q]));
    }
    let m1 = random_1q(&mut rng);
    let cu = crate::gates::mat_mul_2x2(&m1, &Gate::X.matrix_2x2());
    let dense = crate::gates::mat_mul_4x4(
        &Gate::Cx.matrix_4x4(),
        &crate::gates::kron_2x2(&m1, &Gate::H.matrix_2x2()),
    );
    let gates = [
        (Gate::X, vec![0]),
        (Gate::Y, vec![5]),
        (Gate::H, vec![2]),
        (Gate::T, vec![3]),
        (Gate::Fused(Box::new(m1)), vec![4]),
        (Gate::Cx, vec![4, 1]),
        (Gate::Cz, vec![0, 5]),
        (Gate::Swap, vec![2, 4]),
        (Gate::Rzz(0.7), vec![3, 1]),
        (Gate::cphase(0.9), vec![5, 2]),
        (Gate::Cu(Box::new(cu)), vec![1, 3]),
        (Gate::Cu(Box::new(Gate::S.matrix_2x2())), vec![0, 2]),
        (Gate::Fused2q(Box::new(dense)), vec![5, 0]),
        (Gate::Fused2q(Box::new(Gate::Cx.matrix_4x4())), vec![1, 4]),
        (Gate::Fused2q(Box::new(Gate::Swap.matrix_4x4())), vec![3, 0]),
        (
            Gate::Multi2q(Box::new(crate::gates::Multi2qData::new(vec![
                (2, 3, Gate::Cz.matrix_4x4()),
                (0, 4, dense),
            ]))),
            vec![0, 2, 3, 4],
        ),
        (
            Gate::MultiFused(Box::new(crate::gates::MultiFusedData::new(vec![
                (1, m1),
                (2, Gate::S.matrix_2x2()),
            ]))),
            vec![1, 2],
        ),
        (
            Gate::BatchRzz(Box::new(crate::gates::BatchRzzData::new(vec![
                (0, 1, 0.4),
                (2, 5, -1.1),
            ]))),
            vec![0, 1, 2, 5],
        ),
        (
            Gate::BatchPhase(Box::new(crate::gates::BatchPhaseData::new([
                (1, Complex64::from_polar(1.0, 0.3)),
                (4, Complex64::from_polar(1.0, -0.8)),
            ]))),
            vec![3],
        ),
    ];
    for (gate, targets) in gates {
        insts.push(g(gate, &targets));
    }
    let mut ops = Vec::new();
    for inst in &insts {
        if let Instruction::Gate { gate, targets } = inst {
            lower(&mut ops, gate, targets);
        }
    }
    let mut host = StatevectorBackend::new(42);
    host.init(n, 0).unwrap();
    for inst in &insts {
        host.apply(inst).unwrap();
    }
    let mut got = vec![Complex64::new(0.0, 0.0); 1 << n];
    got[0] = Complex64::new(1.0, 0.0);
    for op in &ops {
        apply_op(&mut got, op);
    }
    assert_close(&got, &host.export_statevector().unwrap());
}

#[test]
fn plan_packs_dense_qv_pairs_into_tiles() {
    let n = 20;
    let circuit = crate::circuits::quantum_volume_circuit(n, n, 0xDEAD_BEEF);
    let fused = crate::circuit::fusion::fuse_circuit_for_profile(
        &circuit,
        true,
        n,
        crate::circuit::fusion::FusionProfile::Device,
    );
    let mut ops = Vec::new();
    for inst in &fused.instructions {
        if let Instruction::Gate { gate, targets } = inst {
            lower(&mut ops, gate, targets);
        }
    }
    let mut schedule = Plan::default();
    plan(&ops, n, &k::MIXED_TILE_GEOMETRY, &mut schedule);
    check_plan(&ops, n, &k::MIXED_TILE_GEOMETRY, &schedule);
    assert!(
        schedule.steps.len() * 6 <= ops.len(),
        "{} steps for {} dense ops",
        schedule.steps.len(),
        ops.len()
    );
}

#[test]
fn plan_coalesces_interleaved_qaoa_diagonal_runs() {
    let n = 20;
    let circuit = crate::circuits::qaoa_circuit(n, 3, 0xDEAD_BEEF);
    let fused = crate::circuit::fusion::fuse_circuit_for_profile(
        &circuit,
        true,
        n,
        crate::circuit::fusion::FusionProfile::Device,
    );
    let mut ops = Vec::new();
    for inst in &fused.instructions {
        if let Instruction::Gate { gate, targets } = inst {
            lower(&mut ops, gate, targets);
        }
    }
    let mut schedule = Plan::default();
    plan(&ops, n, &k::MIXED_TILE_GEOMETRY, &mut schedule);
    check_plan(&ops, n, &k::MIXED_TILE_GEOMETRY, &schedule);
    let (mut runs, mut longest) = (0usize, 0usize);
    for step in &schedule.steps {
        if let Step::Tile { ops: range, .. } = step {
            let mut len = 0;
            for i in schedule.order[range.clone()].iter().map(Some).chain([None]) {
                if i.is_some_and(|&i| {
                    matches!(ops[i as usize], TileOp::Diag1 { .. } | TileOp::Diag2 { .. })
                }) {
                    len += 1;
                } else if len > 0 {
                    runs += 1;
                    longest = longest.max(len);
                    len = 0;
                }
            }
        }
    }
    assert!(runs <= 12 && longest >= 8, "runs={runs} longest={longest}");
}

#[test]
fn compose_5q_unitary_matches_sequential_ops() {
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let dense = crate::gates::mat_mul_4x4(
        &Gate::Cx.matrix_4x4(),
        &crate::gates::kron_2x2(&random_1q(&mut rng), &Gate::H.matrix_2x2()),
    );
    let ops = random_ops(5, 24, &dense, &mut rng);
    let u = k::compose_5q_unitary([0, 1, 2, 3, 4], ops.iter());

    let mut expected = random_state(5, &mut rng);
    let initial = expected.clone();
    for op in &ops {
        apply_op(&mut expected, op);
    }
    let mut got = vec![Complex64::new(0.0, 0.0); 32];
    for (r, slot) in got.iter_mut().enumerate() {
        *slot = (0..32).map(|c| u[r * 32 + c] * initial[c]).sum();
    }
    assert_close(&got, &expected);
}

#[test]
fn plan_with_ozaki_preserves_qv_semantics_and_emits_5q_clusters() {
    let n = 14;
    let circuit = crate::circuits::quantum_volume_circuit(n, 10, 0xDEAD_BEEF);
    let fused = crate::circuit::fusion::fuse_circuit_for_profile(
        &circuit,
        true,
        n,
        crate::circuit::fusion::FusionProfile::Device,
    );
    let mut ops = Vec::new();
    for inst in &fused.instructions {
        if let Instruction::Gate { gate, targets } = inst {
            lower(&mut ops, gate, targets);
        }
    }
    let mut schedule = Plan::default();
    plan_with_ozaki(&ops, n, &k::MIXED_TILE_GEOMETRY, true, &mut schedule);
    check_plan(&ops, n, &k::MIXED_TILE_GEOMETRY, &schedule);
    let ozaki_steps = schedule
        .steps
        .iter()
        .filter(|s| matches!(s, Step::Ozaki5q { .. }))
        .count();
    assert!(
        ozaki_steps >= 4,
        "expected >= 4 Ozaki5q steps, got {ozaki_steps}"
    );

    let mut rng = ChaCha8Rng::seed_from_u64(7);
    let mut expected = random_state(n, &mut rng);
    let mut actual = expected.clone();
    for op in &ops {
        apply_op(&mut expected, op);
    }
    run_plan(&mut actual, &ops, &schedule);
    assert_close(&actual, &expected);
}

#[test]
fn push_1q_factors_diag_real_and_classifies_axis_forms() {
    use crate::gates::mat_mul_2x2;

    let h = Gate::H.matrix_2x2();
    let s = Gate::S.matrix_2x2();
    let x = Gate::X.matrix_2x2();
    let y = Gate::Y.matrix_2x2();
    let t = Gate::T.matrix_2x2();
    let ry = Gate::Ry(0.73).matrix_2x2();
    let rz = Gate::Rz(1.41).matrix_2x2();
    let rx = Gate::Rx(0.55).matrix_2x2();

    assert_eq!(mat1_form(&h), MIX_FORM_REAL);
    assert_eq!(mat1_form(&rx), MIX_FORM_RX);
    assert_eq!(mat1_form(&mat_mul_2x2(&h, &s)), MIX_FORM_COL_IMAG);
    assert_eq!(mat1_form(&mat_mul_2x2(&s, &h)), MIX_FORM_ROW_IMAG);
    assert_eq!(
        mat1_form(&mat_mul_2x2(&mat_mul_2x2(&x, &s), &h)),
        MIX_FORM_ROW0_IMAG
    );
    assert_eq!(
        mat1_form(&mat_mul_2x2(&h, &mat_mul_2x2(&s, &x))),
        MIX_FORM_COL0_IMAG
    );
    assert_eq!(mat1_form(&mat_mul_2x2(&y, &h)), MIX_FORM_IMAG);
    let i_rx = rx.map(|row| row.map(|v| Complex64::new(0.0, 1.0) * v));
    assert_eq!(mat1_form(&i_rx), MIX_FORM_ANTI_RX);

    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let init = random_state(3, &mut rng);
    for m in [
        mat_mul_2x2(&rz, &ry),
        mat_mul_2x2(&ry, &rz),
        mat_mul_2x2(&t, &h),
        mat_mul_2x2(&h, &t),
        mat_mul_2x2(&mat_mul_2x2(&rz, &ry), &Gate::Rz(0.9).matrix_2x2()),
    ] {
        let mut ops = Vec::new();
        push_1q(&mut ops, 1, m);
        let mut got = init.clone();
        for op in &ops {
            apply_op(&mut got, op);
        }
        let mut want = init.clone();
        apply_1q(&mut want, 1, m);
        assert_close(&got, &want);
    }

    let mut hea_ops = Vec::new();
    push_1q(&mut hea_ops, 0, mat_mul_2x2(&rz, &ry));
    assert_eq!(hea_ops.len(), 2);
    assert!(matches!(hea_ops[0], TileOp::Mat1 { m, .. } if mat1_form(&m) == MIX_FORM_REAL));
    assert!(matches!(hea_ops[1], TileOp::Diag1 { .. }));

    // Non-finite entries and small residual phases above AXIS_TOL must not factor.
    assert!(
        extract_real_pair(Complex64::new(f64::INFINITY, 0.0), Complex64::new(0.0, 1.0)).is_none()
    );
    assert!(extract_real_pair(Complex64::new(f64::NAN, 1.0), ONE).is_none());
    let perturbed = mat_mul_2x2(&mat_mul_2x2(&rz, &ry), &Gate::Rz(1e-11).matrix_2x2());
    assert!(factor_diag_real(&perturbed).is_none());
    assert!(factor_real_diag(&perturbed).is_none());
}

#[test]
fn lowering_diagonal_batch_stays_inside_tiles_and_matches_host() {
    use crate::gates::{DiagEntry, DiagonalBatchData};

    let n = 5;
    let mut insts = Vec::new();
    let g = |gate: Gate, targets: &[usize]| Instruction::Gate {
        gate,
        targets: targets.iter().copied().collect(),
    };
    for q in 0..n {
        insts.push(g(Gate::H, &[q]));
        insts.push(g(Gate::Ry(0.25 * (q + 1) as f64), &[q]));
    }
    let diag = Gate::DiagonalBatch(Box::new(DiagonalBatchData::new(vec![
        DiagEntry::Phase1q {
            qubit: 0,
            d0: Complex64::from_polar(1.0, 0.2),
            d1: Complex64::from_polar(1.0, -0.7),
        },
        DiagEntry::Phase2q {
            q0: 1,
            q1: 4,
            phase: Complex64::from_polar(1.0, 1.3),
        },
        DiagEntry::Parity2q {
            q0: 2,
            q1: 3,
            same: Complex64::from_polar(1.0, -0.4),
            diff: Complex64::from_polar(1.0, 0.4),
        },
    ])));
    insts.push(g(diag, &[0, 1, 2, 3, 4]));

    let mut ops = Vec::new();
    for inst in &insts {
        if let Instruction::Gate { gate, targets } = inst {
            lower(&mut ops, gate, targets);
        }
    }
    assert!(
        ops.iter().all(|op| !matches!(op, TileOp::Gate { .. })),
        "DiagonalBatch should lower to tileable diagonal ops"
    );

    let mut host = StatevectorBackend::new(42);
    host.init(n, 0).unwrap();
    for inst in &insts {
        host.apply(inst).unwrap();
    }
    let mut got = vec![Complex64::new(0.0, 0.0); 1 << n];
    got[0] = Complex64::new(1.0, 0.0);
    for op in &ops {
        apply_op(&mut got, op);
    }
    assert_close(&got, &host.export_statevector().unwrap());
}

#[test]
fn plan_with_ozaki_prefers_noncontiguous_dense_cluster_over_cheap_ops() {
    use crate::gates::{kron_2x2, mat_mul_4x4};

    let n = 12;
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let u_ab = kron_2x2(&random_1q(&mut rng), &random_1q(&mut rng));
    let u_cd = kron_2x2(&random_1q(&mut rng), &random_1q(&mut rng));
    let dense = mat_mul_4x4(&u_ab, &mat_mul_4x4(&Gate::Cx.matrix_4x4(), &u_cd));

    let mut ops = Vec::new();
    for _ in 0..6 {
        ops.push(TileOp::Cx {
            control: 0,
            target: 2,
        });
        ops.push(TileOp::Cx {
            control: 4,
            target: 6,
        });
        ops.push(TileOp::Swap { a: 2, b: 8 });
    }
    for &(hi, lo) in &[(1, 3), (3, 5), (5, 7), (7, 9), (1, 9)] {
        ops.push(TileOp::Dense2q { hi, lo, m: &dense });
    }

    let mut schedule = Plan::default();
    let geom = Geometry {
        anchor: 0b111,
        budget: 4,
        max_ops: 64,
        max_coefs: 1024,
    };
    plan_with_ozaki(&ops, n, &geom, true, &mut schedule);
    check_plan(&ops, n, &geom, &schedule);
    assert!(
        schedule
            .steps
            .iter()
            .any(|s| matches!(s, Step::Ozaki5q { qubits, .. } if *qubits == [1, 3, 5, 7, 9])),
        "expected work-weighted planner to emit Ozaki5q on non-contiguous cluster [1, 3, 5, 7, 9]"
    );

    let mut expected = random_state(n, &mut rng);
    let mut actual = expected.clone();
    for op in &ops {
        apply_op(&mut expected, op);
    }
    run_plan(&mut actual, &ops, &schedule);
    assert_close(&actual, &expected);
}

#[test]
fn grow_weighted_rejects_work_decreasing_addition_at_max_ops_cap() {
    use crate::gates::{kron_2x2, mat_mul_4x4};

    let n = 8;
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let u_ab = kron_2x2(&random_1q(&mut rng), &random_1q(&mut rng));
    let u_cd = kron_2x2(&random_1q(&mut rng), &random_1q(&mut rng));
    let dense = mat_mul_4x4(&u_ab, &mat_mul_4x4(&Gate::Cx.matrix_4x4(), &u_cd));

    // Zero-weight X (Anti1) ops on qubit 4 precede 4 Dense2q ops on (0, 1) and (2, 3)
    // (work = 60). With budget = 5 and max_ops = 5, after picking qubits 0..4 (room = 1),
    // qubit 4 enters `front` and adding it pulls in the 4 early Anti1 ops and evicts 3
    // Dense2q ops (work 60 -> 15, count 4 -> 5).
    let mut ops = Vec::new();
    for _ in 0..4 {
        ops.push(TileOp::Anti1 {
            q: 4,
            d: [ONE, ONE],
        });
    }
    for &(hi, lo) in &[(0, 1), (2, 3), (0, 2), (1, 3)] {
        ops.push(TileOp::Dense2q { hi, lo, m: &dense });
    }

    let shapes: Vec<Shape> = ops
        .iter()
        .map(|op| {
            let (touched, moved) = op.masks();
            Shape {
                touched,
                moved,
                coefs: op.coefs().map_or(u32::MAX, |c| c as u32),
            }
        })
        .collect();
    let weights: Vec<usize> = ops.iter().map(op_ozaki_work).collect();
    let geom = Geometry {
        anchor: 0,
        budget: 5,
        max_ops: 5,
        max_coefs: usize::MAX,
    };
    let mut planner = Planner {
        shapes: &shapes,
        geometry: &geom,
        all: (1 << n) - 1,
        skip_limit: 4 * n,
        rem: (0..ops.len() as u32).collect(),
        taken: Vec::new(),
        front: Vec::new(),
    };
    let mask = planner.grow_weighted(&weights);
    let mut taken = Vec::new();
    planner.scan(mask, &mut taken, false);
    let work: usize = taken.iter().map(|&i| weights[i as usize]).sum();
    assert_eq!(work, 60, "grow_weighted must not drop work below 60");
    assert_eq!(mask, 0b1111, "cluster should stay on qubits 0..4");
}

#[test]
fn ozaki_6q_composition_and_planner_match_direct_apply() {
    use crate::gates::{kron_2x2, mat_mul_4x4};

    let n = 8;
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let u_ab = kron_2x2(&random_1q(&mut rng), &random_1q(&mut rng));
    let u_cd = kron_2x2(&random_1q(&mut rng), &random_1q(&mut rng));
    let dense = mat_mul_4x4(&u_ab, &mat_mul_4x4(&Gate::Cx.matrix_4x4(), &u_cd));

    let qubits = [0usize, 1, 2, 3, 4, 5];
    let ops = vec![
        TileOp::Dense2q {
            hi: 0,
            lo: 1,
            m: &dense,
        },
        TileOp::Dense2q {
            hi: 2,
            lo: 3,
            m: &dense,
        },
        TileOp::Dense2q {
            hi: 4,
            lo: 5,
            m: &dense,
        },
        TileOp::Dense2q {
            hi: 1,
            lo: 2,
            m: &dense,
        },
        TileOp::Dense2q {
            hi: 3,
            lo: 4,
            m: &dense,
        },
        TileOp::Dense2q {
            hi: 0,
            lo: 5,
            m: &dense,
        },
        TileOp::Dense2q {
            hi: 1,
            lo: 4,
            m: &dense,
        },
        TileOp::Dense2q {
            hi: 2,
            lo: 5,
            m: &dense,
        },
    ];

    // Check compose_6q_unitary against direct apply_op on a 6-qubit state.
    let u64 = k::compose_6q_unitary(qubits, ops.iter());
    let state6 = random_state(6, &mut rng);
    let mut direct = state6.clone();
    for op in &ops {
        apply_op(&mut direct, op);
    }
    let mut via_u = vec![Complex64::new(0.0, 0.0); 64];
    for r in 0..64 {
        let mut acc = Complex64::new(0.0, 0.0);
        for c in 0..64 {
            acc += u64[r * 64 + c] * state6[c];
        }
        via_u[r] = acc;
    }
    assert_close(&via_u, &direct);

    // Check planner emits Step::Ozaki6q and executes identically to direct ops.
    let geom = Geometry {
        anchor: 0b11,
        budget: 4,
        max_ops: 64,
        max_coefs: 256,
    };
    let mut schedule = Plan::default();
    plan_with_ozaki(&ops, n, &geom, true, &mut schedule);
    check_plan(&ops, n, &geom, &schedule);
    assert!(
        schedule
            .steps
            .iter()
            .any(|s| matches!(s, Step::Ozaki6q { qubits: q, .. } if *q == qubits)),
        "expected dense 6-qubit cluster to emit Step::Ozaki6q"
    );
    let mut expected = random_state(n, &mut rng);
    let mut actual = expected.clone();
    for op in &ops {
        apply_op(&mut expected, op);
    }
    run_plan(&mut actual, &ops, &schedule);
    assert_close(&actual, &expected);
}

#[test]
fn batched_admission_and_single_tile_mask_bound_wide_pauli_rot() {
    use crate::gates::{MultiPauliRotData, PauliRotData};
    use crate::pauli::PauliAxis;

    let geom = &k::MIXED_TILE_GEOMETRY;
    let width = geom.tile_qubits();
    assert_eq!(width, 11);

    // 10-qubit and 11-qubit PauliRot outside {0, 1} must never produce a >11-bit mask.
    let mask_10_hi = ((1u64 << 10) - 1) << 2;
    let tile_10 = batched_single_tile_mask(mask_10_hi, geom).expect("10q fits in 11q tile");
    assert_eq!(tile_10.count_ones(), width);
    assert_eq!(tile_10 & mask_10_hi, mask_10_hi);

    let mask_11_hi = ((1u64 << 11) - 1) << 2;
    let tile_11 = batched_single_tile_mask(mask_11_hi, geom).expect("11q fits in 11q tile");
    assert_eq!(tile_11, mask_11_hi);
    assert_eq!(tile_11.count_ones(), width);

    // Window containing a 10q or 11q PauliRot outside {0, 1} stays batch-admissible on n=14.
    for w in [10usize, 11] {
        let targets: Vec<usize> = (2..2 + w).collect();
        let axes = vec![PauliAxis::Y; w];
        let rot = Gate::PauliRot(Box::new(PauliRotData { theta: 0.7, axes }));
        let mut window = Window::default();
        window.push(&Gate::H, &[0], 14).unwrap();
        window.push(&rot, &targets, 14).unwrap();
        assert!(
            window.can_flush_batched(14),
            "{w}q PauliRot outside anchor should remain batch-admissible"
        );
    }

    // 12..=18-qubit PauliRot (general and Z-only, single and MultiPauliRot) must be rejected
    // from batched tile flushing so callers fall back cleanly to the unbatched launcher.
    for w in 12..=18usize {
        let n = w.max(14);
        let mask = (1u64 << w) - 1;
        assert!(
            batched_single_tile_mask(mask, geom).is_none(),
            "{w}q support must not yield a mixed tile mask"
        );

        let targets: Vec<usize> = (0..w).collect();
        for axis in [PauliAxis::Y, PauliAxis::Z] {
            let rot = Gate::PauliRot(Box::new(PauliRotData {
                theta: 0.45,
                axes: vec![axis; w],
            }));
            let mut window = Window::default();
            window.push(&Gate::H, &[0], n).unwrap();
            window.push(&rot, &targets, n).unwrap();
            assert!(
                !window.can_flush_batched(n),
                "{w}q {axis:?} PauliRot on n={n} must fall back out of flush_batched"
            );
        }

        let multi = Gate::MultiPauliRot(Box::new(MultiPauliRotData {
            rotations: vec![(mask as usize, mask as usize, 0.3)],
        }));
        let mut window = Window::default();
        window.push(&Gate::H, &[0], n).unwrap();
        window.push(&multi, &targets, n).unwrap();
        assert!(
            !window.can_flush_batched(n),
            "{w}q MultiPauliRot on n={n} must fall back out of flush_batched"
        );
    }
}

#[test]
fn planner_splits_wide_pauli_rot_as_single_steps_for_12_to_18_qubits() {
    for n in 12..=18usize {
        let wide_mask = (1u64 << n) - 1;
        let ops = vec![
            TileOp::Mat1 {
                q: 0,
                m: Gate::H.matrix_2x2(),
            },
            TileOp::Mat1 {
                q: 1,
                m: Gate::H.matrix_2x2(),
            },
            TileOp::Cx {
                control: 0,
                target: 2,
            },
            TileOp::PauliRot {
                xmask: wide_mask,
                zmask: wide_mask,
                theta: 0.65,
            },
            TileOp::PauliRot {
                xmask: 0,
                zmask: wide_mask,
                theta: -0.4,
            },
            TileOp::Mat1 {
                q: n - 1,
                m: Gate::Ry(0.3).matrix_2x2(),
            },
            TileOp::Cx {
                control: 1,
                target: n - 1,
            },
        ];

        for use_ozaki in [false, true] {
            let mut schedule = Plan::default();
            plan_with_ozaki(&ops, n, &k::MIXED_TILE_GEOMETRY, use_ozaki, &mut schedule);
            check_plan(&ops, n, &k::MIXED_TILE_GEOMETRY, &schedule);

            // Both n-qubit PauliRot ops (indices 3 and 4) must be emitted as Step::Single.
            assert!(
                schedule.steps.contains(&Step::Single(3)),
                "n={n} use_ozaki={use_ozaki}: wide XY PauliRot must be Step::Single"
            );
            assert!(
                schedule.steps.contains(&Step::Single(4)),
                "n={n} use_ozaki={use_ozaki}: wide Z PauliRot must be Step::Single"
            );
        }

        // Verify semantic equivalence on n <= 14 (statevector size <= 16384).
        if n <= 14 {
            let mut rng = ChaCha8Rng::seed_from_u64(100 + n as u64);
            let mut expected = random_state(n, &mut rng);
            let mut actual = expected.clone();
            for op in &ops {
                apply_op(&mut expected, op);
            }
            let mut schedule = Plan::default();
            plan_with_ozaki(&ops, n, &k::MIXED_TILE_GEOMETRY, false, &mut schedule);
            run_plan(&mut actual, &ops, &schedule);
            assert_close(&actual, &expected);
        }
    }
}
