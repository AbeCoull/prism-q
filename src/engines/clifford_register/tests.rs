use super::*;
use crate::test_support::{assert_close, gate_only_statevector_probabilities};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::f64::consts::FRAC_1_SQRT_2;

const CLIFFORDS_1Q: [Gate; 8] = [
    Gate::H,
    Gate::S,
    Gate::Sdg,
    Gate::SX,
    Gate::SXdg,
    Gate::X,
    Gate::Y,
    Gate::Z,
];

fn random_clifford_t(n: usize, gates: usize, t_count: usize, seed: u64) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut c = Circuit::new(n, n);
    let mut t_left = t_count;
    for g in 0..gates {
        let slots_left = gates - g;
        if t_left > 0 && rng.random_range(0..slots_left) < t_left {
            let gate = if rng.random_bool(0.5) {
                Gate::T
            } else {
                Gate::Tdg
            };
            c.add_gate(gate, &[rng.random_range(0..n)]);
            t_left -= 1;
        } else if n > 1 && rng.random_bool(0.4) {
            let a = rng.random_range(0..n);
            let b = (a + rng.random_range(1..n)) % n;
            let gate = [Gate::Cx, Gate::Cz, Gate::Swap][rng.random_range(0..3)].clone();
            c.add_gate(gate, &[a, b]);
        } else {
            let gate = CLIFFORDS_1Q[rng.random_range(0..CLIFFORDS_1Q.len())].clone();
            c.add_gate(gate, &[rng.random_range(0..n)]);
        }
    }
    c
}

#[test]
fn register_distribution_matches_the_statevector() {
    for seed in 0..60u64 {
        let n = 1 + (seed as usize % 6);
        let t_count = (seed as usize / 6) % 7;
        let mut circuit = random_clifford_t(n, 12 + 4 * n, t_count, seed);
        let want = gate_only_statevector_probabilities(&circuit);
        for q in 0..n {
            circuit.add_measure(q, q);
        }
        let sampler = TerminalSampler::compile_every_qubit(&circuit, MAX_REGISTER_QUBITS)
            .unwrap()
            .expect("the register fits");
        let label = format!("seed {seed}, n {n}, t {t_count}");
        assert_close(&label, &sampler.distribution(), &want, 1e-10);
    }
}

#[test]
fn register_gates_match_their_basis_action() {
    let width = 5;
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let start: Vec<Complex64> = (0..1usize << width)
        .map(|_| Complex64::new(rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5))
        .collect();
    let mut gates = Vec::new();
    for m in 0..width {
        gates.push(RegisterGate::H(m));
        gates.push(RegisterGate::Sdg(m));
        let others = ((1usize << width) - 1) & !(1 << m);
        let mut fans: Vec<usize> = (0..width).filter(|&c| c != m).map(|c| 1 << c).collect();
        fans.push(others);
        fans.extend((0..3).map(|_| others & rng.random_range(1..1usize << width)));
        for controls in fans.into_iter().filter(|&c| c != 0) {
            gates.push(RegisterGate::CxFan {
                controls,
                target: m,
            });
        }
    }
    for gate in &gates {
        let mut want = start.clone();
        match *gate {
            RegisterGate::H(m) => {
                for b in (0..want.len()).filter(|b| (b >> m) & 1 == 0) {
                    let (a0, a1) = (start[b], start[b | 1 << m]);
                    want[b] = (a0 + a1) * FRAC_1_SQRT_2;
                    want[b | 1 << m] = (a0 - a1) * FRAC_1_SQRT_2;
                }
            }
            RegisterGate::Sdg(m) => {
                for b in (0..want.len()).filter(|b| (b >> m) & 1 == 1) {
                    want[b] = start[b] * Complex64::new(0.0, -1.0);
                }
            }
            RegisterGate::CxFan { controls, target } => {
                for b in (0..want.len()).filter(|b| (b & controls).count_ones() % 2 == 1) {
                    want[b] = start[b ^ 1 << target];
                }
            }
        }
        let mut got = start.clone();
        apply_to_amps(&mut got, gate);
        assert_eq!(got, want);
    }
}

#[test]
fn every_qubit_distribution_ignores_the_circuit_measurements() {
    let n = 5;
    let mut circuit = random_clifford_t(n, 40, 8, 42);
    let want = gate_only_statevector_probabilities(&circuit);
    circuit.add_measure(3, 0);
    let sampler = TerminalSampler::compile_every_qubit(&circuit, MAX_REGISTER_QUBITS)
        .unwrap()
        .unwrap();
    assert!(sampler.register_width() <= n);
    assert_close("every qubit", &sampler.distribution(), &want, 1e-10);
}

#[test]
fn register_declines_past_its_width() {
    let mut circuit = Circuit::new(4, 4);
    for q in 0..4 {
        circuit.add_gate(Gate::H, &[q]);
        circuit.add_gate(Gate::T, &[q]);
        circuit.add_measure(q, q);
    }
    assert!(
        TerminalSampler::compile_every_qubit(&circuit, 3)
            .unwrap()
            .is_none()
    );
    assert!(
        TerminalSampler::compile_every_qubit(&circuit, 4)
            .unwrap()
            .is_some()
    );
}

#[test]
fn register_width_dry_run_agrees_with_compile() {
    for seed in 0..60u64 {
        let n = 2 + (seed as usize % 6);
        let t_count = 1 + (seed as usize / 6) % 8;
        let mut circuit = random_clifford_t(n, 12 + 4 * n, t_count, seed);
        for q in 0..n {
            circuit.add_measure(q, q);
        }
        for max_width in 0..=n {
            assert_eq!(
                register_price(&circuit, max_width)
                    .unwrap()
                    .map(|(width, _)| width),
                TerminalSampler::compile_every_qubit(&circuit, max_width)
                    .unwrap()
                    .map(|sampler| sampler.register_width()),
                "seed {seed}, n {n}, t {t_count}, max width {max_width}"
            );
        }
    }
}

#[test]
fn auto_shots_take_the_register_from_16_qubits() {
    let ladder = |n: usize, t_count: usize| {
        let mut c = Circuit::new(n, n);
        for q in 0..n {
            c.add_gate(Gate::H, &[q]);
        }
        for q in 0..n - 1 {
            c.add_gate(Gate::Cx, &[q, q + 1]);
        }
        for q in 0..t_count {
            c.add_gate(Gate::T, &[q % n]);
            c.add_gate(Gate::H, &[q % n]);
        }
        for q in 0..n {
            c.add_measure(q, q);
        }
        c
    };
    let route = |c: &Circuit| {
        crate::simulate(c)
            .seed(1)
            .shots(16)
            .unwrap()
            .metadata
            .backend
    };
    use crate::sim::ResolvedBackend;
    assert_eq!(route(&ladder(16, 10)), ResolvedBackend::StabilizerRank);
    assert_eq!(route(&ladder(12, 4)), ResolvedBackend::Statevector);
    // The split holds the 16 anchors in parts far narrower than the circuit.
    assert_eq!(route(&ladder(16, 16)), ResolvedBackend::StabilizerRank);
}

#[test]
fn cut_keeps_strictly_larger_amplitudes_before_ties_in_index_order() {
    let mut state = CliffordRegister::new(2);
    state.width = 2;
    state.amps = [0.5, 0.5, 0.5, 0.6]
        .iter()
        .map(|&a| Complex64::new(a, 0.0))
        .collect();
    let mut prune = Pruning::new(2);
    state.cut(&mut prune);
    let kept: Vec<f64> = state.amps.iter().map(|a| a.re).collect();
    assert_eq!(kept, [0.5, 0.0, 0.0, 0.6]);
    assert_eq!(prune.pruned, 2);
    assert!((prune.discarded - 0.5f64.sqrt()).abs() < 1e-15);

    let mut sparse = CliffordRegister::new(2);
    sparse.width = 2;
    sparse.amps = vec![
        Complex64::new(0.6, 0.0),
        Complex64::new(0.0, 0.8),
        Complex64::new(0.0, 0.0),
        Complex64::new(0.0, 0.0),
    ];
    let before = sparse.amps.clone();
    let mut prune = Pruning::new(2);
    sparse.cut(&mut prune);
    assert_eq!(sparse.amps, before);
    assert_eq!((prune.pruned, prune.discarded), (0, 0.0));
}

#[test]
fn table_fold_matches_the_bit_gather_exactly() {
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let swapped = |width: usize, a: usize, b: usize| {
        let mut p: Vec<usize> = (0..width).collect();
        p.swap(a, b);
        p
    };
    let shapes: Vec<(usize, Vec<usize>)> = vec![
        (0, vec![]),
        (5, (0..5).collect()),
        (8, (0..8).collect()),
        (12, (0..12).collect()),
        (5, vec![0, 1, 2, 4, 3]),
        (12, swapped(12, 9, 11)),
        (12, swapped(12, 0, 7)),
        (12, vec![11, 3, 0, 8, 5, 1, 10, 2, 7, 4, 9, 6]),
        (12, vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11]),
        (12, vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11]),
        (12, vec![1, 0, 2, 3, 5, 6, 7, 8, 9, 10, 11]),
        (12, vec![9, 2, 5]),
        (6, vec![2, 0, 5]),
    ];
    for (width, pivots) in shapes {
        let amps: Vec<Complex64> = (0..1usize << width)
            .map(|b| {
                if b % 7 == 3 {
                    Complex64::new(0.0, 0.0)
                } else {
                    let scale = 10f64.powi(rng.random_range(-6..1));
                    Complex64::new(rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5) * scale
                }
            })
            .collect();
        let mut want = vec![0.0f64; 1 << pivots.len()];
        for (b, amp) in amps.iter().enumerate() {
            let index = pivots
                .iter()
                .enumerate()
                .fold(0, |acc, (i, &c)| acc | (((b >> c) & 1) << i));
            want[index] += amp.norm_sqr();
        }
        let got = fold_table(&amps, &pivots, width);
        assert!(
            got.iter()
                .map(|p| p.to_bits())
                .eq(want.iter().map(|p| p.to_bits())),
            "width {width}, pivots {pivots:?}"
        );
    }
}

fn register_pair(circuit: &Circuit, budget: usize) -> (Vec<Complex64>, Vec<Complex64>, Pruning) {
    let exact = build_register(circuit, MAX_REGISTER_QUBITS, true, None, &mut Vec::new())
        .unwrap()
        .unwrap();
    let mut prune = Pruning::new(budget);
    let pruned = build_register(
        circuit,
        MAX_REGISTER_QUBITS,
        true,
        Some(&mut prune),
        &mut Vec::new(),
    )
    .unwrap()
    .unwrap();
    (exact.amps, pruned.amps, prune)
}

#[test]
fn one_cut_drops_exactly_the_reported_norm() {
    let mut circuit = Circuit::new(3, 0);
    for q in 0..3 {
        circuit.add_gate(Gate::H, &[q]);
        circuit.add_gate(Gate::T, &[q]);
        circuit.add_gate(Gate::H, &[q]);
    }
    let (phi, psi, prune) = register_pair(&circuit, 4);
    assert_eq!(prune.pruned, 4);
    let dropped: f64 = phi.iter().zip(&psi).map(|(a, b)| (a - b).norm_sqr()).sum();
    let kept: f64 = psi.iter().map(|a| a.norm_sqr()).sum();
    let d2 = prune.discarded * prune.discarded;
    assert!((dropped - d2).abs() < 1e-14, "{dropped} vs {d2}");
    assert!((1.0 - kept - d2).abs() < 1e-14, "{kept} vs {d2}");
}

#[test]
fn pruned_register_stays_within_the_summed_cut_norms() {
    let mut multi_cut_runs = 0;
    for seed in 0..12u64 {
        let circuit = random_clifford_t(6, 60, 14, seed);
        for budget in [4, 12, 24] {
            let (phi, psi, prune) = register_pair(&circuit, budget);
            assert!(psi.iter().filter(|a| a.norm_sqr() != 0.0).count() <= budget);
            let distance = phi
                .iter()
                .zip(&psi)
                .map(|(a, b)| (a - b).norm_sqr())
                .sum::<f64>()
                .sqrt();
            let n2: f64 = psi.iter().map(|a| a.norm_sqr()).sum();
            let overlap: Complex64 = phi.iter().zip(&psi).map(|(a, b)| a.conj() * b).sum();
            let fidelity = overlap.norm_sqr() / n2;
            let floor = crate::StabRankResult {
                probabilities: Vec::new(),
                num_terms: 0,
                t_count: 0,
                pruned_count: prune.pruned,
                discarded_weight: prune.discarded,
                kept_norm_sqr: n2,
            }
            .fidelity_bound();
            let label = format!("seed {seed}, budget {budget}");
            assert!(distance <= prune.discarded + 1e-12, "{label}: {distance}");
            assert!(1.0 - n2 <= prune.discarded.powi(2) + 1e-12, "{label}");
            assert!(fidelity >= floor - 1e-12, "{label}: {fidelity} < {floor}");
            if prune.pruned == 0 {
                assert_eq!(prune.discarded, 0.0, "{label}");
                assert_eq!(psi, phi, "{label}");
            } else if distance < prune.discarded - 1e-9 {
                multi_cut_runs += 1;
            }
        }
    }
    assert!(multi_cut_runs > 0);
}

fn reference_apply_rotation(amps: &mut [Complex64], p: RegisterPauli, theta: f64) {
    let quarter = (u32::from(p.phase4) + (p.x & p.z).count_ones()) & 3;
    let (sin, cos) = theta.sin_cos();
    let coeff = Complex64::new(0.0, -sin) * Complex64::i().powu(quarter);
    let sign = |b: usize| {
        if (b as u64 & p.z).count_ones() & 1 == 1 {
            -coeff
        } else {
            coeff
        }
    };
    if p.x == 0 {
        for (b, amp) in amps.iter_mut().enumerate() {
            *amp *= cos + sign(b);
        }
        return;
    }
    let x = p.x as usize;
    let low = x & x.wrapping_neg();
    for b in 0..amps.len() {
        if b & low != 0 {
            continue;
        }
        let b2 = b ^ x;
        let (a, a2) = (amps[b], amps[b2]);
        amps[b] = a * cos + sign(b2) * a2;
        amps[b2] = a2 * cos + sign(b) * a;
    }
}

fn reference_apply_gate(amps: &[Complex64], gate: &RegisterGate) -> Vec<Complex64> {
    let mut want = amps.to_vec();
    match *gate {
        RegisterGate::H(m) => {
            for b in (0..want.len()).filter(|b| (b >> m) & 1 == 0) {
                let (a0, a1) = (amps[b], amps[b | (1 << m)]);
                want[b] = (a0 + a1) * FRAC_1_SQRT_2;
                want[b | (1 << m)] = (a0 - a1) * FRAC_1_SQRT_2;
            }
        }
        RegisterGate::Sdg(m) => {
            for b in (0..want.len()).filter(|b| (b >> m) & 1 == 1) {
                want[b] = Complex64::new(amps[b].im, -amps[b].re);
            }
        }
        RegisterGate::CxFan { controls, target } => {
            for b in (0..want.len()).filter(|b| (b & controls).count_ones() & 1 == 1) {
                want[b] = amps[b ^ (1 << target)];
            }
        }
    }
    want
}

fn assert_complex_close(label: &str, got: &[Complex64], want: &[Complex64], tol: f64) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (*g - *w).norm() <= tol,
            "{label}[{i}]: got {g:?}, want {w:?}, diff {}",
            (*g - *w).norm()
        );
    }
}

#[test]
fn simd_and_parallel_apply_rotation_matches_reference() {
    let mut rng = ChaCha8Rng::seed_from_u64(1337);
    for width in [4usize, 6, 18] {
        let len = 1usize << width;
        let mask = (1u64 << width) - 1;
        let base: Vec<Complex64> = (0..len)
            .map(|_| Complex64::new(rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5))
            .collect();
        let high = 1u64 << (width - 1);
        let second_high = 1u64 << (width - 2);
        let cases = [
            // Diagonal Z-only: zero, high run, run=2, run=1.
            (0u64, 0u64, 0u8, 0.37),
            (0, high, 0, -0.41),
            (0, 0b10 | high, 2, 0.73),
            (0, 0b101 | high, 0, -0.29),
            // pivot == 0 (X on bit 0): even #Y (IMAG) and odd #Y (REAL).
            (1, 0b1010 & mask, 0, 0.53),
            (1, 0b1011 & mask, 2, -0.61),
            // pivot >= 1 with contiguous run >= 4: IMAG and REAL.
            (high, high ^ second_high, 0, 0.44),
            (high, high, 2, -0.82),
            // pivot >= 1 with X0 = false, run < 4: IMAG and REAL.
            (high | 0b10, second_high | 0b1, 0, 0.19),
            (high | 0b10, second_high | 0b11, 2, -0.33),
            // pivot >= 1 with X0 = true (bit 0 set): IMAG and REAL, with and without Z0.
            (high | second_high | 0b1, 0b10, 0, 0.67),
            (high | second_high | 0b1, 0b11, 2, -0.58),
            (high | second_high | 0b101, mask, 0, 0.91),
        ];
        for (idx, &(x, z, phase4, theta)) in cases.iter().enumerate() {
            let p = RegisterPauli {
                x: x & mask,
                z: z & mask,
                phase4,
            };
            let mut got = base.clone();
            let mut want = base.clone();
            apply_rotation(&mut got, p, theta);
            reference_apply_rotation(&mut want, p, theta);
            assert_complex_close(&format!("w={width} case={idx}"), &got, &want, 1e-12);
        }
    }
}

#[test]
fn simd_and_parallel_register_gates_match_reference() {
    let mut rng = ChaCha8Rng::seed_from_u64(2026);
    for width in [5usize, 18] {
        let len = 1usize << width;
        let base: Vec<Complex64> = (0..len)
            .map(|_| Complex64::new(rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5))
            .collect();
        let top = width - 1;
        let gates = [
            RegisterGate::H(0),
            RegisterGate::H(2),
            RegisterGate::H(top),
            RegisterGate::Sdg(0),
            RegisterGate::Sdg(2),
            RegisterGate::Sdg(top),
            RegisterGate::CxFan {
                controls: 1 << top,
                target: 0,
            },
            RegisterGate::CxFan {
                controls: (1 << 1) | (1 << top),
                target: 0,
            },
            RegisterGate::CxFan {
                controls: 1 << top,
                target: 2,
            },
            RegisterGate::CxFan {
                controls: 1 << 3,
                target: top,
            },
            RegisterGate::CxFan {
                controls: (1 << 1) | (1 << 3),
                target: top,
            },
            RegisterGate::CxFan {
                controls: 0b101,
                target: top,
            },
        ];
        for (idx, gate) in gates.iter().enumerate() {
            let mut got = base.clone();
            apply_to_amps(&mut got, gate);
            let want = reference_apply_gate(&base, gate);
            assert_complex_close(&format!("w={width} gate={idx}"), &got, &want, 1e-12);
        }
    }
}

#[test]
fn simd_and_parallel_fold_table_and_xor_permute_match_reference() {
    let mut rng = ChaCha8Rng::seed_from_u64(777);
    let width = 18usize;
    let amps: Vec<Complex64> = (0..1usize << width)
        .map(|_| Complex64::new(rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5))
        .collect();
    let mut swapped = (0..width).collect::<Vec<_>>();
    swapped.swap(10, 15);
    let mut scrambled = (0..width).collect::<Vec<_>>();
    scrambled.swap(0, 15);
    scrambled.swap(1, 9);
    scrambled.swap(2, 13);

    let shapes: Vec<Vec<usize>> = vec![
        (0..width).collect(),
        swapped,
        scrambled.clone(),
        (0..12).collect(),
        vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 12, 14],
        vec![15, 2, 9, 4, 11],
        vec![14, 1, 7],
    ];
    for pivots in shapes {
        let mut want = vec![0.0f64; 1 << pivots.len()];
        for (b, amp) in amps.iter().enumerate() {
            let idx = pivots
                .iter()
                .enumerate()
                .fold(0, |acc, (i, &c)| acc | (((b >> c) & 1) << i));
            want[idx] += amp.norm_sqr();
        }
        let got = fold_table(&amps, &pivots, width);
        assert_close(&format!("fold pivots={pivots:?}"), &got, &want, 1e-12);
    }

    let base_table: Vec<f64> = (0..1usize << width)
        .map(|i| i as f64 * 0.25 + 1.0)
        .collect();
    for mask in [
        0usize,
        1,
        1 << (width - 1),
        (1 << (width - 1)) | (1 << 4),
        (1 << (width - 1)) | (1 << 1),
        (1 << (width - 1)) | (1 << (width - 2)) | 0b101,
    ] {
        let mut got = base_table.clone();
        xor_permute_f64(&mut got, mask);
        let want: Vec<f64> = (0..base_table.len())
            .map(|t| base_table[t ^ mask])
            .collect();
        assert_eq!(got, want, "xor_permute_f64 mask={mask:#x}");
    }
}

#[test]
fn simd_and_parallel_part_state_and_dense_table_match_reference() {
    let mut rng = ChaCha8Rng::seed_from_u64(9001);
    for width in [5usize, 13, 18] {
        let anchors: Vec<[Complex64; 2]> = (0..width)
            .map(|_| {
                let theta: f64 = rng.random_range(-1.2..1.2);
                let (s, c) = theta.sin_cos();
                if rng.random_bool(0.5) {
                    [Complex64::new(c, 0.0), Complex64::new(0.0, -s)]
                } else {
                    [Complex64::new(c, 0.0), Complex64::new(s, 0.0)]
                }
            })
            .collect();
        let mask = (1u64 << width) - 1;
        let gauge = ProductGauge {
            register: CliffordRegister::new(width),
            anchors: anchors.clone(),
            excess: vec![
                (
                    RegisterPauli {
                        x: mask & 0b1010_0101_0001_0011,
                        z: mask & 0b0110_1001_1010_0101,
                        phase4: 0,
                    },
                    0.31,
                ),
                (
                    RegisterPauli {
                        x: 1u64 << (width - 1),
                        z: mask & 0b11,
                        phase4: 2,
                    },
                    -0.47,
                ),
            ],
        };
        let got = gauge.part_state(mask, &[0, 1]);

        let mut want = vec![Complex64::new(1.0, 0.0)];
        for &[a0, a1] in &anchors {
            let len = want.len();
            want.extend_from_within(..);
            for (i, amp) in want.iter_mut().enumerate() {
                *amp *= if i < len { a0 } else { a1 };
            }
        }
        for &(p, theta) in &gauge.excess {
            reference_apply_rotation(&mut want, p, theta);
        }
        assert_complex_close(&format!("part_state w={width}"), &got, &want, 1e-12);
    }

    // 16-qubit dense_table via SplitSampler::compile_general with non-pi/4 angles
    // (forces dense_table rather than WalshReadout on a width-16 parallel register).
    let mut circuit = Circuit::new(16, 16);
    for q in 0..16 {
        circuit.add_gate(Gate::H, &[q]);
        circuit.add_gate(Gate::Rz(0.23 + 0.03 * q as f64), &[q]);
    }
    for q in 0..15 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    circuit.add_gate(Gate::Rz(0.41), &[15]);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::H, &[15]);
    circuit.measure_all();

    let sampler = SplitSampler::compile_general(&circuit)
        .unwrap()
        .expect("16-qubit angle-general circuit fits SplitSampler");
    let got = sampler.distribution();
    let want = gate_only_statevector_probabilities(&circuit);
    assert_close("dense_table 16q parallel", &got, &want, 1e-11);
}
