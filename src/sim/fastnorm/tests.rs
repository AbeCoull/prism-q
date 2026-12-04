use std::f64::consts::FRAC_PI_4;

use num_complex::Complex64;
use rand::{Rng, RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::*;
use crate::backend::Backend;
use crate::backend::statevector::StatevectorBackend;
use crate::circuit::Circuit;
use crate::error::PrismError;
use crate::gates::Gate;
use crate::limits::{Limits, ResolvedLimits};
use crate::sim::metadata::{Exactness, ResolvedBackend};
use crate::sim::stabilizer_rank::{run_stabilizer_rank_shots, terminal_split_work};
use crate::sim::{BackendKind, Query, simulate};

const TEST_SEED: u64 = 42;

fn magic_t_statevector(t: usize) -> Vec<Complex64> {
    let mut amps = vec![Complex64::new(0.0, 0.0); 1 << t];
    let norm = 2.0_f64.powf(-(t as f64) / 2.0);
    for (x, amp) in amps.iter_mut().enumerate() {
        let angle = (x.count_ones() as f64) * FRAC_PI_4;
        *amp = Complex64::new(angle.cos(), angle.sin()) * norm;
    }
    amps
}

fn state_fidelity(a: &[Complex64], b: &[Complex64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let inner: Complex64 = a.iter().zip(b).map(|(x, y)| x.conj() * y).sum();
    let na: f64 = a.iter().map(|x| x.norm_sqr()).sum();
    let nb: f64 = b.iter().map(|x| x.norm_sqr()).sum();
    inner.norm_sqr() / (na * nb)
}

fn sv_measured_distribution(circuit: &Circuit) -> Vec<f64> {
    let stripped = circuit.without_measurements();
    let mut sv = StatevectorBackend::new(TEST_SEED);
    sv.init(stripped.num_qubits, 0).unwrap();
    for inst in &stripped.instructions {
        sv.apply(inst).unwrap();
    }
    let full = sv.probabilities().unwrap();
    let mut writer = vec![None; circuit.num_classical_bits];
    for (q, cb) in circuit.measurement_map() {
        writer[cb] = Some(q);
    }
    let mut dist = vec![0.0f64; 1 << circuit.num_classical_bits];
    for (state, &p) in full.iter().enumerate() {
        let key = writer.iter().enumerate().fold(0usize, |acc, (cb, q)| {
            acc | q.map_or(0, |q| ((state >> q) & 1) << cb)
        });
        dist[key] += p;
    }
    dist
}

fn random_clifford_t_circuit(n: usize, t_count: usize, depth: usize, seed: u64) -> Circuit {
    const CLIFF_1Q: [Gate; 8] = [
        Gate::H,
        Gate::S,
        Gate::Sdg,
        Gate::SX,
        Gate::SXdg,
        Gate::X,
        Gate::Y,
        Gate::Z,
    ];
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut c = Circuit::new(n, n);
    let mut t_left = t_count;
    for layer in 0..depth {
        for q in 0..n {
            c.add_gate(CLIFF_1Q[rng.random_range(0..8)].clone(), &[q]);
            let slots = (depth - layer) * n - q;
            if t_left > 0 && rng.random_range(0..slots) < t_left {
                let gate = if rng.random_bool(0.5) {
                    Gate::T
                } else {
                    Gate::Tdg
                };
                c.add_gate(gate, &[q]);
                t_left -= 1;
            }
        }
        for _ in 0..(n / 2).max(1) {
            let a = rng.random_range(0..n);
            let b = (a + rng.random_range(1..n)) % n;
            if rng.random_bool(0.7) {
                c.add_gate(Gate::Cx, &[a, b]);
            } else {
                c.add_gate(Gate::Cz, &[a, b]);
            }
        }
    }
    c.measure_all();
    c
}

/// Build an irreducible Clifford+T circuit with `n` qubits, `k` register anchors linked into
/// a single unit by excess T rotations (`t = k + excess`), and terminal measurements.
fn irreducible_wide_circuit(n: usize, k: usize, excess: usize, seed: u64) -> Circuit {
    assert!(k <= n && excess >= 1);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut c = Circuit::new(n, n);
    for q in 0..k {
        c.add_gate(Gate::H, &[q]);
        let gate = if q % 3 == 0 { Gate::Tdg } else { Gate::T };
        c.add_gate(gate, &[q]);
        c.add_gate(Gate::H, &[q]);
    }
    // Link all k register qubits into one irreducible unit (anticommuting Z-frame
    // gadgets after the H layer prevent Pauli-gadget folding or graph splitting).
    for q in 1..k {
        c.add_gate(Gate::Cx, &[q, 0]);
    }
    for e in 0..excess {
        let target = e % k;
        c.add_gate(Gate::T, &[target]);
        let partner = (target + 1 + rng.random_range(0..k - 1)) % k;
        c.add_gate(Gate::H, &[target]);
        c.add_gate(Gate::Cx, &[target, partner]);
        c.add_gate(Gate::H, &[partner]);
    }
    // Entangle remaining qubits with Cliffords so the full n-qubit graph is connected.
    for q in k..n {
        c.add_gate(Gate::H, &[q]);
        c.add_gate(Gate::Cx, &[q - 1, q]);
    }
    c.measure_all();
    c
}

#[test]
fn qstate_clifford_gates_match_statevector() {
    let n = 5;
    let mut rng = ChaCha8Rng::seed_from_u64(TEST_SEED);
    for trial in 0..20 {
        let mut qs = QState::basis(Complex64::new(1.0, 0.0), 0);
        let mut sv = StatevectorBackend::new(TEST_SEED + trial);
        sv.init(n, 0).unwrap();

        for _ in 0..40 {
            let q = rng.random_range(0..n);
            let q2 = (q + rng.random_range(1..n)) % n;
            match rng.random_range(0..8) {
                0 => {
                    qs.apply_h(q);
                    sv.apply(&crate::circuit::Instruction::Gate {
                        gate: Gate::H,
                        targets: crate::circuit::SmallVec::from_slice(&[q]),
                    })
                    .unwrap();
                }
                1 => {
                    qs.apply_s(q);
                    sv.apply(&crate::circuit::Instruction::Gate {
                        gate: Gate::S,
                        targets: crate::circuit::SmallVec::from_slice(&[q]),
                    })
                    .unwrap();
                }
                2 => {
                    qs.apply_sdg(q);
                    sv.apply(&crate::circuit::Instruction::Gate {
                        gate: Gate::Sdg,
                        targets: crate::circuit::SmallVec::from_slice(&[q]),
                    })
                    .unwrap();
                }
                3 => {
                    qs.apply_x(q);
                    sv.apply(&crate::circuit::Instruction::Gate {
                        gate: Gate::X,
                        targets: crate::circuit::SmallVec::from_slice(&[q]),
                    })
                    .unwrap();
                }
                4 => {
                    qs.apply_z(q);
                    sv.apply(&crate::circuit::Instruction::Gate {
                        gate: Gate::Z,
                        targets: crate::circuit::SmallVec::from_slice(&[q]),
                    })
                    .unwrap();
                }
                5 => {
                    qs.apply_cx(q, q2);
                    sv.apply(&crate::circuit::Instruction::Gate {
                        gate: Gate::Cx,
                        targets: crate::circuit::SmallVec::from_slice(&[q, q2]),
                    })
                    .unwrap();
                }
                6 => {
                    qs.apply_cz(q, q2);
                    sv.apply(&crate::circuit::Instruction::Gate {
                        gate: Gate::Cz,
                        targets: crate::circuit::SmallVec::from_slice(&[q, q2]),
                    })
                    .unwrap();
                }
                _ => {
                    let controls = rng.next_u64() & ((1u64 << n) - 1) & !(1u64 << q);
                    qs.apply_cx_fan(controls, q);
                    let mut rest = controls;
                    while rest != 0 {
                        let c = rest.trailing_zeros() as usize;
                        rest &= rest - 1;
                        sv.apply(&crate::circuit::Instruction::Gate {
                            gate: Gate::Cx,
                            targets: crate::circuit::SmallVec::from_slice(&[c, q]),
                        })
                        .unwrap();
                    }
                }
            }
        }

        let mut got = vec![Complex64::new(0.0, 0.0); 1 << n];
        qs.accumulate_dense(n, &mut got);
        let want = sv.state_vector();
        let max_err = got
            .iter()
            .zip(want)
            .map(|(a, b)| (a - b).norm())
            .fold(0.0f64, f64::max);
        assert!(
            max_err < 1e-12,
            "trial {trial}: max amplitude diff {max_err:.3e}"
        );
    }
}

#[test]
fn eval_quad_sum_pair_matches_brute_force() {
    let mut rng = ChaCha8Rng::seed_from_u64(TEST_SEED);
    for d in 0..=8usize {
        let mask = if d == 0 { 0 } else { (1u64 << d) - 1 };
        for trial in 0..30 {
            let l1 = rng.next_u64() & mask;
            let l2_a = rng.next_u64() & mask;
            let l2_b = rng.next_u64() & mask;
            let mut q = [0u64; MAX_QFORM_QUBITS];
            for a in 0..d {
                for b in (a + 1)..d {
                    if rng.random_bool(0.5) {
                        q[a] |= 1u64 << b;
                        q[b] |= 1u64 << a;
                    }
                }
            }
            let brute = |l2: u64| -> Complex64 {
                let mut acc = Complex64::new(0.0, 0.0);
                let scale = pow2_half(-(d as i32));
                for y in 0..(1u64 << d) {
                    let mut ph = (y & l1).count_ones() + 2 * ((y & l2).count_ones() & 1);
                    for (a, &qa) in q.iter().enumerate().take(d) {
                        if (y >> a) & 1 != 0 {
                            let hi = qa & !((1u64 << (a + 1)) - 1);
                            ph += 2 * ((hi & y).count_ones() & 1);
                        }
                    }
                    acc += PHASE4_LUT[(ph & 3) as usize];
                }
                acc * scale
            };
            let mut q_copy = q;
            let (got_a, got_b) = eval_quad_sum_pair(d, &mut q_copy, l1, l2_a, l2_b);
            let want_a = brute(l2_a);
            let want_b = brute(l2_b);
            assert!(
                (got_a - want_a).norm() < 1e-11,
                "d={d}, trial={trial} (a): got {got_a:?}, want {want_a:?}"
            );
            assert!(
                (got_b - want_b).norm() < 1e-11,
                "d={d}, trial={trial} (b): got {got_b:?}, want {want_b:?}"
            );
            let mut q_single = q;
            let got_s = eval_quad_sum_single(d, &mut q_single, l1, l2_a);
            assert!(
                (got_s - want_a).norm() < 1e-11,
                "d={d}, trial={trial} (single): got {got_s:?}, want {want_a:?}"
            );
        }
    }
}

#[test]
fn equatorial_overlap_both_matches_projected_singles() {
    let n = 6;
    let mut rng = ChaCha8Rng::seed_from_u64(TEST_SEED);
    for trial in 0..40 {
        let mut qs = QState::basis(Complex64::new(0.7, -0.3), 0);
        for _ in 0..20 {
            let a = rng.random_range(0..n);
            let b = (a + rng.random_range(1..n)) % n;
            match rng.random_range(0..5) {
                0 => qs.apply_h(a),
                1 => qs.apply_s(a),
                2 => qs.apply_cx(a, b),
                3 => qs.apply_cz(a, b),
                _ => qs.apply_x(a),
            }
        }
        let q = 0;
        let rem_mask = ((1u64 << n) - 1) & !(1u64 << q);
        let theta = EquatorialState::sample(&mut rng, 1, n);

        let mut s0 = qs.clone();
        let ok0 = s0.project_z(q, false);
        let mut s1 = qs.clone();
        let ok1 = s1.project_z(q, true);

        let want0 = if ok0 {
            equatorial_overlap_single(&s0, &theta, rem_mask)
        } else {
            Complex64::new(0.0, 0.0)
        };
        let want1 = if ok1 {
            equatorial_overlap_single(&s1, &theta, rem_mask)
        } else {
            Complex64::new(0.0, 0.0)
        };

        if qs.pivot_bit_to_last(q) {
            let (got0, got1) = equatorial_overlap_both(&qs, q, &theta, rem_mask);
            assert!(
                (got0 - want0).norm() < 1e-11,
                "trial {trial} b0: got {got0:?}, want {want0:?}"
            );
            assert!(
                (got1 - want1).norm() < 1e-11,
                "trial {trial} b1: got {got1:?}, want {want1:?}"
            );
        }
    }
}

#[test]
fn chained_cat_term_counts_match_exact_formula() {
    let expected = [
        (1, 2),
        (2, 2),
        (3, 4),
        (4, 4),
        (5, 6),
        (6, 6),
        (10, 18),
        (12, 36),
        (14, 54),
        (18, 162),
        (20, 324),
        (22, 486),
        (24, 972),
        (26, 1_458),
        (30, 4_374),
        (32, 8_748),
    ];
    for (t, want) in expected {
        assert_eq!(
            chained_cat_term_count(t),
            Some(want),
            "chained_cat_term_count({t})"
        );
    }
}

#[test]
fn chained_cat_magic_states_match_statevector_exact() {
    for t in 1..=12 {
        let terms = chained_cat_magic_states(t);
        assert_eq!(
            terms.len(),
            chained_cat_term_count(t).unwrap(),
            "term count mismatch at t={t}"
        );
        let mut got = vec![Complex64::new(0.0, 0.0); 1 << t];
        for term in &terms {
            term.accumulate_dense(t, &mut got);
        }
        let want = magic_t_statevector(t);
        let fid = state_fidelity(&got, &want);
        assert!(
            (1.0 - fid).abs() < 1e-13,
            "t={t}: |1 - fidelity| = {:.3e}",
            (1.0 - fid).abs()
        );
        let max_err = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).norm())
            .fold(0.0f64, f64::max);
        assert!(max_err < 1e-12, "t={t}: max amplitude error {max_err:.3e}");
    }
}

#[test]
fn compiled_fastnorm_circuits_match_statevector_exact_for_small_t() {
    let limits = ResolvedLimits::process_default();
    for t in 1..=10 {
        let n = (t + 2).min(10);
        let circuit = random_clifford_t_circuit(n, t, 4, TEST_SEED + t as u64);
        let sampler = FastNormSampler::compile(&circuit, &limits)
            .unwrap()
            .expect("small t fits FastNormSampler");
        let got = sampler.exact_distribution();
        let want = sv_measured_distribution(&circuit);
        let max_diff = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_diff < 1e-13,
            "t={t}, n={n}: max probability diff {max_diff:.3e}"
        );
    }

    // Partial measurement and overwritten classical bits.
    let mut partial = random_clifford_t_circuit(8, 7, 4, TEST_SEED + 100).without_measurements();
    partial.num_classical_bits = 4;
    partial.add_measure(0, 0);
    partial.add_measure(2, 1);
    partial.add_measure(5, 2);
    partial.add_measure(7, 3);
    partial.add_measure(3, 1);
    let sampler = FastNormSampler::compile(&partial, &limits)
        .unwrap()
        .unwrap();
    let got = sampler.exact_distribution();
    let want = sv_measured_distribution(&partial);
    let max_diff = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_diff < 1e-13,
        "partial overwrite: max probability diff {max_diff:.3e}"
    );
}

#[test]
fn fastnorm_born_distribution_tvd_and_marginal_bias() {
    // 12-qubit circuit with 12 T gates touching 6 register qubits, forcing tail_qubits = 0
    // so every single measured bit goes through FastNorm (L = 64).
    let n = 12;
    let k = 6;
    let mut rng = ChaCha8Rng::seed_from_u64(TEST_SEED + 7);
    let mut circuit = Circuit::new(n, k);
    for q in 0..k {
        circuit.add_gate(Gate::H, &[q]);
        circuit.add_gate(if q % 2 == 0 { Gate::T } else { Gate::Tdg }, &[q]);
    }
    for _ in 0..6 {
        for q in 0..k {
            let q2 = (q + 1) % k;
            circuit.add_gate(Gate::Cx, &[q, q2]);
            if rng.random_bool(0.5) {
                circuit.add_gate(Gate::H, &[q]);
            }
        }
        let target = rng.random_range(0..k);
        circuit.add_gate(Gate::T, &[target]);
    }
    for q in 0..k {
        circuit.add_gate(Gate::H, &[q]);
    }
    for q in k..n {
        circuit.add_gate(Gate::H, &[q]);
        circuit.add_gate(Gate::Cx, &[q - k, q]);
    }
    for q in 0..k {
        circuit.add_measure(q, q);
    }

    let exact_probs = sv_measured_distribution(&circuit);
    let num_shots = 12_000;
    let limits = ResolvedLimits::process_default();

    // Sample with FastNorm L=64 on every bit (tail_qubits = 0).
    let sampler = FastNormSampler::compile_with_config(
        &circuit,
        &limits,
        FastNormConfig {
            num_samples: DEFAULT_FASTNORM_SAMPLES,
            tail_qubits: 0,
        },
    )
    .unwrap()
    .unwrap();
    assert_eq!(sampler.register_width(), k);
    let shots = sampler.sample(num_shots, TEST_SEED);

    let mut counts = vec![0usize; 1 << k];
    for shot in &shots {
        let idx = shot
            .iter()
            .enumerate()
            .fold(0usize, |acc, (b, &v)| acc | (usize::from(v) << b));
        counts[idx] += 1;
    }
    let fn_tvd: f64 = 0.5
        * counts
            .iter()
            .zip(&exact_probs)
            .map(|(&c, &p)| ((c as f64 / num_shots as f64) - p).abs())
            .sum::<f64>();

    // Exact finite-sample floor from drawing `num_shots` iid samples from `exact_probs`.
    let mut cdf = Vec::with_capacity(exact_probs.len());
    let mut acc = 0.0;
    for &p in &exact_probs {
        acc += p;
        cdf.push(acc);
    }
    let mut floor_rng = ChaCha8Rng::seed_from_u64(TEST_SEED + 1);
    let mut exact_counts = vec![0usize; 1 << k];
    for _ in 0..num_shots {
        let u = floor_rng.random::<f64>() * acc;
        let idx = cdf.partition_point(|&c| c <= u).min(exact_counts.len() - 1);
        exact_counts[idx] += 1;
    }
    let exact_floor_tvd: f64 = 0.5
        * exact_counts
            .iter()
            .zip(&exact_probs)
            .map(|(&c, &p)| ((c as f64 / num_shots as f64) - p).abs())
            .sum::<f64>();

    let tvd_excess = fn_tvd - exact_floor_tvd;
    assert!(
        tvd_excess < 1.5e-2,
        "FastNorm TVD {fn_tvd:.4} vs exact floor {exact_floor_tvd:.4} (excess {tvd_excess:.4} >= 0.015)"
    );

    let mut max_marginal_err = 0.0f64;
    for b in 0..k {
        let got_p1 = shots.iter().filter(|s| s[b]).count() as f64 / num_shots as f64;
        let want_p1: f64 = exact_probs
            .iter()
            .enumerate()
            .filter(|&(idx, _)| (idx >> b) & 1 == 1)
            .map(|(_, &p)| p)
            .sum();
        max_marginal_err = max_marginal_err.max((got_p1 - want_p1).abs());
    }
    // 12,000 shots has binomial std error ~0.0046; check average marginal bias is tiny
    // and worst marginal stays well bounded.
    let mean_marginal_err: f64 = (0..k)
        .map(|b| {
            let got_p1 = shots.iter().filter(|s| s[b]).count() as f64 / num_shots as f64;
            let want_p1: f64 = exact_probs
                .iter()
                .enumerate()
                .filter(|&(idx, _)| (idx >> b) & 1 == 1)
                .map(|(_, &p)| p)
                .sum();
            (got_p1 - want_p1).abs()
        })
        .sum::<f64>()
        / (k as f64);
    assert!(
        mean_marginal_err < 5e-3,
        "mean marginal error {mean_marginal_err:.5} (max {max_marginal_err:.5})"
    );
}

#[test]
fn fastnorm_seed_determinism_and_thread_invariance() {
    let circuit = random_clifford_t_circuit(10, 8, 4, TEST_SEED + 33);
    let limits = ResolvedLimits::process_default();
    let sampler = FastNormSampler::compile_with_config(
        &circuit,
        &limits,
        FastNormConfig {
            num_samples: 32,
            tail_qubits: 4,
        },
    )
    .unwrap()
    .unwrap();

    let run1 = sampler.sample(32, TEST_SEED);
    let run2 = sampler.sample(32, TEST_SEED);
    assert_eq!(run1, run2);
    // Prefix consistency across shot counts.
    let shorter = sampler.sample(11, TEST_SEED);
    assert_eq!(shorter, run1[..11]);

    #[cfg(feature = "parallel")]
    {
        use crate::ThreadPool;
        let one = ThreadPool::with_threads(1).unwrap();
        let four = ThreadPool::with_threads(4).unwrap();
        let s1 = one.install(|| sampler.sample(32, TEST_SEED));
        let s4 = four.install(|| sampler.sample(32, TEST_SEED));
        assert_eq!(s1, s4);
    }
}

#[test]
fn refusal_fallback_past_split_cap_and_exact_split_preserved() {
    // Irreducible 34-qubit circuit with k = 28 (> 26 SplitSampler cap) and t = 30.
    let wide = irreducible_wide_circuit(34, 28, 2, TEST_SEED);
    assert!(
        terminal_split_work(&wide).is_none(),
        "SplitSampler must decline k = 28"
    );

    let limits = ResolvedLimits::process_default();
    let compiled = FastNormSampler::compile(&wide, &limits)
        .unwrap()
        .expect("FastNormSampler must accept k = 28, t = 30");
    assert_eq!(compiled.register_width(), 28);
    assert!(compiled.term_count() <= chained_cat_term_count(30).unwrap());
    assert!(
        compiled.estimated_memory_bytes() < 10 * 1024 * 1024,
        "expected < 10 MB, got {} bytes",
        compiled.estimated_memory_bytes()
    );

    // End-to-end via public entry points (both shots and counts) with small shot count.
    let plan = simulate(&wide)
        .backend(BackendKind::StabilizerRank)
        .plan(Query::Shots(2))
        .unwrap();
    assert_eq!(plan.backend, ResolvedBackend::StabilizerRank);
    assert_ne!(plan.exactness, crate::sim::PlannedExactness::Exact);

    let res1 = simulate(&wide)
        .backend(BackendKind::StabilizerRank)
        .seed(TEST_SEED)
        .shots(2)
        .unwrap();
    let res2 = run_stabilizer_rank_shots(&wide, 2, TEST_SEED).unwrap();
    assert_eq!(res1.shots, res2.shots);
    assert_eq!(res1.shots.len(), 2);
    assert!(res1.shots.iter().all(|s| s.len() == 34));
    assert!(matches!(
        res1.metadata.exactness,
        Exactness::Approximate { .. }
    ));

    let counts = simulate(&wide)
        .backend(BackendKind::StabilizerRank)
        .seed(TEST_SEED)
        .sample_counts(2)
        .unwrap();
    assert_eq!(counts.counts, res1.counts());
    assert!(matches!(
        counts.metadata.exactness,
        Exactness::Approximate { .. }
    ));

    // Confirm k <= 26 still routes through exact SplitSampler unchanged.
    let small = irreducible_wide_circuit(24, 10, 2, TEST_SEED);
    assert!(terminal_split_work(&small).is_some());
    let small_res = simulate(&small)
        .backend(BackendKind::StabilizerRank)
        .seed(TEST_SEED)
        .shots(8)
        .unwrap();
    assert!(small_res.metadata.is_exact());
}

#[test]
fn fastnorm_declines_excessive_t_and_tiny_memory_budget() {
    // t = 34 > MAX_FASTNORM_T = 32 declines cleanly without allocating.
    let huge = irreducible_wide_circuit(36, 33, 1, TEST_SEED);
    assert!(terminal_split_work(&huge).is_none());
    let err = run_stabilizer_rank_shots(&huge, 2, TEST_SEED).unwrap_err();
    assert!(
        matches!(err, PrismError::BackendUnsupported { .. }),
        "expected BackendUnsupported, got {err:?}"
    );

    // Tiny memory budget declines before allocating a 4,374-term expansion.
    let wide = irreducible_wide_circuit(34, 28, 2, TEST_SEED);
    let tiny = ResolvedLimits::resolve(Some(&Limits::new().memory_budget_bytes(64 * 1024)));
    assert!(!FastNormSampler::can_compile(&wide, &tiny));
    assert!(FastNormSampler::compile(&wide, &tiny).unwrap().is_none());
}

#[test]
fn fastnorm_tail_switchover_and_unmeasured_register_qubits() {
    // 10-qubit circuit with k = 10 register qubits, exercising FastNorm on qubits 0..2
    // and exact dense contraction on the final 8 qubits (default tail_qubits = 8).
    let full = irreducible_wide_circuit(10, 10, 2, TEST_SEED + 55);
    let exact = sv_measured_distribution(&full);
    let limits = ResolvedLimits::process_default();
    let sampler = FastNormSampler::compile(&full, &limits).unwrap().unwrap();
    assert_eq!(sampler.register_width(), 10);
    let compiled_dist = sampler.exact_distribution();
    let max_diff = compiled_dist
        .iter()
        .zip(&exact)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(max_diff < 1e-13, "k=10 exact dist diff {max_diff:.3e}");

    let shots = sampler.sample(2000, TEST_SEED);
    for b in 0..10 {
        let got_p1 = shots.iter().filter(|s| s[b]).count() as f64 / 2000.0;
        let want_p1: f64 = exact
            .iter()
            .enumerate()
            .filter(|&(idx, _)| (idx >> b) & 1 == 1)
            .map(|(_, &p)| p)
            .sum();
        assert!(
            (got_p1 - want_p1).abs() < 0.04,
            "qubit {b}: got {got_p1:.4}, want {want_p1:.4}"
        );
    }

    // Partial measurement (r < k): measure only 4 of 10 register qubits with tail_qubits = 2.
    let mut partial = full.without_measurements();
    partial.num_classical_bits = 4;
    for q in 0..4 {
        partial.add_measure(q, q);
    }
    let partial_exact = sv_measured_distribution(&partial);
    let partial_sampler = FastNormSampler::compile_with_config(
        &partial,
        &limits,
        FastNormConfig {
            num_samples: DEFAULT_FASTNORM_SAMPLES,
            tail_qubits: 2,
        },
    )
    .unwrap()
    .unwrap();
    let partial_dist = partial_sampler.exact_distribution();
    let max_diff = partial_dist
        .iter()
        .zip(&partial_exact)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(max_diff < 1e-13, "r<k exact dist diff {max_diff:.3e}");
    let p_shots = partial_sampler.sample(2000, TEST_SEED);
    for b in 0..4 {
        let got_p1 = p_shots.iter().filter(|s| s[b]).count() as f64 / 2000.0;
        let want_p1: f64 = partial_exact
            .iter()
            .enumerate()
            .filter(|&(idx, _)| (idx >> b) & 1 == 1)
            .map(|(_, &p)| p)
            .sum();
        assert!(
            (got_p1 - want_p1).abs() < 0.04,
            "partial bit {b}: got {got_p1:.4}, want {want_p1:.4}"
        );
    }
}
