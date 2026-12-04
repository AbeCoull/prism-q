use std::collections::{HashSet, VecDeque};
use std::f64::consts::FRAC_PI_8;

use num_complex::Complex64;
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::CircuitBuilder;
use crate::backend::Backend;
use crate::backend::mps::{MpsBackend, svd_singular_values};
use crate::backend::statevector::StatevectorBackend;
use crate::circuit::{Circuit, ClassicalCondition};
use crate::gates::{Gate, kron_2x2};
use crate::qec::camps_prefix::SignedCliffordPrefix;
use crate::sim::unified_pauli::PauliTerm;
use crate::sim::{BackendKind, Query, ResolvedBackend, run_on, simulate};

use super::CampsBackend;
use super::cosets::{
    NUM_COSETS, PurityScratch, compute_purity_tensor, coset_table, screen_best_coset,
};

const SEED: u64 = 42;
const ZERO: Complex64 = Complex64::new(0.0, 0.0);
const ONE: Complex64 = Complex64::new(1.0, 0.0);

fn matmul<const N: usize>(a: &[[Complex64; N]; N], b: &[[Complex64; N]; N]) -> [[Complex64; N]; N] {
    let mut out = [[ZERO; N]; N];
    for r in 0..N {
        for c in 0..N {
            let mut sum = ZERO;
            for k in 0..N {
                sum += a[r][k] * b[k][c];
            }
            out[r][c] = sum;
        }
    }
    out
}

/// Canonical quantized key for a unitary matrix modulo global phase U(1).
fn canonical_key<const N: usize>(m: &[[Complex64; N]; N]) -> Vec<(i32, i32)> {
    let mut phase = ONE;
    'outer: for row in m {
        for &entry in row {
            if entry.norm() > 1e-6 {
                phase = entry.conj() / entry.norm();
                break 'outer;
            }
        }
    }
    let scale = 10_000.0;
    let mut key = Vec::with_capacity(N * N);
    for row in m {
        for &entry in row {
            let z = entry * phase;
            key.push(((z.re * scale).round() as i32, (z.im * scale).round() as i32));
        }
    }
    key
}

fn generate_cl1() -> Vec<[[Complex64; 2]; 2]> {
    let gens = [Gate::H.matrix_2x2(), Gate::S.matrix_2x2()];
    let id = Gate::Id.matrix_2x2();
    let mut seen = HashSet::new();
    let mut elems = Vec::new();
    let mut queue = VecDeque::new();
    seen.insert(canonical_key(&id));
    elems.push(id);
    queue.push_back(id);
    while let Some(cur) = queue.pop_front() {
        for g in &gens {
            let next = matmul(g, &cur);
            if seen.insert(canonical_key(&next)) {
                elems.push(next);
                queue.push_back(next);
            }
        }
    }
    elems
}

fn generate_cl2_keys() -> HashSet<Vec<(i32, i32)>> {
    let id2 = Gate::Id.matrix_2x2();
    let gens = [
        kron_2x2(&Gate::H.matrix_2x2(), &id2),
        kron_2x2(&Gate::S.matrix_2x2(), &id2),
        kron_2x2(&id2, &Gate::H.matrix_2x2()),
        kron_2x2(&id2, &Gate::S.matrix_2x2()),
        Gate::Cz.matrix_4x4(),
    ];
    let id4 = kron_2x2(&id2, &id2);
    let mut seen = HashSet::new();
    let mut queue = VecDeque::new();
    seen.insert(canonical_key(&id4));
    queue.push_back(id4);
    while let Some(cur) = queue.pop_front() {
        for g in &gens {
            let next = matmul(g, &cur);
            if seen.insert(canonical_key(&next)) {
                queue.push_back(next);
            }
        }
    }
    seen
}

#[test]
fn twenty_cosets_partition_cl2_with_zero_collisions() {
    let cl1 = generate_cl1();
    assert_eq!(cl1.len(), 24, "|Cl_1 / U(1)| must be 24");

    let cl2_keys = generate_cl2_keys();
    assert_eq!(cl2_keys.len(), 11_520, "|Cl_2 / U(1)| must be 11,520");

    let table = coset_table();
    assert_eq!(table.len(), NUM_COSETS);

    let mut covered = HashSet::with_capacity(11_520);
    for (c_idx, rep) in table.iter().enumerate() {
        for l0 in &cl1 {
            for l1 in &cl1 {
                let local = kron_2x2(l0, l1);
                let elem = matmul(&local, &rep.matrix);
                let key = canonical_key(&elem);
                assert!(
                    cl2_keys.contains(&key),
                    "coset {c_idx} produced element outside Cl_2"
                );
                assert!(covered.insert(key), "coset collision at coset {c_idx}");
            }
        }
    }
    assert_eq!(
        covered.len(),
        11_520,
        "20 cosets must cover all 11,520 elements"
    );

    // Verify each coset's fold_inverse_into matches U† in SignedCliffordPrefix.
    for (c_idx, rep) in table.iter().enumerate() {
        let mut p = SignedCliffordPrefix::identity(2);
        // Apply U to state via apply_state_gate, then fold U† right -> must return to identity.
        for op in &rep.ops {
            let (g, t): (Gate, &[usize]) = match op {
                super::cosets::LocalCliffordOp::H0 => (Gate::H, &[0]),
                super::cosets::LocalCliffordOp::S0 => (Gate::S, &[0]),
                super::cosets::LocalCliffordOp::Sdg0 => (Gate::Sdg, &[0]),
                super::cosets::LocalCliffordOp::H1 => (Gate::H, &[1]),
                super::cosets::LocalCliffordOp::S1 => (Gate::S, &[1]),
                super::cosets::LocalCliffordOp::Sdg1 => (Gate::Sdg, &[1]),
                super::cosets::LocalCliffordOp::Cz => (Gate::Cz, &[0, 1]),
                super::cosets::LocalCliffordOp::Swap => (Gate::Swap, &[0, 1]),
            };
            p.apply_state_gate(&g, t).unwrap();
        }
        rep.fold_inverse_into(&mut p, 0, 1);
        assert!(
            p.is_identity(),
            "coset {c_idx}: U · U† did not reduce SignedCliffordPrefix to identity"
        );
    }
}

#[test]
fn purity_tensor_matches_direct_svd_across_all_20_cosets() {
    let mut rng = ChaCha8Rng::seed_from_u64(0xCAFE_BABE);
    let mut scratch = PurityScratch::default();
    let table = coset_table();

    for (bl, br) in [(3usize, 5usize), (6, 3), (4, 4), (1, 4), (4, 1)] {
        let theta: Vec<Complex64> = (0..bl * 4 * br)
            .map(|_| Complex64::new(rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5))
            .collect();

        let (tensor, norm_sq) = compute_purity_tensor(&theta, bl, br, &mut scratch);
        let denom = norm_sq * norm_sq;

        let mut max_diff = 0.0f64;
        for (c_idx, rep) in table.iter().enumerate() {
            let fast_purity = rep.purity_from_tensor(&tensor) / denom;

            // Direct SVD: form M[(alpha, i'), (j', beta)] = sum_p U[2*i'+j', p] * Theta[alpha, p, beta].
            let rows = bl * 2;
            let cols = 2 * br;
            let mut mat = vec![ZERO; rows * cols];
            for alpha in 0..bl {
                for beta in 0..br {
                    let mut src = [ZERO; 4];
                    for (p, slot) in src.iter_mut().enumerate() {
                        *slot = theta[alpha * (4 * br) + p * br + beta];
                    }
                    for i in 0..2 {
                        for j in 0..2 {
                            let pp = 2 * i + j;
                            let mut val = ZERO;
                            for (p, &val_p) in src.iter().enumerate() {
                                val += rep.matrix[pp][p] * val_p;
                            }
                            let r = alpha * 2 + i;
                            let c = j * br + beta;
                            // Column-major layout for svd_singular_values.
                            mat[c * rows + r] = val;
                        }
                    }
                }
            }
            let s = svd_singular_values(&mat, rows, cols);
            let sum_s2: f64 = s.iter().map(|x| x * x).sum();
            let sum_s4: f64 = s.iter().map(|x| x.powi(4)).sum();
            let direct_purity = sum_s4 / (sum_s2 * sum_s2);

            let diff = (fast_purity - direct_purity).abs();
            max_diff = max_diff.max(diff);
            assert!(
                diff < 1e-12,
                "shape ({bl}, {br}) coset {c_idx}: fast={fast_purity}, direct={direct_purity}, diff={diff:.3e}"
            );
        }

        // Also check screen_best_coset returns the maximum purity coset.
        let (best_idx, _, best_p) = screen_best_coset(&theta, bl, br, &mut scratch);
        let direct_best = table
            .iter()
            .map(|rep| rep.purity_from_tensor(&tensor) / denom)
            .fold(0.0f64, f64::max);
        assert!((best_p - direct_best).abs() < 1e-11);
        assert!(best_idx < NUM_COSETS);
        assert!(max_diff < 1e-12);
    }
}

fn scrambling_brickwork_clifford_t(n: usize, depth: usize, t_count: usize, seed: u64) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut circuit = Circuit::new(n, 0);
    let mut t_remaining = t_count;
    let t_per_layer = t_count.div_ceil(depth.max(1));

    for layer in 0..depth {
        for q in 0..n {
            // Random 1q Clifford that genuinely mixes X/Y/Z bases so plain MPS saturates.
            match rng.random_range(0..6u8) {
                0 => circuit.add_gate(Gate::H, &[q]),
                1 => {
                    circuit.add_gate(Gate::H, &[q]);
                    circuit.add_gate(Gate::S, &[q]);
                }
                2 => {
                    circuit.add_gate(Gate::S, &[q]);
                    circuit.add_gate(Gate::H, &[q]);
                }
                3 => circuit.add_gate(Gate::SX, &[q]),
                4 => {
                    circuit.add_gate(Gate::SXdg, &[q]);
                    circuit.add_gate(Gate::S, &[q]);
                }
                _ => {
                    circuit.add_gate(Gate::H, &[q]);
                    circuit.add_gate(Gate::Sdg, &[q]);
                }
            }
        }
        let start = layer % 2;
        for q in (start..n - 1).step_by(2) {
            if rng.random::<bool>() {
                circuit.add_gate(Gate::Cx, &[q, q + 1]);
            } else {
                circuit.add_gate(Gate::Cz, &[q, q + 1]);
            }
        }
        let place_here = t_remaining.min(t_per_layer);
        for _ in 0..place_here {
            let q = rng.random_range(0..n);
            circuit.add_gate(Gate::T, &[q]);
            t_remaining -= 1;
        }
    }
    circuit
}

fn kicked_ising_1d(n: usize, depth: usize, theta_h: f64) -> Circuit {
    let mut circuit = Circuit::new(n, 0);
    for layer in 0..depth {
        for q in 0..n {
            circuit.add_gate(Gate::Rx(theta_h), &[q]);
        }
        for q in (0..n - 1).step_by(2) {
            circuit.add_gate(Gate::Rzz(std::f64::consts::FRAC_PI_2), &[q, q + 1]);
        }
        for q in (1..n - 1).step_by(2) {
            circuit.add_gate(Gate::Rzz(std::f64::consts::FRAC_PI_2), &[q, q + 1]);
        }
        if layer % 2 == 1 {
            for q in 0..n {
                circuit.add_gate(Gate::Rz(0.37 * (q + 1) as f64 / n as f64), &[q]);
            }
        }
    }
    circuit
}

fn local_and_pair_observables(n: usize) -> Vec<Vec<PauliTerm>> {
    let mut obs = Vec::new();
    for q in 0..n {
        obs.push(vec![PauliTerm::z(q)]);
        obs.push(vec![PauliTerm::x(q)]);
        obs.push(vec![PauliTerm::y(q)]);
    }
    for q in 0..n - 1 {
        obs.push(vec![PauliTerm::z(q), PauliTerm::z(q + 1)]);
    }
    obs
}

#[test]
fn golden_clifford_t_8q_and_10q_match_statevector() {
    for &(n, depth, t) in &[(8, 12, 10), (10, 12, 12)] {
        let circuit = scrambling_brickwork_clifford_t(n, depth, t, SEED + n as u64);
        let obs = local_and_pair_observables(n);

        let mut sv = StatevectorBackend::new(SEED);
        run_on(&mut sv, &circuit).unwrap();
        let sv_probs = sv.probabilities().unwrap();
        let sv_exp = sv.pauli_expectations(&obs).unwrap();

        let mut camps = CampsBackend::new(SEED, 256);
        run_on(&mut camps, &circuit).unwrap();
        let camps_probs = camps.probabilities().unwrap();
        let camps_exp = camps.pauli_expectations(&obs).unwrap();

        let max_prob_diff = sv_probs
            .iter()
            .zip(&camps_probs)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_prob_diff < 1e-13,
            "{n}q t={t}: max prob diff {max_prob_diff:.3e}"
        );

        let max_exp_diff = sv_exp
            .iter()
            .zip(&camps_exp)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_exp_diff < 1e-13,
            "{n}q t={t}: max expectation diff {max_exp_diff:.3e}"
        );
        assert!(
            camps.ofd_count() > 0,
            "{n}q t={t}: expected OFD activations"
        );
    }
}

#[test]
fn golden_kicked_ising_10q_matches_statevector() {
    let circuit = kicked_ising_1d(10, 4, FRAC_PI_8);
    let obs = local_and_pair_observables(10);

    let mut sv = StatevectorBackend::new(SEED);
    run_on(&mut sv, &circuit).unwrap();
    let sv_probs = sv.probabilities().unwrap();
    let sv_exp = sv.pauli_expectations(&obs).unwrap();

    let mut camps = CampsBackend::new(SEED, 256);
    run_on(&mut camps, &circuit).unwrap();
    let camps_probs = camps.probabilities().unwrap();
    let camps_exp = camps.pauli_expectations(&obs).unwrap();

    let max_prob_diff = sv_probs
        .iter()
        .zip(&camps_probs)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_prob_diff < 1e-13,
        "10q kicked Ising: max prob diff {max_prob_diff:.3e}"
    );
    let max_exp_diff = sv_exp
        .iter()
        .zip(&camps_exp)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_exp_diff < 1e-13,
        "10q kicked Ising: max expectation diff {max_exp_diff:.3e}"
    );
}

#[test]
fn golden_arbitrary_gates_and_diagnostics_match_statevector() {
    let mut b = CircuitBuilder::new(5);
    b.h(0)
        .cx(0, 1)
        .u(0.7, 0.3, -0.5, 2)
        .cphase(0.6, 1, 2)
        .crx(0.4, 2, 3)
        .ccx(0, 2, 4)
        .pauli_rotation(0.55, &[PauliTerm::x(0), PauliTerm::y(2), PauliTerm::z(4)])
        .s(1)
        .cz(3, 4);
    let circuit = b.build();

    let mut sv = StatevectorBackend::new(SEED);
    run_on(&mut sv, &circuit).unwrap();

    let mut camps = CampsBackend::new(SEED, 64);
    run_on(&mut camps, &circuit).unwrap();

    let sv_probs = sv.probabilities().unwrap();
    let camps_probs = camps.probabilities().unwrap();
    for (i, (a, e)) in camps_probs.iter().zip(&sv_probs).enumerate() {
        assert!((a - e).abs() < 1e-12, "prob[{i}]: {a} vs {e}");
    }

    for sub in [&[0usize][..], &[1, 3], &[0, 2, 4]] {
        let want_rdm = sv.reduced_density_matrix(sub).unwrap();
        let got_rdm = camps.reduced_density_matrix(sub).unwrap();
        for (i, (a, e)) in got_rdm.iter().zip(&want_rdm).enumerate() {
            assert!((a - e).norm() < 1e-12, "rdm {sub:?}[{i}]: {a} vs {e}");
        }
        let want_ent = sv.entanglement_entropy(sub).unwrap();
        let got_ent = camps.entanglement_entropy(sub).unwrap();
        assert!(
            (got_ent - want_ent).abs() < 1e-12,
            "entropy {sub:?}: {got_ent} vs {want_ent}"
        );
    }

    let fidelity = camps.overlap_sq(&sv).unwrap();
    assert!((fidelity - 1.0).abs() < 1e-12, "overlap {fidelity}");
}

#[test]
fn mid_circuit_measurement_reset_and_conditionals_match_statevector() {
    // Deterministic teleportation-like feedback circuit + non-Clifford angle.
    let mut b = CircuitBuilder::new_with_classical(3, 3);
    b.ry(0.73, 0)
        .h(1)
        .cx(1, 2)
        .cx(0, 1)
        .h(0)
        .measure(0, 0)
        .measure(1, 1)
        .conditional(ClassicalCondition::BitIsOne(1), Gate::X, &[2])
        .conditional(ClassicalCondition::BitIsOne(0), Gate::Z, &[2])
        .reset(0)
        .reset(1);
    let circuit = b.build();

    let expected_z2 = 0.73f64.cos();
    let expected_x2 = 0.73f64.sin();
    for seed in 0..8u64 {
        let mut camps = CampsBackend::new(seed, 32);
        run_on(&mut camps, &circuit).unwrap();
        let exp = camps
            .pauli_expectations(&[
                vec![PauliTerm::z(0)],
                vec![PauliTerm::z(1)],
                vec![PauliTerm::z(2)],
                vec![PauliTerm::x(2)],
            ])
            .unwrap();
        assert!((exp[0] - 1.0).abs() < 1e-12, "qubit 0 reset failed");
        assert!((exp[1] - 1.0).abs() < 1e-12, "qubit 1 reset failed");
        assert!(
            (exp[2] - expected_z2).abs() < 1e-12,
            "teleported <Z2>: {} vs {expected_z2}",
            exp[2]
        );
        assert!(
            (exp[3] - expected_x2).abs() < 1e-12,
            "teleported <X2>: {} vs {expected_x2}",
            exp[3]
        );
    }

    // Verify reset channel on Bell state: resetting qubit 1 gives <Z0> = 0 averaged over shots.
    let mut bell_reset = Circuit::new(2, 1);
    bell_reset.add_gate(Gate::H, &[0]);
    bell_reset.add_gate(Gate::Cx, &[0, 1]);
    bell_reset.add_reset(1);
    bell_reset.add_measure(0, 0);
    let shots = simulate(&bell_reset)
        .backend(BackendKind::Camps { max_bond_dim: 16 })
        .seed(SEED)
        .shots(2000)
        .unwrap();
    let ones = shots.shots.iter().filter(|s| s[0]).count();
    let frac = ones as f64 / 2000.0;
    assert!(
        (frac - 0.5).abs() < 0.05,
        "Bell reset channel: expected ~0.5 ones, got {frac}"
    );
}

#[test]
fn seeded_shots_both_cdf_and_sequential_match_statevector() {
    let mut circuit = scrambling_brickwork_clifford_t(6, 8, 6, SEED);
    circuit.measure_all();

    let sv_probs = simulate(&circuit.without_measurements())
        .backend(BackendKind::Statevector)
        .seed(SEED)
        .run()
        .unwrap()
        .probabilities
        .unwrap()
        .to_vec();

    // 1. Standard native sampling (dense CDF path for n <= 14, shots >= 64).
    let shots_a = simulate(&circuit)
        .backend(BackendKind::Camps { max_bond_dim: 64 })
        .seed(SEED)
        .shots(4000)
        .unwrap();
    let shots_b = simulate(&circuit)
        .backend(BackendKind::Camps { max_bond_dim: 64 })
        .seed(SEED)
        .shots(4000)
        .unwrap();
    assert_eq!(
        shots_a.shots, shots_b.shots,
        "seeded shots must be deterministic"
    );

    // 2. Polynomial-time sequential CAMPS sampler tested directly.
    let mut camps = CampsBackend::new(SEED, 64);
    run_on(&mut camps, &circuit.without_measurements()).unwrap();
    let seq_a = camps.sample_basis_states_sequential(2000, SEED).unwrap();
    let seq_b = camps.sample_basis_states_sequential(2000, SEED).unwrap();
    assert_eq!(
        seq_a.words(),
        seq_b.words(),
        "sequential shots must be deterministic"
    );

    for (label, total, counts) in [
        ("cdf", 4000usize, {
            let mut c = vec![0usize; 64];
            for shot in &shots_a.shots {
                let idx = shot
                    .iter()
                    .enumerate()
                    .fold(0usize, |acc, (q, &b)| acc | (usize::from(b) << q));
                c[idx] += 1;
            }
            c
        }),
        ("sequential", 2000usize, {
            let mut c = vec![0usize; 64];
            for s in 0..2000 {
                let mut idx = 0usize;
                for q in 0..6 {
                    if seq_a.bit(s, q) {
                        idx |= 1 << q;
                    }
                }
                c[idx] += 1;
            }
            c
        }),
    ] {
        for (idx, (&count, &p)) in counts.iter().zip(&sv_probs).enumerate() {
            let mean = total as f64 * p;
            let bound = 6.0 * (mean * (1.0 - p)).sqrt() + 2.0;
            assert!(
                (count as f64 - mean).abs() <= bound,
                "{label} outcome {idx}: got {count}, expected {mean:.1} (p={p:.4})"
            );
        }
    }
}

#[test]
fn bond_reduction_on_scrambling_clifford_t_16q_and_20q() {
    // 16q t=16 and t=20: verify exact expectations (< 1e-12) against StatevectorBackend
    // AND dramatic bond reduction vs plain MpsBackend.
    let circ_16 = scrambling_brickwork_clifford_t(16, 16, 18, 0xDEAD_BEEF);
    let obs_16: Vec<Vec<PauliTerm>> = (0..16)
        .map(|q| vec![PauliTerm::z(q)])
        .chain((0..15).map(|q| vec![PauliTerm::z(q), PauliTerm::z(q + 1)]))
        .collect();

    let mut sv = StatevectorBackend::new(SEED);
    run_on(&mut sv, &circ_16).unwrap();
    let sv_exp = sv.pauli_expectations(&obs_16).unwrap();

    let mut camps_16 = CampsBackend::new(SEED, 256);
    run_on(&mut camps_16, &circ_16).unwrap();
    let camps_exp = camps_16.pauli_expectations(&obs_16).unwrap();
    let max_diff = sv_exp
        .iter()
        .zip(&camps_exp)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_diff < 1e-12,
        "16q scrambling Clifford+T: max expectation diff {max_diff:.3e}"
    );
    assert!(
        camps_16.current_max_bond_dim() <= 8,
        "16q t=18 expected chi <= 8, got {}",
        camps_16.current_max_bond_dim()
    );

    // 20q scrambling brickwork Clifford+T (t=20 and t=25): CAMPS stays at tiny chi while
    // plain MPS(64) saturates completely.
    for &(t, max_expected_chi) in &[(20usize, 4usize), (25usize, 16usize)] {
        let circ_20 = scrambling_brickwork_clifford_t(20, 20, t, 0xDEAD_BEEF);
        let mut camps = CampsBackend::new(SEED, 256);
        run_on(&mut camps, &circ_20).unwrap();
        let chi_camps = camps.current_max_bond_dim();
        assert!(
            chi_camps <= max_expected_chi,
            "20q t={t}: expected CAMPS chi <= {max_expected_chi}, got {chi_camps}"
        );
        assert!(
            camps.truncation_discarded() < 1e-12,
            "20q t={t}: expected exact untruncated CAMPS, discard={:.3e}",
            camps.truncation_discarded()
        );
        assert!(camps.ofd_count() >= 10);

        let mut plain_mps = MpsBackend::new(SEED, 64);
        run_on(&mut plain_mps, &circ_20).unwrap();
        assert!(
            plain_mps.current_max_bond_dim() >= 32
                && chi_camps * 4 <= plain_mps.current_max_bond_dim(),
            "20q t={t}: expected >=4x bond reduction (camps={chi_camps}, mps={})",
            plain_mps.current_max_bond_dim()
        );
    }
}

#[test]
fn explicit_dispatch_validation_and_auto_does_not_select_camps() {
    let circ = scrambling_brickwork_clifford_t(6, 6, 4, SEED);

    let err = simulate(&circ)
        .backend(BackendKind::Camps { max_bond_dim: 0 })
        .seed(SEED)
        .run()
        .unwrap_err();
    assert!(
        err.to_string().contains("max_bond_dim"),
        "expected max_bond_dim validation error, got {err}"
    );

    let plan = simulate(&circ)
        .backend(BackendKind::Camps { max_bond_dim: 32 })
        .plan(Query::Run)
        .unwrap();
    assert_eq!(plan.backend, ResolvedBackend::Camps);
    assert!(plan.would_fail.is_none());

    let out = simulate(&circ)
        .backend(BackendKind::Camps { max_bond_dim: 32 })
        .seed(SEED)
        .run()
        .unwrap();
    assert_eq!(out.metadata.backend, ResolvedBackend::Camps);
    let bond = out.metadata.bond.expect("CAMPS reports bond report");
    assert_eq!(bond.cap, 32);

    // Auto must never select Camps on dense-rotation or Clifford+T circuits.
    for test_circ in [circ, kicked_ising_1d(8, 3, FRAC_PI_8)] {
        let auto_plan = simulate(&test_circ).plan(Query::Run).unwrap();
        assert_ne!(auto_plan.backend, ResolvedBackend::Camps);
    }
}

#[test]
fn synthesize_gates_reproduces_random_clifford_tableaus() {
    let mut rng = ChaCha8Rng::seed_from_u64(12345);
    let single = [
        Gate::H,
        Gate::S,
        Gate::Sdg,
        Gate::SX,
        Gate::SXdg,
        Gate::X,
        Gate::Y,
        Gate::Z,
    ];
    for n in 2..=6 {
        let mut circ = Circuit::new(n, 0);
        let mut prefix = SignedCliffordPrefix::identity(n);
        for _ in 0..4 * n {
            if rng.random::<bool>() {
                let g = single[rng.random_range(0..single.len())].clone();
                let q = rng.random_range(0..n);
                circ.add_gate(g.clone(), &[q]);
                prefix.apply_state_gate(&g, &[q]).unwrap();
            } else {
                let a = rng.random_range(0..n);
                let mut b = rng.random_range(0..n);
                if a == b {
                    b = (b + 1) % n;
                }
                let g = match rng.random_range(0..3) {
                    0 => Gate::Cx,
                    1 => Gate::Cz,
                    _ => Gate::Swap,
                };
                circ.add_gate(g.clone(), &[a, b]);
                prefix.apply_state_gate(&g, &[a, b]).unwrap();
            }
        }
        let synth = prefix.synthesize_gates();
        let mut rebuilt = SignedCliffordPrefix::identity(n);
        let mut synth_circ = Circuit::new(n, 0);
        for (g, targets) in synth {
            rebuilt.apply_state_gate(&g, &targets).unwrap();
            synth_circ.add_gate(g, &targets);
        }
        assert_eq!(prefix.inv_x, rebuilt.inv_x, "n={n}: inv_x mismatch");
        assert_eq!(prefix.inv_z, rebuilt.inv_z, "n={n}: inv_z mismatch");

        let mut sv1 = StatevectorBackend::new(SEED);
        run_on(&mut sv1, &circ).unwrap();
        let mut sv2 = StatevectorBackend::new(SEED);
        run_on(&mut sv2, &synth_circ).unwrap();
        assert!((sv1.overlap_sq(&sv2).unwrap() - 1.0).abs() < 1e-13);
    }
}
