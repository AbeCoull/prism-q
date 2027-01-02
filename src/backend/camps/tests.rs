use std::collections::{HashSet, VecDeque};
use std::f64::consts::{FRAC_PI_8, PI};

use num_complex::Complex64;
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use super::prefix::SignedCliffordPrefix;
use crate::CircuitBuilder;
use crate::backend::Backend;
use crate::backend::mps::{MpsBackend, svd_singular_values};
use crate::backend::statevector::StatevectorBackend;
use crate::circuit::{Circuit, ClassicalCondition};
use crate::gates::{Gate, kron_2x2};
use crate::limits::{Limits, ResolvedLimits};
use crate::pauli::PauliTerm;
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

#[test]
fn diagonal_and_antidiagonal_1q_kraus_stay_in_clifford_frame_and_match_statevector() {
    let gamma = 0.25f64;
    let keep = (1.0 - gamma).sqrt();
    let ops: Vec<(&str, [[Complex64; 2]; 2])> = vec![
        (
            "identity_scalar",
            [
                [Complex64::new(0.7, -0.3), ZERO],
                [ZERO, Complex64::new(0.7, -0.3)],
            ],
        ),
        (
            "z_scalar",
            [
                [Complex64::new(0.4, 0.9), ZERO],
                [ZERO, Complex64::new(-0.4, -0.9)],
            ],
        ),
        (
            "amp_damp_no_jump",
            [[ONE, ZERO], [ZERO, Complex64::new(keep, 0.0)]],
        ),
        (
            "complex_diagonal",
            [
                [Complex64::new(0.6, 0.5), ZERO],
                [ZERO, Complex64::new(-0.3, 0.8)],
            ],
        ),
        (
            "general_non_diagonal",
            [
                [Complex64::new(0.8, 0.1), Complex64::new(0.2, -0.15)],
                [Complex64::new(-0.1, 0.25), Complex64::new(0.7, -0.2)],
            ],
        ),
    ];

    // 8q scrambling Clifford+T: test every diagonal/anti-diagonal/general Kraus case against Statevector.
    let circ = scrambling_brickwork_clifford_t(8, 10, 12, SEED + 77);
    let obs = local_and_pair_observables(8);
    let mut sv = StatevectorBackend::new(SEED);
    run_on(&mut sv, &circ).unwrap();
    let mut camps = CampsBackend::new(SEED, 256);
    run_on(&mut camps, &circ).unwrap();

    for (idx, (label, mat)) in ops.iter().enumerate() {
        let q = idx % 8;
        sv.apply_1q_matrix(q, mat).unwrap();
        camps.apply_1q_matrix(q, mat).unwrap();

        let overlap = camps.overlap_sq(&sv).unwrap();
        assert!(
            (overlap - 1.0).abs() < 1e-12,
            "{label} on q{q}: overlap={overlap}"
        );
        let sv_exp = sv.pauli_expectations(&obs).unwrap();
        let camps_exp = camps.pauli_expectations(&obs).unwrap();
        let max_diff = sv_exp
            .iter()
            .zip(&camps_exp)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_diff < 1e-12,
            "{label} on q{q}: max expectation diff {max_diff:.3e}"
        );
    }

    // Test projective jump branches (phase damping |1><1|, amplitude damping |0><1|,
    // thermal excite |1><0|) on an 8q scrambled Clifford+T state.
    let mut sv_jump = StatevectorBackend::new(SEED);
    run_on(&mut sv_jump, &circ).unwrap();
    let mut camps_jump = CampsBackend::new(SEED, 256);
    run_on(&mut camps_jump, &circ).unwrap();

    let jumps: [(&str, usize, [[Complex64; 2]; 2]); 3] = [
        (
            "phase_damp_jump",
            1,
            [[ZERO, ZERO], [ZERO, Complex64::new(1.4, 0.0)]],
        ),
        (
            "amp_damp_jump",
            3,
            [[ZERO, Complex64::new(1.3, 0.0)], [ZERO, ZERO]],
        ),
        (
            "thermal_excite_jump",
            5,
            [[ZERO, ZERO], [Complex64::new(1.2, 0.0), ZERO]],
        ),
    ];
    for (label, q, mat) in jumps {
        sv_jump.apply_1q_matrix(q, &mat).unwrap();
        camps_jump.apply_1q_matrix(q, &mat).unwrap();
        let overlap = camps_jump.overlap_sq(&sv_jump).unwrap();
        assert!(
            (overlap - 1.0).abs() < 1e-12,
            "{label} on q{q}: overlap={overlap}"
        );
    }

    // 16q scrambling Clifford+T: diagonal K_0 ops must stay in the Clifford frame without
    // localizing qubits into the MPS, keeping bond dimension tiny.
    let circ_16 = scrambling_brickwork_clifford_t(16, 16, 12, 0xDEAD_BEEF);
    let mut camps_16 = CampsBackend::new(SEED, 256);
    run_on(&mut camps_16, &circ_16).unwrap();
    let k0 = [
        [ONE, ZERO],
        [ZERO, Complex64::new((1.0 - 0.05f64).sqrt(), 0.0)],
    ];
    for q in 0..8 {
        camps_16.apply_1q_matrix(q, &k0).unwrap();
    }
    assert!(
        !camps_16.prefix.is_identity(),
        "Clifford frame must be preserved across diagonal 1q Kraus ops"
    );
    assert!(
        camps_16.current_max_bond_dim() <= 8,
        "diagonal 1q Kraus ops should avoid localize_qubits bond explosion, got chi={}",
        camps_16.current_max_bond_dim()
    );
}

#[test]
fn qubit_probability_damping_probability_and_damp_no_jump_match_statevector() {
    use crate::backend::sealed::Sealed;

    // 1. Pure basis and GHZ states (deterministic 0/1 and OFD 0.5 paths).
    let mut ghz = Circuit::new(6, 0);
    ghz.add_gate(Gate::H, &[0]);
    for q in 0..5 {
        ghz.add_gate(Gate::Cx, &[q, q + 1]);
    }
    let mut camps_ghz = CampsBackend::new(SEED, 64);
    run_on(&mut camps_ghz, &ghz).unwrap();
    for q in 0..6 {
        assert!((camps_ghz.qubit_probability(q).unwrap() - 0.5).abs() < 1e-13);
        let dp = camps_ghz.damping_probability(q).unwrap().unwrap();
        assert!((dp - 0.5).abs() < 1e-13);
    }

    // Test denom <= JUMP_EPSILON leaves state untouched on |1>.
    let mut one_circ = Circuit::new(2, 0);
    one_circ.add_gate(Gate::X, &[0]);
    let mut camps_one = CampsBackend::new(SEED, 16);
    run_on(&mut camps_one, &one_circ).unwrap();
    let p1 = camps_one.damp_no_jump(0, 1.0, 1e-12).unwrap();
    assert!((p1 - 1.0).abs() < 1e-13);
    assert!(
        (camps_one.qubit_probability(0).unwrap() - 1.0).abs() < 1e-13,
        "damp_no_jump must leave state untouched when 1 - gamma*p1 <= JUMP_EPSILON"
    );

    // 2. Scrambling Clifford+T (8q t=12): compare qubit_probability, damping_probability,
    //    and sequential damp_no_jump against StatevectorBackend.
    let circ = scrambling_brickwork_clifford_t(8, 10, 14, SEED + 99);
    let mut sv = StatevectorBackend::new(SEED);
    run_on(&mut sv, &circ).unwrap();
    let mut camps = CampsBackend::new(SEED, 256);
    run_on(&mut camps, &circ).unwrap();

    for q in 0..8 {
        let want = sv.qubit_probability(q).unwrap();
        let got_qp = camps.qubit_probability(q).unwrap();
        let got_dp = camps.damping_probability(q).unwrap().unwrap();
        assert!(
            (got_qp - want).abs() < 1e-13,
            "qubit_probability({q}): got={got_qp}, want={want}"
        );
        assert!(
            (got_dp - want).abs() < 1e-13,
            "damping_probability({q}): got={got_dp}, want={want}"
        );
    }

    let gamma = 0.2f64;
    let keep = (1.0 - gamma).sqrt();
    for q in 0..8 {
        let p1_sv = sv.damp_no_jump(q, gamma, keep).unwrap();
        let p1_camps = camps.damp_no_jump(q, gamma, keep).unwrap();
        assert!(
            (p1_camps - p1_sv).abs() < 1e-12,
            "damp_no_jump({q}) p1 mismatch: camps={p1_camps}, sv={p1_sv}"
        );
        let overlap = camps.overlap_sq(&sv).unwrap();
        assert!(
            (overlap - 1.0).abs() < 1e-12,
            "damp_no_jump({q}) state overlap={overlap}"
        );
    }
}

#[test]
fn reseed_for_shot_and_noisy_trajectories_match_density_matrix() {
    use crate::backend::sealed::Sealed;
    use crate::circuit::noise::{NoiseChannel, NoiseEvent, NoiseModel};

    // 1. reseed_for_shot + init produces bit-identical mid-circuit measurement/reset results
    //    to constructing a fresh CampsBackend.
    let mut dyn_circ = Circuit::new(4, 4);
    dyn_circ.add_gate(Gate::H, &[0]);
    dyn_circ.add_gate(Gate::T, &[0]);
    dyn_circ.add_gate(Gate::Cx, &[0, 1]);
    dyn_circ.add_gate(Gate::Ry(0.45), &[2]);
    dyn_circ.add_gate(Gate::Cx, &[2, 3]);
    dyn_circ.add_measure(0, 0);
    dyn_circ.add_reset(1);
    dyn_circ.add_measure(1, 1);
    dyn_circ.add_measure(2, 2);
    dyn_circ.add_measure(3, 3);

    let mut reused = CampsBackend::new(0, 64);
    for shot_seed in [11u64, 22, 33, 44] {
        assert!(reused.reseed_for_shot(shot_seed));
        run_on(&mut reused, &dyn_circ).unwrap();

        let mut fresh = CampsBackend::new(shot_seed, 64);
        run_on(&mut fresh, &dyn_circ).unwrap();

        assert_eq!(reused.classical_results(), fresh.classical_results());
        assert!((reused.overlap_sq(&fresh).unwrap() - 1.0).abs() < 1e-13);
    }

    // 2. Amplitude damping, phase damping, and thermal relaxation trajectories match exact
    //    DensityMatrixBackend Pauli expectations.
    let circ = scrambling_brickwork_clifford_t(5, 6, 6, SEED + 5);
    let obs: Vec<Vec<PauliTerm>> = (0..5)
        .map(|q| vec![PauliTerm::z(q)])
        .chain((0..4).map(|q| vec![PauliTerm::x(q)]))
        .collect();

    let ad_noise = NoiseModel::with_amplitude_damping(&circ, 0.12);
    let mut pd_noise = NoiseModel::uniform_depolarizing(&circ, 0.0);
    for events in &mut pd_noise.after_gate {
        *events = events
            .iter()
            .map(|e| NoiseEvent {
                channel: NoiseChannel::PhaseDamping { gamma: 0.15 },
                qubits: e.qubits.clone(),
            })
            .collect();
    }
    let mut tr_noise = NoiseModel::uniform_depolarizing(&circ, 0.0);
    for events in &mut tr_noise.after_gate {
        *events = events
            .iter()
            .map(|e| NoiseEvent {
                channel: NoiseChannel::ThermalRelaxation {
                    t1: 50.0,
                    t2: 30.0,
                    gate_time: 2.0,
                    excited_population: 0.0,
                },
                qubits: e.qubits.clone(),
            })
            .collect();
    }

    for (label, noise) in [
        ("amplitude_damping", &ad_noise),
        ("phase_damping", &pd_noise),
        ("thermal_relaxation", &tr_noise),
    ] {
        let exact = simulate(&circ)
            .backend(BackendKind::DensityMatrix)
            .noise(noise)
            .seed(SEED)
            .expectation_values(&obs)
            .unwrap();
        let camps_a = simulate(&circ)
            .backend(BackendKind::Camps { max_bond_dim: 64 })
            .noise(noise)
            .seed(SEED)
            .expectation_values_sampled(&obs, 1200)
            .unwrap();
        let camps_b = simulate(&circ)
            .backend(BackendKind::Camps { max_bond_dim: 64 })
            .noise(noise)
            .seed(SEED)
            .expectation_values_sampled(&obs, 1200)
            .unwrap();
        assert_eq!(
            camps_a.values, camps_b.values,
            "{label}: seeded trajectories must be deterministic"
        );
        for (i, (&got, &want)) in camps_a.values.iter().zip(&exact).enumerate() {
            let se = camps_a.std_errors.as_ref().map_or(0.03, |errs| errs[i]);
            let tol = 5.0 * se.max(0.01) + 0.01;
            assert!(
                (got - want).abs() <= tol,
                "{label} obs[{i}]: got={got:.4}, want={want:.4}, tol={tol:.4}"
            );
        }
    }
}

#[test]
fn sequential_sampler_tvd_and_determinism_across_clifford_and_magic_states() {
    // 1. Pure Clifford state (zero MPS mutation path) + high-magic Clifford+T states.
    for (label, circ) in [
        (
            "pure_clifford_7q",
            scrambling_brickwork_clifford_t(7, 10, 0, SEED + 11),
        ),
        (
            "magic_6q_t10",
            scrambling_brickwork_clifford_t(6, 10, 10, SEED + 22),
        ),
        (
            "magic_7q_t12",
            scrambling_brickwork_clifford_t(7, 10, 12, SEED + 33),
        ),
    ] {
        let n = circ.num_qubits;
        let dim = 1usize << n;
        let mut sv = StatevectorBackend::new(SEED);
        run_on(&mut sv, &circ).unwrap();
        let exact_probs = sv.probabilities().unwrap();

        let mut camps = CampsBackend::new(SEED, 256);
        run_on(&mut camps, &circ).unwrap();

        // Serial path (< MIN_SHOTS_FOR_PAR) determinism.
        let s1 = camps.sample_basis_states_sequential(8, SEED).unwrap();
        let s2 = camps.sample_basis_states_sequential(8, SEED).unwrap();
        assert_eq!(s1.words(), s2.words(), "{label}: serial determinism");

        // Parallel path determinism + histogram TVD check.
        let num_shots = 4000usize;
        let p1 = camps
            .sample_basis_states_sequential(num_shots, SEED)
            .unwrap();
        let p2 = camps
            .sample_basis_states_sequential(num_shots, SEED)
            .unwrap();
        assert_eq!(p1.words(), p2.words(), "{label}: parallel determinism");

        let mut counts = vec![0usize; dim];
        for shot in 0..num_shots {
            let mut idx = 0usize;
            for q in 0..n {
                if p1.bit(shot, q) {
                    idx |= 1 << q;
                }
            }
            counts[idx] += 1;
        }
        let tvd: f64 = counts
            .iter()
            .zip(&exact_probs)
            .map(|(&c, &p)| (c as f64 / num_shots as f64 - p).abs())
            .sum::<f64>()
            * 0.5;
        assert!(
            tvd < 0.08,
            "{label}: sequential sampler TVD={tvd:.4} exceeded tolerance"
        );
    }

    // 2. Edge cases: zero shots and single qubit.
    let mut single = Circuit::new(1, 0);
    single.add_gate(Gate::Ry(0.8), &[0]);
    let mut camps1 = CampsBackend::new(SEED, 16);
    run_on(&mut camps1, &single).unwrap();
    let empty = camps1.sample_basis_states_sequential(0, SEED).unwrap();
    assert_eq!(empty.num_shots(), 0);
    let one_q = camps1.sample_basis_states_sequential(1000, SEED).unwrap();
    let ones = (0..1000).filter(|&s| one_q.bit(s, 0)).count() as f64 / 1000.0;
    let want_p1 = 0.4f64.sin().powi(2);
    assert!((ones - want_p1).abs() < 0.05);
}

#[test]
fn sampler_takes_its_sequential_path_past_the_probability_cap() {
    const N: usize = 6;
    let circuit = scrambling_brickwork_clifford_t(N, 10, 10, SEED);
    let evolve = |limits: &ResolvedLimits| {
        let mut camps = CampsBackend::with_limits(SEED, 64, limits);
        run_on(&mut camps, &circuit).unwrap();
        assert!(!camps.prefix.is_identity());
        camps
    };
    let capped = |cap| ResolvedLimits::resolve(Some(&Limits::new().max_probability_qubits(cap)));

    let mut uncapped = evolve(&ResolvedLimits::process_default());
    let dense = uncapped.sample_basis_states(250, SEED).unwrap();
    let at_cap = evolve(&capped(N)).sample_basis_states(250, SEED).unwrap();
    assert_eq!(at_cap.words(), dense.words());

    let sequential = uncapped.sample_basis_states_sequential(250, SEED).unwrap();
    assert_ne!(sequential.words(), dense.words());
    let past_cap = evolve(&capped(N - 1))
        .sample_basis_states(250, SEED)
        .unwrap();
    assert_eq!(past_cap.words(), sequential.words());
}

#[test]
fn purity_tensor_symmetry_matches_bruteforce_and_scoped_disentangling_is_exact() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x1234_5678);
    let mut scratch = PurityScratch::default();

    // 1. Compare all 256 entries of symmetric compute_purity_tensor against brute-force
    //    Tr(Theta_p Theta_q^dag Theta_r Theta_s^dag) for both bl <= br and bl > br.
    for (bl, br) in [(3usize, 5usize), (6, 3), (4, 4), (1, 5), (5, 1)] {
        let theta: Vec<Complex64> = (0..bl * 4 * br)
            .map(|_| Complex64::new(rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5))
            .collect();
        let (fast_t, fast_norm) = compute_purity_tensor(&theta, bl, br, &mut scratch);

        let mut slices = vec![vec![ZERO; bl * br]; 4];
        for a in 0..bl {
            for p in 0..4 {
                for b in 0..br {
                    slices[p][a * br + b] = theta[a * 4 * br + p * br + b];
                }
            }
        }
        let brute_norm: f64 = theta.iter().map(Complex64::norm_sqr).sum();
        assert!((fast_norm - brute_norm).abs() < 1e-13);

        // Compute G[p][q] = Theta_p * Theta_q^dag (bl x bl) directly.
        let mut g = vec![vec![ZERO; bl * bl]; 16];
        for p in 0..4 {
            for q in 0..4 {
                for a in 0..bl {
                    for b in 0..bl {
                        let mut acc = ZERO;
                        for k in 0..br {
                            acc += slices[p][a * br + k] * slices[q][b * br + k].conj();
                        }
                        g[p * 4 + q][a * bl + b] = acc;
                    }
                }
            }
        }
        for p in 0..4 {
            for q in 0..4 {
                for r in 0..4 {
                    for s in 0..4 {
                        let mut tr = ZERO;
                        for a in 0..bl {
                            for b in 0..bl {
                                tr += g[p * 4 + q][a * bl + b] * g[r * 4 + s][b * bl + a];
                            }
                        }
                        let idx = ((p * 4 + q) * 4 + r) * 4 + s;
                        let diff = (fast_t[idx] - tr).norm();
                        assert!(
                            diff < 1e-13,
                            "({bl}, {br}) T[{p},{q},{r},{s}]: fast={}, brute={}, diff={diff:.3e}",
                            fast_t[idx],
                            tr
                        );
                    }
                }
            }
        }
    }

    // 2. Scoped bond-range disentangling and pre-screen compression on a 10q circuit
    //    with two separate entangled clusters and a cross-cluster non-Clifford rotation.
    let mut circ = Circuit::new(10, 0);
    for q in [0, 1, 2, 3, 6, 7, 8, 9] {
        circ.add_gate(Gate::H, &[q]);
    }
    for (a, b) in [(0, 1), (1, 2), (2, 3), (6, 7), (7, 8), (8, 9)] {
        circ.add_gate(Gate::Cx, &[a, b]);
    }
    for q in [0, 1, 2, 3, 6, 7, 8, 9] {
        circ.add_gate(Gate::T, &[q]);
    }
    for (a, b) in [(0, 1), (2, 3), (1, 2), (6, 7), (8, 9), (7, 8)] {
        circ.add_gate(Gate::Cx, &[a, b]);
    }
    for q in [0, 2, 6, 8] {
        circ.add_gate(Gate::H, &[q]);
        circ.add_gate(Gate::T, &[q]);
    }
    circ.add_gate(Gate::Cx, &[3, 6]);
    circ.add_gate(Gate::Rz(0.37), &[6]);
    circ.add_gate(Gate::Cx, &[3, 6]);

    let mut sv = StatevectorBackend::new(SEED);
    run_on(&mut sv, &circ).unwrap();

    let mut camps = CampsBackend::new(SEED, 64);
    run_on(&mut camps, &circ).unwrap();
    assert!((camps.overlap_sq(&sv).unwrap() - 1.0).abs() < 1e-12);

    // Tight bond cap exercises over-cap force_svd inside scoped disentangling sweeps.
    let mut camps_tight = CampsBackend::new(SEED, 4);
    run_on(&mut camps_tight, &circ).unwrap();
    assert!(camps_tight.current_max_bond_dim() <= 4);
    let report = camps_tight.bond_report().unwrap();
    assert!(report.peak <= 4);
    assert!(camps_tight.coset_disentangle_count() > 0 || camps_tight.ofd_count() > 0);
}

fn reconstruct_zyz(alpha: f64, phi: f64, theta: f64, lam: f64) -> [[Complex64; 2]; 2] {
    let phase = Complex64::from_polar(1.0, alpha);
    let prod = matmul(
        &Gate::Rz(phi).matrix_2x2(),
        &matmul(&Gate::Ry(theta).matrix_2x2(), &Gate::Rz(lam).matrix_2x2()),
    );
    [
        [prod[0][0] * phase, prod[0][1] * phase],
        [prod[1][0] * phase, prod[1][1] * phase],
    ]
}

fn negate_2x2(u: [[Complex64; 2]; 2]) -> [[Complex64; 2]; 2] {
    [[-u[0][0], -u[0][1]], [-u[1][0], -u[1][1]]]
}

#[test]
fn zyz_angles_preserves_exact_global_phase_and_cu_matches_statevector() {
    let mut matrices: Vec<(&str, [[Complex64; 2]; 2])> = vec![
        ("id", Gate::Id.matrix_2x2()),
        ("neg_id", negate_2x2(Gate::Id.matrix_2x2())),
        ("x", Gate::X.matrix_2x2()),
        ("neg_x", negate_2x2(Gate::X.matrix_2x2())),
        ("y", Gate::Y.matrix_2x2()),
        ("neg_y", negate_2x2(Gate::Y.matrix_2x2())),
        ("z", Gate::Z.matrix_2x2()),
        ("neg_z", negate_2x2(Gate::Z.matrix_2x2())),
        ("h", Gate::H.matrix_2x2()),
        ("neg_h", negate_2x2(Gate::H.matrix_2x2())),
        ("s", Gate::S.matrix_2x2()),
        ("sdg", Gate::Sdg.matrix_2x2()),
        ("t", Gate::T.matrix_2x2()),
        ("tdg", Gate::Tdg.matrix_2x2()),
    ];
    for theta in [
        -2.0 * PI,
        -1.5 * PI,
        -PI,
        -0.5 * PI,
        0.0,
        0.5 * PI,
        PI,
        1.5 * PI,
        2.0 * PI,
        3.0 * PI,
    ] {
        matrices.push(("rx", Gate::Rx(theta).matrix_2x2()));
        matrices.push(("ry", Gate::Ry(theta).matrix_2x2()));
        matrices.push(("rz", Gate::Rz(theta).matrix_2x2()));
        matrices.push(("p", Gate::P(theta).matrix_2x2()));
    }

    for (label, u) in &matrices {
        let (alpha, phi, theta, lam) = super::disentangle::zyz_angles(u);
        let got = reconstruct_zyz(alpha, phi, theta, lam);
        for r in 0..2 {
            for c in 0..2 {
                let diff = (got[r][c] - u[r][c]).norm();
                assert!(
                    diff < 1e-12,
                    "zyz_angles({label}) entry [{r}][{c}]: got={}, want={}, diff={diff:.3e}",
                    got[r][c],
                    u[r][c]
                );
            }
        }
    }

    let mut rng = ChaCha8Rng::seed_from_u64(0x5EED_C0DE);
    for i in 0..200 {
        let a = rng.random_range(-3.0 * PI..3.0 * PI);
        let p = rng.random_range(-3.0 * PI..3.0 * PI);
        let t = match i % 20 {
            0 => 0.0,
            1 => PI,
            _ => rng.random_range(0.0..PI),
        };
        let l = rng.random_range(-3.0 * PI..3.0 * PI);
        let u = reconstruct_zyz(a, p, t, l);
        let (alpha, phi, theta, lam) = super::disentangle::zyz_angles(&u);
        let got = reconstruct_zyz(alpha, phi, theta, lam);
        for r in 0..2 {
            for c in 0..2 {
                let diff = (got[r][c] - u[r][c]).norm();
                assert!(
                    diff < 1e-12,
                    "random U(2) #{i} entry [{r}][{c}]: got={}, want={}, diff={diff:.3e}",
                    got[r][c],
                    u[r][c]
                );
            }
        }
    }

    // Specific CRz(1.5*PI) and CRz(2.0*PI) regressions against StatevectorBackend.
    let obs2 = vec![
        vec![PauliTerm::x(0)],
        vec![PauliTerm::y(0)],
        vec![PauliTerm::z(0)],
        vec![PauliTerm::x(1)],
        vec![PauliTerm::y(1)],
        vec![PauliTerm::z(1)],
        vec![PauliTerm::x(0), PauliTerm::x(1)],
    ];
    for &(label, theta) in &[("crz_1.5pi", 1.5 * PI), ("crz_2pi", 2.0 * PI)] {
        let mut b = CircuitBuilder::new(2);
        b.h(0).crz(theta, 0, 1);
        let circ = b.build();

        let mut sv = StatevectorBackend::new(SEED);
        run_on(&mut sv, &circ).unwrap();
        let mut camps = CampsBackend::new(SEED, 32);
        run_on(&mut camps, &circ).unwrap();

        let overlap = camps.overlap_sq(&sv).unwrap();
        assert!((overlap - 1.0).abs() < 1e-12, "{label}: overlap={overlap}");
        let sv_exp = sv.pauli_expectations(&obs2).unwrap();
        let camps_exp = camps.pauli_expectations(&obs2).unwrap();
        for (idx, (&a, &e)) in camps_exp.iter().zip(&sv_exp).enumerate() {
            assert!(
                (a - e).abs() < 1e-12,
                "{label} obs[{idx}]: camps={a}, sv={e}"
            );
        }
    }

    // Randomized SU(2) and U(2) controlled-unitary checks vs StatevectorBackend.
    for case in 0..40 {
        let alpha = if case % 2 == 0 {
            0.0
        } else {
            rng.random_range(-PI..PI)
        };
        let phi = rng.random_range(-2.0 * PI..2.0 * PI);
        let theta = match case {
            0 => 0.0,
            1 => PI,
            _ => rng.random_range(0.0..PI),
        };
        let lam = rng.random_range(-2.0 * PI..2.0 * PI);
        let u = reconstruct_zyz(alpha, phi, theta, lam);

        let mut b = CircuitBuilder::new(2);
        b.h(0)
            .ry(rng.random_range(-PI..PI), 1)
            .rz(rng.random_range(-PI..PI), 1)
            .cu(u, 0, 1);
        let circ = b.build();

        let mut sv = StatevectorBackend::new(SEED);
        run_on(&mut sv, &circ).unwrap();
        let mut camps = CampsBackend::new(SEED, 32);
        run_on(&mut camps, &circ).unwrap();

        let overlap = camps.overlap_sq(&sv).unwrap();
        assert!(
            (overlap - 1.0).abs() < 1e-12,
            "random CU case {case}: overlap={overlap}"
        );
        let sv_exp = sv.pauli_expectations(&obs2).unwrap();
        let camps_exp = camps.pauli_expectations(&obs2).unwrap();
        for (idx, (&a, &e)) in camps_exp.iter().zip(&sv_exp).enumerate() {
            assert!(
                (a - e).abs() < 1e-12,
                "random CU case {case} obs[{idx}]: camps={a}, sv={e}"
            );
        }
    }
}

#[test]
fn non_canonical_skewed_site_norms_do_not_trigger_zero_site_shortcuts() {
    // Build U = (I x H) * CPhase(0.6) * (Ry(2.0) x H) so |psi> = U|00> has zero |01>
    // amplitude, coset 0 (identity) strictly maximizes 2-Renyi purity (keeping prefix = I
    // and bond dimension = 2), and skewed non-unitary diagonal ops retain O(1) |11> weight.
    let id2 = Gate::Id.matrix_2x2();
    let h2 = Gate::H.matrix_2x2();
    let ry_h = kron_2x2(&Gate::Ry(2.0).matrix_2x2(), &h2);
    let ih = kron_2x2(&id2, &h2);
    let mut cphase = [[ZERO; 4]; 4];
    cphase[0][0] = ONE;
    cphase[1][1] = ONE;
    cphase[2][2] = ONE;
    cphase[3][3] = Complex64::from_polar(1.0, 0.6);
    let prep_2q = matmul(&ih, &matmul(&cphase, &ry_h));

    let mut prep_circ = Circuit::new(2, 0);
    prep_circ.add_gate(Gate::Fused2q(Box::new(prep_2q)), &[0, 1]);

    // Skew site 0's |1> slice down by 1e-13, then boost site 1's |1> slice by 1e13 (with
    // unit normalization). Because |01> = 0, the physical state is unit-norm with O(1)
    // |11> weight, while site 0 is non-canonical with local w1 / w0 ~ 1e-26 <= ZERO_SITE_TOL_SQ.
    let norm = (1.0f64.cos().powi(2) + (1.0f64.sin() * 0.3f64.sin()).powi(2)).sqrt();
    let inv_norm = 1.0 / norm;
    let skew_q0 = [
        [Complex64::new(inv_norm, 0.0), ZERO],
        [ZERO, Complex64::new(1e-13 * inv_norm, 0.0)],
    ];
    let skew_q1 = [[ONE, ZERO], [ZERO, Complex64::new(1e13, 0.0)]];
    let make_sv_base = || {
        let mut sv = StatevectorBackend::new(SEED);
        run_on(&mut sv, &prep_circ).unwrap();
        sv.apply_1q_matrix(0, &skew_q0).unwrap();
        sv.apply_1q_matrix(1, &skew_q1).unwrap();
        sv
    };
    let sv_base = make_sv_base();
    let mut camps_base = CampsBackend::new(SEED, 32);
    run_on(&mut camps_base, &prep_circ).unwrap();
    camps_base.apply_1q_matrix(0, &skew_q0).unwrap();
    camps_base.apply_1q_matrix(1, &skew_q1).unwrap();

    assert!(
        camps_base.mps.center_site().is_none(),
        "expected non-canonical MPS after skewing both sites"
    );
    assert!(
        camps_base.mps.site_product_vector(0).is_none(),
        "expected entangled bond at site 0"
    );
    assert!(
        camps_base
            .mps
            .is_site_strictly_zero(0, super::disentangle::ZERO_SITE_TOL_SQ),
        "test setup must trigger raw local zero-site check on skewed site 0"
    );
    assert!(
        !camps_base.is_free_zero_site(0),
        "guarded zero-site check must reject non-canonical entangled site"
    );

    let true_p1_q0 = sv_base.qubit_probability(0).unwrap();
    assert!(
        true_p1_q0 > 0.15,
        "expected significant physical |1> weight on q0, got {true_p1_q0}"
    );
    // Conditioning from the 1e13 skew factor amplifies machine-epsilon SVD rounding on
    // the zero |01> component to O(1e-3) in amplitude (O(1e-6) in squared overlap),
    // whereas an unsound zero-site shortcut produces O(0.1) overlap errors.
    let base_overlap = camps_base.overlap_sq(&sv_base).unwrap();
    assert!(
        (base_overlap - 1.0).abs() < 1e-5,
        "base overlap={base_overlap}"
    );

    // 1. Pauli rotations: both X-anchor (OFD) and Z-drop paths on skewed q0.
    for (label, terms) in [
        ("pauli_rot_x_anchor", vec![PauliTerm::x(0), PauliTerm::z(1)]),
        ("pauli_rot_z_drop", vec![PauliTerm::z(0), PauliTerm::x(1)]),
    ] {
        let mut sv = make_sv_base();
        let mut camps = camps_base.clone();
        let mut b = CircuitBuilder::new(2);
        b.pauli_rotation(0.73, &terms);
        let c = b.build();
        for inst in &c.instructions {
            sv.apply(inst).unwrap();
            camps.apply(inst).unwrap();
        }
        let overlap = camps.overlap_sq(&sv).unwrap();
        assert!((overlap - 1.0).abs() < 1e-5, "{label}: overlap={overlap}");
    }

    // 2. Diagonal 1q Kraus: both X-anchor (after H0, CX01 -> Z1 maps to X0 Z1) and
    //    Z-drop (after CX01 -> Z1 maps to Z0 Z1) in apply_diagonal_1q_twisted.
    let diag_op = [[ONE, ZERO], [ZERO, Complex64::new(0.65, 0.25)]];
    for (label, add_h0) in [("diag_kraus_x_anchor", true), ("diag_kraus_z_drop", false)] {
        let mut sv = make_sv_base();
        let mut camps = camps_base.clone();
        if add_h0 {
            let h_inst = crate::circuit::Instruction::Gate {
                gate: Gate::H,
                targets: crate::circuit::SmallVec::from_slice(&[0]),
            };
            sv.apply(&h_inst).unwrap();
            camps.apply(&h_inst).unwrap();
        }
        let cx_inst = crate::circuit::Instruction::Gate {
            gate: Gate::Cx,
            targets: crate::circuit::SmallVec::from_slice(&[0, 1]),
        };
        sv.apply(&cx_inst).unwrap();
        camps.apply(&cx_inst).unwrap();

        sv.apply_1q_matrix(1, &diag_op).unwrap();
        camps.apply_1q_matrix(1, &diag_op).unwrap();
        let overlap = camps.overlap_sq(&sv).unwrap();
        assert!((overlap - 1.0).abs() < 1e-5, "{label}: overlap={overlap}");
    }

    // 3. Direct measurement (measure_z_with_rng): Z-drop on q0 and X-anchor on q1 after H0+CX01.
    let num_trials = 600usize;
    let mut ones_z = 0usize;
    for s in 0..num_trials {
        let mut camps = camps_base.clone();
        let mut rng = ChaCha8Rng::seed_from_u64(1000 + s as u64);
        if camps.measure_z_with_rng(0, &mut rng).unwrap() {
            ones_z += 1;
        }
    }
    let freq_z = ones_z as f64 / num_trials as f64;
    assert!(
        (freq_z - true_p1_q0).abs() < 0.06,
        "measure_z_with_rng Z-drop on skewed q0: got {freq_z:.4}, want {true_p1_q0:.4}"
    );

    // Apply S(1), H(1), H(0), CX(0, 1) so Z1 conjugates to -X0 Y1 (X on skewed site 0,
    // with physical P(q1 = |1>) far from the 0.5 OFD shortcut value).
    let mut sv_hx = make_sv_base();
    let mut camps_hx = camps_base.clone();
    for inst in [
        crate::circuit::Instruction::Gate {
            gate: Gate::S,
            targets: crate::circuit::SmallVec::from_slice(&[1]),
        },
        crate::circuit::Instruction::Gate {
            gate: Gate::H,
            targets: crate::circuit::SmallVec::from_slice(&[1]),
        },
        crate::circuit::Instruction::Gate {
            gate: Gate::H,
            targets: crate::circuit::SmallVec::from_slice(&[0]),
        },
        crate::circuit::Instruction::Gate {
            gate: Gate::Cx,
            targets: crate::circuit::SmallVec::from_slice(&[0, 1]),
        },
    ] {
        sv_hx.apply(&inst).unwrap();
        camps_hx.apply(&inst).unwrap();
    }
    let true_p1_hx_q1 = sv_hx.qubit_probability(1).unwrap();
    assert!(
        (true_p1_hx_q1 - 0.5).abs() > 0.2,
        "expected P(q1=|1>) far from 0.5, got {true_p1_hx_q1}"
    );
    let mut ones_x = 0usize;
    for s in 0..num_trials {
        let mut camps = camps_hx.clone();
        let mut rng = ChaCha8Rng::seed_from_u64(5000 + s as u64);
        if camps.measure_z_with_rng(1, &mut rng).unwrap() {
            ones_x += 1;
        }
    }
    let freq_x = ones_x as f64 / num_trials as f64;
    assert!(
        (freq_x - true_p1_hx_q1).abs() < 0.06,
        "measure_z_with_rng X-anchor on skewed q0: got {freq_x:.4}, want {true_p1_hx_q1:.4}"
    );

    // 4. Sequential sampler (initial_zero_sites + sample_one_shot): both base and H0+CX01.
    let num_shots = 2000usize;
    let seq_base = camps_base
        .sample_basis_states_sequential(num_shots, SEED)
        .unwrap();
    let seq_p1_q0 =
        (0..num_shots).filter(|&s| seq_base.bit(s, 0)).count() as f64 / num_shots as f64;
    assert!(
        (seq_p1_q0 - true_p1_q0).abs() < 0.04,
        "sequential sampler on skewed base q0: got {seq_p1_q0:.4}, want {true_p1_q0:.4}"
    );

    let seq_hx = camps_hx
        .sample_basis_states_sequential(num_shots, SEED)
        .unwrap();
    let seq_p1_hx_q1 =
        (0..num_shots).filter(|&s| seq_hx.bit(s, 1)).count() as f64 / num_shots as f64;
    assert!(
        (seq_p1_hx_q1 - true_p1_hx_q1).abs() < 0.04,
        "sequential sampler on skewed H0+CX01 q1: got {seq_p1_hx_q1:.4}, want {true_p1_hx_q1:.4}"
    );
}
