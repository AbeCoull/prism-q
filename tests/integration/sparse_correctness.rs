//! Cross-backend correctness for `SparseBackend` against the statevector
//! reference and the unfused apply loop, across nine circuit families at
//! sizes up to 12q.

use crate::common;

use common::{SEED, SPARSE_EPS, assert_backend_matches_sv, assert_fused_matches_unfused};
use prism_q::backend::Backend;
use prism_q::backend::sparse::SparseBackend;
use prism_q::backend::statevector::StatevectorBackend;
use prism_q::circuit::Circuit;
use prism_q::gates::Gate;
use prism_q::sim::Exactness;
use prism_q::{PauliTerm, circuits, sim};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

fn check_sv_cross(label: &str, circuit: &Circuit) {
    let mut backend = SparseBackend::new(SEED);
    assert_backend_matches_sv(&mut backend, circuit, SPARSE_EPS, label);
}

fn check_fused_vs_unfused(label: &str, circuit: &Circuit) {
    assert_fused_matches_unfused(|| SparseBackend::new(SEED), circuit, SPARSE_EPS, label);
}

// ===== qft =====

#[test]
fn sparse_qft_12q_sv() {
    check_sv_cross("qft 12q sv", &circuits::qft_circuit(12));
}

#[test]
fn sparse_qft_12q_fused() {
    check_fused_vs_unfused("qft 12q fused", &circuits::qft_circuit(12));
}

// ===== random =====

#[test]
fn sparse_random_12q_sv() {
    check_sv_cross("random 12q d10 sv", &circuits::random_circuit(12, 10, SEED));
}

#[test]
fn sparse_random_12q_fused() {
    check_fused_vs_unfused(
        "random 12q d10 fused",
        &circuits::random_circuit(12, 10, SEED),
    );
}

// ===== hardware_efficient_ansatz =====

#[test]
fn sparse_hea_12q_sv() {
    check_sv_cross(
        "hea 12q l3 sv",
        &circuits::hardware_efficient_ansatz(12, 3, SEED),
    );
}

#[test]
fn sparse_hea_12q_fused() {
    check_fused_vs_unfused(
        "hea 12q l3 fused",
        &circuits::hardware_efficient_ansatz(12, 3, SEED),
    );
}

// ===== ghz =====

#[test]
fn sparse_ghz_12q_sv() {
    check_sv_cross("ghz 12q sv", &circuits::ghz_circuit(12));
}

#[test]
fn sparse_ghz_12q_fused() {
    check_fused_vs_unfused("ghz 12q fused", &circuits::ghz_circuit(12));
}

// ===== qaoa =====

#[test]
fn sparse_qaoa_12q_sv() {
    check_sv_cross("qaoa 12q l3 sv", &circuits::qaoa_circuit(12, 3, SEED));
}

#[test]
fn sparse_qaoa_12q_fused() {
    check_fused_vs_unfused("qaoa 12q l3 fused", &circuits::qaoa_circuit(12, 3, SEED));
}

// ===== clifford_heavy =====

#[test]
fn sparse_clifford_8q_sv() {
    check_sv_cross(
        "clifford_heavy 8q d10 sv",
        &circuits::clifford_heavy_circuit(8, 10, SEED),
    );
}

#[test]
fn sparse_clifford_12q_fused() {
    check_fused_vs_unfused(
        "clifford_heavy 12q d10 fused",
        &circuits::clifford_heavy_circuit(12, 10, SEED),
    );
}

// ===== phase_estimation =====

#[test]
fn sparse_qpe_12q_fused() {
    check_fused_vs_unfused("qpe 12q fused", &circuits::phase_estimation_circuit(12));
}

// ===== cz_chain =====

#[test]
fn sparse_cz_chain_12q_fused() {
    check_fused_vs_unfused(
        "cz_chain 12q d5 fused",
        &circuits::cz_chain_circuit(12, 5, SEED),
    );
}

// ===== monomial fused 4x4 =====

// Interference layers after the fused block make the final probabilities
// sensitive to every monomial phase, not just the permutation.
fn monomial_rich_circuit(n: usize) -> Circuit {
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(prism_q::gates::Gate::H, &[q]);
    }
    c.add_barrier(&(0..n).collect::<Vec<_>>());
    for pair in 0..(n / 2) {
        let a = 2 * pair;
        let b = a + 1;
        c.add_gate(prism_q::gates::Gate::S, &[a]);
        c.add_gate(prism_q::gates::Gate::Cx, &[a, b]);
        c.add_gate(prism_q::gates::Gate::Z, &[b]);
        c.add_gate(prism_q::gates::Gate::X, &[a]);
        c.add_gate(prism_q::gates::Gate::Cx, &[b, a]);
    }
    c.add_barrier(&(0..n).collect::<Vec<_>>());
    for q in 0..n {
        c.add_gate(prism_q::gates::Gate::H, &[q]);
    }
    c
}

#[test]
fn sparse_monomial_2q_12q_sv() {
    check_sv_cross("monomial 2q 12q sv", &monomial_rich_circuit(12));
}

#[test]
fn sparse_monomial_2q_12q_fused() {
    check_fused_vs_unfused("monomial 2q 12q fused", &monomial_rich_circuit(12));
}

// The smallest amplitude of this product layer is about 2.5e-11, far below 1 but far above
// roundoff, so a sound threshold keeps every entry and the run matches amplitude for amplitude.
#[test]
fn sparse_keeps_small_real_amplitudes_at_18q() {
    let n = 18;
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::Ry(0.2 + 0.05 * q as f64), &[q]);
    }
    for q in 0..n - 1 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    let mut sparse = SparseBackend::new(SEED);
    sim::run_on(&mut sparse, &c).unwrap();
    let mut sv = StatevectorBackend::new(SEED);
    sim::run_on(&mut sv, &c).unwrap();
    let actual = sparse.export_statevector().unwrap();
    let expected = sv.export_statevector().unwrap();
    let worst = actual
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).norm())
        .fold(0.0, f64::max);
    assert!(worst < 1e-13, "worst amplitude error {worst:e}");
    assert_eq!(sparse.exactness(), Exactness::Exact);
}

// ===== permutation, diagonal and branching gates mixed =====

fn random_mixed_gate(c: &mut Circuit, rng: &mut ChaCha8Rng) {
    let n = c.num_qubits;
    let mut picks: Vec<usize> = (0..n).collect();
    for i in 0..3 {
        let j = rng.random_range(i..n);
        picks.swap(i, j);
    }
    let (a, b, t) = (picks[0], picks[1], picks[2]);
    let theta = rng.random_range(0.1..3.0);
    match rng.random_range(0..18) {
        0 => c.add_gate(Gate::X, &[a]),
        1 => c.add_gate(Gate::Y, &[a]),
        2 | 3 => c.add_gate(Gate::Cx, &[a, b]),
        4 => c.add_gate(Gate::Swap, &[a, b]),
        5 | 6 => c.add_gate(Gate::mcu(Gate::X.matrix_2x2(), 2), &[a, b, t]),
        7 => c.add_gate(Gate::mcu(Gate::Y.matrix_2x2(), 2), &[a, b, t]),
        8 => c.add_gate(Gate::Cu(Box::new(Gate::Y.matrix_2x2())), &[a, b]),
        9 => c.add_pauli_rotation(
            std::f64::consts::PI,
            &[PauliTerm::x(a), PauliTerm::y(b), PauliTerm::z(t)],
        ),
        10 => c.add_gate(Gate::Fused2q(Box::new(Gate::Cx.matrix_4x4())), &[a, b]),
        11 => c.add_gate(Gate::Rz(theta), &[a]),
        12 => c.add_gate(Gate::Cz, &[a, b]),
        13 => c.add_gate(Gate::Rzz(theta), &[a, b]),
        14 => c.add_gate(Gate::mcu(Gate::Rz(theta).matrix_2x2(), 2), &[a, b, t]),
        15 => c.add_gate(Gate::Ry(theta), &[a]),
        16 => c.add_gate(Gate::Cu(Box::new(Gate::Rx(theta).matrix_2x2())), &[a, b]),
        _ => c.add_pauli_rotation(theta, &[PauliTerm::x(a), PauliTerm::y(b)]),
    }
}

fn assert_amplitudes_match_sv(label: &str, circuit: &Circuit, seed: u64) {
    let mut sparse = SparseBackend::new(seed);
    sim::run_on(&mut sparse, circuit).unwrap();
    let mut sv = StatevectorBackend::new(seed);
    sim::run_on(&mut sv, circuit).unwrap();
    assert_eq!(
        sparse.classical_results(),
        sv.classical_results(),
        "{label}: classical bits"
    );
    let got = sparse.export_statevector().unwrap();
    let want = sv.export_statevector().unwrap();
    for (idx, (g, w)) in got.iter().zip(&want).enumerate() {
        assert!((g - w).norm() < 1e-10, "{label} amp[{idx}]: {g} vs {w}");
    }
}

#[test]
fn sparse_mixed_permutation_diagonal_branching_8q_sv() {
    for seed in 0..40 {
        let mut rng = ChaCha8Rng::seed_from_u64(SEED + seed);
        let mut c = Circuit::new(8, 0);
        for _ in 0..80 {
            random_mixed_gate(&mut c, &mut rng);
        }
        assert_amplitudes_match_sv(&format!("mixed seed {seed}"), &c, SEED);
    }
}

#[test]
fn sparse_mixed_measure_reset_6q_sv() {
    for seed in 0..40 {
        let mut rng = ChaCha8Rng::seed_from_u64(SEED + seed);
        let mut c = Circuit::new(6, 8);
        for bit in 0..8 {
            for _ in 0..12 {
                random_mixed_gate(&mut c, &mut rng);
            }
            c.add_gate(Gate::Cx, &[bit % 6, (bit + 1) % 6]);
            c.add_measure(bit % 6, bit);
            c.add_gate(Gate::Swap, &[bit % 6, (bit + 2) % 6]);
            c.add_reset((bit + 3) % 6);
        }
        assert_amplitudes_match_sv(&format!("dynamic seed {seed}"), &c, SEED + seed);
    }
}

// 2^17 entries, past the floors of the parallel scale, branch and query paths.
#[test]
fn sparse_mixed_large_support_17q_sv() {
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    let mut c = Circuit::new(17, 2);
    for q in 0..17 {
        c.add_gate(Gate::Ry(0.9 + 0.05 * q as f64), &[q]);
    }
    for _ in 0..60 {
        random_mixed_gate(&mut c, &mut rng);
    }
    c.add_gate(Gate::Cx, &[3, 9]);
    c.add_measure(9, 0);
    c.add_gate(Gate::X, &[9]);
    c.add_reset(4);
    c.add_measure(2, 1);
    assert_amplitudes_match_sv("large support", &c, SEED);
}
