use std::f64::consts::FRAC_PI_2;

use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::forward::build_layers;
use super::solver::anticommuting_clique_spectral_bound;
use super::*;
use crate::CircuitBuilder;
use crate::backend::Backend;
use crate::backend::density_matrix::DensityMatrixBackend;
use crate::backend::mps::MpsBackend;
use crate::backend::statevector::StatevectorBackend;
use crate::circuit::noise::NoiseModel;
use crate::circuit::{Circuit, Instruction, smallvec};
use crate::engines::unified_pauli::sum::{InlinePauli, SpdKey};
use crate::pauli::PauliTerm;
use crate::sim::noise::apply_noise_event_dm;

fn build_kicked_ising_grid(
    rows: usize,
    cols: usize,
    depth: usize,
    rx_angle: f64,
    rzz_angle: f64,
    rz_crosstalk: f64,
) -> Circuit {
    let n = rows * cols;
    let mut b = CircuitBuilder::new(n);
    for d in 0..depth {
        for q in 0..n {
            b.rx(rx_angle, q);
            if rz_crosstalk != 0.0 {
                let sign = if (q + d) % 2 == 0 { 1.0 } else { -0.7 };
                b.rz(rz_crosstalk * sign, q);
            }
        }
        // Horizontal edges
        for r in 0..rows {
            let start = d % 2;
            let mut c = start;
            while c + 1 < cols {
                let u = r * cols + c;
                let v = u + 1;
                b.rzz(rzz_angle, u, v);
                c += 2;
            }
        }
        // Vertical edges
        for c in 0..cols {
            let start = d % 2;
            let mut r = start;
            while r + 1 < rows {
                let u = r * cols + c;
                let v = u + cols;
                b.rzz(rzz_angle, u, v);
                r += 2;
            }
        }
    }
    b.build()
}

fn exact_sv_expectation(circuit: &Circuit, obs: &[PauliTerm]) -> f64 {
    let mut sv = StatevectorBackend::new(42);
    sv.init(circuit.num_qubits, circuit.num_classical_bits)
        .unwrap();
    for inst in &circuit.instructions {
        sv.apply(inst).unwrap();
    }
    sv.pauli_expectations(&[obs.to_vec()]).unwrap()[0]
}

fn standalone_mps_expectation(circuit: &Circuit, obs: &[PauliTerm], chi: usize) -> f64 {
    let mut mps = MpsBackend::new(42, chi);
    mps.init(circuit.num_qubits, 0).unwrap();
    for inst in &circuit.instructions {
        mps.apply(inst).unwrap();
    }
    mps.pauli_expectations(&[obs.to_vec()]).unwrap()[0]
}

fn exact_dm_expectation(circuit: &Circuit, noise: &NoiseModel, obs: &[PauliTerm]) -> f64 {
    let mut dm = DensityMatrixBackend::new(42);
    dm.init(circuit.num_qubits, circuit.num_classical_bits)
        .unwrap();
    for (idx, inst) in circuit.instructions.iter().enumerate() {
        dm.apply(inst).unwrap();
        for event in noise.after_gate.get(idx).into_iter().flatten() {
            apply_noise_event_dm(&mut dm, event);
        }
    }
    dm.pauli_expectations(&[obs.to_vec()]).unwrap()[0]
}

#[test]
fn exact_telescoping_when_either_side_is_exact() {
    let circuit = build_kicked_ising_grid(3, 3, 4, 0.45, 0.55, 0.12);
    let obs = [PauliTerm::z(4)];
    let exact = exact_sv_expectation(&circuit, &obs);

    // Case 1: exact forward MPS (high bond dim), aggressively truncated backward (budget=2).
    let res_exact_fwd = run_primal_dual_observable(
        &circuit,
        &obs,
        PrimalDualOptions {
            forward_max_bond_dim: 64,
            backward_max_terms: 2,
            mode: PrimalDualMode::Deterministic,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        (res_exact_fwd.value - exact).abs() < 1e-11,
        "exact forward should recover exact expectation regardless of backward truncation: \
         got {}, exact {}, standalone_bwd {}",
        res_exact_fwd.value,
        exact,
        res_exact_fwd.standalone_backward_value
    );
    assert!(
        res_exact_fwd.certified_error_bound.unwrap() < 1e-11,
        "exact forward should certify zero residual bound, got {:?}",
        res_exact_fwd.certified_error_bound
    );

    // Case 2: product state forward MPS (bond=1), exact backward (large budget).
    let res_exact_bwd = run_primal_dual_observable(
        &circuit,
        &obs,
        PrimalDualOptions {
            forward_max_bond_dim: 1,
            backward_max_terms: 100_000,
            mode: PrimalDualMode::Deterministic,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        (res_exact_bwd.value - exact).abs() < 1e-11,
        "exact backward should recover exact expectation even with bond-1 forward guide: \
         got {}, exact {}, forward_layers_run {}",
        res_exact_bwd.value,
        exact,
        res_exact_bwd.forward_layers_run
    );
    assert_eq!(res_exact_bwd.certified_error_bound.unwrap(), 0.0);
}

#[test]
fn second_order_error_reduction_and_sound_clique_certificate() {
    // 4x3 = 12-qubit 2D kicked-Ising circuit with coherent Rz crosstalk.
    let circuit = build_kicked_ising_grid(3, 4, 6, 0.35, 0.42, 0.08);
    let obs = [PauliTerm::z(5)];
    let exact = exact_sv_expectation(&circuit, &obs);

    // Intentionally constrain BOTH sides so standalone MPS and standalone SPD both incur
    // noticeable first-order bias.
    let res = run_primal_dual_observable(
        &circuit,
        &obs,
        PrimalDualOptions {
            forward_max_bond_dim: 4,
            backward_max_terms: 24,
            mode: PrimalDualMode::Deterministic,
            ..Default::default()
        },
    )
    .unwrap();

    let err_pd = (res.value - exact).abs();
    let err_fwd = (standalone_mps_expectation(&circuit, &obs, 4) - exact).abs();
    let err_bwd = (res.standalone_backward_value - exact).abs();
    let cert = res.certified_error_bound.unwrap();
    let naive = res.naive_l1_error_bound.unwrap();

    assert!(
        err_pd <= cert + 1e-12,
        "certified bound violated: err={err_pd}, cert={cert}"
    );
    assert!(
        cert <= naive + 1e-12,
        "Clifford-clique bound must not exceed naive L1 bound: cert={cert}, naive={naive}"
    );
    assert!(
        err_pd < err_fwd.min(err_bwd),
        "primal-dual should beat both standalone solvers: err_pd={err_pd}, \
         err_fwd={err_fwd}, err_bwd={err_bwd}"
    );
}

#[test]
fn martingale_dgmc_is_unbiased_and_reduces_error() {
    let circuit = build_kicked_ising_grid(3, 4, 6, 0.38, 0.45, 0.10);
    let obs = [PauliTerm::z(5)];
    let exact = exact_sv_expectation(&circuit, &obs);

    let res = run_primal_dual_observable(
        &circuit,
        &obs,
        PrimalDualOptions {
            forward_max_bond_dim: 4,
            backward_max_terms: 24,
            mode: PrimalDualMode::Martingale {
                num_trajectories: 400,
                core_fraction: 0.75,
                seed: 42,
            },
            ..Default::default()
        },
    )
    .unwrap();

    let err = (res.value - exact).abs();
    let se = res.std_error.unwrap();
    assert!(res.used_martingale);
    assert!(
        err < 4.0 * se + 1e-12,
        "unbiased DGMC estimate fell outside 4 sigma: val={}, exact={}, err={err}, se={se}",
        res.value,
        exact
    );
    let err_fwd = (res.standalone_forward_value.unwrap() - exact).abs();
    let err_bwd = (res.standalone_backward_value - exact).abs();
    assert!(
        err < err_fwd.min(err_bwd),
        "DGMC should strictly beat both biased standalones: err={err}, fwd={err_fwd}, bwd={err_bwd}"
    );
}

#[test]
fn adaptive_mode_uses_fast_path_when_certified_and_escalates_otherwise() {
    let circuit = build_kicked_ising_grid(3, 3, 4, 0.3, 0.35, 0.05);
    let obs = [PauliTerm::z(4)];
    let exact = exact_sv_expectation(&circuit, &obs);

    // Generous tolerance + modest bond dim: deterministic certificate succeeds with zero samples.
    let fast = run_primal_dual_observable(
        &circuit,
        &obs,
        PrimalDualOptions {
            forward_max_bond_dim: 32,
            backward_max_terms: 16,
            mode: PrimalDualMode::Adaptive {
                target_error: 0.05,
                num_trajectories: 64,
                core_fraction: 0.75,
                seed: 42,
            },
            ..Default::default()
        },
    )
    .unwrap();
    assert!(!fast.used_martingale);
    assert!((fast.value - exact).abs() <= fast.certified_error_bound.unwrap() + 1e-12);

    // Tight tolerance + tiny bond dim: triggers automatic DGMC escalation.
    let escalated = run_primal_dual_observable(
        &circuit,
        &obs,
        PrimalDualOptions {
            forward_max_bond_dim: 2,
            backward_max_terms: 12,
            mode: PrimalDualMode::Adaptive {
                target_error: 1e-4,
                num_trajectories: 200,
                core_fraction: 0.75,
                seed: 42,
            },
            ..Default::default()
        },
    )
    .unwrap();
    assert!(escalated.used_martingale);
    assert!((escalated.value - exact).abs() < 4.0 * escalated.std_error.unwrap() + 1e-12);
}

#[test]
fn noisy_amplitude_damping_and_crosstalk_matches_exact_density_matrix() {
    let circuit = build_kicked_ising_grid(2, 4, 4, 0.4, 0.45, 0.08);
    let noise = NoiseModel::with_amplitude_damping(&circuit, 0.04);
    let obs = [PauliTerm::z(3)];
    let exact = exact_dm_expectation(&circuit, &noise, &obs);

    // Exact MPO forward guide + aggressive backward truncation should recover exact DM value.
    let det = run_primal_dual_noisy_observable(
        &circuit,
        &noise,
        &obs,
        PrimalDualOptions {
            forward_max_bond_dim: 64,
            backward_max_terms: 8,
            mode: PrimalDualMode::Deterministic,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        (det.value - exact).abs() < 1e-6,
        "noisy primal-dual with high-bond MPO should match exact DM: got {}, exact {}, bwd {}",
        det.value,
        exact,
        det.standalone_backward_value
    );

    // Low-bond MPO + unbiased DGMC should also stay unbiased against exact DM.
    let mc = run_primal_dual_noisy_observable(
        &circuit,
        &noise,
        &obs,
        PrimalDualOptions {
            forward_max_bond_dim: 6,
            backward_max_terms: 16,
            mode: PrimalDualMode::Martingale {
                num_trajectories: 250,
                core_fraction: 0.75,
                seed: 42,
            },
            ..Default::default()
        },
    )
    .unwrap();
    let err = (mc.value - exact).abs();
    let se = mc.std_error.unwrap();
    assert!(
        err < 4.0 * se + 1e-12,
        "noisy DGMC outside 4 sigma: got {}, exact {}, se={se}",
        mc.value,
        exact
    );
}

#[test]
fn crn_differential_query_collapses_variance_on_small_perturbation() {
    let base = build_kicked_ising_grid(3, 3, 5, 0.38, 0.44, 0.08);
    let perturbed = build_kicked_ising_grid(3, 3, 5, 0.38, 0.44, 0.085);
    let obs = [PauliTerm::z(4)];

    let exact_diff = exact_sv_expectation(&perturbed, &obs) - exact_sv_expectation(&base, &obs);

    let res = run_primal_dual_differential(
        &base,
        None,
        &perturbed,
        None,
        &obs,
        PrimalDualOptions {
            forward_max_bond_dim: 4,
            backward_max_terms: 20,
            mode: PrimalDualMode::Martingale {
                num_trajectories: 250,
                core_fraction: 0.70,
                seed: 42,
            },
            ..Default::default()
        },
    )
    .unwrap();

    let err = (res.diff - exact_diff).abs();
    let se = res.diff_std_error.unwrap();
    let vr = res.crn_variance_reduction.unwrap();
    assert!(
        err < 4.0 * se + 1e-12,
        "CRN differential outside 4 sigma: got {}, exact {}, se={se}",
        res.diff,
        exact_diff
    );
    assert!(
        vr > 5.0,
        "expected substantial CRN variance reduction on small perturbation, got {vr}x \
         (coupled_se={se}, uncoupled_se={:?})",
        res.uncoupled_std_error
    );
}

#[test]
fn noisy_differential_crn_collapses_variance_and_matches_exact_dm() {
    let circuit = build_kicked_ising_grid(2, 4, 4, 0.38, 0.44, 0.08);
    let noise_a = NoiseModel::with_amplitude_damping(&circuit, 0.015);
    let noise_b = NoiseModel::with_amplitude_damping(&circuit, 0.018);
    let obs = [PauliTerm::z(3)];

    let exact_a = exact_dm_expectation(&circuit, &noise_a, &obs);
    let exact_b = exact_dm_expectation(&circuit, &noise_b, &obs);
    let exact_diff = exact_b - exact_a;

    let res = run_primal_dual_differential(
        &circuit,
        Some(&noise_a),
        &circuit,
        Some(&noise_b),
        &obs,
        PrimalDualOptions {
            forward_max_bond_dim: 4,
            backward_max_terms: 16,
            mode: PrimalDualMode::Martingale {
                num_trajectories: 250,
                core_fraction: 0.70,
                seed: 42,
            },
            ..Default::default()
        },
    )
    .unwrap();

    let err = (res.diff - exact_diff).abs();
    let se = res.diff_std_error.unwrap();
    let vr = res.crn_variance_reduction.unwrap();
    assert!(
        err < 4.0 * se + 1e-12,
        "noisy CRN differential outside 4 sigma: got {}, exact {}, se={se}",
        res.diff,
        exact_diff
    );
    assert!(
        vr > 3.0,
        "expected CRN variance reduction > 3x on noisy perturbation, got {vr}x"
    );
}

#[test]
fn sixteen_qubit_2d_kicked_ising_order_of_magnitude_gain() {
    let circuit = build_kicked_ising_grid(4, 4, 5, 0.35, 0.42, 0.08);
    let obs = [PauliTerm::z(5)];
    let exact = exact_sv_expectation(&circuit, &obs);

    let det = run_primal_dual_observable(
        &circuit,
        &obs,
        PrimalDualOptions {
            forward_max_bond_dim: 8,
            backward_max_terms: 64,
            mode: PrimalDualMode::Deterministic,
            ..Default::default()
        },
    )
    .unwrap();
    let mc = run_primal_dual_observable(
        &circuit,
        &obs,
        PrimalDualOptions {
            forward_max_bond_dim: 8,
            backward_max_terms: 64,
            mode: PrimalDualMode::Martingale {
                num_trajectories: 200,
                core_fraction: 0.75,
                seed: 42,
            },
            ..Default::default()
        },
    )
    .unwrap();

    let err_fwd = (mc.standalone_forward_value.unwrap() - exact).abs();
    let err_bwd = (det.standalone_backward_value - exact).abs();
    let err_det = (det.value - exact).abs();
    let err_mc = (mc.value - exact).abs();
    let cert = det.certified_error_bound.unwrap();
    let naive = det.naive_l1_error_bound.unwrap();
    let se = mc.std_error.unwrap();

    assert!(err_det <= cert + 1e-12);
    assert!(cert < naive);
    assert!(
        err_det * 100.0 < err_fwd.min(err_bwd),
        "expected >100x error reduction from B' defect cancellation: \
         err_det={err_det}, err_fwd={err_fwd}, err_bwd={err_bwd}"
    );
    assert!(err_mc < 4.0 * se + 1e-12);
}

#[test]
fn clique_spectral_bound_is_sound_against_exact_matrix_norm() {
    use num_complex::Complex64;

    let n = 6usize;
    let dim = 1usize << n;
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let mut strict_tightening_count = 0usize;

    for _trial in 0..20 {
        let mut terms: Vec<(InlinePauli<1>, f64)> = Vec::new();
        let mut used = std::collections::HashSet::new();
        while terms.len() < 32 {
            let x = rng.random::<u64>() & ((1u64 << n) - 1);
            let z = rng.random::<u64>() & ((1u64 << n) - 1);
            if used.insert((x, z)) {
                let c = rng.random::<f64>() * 2.0 - 1.0;
                terms.push((InlinePauli::<1>::from_words(&[x], &[z]), c));
            }
        }

        let (clique_bound, l1_bound) = anticommuting_clique_spectral_bound(&terms);
        assert!(clique_bound <= l1_bound + 1e-12);
        if clique_bound < l1_bound - 1e-6 {
            strict_tightening_count += 1;
        }

        // Assemble exact Hermitian matrix H = sum_k c_k P(x_k, z_k).
        let mut mat = vec![Complex64::new(0.0, 0.0); dim * dim];
        for (key, coeff) in &terms {
            let x = key.x()[0] as usize;
            let z = key.z()[0] as usize;
            let num_y = (x & z).count_ones();
            let phase = match num_y & 3 {
                0 => Complex64::new(1.0, 0.0),
                1 => Complex64::new(0.0, 1.0),
                2 => Complex64::new(-1.0, 0.0),
                3 => Complex64::new(0.0, -1.0),
                _ => unreachable!(),
            };
            for col in 0..dim {
                let row = col ^ x;
                let z_sign = if (col & z).count_ones() & 1 == 1 {
                    -1.0
                } else {
                    1.0
                };
                mat[row * dim + col] += phase * (*coeff * z_sign);
            }
        }

        // Power iteration on H^2 from multiple random vectors to find ||H||_inf accurately.
        let mut max_norm = 0.0f64;
        for _start in 0..4 {
            let mut v: Vec<Complex64> = (0..dim)
                .map(|_| Complex64::new(rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5))
                .collect();
            let mut w = vec![Complex64::new(0.0, 0.0); dim];
            let mut w2 = vec![Complex64::new(0.0, 0.0); dim];
            for _iter in 0..40 {
                let norm = v.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
                for z in &mut v {
                    *z /= norm;
                }
                for r in 0..dim {
                    let mut acc = Complex64::new(0.0, 0.0);
                    for c in 0..dim {
                        acc += mat[r * dim + c] * v[c];
                    }
                    w[r] = acc;
                }
                let rayleigh = w.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
                max_norm = max_norm.max(rayleigh);
                for r in 0..dim {
                    let mut acc = Complex64::new(0.0, 0.0);
                    for c in 0..dim {
                        acc += mat[r * dim + c] * w[c];
                    }
                    w2[r] = acc;
                }
                std::mem::swap(&mut v, &mut w2);
            }
        }

        assert!(
            max_norm <= clique_bound + 1e-9,
            "clique spectral bound violated: exact_norm={max_norm}, clique={clique_bound}, l1={l1_bound}"
        );
    }
    assert_eq!(strict_tightening_count, 20);
}

#[test]
fn mps_truncation_angle_soundly_bounds_exact_trace_distance_per_layer() {
    let circuit = build_kicked_ising_grid(3, 4, 5, 0.45, 0.55, 0.12);
    let (layers, _) = build_layers(&circuit, None, "primal_dual").unwrap();

    for bond_dim in [2usize, 4] {
        let mut sv = StatevectorBackend::new(42);
        sv.init(circuit.num_qubits, 0).unwrap();
        let mut mps = MpsBackend::new(42, bond_dim);
        mps.init(circuit.num_qubits, 0).unwrap();

        for (layer_idx, layer) in layers.iter().enumerate() {
            for step in &layer.steps {
                sv.apply(&step.forward_inst).unwrap();
                mps.apply(&step.forward_inst).unwrap();
            }
            let exact_sv = sv.export_statevector().unwrap();
            let approx_sv = mps.export_statevector().unwrap();
            let mut overlap = num_complex::Complex64::new(0.0, 0.0);
            let mut norm_sq = 0.0;
            for (a, b) in exact_sv.iter().zip(&approx_sv) {
                overlap += a.conj() * b;
                norm_sq += b.norm_sqr();
            }
            let inv_norm = 1.0 / norm_sq.sqrt();
            let phase = if overlap.norm() > 1e-15 {
                overlap.conj() / overlap.norm()
            } else {
                num_complex::Complex64::new(1.0, 0.0)
            };
            // Phase-aligned L2 chord distance avoids sqrt(1 - fid^2) cancellation near fid = 1.
            let l2_sq: f64 = exact_sv
                .iter()
                .zip(&approx_sv)
                .map(|(a, b)| (*a - *b * inv_norm * phase).norm_sqr())
                .sum();
            let chord = l2_sq.sqrt();
            let exact_td = chord * (1.0 - 0.25 * l2_sq).max(0.0).sqrt();
            let bound_td = 2.0 * mps.truncation_angle().min(FRAC_PI_2).sin();
            assert!(
                exact_td <= bound_td + 1e-10,
                "layer {layer_idx} (bond={bond_dim}): exact_td={exact_td} exceeded \
                 Fubini-Study bound={bound_td}"
            );
        }
    }
}

#[test]
fn ten_thousand_trajectory_zero_bias_hypothesis_test() {
    // Deliberately heavy truncation on BOTH sides so deterministic B' has large bias.
    let circuit = build_kicked_ising_grid(3, 3, 5, 0.55, 0.65, 0.15);
    let obs = [PauliTerm::z(4)];
    let exact = exact_sv_expectation(&circuit, &obs);

    let det = run_primal_dual_observable(
        &circuit,
        &obs,
        PrimalDualOptions {
            forward_max_bond_dim: 2,
            backward_max_terms: 10,
            mode: PrimalDualMode::Deterministic,
            ..Default::default()
        },
    )
    .unwrap();
    let det_bias = (det.value - exact).abs();
    assert!(
        det_bias > 5e-3,
        "test setup needs measurable deterministic bias to challenge DGMC, got {det_bias}"
    );

    // Verify Systematic sampling removes deterministic bias to well below 3.5 sigma.
    let mc_sys = run_primal_dual_observable(
        &circuit,
        &obs,
        PrimalDualOptions {
            forward_max_bond_dim: 2,
            backward_max_terms: 10,
            mode: PrimalDualMode::Martingale {
                num_trajectories: 10_000,
                core_fraction: 0.60,
                seed: 42,
            },
            ..Default::default()
        },
    )
    .unwrap();
    let z_sys = (mc_sys.value - exact).abs() / mc_sys.std_error.unwrap();
    assert!(
        mc_sys.std_error.unwrap() * 3.0 < det_bias,
        "10k trajectories should resolve far below deterministic bias: se={:?}, det_bias={det_bias}",
        mc_sys.std_error
    );
    assert!(
        z_sys < 3.5,
        "Systematic DGMC showed statistically significant bias: z={z_sys}, \
         mean={}, exact={}, se={:?}, det_bias={det_bias}",
        mc_sys.value,
        exact,
        mc_sys.std_error
    );

    // Also verify HashBernoulli sampling (used in CRN differential) has exact zero bias.
    let diff_self = run_primal_dual_differential(
        &circuit,
        None,
        &circuit,
        None,
        &obs,
        PrimalDualOptions {
            forward_max_bond_dim: 2,
            backward_max_terms: 10,
            mode: PrimalDualMode::Martingale {
                num_trajectories: 8_000,
                core_fraction: 0.60,
                seed: 77,
            },
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(diff_self.diff, 0.0);
    let hb_err = (diff_self.base_value - exact).abs();
    let hb_se = diff_self.uncoupled_std_error.unwrap() / std::f64::consts::SQRT_2;
    let z_hb = hb_err / hb_se.max(1e-15);
    assert!(
        z_hb < 3.5,
        "HashBernoulli DGMC showed statistically significant bias: z={z_hb}, \
         hb_err={hb_err}, hb_se={hb_se}, det_bias={det_bias}"
    );
}

#[test]
fn non_unital_reset_and_kraus2q_exact_telescoping() {
    use crate::circuit::noise::{NoiseChannel, NoiseEvent};
    use num_complex::Complex64;

    let mut b = CircuitBuilder::new(6);
    for q in 0..6 {
        b.rx(0.5, q);
    }
    for q in 0..5 {
        b.rzz(0.6, q, q + 1);
    }
    b.reset(2);
    for q in 0..6 {
        b.ry(0.4, q);
    }
    for q in (0..5).step_by(2) {
        b.rzz(0.55, q, q + 1);
    }
    let circuit = b.build();

    let p = 0.05_f64;
    let diag = |scale: f64, signs: [f64; 4]| {
        let mut m = [[Complex64::new(0.0, 0.0); 4]; 4];
        for (t, sign) in signs.iter().enumerate() {
            m[t][t] = Complex64::new(scale * sign, 0.0);
        }
        m
    };
    let zz_kraus = NoiseChannel::Kraus2q {
        kraus: vec![
            diag((1.0 - p).sqrt(), [1.0, 1.0, 1.0, 1.0]),
            diag(p.sqrt(), [1.0, -1.0, -1.0, 1.0]),
        ],
    };

    let mut noise = NoiseModel::noiseless_for(&circuit);
    for (idx, inst) in circuit.instructions.iter().enumerate() {
        if let Instruction::Gate { targets, .. } = inst {
            if targets.len() == 2 {
                noise.after_gate[idx].push(NoiseEvent {
                    channel: zz_kraus.clone(),
                    qubits: smallvec![targets[0], targets[1]],
                });
            } else if targets.len() == 1 {
                noise.after_gate[idx].push(NoiseEvent {
                    channel: NoiseChannel::AmplitudeDamping { gamma: 0.05 },
                    qubits: smallvec![targets[0]],
                });
            }
        }
    }

    let obs = [PauliTerm::z(2), PauliTerm::x(3)];
    let exact = exact_dm_expectation(&circuit, &noise, &obs);

    let res = run_primal_dual_noisy_observable(
        &circuit,
        &noise,
        &obs,
        PrimalDualOptions {
            forward_max_bond_dim: 64,
            backward_max_terms: 4,
            mode: PrimalDualMode::Deterministic,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        (res.value - exact).abs() < 1e-6,
        "Reset + Kraus2q + AmplitudeDamping exact telescoping failed: got {}, exact {}",
        res.value,
        exact
    );
}

#[test]
fn camps_forward_guide_extends_exact_prefix_on_clifford_plus_t() {
    // 12-qubit 2D Clifford heavy lattice with sparse T gates: plain MPS(chi=4) truncates
    // immediately on Clifford entanglers while CAMPS absorbs all Cliffords exactly.
    let mut b = CircuitBuilder::new(12);
    for q in 0..12 {
        b.h(q);
    }
    for round in 0..3 {
        for r in 0..3 {
            for c in 0..3 {
                let u = r * 4 + c;
                b.cx(u, u + 1);
            }
        }
        for c in 0..4 {
            for r in 0..2 {
                let u = r * 4 + c;
                b.cz(u, u + 4);
            }
        }
        b.t((round * 3) % 12);
        b.t((round * 3 + 5) % 12);
        for q in 0..12 {
            if (q + round) % 2 == 0 {
                b.s(q);
            }
        }
    }
    let circuit = b.build();
    let obs = [PauliTerm::z(5)];
    let exact = exact_sv_expectation(&circuit, &obs);

    let mps_res = run_primal_dual_observable(
        &circuit,
        &obs,
        PrimalDualOptions {
            forward_guide: ForwardGuideKind::Mps,
            forward_max_bond_dim: 4,
            backward_max_terms: 16,
            mode: PrimalDualMode::Deterministic,
            ..Default::default()
        },
    )
    .unwrap();
    let camps_res = run_primal_dual_observable(
        &circuit,
        &obs,
        PrimalDualOptions {
            forward_guide: ForwardGuideKind::Camps,
            forward_max_bond_dim: 4,
            backward_max_terms: 16,
            mode: PrimalDualMode::Deterministic,
            ..Default::default()
        },
    )
    .unwrap();

    assert!(
        (camps_res.value - exact).abs() < 1e-10,
        "CAMPS primal-dual should recover exact expectation on sparse-T Clifford circuit: \
         got {}, exact {}",
        camps_res.value,
        exact
    );
    assert!(
        camps_res.exact_prefix_layers > mps_res.exact_prefix_layers,
        "CAMPS exact prefix ({}) should exceed plain MPS ({}) on Clifford-heavy circuit",
        camps_res.exact_prefix_layers,
        mps_res.exact_prefix_layers
    );
    assert!(
        camps_res.certified_error_bound.unwrap() <= mps_res.certified_error_bound.unwrap() + 1e-12
    );
}

#[test]
fn adaptive_norm_inflation_guard_aborts_unstable_dgmc() {
    // Deep 16-qubit circuit where tiny K=16 causes high norm inflation; Adaptive with
    // max_norm_inflation=10.0 must refuse DGMC and safely return B' deterministic.
    let circuit = build_kicked_ising_grid(3, 4, 7, 0.55, 0.65, 0.12);
    let obs = [PauliTerm::z(5)];

    let res = run_primal_dual_observable(
        &circuit,
        &obs,
        PrimalDualOptions {
            forward_max_bond_dim: 4,
            backward_max_terms: 16,
            max_norm_inflation: 10.0,
            mode: PrimalDualMode::Adaptive {
                target_error: 1e-6,
                num_trajectories: 100,
                core_fraction: 0.70,
                seed: 42,
            },
            ..Default::default()
        },
    )
    .unwrap();

    assert!(
        !res.used_martingale,
        "Adaptive guard should refuse unstable DGMC when pilot norm inflation exceeds cap"
    );
    assert!(
        res.mean_norm_inflation.unwrap() > 10.0,
        "expected pilot norm inflation > 10.0, got {:?}",
        res.mean_norm_inflation
    );
    assert_eq!(res.value, res.deterministic_value);
    assert!(res.value.abs() <= 1.2);
}
