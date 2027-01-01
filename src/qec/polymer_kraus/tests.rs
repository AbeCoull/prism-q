//! Unit tests for the polymer-Kraus coherent QEC simulator covering exact small-code
//! contraction vs `StatevectorBackend`, exact multi-round coherent qutrit leakage vs the
//! `3^5 = 243` qutrit oracle, SVD Dlog-Pade certified Ursell fallback, deliberate
//! breakdown certification, explicit refusal of out-of-scope regimes, local-diff updates,
//! active `BpOsd` feedforward, and software Pauli-frame logical `T` consistency.

use std::collections::HashMap;

use num_complex::Complex64;
use smallvec::smallvec;

use super::code::StabilizerCode;
use super::core_elim::{CoreElimScratch, ScaledComplex};
use super::dlog_pade::{
    DlogPadeScratch, URSELL_FALLBACK_TOL, certified_ursell_remainder, eval_dlog_pade,
    integrate_pole_term,
};
use super::leakage::{
    eval_dense_logical_kraus, eval_leakage_round_transition, eval_multi_round_leakage_kraus,
    eval_multi_round_leakage_kraus_cached,
};
use super::leakage_basis::{LeakageSectorBasis, QutritRoundNoise, QutritUnitary};
use super::leakage_union::{
    eval_distinct_jump_small_n_exact, eval_distinct_leak_jump_via_union_sector,
};
use super::logical_kraus::{
    KrausSegmentTree, SparseLogicalKraus, apply_logical_t_teleportation_dense,
    eval_round_sparse_kraus,
};
use super::mcmc::{
    BornMcmcConfig, FeedforwardMode, MAX_CERTIFIED_LEAKAGE_QUBITS, MAX_CERTIFIED_LOGICAL_QUBITS,
    run_born_mcmc,
};
use super::noise::{CoherentRoundNoise, CrosstalkBond, UrsellConfig};
use super::pauli::{
    I_POW, LogicalPauli, PAULI_I, PAULI_X, PAULI_Y, PAULI_Z, PauliOp, pauli_anticommutes,
};
use super::qutrit_oracle::{
    QutritStatevectorOracle, apply_pauli_op_to_sv, build_code_logical_state,
};
use super::topology::PolymerTopology;
use super::ursell::{UrsellScratch, eval_coset_amplitude};
use super::ursell_series::{BulkLocalDiffState, ursell_integer};
use crate::backend::Backend;
use crate::backend::statevector::StatevectorBackend;
use crate::circuit::Instruction;
use crate::error::PrismError;
use crate::gates::Gate;
use crate::qec::{
    BpOsdOptions, CoherentBmpsOptions, CoherentSurfaceCode, CoherentSurfaceNoise,
    CoherentSurfaceSimulator, MajoranaSurfaceOracle,
};

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
const ONE: Complex64 = Complex64::new(1.0, 0.0);

fn exact_sv_multi_round_kraus(
    code: &StabilizerCode,
    rx: f64,
    ry: f64,
    rz: f64,
    bonds: &[CrosstalkBond],
    syndromes: &[Vec<u8>],
) -> Vec<Complex64> {
    let n = code.n;
    let dim_l = 1usize << code.k;
    let logical_basis: Vec<Vec<Complex64>> = (0..dim_l)
        .map(|x| build_code_logical_state(code, x))
        .collect();
    let d_final = code.canonical_destabilizer(syndromes.last().unwrap());
    let final_basis: Vec<Vec<Complex64>> = logical_basis
        .iter()
        .map(|v| apply_pauli_op_to_sv(&d_final, v))
        .collect();

    let mut sv = StatevectorBackend::new(42);
    let mut k_mat = vec![ZERO; dim_l * dim_l];

    for x_in in 0..dim_l {
        let mut cur_state = logical_basis[x_in].clone();
        for s_round in syndromes {
            sv.init_from_state(cur_state.clone(), 0).unwrap();
            for q in 0..n {
                if rx.abs() > 0.0 {
                    sv.apply(&Instruction::Gate {
                        gate: Gate::Rx(rx),
                        targets: smallvec![q],
                    })
                    .unwrap();
                }
                if ry.abs() > 0.0 {
                    sv.apply(&Instruction::Gate {
                        gate: Gate::Ry(ry),
                        targets: smallvec![q],
                    })
                    .unwrap();
                }
                if rz.abs() > 0.0 {
                    sv.apply(&Instruction::Gate {
                        gate: Gate::Rz(rz),
                        targets: smallvec![q],
                    })
                    .unwrap();
                }
            }
            for b in bonds {
                assert_eq!(b.pauli_u, PAULI_Z);
                assert_eq!(b.pauli_v, PAULI_Z);
                sv.apply(&Instruction::Gate {
                    gate: Gate::Rzz(b.phi),
                    targets: smallvec![b.u, b.v],
                })
                .unwrap();
            }
            cur_state = sv.state_vector().to_vec();
            for &a in &code.indep_indices {
                let sign = if (s_round[a] & 1) == 0 { 1.0 } else { -1.0 };
                let applied = apply_pauli_op_to_sv(&code.checks[a], &cur_state);
                for (dst, &src) in cur_state.iter_mut().zip(&applied) {
                    *dst = (*dst + src * sign) * 0.5;
                }
            }
        }
        for x_out in 0..dim_l {
            let mut amp = ZERO;
            for (&bra, &ket) in final_basis[x_out].iter().zip(&cur_state) {
                amp += bra.conj() * ket;
            }
            k_mat[x_out * dim_l + x_in] = amp;
        }
    }
    k_mat
}

fn mat_mul_dense(a: &[Complex64], b: &[Complex64], dim: usize) -> Vec<Complex64> {
    let mut out = vec![ZERO; dim * dim];
    for r in 0..dim {
        for k in 0..dim {
            let av = a[r * dim + k];
            if av == ZERO {
                continue;
            }
            for c in 0..dim {
                out[r * dim + c] += av * b[k * dim + c];
            }
        }
    }
    out
}

fn max_mat_diff(a: &[Complex64], b: &[Complex64]) -> f64 {
    let mut mx = 0.0f64;
    for (x, y) in a.iter().zip(b) {
        let d = (*x - *y).norm();
        if !d.is_finite() {
            return f64::INFINITY;
        }
        if d > mx {
            mx = d;
        }
    }
    mx
}

#[test]
fn test_code_constructions_and_symplectic_invariants() {
    let codes = vec![
        (StabilizerCode::five_qubit().unwrap(), 5, 1, 3),
        (StabilizerCode::steane().unwrap(), 7, 1, 3),
        (StabilizerCode::shor_9_1_3().unwrap(), 9, 1, 3),
        (StabilizerCode::rotated_surface(3).unwrap(), 9, 1, 3),
        (StabilizerCode::rotated_surface(5).unwrap(), 25, 1, 5),
        (StabilizerCode::bb_18_4_4().unwrap(), 18, 4, 4),
    ];

    for (code, exp_n, exp_k, exp_d) in &codes {
        assert_eq!(code.n, *exp_n, "{}", code.name);
        assert_eq!(code.k, *exp_k, "{}", code.name);
        assert_eq!(code.d, *exp_d, "{}", code.name);
        assert_eq!(code.m, code.n - code.k, "{}", code.name);
        for a in 0..code.m {
            for b in 0..code.m {
                assert!(
                    code.destabs[a].commutes(&code.destabs[b]),
                    "{}: destabs {a},{b} must commute",
                    code.name
                );
                let expected = u8::from(a == b);
                assert_eq!(
                    code.destabs[a].symplectic_inner(&code.checks[code.indep_indices[b]]),
                    expected,
                    "{}: destab {a} vs check {b}",
                    code.name
                );
            }
            for l in 0..code.k {
                assert!(code.destabs[a].commutes(&code.logical_x[l]));
                assert!(code.destabs[a].commutes(&code.logical_z[l]));
            }
        }
    }

    let bb18 = StabilizerCode::bb_18_4_4().unwrap();
    let x_checks: Vec<&PauliOp> = bb18
        .checks
        .iter()
        .filter(|g| g.x.iter().any(|&w| w != 0))
        .collect();
    let mut min_x_log_weight = usize::MAX;
    for l_mask in 1..(1usize << bb18.k) {
        let mut base = PauliOp::identity(bb18.n);
        for l in 0..bb18.k {
            if ((l_mask >> l) & 1) != 0 {
                base = base.mul(&bb18.logical_x[l]).without_phase();
            }
        }
        for s_mask in 0..(1usize << x_checks.len()) {
            let mut op = base.clone();
            for (i, &ch) in x_checks.iter().enumerate() {
                if ((s_mask >> i) & 1) != 0 {
                    op = op.mul(ch).without_phase();
                }
            }
            min_x_log_weight = min_x_log_weight.min(op.weight());
        }
    }
    assert_eq!(min_x_log_weight, 4, "[[18,4,4]] exact X distance must be 4");
}

#[test]
fn test_ursell_integer_and_dlog_pade_resurgence() {
    assert_eq!(ursell_integer(1, &[0]), 1);
    assert_eq!(ursell_integer(2, &[0b10, 0b01]), -1);
    assert_eq!(ursell_integer(3, &[0b110, 0b101, 0b011]), 2);
    assert_eq!(ursell_integer(3, &[0b010, 0b101, 0b010]), 1);
    assert_eq!(ursell_integer(4, &[0b1010, 0b0101, 0b1010, 0b0101]), -3);
    assert_eq!(ursell_integer(4, &[0b1110, 0b1101, 0b1011, 0b0111]), -6);

    for &uk in &[
        Complex64::new(-1.5, 0.3),
        Complex64::new(1.8, -0.4),
        Complex64::new(2.05, 0.1),
        Complex64::new(-5.0, 2.5),
    ] {
        for &(r0, d_step) in &[(3usize, 1usize), (4, 2), (6, 2), (5, 1)] {
            let exact = integrate_pole_term(r0, d_step, uk);
            let m = 4000usize;
            let h = 1.0 / (m as f64);
            let mut quad = ZERO;
            for i in 0..=m {
                let g = (i as f64) * h;
                let w = if i == 0 || i == m { 0.5 } else { 1.0 };
                let f = Complex64::new(g.powi((r0 - 1) as i32), 0.0)
                    / (Complex64::new(g.powi(d_step as i32), 0.0) - uk);
                quad += f * (w * h);
            }
            assert!(
                (exact - quad).norm() < 1e-6,
                "pole integral mismatch for r0={r0}, d_step={d_step}, uk={uk}: exact={exact}, quad={quad}"
            );
        }
    }

    let mut coeffs = vec![ZERO; 13];
    let a = Complex64::new(0.28, -0.14);
    let b = Complex64::new(-0.09, 0.06);
    let mut poly = vec![ZERO; 13];
    poly[3] = a;
    poly[4] = b;
    let mut p_pow = vec![ZERO; 13];
    p_pow[0] = ONE;
    for m in 1..=4usize {
        let mut next = vec![ZERO; 13];
        for i in 0..=12 {
            for j in 0..=(12 - i) {
                next[i + j] += p_pow[i] * poly[j];
            }
        }
        p_pow = next;
        let sign = if m % 2 == 1 { 1.0 } else { -1.0 };
        for r in 1..=12 {
            coeffs[r] += p_pow[r] * (sign / (m as f64));
        }
    }
    let exact_f1 = (ONE + a + b).ln();
    let mut scratch = DlogPadeScratch::default();
    let res = eval_dlog_pade(&coeffs, 0.5, true, &mut scratch);
    assert_eq!(res.r0, 3);
    assert_eq!(res.d_step, 1);
    assert!(
        (res.value - exact_f1).norm() < 1e-10,
        "Dlog-Pade error = {:.3e} (val={}, exact={})",
        (res.value - exact_f1).norm(),
        res.value,
        exact_f1
    );
    assert!(res.delta_pade < 1e-8);
    assert!(res.d_ly > 0.3);

    let mut ly_coeffs = vec![ZERO; 17];
    for m in 1..=4usize {
        ly_coeffs[4 * m] = Complex64::new(-(0.96f64).powi(m as i32) / (m as f64), 0.0);
    }
    let res_ly = eval_dlog_pade(&ly_coeffs, 2.0, true, &mut scratch);
    assert_eq!(res_ly.r0, 4);
    assert_eq!(res_ly.d_step, 4);
    let exact_ly = (1.0f64 - 0.96).ln();
    assert!(
        (res_ly.value.re - exact_ly).abs() < 1e-10,
        "Lee-Yang exact continuation failed: got {}, exact {}",
        res_ly.value.re,
        exact_ly
    );
    assert!(
        res_ly.d_ly < 0.05,
        "expected genuine Lee-Yang pole near g=1, got d_ly={}",
        res_ly.d_ly
    );
}

#[test]
fn test_dlog_pade_valid_count_zero_certified_ursell_fallback() {
    let mut scratch = DlogPadeScratch::default();

    // Case 1: n_u = 2 (r0 = 2, d_step = 2, r_max = 6) puts a single (1, 1) Pade order whose
    // denominator root sits at u_k = h[1] / h[2] = (4 * 2e-5) / (6 * 1.6e-5) = 5/6 in [0, 1].
    // The Pade fit returns None (valid_count == 0), while inside kappa_kp < 1.0 the truncated
    // Ursell series has a small certified geometric remainder <= URSELL_FALLBACK_TOL.
    let mut coeffs_ok = vec![ZERO; 7];
    coeffs_ok[2] = Complex64::new(1.0e-3, 0.0);
    coeffs_ok[4] = Complex64::new(2.0e-5, 0.0);
    coeffs_ok[6] = Complex64::new(1.6e-5, 0.0);
    let expected_sum = coeffs_ok[2] + coeffs_ok[4] + coeffs_ok[6];
    let expected_rem = certified_ursell_remainder(&coeffs_ok, 2, 2, 2, 0.1, 1.0e-3);
    assert!(
        expected_rem.is_finite() && expected_rem <= URSELL_FALLBACK_TOL,
        "expected small certified remainder, got {expected_rem}"
    );

    let res_ok = eval_dlog_pade(&coeffs_ok, 0.1, true, &mut scratch);
    assert!(
        res_ok.ursell_fallback,
        "valid_count == 0 inside kappa_kp < 1 must trigger certified Ursell fallback"
    );
    assert!((res_ok.value - expected_sum).norm() < 1e-14);
    assert!(res_ok.delta_pade.is_finite());
    assert!((res_ok.delta_pade - expected_rem).abs() < 1e-14);
    assert!(!res_ok.pole_on_contour);
    assert!(res_ok.d_ly.is_infinite());

    // Case 2: On the same series, kappa_kp >= 1.0 must refuse fallback and certify breakdown.
    let res_super = eval_dlog_pade(&coeffs_ok, 1.05, true, &mut scratch);
    assert!(
        !res_super.delta_pade.is_finite() && res_super.pole_on_contour && res_super.d_ly == 0.0,
        "kappa_kp >= 1.0 must certify breakdown instead of falling back: {res_super:?}"
    );

    // Case 3: Inside kappa_kp < 1.0, a slow tail whose certified remainder exceeds
    // URSELL_FALLBACK_TOL must still certify breakdown (never silently drop accuracy).
    let mut coeffs_slow = vec![ZERO; 7];
    coeffs_slow[2] = Complex64::new(0.05, 0.0);
    coeffs_slow[4] = Complex64::new(0.02, 0.0);
    coeffs_slow[6] = Complex64::new(0.018, 0.0);
    let slow_rem = certified_ursell_remainder(&coeffs_slow, 2, 2, 2, 0.1, 0.05);
    assert!(slow_rem > URSELL_FALLBACK_TOL);
    let res_slow = eval_dlog_pade(&coeffs_slow, 0.1, true, &mut scratch);
    assert!(
        res_slow.delta_pade > URSELL_FALLBACK_TOL && res_slow.pole_on_contour,
        "large Ursell remainder must trigger certified breakdown: {res_slow:?}"
    );

    // Case 4: Distance-11 surface code conjugated ActiveBpOsd rounds must produce zero
    // non-finite delta_pade outliers and no false breakdown.
    let code11 = StabilizerCode::rotated_surface(11).unwrap();
    let (rx, ry, rz) = (0.04, 0.02, 0.08);
    let noise11 = CoherentRoundNoise::uniform_3axis_zz(code11.n, rx, ry, rz, &[], 0.0);
    let topo11 = PolymerTopology::build(&code11, &[], 2, 0, 10);
    let bposd11 = code11
        .build_bposd_decoder(
            (0.5 * rx).sin().powi(2),
            (0.5 * ry).sin().powi(2),
            (0.5 * rz).sin().powi(2),
            BpOsdOptions::default(),
        )
        .unwrap();
    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
    let ket_plus = [
        (0usize, Complex64::new(inv_s2, 0.0)),
        (1usize, Complex64::new(inv_s2, 0.0)),
    ];
    let cfg11 = BornMcmcConfig {
        num_rounds: 6,
        num_walkers: 4,
        burn_sweeps: 4,
        sample_sweeps: 16,
        thin: 2,
        moves_per_sweep: 6,
        feedforward: FeedforwardMode::ActiveBpOsd { block_size: 6 },
        seed: 42,
        ursell: UrsellConfig {
            r_max: 10,
            rho_thresh: 0.25,
            tw_max: 12,
            k_max_chk: 2,
            k_max_bond: 0,
            force_exact_core: false,
            force_pade: false,
        },
        ..BornMcmcConfig::default()
    };
    let rep11 = run_born_mcmc(
        &code11,
        &noise11,
        &topo11,
        &ket_plus,
        Some(&bposd11),
        &cfg11,
    )
    .unwrap();
    assert!(
        rep11.diagnostics.delta_pade.is_finite()
            && rep11.diagnostics.delta_pade < 0.05
            && !rep11.diagnostics.certified_breakdown,
        "d=11 conjugated ActiveBpOsd must have zero inf outliers: diag={:?}",
        rep11.diagnostics
    );
}

#[test]
fn test_explicit_refusal_high_k_and_large_n_leakage() {
    let ket0 = [(0usize, ONE)];

    // High-k code (k = 12 > MAX_CERTIFIED_LOGICAL_QUBITS = 4) must be explicitly refused.
    let bb72 = StabilizerCode::bivariate_bicycle(
        "[[72,12,6]]-BB",
        6,
        6,
        &[(3, 0), (0, 1), (0, 2)],
        &[(0, 3), (1, 0), (2, 0)],
        6,
    )
    .unwrap();
    assert!(bb72.k > MAX_CERTIFIED_LOGICAL_QUBITS);
    let noise72 = CoherentRoundNoise::uniform_3axis_zz(bb72.n, 0.02, 0.01, 0.04, &[], 0.0);
    let topo72 = PolymerTopology::build(&bb72, &[], 1, 0, 6);
    let cfg_basic = BornMcmcConfig {
        num_rounds: 2,
        num_walkers: 2,
        burn_sweeps: 1,
        sample_sweeps: 2,
        thin: 1,
        seed: 42,
        ..BornMcmcConfig::default()
    };
    let err_k = run_born_mcmc(&bb72, &noise72, &topo72, &ket0, None, &cfg_basic).unwrap_err();
    assert!(
        matches!(err_k, PrismError::IncompatibleBackend { .. }),
        "expected IncompatibleBackend for k > 4, got {err_k:?}"
    );

    // Leakage on n > MAX_CERTIFIED_LEAKAGE_QUBITS = 9 must be explicitly refused.
    let surf5 = StabilizerCode::rotated_surface(5).unwrap();
    assert!(surf5.n > MAX_CERTIFIED_LEAKAGE_QUBITS);
    let noise25 = CoherentRoundNoise::uniform_3axis_zz(surf5.n, 0.02, 0.01, 0.04, &[], 0.0);
    let topo25 = PolymerTopology::build(&surf5, &[], 2, 0, 8);
    let cfg_leak25 = BornMcmcConfig {
        leak_eta: 0.03,
        ..cfg_basic.clone()
    };
    let err_n = run_born_mcmc(&surf5, &noise25, &topo25, &ket0, None, &cfg_leak25).unwrap_err();
    assert!(
        matches!(err_n, PrismError::IncompatibleBackend { .. }),
        "expected IncompatibleBackend for leakage on n > 9, got {err_n:?}"
    );

    // Small-n leakage combined with ActiveBpOsd or mid-circuit logical T must also be refused.
    let code5 = StabilizerCode::five_qubit().unwrap();
    let noise5 = CoherentRoundNoise::uniform_3axis_zz(code5.n, 0.02, 0.01, 0.04, &[], 0.0);
    let topo5 = PolymerTopology::build(&code5, &[], 2, 0, 8);
    let cfg_leak_ff = BornMcmcConfig {
        leak_eta: 0.03,
        feedforward: FeedforwardMode::ActiveBpOsd { block_size: 2 },
        ..cfg_basic.clone()
    };
    assert!(matches!(
        run_born_mcmc(&code5, &noise5, &topo5, &ket0, None, &cfg_leak_ff),
        Err(PrismError::IncompatibleBackend { .. })
    ));
    let cfg_leak_t = BornMcmcConfig {
        leak_eta: 0.03,
        logical_t_inject_round: Some(1),
        ..cfg_basic
    };
    assert!(matches!(
        run_born_mcmc(&code5, &noise5, &topo5, &ket0, None, &cfg_leak_t),
        Err(PrismError::IncompatibleBackend { .. })
    ));
}

#[test]
fn test_exact_vs_statevector_small_codes_and_bb18() {
    type SmallCodeCase = (StabilizerCode, Vec<(usize, usize)>, usize);
    let cases: Vec<SmallCodeCase> = vec![
        (
            StabilizerCode::five_qubit().unwrap(),
            vec![(0, 1), (1, 2), (2, 3), (3, 4)],
            3,
        ),
        (
            StabilizerCode::steane().unwrap(),
            vec![(0, 1), (2, 3), (4, 5), (5, 6)],
            3,
        ),
        (
            StabilizerCode::rotated_surface(3).unwrap(),
            StabilizerCode::surface_crosstalk_edges(3),
            3,
        ),
        (
            StabilizerCode::shor_9_1_3().unwrap(),
            vec![(0, 1), (3, 4), (6, 7), (1, 4)],
            2,
        ),
    ];

    let (rx, ry, rz, phi) = (0.04, 0.02, 0.08, 0.05);

    for (code, edges, t_rounds) in &cases {
        let bonds: Vec<CrosstalkBond> = edges
            .iter()
            .map(|&(u, v)| CrosstalkBond::zz(u, v, phi))
            .collect();
        let noise = CoherentRoundNoise::uniform_3axis_zz(code.n, rx, ry, rz, edges, phi);
        let topo = PolymerTopology::build(code, &bonds, 3, 4, 12);

        let mut s1 = vec![0u8; code.m_full];
        for &(a, cp) in &code.qubit_checks[0] {
            if pauli_anticommutes(PAULI_Z, cp) != 0 {
                s1[a] ^= 1;
            }
        }
        let mut s2 = s1.clone();
        for &(a, cp) in &code.qubit_checks[2] {
            if pauli_anticommutes(PAULI_X, cp) != 0 {
                s2[a] ^= 1;
            }
        }
        let s3 = vec![0u8; code.m_full];
        let syndromes: Vec<Vec<u8>> = [s1, s2, s3].into_iter().take(*t_rounds).collect();

        let k_sv = exact_sv_multi_round_kraus(code, rx, ry, rz, &bonds, &syndromes);
        let dim = 1usize << code.k;

        let cfg_exact = UrsellConfig {
            force_exact_core: true,
            tw_max: 16,
            ..UrsellConfig::default()
        };
        let mut scratch = UrsellScratch::default();
        let mut k_hpk_exact = vec![ZERO; dim * dim];
        for i in 0..dim {
            k_hpk_exact[i * dim + i] = ONE;
        }
        let s0 = vec![0u8; code.m_full];
        for t in 0..*t_rounds {
            let s_in = if t == 0 { &s0 } else { &syndromes[t - 1] };
            let (step_m, log_s, _, _, _) = eval_dense_logical_kraus(
                code,
                &noise,
                &topo,
                s_in,
                &syndromes[t],
                &cfg_exact,
                &mut scratch,
            );
            let s_fac = log_s.exp();
            let step_dense: Vec<Complex64> = step_m.iter().map(|&z| z * s_fac).collect();
            k_hpk_exact = mat_mul_dense(&step_dense, &k_hpk_exact, dim);
        }
        let err_exact = max_mat_diff(&k_hpk_exact, &k_sv);
        assert!(
            err_exact < 1e-12,
            "exact-core Kraus mismatch on {} (T={}): {:.3e}",
            code.name,
            t_rounds,
            err_exact
        );

        let p_mix_sv: f64 = k_sv.iter().map(|z| z.norm_sqr()).sum::<f64>() / (dim as f64);
        let p_mix_hpk: f64 = k_hpk_exact.iter().map(|z| z.norm_sqr()).sum::<f64>() / (dim as f64);
        assert!(
            (p_mix_sv - p_mix_hpk).abs() < 1e-12,
            "Parseval P_mix mismatch on {}: {:.3e}",
            code.name,
            (p_mix_sv - p_mix_hpk).abs()
        );

        let cfg_poly = UrsellConfig {
            r_max: 12,
            rho_thresh: 0.25,
            tw_max: 12,
            k_max_chk: 3,
            k_max_bond: 4,
            force_exact_core: false,
            force_pade: true,
        };
        let mut k_hpk_poly = vec![ZERO; dim * dim];
        for i in 0..dim {
            k_hpk_poly[i * dim + i] = ONE;
        }
        for t in 0..*t_rounds {
            let s_in = if t == 0 { &s0 } else { &syndromes[t - 1] };
            let (step_m, log_s, _, _, _) = eval_dense_logical_kraus(
                code,
                &noise,
                &topo,
                s_in,
                &syndromes[t],
                &cfg_poly,
                &mut scratch,
            );
            let s_fac = log_s.exp();
            let step_dense: Vec<Complex64> = step_m.iter().map(|&z| z * s_fac).collect();
            k_hpk_poly = mat_mul_dense(&step_dense, &k_hpk_poly, dim);
        }
        let err_poly = max_mat_diff(&k_hpk_poly, &k_sv);
        let poly_tol = if code.name == "surface-d3" {
            1e-9
        } else {
            1e-10
        };
        assert!(
            err_poly < poly_tol,
            "hybrid polymer Kraus mismatch on {} (T={}): {:.3e} (tol {:.1e})",
            code.name,
            t_rounds,
            err_poly,
            poly_tol
        );
    }

    let bb18 = StabilizerCode::bb_18_4_4().unwrap();
    let edges18: Vec<(usize, usize)> =
        vec![(0, 1), (1, 2), (3, 4), (6, 7), (9, 10), (12, 13), (15, 16)];
    let bonds18: Vec<CrosstalkBond> = edges18
        .iter()
        .map(|&(u, v)| CrosstalkBond::zz(u, v, 0.04))
        .collect();
    let noise18 = CoherentRoundNoise::uniform_3axis_zz(18, 0.03, 0.015, 0.06, &edges18, 0.04);
    let topo18 = PolymerTopology::build(&bb18, &bonds18, 3, 4, 12);

    let mut s1 = vec![0u8; bb18.m_full];
    for &(a, cp) in &bb18.qubit_checks[0] {
        if pauli_anticommutes(PAULI_Z, cp) != 0 {
            s1[a] ^= 1;
        }
    }
    let s2 = vec![0u8; bb18.m_full];
    let syndromes18 = vec![s1, s2];

    let k_sv_18 = exact_sv_multi_round_kraus(&bb18, 0.03, 0.015, 0.06, &bonds18, &syndromes18);
    let dim18 = 1usize << bb18.k;
    let s0_18 = vec![0u8; bb18.m_full];
    let mut scratch18 = UrsellScratch::default();

    let cfg_exact_18 = UrsellConfig {
        force_exact_core: true,
        tw_max: 16,
        ..UrsellConfig::default()
    };
    let mut k_ex_18 = vec![ZERO; dim18 * dim18];
    for i in 0..dim18 {
        k_ex_18[i * dim18 + i] = ONE;
    }
    for t in 0..2 {
        let s_in = if t == 0 { &s0_18 } else { &syndromes18[t - 1] };
        let (step_m, log_s, _, _, _) = eval_dense_logical_kraus(
            &bb18,
            &noise18,
            &topo18,
            s_in,
            &syndromes18[t],
            &cfg_exact_18,
            &mut scratch18,
        );
        let s_fac = log_s.exp();
        let step_dense: Vec<Complex64> = step_m.iter().map(|&z| z * s_fac).collect();
        k_ex_18 = mat_mul_dense(&step_dense, &k_ex_18, dim18);
    }
    let err_ex_18 = max_mat_diff(&k_ex_18, &k_sv_18);
    assert!(
        err_ex_18 < 1e-12,
        "[[18,4,4]] BB T=2 exact-core Kraus mismatch vs 2^18 SV: {:.3e}",
        err_ex_18
    );
    let p_mix_sv_18: f64 = k_sv_18.iter().map(|z| z.norm_sqr()).sum::<f64>() / (dim18 as f64);
    let p_mix_ex_18: f64 = k_ex_18.iter().map(|z| z.norm_sqr()).sum::<f64>() / (dim18 as f64);
    assert!(
        (p_mix_sv_18 - p_mix_ex_18).abs() < 1e-12,
        "[[18,4,4]] Parseval P_mix mismatch: {:.3e}",
        (p_mix_sv_18 - p_mix_ex_18).abs()
    );

    let cfg_poly_18 = UrsellConfig {
        r_max: 12,
        rho_thresh: 0.25,
        tw_max: 14,
        k_max_chk: 3,
        k_max_bond: 4,
        force_exact_core: false,
        force_pade: true,
    };
    let mut k_hpk_18 = vec![ZERO; dim18 * dim18];
    for i in 0..dim18 {
        k_hpk_18[i * dim18 + i] = ONE;
    }
    for t in 0..2 {
        let s_in = if t == 0 { &s0_18 } else { &syndromes18[t - 1] };
        let (step_m, log_s, _, _, _) = eval_dense_logical_kraus(
            &bb18,
            &noise18,
            &topo18,
            s_in,
            &syndromes18[t],
            &cfg_poly_18,
            &mut scratch18,
        );
        let s_fac = log_s.exp();
        let step_dense: Vec<Complex64> = step_m.iter().map(|&z| z * s_fac).collect();
        k_hpk_18 = mat_mul_dense(&step_dense, &k_hpk_18, dim18);
    }

    let err_18 = max_mat_diff(&k_hpk_18, &k_sv_18);
    assert!(
        err_18 < 1e-7,
        "[[18,4,4]] BB T=2 hybrid polymer Kraus mismatch vs exact 2^18 SV: {:.3e}",
        err_18
    );
}

#[test]
fn test_exact_3_to_5_qutrit_leakage_oracle() {
    let code = StabilizerCode::five_qubit().unwrap();
    let edges = vec![(0, 1), (2, 3)];
    let mut noise = QutritRoundNoise::uniform(
        &code, 0.05, 0.03, 0.07, 0.03, 0.41, 0.29, &edges, 0.04, 0.73,
    );
    noise.schedule = vec![2, 0, 3, 1];
    let topo = PolymerTopology::build(&code, &noise.bonds, 3, 4, 12);

    let sec0 =
        LeakageSectorBasis::build(&code, &[0], &noise.bonds, &UrsellConfig::default()).unwrap();
    assert_eq!(sec0.untouched_checks.len(), 1);
    assert_eq!(sec0.touched_checks.len(), 3);
    assert_eq!(sec0.r_g, 1);
    assert_eq!(sec0.r_c, 1);
    assert_eq!(sec0.fiber_dim, 4);

    let syndromes_t3 = [vec![1, 0, 0, 1], vec![0, 1, 1, 0], vec![0, 0, 0, 0]];
    let cfg_exact = UrsellConfig {
        force_exact_core: true,
        tw_max: 12,
        ..UrsellConfig::default()
    };

    for &t_len in &[2usize, 3usize] {
        let synds = &syndromes_t3[..t_len];
        let sv0 = build_code_logical_state(&code, 0);
        let sv1 = build_code_logical_state(&code, 1);
        let sv_plus: Vec<Complex64> = sv0
            .iter()
            .zip(&sv1)
            .map(|(&a, &b)| (a + b) * std::f64::consts::FRAC_1_SQRT_2)
            .collect();

        let mut q_or0 = QutritStatevectorOracle::from_qubit_state(5, &sv0);
        let mut q_or1 = QutritStatevectorOracle::from_qubit_state(5, &sv1);
        let mut q_orp = QutritStatevectorOracle::from_qubit_state(5, &sv_plus);
        for s_r in synds {
            q_or0.apply_round(&code, &noise, s_r);
            q_or1.apply_round(&code, &noise, s_r);
            q_orp.apply_round(&code, &noise, s_r);
        }

        let k_hpk_empty =
            eval_multi_round_leakage_kraus(&code, &noise, &topo, synds, &[], 2, &cfg_exact)
                .unwrap()
                .to_dense_unscaled();

        let d_last = code.canonical_destabilizer(synds.last().unwrap());
        let fb0 = apply_pauli_op_to_sv(&d_last, &sv0);
        let fb1 = apply_pauli_op_to_sv(&d_last, &sv1);
        let sec_or0 = q_or0.extract_sector(&[]);
        let sec_or1 = q_or1.extract_sector(&[]);
        let mut k_or_empty = vec![ZERO; 4];
        for (col, sec_v) in [&sec_or0, &sec_or1].iter().enumerate() {
            for (row, fb) in [&fb0, &fb1].iter().enumerate() {
                let mut dot = ZERO;
                for (&b, &k) in fb.iter().zip(sec_v.iter()) {
                    dot += b.conj() * k;
                }
                k_or_empty[row * 2 + col] = dot;
            }
        }
        let err_empty = max_mat_diff(&k_hpk_empty, &k_or_empty);
        assert!(
            err_empty < 1e-10,
            "T={t_len} final_lambda=empty Kraus mismatch vs 3^5=243 oracle: {:.3e}",
            err_empty
        );

        let k_hpk_l0 =
            eval_multi_round_leakage_kraus(&code, &noise, &topo, synds, &[0], 2, &cfg_exact)
                .unwrap();
        let dense_l0 = k_hpk_l0.to_dense_unscaled();
        let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
        let mut p_born_hpk_l0 = 0.0f64;
        for r in 0..k_hpk_l0.rows {
            let amp = (dense_l0[r * 2] + dense_l0[r * 2 + 1]) * inv_s2;
            p_born_hpk_l0 += amp.norm_sqr();
        }
        let p_born_or_l0 = q_orp.sector_norm_sqr(&[0]);
        assert!(
            (p_born_hpk_l0 - p_born_or_l0).abs() < 1e-10,
            "T={t_len} final_lambda={{0}} Born prob mismatch vs 3^5=243 oracle: diff={:.3e}",
            (p_born_hpk_l0 - p_born_or_l0).abs()
        );

        let mut p_born_hpk_total = 0.0f64;
        let mut all_lams = vec![vec![]];
        for q in 0..5 {
            all_lams.push(vec![q]);
        }
        for q1 in 0..5 {
            for q2 in (q1 + 1)..5 {
                all_lams.push(vec![q1, q2]);
            }
        }
        for lam in &all_lams {
            let k_l =
                eval_multi_round_leakage_kraus(&code, &noise, &topo, synds, lam, 2, &cfg_exact)
                    .unwrap();
            let dl = k_l.to_dense_unscaled();
            for r in 0..k_l.rows {
                let amp = (dl[r * 2] + dl[r * 2 + 1]) * inv_s2;
                p_born_hpk_total += amp.norm_sqr();
            }
        }
        let p_born_or_total = q_orp.norm_sqr();
        assert!(
            (p_born_hpk_total - p_born_or_total).abs() < 1e-10,
            "T={t_len} total Born prob mismatch vs 3^5=243 oracle: diff={:.3e}",
            (p_born_hpk_total - p_born_or_total).abs()
        );
    }
}

#[test]
fn test_deliberate_breakdown_certification() {
    let code = StabilizerCode::rotated_surface(5).unwrap();
    let edges = StabilizerCode::surface_crosstalk_edges(5);
    let noise_ly = CoherentRoundNoise::uniform_3axis_zz(25, 0.0, 0.0, 1.48, &[], 0.0);
    let topo_ly = PolymerTopology::build(&code, &[], 3, 0, 12);

    let s0 = vec![0u8; code.m_full];
    let tau0 = vec![PAULI_I; code.n];
    let mut scratch = UrsellScratch::default();

    let cfg_kp_check = UrsellConfig {
        r_max: 12,
        rho_thresh: 10.0,
        tw_max: 12,
        k_max_chk: 3,
        k_max_bond: 0,
        force_exact_core: false,
        force_pade: true,
    };
    let out_kp = eval_coset_amplitude(
        &code,
        &noise_ly,
        &topo_ly,
        &s0,
        &tau0,
        0,
        &cfg_kp_check,
        &mut scratch,
    );
    assert!(
        out_kp.kappa_kp >= 1.0,
        "expected kappa_KP >= 1.0 at theta=1.48, got {}",
        out_kp.kappa_kp
    );
    assert!(
        out_kp.delta_pade > 0.05 || out_kp.d_ly < 0.35 || out_kp.pole_on_contour,
        "expected Pade instability or Lee-Yang pole near 1, got delta_pade={}, d_ly={}",
        out_kp.delta_pade,
        out_kp.d_ly
    );

    let noise_super = CoherentRoundNoise::uniform_3axis_zz(25, 0.3, 0.2, 1.05, &edges, 0.25);
    let topo_super = PolymerTopology::build(&code, &noise_super.bonds, 2, 4, 10);
    let cfg_mcmc_high = BornMcmcConfig {
        num_rounds: 2,
        num_walkers: 2,
        burn_sweeps: 1,
        sample_sweeps: 2,
        thin: 1,
        moves_per_sweep: 4,
        seed: 42,
        ursell: UrsellConfig {
            r_max: 10,
            rho_thresh: 0.25,
            tw_max: 8,
            k_max_chk: 2,
            k_max_bond: 4,
            force_exact_core: false,
            force_pade: true,
        },
        ..BornMcmcConfig::default()
    };
    let ket0 = [(0usize, ONE)];
    let rep_high = run_born_mcmc(
        &code,
        &noise_super,
        &topo_super,
        &ket0,
        None,
        &cfg_mcmc_high,
    )
    .unwrap();
    assert!(
        rep_high.diagnostics.certified_breakdown,
        "high-angle breakdown must be self-certified: diag={:?}",
        rep_high.diagnostics
    );

    // Connected leakage cluster percolation on [[5,1,3]] (exact n <= 9 qutrit path) at
    // p_leak = 0.25 (eta = pi/2) with max_leak_cluster_cap = 1.
    let code5 = StabilizerCode::five_qubit().unwrap();
    let edges5 = vec![(0, 1), (2, 3)];
    let noise5 = CoherentRoundNoise::uniform_3axis_zz(5, 0.02, 0.01, 0.05, &edges5, 0.02);
    let topo5 = PolymerTopology::build(&code5, &noise5.bonds, 2, 4, 10);
    let cfg_leak_perc = BornMcmcConfig {
        num_rounds: 2,
        num_walkers: 4,
        burn_sweeps: 6,
        sample_sweeps: 20,
        thin: 1,
        moves_per_sweep: 8,
        leak_eta: std::f64::consts::FRAC_PI_2,
        max_leak_cluster_cap: 1,
        seed: 42,
        ursell: UrsellConfig {
            force_exact_core: true,
            tw_max: 12,
            ..UrsellConfig::default()
        },
        ..BornMcmcConfig::default()
    };
    let rep_leak = run_born_mcmc(&code5, &noise5, &topo5, &ket0, None, &cfg_leak_perc).unwrap();
    assert!(
        rep_leak.diagnostics.max_leak_cluster > 1 && rep_leak.diagnostics.certified_breakdown,
        "high-leakage percolation must self-certify: max_leak_cluster={}, reasons={:?}",
        rep_leak.diagnostics.max_leak_cluster,
        rep_leak.diagnostics.breakdown_reasons
    );
}

#[test]
fn test_surface_code_matches_majorana_and_coherent_bmps() {
    let d = 5usize;
    let code = StabilizerCode::rotated_surface(d).unwrap();
    let theta = 0.08;
    let noise_z = CoherentRoundNoise::uniform_3axis_zz(code.n, 0.0, 0.0, theta, &[], 0.0);
    let topo = PolymerTopology::build(&code, &[], 3, 0, 12);

    let majorana = MajoranaSurfaceOracle::new(d).unwrap();
    let bmps_code = CoherentSurfaceCode::new(d).unwrap();
    let bmps = CoherentSurfaceSimulator::new(
        bmps_code,
        CoherentSurfaceNoise::Unitary {
            rx: 0.0,
            ry: 0.0,
            rz: theta,
        },
        CoherentBmpsOptions::default(),
    )
    .unwrap();

    let mut err_z = vec![false; code.n];
    err_z[0] = true;
    err_z[12] = true;
    let mut e_slice = vec![PAULI_I; code.n];
    e_slice[0] = PAULI_Z;
    e_slice[12] = PAULI_Z;
    let s_full = code.syndrome_from_slice(&e_slice);
    let m_x = (code.n - 1) / 2;
    let s_x: Vec<bool> = s_full[..m_x].iter().map(|&b| b != 0).collect();
    let s_z: Vec<bool> = s_full[m_x..].iter().map(|&b| b != 0).collect();

    let rho_0 = [[ONE, ZERO], [ZERO, ZERO]];
    let p_maj_0 = majorana
        .syndrome_probability(&vec![false; code.n], theta)
        .unwrap();
    let ch_bmps_0 = bmps
        .logical_channel(&vec![false; m_x], &vec![false; m_x], &rho_0)
        .unwrap();
    let e0 = vec![PAULI_I; code.n];
    let s0 = vec![0u8; code.m_full];
    let mut scratch = UrsellScratch::default();
    let (kr_0, _) = eval_round_sparse_kraus(
        &code,
        &noise_z,
        &topo,
        &s0,
        &e0,
        &LogicalPauli::all_for_k(1),
        &UrsellConfig::default(),
        &mut scratch,
    );
    let p_hpk_0 = kr_0.log_born_prob_sparse(&[(0, ONE)]).exp();
    assert!(
        (p_hpk_0 - p_maj_0).abs() / p_maj_0 < 1e-7,
        "trivial syndrome mismatch vs MajoranaSurfaceOracle on d=5: hpk={p_hpk_0:.12e}, maj={p_maj_0:.12e}"
    );
    assert!(
        (p_hpk_0 - ch_bmps_0.syndrome_probability).abs() / p_maj_0 < 1e-7,
        "trivial syndrome mismatch vs CoherentSurfaceSimulator on d=5: hpk={p_hpk_0:.12e}, bmps={:.12e}",
        ch_bmps_0.syndrome_probability
    );

    let p_maj = majorana.syndrome_probability(&err_z, theta).unwrap();
    let ch_bmps = bmps.logical_channel(&s_x, &s_z, &rho_0).unwrap();

    let cfg_exact = UrsellConfig {
        force_exact_core: true,
        tw_max: 16,
        ..UrsellConfig::default()
    };
    let (kr_ex, _) = eval_round_sparse_kraus(
        &code,
        &noise_z,
        &topo,
        &s0,
        &e_slice,
        &LogicalPauli::all_for_k(1),
        &cfg_exact,
        &mut scratch,
    );
    let p_hpk_ex = kr_ex.log_born_prob_sparse(&[(0, ONE)]).exp();
    assert!(
        (p_hpk_ex - p_maj).abs() / p_maj < 1e-11,
        "exact-core mismatch vs MajoranaSurfaceOracle on d=5: hpk={p_hpk_ex:.12e}, maj={p_maj:.12e}"
    );
    assert!(
        (p_hpk_ex - ch_bmps.syndrome_probability).abs() / p_maj < 1e-11,
        "exact-core mismatch vs CoherentSurfaceSimulator on d=5: hpk={p_hpk_ex:.12e}, bmps={:.12e}",
        ch_bmps.syndrome_probability
    );

    let (kr, _) = eval_round_sparse_kraus(
        &code,
        &noise_z,
        &topo,
        &s0,
        &e_slice,
        &LogicalPauli::all_for_k(1),
        &UrsellConfig::default(),
        &mut scratch,
    );
    let p_hpk = kr.log_born_prob_sparse(&[(0, ONE)]).exp();
    assert!(
        (p_hpk - p_maj).abs() / p_maj < 1e-4,
        "bulk-polymer mismatch vs MajoranaSurfaceOracle on d=5 defect: hpk={p_hpk:.12e}, maj={p_maj:.12e}"
    );
    assert!(
        (p_hpk - ch_bmps.syndrome_probability).abs() / p_maj < 1e-4,
        "bulk-polymer mismatch vs CoherentSurfaceSimulator on d=5 defect: hpk={p_hpk:.12e}, bmps={:.12e}",
        ch_bmps.syndrome_probability
    );
}

#[test]
fn test_local_diff_exactness_and_logical_t_teleportation() {
    let code = StabilizerCode::rotated_surface(7).unwrap();
    let edges = StabilizerCode::surface_crosstalk_edges(7);
    let noise = CoherentRoundNoise::uniform_3axis_zz(code.n, 0.04, 0.02, 0.08, &edges, 0.05);
    let topo = PolymerTopology::build(&code, &noise.bonds, 2, 4, 10);
    let cfg = UrsellConfig {
        r_max: 10,
        rho_thresh: 0.25,
        k_max_chk: 2,
        k_max_bond: 4,
        ..UrsellConfig::default()
    };

    let s_in = vec![0u8; code.m_full];
    let mut tau = vec![PAULI_I; code.n];
    let mut diff_state = BulkLocalDiffState::init(&code, &noise, &topo, &s_in, &tau, &cfg);
    assert!(diff_state.valid);

    tau[5] = PAULI_Z;
    let prop = diff_state
        .propose_local_diff(&code, &noise, &topo, &s_in, &tau, &[5], &[], &cfg)
        .expect("single-qubit flip stays in bulk");
    diff_state.commit_diff(&prop, &s_in, &tau);

    let mut scratch = UrsellScratch::default();
    let full = eval_coset_amplitude(&code, &noise, &topo, &s_in, &tau, 0, &cfg, &mut scratch);
    let diff_pade = eval_dlog_pade(
        &diff_state.coeffs,
        full.kappa_kp,
        cfg.force_pade,
        &mut scratch.pade_scratch,
    );
    let diff_amp = diff_state.log_w0_prod.mul_exp(diff_pade.value);

    let rel = (diff_amp.to_complex() - full.amplitude.to_complex()).norm()
        / full.amplitude.to_complex().norm();
    assert!(
        rel < 1e-12,
        "local-diff Ursell mismatch vs full evaluation on surface-d7: rel={rel:.3e}"
    );

    let k = 4usize;
    let dim = 1usize << k;
    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
    let mut psi = vec![ZERO; dim];
    psi[4] = Complex64::new(inv_s2, 0.0);
    psi[5] = Complex64::new(inv_s2, 0.0);

    let (out0, p0) = apply_logical_t_teleportation_dense(k, &psi, 0, 0);
    let (out1, p1) = apply_logical_t_teleportation_dense(k, &psi, 0, 1);
    assert!((p0 - 0.5).abs() < 1e-14);
    assert!((p1 - 0.5).abs() < 1e-14);

    let e_pi4 = Complex64::new(
        std::f64::consts::FRAC_PI_4.cos(),
        std::f64::consts::FRAC_PI_4.sin(),
    );
    assert!(((out0[5] / out0[4]) - e_pi4).norm() < 1e-14);
    assert!(((out1[5] / out1[4]) - e_pi4).norm() < 1e-14);

    let t_gate = SparseLogicalKraus::logical_t_gate(k, 0);
    let (out_sparse, _) = t_gate.apply_to_dense_ket(&psi);
    assert!(((out_sparse[5] / out_sparse[4]) - e_pi4).norm() < 1e-14);
    let seg = KrausSegmentTree::build(k, &[t_gate.clone(), t_gate]);
    let (out_s2, _) = seg.total().apply_to_dense_ket(&psi);
    assert!(((out_s2[5] / out_s2[4]) - Complex64::new(0.0, 1.0)).norm() < 1e-14);
}

#[test]
fn test_distinct_leak_jump_and_exact_small_n_leakage_mcmc() {
    let code5 = StabilizerCode::five_qubit().unwrap();
    let edges5 = vec![(0, 1), (2, 3)];
    let mut qnoise5 = QutritRoundNoise::uniform(
        &code5, 0.05, 0.03, 0.07, 0.18, 0.41, 0.29, &edges5, 0.06, 0.73,
    );
    qnoise5.schedule = vec![2, 0, 3, 1];
    let cfg_ex = UrsellConfig {
        force_exact_core: true,
        tw_max: 12,
        ..UrsellConfig::default()
    };
    let s_in5 = vec![1u8, 0, 0, 1];
    let s_out5 = vec![0u8, 1, 1, 0];
    let mut cache5: HashMap<Vec<usize>, LeakageSectorBasis> = HashMap::new();
    let mut scratch5 = UrsellScratch::default();
    let mat_union = eval_distinct_leak_jump_via_union_sector(
        &code5,
        &qnoise5,
        &mut cache5,
        &s_in5,
        &[0],
        &s_out5,
        &[1],
        &cfg_ex,
        &mut scratch5,
    )
    .unwrap();
    let sec0 = cache5.get(&vec![0usize]).unwrap();
    let sec1 = cache5.get(&vec![1usize]).unwrap();
    let mat_small =
        eval_distinct_jump_small_n_exact(&code5, &qnoise5, sec0, sec1, &s_in5, &s_out5).unwrap();
    let d_union = mat_union.to_dense_unscaled();
    let d_small = mat_small.to_dense_unscaled();
    let err_jump = max_mat_diff(&d_union, &d_small);
    assert!(
        err_jump < 1e-11,
        "union-sector distinct jump {{0}}->{{1}} mismatch vs exact small-n: {err_jump:.3e}"
    );
    assert!(
        mat_union.log_scale.is_finite() && mat_union.log_scale > -30.0,
        "distinct jump must be non-zero, got log_scale={}",
        mat_union.log_scale
    );

    let surf5 = StabilizerCode::rotated_surface(5).unwrap();
    let edges25 = StabilizerCode::surface_crosstalk_edges(5);
    let qnoise25 = QutritRoundNoise::uniform(
        &surf5, 0.03, 0.015, 0.05, 0.15, 0.2, 0.1, &edges25, 0.03, 0.7,
    );
    let topo25 = PolymerTopology::build(&surf5, &qnoise25.bonds, 2, 2, 8);
    let s0_25 = vec![0u8; surf5.m_full];
    let mut cache25: HashMap<Vec<usize>, LeakageSectorBasis> = HashMap::new();
    let mut scratch25 = UrsellScratch::default();
    let cfg25 = UrsellConfig {
        r_max: 8,
        rho_thresh: 0.25,
        tw_max: 12,
        k_max_chk: 2,
        k_max_bond: 2,
        force_exact_core: false,
        force_pade: false,
    };
    for &(la, lb) in &[
        (&[0usize][..], &[24usize][..]),
        (&[6usize][..], &[7usize][..]),
    ] {
        let tr = eval_leakage_round_transition(
            &surf5,
            &qnoise25,
            &topo25,
            &mut cache25,
            &s0_25,
            la,
            &s0_25,
            lb,
            &cfg25,
            &mut scratch25,
        )
        .unwrap();
        assert!(
            tr.log_scale.is_finite() && tr.log_scale > -50.0,
            "surface-d5 distinct jump {:?}->{:?} returned non-finite/zero log_scale={}",
            la,
            lb,
            tr.log_scale
        );
    }

    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
    let ket_plus = [
        (0usize, Complex64::new(inv_s2, 0.0)),
        (1usize, Complex64::new(inv_s2, 0.0)),
    ];
    let noise5_c = CoherentRoundNoise::uniform_3axis_zz(5, 0.05, 0.03, 0.07, &edges5, 0.04);
    let topo5_c = PolymerTopology::build(&code5, &noise5_c.bonds, 3, 4, 12);
    let qn5_exact = QutritRoundNoise::from_coherent_drag(&code5, &noise5_c, 0.30, 0.73);

    let sv0 = build_code_logical_state(&code5, 0);
    let sv1 = build_code_logical_state(&code5, 1);
    let sv_plus: Vec<Complex64> = sv0
        .iter()
        .zip(&sv1)
        .map(|(&a, &b)| (a + b) * inv_s2)
        .collect();
    let mut or_rho0 = [[ZERO; 2]; 2];
    let mut or_infid = 0.0f64;
    let mut or_total_p = 0.0f64;
    let mut exact_cache: HashMap<Vec<usize>, LeakageSectorBasis> = HashMap::new();
    let mut lams5: Vec<Vec<usize>> = vec![vec![]];
    for q in 0..5 {
        lams5.push(vec![q]);
    }
    for q1 in 0..5 {
        for q2 in (q1 + 1)..5 {
            lams5.push(vec![q1, q2]);
        }
    }
    let mut s1 = vec![0u8; 4];
    let mut s2 = vec![0u8; 4];
    for m1 in 0..16usize {
        for (a, slot) in s1.iter_mut().enumerate().take(4) {
            *slot = ((m1 >> a) & 1) as u8;
        }
        let mut q1 = QutritStatevectorOracle::from_qubit_state(5, &sv_plus);
        q1.apply_round(&code5, &qn5_exact, &s1);
        for m2 in 0..16usize {
            for (a, slot) in s2.iter_mut().enumerate().take(4) {
                *slot = ((m2 >> a) & 1) as u8;
            }
            let mut q2 = q1.clone();
            q2.apply_round(&code5, &qn5_exact, &s2);
            let p_tot = q2.norm_sqr();
            if p_tot < 1e-12 {
                continue;
            }
            let mut w_rec = code5.canonical_destabilizer(&s2);
            let mut improved = true;
            while improved {
                improved = false;
                let mut cw = w_rec.weight();
                for g in &code5.checks {
                    let cand = w_rec.mul(g).without_phase();
                    if cand.weight() < cw {
                        w_rec = cand;
                        cw = w_rec.weight();
                        improved = true;
                    }
                }
            }
            let d_fin = code5.canonical_destabilizer(&s2);
            let corr_l = code5.normalizer_logical_class(&w_rec.mul(&d_fin).without_phase());
            let synds = [s1.clone(), s2.clone()];
            for lam in &lams5 {
                let p_sec = q2.sector_norm_sqr(lam);
                if p_sec < 1e-12 {
                    continue;
                }
                let mat = eval_multi_round_leakage_kraus_cached(
                    &code5,
                    &qn5_exact,
                    &topo5_c,
                    &mut exact_cache,
                    &synds,
                    lam,
                    1,
                    &cfg_ex,
                    &mut scratch5,
                )
                .unwrap();
                let log_dim = 2usize;
                let f_dim = (mat.rows / log_dim).max(1);
                let dense = mat.to_dense_unscaled();
                let mut psi_lf = vec![ZERO; mat.rows];
                for r in 0..mat.rows {
                    psi_lf[r] = (dense[r * 2] + dense[r * 2 + 1]) * inv_s2;
                }
                let mut psi_c = vec![ZERO; mat.rows];
                let xm = corr_l.x_bits as usize;
                let zm = corr_l.z_bits as usize;
                let yph = I_POW[((xm & zm).count_ones() & 3) as usize];
                for l in 0..2 {
                    let ph = if (l & zm) != 0 { -yph } else { yph };
                    for f in 0..f_dim {
                        psi_c[(l ^ xm) * f_dim + f] += ph * psi_lf[l * f_dim + f];
                    }
                }
                let mut rho_s = [[ZERO; 2]; 2];
                for l1 in 0..2 {
                    for l2 in 0..2 {
                        let mut acc = ZERO;
                        for f in 0..f_dim {
                            acc += psi_c[l1 * f_dim + f] * psi_c[l2 * f_dim + f].conj();
                        }
                        rho_s[l1][l2] = acc;
                    }
                }
                let tr = (rho_s[0][0] + rho_s[1][1]).re;
                or_total_p += tr;
                for i in 0..2 {
                    for j in 0..2 {
                        or_rho0[i][j] += rho_s[i][j];
                    }
                }
                let fid_num = 0.5 * (rho_s[0][0] + rho_s[0][1] + rho_s[1][0] + rho_s[1][1]).re;
                or_infid += (tr - fid_num).max(0.0);
            }
        }
    }
    for row in &mut or_rho0 {
        for z in row {
            *z /= or_total_p;
        }
    }
    or_infid /= or_total_p;

    let cfg5_mcmc = BornMcmcConfig {
        num_rounds: 2,
        num_walkers: 8,
        burn_sweeps: 15,
        sample_sweeps: 60,
        thin: 2,
        moves_per_sweep: 6,
        leak_eta: 0.30,
        leak_varphi: 0.73,
        max_leak_cluster_cap: 2,
        seed: 42,
        ursell: cfg_ex,
        ..BornMcmcConfig::default()
    };
    let rep5 = run_born_mcmc(&code5, &noise5_c, &topo5_c, &ket_plus, None, &cfg5_mcmc).unwrap();
    let rho_diff = (0..2)
        .flat_map(|i| (0..2).map(move |j| (rep5.mean_rho_q0[i][j] - or_rho0[i][j]).norm()))
        .fold(0.0f64, f64::max);
    let infid_diff = (rep5.logical_error_rate - or_infid).abs();
    assert!(
        infid_diff < 3.0 * rep5.standard_error.max(0.015) + 0.015 && rho_diff < 0.05,
        "exact 3^5 qutrit MCMC mismatch on [[5,1,3]]: mcmc_pL={:.4e} vs exact={:.4e} (SE={:.4e}), max_drho={:.4e}",
        rep5.logical_error_rate,
        or_infid,
        rep5.standard_error,
        rho_diff
    );
}

#[test]
fn test_active_bposd_conjugated_channel_exact_vs_sv() {
    let code = StabilizerCode::steane().unwrap();
    let edges = vec![(0, 1), (2, 3), (4, 5)];
    let (rx, ry, rz, phi) = (0.12, 0.08, 0.15, 0.06);
    let noise = CoherentRoundNoise::uniform_3axis_zz(7, rx, ry, rz, &edges, phi);
    let topo = PolymerTopology::build(&code, &noise.bonds, 3, 4, 12);
    let bposd = code
        .build_bposd_decoder(0.01, 0.005, 0.015, BpOsdOptions::default())
        .unwrap();

    let mut e0 = vec![PAULI_I; 7];
    e0[0] = PAULI_X;
    let s0 = code.syndrome_from_slice(&e0);
    let c_ff = bposd.decode_syndrome(&s0).unwrap();
    assert_eq!(code.syndrome_full(&c_ff), s0);
    let mut c_paulis = vec![PAULI_I; 7];
    for (q, p) in c_ff.support() {
        c_paulis[q] = p;
    }
    let noise_conj = noise.conjugated_by_pauli(&c_paulis);

    let cfg_ex = UrsellConfig {
        force_exact_core: true,
        tw_max: 12,
        ..UrsellConfig::default()
    };
    let mut scratch = UrsellScratch::default();
    let z_s = vec![0u8; code.m_full];
    let e1 = vec![PAULI_I; 7];
    let (k0, _) = eval_round_sparse_kraus(
        &code,
        &noise,
        &topo,
        &z_s,
        &e0,
        &LogicalPauli::all_for_k(1),
        &cfg_ex,
        &mut scratch,
    );
    let d_s0 = code.canonical_destabilizer(&s0);
    let res_l = code.normalizer_logical_class(&c_ff.mul(&d_s0).without_phase());
    let (k1_conj, _) = eval_round_sparse_kraus(
        &code,
        &noise_conj,
        &topo,
        &z_s,
        &e1,
        &LogicalPauli::all_for_k(1),
        &cfg_ex,
        &mut scratch,
    );
    let (k1_unconj, _) = eval_round_sparse_kraus(
        &code,
        &noise,
        &topo,
        &z_s,
        &e1,
        &LogicalPauli::all_for_k(1),
        &cfg_ex,
        &mut scratch,
    );
    let k_tot_conj = k1_conj
        .mul(&SparseLogicalKraus::logical_pauli(1, res_l))
        .mul(&k0);
    let k_tot_unconj = k1_unconj
        .mul(&SparseLogicalKraus::logical_pauli(1, res_l))
        .mul(&k0);
    let (m_conj, ls_conj) = k_tot_conj.to_mat2();
    let (m_unconj, ls_unconj) = k_tot_unconj.to_mat2();
    let flat_conj: Vec<Complex64> = [m_conj[0][0], m_conj[0][1], m_conj[1][0], m_conj[1][1]]
        .iter()
        .map(|&z| z * ls_conj.exp())
        .collect();
    let flat_unconj: Vec<Complex64> = [
        m_unconj[0][0],
        m_unconj[0][1],
        m_unconj[1][0],
        m_unconj[1][1],
    ]
    .iter()
    .map(|&z| z * ls_unconj.exp())
    .collect();

    let mut k_sv = vec![ZERO; 4];
    let sv_basis = [
        build_code_logical_state(&code, 0),
        build_code_logical_state(&code, 1),
    ];
    let apply_c_ff_sv = |sv: &mut StatevectorBackend| {
        for (q, p) in c_ff.support() {
            let g = match p {
                PAULI_X => Gate::X,
                PAULI_Y => Gate::Y,
                PAULI_Z => Gate::Z,
                _ => continue,
            };
            sv.apply(&Instruction::Gate {
                gate: g,
                targets: smallvec![q],
            })
            .unwrap();
        }
    };
    let apply_base_noise_sv = |sv: &mut StatevectorBackend| {
        for q in 0..7 {
            sv.apply(&Instruction::Gate {
                gate: Gate::Rx(rx),
                targets: smallvec![q],
            })
            .unwrap();
            sv.apply(&Instruction::Gate {
                gate: Gate::Ry(ry),
                targets: smallvec![q],
            })
            .unwrap();
            sv.apply(&Instruction::Gate {
                gate: Gate::Rz(rz),
                targets: smallvec![q],
            })
            .unwrap();
        }
        for &(u, v) in &edges {
            sv.apply(&Instruction::Gate {
                gate: Gate::Rzz(phi),
                targets: smallvec![u, v],
            })
            .unwrap();
        }
    };
    let mut sv = StatevectorBackend::new(42);
    for (col, init_sv) in sv_basis.iter().enumerate() {
        sv.init_from_state(init_sv.clone(), 0).unwrap();
        apply_base_noise_sv(&mut sv);
        let mut cur = sv.state_vector().to_vec();
        for &a in &code.indep_indices {
            let sign = if (s0[a] & 1) == 0 { 1.0 } else { -1.0 };
            let applied = apply_pauli_op_to_sv(&code.checks[a], &cur);
            for (dst, ap) in cur.iter_mut().zip(&applied) {
                *dst = (*dst + *ap * sign) * 0.5;
            }
        }
        sv.init_from_state(cur, 0).unwrap();
        apply_c_ff_sv(&mut sv);
        apply_c_ff_sv(&mut sv);
        apply_base_noise_sv(&mut sv);
        apply_c_ff_sv(&mut sv);
        let mut cur1 = sv.state_vector().to_vec();
        for &a in &code.indep_indices {
            let applied = apply_pauli_op_to_sv(&code.checks[a], &cur1);
            for (dst, ap) in cur1.iter_mut().zip(&applied) {
                *dst = (*dst + *ap) * 0.5;
            }
        }
        for (row, fb) in sv_basis.iter().enumerate() {
            let mut dot = ZERO;
            for (&b, &v) in fb.iter().zip(&cur1) {
                dot += b.conj() * v;
            }
            k_sv[row * 2 + col] = dot;
        }
    }

    let err_plus = max_mat_diff(&flat_conj, &k_sv);
    let neg_sv: Vec<Complex64> = k_sv.iter().map(|&z| -z).collect();
    let err_minus = max_mat_diff(&flat_conj, &neg_sv);
    let err_conj = err_plus.min(err_minus);
    let diff_unconj = max_mat_diff(&flat_conj, &flat_unconj);
    assert!(
        err_conj < 1e-10,
        "conjugated 2-round ActiveBpOsd Kraus mismatch vs SV: {err_conj:.3e}"
    );
    assert!(
        diff_unconj > 1e-4 && diff_unconj > 1e6 * err_conj,
        "conjugated vs unconjugated round-1 channel must differ: diff={diff_unconj:.3e}, err_conj={err_conj:.3e}"
    );

    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
    let ket_plus = [
        (0usize, Complex64::new(inv_s2, 0.0)),
        (1usize, Complex64::new(inv_s2, 0.0)),
    ];
    let cfg_ff = BornMcmcConfig {
        num_rounds: 2,
        num_walkers: 4,
        burn_sweeps: 8,
        sample_sweeps: 24,
        thin: 2,
        feedforward: FeedforwardMode::ActiveBpOsd { block_size: 4 },
        seed: 42,
        ursell: cfg_ex,
        ..BornMcmcConfig::default()
    };
    let rep_ff = run_born_mcmc(&code, &noise, &topo, &ket_plus, Some(&bposd), &cfg_ff).unwrap();
    assert!(rep_ff.diagnostics.delta_pos < 1e-12);
    assert!(rep_ff.diagnostics.accept_rate > 0.1);
}

#[test]
fn test_software_frame_logical_t_consistency() {
    let t_gate = SparseLogicalKraus::logical_t_gate(1, 0);
    let t_dag = SparseLogicalKraus::logical_t_dag_gate(1, 0);
    let (id_m, id_ls) = t_gate.mul(&t_dag).to_mat2();
    let s = id_ls.exp();
    assert!((id_m[0][0] * s - ONE).norm() < 1e-14);
    assert!((id_m[1][1] * s - ONE).norm() < 1e-14);
    assert!((id_m[0][1] * s).norm() < 1e-14);
    assert!((id_m[1][0] * s).norm() < 1e-14);

    for p in [PAULI_I, PAULI_X, PAULI_Y, PAULI_Z] {
        let lp = LogicalPauli::single(0, p);
        let pf = SparseLogicalKraus::logical_pauli(1, lp);
        let direct = pf.mul(&t_gate.mul(&pf));
        let adapted = SparseLogicalKraus::logical_t_in_pauli_frame(1, 0, lp);
        let (md, lsd) = direct.to_mat2();
        let (ma, lsa) = adapted.to_mat2();
        for i in 0..2 {
            for j in 0..2 {
                let d = (md[i][j] * lsd.exp() - ma[i][j] * lsa.exp()).norm();
                assert!(
                    d < 1e-14,
                    "logical_t_in_pauli_frame mismatch for p={p} at ({i},{j}): {d:.3e}"
                );
            }
        }
    }

    let code = StabilizerCode::rotated_surface(5).unwrap();
    let noise = CoherentRoundNoise::uniform_3axis_zz(25, 0.03, 0.015, 0.05, &[], 0.0);
    let topo = PolymerTopology::build(&code, &[], 2, 0, 10);
    let bposd = code
        .build_bposd_decoder(0.001, 0.0005, 0.002, BpOsdOptions::default())
        .unwrap();
    let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
    let ket_plus = [
        (0usize, Complex64::new(inv_s2, 0.0)),
        (1usize, Complex64::new(inv_s2, 0.0)),
    ];
    let cfg = BornMcmcConfig {
        num_rounds: 4,
        num_walkers: 4,
        burn_sweeps: 8,
        sample_sweeps: 24,
        thin: 2,
        moves_per_sweep: 8,
        logical_t_inject_round: Some(2),
        feedforward: FeedforwardMode::SoftwareFrame,
        seed: 42,
        ursell: UrsellConfig {
            r_max: 10,
            rho_thresh: 0.25,
            tw_max: 12,
            k_max_chk: 2,
            k_max_bond: 0,
            force_exact_core: false,
            force_pade: false,
        },
        ..BornMcmcConfig::default()
    };
    let rep = run_born_mcmc(&code, &noise, &topo, &ket_plus, Some(&bposd), &cfg).unwrap();
    let expected_rho01 = Complex64::new(
        0.5 * std::f64::consts::FRAC_PI_4.cos(),
        -0.5 * std::f64::consts::FRAC_PI_4.sin(),
    );
    assert!(
        rep.logical_error_rate < 0.02,
        "SoftwareFrame+T logical error rate too high: {:.4e}",
        rep.logical_error_rate
    );
    assert!(
        (rep.mean_rho_q0[0][1] - expected_rho01).norm() < 0.05,
        "SoftwareFrame+T mean_rho_q0[0][1]={:?} diverged from T|+> ideal {:?}",
        rep.mean_rho_q0[0][1],
        expected_rho01
    );
    assert!(rep.diagnostics.delta_pos < 1e-12);
}

#[test]
fn test_core_elim_exact_scaling() {
    let a = ScaledComplex::from_val_and_log(Complex64::new(0.0, 1.0), -400.0);
    let b = ScaledComplex::from_val_and_log(Complex64::new(0.0, -1.0), -250.0);
    let c = a.mul(b);
    assert!((c.log_scale - (-650.0)).abs() < 1e-12);
    assert!((c.val - ONE).norm() < 1e-12);
    let mut scratch = CoreElimScratch::default();
    let _ = &mut scratch;
}

fn eval_2round_oracle_empty_sector_kraus(
    code: &StabilizerCode,
    noise: &QutritRoundNoise,
    syndromes: &[Vec<u8>],
) -> Vec<Complex64> {
    let sv0 = build_code_logical_state(code, 0);
    let sv1 = build_code_logical_state(code, 1);
    let mut q_or0 = QutritStatevectorOracle::from_qubit_state(code.n, &sv0);
    let mut q_or1 = QutritStatevectorOracle::from_qubit_state(code.n, &sv1);
    for s_r in syndromes {
        q_or0.apply_round(code, noise, s_r);
        q_or1.apply_round(code, noise, s_r);
    }
    let d_last = code.canonical_destabilizer(syndromes.last().unwrap());
    let fb0 = apply_pauli_op_to_sv(&d_last, &sv0);
    let fb1 = apply_pauli_op_to_sv(&d_last, &sv1);
    let sec_or0 = q_or0.extract_sector(&[]);
    let sec_or1 = q_or1.extract_sector(&[]);
    let mut k_or = vec![ZERO; 4];
    for (col, sec_v) in [&sec_or0, &sec_or1].iter().enumerate() {
        for (row, fb) in [&fb0, &fb1].iter().enumerate() {
            let mut dot = ZERO;
            for (&b, &k) in fb.iter().zip(sec_v.iter()) {
                dot += b.conj() * k;
            }
            k_or[row * 2 + col] = dot;
        }
    }
    k_or
}

#[test]
fn test_steane_seepage_destabilizer_phase_matches_oracle() {
    let code = StabilizerCode::steane().unwrap();
    let mut neg_syndromes: Vec<Vec<u8>> = Vec::new();
    for mask in 1usize..(1usize << code.m_full) {
        let s: Vec<u8> = (0..code.m_full).map(|a| ((mask >> a) & 1) as u8).collect();
        let ph = code.canonical_destabilizer(&s).phase_complex();
        if (ph - Complex64::new(-1.0, 0.0)).norm() < 1e-12 {
            neg_syndromes.push(s);
            if neg_syndromes.len() == 2 {
                break;
            }
        }
    }
    assert!(
        !neg_syndromes.is_empty(),
        "Steane code must have syndromes with d_out.phase_complex() == -1"
    );

    let edges = vec![(0, 1), (2, 3), (4, 5)];
    let mut noise =
        QutritRoundNoise::uniform(&code, 0.06, 0.04, 0.08, 0.0, 0.37, 0.23, &edges, 0.05, 0.61);
    // Restrict leakage to 2 qubits (< d = 3) so max_leaked = 2 is exact with zero truncation.
    for q in 0..2 {
        noise.qutrit_unitaries[q] = QutritUnitary::drag_3axis(0.06, 0.04, 0.08, 0.30, 0.37, 0.23);
    }
    let topo = PolymerTopology::build(&code, &noise.bonds, 3, 4, 12);
    let cfg_exact = UrsellConfig {
        force_exact_core: true,
        tw_max: 12,
        ..UrsellConfig::default()
    };

    let s_r1 = vec![1u8, 0, 0, 0, 1, 0];
    for (idx, s_r2) in neg_syndromes.iter().enumerate() {
        let synds = [s_r1.clone(), s_r2.clone()];
        let k_hpk =
            eval_multi_round_leakage_kraus(&code, &noise, &topo, &synds, &[], 2, &cfg_exact)
                .unwrap()
                .to_dense_unscaled();
        let k_or = eval_2round_oracle_empty_sector_kraus(&code, &noise, &synds);
        let diff = max_mat_diff(&k_hpk, &k_or);
        assert!(
            diff < 1e-12,
            "Steane 2-round seepage mismatch (case {idx}) vs 3^7 oracle: max_diff={diff:.3e}"
        );
    }
}

#[test]
fn test_seepage_ordered_noncommuting_crosstalk_matches_oracle() {
    let code = StabilizerCode::five_qubit().unwrap();
    let bond_xx = CrosstalkBond::new(0, 1, PAULI_X, PAULI_X, 0.3);
    let bond_zz = CrosstalkBond::new(1, 2, PAULI_Z, PAULI_Z, 0.4);
    let bond_yy = CrosstalkBond::new(0, 1, PAULI_Y, PAULI_Y, 0.25);

    let cfg_exact = UrsellConfig {
        force_exact_core: true,
        tw_max: 12,
        ..UrsellConfig::default()
    };
    let synds = [vec![1u8, 0, 0, 1], vec![0u8, 1, 1, 0]];

    for (label, bonds) in [
        ("xx_then_zz", vec![bond_xx, bond_zz]),
        ("zz_then_xx", vec![bond_zz, bond_xx]),
        ("xx_zz_yy", vec![bond_xx, bond_zz, bond_yy]),
    ] {
        let mut noise =
            QutritRoundNoise::uniform(&code, 0.05, 0.03, 0.07, 0.0, 0.41, 0.29, &[], 0.0, 0.73);
        noise.bonds = bonds;
        noise.schedule = vec![2, 0, 3, 1];
        // Restrict leakage to 2 qubits (< d = 3) so max_leaked = 2 is exact with zero truncation.
        for q in 0..2 {
            noise.qutrit_unitaries[q] =
                QutritUnitary::drag_3axis(0.05, 0.03, 0.07, 0.30, 0.41, 0.29);
        }
        let topo = PolymerTopology::build(&code, &noise.bonds, 3, 4, 12);
        let k_hpk =
            eval_multi_round_leakage_kraus(&code, &noise, &topo, &synds, &[], 2, &cfg_exact)
                .unwrap()
                .to_dense_unscaled();
        let k_or = eval_2round_oracle_empty_sector_kraus(&code, &noise, &synds);
        let diff = max_mat_diff(&k_hpk, &k_or);
        assert!(
            diff < 1e-12,
            "[[5,1,3]] 2-round seepage non-commuting crosstalk mismatch ({label}): max_diff={diff:.3e}"
        );
    }
}

#[test]
fn test_overcomplete_code_above_192_checks_gf2_words() {
    for &n in &[196usize, 264usize] {
        let m_indep = n - 1;
        let defect_q = m_indep - 1;

        let mut base_checks = Vec::with_capacity(m_indep);
        for q in 0..m_indep {
            base_checks.push(PauliOp::from_terms(n, &[(q, PAULI_Z)]));
        }
        let lx = vec![PauliOp::from_terms(n, &[(n - 1, PAULI_X)])];
        let lz = vec![PauliOp::from_terms(n, &[(n - 1, PAULI_Z)])];

        let mut over_checks = base_checks.clone();
        over_checks.push(PauliOp::from_terms(n, &[(0, PAULI_Z), (defect_q, PAULI_Z)]));

        let code_base = StabilizerCode::new(
            format!("base-{n}q"),
            n,
            1,
            base_checks,
            Some((lx.clone(), lz.clone())),
        )
        .unwrap();
        let code_over =
            StabilizerCode::new(format!("over-{n}q"), n, 1, over_checks, Some((lx, lz))).unwrap();
        assert_eq!(code_base.m, m_indep);
        assert_eq!(code_base.r_over, 0);
        assert_eq!(code_over.m, m_indep);
        assert_eq!(code_over.r_over, 1);

        let noise = CoherentRoundNoise::uniform_3axis_zz(n, 0.05, 0.03, 0.07, &[], 0.0);
        let topo_base = PolymerTopology::build(&code_base, &[], 2, 0, 10);
        let topo_over = PolymerTopology::build(&code_over, &[], 2, 0, 10);
        let cfg = UrsellConfig {
            r_max: 10,
            rho_thresh: 0.25,
            tw_max: 12,
            k_max_chk: 2,
            k_max_bond: 0,
            force_exact_core: false,
            force_pade: false,
        };

        let s_base = vec![0u8; code_base.m_full];
        let s_over = vec![0u8; code_over.m_full];
        let mut scratch = UrsellScratch::default();

        // Single defect on defect_q (>= 192) pulls check defect_q into core; dual defect on
        // (0, defect_q) pulls both plus redundant check Z_0 Z_{defect_q} into core so RREF
        // must evict only the redundant check while keeping bulk checks at pos >= 192 intact.
        for &(label, defects) in &[
            ("single_high_pos", &[defect_q][..]),
            ("dual_with_redundant_core", &[0usize, defect_q][..]),
        ] {
            let mut tau = vec![PAULI_I; n];
            for &q in defects {
                tau[q] = PAULI_X;
            }

            let out_base = eval_coset_amplitude(
                &code_base,
                &noise,
                &topo_base,
                &s_base,
                &tau,
                0,
                &cfg,
                &mut scratch,
            );
            let out_over = eval_coset_amplitude(
                &code_over,
                &noise,
                &topo_over,
                &s_over,
                &tau,
                0,
                &cfg,
                &mut scratch,
            );

            // Exact closed-form amplitude for disjoint Z_0..Z_{m-1} checks.
            let mut exact = ScaledComplex::ONE;
            for (q, &tq) in tau.iter().enumerate() {
                let mut sum_q = noise.u_pauli[q][tq as usize];
                if q < m_indep {
                    let zp = super::pauli::PAULI_MUL_OP[PAULI_Z as usize][tq as usize];
                    let zph = super::pauli::PAULI_MUL_PHASE[PAULI_Z as usize][tq as usize];
                    sum_q += noise.u_pauli[q][zp as usize] * I_POW[zph as usize];
                }
                exact = exact.mul_complex(sum_q);
            }

            let ratio_bo = out_over.amplitude.div(out_base.amplitude).to_complex();
            let ratio_ex = out_over.amplitude.div(exact).to_complex();
            assert!(
                (ratio_bo - ONE).norm() < 1e-12,
                "overcomplete {n}q ({label}) diverged from non-redundant code: ratio={ratio_bo:?}"
            );
            assert!(
                (ratio_ex - ONE).norm() < 1e-5,
                "overcomplete {n}q ({label}) diverged from exact amplitude: ratio={ratio_ex:?}"
            );
        }
    }
}
