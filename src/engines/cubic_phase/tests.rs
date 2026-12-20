use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_4};

use num_complex::Complex64;
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use super::*;
use crate::backend::Backend;
use crate::backend::statevector::StatevectorBackend;
use crate::circuit::builder::CircuitBuilder;

fn sv_backend_from_circuit(circuit: &Circuit) -> StatevectorBackend {
    let mut sv = StatevectorBackend::new(42);
    sv.init(circuit.num_qubits, 0).unwrap();
    for inst in &circuit.instructions {
        sv.apply(inst).unwrap();
    }
    sv
}

fn sv_from_circuit(circuit: &Circuit) -> Vec<Complex64> {
    sv_backend_from_circuit(circuit)
        .export_statevector()
        .unwrap()
}

fn rm15_encoder_cx_gates(base: usize) -> Vec<(usize, usize)> {
    let pivots = [0usize, 1, 3, 7, 14];
    let mut cx = Vec::new();
    for q in 0..15 {
        if pivots.contains(&q) {
            continue;
        }
        let idx = (q + 1) as u32;
        if (idx & 1) != 0 {
            cx.push((base, base + q));
        }
        if (idx & 2) != 0 {
            cx.push((base + 1, base + q));
        }
        if (idx & 4) != 0 {
            cx.push((base + 3, base + q));
        }
        if (idx & 8) != 0 {
            cx.push((base + 7, base + q));
        }
        if (idx.count_ones() & 1) == 0 {
            cx.push((base + 14, base + q));
        }
    }
    cx.push((base, base + 14));
    cx.push((base + 1, base + 14));
    cx.push((base + 3, base + 14));
    cx.push((base + 7, base + 14));
    cx
}

#[test]
fn hypergraph_c3_matches_statevector_on_16q_random_ccz_and_cliffords() {
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let n = 16;
    let mut cb = CircuitBuilder::new(n);
    for q in 0..n {
        cb.h(q);
    }
    for q in 0..n {
        match rng.random_range(0..4) {
            1 => {
                cb.s(q);
            }
            2 => {
                cb.z(q);
            }
            3 => {
                cb.sdg(q);
            }
            _ => {}
        }
    }
    for _ in 0..32 {
        let a = rng.random_range(0..n);
        let mut b = rng.random_range(0..n);
        while b == a {
            b = rng.random_range(0..n);
        }
        cb.cz(a, b);
    }
    for _ in 0..60 {
        let a = rng.random_range(0..n);
        let mut b = rng.random_range(0..n);
        while b == a {
            b = rng.random_range(0..n);
        }
        let mut c = rng.random_range(0..n);
        while c == a || c == b {
            c = rng.random_range(0..n);
        }
        cb.h(c).ccx(a, b, c).h(c);
    }
    for _ in 0..48 {
        let a = rng.random_range(0..n);
        let mut b = rng.random_range(0..n);
        while b == a {
            b = rng.random_range(0..n);
        }
        match rng.random_range(0..11) {
            0 => {
                cb.h(a);
            }
            1 => {
                cb.s(a);
            }
            2 => {
                cb.sdg(a);
            }
            3 => {
                cb.x(a);
            }
            4 => {
                cb.y(a);
            }
            5 => {
                cb.z(a);
            }
            6 => {
                cb.sx(a);
            }
            7 => {
                cb.sxdg(a);
            }
            8 => {
                cb.cx(a, b);
            }
            9 => {
                cb.cz(a, b);
            }
            _ => {
                cb.swap(a, b);
            }
        }
    }
    let circ = cb.build();
    let hg = HypergraphC3::from_circuit(&circ).expect("circuit should match HypergraphC3");
    let sv = sv_backend_from_circuit(&circ);

    let mut obs = PauliObservable::new();
    let mut all_terms = Vec::with_capacity(50);
    for &w in &[1usize, 2, 4, 8, 16] {
        for _ in 0..10 {
            let mut qs: Vec<usize> = (0..n).collect();
            for i in 0..w {
                let j = rng.random_range(i..n);
                qs.swap(i, j);
            }
            let terms: Vec<PauliTerm> = qs[..w]
                .iter()
                .map(|&q| match rng.random_range(0..3) {
                    0 => PauliTerm::x(q),
                    1 => PauliTerm::y(q),
                    _ => PauliTerm::z(q),
                })
                .collect();
            obs.add_term(0.25, terms.clone()).unwrap();
            all_terms.push(terms);
        }
    }
    let wants = sv.pauli_expectations(&all_terms).unwrap();
    let mut want_obs = 0.0;
    for (terms, want) in all_terms.iter().zip(wants) {
        let got = hg.expect_pauli(terms).unwrap();
        assert!(
            (got - want).abs() < 1e-12,
            "weight {}: got {got}, want {want}",
            terms.len()
        );
        want_obs += 0.25 * want;
    }
    let got_obs = hg.expect_observable(&obs).unwrap();
    assert!((got_obs - want_obs).abs() < 1e-11);
}

#[test]
fn hypergraph_c3_scales_to_200q_with_5000_ccz() {
    let mut rng = ChaCha8Rng::seed_from_u64(0xDEAD_BEEF);
    let n = 200;
    let mut hg = HypergraphC3::new(n);
    for _ in 0..5_000 {
        let a = rng.random_range(0..n);
        let mut b = rng.random_range(0..n);
        while b == a {
            b = rng.random_range(0..n);
        }
        let mut c = rng.random_range(0..n);
        while c == a || c == b {
            c = rng.random_range(0..n);
        }
        hg.add_ccz(a, b, c);
    }
    let val = hg.expect_pauli(&[PauliTerm::x(0)]).unwrap();
    assert!(val.is_finite() && val.abs() <= 1.0);
}

#[test]
fn hypergraph_c3_rejects_duplicate_observable_qubits_and_malformed_targets() {
    let hg = HypergraphC3::new(4);
    let err = hg
        .expect_pauli(&[PauliTerm::x(0), PauliTerm::z(0)])
        .unwrap_err();
    assert!(matches!(err, PrismError::InvalidParameter { .. }));

    let mut bad_cz = Circuit::new(3, 0);
    for q in 0..3 {
        bad_cz.instructions.push(Instruction::Gate {
            gate: Gate::H,
            targets: smallvec::smallvec![q],
        });
    }
    bad_cz.instructions.push(Instruction::Gate {
        gate: Gate::Cz,
        targets: smallvec::smallvec![1, 1],
    });
    assert!(HypergraphC3::from_circuit(&bad_cz).is_none());
}

#[test]
fn rm15_distillation_noiseless_and_noisy_matches_statevector_at_rank_one() {
    let enc = rm15_encoder_cx_gates(0);
    type Rm15Case<'a> = (&'a [(usize, u8)], [bool; 4], f64);
    let cases: &[Rm15Case<'_>] = &[
        (&[], [false, false, false, false], 1.0),
        (&[(5, 2)], [false, false, false, false], 0.0),
        (&[(6, 0)], [false, false, false, false], 0.5),
        (&[(11, 1)], [false, false, false, false], 0.5),
        (&[(2, 0), (9, 0)], [false, false, false, false], 0.25),
    ];

    for &(faults, synd, want_prob) in cases {
        let mut cb = CircuitBuilder::new(15);
        for &p in &[0usize, 1, 3, 7, 14] {
            cb.h(p);
        }
        for &(c, t) in &enc {
            cb.cx(c, t);
        }
        for &(q, k) in faults {
            match k {
                0 => {
                    cb.x(q);
                }
                1 => {
                    cb.y(q);
                }
                _ => {
                    cb.z(q);
                }
            }
        }
        for q in 0..15 {
            cb.t(q);
        }
        for &(c, t) in enc.iter().rev() {
            cb.cx(c, t);
        }
        for &p in &[0usize, 1, 3, 7] {
            cb.h(p);
        }
        let circ = cb.build();

        let mut want_sv = sv_from_circuit(&circ);
        for (idx, a) in want_sv.iter_mut().enumerate() {
            for (&cq, &want_bit) in [0usize, 1, 3, 7].iter().zip(&synd) {
                if (((idx >> cq) & 1) != 0) != want_bit {
                    *a = Complex64::new(0.0, 0.0);
                    break;
                }
            }
        }

        let mut st = CubicPhaseState::from_circuit(&circ, CubicPhaseOptions::default()).unwrap();
        for (&cq, &want_bit) in [0usize, 1, 3, 7].iter().zip(&synd) {
            st.project_z(cq, want_bit).unwrap();
        }
        assert_eq!(st.max_rank(), 1);
        let got_sv = st.to_statevector().unwrap();
        let max_err = want_sv
            .iter()
            .zip(&got_sv)
            .map(|(a, b)| (a - b).norm())
            .fold(0.0_f64, f64::max);
        let got_prob: f64 = got_sv.iter().map(Complex64::norm_sqr).sum();
        assert!(max_err < 1e-12, "max_err = {max_err}");
        assert!((got_prob - want_prob).abs() < 1e-12);
    }
}

#[test]
fn gidney_cultivation_ch_xy_check_matches_statevector_on_t_and_steane_code() {
    let hxy_mat = [
        [
            Complex64::new(0.0, 0.0),
            Complex64::new(FRAC_1_SQRT_2, -FRAC_1_SQRT_2),
        ],
        [
            Complex64::new(FRAC_1_SQRT_2, FRAC_1_SQRT_2),
            Complex64::new(0.0, 0.0),
        ],
    ];

    let mut cb1 = CircuitBuilder::new(2);
    cb1.h(0).t(0);
    cb1.h(1).cu(hxy_mat, 1, 0).h(1);
    let circ1 = cb1.build();
    let want1 = sv_from_circuit(&circ1);
    let st1 = CubicPhaseState::from_circuit(&circ1, CubicPhaseOptions::default()).unwrap();
    let got1 = st1.to_statevector().unwrap();
    let err1 = want1
        .iter()
        .zip(&got1)
        .map(|(a, b)| (a - b).norm())
        .fold(0.0_f64, f64::max);
    assert!(err1 < 1e-12, "single-qubit C-H_XY err = {err1}");
    let p_anc0: f64 = got1
        .iter()
        .enumerate()
        .filter(|&(idx, _)| (idx >> 1) & 1 == 0)
        .map(|(_, a)| a.norm_sqr())
        .sum();
    assert!((p_anc0 - 1.0).abs() < 1e-12);

    let mut cb_cult = CircuitBuilder::new(8);
    cb_cult.h(0).h(1).h(3).h(2).t(2);
    cb_cult.cx(2, 4).cx(2, 5);
    cb_cult.cx(0, 2).cx(0, 4).cx(0, 6);
    cb_cult.cx(1, 2).cx(1, 5).cx(1, 6);
    cb_cult.cx(3, 4).cx(3, 5).cx(3, 6);
    cb_cult.h(7);
    for q in 0..7 {
        cb_cult.cu(hxy_mat, 7, q);
    }
    cb_cult.h(7);
    let circ_cult = cb_cult.build();

    let want_cult = sv_from_circuit(&circ_cult);
    let mut st_cult =
        CubicPhaseState::from_circuit(&circ_cult, CubicPhaseOptions::default()).unwrap();
    let got_cult = st_cult.to_statevector().unwrap();
    let err_cult = want_cult
        .iter()
        .zip(&got_cult)
        .map(|(a, b)| (a - b).norm())
        .fold(0.0_f64, f64::max);
    assert!(
        err_cult < 1e-12,
        "Steane cultivation C-H_XY err = {err_cult}"
    );
    st_cult.project_z(7, false).unwrap();
    let post_sv = st_cult.to_statevector().unwrap();
    let p_pass: f64 = post_sv.iter().map(Complex64::norm_sqr).sum();
    let want_pass: f64 = want_cult
        .iter()
        .enumerate()
        .filter(|&(idx, _)| (idx >> 7) & 1 == 0)
        .map(|(_, a)| a.norm_sqr())
        .sum();
    assert!((p_pass - want_pass).abs() < 1e-12);
    assert!(
        st_cult.max_rank() <= 4,
        "unexpectedly high rank {} on Steane C-H_XY cultivation",
        st_cult.max_rank()
    );
}

#[test]
fn cubic_phase_preserves_high_qubit_superposition_and_row_rank() {
    let mut st_wide = CubicPhaseState::zero_state(200, CubicPhaseOptions::default());
    for q in 0..200 {
        st_wide.apply_h(q).unwrap();
    }
    assert_eq!(st_wide.rank(), 1);
    assert_eq!(st_wide.branches[0].num_vars(), 200);
    assert!((st_wide.branches[0].c.norm_sqr() - 1.0).abs() < 1e-12);
    for q in 0..200 {
        st_wide.apply_h(q).unwrap();
    }
    assert_eq!(st_wide.rank(), 1);
    assert_eq!(st_wide.branches[0].num_vars(), 0);
    assert!((st_wide.branches[0].c - Complex64::new(1.0, 0.0)).norm() < 1e-12);

    let mut cb = CircuitBuilder::new(3);
    cb.h(0).h(1).h(2);
    for step in 0..65 {
        cb.cx(0, 1).h(0);
        if step == 10 {
            cb.t(1).cu(Gate::S.matrix_2x2(), 1, 2);
        }
        if step == 30 {
            cb.ccx(0, 1, 2);
        }
    }
    cb.t(1);
    let circ = cb.build();
    let want = sv_from_circuit(&circ);
    let st = CubicPhaseState::from_circuit(&circ, CubicPhaseOptions::default()).unwrap();
    for br in &st.branches {
        assert!(br.num_vars() <= 3, "row rank exceeded n: {}", br.num_vars());
    }
    let got = st.to_statevector().unwrap();
    let err = want
        .iter()
        .zip(&got)
        .map(|(a, b)| (a - b).norm())
        .fold(0.0_f64, f64::max);
    assert!(err < 1e-11, "repeated CX-H-C3 drift err = {err}");
}

#[test]
fn cubic_phase_covers_rz_p_swap_sx_cs_ccx_and_validates_inputs() {
    let mut cb = CircuitBuilder::new(4);
    cb.h(0)
        .h(1)
        .h(2)
        .p(3.0 * FRAC_PI_4, 0)
        .rz(-5.0 * FRAC_PI_4, 1)
        .sx(2)
        .sxdg(3)
        .swap(0, 3)
        .cu(Gate::S.matrix_2x2(), 0, 1)
        .ccx(0, 1, 2)
        .h(1);
    let circ = cb.build();
    let want = sv_from_circuit(&circ);
    let st = CubicPhaseState::from_circuit(&circ, CubicPhaseOptions::default()).unwrap();
    let got = st.to_statevector().unwrap();
    let err = want
        .iter()
        .zip(&got)
        .map(|(a, b)| (a - b).norm())
        .fold(0.0_f64, f64::max);
    assert!(err < 1e-12, "mixed C3 gate set err = {err}");

    let mut s = CubicPhaseState::zero_state(3, CubicPhaseOptions::default());
    assert!(matches!(
        s.apply_cx(1, 1),
        Err(PrismError::InvalidParameter { .. })
    ));
    assert!(matches!(
        s.apply_swap(0, 0),
        Err(PrismError::InvalidParameter { .. })
    ));
    assert!(matches!(
        s.apply_cs(2, 2),
        Err(PrismError::InvalidParameter { .. })
    ));
    assert!(matches!(
        s.apply_ccz(0, 1, 0),
        Err(PrismError::InvalidParameter { .. })
    ));
    assert!(matches!(
        s.apply_ch_xy(1, 1),
        Err(PrismError::InvalidParameter { .. })
    ));
    assert!(matches!(
        s.apply_ccx(0, 2, 2),
        Err(PrismError::InvalidParameter { .. })
    ));

    let mut huge = CircuitBuilder::new(1);
    huge.p(1e20, 0);
    assert!(matches!(
        CubicPhaseState::from_circuit(&huge.build(), CubicPhaseOptions::default()),
        Err(PrismError::BackendUnsupported { .. })
    ));
    let mut nan_p = Circuit::new(1, 0);
    nan_p.instructions.push(crate::circuit::Instruction::Gate {
        gate: Gate::P(f64::NAN),
        targets: crate::circuit::SmallVec::from_slice(&[0]),
    });
    assert!(matches!(
        CubicPhaseState::from_circuit(&nan_p, CubicPhaseOptions::default()),
        Err(PrismError::BackendUnsupported { .. })
    ));
}

#[test]
fn cubic_phase_enforces_rank_and_cubic_caps_without_corrupting_state() {
    let opts = CubicPhaseOptions {
        max_rank: 1,
        max_cubic_terms: 4,
    };
    let mut st = CubicPhaseState::zero_state(6, opts);
    for q in 0..6 {
        st.apply_h(q).unwrap();
    }
    for q in 1..6 {
        st.apply_cx(0, q).unwrap();
    }
    for q in 0..5 {
        st.apply_cx(q, 5).unwrap();
    }
    let err = st.apply_t(5).unwrap_err();
    assert!(matches!(err, PrismError::BackendUnsupported { .. }));

    let mut st_rank = CubicPhaseState::zero_state(
        3,
        CubicPhaseOptions {
            max_rank: 1,
            max_cubic_terms: 64,
        },
    );
    st_rank.apply_h(0).unwrap();
    st_rank.apply_h(1).unwrap();
    st_rank.apply_h(2).unwrap();
    st_rank.apply_ccz(0, 1, 2).unwrap();
    let before = st_rank.to_statevector().unwrap();
    assert!(matches!(
        st_rank.apply_h(0),
        Err(PrismError::BackendUnsupported { .. })
    ));
    let after = st_rank.to_statevector().unwrap();
    let diff = before
        .iter()
        .zip(&after)
        .map(|(a, b)| (a - b).norm())
        .fold(0.0_f64, f64::max);
    assert!(diff < 1e-12, "failed apply_h mutated state by {diff}");
}
