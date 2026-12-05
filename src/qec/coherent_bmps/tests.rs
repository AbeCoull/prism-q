use super::*;
use crate::backend::Backend;
use crate::backend::statevector::StatevectorBackend;
use crate::circuit::builder::CircuitBuilder;

fn rho_bloch(rho: &[[Complex64; 2]; 2]) -> [f64; 3] {
    let tr = (rho[0][0] + rho[1][1]).re;
    if tr <= 0.0 {
        return [0.0, 0.0, 0.0];
    }
    [
        (rho[0][1] + rho[1][0]).re / tr,
        (rho[1][0] - rho[0][1]).im / tr,
        (rho[0][0] - rho[1][1]).re / tr,
    ]
}

fn exact_d3_codeword_sv(code: &CoherentSurfaceCode, plus_state: bool) -> Vec<Complex64> {
    assert_eq!(code.d, 3);
    let dim = 1usize << 9;
    let mut sv = vec![ZERO; dim];
    sv[0] = ONE;
    for xs in &code.x_stabs {
        let mut xmask = 0usize;
        for &q in xs {
            xmask |= 1usize << q;
        }
        let mut next = vec![ZERO; dim];
        for i in 0..dim {
            next[i] = 0.5 * (sv[i] + sv[i ^ xmask]);
        }
        sv = next;
    }
    if plus_state {
        let mut xl_mask = 0usize;
        for (q, &b) in code.x_logical.iter().enumerate() {
            if b {
                xl_mask |= 1usize << q;
            }
        }
        let mut next = vec![ZERO; dim];
        for i in 0..dim {
            next[i] = sv[i] + sv[i ^ xl_mask];
        }
        sv = next;
    }
    let norm = sv.iter().map(Complex64::norm_sqr).sum::<f64>().sqrt();
    for a in &mut sv {
        *a /= norm;
    }
    sv
}

fn project_d3_sv_to_logical(
    code: &CoherentSurfaceCode,
    sv: &[Complex64],
    ket0_l: &[Complex64],
    ket1_l: &[Complex64],
    s_x: &[bool],
    s_z: &[bool],
) -> (f64, [[Complex64; 2]; 2]) {
    let dim = 1usize << 9;
    let mut proj = sv.to_vec();
    for (u, xs) in code.x_stabs.iter().enumerate() {
        let sgn = if s_x[u] { -1.0 } else { 1.0 };
        let mut xmask = 0usize;
        for &q in xs {
            xmask |= 1usize << q;
        }
        let mut next = vec![ZERO; dim];
        for i in 0..dim {
            next[i] = 0.5 * (proj[i] + sgn * proj[i ^ xmask]);
        }
        proj = next;
    }
    for (v, zs) in code.z_stabs.iter().enumerate() {
        let want = u32::from(s_z[v]);
        let mut zmask = 0usize;
        for &q in zs {
            zmask |= 1usize << q;
        }
        for (i, a) in proj.iter_mut().enumerate() {
            if ((i & zmask).count_ones() & 1) != want {
                *a = ZERO;
            }
        }
    }
    let (e_x0, e_z0) = code.canonical_rep(s_x, s_z);
    let mut xm = 0usize;
    let mut zm = 0usize;
    for q in 0..9 {
        if e_x0[q] {
            xm |= 1usize << q;
        }
        if e_z0[q] {
            zm |= 1usize << q;
        }
    }
    let mut rec = vec![ZERO; dim];
    for (i, slot) in rec.iter_mut().enumerate() {
        let j = i ^ xm;
        let sgn = if (i & zm).count_ones() & 1 != 0 {
            -1.0
        } else {
            1.0
        };
        *slot = sgn * proj[j];
    }
    let a0: Complex64 = ket0_l.iter().zip(&rec).map(|(b, k)| b.conj() * k).sum();
    let a1: Complex64 = ket1_l.iter().zip(&rec).map(|(b, k)| b.conj() * k).sum();
    let p = a0.norm_sqr() + a1.norm_sqr();
    let rho = [
        [a0 * a0.conj(), a0 * a1.conj()],
        [a1 * a0.conj(), a1 * a1.conj()],
    ];
    (p, rho)
}

fn exact_d3_dm_t1_rz(
    code: &CoherentSurfaceCode,
    ket_init: &[Complex64],
    ez: f64,
    gamma: f64,
) -> Vec<(f64, [[Complex64; 2]; 2])> {
    let ket0 = exact_d3_codeword_sv(code, false);
    let mut xl_mask = 0usize;
    for (q, &b) in code.x_logical.iter().enumerate() {
        if b {
            xl_mask |= 1usize << q;
        }
    }
    let ket1: Vec<Complex64> = (0..(1 << 9)).map(|i| ket0[i ^ xl_mask]).collect();

    let mut cb_rz = CircuitBuilder::new(9);
    for q in 0..9 {
        cb_rz.rz(ez, q);
    }
    let circ_rz = cb_rz.build();
    let mut sv = StatevectorBackend::new(42);
    sv.init_from_amplitudes(ket_init.to_vec(), 0).unwrap();
    for inst in &circ_rz.instructions {
        sv.apply(inst).unwrap();
    }
    let after_rz = sv.export_statevector().unwrap();

    let dim = 1usize << 9;
    let mut rho = vec![ZERO; dim * dim];
    for r in 0..dim {
        for c in 0..dim {
            rho[r * dim + c] = after_rz[r] * after_rz[c].conj();
        }
    }
    let s1g = (1.0 - gamma).sqrt();
    for q in 0..9 {
        let bit = 1usize << q;
        let mut next = vec![ZERO; dim * dim];
        for r in 0..dim {
            let rb = (r & bit) != 0;
            for c in 0..dim {
                let cb = (c & bit) != 0;
                let val = rho[r * dim + c];
                if val == ZERO {
                    continue;
                }
                let f0 = match (rb, cb) {
                    (false, false) => 1.0,
                    (false, true) | (true, false) => s1g,
                    (true, true) => 1.0 - gamma,
                };
                next[r * dim + c] += f0 * val;
                if rb && cb {
                    next[(r ^ bit) * dim + (c ^ bit)] += gamma * val;
                }
            }
        }
        rho = next;
    }

    let mut results = Vec::with_capacity(256);
    for smask in 0..256usize {
        let s_x: Vec<bool> = (0..4).map(|u| ((smask >> u) & 1) != 0).collect();
        let s_z: Vec<bool> = (0..4).map(|v| ((smask >> (4 + v)) & 1) != 0).collect();
        let (e_x0, e_z0) = code.canonical_rep(&s_x, &s_z);
        let mut xm = 0usize;
        let mut zm = 0usize;
        for q in 0..9 {
            if e_x0[q] {
                xm |= 1usize << q;
            }
            if e_z0[q] {
                zm |= 1usize << q;
            }
        }
        let mut b0 = vec![ZERO; dim];
        let mut b1 = vec![ZERO; dim];
        for i in 0..dim {
            let j = i ^ xm;
            let sgn = if (j & zm).count_ones() & 1 != 0 {
                -1.0
            } else {
                1.0
            };
            b0[i] = sgn * ket0[j];
            b1[i] = sgn * ket1[j];
        }
        let mat_elem = |bra: &[Complex64], ket: &[Complex64]| -> Complex64 {
            let mut acc = ZERO;
            for r in 0..dim {
                if bra[r] == ZERO {
                    continue;
                }
                let mut row_s = ZERO;
                for c in 0..dim {
                    if ket[c] != ZERO {
                        row_s += rho[r * dim + c] * ket[c];
                    }
                }
                acc += bra[r].conj() * row_s;
            }
            acc
        };
        let r00 = mat_elem(&b0, &b0);
        let r01 = mat_elem(&b0, &b1);
        let r10 = mat_elem(&b1, &b0);
        let r11 = mat_elem(&b1, &b1);
        let p = (r00 + r11).re;
        results.push((p, [[r00, r01], [r10, r11]]));
    }
    results
}

#[test]
fn unitary_rx_ry_rz_d3_matches_exact_9q_statevector_all_256_syndromes() {
    let code = CoherentSurfaceCode::new(3).unwrap();
    let ket0_l = exact_d3_codeword_sv(&code, false);
    let ketp_l = exact_d3_codeword_sv(&code, true);
    let mut xl_mask = 0usize;
    for (q, &b) in code.x_logical.iter().enumerate() {
        if b {
            xl_mask |= 1usize << q;
        }
    }
    let ket1_l: Vec<Complex64> = (0..(1 << 9)).map(|i| ket0_l[i ^ xl_mask]).collect();

    let (rx, ry, rz) = (0.12, 0.07, 0.18);
    let mut cb = CircuitBuilder::new(9);
    for q in 0..9 {
        cb.rx(rx, q).ry(ry, q).rz(rz, q);
    }
    let circ = cb.build();
    let mut sv = StatevectorBackend::new(42);
    sv.init_from_amplitudes(ketp_l, 0).unwrap();
    for inst in &circ.instructions {
        sv.apply(inst).unwrap();
    }
    let evolved = sv.export_statevector().unwrap();

    let sim = CoherentSurfaceSimulator::new(
        code.clone(),
        CoherentSurfaceNoise::Unitary { rx, ry, rz },
        CoherentBmpsOptions {
            max_bond_dim: 32,
            ..Default::default()
        },
    )
    .unwrap();

    let rho_plus = [
        [Complex64::new(0.5, 0.0), Complex64::new(0.5, 0.0)],
        [Complex64::new(0.5, 0.0), Complex64::new(0.5, 0.0)],
    ];
    let mut sum_p = 0.0;
    let mut max_p_err = 0.0_f64;
    let mut max_bloch_err = 0.0_f64;
    for smask in 0..256usize {
        let s_x: Vec<bool> = (0..4).map(|u| ((smask >> u) & 1) != 0).collect();
        let s_z: Vec<bool> = (0..4).map(|v| ((smask >> (4 + v)) & 1) != 0).collect();
        let (want_p, want_rho) =
            project_d3_sv_to_logical(&code, &evolved, &ket0_l, &ket1_l, &s_x, &s_z);
        let ch = sim.logical_channel(&s_x, &s_z, &rho_plus).unwrap();
        assert!(ch.kraus.is_some());
        sum_p += ch.syndrome_probability;
        max_p_err = max_p_err.max((ch.syndrome_probability - want_p).abs());
        if want_p > 1e-12 {
            let wb = rho_bloch(&want_rho);
            let gb = rho_bloch(&ch.logical_density);
            for a in 0..3 {
                max_bloch_err = max_bloch_err.max((gb[a] - wb[a]).abs());
            }
        }
    }
    assert!((sum_p - 1.0).abs() < 1e-12, "sum_p={sum_p}");
    assert!(max_p_err < 1e-12, "max_p_err={max_p_err:.3e}");
    assert!(max_bloch_err < 1e-12, "max_bloch_err={max_bloch_err:.3e}");
}

#[test]
fn cptp_t1_rz_d3_matches_exact_9q_density_matrix_and_mh_born_sampling() {
    let code = CoherentSurfaceCode::new(3).unwrap();
    let ket0_l = exact_d3_codeword_sv(&code, false);
    let ketp_l = exact_d3_codeword_sv(&code, true);
    let (rz, gamma) = (0.15, 0.08);
    let sim = CoherentSurfaceSimulator::new(
        code.clone(),
        CoherentSurfaceNoise::AmplitudeDampingRz { rz, gamma },
        CoherentBmpsOptions {
            max_bond_dim: 16,
            seed: 42,
            mh_burn_in: 100,
            ..Default::default()
        },
    )
    .unwrap();

    for plus_st in [false, true] {
        let init_ket = if plus_st { &ketp_l } else { &ket0_l };
        let rho_in = if plus_st {
            [
                [Complex64::new(0.5, 0.0), Complex64::new(0.5, 0.0)],
                [Complex64::new(0.5, 0.0), Complex64::new(0.5, 0.0)],
            ]
        } else {
            [[ONE, ZERO], [ZERO, ZERO]]
        };
        let dm_ref = exact_d3_dm_t1_rz(&code, init_ket, rz, gamma);
        let mut sum_p = 0.0;
        let mut max_p_err = 0.0_f64;
        let mut max_bloch_err = 0.0_f64;
        let mut exact_marg_x0 = 0.0;
        let mut exact_marg_z0 = 0.0;
        for (smask, &(want_p, want_rho)) in dm_ref.iter().enumerate() {
            let s_x: Vec<bool> = (0..4).map(|u| ((smask >> u) & 1) != 0).collect();
            let s_z: Vec<bool> = (0..4).map(|v| ((smask >> (4 + v)) & 1) != 0).collect();
            let ch = sim.logical_channel(&s_x, &s_z, &rho_in).unwrap();
            assert!(ch.kraus.is_none());
            sum_p += ch.syndrome_probability;
            max_p_err = max_p_err.max((ch.syndrome_probability - want_p).abs());
            if s_x[0] {
                exact_marg_x0 += want_p;
            }
            if s_z[0] {
                exact_marg_z0 += want_p;
            }
            if want_p > 1e-12 {
                let wb = rho_bloch(&want_rho);
                let gb = rho_bloch(&ch.logical_density);
                for a in 0..3 {
                    max_bloch_err = max_bloch_err.max((gb[a] - wb[a]).abs());
                }
            }
        }
        assert!((sum_p - 1.0).abs() < 1e-12, "sum_p={sum_p}");
        assert!(max_p_err < 1e-12, "max_p_err={max_p_err:.3e}");
        assert!(max_bloch_err < 1e-12, "max_bloch_err={max_bloch_err:.3e}");

        let n_mh = 1200;
        let drawn = sim.sample_syndromes_mh(&rho_in, n_mh).unwrap();
        assert!(
            drawn.acceptance_rate > 0.85,
            "low MH acceptance: {}",
            drawn.acceptance_rate
        );
        let mx0 = drawn.syndromes.iter().filter(|(sx, _)| sx[0]).count() as f64 / n_mh as f64;
        let mz0 = drawn.syndromes.iter().filter(|(_, sz)| sz[0]).count() as f64 / n_mh as f64;
        let se_x0 = (exact_marg_x0 * (1.0 - exact_marg_x0) / n_mh as f64).sqrt();
        let se_z0 = (exact_marg_z0 * (1.0 - exact_marg_z0) / n_mh as f64).sqrt();
        assert!(
            (mx0 - exact_marg_x0).abs() < 4.0 * se_x0,
            "P(sx0) biased: {mx0:.4} vs {exact_marg_x0:.4}"
        );
        assert!(
            (mz0 - exact_marg_z0).abs() < 4.0 * se_z0,
            "P(sz0) biased: {mz0:.4} vs {exact_marg_z0:.4}"
        );
    }
}

#[test]
fn multi_round_mwpm_memory_shows_coherent_gap_on_d3() {
    let code = CoherentSurfaceCode::new(3).unwrap();
    let sim = CoherentSurfaceSimulator::new(
        code,
        CoherentSurfaceNoise::Unitary {
            rx: 0.12,
            ry: 0.0,
            rz: 0.18,
        },
        CoherentBmpsOptions {
            max_bond_dim: 16,
            seed: 0xDEAD_BEEF,
            ..Default::default()
        },
    )
    .unwrap();
    let rho_plus = [
        [Complex64::new(0.5, 0.0), Complex64::new(0.5, 0.0)],
        [Complex64::new(0.5, 0.0), Complex64::new(0.5, 0.0)],
    ];
    let report = sim
        .simulate_memory_rounds(&rho_plus, [1.0, 0.0, 0.0], 3, 400)
        .unwrap();
    assert_eq!(report.coherent_infidelity_by_round.len(), 3);
    assert_eq!(report.twirled_infidelity_by_round.len(), 3);
    assert!(
        report.effective_sample_size > 200.0,
        "ESS too low: {}",
        report.effective_sample_size
    );
    assert!(
        report.coherent_infidelity_by_round[2] > report.twirled_infidelity_by_round[2],
        "expected coherent infidelity ({}) > twirled ({})",
        report.coherent_infidelity_by_round[2],
        report.twirled_infidelity_by_round[2]
    );
}

#[test]
fn bmps_converges_and_preserves_rare_coherent_tails_at_d5_d7_d9() {
    let rho_plus = [
        [Complex64::new(0.5, 0.0), Complex64::new(0.5, 0.0)],
        [Complex64::new(0.5, 0.0), Complex64::new(0.5, 0.0)],
    ];
    let noise = CoherentSurfaceNoise::Unitary {
        rx: 0.08,
        ry: 0.0,
        rz: 0.12,
    };
    let mut prev_p_l = 1.0_f64;
    for d in [5usize, 7, 9] {
        let code = CoherentSurfaceCode::new(d).unwrap();
        let s_x = vec![false; code.num_x_stabilizers()];
        let s_z = vec![false; code.num_z_stabilizers()];
        let sim8 = CoherentSurfaceSimulator::new(
            code.clone(),
            noise,
            CoherentBmpsOptions {
                max_bond_dim: 8,
                ..Default::default()
            },
        )
        .unwrap();
        let sim16 = CoherentSurfaceSimulator::new(
            code,
            noise,
            CoherentBmpsOptions {
                max_bond_dim: 16,
                ..Default::default()
            },
        )
        .unwrap();
        let k8 = sim8
            .logical_channel(&s_x, &s_z, &rho_plus)
            .unwrap()
            .kraus
            .unwrap();
        let k16 = sim16
            .logical_channel(&s_x, &s_z, &rho_plus)
            .unwrap()
            .kraus
            .unwrap();
        let logical_flip = |k: [[Complex64; 2]; 2]| {
            let amp_m = 0.5 * (k[0][0] + k[0][1] - k[1][0] - k[1][1]);
            let amp_p = 0.5 * (k[0][0] + k[0][1] + k[1][0] + k[1][1]);
            amp_m.norm_sqr() / (amp_p.norm_sqr() + amp_m.norm_sqr())
        };
        let p8 = logical_flip(k8);
        let p16 = logical_flip(k16);
        assert!(p16 > 0.0 && p16 < prev_p_l, "d={d} p16={p16:.3e}");
        let rel = (p8 - p16).abs() / p16;
        assert!(rel < 1e-11, "d={d} chi=8 vs 16 rel={rel:.3e}");
        prev_p_l = p16;
    }
}

#[test]
fn validation_rejects_invalid_distance_noise_and_syndromes() {
    assert!(CoherentSurfaceCode::new(1).is_err());
    assert!(CoherentSurfaceCode::new(4).is_err());
    assert!(CoherentSurfaceCode::new(17).is_err());
    let code = CoherentSurfaceCode::new(3).unwrap();

    assert!(
        CoherentSurfaceSimulator::new(
            code.clone(),
            CoherentSurfaceNoise::AmplitudeDampingRz {
                rz: 0.1,
                gamma: 1.2
            },
            CoherentBmpsOptions::default(),
        )
        .is_err()
    );
    assert!(
        CoherentSurfaceSimulator::new(
            code.clone(),
            CoherentSurfaceNoise::UnitaryMatrix([[ONE, ONE], [ZERO, ONE]]),
            CoherentBmpsOptions::default(),
        )
        .is_err()
    );
    let sim = CoherentSurfaceSimulator::new(
        code,
        CoherentSurfaceNoise::Unitary {
            rx: 0.1,
            ry: 0.0,
            rz: 0.1,
        },
        CoherentBmpsOptions::default(),
    )
    .unwrap();
    let rho0 = [[ONE, ZERO], [ZERO, ZERO]];
    assert!(
        sim.logical_channel(&[false; 3], &[false; 4], &rho0)
            .is_err()
    );
    assert!(sim.sample_syndromes_mh(&rho0, 0).is_err());
    assert!(
        sim.simulate_memory_rounds(&rho0, [0.0, 0.0, 2.0], 1, 10)
            .is_err()
    );
    let p_twirl = sim
        .pauli_twirl_syndrome_probability(&[false; 4], &[false; 4])
        .unwrap();
    assert!(p_twirl > 0.0 && p_twirl <= 1.0);
}
