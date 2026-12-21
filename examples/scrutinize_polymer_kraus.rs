//! Adversarial scrutiny and benchmark harness for the polymer-Kraus coherent QEC
//! simulator (`prism_q::qec::polymer_kraus`).
//!
//! Run with:
//! `cargo run --release --features parallel --example scrutinize_polymer_kraus`

use std::io::Write;
use std::time::Instant;

use num_complex::Complex64;
use smallvec::smallvec;

use prism_q::backend::Backend;
use prism_q::backend::statevector::StatevectorBackend;
use prism_q::circuit::Instruction;
use prism_q::error::PrismError;
use prism_q::gates::Gate;
use prism_q::qec::polymer_kraus::{
    BornMcmcConfig, CoherentRoundNoise, CrosstalkBond, FeedforwardMode, LeakageSectorBasis,
    LogicalPauli, PAULI_I, PAULI_X, PAULI_Z, PauliOp, PolymerTopology, QutritRoundNoise,
    QutritStatevectorOracle, StabilizerCode, UrsellConfig, UrsellScratch, build_code_logical_state,
    eval_coset_amplitude, eval_dense_logical_kraus, eval_multi_round_leakage_kraus,
    eval_round_sparse_kraus, run_born_mcmc,
};
use prism_q::qec::{
    BpOsdOptions, CoherentBmpsOptions, CoherentSurfaceCode, CoherentSurfaceNoise,
    CoherentSurfaceSimulator, MajoranaSurfaceOracle,
};

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
const ONE: Complex64 = Complex64::new(1.0, 0.0);
const BENCH_SEED: u64 = 0xDEAD_BEEF;

fn apply_pauli_sv(op: &PauliOp, src: &[Complex64]) -> Vec<Complex64> {
    let dim = src.len();
    let mut out = vec![ZERO; dim];
    let sup = op.support();
    let glob = op.phase_complex();
    for (idx, &amp) in src.iter().enumerate() {
        if amp == ZERO {
            continue;
        }
        let mut tgt = idx;
        let mut ph = glob;
        for &(q, p) in &sup {
            let bit = (idx >> q) & 1;
            let (nb, pph) = match p {
                1 => (bit ^ 1, ONE),
                2 => (
                    bit ^ 1,
                    if bit == 0 {
                        Complex64::new(0.0, 1.0)
                    } else {
                        Complex64::new(0.0, -1.0)
                    },
                ),
                3 => (bit, if bit == 0 { ONE } else { -ONE }),
                _ => (bit, ONE),
            };
            if nb != bit {
                tgt ^= 1usize << q;
            }
            ph *= pph;
        }
        out[tgt] += amp * ph;
    }
    out
}

fn exact_sv_multi_round(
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
        .map(|v| apply_pauli_sv(&d_final, v))
        .collect();

    let mut sv = StatevectorBackend::new(BENCH_SEED);
    let mut k_mat = vec![ZERO; dim_l * dim_l];

    for x_in in 0..dim_l {
        let mut cur = logical_basis[x_in].clone();
        for s_r in syndromes {
            sv.init_from_state(cur.clone(), 0).unwrap();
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
                sv.apply(&Instruction::Gate {
                    gate: Gate::Rzz(b.phi),
                    targets: smallvec![b.u, b.v],
                })
                .unwrap();
            }
            cur = sv.state_vector().to_vec();
            for &a in &code.indep_indices {
                let sign = if (s_r[a] & 1) == 0 { 1.0 } else { -1.0 };
                let applied = apply_pauli_sv(&code.checks[a], &cur);
                for (dst, &src) in cur.iter_mut().zip(&applied) {
                    *dst = (*dst + src * sign) * 0.5;
                }
            }
        }
        for x_out in 0..dim_l {
            let mut amp = ZERO;
            for (&bra, &ket) in final_basis[x_out].iter().zip(&cur) {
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

fn max_diff(a: &[Complex64], b: &[Complex64]) -> f64 {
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

fn run_gate_b0() -> bool {
    println!("========================================================================");
    println!("GATE B0: SMALL-n EXACT GROUND TRUTH VS StatevectorBackend (n=5,7,9,18)");
    println!("========================================================================");
    let (rx, ry, rz, phi) = (0.04, 0.02, 0.08, 0.05);
    type GateB0Case = (
        StabilizerCode,
        Vec<(usize, usize)>,
        usize,
        (f64, f64, f64, f64),
    );
    let cases: Vec<GateB0Case> = vec![
        (
            StabilizerCode::five_qubit().unwrap(),
            vec![(0, 1), (1, 2), (2, 3), (3, 4)],
            3,
            (rx, ry, rz, phi),
        ),
        (
            StabilizerCode::steane().unwrap(),
            vec![(0, 1), (2, 3), (4, 5), (5, 6)],
            3,
            (rx, ry, rz, phi),
        ),
        (
            StabilizerCode::rotated_surface(3).unwrap(),
            StabilizerCode::surface_crosstalk_edges(3),
            3,
            (rx, ry, rz, phi),
        ),
        (
            StabilizerCode::shor_9_1_3().unwrap(),
            vec![(0, 1), (3, 4), (6, 7), (1, 4)],
            2,
            (rx, ry, rz, phi),
        ),
        (
            StabilizerCode::bb_18_4_4().unwrap(),
            vec![(0, 1), (1, 2), (3, 4), (6, 7), (9, 10), (12, 13), (15, 16)],
            2,
            (0.03, 0.015, 0.06, 0.04),
        ),
    ];

    let mut all_pass = true;
    for (code, edges, t_rounds, (crx, cry, crz, cphi)) in &cases {
        let bonds: Vec<CrosstalkBond> = edges
            .iter()
            .map(|&(u, v)| CrosstalkBond::zz(u, v, *cphi))
            .collect();
        let noise = CoherentRoundNoise::uniform_3axis_zz(code.n, *crx, *cry, *crz, edges, *cphi);
        let topo = PolymerTopology::build(code, &bonds, 3, 4, 12);

        let mut e1 = vec![PAULI_I; code.n];
        e1[0] = PAULI_Z;
        let s1 = code.syndrome_from_slice(&e1);
        let mut e2 = e1.clone();
        e2[2] = PAULI_X;
        let s2 = code.syndrome_from_slice(&e2);
        let s3 = vec![0u8; code.m_full];
        let synds: Vec<Vec<u8>> = if code.n == 18 {
            vec![s1, vec![0u8; code.m_full]]
        } else {
            [s1, s2, s3].into_iter().take(*t_rounds).collect()
        };

        let t0 = Instant::now();
        let k_sv = exact_sv_multi_round(code, *crx, *cry, *crz, &bonds, &synds);
        let sv_ms = t0.elapsed().as_secs_f64() * 1e3;

        let dim = 1usize << code.k;
        let cfg_ex = UrsellConfig {
            force_exact_core: true,
            tw_max: 16,
            ..UrsellConfig::default()
        };
        let cfg_poly = UrsellConfig {
            r_max: 12,
            rho_thresh: 0.25,
            tw_max: if code.n == 18 { 14 } else { 12 },
            k_max_chk: 3,
            k_max_bond: 4,
            force_exact_core: false,
            force_pade: true,
        };
        let mut scratch = UrsellScratch::default();
        let s0 = vec![0u8; code.m_full];

        let t1 = Instant::now();
        let mut k_ex = vec![ZERO; dim * dim];
        for i in 0..dim {
            k_ex[i * dim + i] = ONE;
        }
        for t in 0..*t_rounds {
            let s_in = if t == 0 { &s0 } else { &synds[t - 1] };
            let (m_step, log_s, _, _, _) = eval_dense_logical_kraus(
                code,
                &noise,
                &topo,
                s_in,
                &synds[t],
                &cfg_ex,
                &mut scratch,
            );
            let sf = log_s.exp();
            let dense_step: Vec<Complex64> = m_step.iter().map(|&z| z * sf).collect();
            k_ex = mat_mul_dense(&dense_step, &k_ex, dim);
        }
        let ex_ms = t1.elapsed().as_secs_f64() * 1e3;

        let t2 = Instant::now();
        let mut k_hpk = vec![ZERO; dim * dim];
        for i in 0..dim {
            k_hpk[i * dim + i] = ONE;
        }
        for t in 0..*t_rounds {
            let s_in = if t == 0 { &s0 } else { &synds[t - 1] };
            let (m_step, log_s, _, _, _) = eval_dense_logical_kraus(
                code,
                &noise,
                &topo,
                s_in,
                &synds[t],
                &cfg_poly,
                &mut scratch,
            );
            let sf = log_s.exp();
            let dense_step: Vec<Complex64> = m_step.iter().map(|&z| z * sf).collect();
            k_hpk = mat_mul_dense(&dense_step, &k_hpk, dim);
        }
        let poly_ms = t2.elapsed().as_secs_f64() * 1e3;

        let k_err_ex = max_diff(&k_ex, &k_sv);
        let k_err_poly = max_diff(&k_hpk, &k_sv);
        let p_mix_sv: f64 = k_sv.iter().map(|z| z.norm_sqr()).sum::<f64>() / (dim as f64);
        let p_mix_ex: f64 = k_ex.iter().map(|z| z.norm_sqr()).sum::<f64>() / (dim as f64);
        let pmix_err = (p_mix_sv - p_mix_ex).abs();
        let pass = k_err_ex < 1e-10 && pmix_err < 1e-12;
        all_pass &= pass;
        println!(
            "  {:<15} n={:>2} k={:>2} T={} | dK_ex={:.2e} dK_poly={:.2e} | dP_mix={:.2e} | SV={:>7.1}ms ex={:>5.1}ms poly={:>6.1}ms | {}",
            code.name,
            code.n,
            code.k,
            t_rounds,
            k_err_ex,
            k_err_poly,
            pmix_err,
            sv_ms,
            ex_ms,
            poly_ms,
            if pass { "PASS" } else { "FAIL" }
        );
    }
    println!(
        "Gate B0 overall: {}\n",
        if all_pass { "PASS" } else { "FAIL" }
    );
    all_pass
}

fn run_gate_b1() -> bool {
    println!("========================================================================");
    println!("GATE B1: EXACT 3^5=243 MULTI-ROUND COHERENT QUTRIT LEAKAGE ORACLE");
    println!("========================================================================");
    let code = StabilizerCode::five_qubit().unwrap();
    let edges = vec![(0, 1), (2, 3)];
    let mut noise = QutritRoundNoise::uniform(
        &code, 0.05, 0.03, 0.07, 0.03, 0.41, 0.29, &edges, 0.04, 0.73,
    );
    noise.schedule = vec![2, 0, 3, 1];
    let topo = PolymerTopology::build(&code, &noise.bonds, 3, 4, 12);

    let sec0 =
        LeakageSectorBasis::build(&code, &[0], &noise.bonds, &UrsellConfig::default()).unwrap();
    println!(
        "  [[5,1,3]] |Lambda|=1 decomposition: |U|={}, |T|={}, r_g={}, r_c={}, local_fiber_dim={}",
        sec0.untouched_checks.len(),
        sec0.touched_checks.len(),
        sec0.r_g,
        sec0.r_c,
        sec0.fiber_dim
    );

    let synds_all = [vec![1, 0, 0, 1], vec![0, 1, 1, 0], vec![0, 0, 0, 0]];
    let cfg = UrsellConfig {
        force_exact_core: true,
        tw_max: 12,
        ..UrsellConfig::default()
    };

    let mut all_pass = true;
    for &t_len in &[2usize, 3usize] {
        let synds = &synds_all[..t_len];
        let sv0 = build_code_logical_state(&code, 0);
        let sv1 = build_code_logical_state(&code, 1);
        let inv_s2 = std::f64::consts::FRAC_1_SQRT_2;
        let sv_plus: Vec<Complex64> = sv0
            .iter()
            .zip(&sv1)
            .map(|(&a, &b)| (a + b) * inv_s2)
            .collect();

        let mut or0 = QutritStatevectorOracle::from_qubit_state(5, &sv0);
        let mut or1 = QutritStatevectorOracle::from_qubit_state(5, &sv1);
        let mut orp = QutritStatevectorOracle::from_qubit_state(5, &sv_plus);
        for sr in synds {
            or0.apply_round(&code, &noise, sr);
            or1.apply_round(&code, &noise, sr);
            orp.apply_round(&code, &noise, sr);
        }

        let k_hpk = eval_multi_round_leakage_kraus(&code, &noise, &topo, synds, &[], 2, &cfg)
            .unwrap()
            .to_dense_unscaled();
        let d_last = code.canonical_destabilizer(synds.last().unwrap());
        let fb0 = apply_pauli_sv(&d_last, &sv0);
        let fb1 = apply_pauli_sv(&d_last, &sv1);
        let sec_or0 = or0.extract_sector(&[]);
        let sec_or1 = or1.extract_sector(&[]);
        let mut k_or = vec![ZERO; 4];
        for (col, sv_sec) in [&sec_or0, &sec_or1].iter().enumerate() {
            for (row, fb) in [&fb0, &fb1].iter().enumerate() {
                let mut dot = ZERO;
                for (&b, &k) in fb.iter().zip(sv_sec.iter()) {
                    dot += b.conj() * k;
                }
                k_or[row * 2 + col] = dot;
            }
        }
        let err_k = max_diff(&k_hpk, &k_or);

        let k_l0 =
            eval_multi_round_leakage_kraus(&code, &noise, &topo, synds, &[0], 2, &cfg).unwrap();
        let dl0 = k_l0.to_dense_unscaled();
        let mut p_hpk_l0 = 0.0f64;
        for r in 0..k_l0.rows {
            p_hpk_l0 += ((dl0[r * 2] + dl0[r * 2 + 1]) * inv_s2).norm_sqr();
        }
        let p_or_l0 = orp.sector_norm_sqr(&[0]);
        let err_l0 = (p_hpk_l0 - p_or_l0).abs();

        let pass = err_k < 1e-10 && err_l0 < 1e-10;
        all_pass &= pass;
        println!(
            "  [[5,1,3]] T={} (continuous varphi=0.73, eta=0.03) | max|dK_empty|={:.3e} | |dP_Born(Lambda={{0}})|={:.3e} | {}",
            t_len,
            err_k,
            err_l0,
            if pass { "PASS" } else { "FAIL" }
        );
    }
    println!(
        "Gate B1 overall: {}\n",
        if all_pass { "PASS" } else { "FAIL" }
    );
    all_pass
}

fn run_gate_b2() -> bool {
    println!("========================================================================");
    println!("GATE B2: BREAKDOWN CERTIFICATION & EXPLICIT OUT-OF-SCOPE REFUSALS");
    println!("========================================================================");
    let code = StabilizerCode::rotated_surface(5).unwrap();
    let edges = StabilizerCode::surface_crosstalk_edges(5);
    let noise_ly = CoherentRoundNoise::uniform_3axis_zz(25, 0.0, 0.0, 1.48, &[], 0.0);
    let topo_ly = PolymerTopology::build(&code, &[], 3, 0, 12);
    let s0 = vec![0u8; code.m_full];
    let tau0 = vec![PAULI_I; code.n];
    let mut scratch = UrsellScratch::default();
    let cfg_kp = UrsellConfig {
        r_max: 12,
        rho_thresh: 10.0,
        tw_max: 12,
        k_max_chk: 3,
        k_max_bond: 0,
        force_exact_core: false,
        force_pade: true,
    };
    let out_ly = eval_coset_amplitude(
        &code,
        &noise_ly,
        &topo_ly,
        &s0,
        &tau0,
        0,
        &cfg_kp,
        &mut scratch,
    );
    let pass_ly = out_ly.kappa_kp >= 1.0
        && (out_ly.delta_pade > 0.05 || out_ly.d_ly < 0.35 || out_ly.pole_on_contour);
    println!(
        "  Super-threshold Rz(1.48) on surface d=5: kappa_KP={:.3}, Delta_Pade={:.3e}, d_LY={:.3e} | {}",
        out_ly.kappa_kp,
        out_ly.delta_pade,
        out_ly.d_ly,
        if pass_ly {
            "CERTIFIED BREAKDOWN"
        } else {
            "FAIL"
        }
    );

    let noise_super = CoherentRoundNoise::uniform_3axis_zz(25, 0.3, 0.2, 1.05, &edges, 0.25);
    let topo_super = PolymerTopology::build(&code, &noise_super.bonds, 2, 4, 10);
    let ket0 = [(0usize, ONE)];
    let cfg_super = BornMcmcConfig {
        num_rounds: 2,
        num_walkers: 2,
        burn_sweeps: 1,
        sample_sweeps: 2,
        thin: 1,
        moves_per_sweep: 4,
        seed: BENCH_SEED,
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
    let rep_super =
        run_born_mcmc(&code, &noise_super, &topo_super, &ket0, None, &cfg_super).unwrap();
    let pass_a = pass_ly && rep_super.diagnostics.certified_breakdown;
    println!(
        "  Super-threshold 3-axis+ZZ MCMC on d=5: tw_core={}, kappa_KP={:.2}, certified={} | {}",
        rep_super.diagnostics.tw_core_peak,
        rep_super.diagnostics.kappa_kp,
        rep_super.diagnostics.certified_breakdown,
        if rep_super.diagnostics.certified_breakdown {
            "CERTIFIED BREAKDOWN"
        } else {
            "FAIL"
        }
    );

    let code5 = StabilizerCode::five_qubit().unwrap();
    let edges5 = vec![(0, 1), (2, 3)];
    let noise5 = CoherentRoundNoise::uniform_3axis_zz(5, 0.02, 0.01, 0.05, &edges5, 0.02);
    let topo5 = PolymerTopology::build(&code5, &noise5.bonds, 2, 4, 10);
    let cfg_leak = BornMcmcConfig {
        num_rounds: 2,
        num_walkers: 4,
        burn_sweeps: 6,
        sample_sweeps: 20,
        thin: 1,
        moves_per_sweep: 8,
        leak_eta: std::f64::consts::FRAC_PI_2,
        max_leak_cluster_cap: 1,
        seed: BENCH_SEED,
        ursell: UrsellConfig {
            force_exact_core: true,
            tw_max: 12,
            ..UrsellConfig::default()
        },
        ..BornMcmcConfig::default()
    };
    let rep_leak = run_born_mcmc(&code5, &noise5, &topo5, &ket0, None, &cfg_leak).unwrap();
    let pass_b =
        rep_leak.diagnostics.certified_breakdown && rep_leak.diagnostics.max_leak_cluster > 1;
    println!(
        "  High-leakage p_leak=0.25 on [[5,1,3]]: max_leak_cluster={}, certified={} | {}",
        rep_leak.diagnostics.max_leak_cluster,
        rep_leak.diagnostics.certified_breakdown,
        if pass_b {
            "CERTIFIED BREAKDOWN"
        } else {
            "FAIL"
        }
    );

    // Explicit refusals for uncertified high-k (k > 4) and large-n leakage (n > 9).
    let bb72 = StabilizerCode::bivariate_bicycle(
        "[[72,12,6]]-BB",
        6,
        6,
        &[(3, 0), (0, 1), (0, 2)],
        &[(0, 3), (1, 0), (2, 0)],
        6,
    )
    .unwrap();
    let noise72 = CoherentRoundNoise::uniform_3axis_zz(72, 0.02, 0.01, 0.04, &[], 0.0);
    let topo72 = PolymerTopology::build(&bb72, &[], 1, 0, 6);
    let cfg_refuse = BornMcmcConfig {
        num_rounds: 2,
        num_walkers: 2,
        burn_sweeps: 1,
        sample_sweeps: 2,
        thin: 1,
        seed: BENCH_SEED,
        ..BornMcmcConfig::default()
    };
    let refused_k = matches!(
        run_born_mcmc(&bb72, &noise72, &topo72, &ket0, None, &cfg_refuse),
        Err(PrismError::IncompatibleBackend { .. })
    );
    let noise25_mild = CoherentRoundNoise::uniform_3axis_zz(25, 0.02, 0.01, 0.04, &[], 0.0);
    let topo25_mild = PolymerTopology::build(&code, &[], 2, 0, 8);
    let cfg_refuse_leak = BornMcmcConfig {
        leak_eta: 0.03,
        ..cfg_refuse
    };
    let refused_leak_n = matches!(
        run_born_mcmc(
            &code,
            &noise25_mild,
            &topo25_mild,
            &ket0,
            None,
            &cfg_refuse_leak
        ),
        Err(PrismError::IncompatibleBackend { .. })
    );
    println!(
        "  Explicit refusals: k=12 refused={}, n=25 leakage refused={} | {}",
        refused_k,
        refused_leak_n,
        if refused_k && refused_leak_n {
            "PASS"
        } else {
            "FAIL"
        }
    );

    let pass = pass_a && pass_b && refused_k && refused_leak_n;
    println!("Gate B2 overall: {}\n", if pass { "PASS" } else { "FAIL" });
    pass
}

fn run_gate_b3_surface() -> bool {
    println!("========================================================================");
    println!("GATE B3: SURFACE CODE HEAD-TO-HEAD (d=5,7,9,11; T=10 ROUNDS)");
    println!("========================================================================");
    let (rx, ry, rz) = (0.04, 0.02, 0.08);
    let ket_plus = [
        (0usize, Complex64::new(std::f64::consts::FRAC_1_SQRT_2, 0.0)),
        (1usize, Complex64::new(std::f64::consts::FRAC_1_SQRT_2, 0.0)),
    ];
    let rho_plus = [
        [Complex64::new(0.5, 0.0), Complex64::new(0.5, 0.0)],
        [Complex64::new(0.5, 0.0), Complex64::new(0.5, 0.0)],
    ];

    let mut all_pass = true;
    for &d in &[5usize, 7, 9, 11] {
        let code = StabilizerCode::rotated_surface(d).unwrap();
        let edges = StabilizerCode::surface_crosstalk_edges(d);

        let maj = MajoranaSurfaceOracle::new(d).unwrap();
        let p_maj_0 = maj.syndrome_probability(&vec![false; code.n], rz).unwrap();
        let noise_z = CoherentRoundNoise::uniform_3axis_zz(code.n, 0.0, 0.0, rz, &[], 0.0);
        let topo_z = PolymerTopology::build(&code, &[], 3, 0, 12);
        let mut scratch = UrsellScratch::default();
        let s0 = vec![0u8; code.m_full];
        let e0 = vec![PAULI_I; code.n];
        let (kr_z, _) = eval_round_sparse_kraus(
            &code,
            &noise_z,
            &topo_z,
            &s0,
            &e0,
            &LogicalPauli::all_for_k(1),
            &UrsellConfig::default(),
            &mut scratch,
        );
        let p_hpk_0 = kr_z.log_born_prob_sparse(&[(0, ONE)]).exp();
        let rel_maj = (p_hpk_0 - p_maj_0).abs() / p_maj_0;

        let bmps_code = CoherentSurfaceCode::new(d).unwrap();
        let bmps_sim = CoherentSurfaceSimulator::new(
            bmps_code,
            CoherentSurfaceNoise::Unitary { rx, ry, rz },
            CoherentBmpsOptions {
                seed: BENCH_SEED,
                ..CoherentBmpsOptions::default()
            },
        )
        .unwrap();
        let bmps_shots = if d <= 7 { 40 } else { 20 };
        let t_bmps = Instant::now();
        let bmps_rep = bmps_sim
            .simulate_memory_rounds(&rho_plus, [1.0, 0.0, 0.0], 10, bmps_shots)
            .unwrap();
        let bmps_s = t_bmps.elapsed().as_secs_f64();
        let bmps_ess_per_s = bmps_rep.effective_sample_size / bmps_s.max(1e-6);

        let p_x = (0.5 * rx).sin().powi(2);
        let p_y = (0.5 * ry).sin().powi(2);
        let p_z = (0.5 * rz).sin().powi(2);
        let bposd = code
            .build_bposd_decoder(p_x, p_y, p_z, BpOsdOptions::default())
            .unwrap();
        let noise_1q = CoherentRoundNoise::uniform_3axis_zz(code.n, rx, ry, rz, &[], 0.0);
        let topo_1q = PolymerTopology::build(&code, &noise_1q.bonds, 2, 0, 10);
        let cfg_1q = BornMcmcConfig {
            num_rounds: 10,
            num_walkers: 16,
            burn_sweeps: 12,
            sample_sweeps: 64,
            thin: 2,
            moves_per_sweep: 8,
            logical_t_inject_round: None,
            feedforward: FeedforwardMode::ActiveBpOsd { block_size: 8 },
            leak_eta: 0.0,
            leak_varphi: 0.7,
            max_leak_cluster_cap: 2,
            seed: BENCH_SEED,
            ursell: UrsellConfig {
                r_max: 10,
                rho_thresh: 0.25,
                tw_max: 12,
                k_max_chk: 2,
                k_max_bond: 0,
                force_exact_core: false,
                force_pade: false,
            },
        };
        let hpk_1q =
            run_born_mcmc(&code, &noise_1q, &topo_1q, &ket_plus, Some(&bposd), &cfg_1q).unwrap();
        let hpk_1q_ess_s = hpk_1q.diagnostics.kish_ess / (hpk_1q.wall_ms * 1e-3).max(1e-6);
        let ess_ratio = hpk_1q_ess_s / bmps_ess_per_s.max(1e-9);
        let bmps_p = bmps_rep.coherent_infidelity_by_round[9];
        let p_tol = 2.0 * hpk_1q.standard_error.max(3.0 / (hpk_1q.num_shots as f64));
        let p_agree = (hpk_1q.logical_error_rate - bmps_p).abs() <= p_tol;

        // Beyond-bMPS T=10 run with 3-axis coherent errors + ZZ crosstalk (sub-wall phi on d <= 7).
        let phi_zz = if d <= 7 { 0.02 } else { 0.05 };
        let noise_zz = CoherentRoundNoise::uniform_3axis_zz(code.n, rx, ry, rz, &edges, phi_zz);
        let topo_zz = PolymerTopology::build(&code, &noise_zz.bonds, 2, 4, 10);
        let cfg_zz = BornMcmcConfig {
            num_rounds: 10,
            num_walkers: 16,
            burn_sweeps: 15,
            sample_sweeps: 64,
            thin: 2,
            moves_per_sweep: 8,
            logical_t_inject_round: None,
            feedforward: FeedforwardMode::SoftwareFrame,
            leak_eta: 0.0,
            leak_varphi: 0.7,
            max_leak_cluster_cap: 2,
            seed: BENCH_SEED,
            ursell: UrsellConfig {
                r_max: 10,
                rho_thresh: 0.25,
                tw_max: 12,
                k_max_chk: 2,
                k_max_bond: 4,
                force_exact_core: false,
                force_pade: false,
            },
        };
        let hpk_zz =
            run_born_mcmc(&code, &noise_zz, &topo_zz, &ket_plus, Some(&bposd), &cfg_zz).unwrap();
        let hpk_zz_ess_s = hpk_zz.diagnostics.kish_ess / (hpk_zz.wall_ms * 1e-3).max(1e-6);

        let pass = rel_maj < 1e-6
            && ess_ratio >= 10.0
            && p_agree
            && hpk_1q.diagnostics.gelman_rubin_rhat < 1.1
            && hpk_1q.diagnostics.delta_pade.is_finite()
            && hpk_1q.diagnostics.delta_pade < 0.05
            && !hpk_1q.diagnostics.certified_breakdown
            && hpk_zz.diagnostics.gelman_rubin_rhat < 1.1
            && hpk_zz.diagnostics.delta_pade.is_finite()
            && hpk_zz.diagnostics.delta_pade < 0.05
            && !hpk_zz.diagnostics.certified_breakdown;
        all_pass &= pass;
        println!(
            "  d={:>2} (n={:>3}, T=10) | rel_Maj={:.2e} | bMPS: p_L={:.2e} {:>5.1} ESS/s ({:.2}s) | HPK(1q): p_L={:.2e}+/-{:.1e} {:>6.1} ESS/s ({:.2}s, Rhat={:.3}, dP={:.1e}) [{:>5.1}x] | HPK(+ZZ phi={:.2}): p_L={:.2e} {:>5.1} ESS/s ({:.2}s, Rhat={:.3}, dP={:.1e}) | {}",
            d,
            code.n,
            rel_maj,
            bmps_p,
            bmps_ess_per_s,
            bmps_s,
            hpk_1q.logical_error_rate,
            hpk_1q.standard_error,
            hpk_1q_ess_s,
            hpk_1q.wall_ms * 1e-3,
            hpk_1q.diagnostics.gelman_rubin_rhat,
            hpk_1q.diagnostics.delta_pade,
            ess_ratio,
            phi_zz,
            hpk_zz.logical_error_rate,
            hpk_zz_ess_s,
            hpk_zz.wall_ms * 1e-3,
            hpk_zz.diagnostics.gelman_rubin_rhat,
            hpk_zz.diagnostics.delta_pade,
            if pass { "PASS" } else { "CHECK" }
        );
        if !pass {
            println!(
                "    diag_check d={d}: p_agree={p_agree}, 1q_bd={:?}, zz_bd={:?} (d_LY={:.2}, tw={})",
                hpk_1q.diagnostics.breakdown_reasons,
                hpk_zz.diagnostics.breakdown_reasons,
                hpk_zz.diagnostics.d_ly,
                hpk_zz.diagnostics.tw_core_peak,
            );
        }
        let _ = std::io::stdout().flush();
    }
    println!(
        "Gate B3 surface head-to-head: {}\n",
        if all_pass { "PASS" } else { "CHECK" }
    );
    all_pass
}

fn main() {
    let t_all = Instant::now();
    let b0 = run_gate_b0();
    let b1 = run_gate_b1();
    let b2 = run_gate_b2();
    let b3 = run_gate_b3_surface();
    println!("========================================================================");
    println!(
        "SUMMARY ({:.2}s): B0={} B1={} B2={} B3={}",
        t_all.elapsed().as_secs_f64(),
        if b0 { "PASS" } else { "FAIL" },
        if b1 { "PASS" } else { "FAIL" },
        if b2 { "PASS" } else { "FAIL" },
        if b3 { "PASS" } else { "CHECK" },
    );
    println!("========================================================================");
    if !(b0 && b1 && b2 && b3) {
        std::process::exit(1);
    }
}
