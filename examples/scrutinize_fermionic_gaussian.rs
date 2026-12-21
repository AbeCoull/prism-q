//! Release-mode adversarial scrutiny and matched-time Pareto harness for
//! Prototype A (AS-SFGS: Wick-Adapted Pivoted-Thouless Superposition of
//! Fermionic Gaussian States).
//!
//! Run with:
//! `cargo run --release --features parallel --example scrutinize_fermionic_gaussian`

use std::time::Instant;

use num_complex::Complex64;
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use prism_q::backend::Backend;
use prism_q::backend::camps::CampsBackend;
use prism_q::backend::mps::MpsBackend;
use prism_q::backend::statevector::StatevectorBackend;
use prism_q::engines::fermionic_gaussian::{
    AsSfgsOptions, AsSfgsState, BitString, add_bdg, add_fsim, add_fswap, add_givens, add_jw_hopping,
};
use prism_q::engines::unified_pauli::run_spd_observable_budgeted;
use prism_q::{Circuit, Gate, PauliAxis, PauliTerm};

const BENCH_SEED: u64 = 0xDEAD_BEEF;

fn jw_xx_string(n: usize) -> Vec<PauliTerm> {
    let mut terms = Vec::with_capacity(n);
    terms.push(PauliTerm::x(0));
    for k in 1..(n - 1) {
        terms.push(PauliTerm::z(k));
    }
    terms.push(PauliTerm::x(n - 1));
    terms
}

/// Deterministic random expander edge list (degree at most 3) on `n` vertices (even `n`).
fn build_expander_edges(n: usize, seed: u64) -> Vec<(usize, usize)> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut edges = Vec::new();
    for _matching in 0..3 {
        let mut perm: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = rng.random_range(0..=i);
            perm.swap(i, j);
        }
        for &[a, b] in perm.as_chunks::<2>().0 {
            let (lo, hi) = if a < b { (a, b) } else { (b, a) };
            if lo < hi && !edges.contains(&(lo, hi)) {
                edges.push((lo, hi));
            }
        }
    }
    edges
}

/// Circuit 1: Volume-law 1D / fSWAP-routed 2D Fermi-Hubbard / fSim quench from Neel state.
/// 100% 2-local standard `prism_q::Circuit` (zero resets, zero JW strings).
///
/// If `use_fsim_phi` is `Some(phi)`, embeds `M_int` nearest-neighbor `fSim(theta, phi)` gates
/// (which carry `Rzz(phi/2)` interaction). Otherwise injects `M_int` explicit `Gate::Rzz(rzz_angle)`
/// gates spread across the quench.
fn build_fswap_2d_quench(
    rows: usize,
    cols: usize,
    depth: usize,
    m_int: usize,
    rzz_angle: f64,
    use_fsim_phi: Option<f64>,
    seed: u64,
) -> (Circuit, BitString) {
    let n = rows * cols;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut c = Circuit::new(n, 0);
    let mut init_bits = BitString::zeros(n);

    // Neel checkerboard initial state.
    for r in 0..rows {
        for col in 0..cols {
            let q = r * cols + col;
            if (r + col) % 2 == 0 {
                c.add_gate(Gate::X, &[q]);
                init_bits.set(q, true);
            }
        }
    }

    let mut int_placed = 0usize;

    for layer in 0..depth {
        for q in 0..n {
            c.add_gate(Gate::Rz(rng.random_range(-0.4..0.4)), &[q]);
        }

        let target_int = ((layer + 1) * m_int) / depth;
        let start = layer % 2;
        let mut q = start;
        while q + 1 < n {
            let theta = rng.random_range(0.35..0.75);
            if let Some(phi) = use_fsim_phi
                && int_placed < target_int
                && ((q + layer) % 3 == 0 || q + 3 >= n)
            {
                add_fsim(&mut c, q, theta, phi);
                int_placed += 1;
            } else if (layer + q) % 5 == 0 {
                add_bdg(&mut c, q, theta * 0.45);
            } else {
                add_givens(&mut c, q, theta);
            }
            q += 2;
        }

        // fSWAP-routed 2D mixing across the chain cut (builds 2D volume-law entanglement).
        if layer % 2 == 1 {
            let offset = (layer / 2) % 2;
            let mut idx = offset;
            while idx + 1 < n {
                add_fswap(&mut c, idx);
                idx += 2;
            }
        }

        // Explicit Rzz interactions when not using fSim mode.
        if use_fsim_phi.is_none() {
            while int_placed < target_int {
                let p = (int_placed * 5 + layer * 3) % n;
                let q = (p + cols) % n;
                let (a, b) = if p != q { (p, q) } else { (p, (p + 1) % n) };
                if rzz_angle.abs() > 1e-12 {
                    c.add_gate(Gate::Rzz(rzz_angle), &[a, b]);
                } else {
                    c.add_gate(Gate::Cz, &[a, b]);
                }
                int_placed += 1;
            }
        }
    }
    (c, init_bits)
}

/// Circuit 2: 3-regular expander graph JW-hopping (`PauliRot`) + `Rzz` quench from Neel state.
/// Applies ALL expander edges in every round so every qubit lies in a full global light cone.
fn build_expander_jw_quench(
    n: usize,
    num_rounds: usize,
    m_int: usize,
    rzz_angle: f64,
    seed: u64,
) -> (Circuit, BitString) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let edges = build_expander_edges(n, seed ^ 0x1234_5678);
    let mut c = Circuit::new(n, 0);
    let mut init_bits = BitString::zeros(n);

    for q in (0..n).step_by(2) {
        c.add_gate(Gate::X, &[q]);
        init_bits.set(q, true);
    }

    let mut int_placed = 0usize;
    for round in 0..num_rounds {
        for q in 0..n {
            c.add_gate(Gate::Rz(rng.random_range(-0.35..0.35)), &[q]);
        }
        // Apply ALL edges of the 3-regular expander in this round (global scrambling!).
        for &(p, q) in &edges {
            let theta = rng.random_range(0.25..0.55);
            add_jw_hopping(&mut c, p, q, theta);
        }
        let target_int = ((round + 1) * m_int) / num_rounds;
        while int_placed < target_int {
            let (p, q) = edges[(int_placed * 7 + round * 3) % edges.len()];
            c.add_gate(Gate::Rzz(rzz_angle), &[p, q]);
            int_placed += 1;
        }
    }
    (c, init_bits)
}

fn run_mps_eval(
    circuit: &Circuit,
    obs: &[Vec<PauliTerm>],
    chi: usize,
) -> (Vec<f64>, f64, f64, usize, f64) {
    let t = Instant::now();
    let mut mps = MpsBackend::new(BENCH_SEED, chi);
    mps.init(circuit.num_qubits, 0).unwrap();
    for inst in &circuit.instructions {
        mps.apply(inst).unwrap();
    }
    let vals = mps.pauli_expectations(obs).unwrap();
    let disc = mps.truncation_discarded();
    let flb = mps.fidelity_lower_bound();
    let peak_chi = mps.current_max_bond_dim();
    (vals, disc, flb, peak_chi, t.elapsed().as_secs_f64() * 1e3)
}

fn run_camps_eval(
    circuit: &Circuit,
    obs: &[Vec<PauliTerm>],
    chi: usize,
) -> (Vec<f64>, f64, usize, f64) {
    let t = Instant::now();
    let mut camps = CampsBackend::new(BENCH_SEED, chi);
    camps.init(circuit.num_qubits, 0).unwrap();
    for inst in &circuit.instructions {
        camps.apply(inst).unwrap();
    }
    let vals = camps.pauli_expectations(obs).unwrap();
    let disc = camps.truncation_discarded();
    let peak_chi = camps.current_max_bond_dim();
    (vals, disc, peak_chi, t.elapsed().as_secs_f64() * 1e3)
}

fn run_gate_a1_a2_summary() {
    println!(
        "=========================================================================================="
    );
    println!("SECTION 1: GATE A1 (SMALL-n EXACT GROUND TRUTH) & GATE A2 (DELIBERATE BREAKDOWN)");
    println!(
        "=========================================================================================="
    );

    let n10 = 10usize;
    let (c10, init10) = build_fswap_2d_quench(2, 5, 4, 6, 0.35, None, BENCH_SEED);
    let jw10 = jw_xx_string(n10);

    let mut sv = StatevectorBackend::new(BENCH_SEED);
    sv.init(n10, 0).unwrap();
    for inst in &c10.instructions {
        sv.apply(inst).unwrap();
    }
    let sv_amps = sv.state_vector();
    let sv_jw = sv.pauli_expectations(&[jw10]).unwrap()[0];
    let sv_echo = sv_amps[init10.to_usize()].norm_sqr();

    let mut sfgs10 = AsSfgsState::simulate(
        &c10,
        &AsSfgsOptions {
            r_max: 64,
            initial_state: None,
        },
    )
    .unwrap();
    let sfgs_amps = sfgs10.to_statevector();
    let max_amp_err = sv_amps
        .iter()
        .zip(&sfgs_amps)
        .map(|(a, b)| (a - b).norm())
        .fold(0.0f64, f64::max);
    let jw_err =
        (sfgs10.expectation_jw_string(0, n10 - 1, PauliAxis::X, PauliAxis::X) - sv_jw).abs();
    let echo_err = (sfgs10.loschmidt_echo(&init10) - sv_echo).abs();

    println!(
        "Gate A1 (n=10 untruncated, R={}): max_amp_err={:.2e}  jw_err={:.2e}  echo_err={:.2e}  max|Z|={:.3}",
        sfgs10.rank(),
        max_amp_err,
        jw_err,
        echo_err,
        sfgs10.diagnostics.max_abs_z
    );

    for &n in &[12usize, 48usize] {
        let mut rng = ChaCha8Rng::seed_from_u64(BENCH_SEED + n as u64);
        let mut c = Circuit::new(n, 0);
        for q in (0..n).step_by(2) {
            c.add_gate(Gate::X, &[q]);
        }
        for layer in 0..8 {
            for q in (layer % 2..n - 1).step_by(2) {
                add_fsim(&mut c, q, rng.random_range(0.5..1.0), 0.0);
            }
            for k in 0..5 {
                let p = (layer * 7 + k * 5) % n;
                let q = (p + 1) % n;
                if k % 2 == 0 {
                    c.add_gate(Gate::Cz, &[p, q]);
                } else {
                    c.add_gate(Gate::Rzz(std::f64::consts::FRAC_PI_2), &[p, q]);
                }
            }
        }
        let t = Instant::now();
        let sfgs = AsSfgsState::simulate(
            &c,
            &AsSfgsOptions {
                r_max: 16,
                initial_state: None,
            },
        )
        .unwrap();
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let f_exact_str = if n == 12 {
            let mut sv12 = StatevectorBackend::new(BENCH_SEED);
            sv12.init(n, 0).unwrap();
            for inst in &c.instructions {
                sv12.apply(inst).unwrap();
            }
            let a_sv = sv12.state_vector();
            let a_sf = sfgs.to_statevector();
            let n2: f64 = a_sf.iter().map(|v| v.norm_sqr()).sum();
            let ip: Complex64 = a_sv.iter().zip(&a_sf).map(|(a, b)| a.conj() * b).sum();
            format!("{:.4}", (ip.norm_sqr() / n2).clamp(0.0, 1.0))
        } else {
            "N/A (2^48)".to_string()
        };
        println!(
            "Gate A2 Breakdown (n={n:>2}, 40 strong CZ/Rzz, R_max=16): time={ms:>6.1}ms  sum_eps={:.3}  F_lb={:.4}  F_exact={f_exact_str}  drift={:.2e}  max|Z|={:.3}  k_cancel={:.2}",
            sfgs.diagnostics.sum_eps_step,
            sfgs.diagnostics.f_lb,
            sfgs.diagnostics.max_refresh_drift,
            sfgs.diagnostics.max_abs_z,
            sfgs.diagnostics.kappa_cancel
        );
    }
}

fn run_midscale_sv_crossover() {
    println!(
        "\n=========================================================================================="
    );
    println!(
        "SECTION 2: GATE A3a MID-SCALE EXACT SV CROSSOVER (n = 20, 2^20 = 1,048,576 amplitudes)"
    );
    println!(
        "=========================================================================================="
    );

    let n = 20usize;
    let obs_z = vec![PauliTerm::z(n / 2)];
    let obs_jw = jw_xx_string(n);
    let obs = vec![obs_z.clone(), obs_jw.clone()];

    // Case A: 4x5 fSWAP-2D volume-law fSim(theta, phi=0.36) quench, D=20, M_int=16.
    let (c20_fsim, init20) = build_fswap_2d_quench(4, 5, 20, 16, 0.0, Some(0.36), BENCH_SEED);
    let t_sv = Instant::now();
    let mut sv = StatevectorBackend::new(BENCH_SEED);
    sv.init(n, 0).unwrap();
    for inst in &c20_fsim.instructions {
        sv.apply(inst).unwrap();
    }
    let sv_vals = sv.pauli_expectations(&obs).unwrap();
    let sv_echo = sv.state_vector()[init20.to_usize()].norm_sqr();
    let sv_ms = t_sv.elapsed().as_secs_f64() * 1e3;
    println!(
        "Circuit A (n=20 4x5 fSWAP-2D fSim(phi=0.36), D=20, M_int=16, {} gates)",
        c20_fsim.instructions.len()
    );
    println!(
        "  Exact SV: time={sv_ms:.1}ms  <Z_10>={:.6}  <X_0 Z..X_19>={:.6}  Echo={:.6e}\n",
        sv_vals[0], sv_vals[1], sv_echo
    );
    println!(
        "{:<26} {:>9} {:>10} {:>10} {:>10} {:>10} {:>24}",
        "Engine", "Time(ms)", "Err(<Z>)", "Err(JW)", "F_lb", "F_exact", "Notes"
    );
    println!("{}", "-".repeat(105));

    for &r_max in &[16usize, 32, 64] {
        let t = Instant::now();
        let mut sfgs = AsSfgsState::simulate(
            &c20_fsim,
            &AsSfgsOptions {
                r_max,
                initial_state: None,
            },
        )
        .unwrap();
        let z_val = sfgs.expectation_z(n / 2);
        let jw_val = sfgs.expectation_jw_string(0, n - 1, PauliAxis::X, PauliAxis::X);
        let echo_val = sfgs.loschmidt_echo(&init20);
        let ms = t.elapsed().as_secs_f64() * 1e3;

        let sfgs_amps = sfgs.to_statevector();
        let n2: f64 = sfgs_amps.iter().map(|v| v.norm_sqr()).sum();
        let ip: Complex64 = sv
            .state_vector()
            .iter()
            .zip(&sfgs_amps)
            .map(|(a, b)| a.conj() * b)
            .sum();
        let f_exact = (ip.norm_sqr() / n2).clamp(0.0, 1.0);

        println!(
            "{:<26} {:>9.1} {:>10.2e} {:>10.2e} {:>10.4} {:>10.4} {:>24}",
            format!("AS-SFGS (R_max={r_max})"),
            ms,
            (z_val - sv_vals[0]).abs(),
            (jw_val - sv_vals[1]).abs(),
            sfgs.diagnostics.f_lb,
            f_exact,
            format!(
                "e_echo={:.1e} d={:.1e}",
                (echo_val - sv_echo).abs(),
                sfgs.diagnostics.max_refresh_drift
            )
        );
    }

    for &chi in &[16usize, 32, 64, 128] {
        let (vals, disc, flb, peak, ms) = run_mps_eval(&c20_fsim, &obs, chi);
        println!(
            "{:<26} {:>9.1} {:>10.2e} {:>10.2e} {:>10.4} {:>10} {:>24}",
            format!("MpsBackend (chi={chi})"),
            ms,
            (vals[0] - sv_vals[0]).abs(),
            (vals[1] - sv_vals[1]).abs(),
            flb,
            "-",
            format!("peak={peak} disc={disc:.3}")
        );
    }

    for &chi in &[16usize, 32] {
        let (vals, disc, peak, ms) = run_camps_eval(&c20_fsim, &obs, chi);
        println!(
            "{:<26} {:>9.1} {:>10.2e} {:>10.2e} {:>10} {:>10} {:>24}",
            format!("CampsBackend (chi={chi})"),
            ms,
            (vals[0] - sv_vals[0]).abs(),
            (vals[1] - sv_vals[1]).abs(),
            "-",
            "-",
            format!("peak={peak} disc={disc:.3}")
        );
    }

    // Case B: n = 20 3-regular expander full-edge JW-hopping + M_int=16 Rzz(0.30).
    let (ce20, inite20) = build_expander_jw_quench(n, 3, 16, 0.30, BENCH_SEED + 1);
    let t_sv = Instant::now();
    let mut sv_e = StatevectorBackend::new(BENCH_SEED);
    sv_e.init(n, 0).unwrap();
    for inst in &ce20.instructions {
        sv_e.apply(inst).unwrap();
    }
    let sve_vals = sv_e.pauli_expectations(&obs).unwrap();
    let sve_echo = sv_e.state_vector()[inite20.to_usize()].norm_sqr();
    let sve_ms = t_sv.elapsed().as_secs_f64() * 1e3;
    println!(
        "\nCircuit B (n=20 full 3-regular expander JW-hopping, M_int=16, Rzz=0.30, {} gates)",
        ce20.instructions.len()
    );
    println!(
        "  Exact SV: time={sve_ms:.1}ms  <Z_10>={:.6}  <X_0 Z..X_19>={:.6}  Echo={:.6e}\n",
        sve_vals[0], sve_vals[1], sve_echo
    );
    println!(
        "{:<26} {:>9} {:>10} {:>10} {:>10} {:>10} {:>24}",
        "Engine", "Time(ms)", "Err(<Z>)", "Err(JW)", "F_lb", "F_exact", "Notes"
    );
    println!("{}", "-".repeat(105));

    for &r_max in &[16usize, 32, 64] {
        let t = Instant::now();
        let mut sfgs = AsSfgsState::simulate(
            &ce20,
            &AsSfgsOptions {
                r_max,
                initial_state: None,
            },
        )
        .unwrap();
        let z_val = sfgs.expectation_z(n / 2);
        let jw_val = sfgs.expectation_jw_string(0, n - 1, PauliAxis::X, PauliAxis::X);
        let echo_val = sfgs.loschmidt_echo(&inite20);
        let ms = t.elapsed().as_secs_f64() * 1e3;

        let sfgs_amps = sfgs.to_statevector();
        let n2: f64 = sfgs_amps.iter().map(|v| v.norm_sqr()).sum();
        let ip: Complex64 = sv_e
            .state_vector()
            .iter()
            .zip(&sfgs_amps)
            .map(|(a, b)| a.conj() * b)
            .sum();
        let f_exact = (ip.norm_sqr() / n2).clamp(0.0, 1.0);
        println!(
            "{:<26} {:>9.1} {:>10.2e} {:>10.2e} {:>10.4} {:>10.4} {:>24}",
            format!("AS-SFGS (R_max={r_max})"),
            ms,
            (z_val - sve_vals[0]).abs(),
            (jw_val - sve_vals[1]).abs(),
            sfgs.diagnostics.f_lb,
            f_exact,
            format!(
                "e_echo={:.1e} k_c={:.2}",
                (echo_val - sve_echo).abs(),
                sfgs.diagnostics.kappa_cancel
            )
        );
    }
    for &chi in &[16usize, 32, 64] {
        let (vals, disc, flb, peak, ms) = run_mps_eval(&ce20, &obs, chi);
        println!(
            "{:<26} {:>9.1} {:>10.2e} {:>10.2e} {:>10.4} {:>10} {:>24}",
            format!("MpsBackend (chi={chi})"),
            ms,
            (vals[0] - sve_vals[0]).abs(),
            (vals[1] - sve_vals[1]).abs(),
            flb,
            "-",
            format!("peak={peak} disc={disc:.3}")
        );
    }
    for &k in &[4096usize, 16384] {
        let t = Instant::now();
        if let Ok(res) = run_spd_observable_budgeted(&ce20, &obs_z, k) {
            let ms = t.elapsed().as_secs_f64() * 1e3;
            println!(
                "{:<26} {:>9.1} {:>10.2e} {:>10} {:>10} {:>10} {:>24}",
                format!("SPD/PauliPath (K={k})"),
                ms,
                (res.mean - sve_vals[0]).abs(),
                "N/A",
                "-",
                "-",
                format!("disc={:.3}", res.total_discarded)
            );
        }
    }
}

fn run_beyond_sv_pareto() {
    println!(
        "\n=========================================================================================="
    );
    println!("SECTION 3: GATE A3b BEYOND-SV PARETO (n = 64, 8x8 fSWAP-2D VOLUME-LAW QUENCHES)");
    println!(
        "=========================================================================================="
    );

    let n64 = 64usize;
    let obs_z64 = vec![PauliTerm::z(n64 / 2)];
    let obs_jw64 = jw_xx_string(n64);
    let obs64 = vec![obs_z64.clone(), obs_jw64.clone()];

    // Circuit 1a: fSim(theta, phi=0.36) volume-law 8x8 quench (D=40, M_int=20 fSim -> Rzz(0.18))
    // Circuit 1b: Explicit KS-A3 probe: D=32, M_int=16, Rzz(0.30) volume-law 8x8 quench
    for &(label, depth, m_int, rzz_ang, fsim_phi) in &[
        (
            "Circuit 1a (8x8 fSWAP-2D fSim(phi=0.36), D=40, M_int=20)",
            40usize,
            20usize,
            0.0f64,
            Some(0.36),
        ),
        (
            "Circuit 1b (KS-A3 probe: 8x8 fSWAP-2D, D=32, M_int=16, Rzz=0.30)",
            32,
            16,
            0.30,
            None,
        ),
    ] {
        let (c64, init64) =
            build_fswap_2d_quench(8, 8, depth, m_int, rzz_ang, fsim_phi, BENCH_SEED);
        println!("\n{label} ({} gates)", c64.instructions.len());
        println!(
            "{:<26} {:>9} {:>10} {:>11} {:>9} {:>34}",
            "Engine", "Time(ms)", "<Z_32>", "<X_0Z..X63>", "F_lb", "Diagnostics / Sampling"
        );
        println!("{}", "-".repeat(104));

        for &r_max in &[16usize, 32, 64] {
            let t_ev = Instant::now();
            let mut sfgs = AsSfgsState::simulate(
                &c64,
                &AsSfgsOptions {
                    r_max,
                    initial_state: None,
                },
            )
            .unwrap();
            let ev_ms = t_ev.elapsed().as_secs_f64() * 1e3;

            let t_obs = Instant::now();
            let z_val = sfgs.expectation_z(n64 / 2);
            let jw_val = sfgs.expectation_jw_string(0, n64 - 1, PauliAxis::X, PauliAxis::X);
            let echo = sfgs.loschmidt_echo(&init64);
            let obs_ms = t_obs.elapsed().as_secs_f64() * 1e3;

            let n_shots = if r_max <= 32 { 200usize } else { 50usize };
            let t_samp = Instant::now();
            let samples = sfgs.sample_bitstrings(n_shots, BENCH_SEED);
            let samp_ms = t_samp.elapsed().as_secs_f64() * 1e3;

            assert!(samples.iter().all(|bs| bs.parity() == init64.parity()));
            let mean_hamming: f64 =
                samples.iter().map(|bs| bs.popcount() as f64).sum::<f64>() / n_shots as f64;
            let total_ms = ev_ms + obs_ms + samp_ms;

            println!(
                "{:<26} {:>9.1} {:>10.5} {:>11.5} {:>9.4} {:>34}",
                format!("AS-SFGS (R_max={r_max})"),
                total_ms,
                z_val,
                jw_val,
                sfgs.diagnostics.f_lb,
                format!("ev={ev_ms:.0} s{n_shots}={samp_ms:.0}ms echo={echo:.1e}")
            );
            println!(
                "    -> diag: R_pk={} cmp={} F_euc={:.4} sum_th={:.3} drift={:.1e} k_G={:.1} k_c={:.2} max|Z|={:.3} <H>={:.2}",
                sfgs.diagnostics.peak_rank,
                sfgs.diagnostics.num_compressions,
                sfgs.diagnostics.f_lb_euclidean,
                sfgs.diagnostics.sum_theta,
                sfgs.diagnostics.max_refresh_drift,
                sfgs.diagnostics.kappa_gram,
                sfgs.diagnostics.kappa_cancel,
                sfgs.diagnostics.max_abs_z,
                mean_hamming
            );
        }

        for &chi in &[16usize, 32, 64] {
            let (vals, disc, flb, peak, ms) = run_mps_eval(&c64, &obs64, chi);
            println!(
                "{:<26} {:>9.1} {:>10.5} {:>11.5} {:>9.4} {:>34}",
                format!("MpsBackend (chi={chi})"),
                ms,
                vals[0],
                vals[1],
                flb,
                format!("peak_chi={peak} disc={disc:.4}")
            );
        }

        let (vals, disc, peak, ms) = run_camps_eval(&c64, &obs64, 8);
        println!(
            "{:<26} {:>9.1} {:>10.5} {:>11.5} {:>9} {:>34}",
            "CampsBackend (chi=8)",
            ms,
            vals[0],
            vals[1],
            "-",
            format!("peak_chi={peak} disc={disc:.4}")
        );

        let t_spd = Instant::now();
        match run_spd_observable_budgeted(&c64, &obs_z64, 16384) {
            Ok(res) => println!(
                "{:<26} {:>9.1} {:>10.5} {:>11} {:>9} {:>34}",
                "SPD/PauliPath (K=16k)",
                t_spd.elapsed().as_secs_f64() * 1e3,
                res.mean,
                "N/A",
                "-",
                format!("disc={:.4} (no samples/echo)", res.total_discarded)
            ),
            Err(e) => println!(
                "{:<26} {:>9} {:>10} {:>11} {:>9} {:>34}",
                "SPD/PauliPath (K=16k)",
                "-",
                "REJECT",
                "-",
                "-",
                format!("{e}")
            ),
        }
    }

    // Circuit 2: 3-regular expander JW-hopping + Rzz on n = 64 and n = 128.
    println!(
        "\n=========================================================================================="
    );
    println!(
        "SECTION 4: GATE A3c BEYOND-SV 3-REGULAR EXPANDER JW-HOPPING + RZZ (n = 64 & n = 128)"
    );
    println!(
        "=========================================================================================="
    );

    for &(n, rounds, m_int, rzz_ang, r_max, n_shots) in &[
        (64usize, 3usize, 16usize, 0.25f64, 32usize, 200usize),
        (64, 3, 16, 0.30, 32, 200),
        (64, 3, 16, 0.30, 64, 50),
        (128, 2, 16, 0.25, 16, 100),
    ] {
        let (ce, init_e) =
            build_expander_jw_quench(n, rounds, m_int, rzz_ang, BENCH_SEED + n as u64);
        let obs_z = vec![PauliTerm::z(n / 2)];
        let obs_jw = jw_xx_string(n);
        let obs = vec![obs_z.clone(), obs_jw.clone()];

        println!(
            "\nExpander n={n} (rounds={rounds}, M_int={m_int} Rzz({rzz_ang:.2}), {} instructions):",
            ce.instructions.len()
        );
        let t_ev = Instant::now();
        let mut sfgs = AsSfgsState::simulate(
            &ce,
            &AsSfgsOptions {
                r_max,
                initial_state: None,
            },
        )
        .unwrap();
        let ev_ms = t_ev.elapsed().as_secs_f64() * 1e3;
        let z_val = sfgs.expectation_z(n / 2);
        let jw_val = sfgs.expectation_jw_string(0, n - 1, PauliAxis::X, PauliAxis::X);
        let echo = sfgs.loschmidt_echo(&init_e);
        let t_samp = Instant::now();
        let samples = sfgs.sample_bitstrings(n_shots, BENCH_SEED);
        let samp_ms = t_samp.elapsed().as_secs_f64() * 1e3;
        assert!(samples.iter().all(|bs| bs.parity() == init_e.parity()));

        println!(
            "  AS-SFGS (R_max={r_max:>2}): ev={ev_ms:>6.1}ms  samp({n_shots})={samp_ms:>6.1}ms  F_lb={:.4} (euc={:.4})  <Z>={z_val:.5}  <JW>={jw_val:.5}  echo={echo:.2e}  drift={:.1e}  max|Z|={:.3}",
            sfgs.diagnostics.f_lb,
            sfgs.diagnostics.f_lb_euclidean,
            sfgs.diagnostics.max_refresh_drift,
            sfgs.diagnostics.max_abs_z
        );

        // Run MPS & SPD baselines once per (n, rzz_ang).
        if (n == 64 && r_max == 32 && (rzz_ang - 0.30).abs() < 1e-6) || n == 128 {
            let chis: &[usize] = if n == 64 { &[16, 32] } else { &[16] };
            for &chi in chis {
                let (vals, disc, flb, peak, ms) = run_mps_eval(&ce, &obs, chi);
                println!(
                    "  MpsBackend (chi={chi:>2}): time={ms:>7.1}ms  F_lb={flb:.4}  <Z>={:.5}  <JW>={:.5}  peak={peak}  disc={disc:.4}",
                    vals[0], vals[1]
                );
            }
            let t_spd = Instant::now();
            match run_spd_observable_budgeted(&ce, &obs_z, 8192) {
                Ok(res) => {
                    println!(
                        "  SPD/PauliPath(K=8k): time={:>7.1}ms  <Z>={:.5}  disc={:.4}  (no samples/echo)",
                        t_spd.elapsed().as_secs_f64() * 1e3,
                        res.mean,
                        res.total_discarded
                    );
                }
                Err(e) => println!("  SPD/PauliPath(K=8k): REJECT ({e})"),
            }
        }
    }
}

fn main() {
    run_gate_a1_a2_summary();
    run_midscale_sv_crossover();
    run_beyond_sv_pareto();
}
