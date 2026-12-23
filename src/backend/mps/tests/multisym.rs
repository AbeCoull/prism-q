use num_complex::Complex64;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::super::u1::{SymmetrySummary, detect_symmetry_summary};
use super::*;
use crate::backend::statevector::StatevectorBackend;
use crate::circuit::{Circuit, Instruction, smallvec};
use crate::gates::Gate;
use crate::pauli::PauliTerm;
use crate::{BackendKind, sim};

fn state_l2_diff(a: &[Complex64], b: &[Complex64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (*x - *y).norm_sqr())
        .sum::<f64>()
        .sqrt()
}

fn xy_hop_gate(dt: f64, t_hop: f64) -> [[Complex64; 4]; 4] {
    let c = (dt * t_hop).cos();
    let s = (dt * t_hop).sin();
    let diag = Complex64::new(c, 0.0);
    let off = Complex64::new(0.0, -s);
    [
        [ONE, ZERO, ZERO, ZERO],
        [ZERO, diag, off, ZERO],
        [ZERO, off, diag, ZERO],
        [ZERO, ZERO, ZERO, ONE],
    ]
}

fn fswap_gate() -> [[Complex64; 4]; 4] {
    [
        [ONE, ZERO, ZERO, ZERO],
        [ZERO, ZERO, ONE, ZERO],
        [ZERO, ONE, ZERO, ZERO],
        [ZERO, ZERO, ZERO, Complex64::new(-1.0, 0.0)],
    ]
}

fn kitaev_gate(dt: f64, jx: f64, jy: f64, jz: f64) -> [[Complex64; 4]; 4] {
    let e_zz = Complex64::from_polar(1.0, -dt * jz);
    let e_opp = Complex64::from_polar(1.0, dt * jz);
    let cp = (dt * (jx - jy)).cos();
    let sp = (dt * (jx - jy)).sin();
    let cm = (dt * (jx + jy)).cos();
    let sm = (dt * (jx + jy)).sin();
    let a = e_zz * Complex64::new(cp, 0.0);
    let b = e_zz * Complex64::new(0.0, -sp);
    let c = e_opp * Complex64::new(cm, 0.0);
    let d = e_opp * Complex64::new(0.0, -sm);
    [
        [a, ZERO, ZERO, b],
        [ZERO, c, d, ZERO],
        [ZERO, d, c, ZERO],
        [b, ZERO, ZERO, a],
    ]
}

fn build_fermi_hubbard_circuit(n: usize, steps: usize, dt: f64, seed: u64) -> Circuit {
    assert!(n.is_multiple_of(2));
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut c = Circuit::new(n, 0);
    let sites = n / 2;
    for s in 0..sites {
        let q = if s.is_multiple_of(2) {
            2 * s
        } else {
            2 * s + 1
        };
        c.add_gate(Gate::X, &[q]);
    }
    let fswap = fswap_gate();
    for _ in 0..steps {
        for s in 0..sites {
            let u = 0.6 + 0.5 * rng.random::<f64>();
            c.add_gate(Gate::Rzz(dt * u), &[2 * s, 2 * s + 1]);
        }
        for parity in 0..2 {
            for s in (parity..sites - 1).step_by(2) {
                let q0 = 2 * s;
                let t_up = 0.7 + 0.4 * rng.random::<f64>();
                let t_dn = 0.7 + 0.4 * rng.random::<f64>();
                c.add_gate(Gate::Fused2q(Box::new(fswap)), &[q0 + 1, q0 + 2]);
                c.add_gate(
                    Gate::Fused2q(Box::new(xy_hop_gate(dt, t_up))),
                    &[q0, q0 + 1],
                );
                c.add_gate(
                    Gate::Fused2q(Box::new(xy_hop_gate(dt, t_dn))),
                    &[q0 + 2, q0 + 3],
                );
                c.add_gate(Gate::Fused2q(Box::new(fswap)), &[q0 + 1, q0 + 2]);
            }
        }
        for q in 0..n {
            let mu = (rng.random::<f64>() - 0.5) * dt;
            c.add_gate(Gate::Rz(mu), &[q]);
        }
    }
    c
}

fn build_tfim_circuit(n: usize, layers: usize, dt: f64, seed: u64, plus_init: bool) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut c = Circuit::new(n, 0);
    if plus_init {
        for q in 0..n {
            c.add_gate(Gate::H, &[q]);
        }
    }
    for layer in 0..layers {
        let start = layer % 2;
        for q in (start..n - 1).step_by(2) {
            let j = 0.8 + 0.4 * rng.random::<f64>();
            c.add_gate(Gate::Rzz(2.0 * dt * j), &[q, q + 1]);
        }
        for q in 0..n {
            let h = 0.6 + 0.4 * rng.random::<f64>();
            c.add_gate(Gate::Rx(2.0 * dt * h), &[q]);
        }
    }
    c
}

fn build_kitaev_circuit(n: usize, layers: usize, dt: f64, seed: u64) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut c = Circuit::new(n, 0);
    for q in (1..n).step_by(2) {
        c.add_gate(Gate::X, &[q]);
    }
    for layer in 0..layers {
        let start = layer % 2;
        for q in (start..n - 1).step_by(2) {
            let jx = 0.8 + 0.4 * rng.random::<f64>();
            let jy = -0.5 - 0.3 * rng.random::<f64>();
            let jz = 0.3 + 0.4 * rng.random::<f64>();
            c.add_gate(
                Gate::Fused2q(Box::new(kitaev_gate(dt, jx, jy, jz))),
                &[q, q + 1],
            );
        }
        for q in 0..n {
            let hz = (rng.random::<f64>() - 0.5) * dt;
            c.add_gate(Gate::Rz(hz), &[q]);
        }
    }
    c
}

fn build_pauli_rot_heisenberg_circuit(
    n: usize,
    layers: usize,
    dt: f64,
    seed: u64,
    u1_equal: bool,
) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut c = Circuit::new(n, 0);
    for q in (1..n).step_by(2) {
        c.add_gate(Gate::X, &[q]);
    }
    for layer in 0..layers {
        let start = layer % 2;
        for q in (start..n - 1).step_by(2) {
            let jx = 0.6 + 0.4 * rng.random::<f64>();
            let jy = if u1_equal {
                jx
            } else {
                0.2 + 0.4 * rng.random::<f64>()
            };
            let jz = 0.3 + 0.5 * rng.random::<f64>();
            c.add_pauli_rotation(2.0 * dt * jx, &[PauliTerm::x(q), PauliTerm::x(q + 1)]);
            c.add_pauli_rotation(2.0 * dt * jy, &[PauliTerm::y(q), PauliTerm::y(q + 1)]);
            c.add_pauli_rotation(2.0 * dt * jz, &[PauliTerm::z(q), PauliTerm::z(q + 1)]);
        }
        for q in 0..n {
            let hz = (rng.random::<f64>() - 0.5) * dt;
            c.add_gate(Gate::Rz(hz), &[q]);
        }
    }
    c
}

fn build_multi_orbital_circuit(
    n: usize,
    k_flavors: usize,
    steps: usize,
    dt: f64,
    seed: u64,
) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut c = Circuit::new(n, 0);
    for q in (0..n).step_by(2) {
        c.add_gate(Gate::X, &[q]);
    }
    for _ in 0..steps {
        for q in 0..n - 1 {
            let u = 0.3 + 0.5 * rng.random::<f64>();
            c.add_gate(Gate::Rzz(dt * u), &[q, q + 1]);
        }
        for q in 0..n.saturating_sub(k_flavors) {
            let t = 0.5 + 0.4 * rng.random::<f64>();
            c.add_gate(
                Gate::Fused2q(Box::new(xy_hop_gate(dt, t))),
                &[q, q + k_flavors],
            );
        }
        for q in 0..n {
            let hz = (rng.random::<f64>() - 0.5) * dt;
            c.add_gate(Gate::Rz(hz), &[q]);
        }
    }
    c
}

fn assert_exact_parity_vs_sv(circuit: &Circuit, label: &str) {
    let n = circuit.num_qubits;

    let mut sv = StatevectorBackend::new(42);
    sv.init(n, 0).unwrap();
    sv.apply_instructions(&circuit.instructions).unwrap();
    let sv_amps = sv.export_statevector().unwrap();

    let mut mps = MpsBackend::new(42, 64);
    mps.set_svd_epsilon(0.0);
    mps.init(n, 0).unwrap();
    mps.apply_instructions(&circuit.instructions).unwrap();
    let mps_amps = mps.export_statevector().unwrap();

    let l2 = state_l2_diff(&sv_amps, &mps_amps);
    assert!(l2 < 1e-13, "{label}: L2 state error {l2:.3e} >= 1e-13");

    let mut obs: Vec<Vec<PauliTerm>> = Vec::new();
    for q in 0..n {
        obs.push(vec![PauliTerm::z(q)]);
        obs.push(vec![PauliTerm::x(q)]);
    }
    for q in 0..n - 1 {
        obs.push(vec![PauliTerm::z(q), PauliTerm::z(q + 1)]);
    }
    let sv_exp = sv.pauli_expectations(&obs).unwrap();
    let mps_exp = mps.pauli_expectations(&obs).unwrap();
    for (i, (a, b)) in sv_exp.iter().zip(&mps_exp).enumerate() {
        let diff = (a - b).abs();
        assert!(diff < 1e-13, "{label}: obs[{i}] diff {diff:.3e} >= 1e-13");
    }
}

#[test]
fn multisym_fermi_hubbard_12q_u1_squared_exact_parity() {
    let circuit = build_fermi_hubbard_circuit(12, 3, 0.25, 42);
    assert_eq!(
        detect_symmetry_summary(12, &circuit.instructions),
        Some(SymmetrySummary::U1Multi {
            consumed: circuit.instructions.len(),
            num_components: 2,
        })
    );
    assert_exact_parity_vs_sv(&circuit, "fermi_hubbard_12q_u1^2");
}

#[test]
fn multisym_tfim_12q_h_frame_one_sector_exact_parity() {
    let circuit = build_tfim_circuit(12, 6, 0.25, 42, true);
    assert_eq!(
        detect_symmetry_summary(12, &circuit.instructions),
        Some(SymmetrySummary::Z2 {
            consumed: circuit.instructions.len(),
            h_frame: true,
            two_sector: false,
        })
    );
    assert_exact_parity_vs_sv(&circuit, "tfim_12q_plus_h_frame_1sec");

    // Verify fused sim::simulate stream also preserves 1-sector H-frame detection and parity.
    let fused = crate::circuit::fusion::fuse_circuit(&circuit, true);
    assert_eq!(
        detect_symmetry_summary(12, &fused.instructions),
        Some(SymmetrySummary::Z2 {
            consumed: fused.instructions.len(),
            h_frame: true,
            two_sector: false,
        })
    );
    let sv_res = sim::simulate(&circuit)
        .backend(BackendKind::Statevector)
        .seed(42)
        .run()
        .unwrap();
    let mps_res = sim::simulate(&circuit)
        .backend(BackendKind::Mps { max_bond_dim: 64 })
        .seed(42)
        .run()
        .unwrap();
    let max_p = sv_res
        .probabilities
        .unwrap()
        .iter()
        .zip(mps_res.probabilities.unwrap().iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(max_p < 1e-12, "fused TFIM max prob diff {max_p:.3e}");
}

#[test]
fn multisym_tfim_12q_h_frame_two_sector_exact_parity() {
    let circuit = build_tfim_circuit(12, 6, 0.25, 42, false);
    assert_eq!(
        detect_symmetry_summary(12, &circuit.instructions),
        Some(SymmetrySummary::Z2 {
            consumed: circuit.instructions.len(),
            h_frame: true,
            two_sector: true,
        })
    );
    assert_exact_parity_vs_sv(&circuit, "tfim_12q_zero_h_frame_2sec");
}

#[test]
fn multisym_kitaev_12q_z_frame_one_sector_exact_parity() {
    let circuit = build_kitaev_circuit(12, 6, 0.25, 42);
    assert_eq!(
        detect_symmetry_summary(12, &circuit.instructions),
        Some(SymmetrySummary::Z2 {
            consumed: circuit.instructions.len(),
            h_frame: false,
            two_sector: false,
        })
    );
    assert_exact_parity_vs_sv(&circuit, "kitaev_12q_z_frame_1sec");
}

#[test]
fn multisym_native_pauli_rot_12q_u1_and_z2_exact_parity() {
    let u1_circ = build_pauli_rot_heisenberg_circuit(12, 4, 0.2, 42, true);
    assert_eq!(
        detect_symmetry_summary(12, &u1_circ.instructions),
        Some(SymmetrySummary::U1Single {
            consumed: u1_circ.instructions.len(),
        })
    );
    assert_exact_parity_vs_sv(&u1_circ, "native_pauli_rot_12q_u1");

    let z2_circ = build_pauli_rot_heisenberg_circuit(12, 4, 0.2, 42, false);
    assert_eq!(
        detect_symmetry_summary(12, &z2_circ.instructions),
        Some(SymmetrySummary::Z2 {
            consumed: z2_circ.instructions.len(),
            h_frame: false,
            two_sector: false,
        })
    );
    assert_exact_parity_vs_sv(&z2_circ, "native_pauli_rot_12q_z2");

    // Verify full sim::simulate pipeline passes native PauliRot through without CNOT expansion.
    for (label, circ) in [("u1_sim", &u1_circ), ("z2_sim", &z2_circ)] {
        let sv_probs = sim::simulate(circ)
            .backend(BackendKind::Statevector)
            .seed(42)
            .run()
            .unwrap()
            .probabilities
            .unwrap();
        let mps_probs = sim::simulate(circ)
            .backend(BackendKind::Mps { max_bond_dim: 64 })
            .seed(42)
            .run()
            .unwrap()
            .probabilities
            .unwrap();
        let max_diff = sv_probs
            .iter()
            .zip(mps_probs.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(max_diff < 1e-12, "{label}: max prob diff {max_diff:.3e}");
    }
}

#[test]
fn multisym_multi_orbital_12q_k4_and_k6_capped_exact_parity() {
    let c4 = build_multi_orbital_circuit(12, 4, 2, 0.25, 42);
    assert_eq!(
        detect_symmetry_summary(12, &c4.instructions),
        Some(SymmetrySummary::U1Multi {
            consumed: c4.instructions.len(),
            num_components: 4,
        })
    );
    assert_exact_parity_vs_sv(&c4, "multi_orbital_12q_k4");

    let c6 = build_multi_orbital_circuit(12, 6, 2, 0.25, 42);
    assert_eq!(
        detect_symmetry_summary(12, &c6.instructions),
        Some(SymmetrySummary::U1Multi {
            consumed: c6.instructions.len(),
            num_components: 4,
        })
    );
    assert_exact_parity_vs_sv(&c6, "multi_orbital_12q_k6_capped_to_4");
}

#[test]
fn multisym_prefix_break_and_z2_pauli_flips_exact_parity() {
    // 1. U(1)^2 prefix followed by Ry / T / Cx / weight-3 PauliRot suffix.
    let mut fh = build_fermi_hubbard_circuit(10, 2, 0.25, 42);
    let fh_prefix = fh.instructions.len();
    fh.add_gate(Gate::Ry(0.41), &[2]);
    fh.add_gate(Gate::T, &[5]);
    fh.add_gate(Gate::Cx, &[2, 3]);
    fh.add_pauli_rotation(0.27, &[PauliTerm::x(1), PauliTerm::y(4), PauliTerm::z(7)]);
    assert_eq!(
        detect_symmetry_summary(10, &fh.instructions),
        Some(SymmetrySummary::U1Multi {
            consumed: fh_prefix,
            num_components: 2,
        })
    );
    assert_exact_parity_vs_sv(&fh, "fermi_hubbard_prefix_break");

    // 2. Z-frame Z_2 prefix with mid-circuit X and Y flips followed by Ry / Cx suffix.
    let mut kit = build_kitaev_circuit(10, 2, 0.25, 42);
    kit.add_gate(Gate::X, &[3]);
    kit.add_gate(Gate::Y, &[6]);
    kit.add_gate(
        Gate::Fused2q(Box::new(kitaev_gate(0.25, 0.9, -0.4, 0.3))),
        &[2, 3],
    );
    kit.add_gate(
        Gate::Fused2q(Box::new(kitaev_gate(0.25, 0.7, -0.5, 0.2))),
        &[5, 6],
    );
    let kit_prefix = kit.instructions.len();
    kit.add_gate(Gate::Ry(-0.37), &[4]);
    kit.add_gate(Gate::Cx, &[4, 5]);
    assert_eq!(
        detect_symmetry_summary(10, &kit.instructions),
        Some(SymmetrySummary::Z2 {
            consumed: kit_prefix,
            h_frame: false,
            two_sector: false,
        })
    );
    assert_exact_parity_vs_sv(&kit, "kitaev_z2_flips_and_prefix_break");

    // 3. H-frame Z_2 prefix with mid-circuit Z and Y flips followed by T / Cx suffix.
    let mut tfim = build_tfim_circuit(10, 3, 0.25, 42, true);
    tfim.add_gate(Gate::Z, &[2]);
    tfim.add_gate(Gate::Y, &[7]);
    tfim.add_gate(Gate::Rzz(0.4), &[2, 3]);
    tfim.add_gate(Gate::Rx(0.3), &[7]);
    let tfim_prefix = tfim.instructions.len();
    tfim.add_gate(Gate::T, &[3]);
    tfim.add_gate(Gate::Cx, &[3, 4]);
    assert_eq!(
        detect_symmetry_summary(10, &tfim.instructions),
        Some(SymmetrySummary::Z2 {
            consumed: tfim_prefix,
            h_frame: true,
            two_sector: false,
        })
    );
    assert_exact_parity_vs_sv(&tfim, "tfim_h_frame_flips_and_prefix_break");
}

#[test]
fn multisym_truncated_16q_discarded_and_fidelity_bound_parity_vs_dense() {
    let fh = build_fermi_hubbard_circuit(16, 3, 0.3, 42);
    let kit = build_kitaev_circuit(16, 10, 0.35, 42);

    let id_gate = Instruction::Gate {
        gate: Gate::Id,
        targets: smallvec![0],
    };

    for (label, circuit) in [("fermi_hubbard_16q", &fh), ("kitaev_16q", &kit)] {
        let mut sv = StatevectorBackend::new(42);
        sv.init(16, 0).unwrap();
        sv.apply_instructions(&circuit.instructions).unwrap();
        let exact = sv.export_statevector().unwrap();

        let mut sym = MpsBackend::new(42, 32);
        sym.init(16, 0).unwrap();
        sym.apply_instructions(&circuit.instructions).unwrap();

        let mut dense = MpsBackend::new(42, 32);
        dense.init(16, 0).unwrap();
        // Applying a single instruction first clears `fresh_zero` without altering the state.
        dense.apply(&id_gate).unwrap();
        dense.apply_instructions(&circuit.instructions).unwrap();

        assert!(
            sym.truncation_discarded() > 0.0,
            "{label}: expected chi=32 truncation"
        );
        assert!(
            dense.truncation_discarded() > 0.0,
            "{label}: expected dense chi=32 truncation"
        );

        let approx = sym.export_statevector().unwrap();
        let overlap: Complex64 = exact.iter().zip(&approx).map(|(a, b)| a.conj() * b).sum();
        let true_fidelity = overlap.norm_sqr();
        assert!(
            sym.fidelity_lower_bound() <= true_fidelity + 1e-12,
            "{label}: certified fidelity lower bound {:.8} exceeded true fidelity {:.8}",
            sym.fidelity_lower_bound(),
            true_fidelity
        );

        let rel_disc_diff = (sym.truncation_discarded() - dense.truncation_discarded()).abs()
            / dense.truncation_discarded().max(1e-12);
        assert!(
            rel_disc_diff < 0.05,
            "{label}: truncation_discarded sym={:.4e} vs dense={:.4e} (rel diff {rel_disc_diff:.3})",
            sym.truncation_discarded(),
            dense.truncation_discarded()
        );

        let fid_diff = (sym.fidelity_lower_bound() - dense.fidelity_lower_bound()).abs();
        assert!(
            fid_diff < 0.05,
            "{label}: fidelity_lower_bound sym={:.6} vs dense={:.6}",
            sym.fidelity_lower_bound(),
            dense.fidelity_lower_bound()
        );

        let obs = vec![
            vec![PauliTerm::z(7)],
            vec![PauliTerm::z(8)],
            vec![PauliTerm::z(7), PauliTerm::z(8)],
        ];
        let sym_e = sym.pauli_expectations(&obs).unwrap();
        let dense_e = dense.pauli_expectations(&obs).unwrap();
        for (i, (a, b)) in sym_e.iter().zip(&dense_e).enumerate() {
            assert!(
                (a - b).abs() < 1e-2,
                "{label}: truncated obs[{i}] sym={a:.6} vs dense={b:.6}"
            );
        }
    }
}

#[test]
fn symmetric_prefixes_stay_exact_at_the_dense_path_bond() {
    let n = 9;
    let mut capped = 0;
    for seed in 0..160u64 {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut c = Circuit::new(n, 0);
        let hop = seed % 2 == 0;
        for q in 0..n {
            if !hop {
                c.add_gate(Gate::Rx(rng.random_range(0.2..2.8)), &[q]);
            } else if rng.random() {
                c.add_gate(Gate::X, &[q]);
            }
        }
        for _ in 0..8 {
            let q = rng.random_range(0..n - 1);
            let gate = match rng.random_range(0..5) {
                0 => Gate::Swap,
                _ if hop => Gate::Fused2q(Box::new(xy_hop_gate(0.4, 1.3))),
                1 => Gate::Fused2q(Box::new(kitaev_gate(0.4, 0.9, -0.6, 0.5))),
                _ => Gate::Rzz(rng.random_range(0.2..2.5)),
            };
            c.add_gate(gate, &[q, q + 1]);
        }
        let mut probe = MpsBackend::new(1, 1);
        probe.init(n, 0).unwrap();
        while !probe.dense_path_fits_cap(&c.instructions) {
            probe.max_bond_dim *= 2;
        }
        let cap = probe.max_bond_dim;
        capped += usize::from(cap < 1 << (n / 2));

        let mut mps = MpsBackend::new(1, cap);
        mps.init(n, 0).unwrap();
        mps.apply_instructions(&c.instructions).unwrap();
        let mut sv = StatevectorBackend::new(1);
        sv.init(n, 0).unwrap();
        sv.apply_instructions(&c.instructions).unwrap();
        let err = state_l2_diff(
            &sv.export_statevector().unwrap(),
            &mps.export_statevector().unwrap(),
        );
        assert!(err < 1e-10, "seed {seed} cap {cap}: L2 diff {err:.3e}");
        assert_eq!(mps.exactness(), crate::metadata::Exactness::Exact);
    }
    assert!(capped > 100, "{capped} circuits below full rank");
}

#[test]
fn symmetric_prefix_fallback_leaves_no_trace_of_the_abandoned_run() {
    let mut fell_back = 0;
    for seed in 0..200u64 {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let n = 8;
        let mut c = Circuit::new(n, 0);
        for q in 0..n {
            c.add_gate(Gate::Rx(rng.random_range(0.2..2.8)), &[q]);
        }
        for _ in 0..7 {
            let q = rng.random_range(0..n - 1);
            c.add_gate(Gate::Rzz(rng.random_range(0.2..2.5)), &[q, q + 1]);
        }
        let mut dense = MpsBackend::new(1, 64);
        dense.init(n, 0).unwrap();
        while dense.max_bond_dim > 1 {
            dense.max_bond_dim /= 2;
            if !dense.dense_path_fits_cap(&c.instructions) {
                dense.max_bond_dim *= 2;
                break;
            }
        }
        let cap = dense.max_bond_dim;
        dense.fresh_zero = false;
        dense.apply_instructions(&c.instructions).unwrap();

        for floor in [None, Some(1.0)] {
            let mut mps = MpsBackend::new(1, cap);
            mps.min_fidelity_estimate = floor;
            mps.init(n, 0).unwrap();
            let kept = mps.try_apply_u1_prefix(&c.instructions).unwrap().is_some();
            if kept {
                continue;
            }
            fell_back += 1;
            assert_eq!(mps.truncation_discarded, 0.0, "seed {seed}");
            assert_eq!(mps.truncation_angle, 0.0, "seed {seed}");
            assert_eq!(mps.bond_high_water, 1, "seed {seed}");
            mps.apply_instructions(&c.instructions).unwrap();
            assert_eq!(mps.bond_high_water, dense.bond_high_water, "seed {seed}");
        }
    }
    assert!(fell_back > 20, "{fell_back} fallbacks");
}

#[test]
fn dense_path_bound_rejects_routed_gates() {
    let mut mps = MpsBackend::new(1, 64);
    mps.init(4, 0).unwrap();
    let mut c = Circuit::new(4, 0);
    c.add_gate(Gate::Rzz(0.4), &[0, 1]);
    assert!(mps.dense_path_fits_cap(&c.instructions));
    c.add_gate(Gate::Rzz(0.4), &[0, 2]);
    assert!(!mps.dense_path_fits_cap(&c.instructions));
}
