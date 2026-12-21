use num_complex::Complex64;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::backend::Backend;
use crate::backend::statevector::StatevectorBackend;
use crate::circuit::Circuit;
use crate::circuit::parameter::{ParamLink, Parameters};
use crate::circuits;
use crate::engines::adjoint_gradient::{expectation_gradient_within, run_expectation_gradient};
use crate::gates::Gate;
use crate::limits::{Limits, ResolvedLimits};
use crate::metadata::ResolvedBackend;
use crate::observable::PauliObservable;
use crate::pauli::{PauliAxis, PauliTerm};
use crate::sim::{BackendKind, PlannedExactness, Query, simulate};

use super::SubspaceEngine;
use super::adjoint::run_subspace_adjoint_unconstrained;
use super::detect::{SubspaceKind, detect_subspace_plan, detect_subspace_plan_unconstrained};

const TEST_SEED: u64 = 42;

fn dense_state(circuit: &Circuit) -> Vec<Complex64> {
    let mut sv = StatevectorBackend::new(TEST_SEED);
    sv.init(circuit.num_qubits, 0).unwrap();
    sv.apply_instructions(&circuit.instructions).unwrap();
    sv.state_vector().to_vec()
}

fn add_xy_hop(circuit: &mut Circuit, a: usize, b: usize, theta: f64) {
    circuit.add_pauli_rotation(theta, &[PauliTerm::x(a), PauliTerm::x(b)]);
    circuit.add_pauli_rotation(theta, &[PauliTerm::y(a), PauliTerm::y(b)]);
}

fn add_uccsd_double_excitation(
    circuit: &mut Circuit,
    p: usize,
    q: usize,
    r: usize,
    s: usize,
    theta: f64,
) {
    // Standard 8-term spin-conserving double excitation exp(theta/2 * (a+_p a_q a+_r a_s - h.c.)).
    let a = theta / 4.0;
    let terms: [(f64, [PauliTerm; 4]); 8] = [
        (
            a,
            [
                PauliTerm::x(p),
                PauliTerm::x(q),
                PauliTerm::x(r),
                PauliTerm::y(s),
            ],
        ),
        (
            -a,
            [
                PauliTerm::x(p),
                PauliTerm::x(q),
                PauliTerm::y(r),
                PauliTerm::x(s),
            ],
        ),
        (
            a,
            [
                PauliTerm::y(p),
                PauliTerm::y(q),
                PauliTerm::x(r),
                PauliTerm::y(s),
            ],
        ),
        (
            -a,
            [
                PauliTerm::y(p),
                PauliTerm::y(q),
                PauliTerm::y(r),
                PauliTerm::x(s),
            ],
        ),
        (
            a,
            [
                PauliTerm::x(p),
                PauliTerm::y(q),
                PauliTerm::x(r),
                PauliTerm::x(s),
            ],
        ),
        (
            -a,
            [
                PauliTerm::y(p),
                PauliTerm::x(q),
                PauliTerm::x(r),
                PauliTerm::x(s),
            ],
        ),
        (
            a,
            [
                PauliTerm::x(p),
                PauliTerm::y(q),
                PauliTerm::y(r),
                PauliTerm::y(s),
            ],
        ),
        (
            -a,
            [
                PauliTerm::y(p),
                PauliTerm::x(q),
                PauliTerm::y(r),
                PauliTerm::y(s),
            ],
        ),
    ];
    for (angle, ops) in terms {
        circuit.add_pauli_rotation(angle, &ops);
    }
}

fn build_hubbard_circuit(
    rows: usize,
    cols: usize,
    n_up: usize,
    n_dn: usize,
    depth: usize,
    with_uccsd_doubles: bool,
    seed: u64,
) -> (Circuit, PauliObservable) {
    let sites = rows * cols;
    let n = 2 * sites;
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut circuit = Circuit::new(n, 0);

    for i in 0..n_up {
        circuit.add_gate(Gate::X, &[i]);
    }
    for i in 0..n_dn {
        circuit.add_gate(Gate::X, &[sites + i]);
    }

    let mut edges = Vec::new();
    for r in 0..rows {
        for c in 0..cols {
            let s = r * cols + c;
            if c + 1 < cols {
                edges.push((s, s + 1));
            }
            if r + 1 < rows {
                edges.push((s, s + cols));
            }
        }
    }

    for _ in 0..depth {
        for &(a, b) in &edges {
            let t_up = rng.random_range(-0.4..0.4);
            add_xy_hop(&mut circuit, a, b, t_up);
            let t_dn = rng.random_range(-0.4..0.4);
            add_xy_hop(&mut circuit, sites + a, sites + b, t_dn);
        }
        for s in 0..sites {
            let u = rng.random_range(-0.5..0.5);
            circuit.add_gate(Gate::Rzz(u), &[s, sites + s]);
            let mu = rng.random_range(-0.3..0.3);
            circuit.add_gate(Gate::Rz(mu), &[s]);
        }
        if with_uccsd_doubles && sites >= 4 {
            let theta = rng.random_range(-0.35..0.35);
            add_uccsd_double_excitation(&mut circuit, 0, 2, sites, sites + 2, theta);
        }
    }

    let mut ham = PauliObservable::new();
    for &(a, b) in &edges {
        ham.add_term(-0.5, vec![PauliTerm::x(a), PauliTerm::x(b)])
            .unwrap();
        ham.add_term(-0.5, vec![PauliTerm::y(a), PauliTerm::y(b)])
            .unwrap();
        ham.add_term(-0.5, vec![PauliTerm::x(sites + a), PauliTerm::x(sites + b)])
            .unwrap();
        ham.add_term(-0.5, vec![PauliTerm::y(sites + a), PauliTerm::y(sites + b)])
            .unwrap();
    }
    for s in 0..sites {
        ham.add_term(0.75, vec![PauliTerm::z(s), PauliTerm::z(sites + s)])
            .unwrap();
        ham.add_term(-0.25, vec![PauliTerm::z(s)]).unwrap();
    }

    (circuit, ham)
}

fn build_xy_qaoa_circuit(
    n: usize,
    k: usize,
    depth: usize,
    cross_half: bool,
    seed: u64,
) -> (Circuit, PauliObservable) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut circuit = Circuit::new(n, 0);
    for i in 0..k {
        circuit.add_gate(Gate::X, &[(i * n) / k]);
    }
    let mut edges: Vec<(usize, usize)> = (0..n).map(|q| (q, (q + 1) % n)).collect();
    if cross_half {
        for q in 0..n / 2 {
            edges.push((q, q + n / 2));
        }
    }
    for _ in 0..depth {
        for &(a, b) in &edges {
            let g = rng.random_range(-0.4..0.4);
            circuit.add_gate(Gate::Rzz(g), &[a, b]);
        }
        for &(a, b) in &edges {
            let beta = rng.random_range(-0.35..0.35);
            add_xy_hop(&mut circuit, a, b, beta);
        }
        for q in 0..n {
            let phi = rng.random_range(-0.3..0.3);
            circuit.add_gate(Gate::P(phi), &[q]);
        }
    }

    let mut ham = PauliObservable::new();
    for &(a, b) in &edges {
        ham.add_term(0.5, vec![PauliTerm::z(a), PauliTerm::z(b)])
            .unwrap();
        ham.add_term(-0.25, vec![PauliTerm::x(a), PauliTerm::x(b)])
            .unwrap();
        ham.add_term(-0.25, vec![PauliTerm::y(a), PauliTerm::y(b)])
            .unwrap();
    }
    (circuit, ham)
}

fn dense_expectation(state: &[Complex64], obs: &[PauliTerm]) -> f64 {
    let (xm, zm, ny) =
        crate::observable::pauli_masks(obs, state.len().trailing_zeros() as usize).unwrap();
    crate::backend::pauli_eval::pauli_expectation_from_masks(state, xm, zm, ny, 1.0)
}

#[test]
fn hubbard_16q_3up3dn_uccsd_exact_parity() {
    let (circuit, ham) = build_hubbard_circuit(2, 4, 3, 3, 2, true, TEST_SEED);
    let limits = ResolvedLimits::process_default();
    let plan = detect_subspace_plan(&circuit, &limits, false).expect("16q Hubbard detected");
    assert_eq!(plan.kind, SubspaceKind::Bipartite2Sector);
    assert_eq!(plan.dim_sub, 56 * 56);

    let engine = SubspaceEngine::simulate(&plan).unwrap();
    let sub_dense = engine.to_dense_state();
    let ref_dense = dense_state(&circuit);
    let max_amp_err = sub_dense
        .iter()
        .zip(&ref_dense)
        .map(|(a, b)| (a - b).norm())
        .fold(0.0f64, f64::max);
    assert!(max_amp_err < 1e-14, "max amp err = {max_amp_err:e}");

    let z_obs: Vec<Vec<PauliTerm>> = (0..16).map(|q| vec![PauliTerm::z(q)]).collect();
    let sub_z = engine.expect_paulis(&z_obs).unwrap();
    let max_z_err = sub_z
        .iter()
        .zip(&z_obs)
        .map(|(&v, o)| (v - dense_expectation(&ref_dense, o)).abs())
        .fold(0.0f64, f64::max);
    assert!(max_z_err < 1e-14, "max <Z> err = {max_z_err:e}");

    let sub_h = engine.expect_weighted_observable(&ham).unwrap();
    let ref_h: f64 = ham
        .terms()
        .iter()
        .map(|(c, t)| c * dense_expectation(&ref_dense, t))
        .sum();
    assert!((sub_h - ref_h).abs() < 1e-14, "sub_h={sub_h} ref_h={ref_h}");

    let params = Parameters::all_rotations(&circuit);
    let sub_grad = run_subspace_adjoint_unconstrained(&circuit, ham.terms(), &params)
        .unwrap()
        .expect("subspace adjoint ran");
    // Reference via dense StatevectorBackend by disabling subspace via a non-U(1) bypass or
    // directly using dense adjoint on an equivalent circuit? Compare against shift or dense SV:
    // Use finite-diff check or force dense by adding a dummy 0-angle? Even better, compare
    // directly with dense expectation_gradient_within on the same circuit when below cap?
    // Since run_expectation_gradient routes to subspace, verify against parameter-shift on
    // Statevector for a subset of slots and against dense Statevector for full state.
    assert!((sub_grad.value - ref_h).abs() < 1e-14);
    let values = params.values(&circuit).unwrap();
    for slot in [0, 1, 5, params.num_slots() / 2, params.num_slots() - 1] {
        let mut plus = values.clone();
        let mut minus = values.clone();
        plus[slot] += std::f64::consts::FRAC_PI_2;
        minus[slot] -= std::f64::consts::FRAC_PI_2;
        let s_p = dense_state(&params.bind(&circuit, &plus).unwrap());
        let s_m = dense_state(&params.bind(&circuit, &minus).unwrap());
        let e_p: f64 = ham
            .terms()
            .iter()
            .map(|(c, t)| c * dense_expectation(&s_p, t))
            .sum();
        let e_m: f64 = ham
            .terms()
            .iter()
            .map(|(c, t)| c * dense_expectation(&s_m, t))
            .sum();
        let shift = 0.5 * (e_p - e_m);
        let err = (sub_grad.gradient[slot] - shift).abs();
        assert!(
            err < 1e-13,
            "slot {slot}: got {}, want {shift}",
            sub_grad.gradient[slot]
        );
    }
}

#[test]
fn xy_qaoa_16q_k4_and_k8_exact_parity() {
    for k in [4usize, 8] {
        let (circuit, ham) = build_xy_qaoa_circuit(16, k, 2, true, TEST_SEED + k as u64);
        let limits = ResolvedLimits::process_default();
        if k == 4 {
            assert!(detect_subspace_plan(&circuit, &limits, false).is_some());
        } else {
            // 16q half-filling (k=8, 5.09x compression) is intentionally blocked by the routing gate.
            assert!(detect_subspace_plan(&circuit, &limits, false).is_none());
        }
        let plan = detect_subspace_plan_unconstrained(&circuit, false)
            .expect("16q XY-QAOA detected unconstrained");
        assert_eq!(plan.kind, SubspaceKind::SingleHalfSplit);

        let engine = SubspaceEngine::simulate(&plan).unwrap();
        let sub_dense = engine.to_dense_state();
        let ref_dense = dense_state(&circuit);
        let max_amp_err = sub_dense
            .iter()
            .zip(&ref_dense)
            .map(|(a, b)| (a - b).norm())
            .fold(0.0f64, f64::max);
        assert!(max_amp_err < 1e-14, "k={k} amp err={max_amp_err:e}");

        let sub_h = engine.expect_weighted_observable(&ham).unwrap();
        let ref_h: f64 = ham
            .terms()
            .iter()
            .map(|(c, t)| c * dense_expectation(&ref_dense, t))
            .sum();
        assert!((sub_h - ref_h).abs() < 1e-14, "k={k} <H> err");

        let params = Parameters::all_rotations(&circuit);
        let sub_grad = run_subspace_adjoint_unconstrained(&circuit, ham.terms(), &params)
            .unwrap()
            .expect("half-split adjoint ran");
        assert!((sub_grad.value - ref_h).abs() < 1e-14);
        let values = params.values(&circuit).unwrap();
        for slot in [0, 3, params.num_slots() / 2, params.num_slots() - 1] {
            let mut plus = values.clone();
            let mut minus = values.clone();
            plus[slot] += std::f64::consts::FRAC_PI_2;
            minus[slot] -= std::f64::consts::FRAC_PI_2;
            let s_p = dense_state(&params.bind(&circuit, &plus).unwrap());
            let s_m = dense_state(&params.bind(&circuit, &minus).unwrap());
            let e_p: f64 = ham
                .terms()
                .iter()
                .map(|(c, t)| c * dense_expectation(&s_p, t))
                .sum();
            let e_m: f64 = ham
                .terms()
                .iter()
                .map(|(c, t)| c * dense_expectation(&s_m, t))
                .sum();
            let shift = 0.5 * (e_p - e_m);
            let err = (sub_grad.gradient[slot] - shift).abs();
            assert!(err < 1e-13, "k={k} slot {slot}: err={err:e}");
        }
    }
}

#[test]
fn multi_sector_one_hot_12q_exact_parity() {
    // 4 blocks of 3 qubits each, one-hot (k=1 per block): dim_sub = 3^4 = 81.
    let mut circuit = Circuit::new(12, 0);
    for b in 0..4 {
        circuit.add_gate(Gate::X, &[3 * b]);
    }
    for layer in 0..2 {
        for b in 0..4 {
            let base = 3 * b;
            let t1 = 0.23 + 0.09 * (b + layer) as f64;
            let t2 = -0.17 + 0.05 * (b + layer) as f64;
            add_xy_hop(&mut circuit, base, base + 1, t1);
            add_xy_hop(&mut circuit, base + 1, base + 2, t2);
        }
        for b in 0..3 {
            circuit.add_gate(Gate::Cz, &[3 * b + 1, 3 * (b + 1) + 1]);
            circuit.add_gate(Gate::Rzz(0.31), &[3 * b + 2, 3 * (b + 1)]);
        }
    }

    let plan = detect_subspace_plan_unconstrained(&circuit, false).expect("multi-sector detected");
    assert_eq!(plan.kind, SubspaceKind::MultiSector);
    assert_eq!(plan.sectors.len(), 4);
    assert_eq!(plan.dim_sub, 81);

    let engine = SubspaceEngine::simulate(&plan).unwrap();
    let sub_dense = engine.to_dense_state();
    let ref_dense = dense_state(&circuit);
    let max_amp_err = sub_dense
        .iter()
        .zip(&ref_dense)
        .map(|(a, b)| (a - b).norm())
        .fold(0.0f64, f64::max);
    assert!(max_amp_err < 1e-14, "multi-sector amp err={max_amp_err:e}");

    let sub_m = engine.marginals();
    for (q, &(_, p1_sub)) in sub_m.iter().enumerate().take(12) {
        let p1_ref: f64 = ref_dense
            .iter()
            .enumerate()
            .filter(|&(i, _)| (i >> q) & 1 == 1)
            .map(|(_, a)| a.norm_sqr())
            .sum();
        assert!((p1_sub - p1_ref).abs() < 1e-14);
    }

    let mut ham = PauliObservable::new();
    ham.add_term(0.6, vec![PauliTerm::x(0), PauliTerm::x(1)])
        .unwrap();
    ham.add_term(0.6, vec![PauliTerm::y(0), PauliTerm::y(1)])
        .unwrap();
    ham.add_term(-0.4, vec![PauliTerm::z(2), PauliTerm::z(5)])
        .unwrap();
    let params = Parameters::all_rotations(&circuit);
    let sub_grad = run_subspace_adjoint_unconstrained(&circuit, ham.terms(), &params)
        .unwrap()
        .expect("multi-sector adjoint ran");
    let ref_grad = run_expectation_gradient(&circuit, &ham, &params, TEST_SEED).unwrap();
    assert!((sub_grad.value - ref_grad.value).abs() < 1e-14);
    for (i, (g, r)) in sub_grad.gradient.iter().zip(&ref_grad.gradient).enumerate() {
        assert!((g - r).abs() < 1e-13, "slot {i}: got {g}, ref {r}");
    }
}

#[test]
fn shared_affine_parameter_slots_and_non_u1_hamiltonian_soundness() {
    let (circuit, ham) = build_hubbard_circuit(2, 2, 2, 2, 2, false, TEST_SEED + 7);
    let all = Parameters::all_rotations(&circuit);
    // Tie pairs of gates into shared slots with affine scales and offsets.
    let mut links = Vec::new();
    let num_slots = 4;
    for (idx, link) in all.links().iter().enumerate() {
        links.push(ParamLink {
            instruction: link.instruction,
            slot: idx % num_slots,
            scale: if idx % 3 == 0 { -1.5 } else { 0.75 },
            offset: 0.1 * (idx % 2) as f64,
        });
    }
    let tied = Parameters::from_links(links, num_slots);

    let sub_grad = run_subspace_adjoint_unconstrained(&circuit, ham.terms(), &tied)
        .unwrap()
        .expect("tied U(1) gradient runs in subspace");
    // Compare against dense adjoint (n=8 < MIN_SUBSPACE_QUBITS, so run_expectation_gradient uses dense SV).
    let ref_grad = run_expectation_gradient(&circuit, &ham, &tied, TEST_SEED).unwrap();
    assert!((sub_grad.value - ref_grad.value).abs() < 1e-14);
    for (s, (g, r)) in sub_grad.gradient.iter().zip(&ref_grad.gradient).enumerate() {
        assert!((g - r).abs() < 1e-13, "slot {s}: got {g}, ref {r}");
    }

    // Non-U(1) Hamiltonian (unpaired X0 X1) with split XX/YY slots must safely decline to dense.
    let mut non_u1_ham = PauliObservable::new();
    non_u1_ham
        .add_term(1.0, vec![PauliTerm::x(0), PauliTerm::x(1)])
        .unwrap();
    let declined = run_subspace_adjoint_unconstrained(&circuit, non_u1_ham.terms(), &all).unwrap();
    assert!(
        declined.is_none(),
        "split XX/YY slots under non-U(1) Hamiltonian must decline to dense"
    );
}

#[test]
fn interleaved_jw_strings_and_fused2q_parity() {
    // Interleaved ordering: even qubits spin-up, odd qubits spin-down, with JW Z-string.
    let mut circuit = Circuit::new(8, 0);
    circuit.add_gate(Gate::X, &[0]);
    circuit.add_gate(Gate::X, &[1]);
    // Hop between up qubits 0 and 2 with JW Z on intervening dn qubit 1.
    circuit.add_pauli_rotation(0.37, &[PauliTerm::x(0), PauliTerm::z(1), PauliTerm::x(2)]);
    circuit.add_pauli_rotation(0.37, &[PauliTerm::y(0), PauliTerm::z(1), PauliTerm::y(2)]);
    // Real Givens XY - YX on dn qubits 1 and 3 with JW Z on up qubit 2.
    circuit.add_pauli_rotation(0.29, &[PauliTerm::x(1), PauliTerm::z(2), PauliTerm::y(3)]);
    circuit.add_pauli_rotation(-0.29, &[PauliTerm::y(1), PauliTerm::z(2), PauliTerm::x(3)]);
    // Particle-conserving Fused2q (fSim) on up qubits 2 and 4.
    let th = 0.41_f64;
    let phi = 0.53_f64;
    let z = Complex64::new(0.0, 0.0);
    let one = Complex64::new(1.0, 0.0);
    let fsim = [
        [one, z, z, z],
        [
            z,
            Complex64::new(th.cos(), 0.0),
            Complex64::new(0.0, -th.sin()),
            z,
        ],
        [
            z,
            Complex64::new(0.0, -th.sin()),
            Complex64::new(th.cos(), 0.0),
            z,
        ],
        [z, z, z, Complex64::from_polar(1.0, -phi)],
    ];
    circuit.add_gate(Gate::Fused2q(Box::new(fsim)), &[2, 4]);
    circuit.add_gate(Gate::Swap, &[3, 5]);
    circuit.add_gate(Gate::Rzz(0.22), &[4, 5]);

    let plan =
        detect_subspace_plan_unconstrained(&circuit, false).expect("interleaved JW detected");
    assert_eq!(plan.kind, SubspaceKind::Bipartite2Sector);

    let engine = SubspaceEngine::simulate(&plan).unwrap();
    let sub_dense = engine.to_dense_state();
    let ref_dense = dense_state(&circuit);
    let max_err = sub_dense
        .iter()
        .zip(&ref_dense)
        .map(|(a, b)| (a - b).norm())
        .fold(0.0f64, f64::max);
    assert!(max_err < 1e-14, "interleaved JW amp err={max_err:e}");
}

#[test]
fn non_u1_circuits_abort_cleanly() {
    let limits = ResolvedLimits::process_default();
    let qv = circuits::quantum_volume_circuit(16, 4, TEST_SEED);
    assert!(detect_subspace_plan(&qv, &limits, false).is_none());

    let hea = circuits::hardware_efficient_ansatz(16, 3, TEST_SEED);
    assert!(detect_subspace_plan(&hea, &limits, false).is_none());

    // Worst-case late-abort: valid U(1) circuit with a single trailing H gate.
    let (mut late, _) = build_hubbard_circuit(2, 4, 2, 2, 3, false, TEST_SEED);
    assert!(detect_subspace_plan(&late, &limits, false).is_some());
    late.add_gate(Gate::H, &[0]);
    assert!(detect_subspace_plan(&late, &limits, false).is_none());
}

#[test]
fn routing_gate_blocks_20q_half_filling_and_accepts_24q_targets() {
    let limits = ResolvedLimits::resolve(Some(&Limits::new().max_statevector_qubits(28)));

    // 20q (k=10) half-filling single-U(1): compression 5.68x < 10x and n < 24 -> REJECTED.
    let (c20_k10, _) = build_xy_qaoa_circuit(20, 10, 1, true, TEST_SEED);
    assert!(
        detect_subspace_plan(&c20_k10, &limits, false).is_none(),
        "20q k=10 half-filling single-U(1) must be rejected by routing gate"
    );

    // 24q (k=12) half-filling single-U(1): compression 6.20x >= 5x and n >= 24 -> ACCEPTED.
    let (c24_k12, _) = build_xy_qaoa_circuit(24, 12, 1, true, TEST_SEED);
    let plan24_k12 = detect_subspace_plan(&c24_k12, &limits, false)
        .expect("24q k=12 single-U(1) must be accepted");
    assert_eq!(plan24_k12.kind, SubspaceKind::SingleHalfSplit);
    assert!(plan24_k12.compression > 6.0);

    // 24q (4up, 4dn) Hubbard: compression 68.47x >= 8x -> ACCEPTED.
    let (c24_hub, _) = build_hubbard_circuit(3, 4, 4, 4, 1, false, TEST_SEED);
    let plan24_hub = detect_subspace_plan(&c24_hub, &limits, false)
        .expect("24q (4up, 4dn) Hubbard must be accepted");
    assert_eq!(plan24_hub.kind, SubspaceKind::Bipartite2Sector);
    assert_eq!(plan24_hub.dim_sub, 495 * 495);
    assert!(plan24_hub.compression > 68.0);
}

#[test]
fn auto_terminals_and_plan_agree_with_statevector() {
    let (circuit, ham) = build_hubbard_circuit(2, 4, 2, 2, 2, false, TEST_SEED);
    let obs = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::z(0), PauliTerm::z(8)],
        vec![PauliTerm::x(0), PauliTerm::x(1)],
        vec![PauliTerm::y(8), PauliTerm::y(9)],
    ];

    let exp_plan = simulate(&circuit).plan(Query::Expectation(&obs)).unwrap();
    assert_eq!(exp_plan.backend, ResolvedBackend::Statevector);
    assert_eq!(exp_plan.exactness, PlannedExactness::Exact);
    assert!(exp_plan.would_fail.is_none());

    let auto_exp = simulate(&circuit)
        .require_exact()
        .seed(TEST_SEED)
        .expectation_values_reported(&obs)
        .unwrap();
    let sv_exp = simulate(&circuit)
        .backend(BackendKind::Statevector)
        .seed(TEST_SEED)
        .expectation_values(&obs)
        .unwrap();
    assert_eq!(auto_exp.metadata.backend, ResolvedBackend::Statevector);
    for (a, b) in auto_exp.values.iter().zip(&sv_exp) {
        assert!((a - b).abs() < 1e-13, "exp mismatch: {a} vs {b}");
    }

    let obs_plan = simulate(&circuit).plan(Query::Observable(&ham)).unwrap();
    assert_eq!(obs_plan.backend, ResolvedBackend::Statevector);
    assert_eq!(obs_plan.exactness, PlannedExactness::Exact);
    let auto_h = simulate(&circuit)
        .require_exact()
        .seed(TEST_SEED)
        .observable_expectation(&ham)
        .unwrap();
    let sv_h = simulate(&circuit)
        .backend(BackendKind::Statevector)
        .seed(TEST_SEED)
        .observable_expectation(&ham)
        .unwrap();
    assert!((auto_h.mean - sv_h.mean).abs() < 1e-13);

    let marg_plan = simulate(&circuit).plan(Query::Marginals).unwrap();
    assert_eq!(marg_plan.backend, ResolvedBackend::Statevector);
    assert_eq!(marg_plan.exactness, PlannedExactness::Exact);
    let auto_m = simulate(&circuit)
        .require_exact()
        .seed(TEST_SEED)
        .marginals()
        .unwrap();
    let sv_m = simulate(&circuit)
        .backend(BackendKind::Statevector)
        .seed(TEST_SEED)
        .marginals()
        .unwrap();
    for (a, b) in auto_m.marginals.iter().zip(&sv_m.marginals) {
        assert!((a.0 - b.0).abs() < 1e-13 && (a.1 - b.1).abs() < 1e-13);
    }

    // Terminal sample_counts: measure 4 qubits and check empirical marginals match exact.
    let mut measured = circuit.clone();
    measured.num_classical_bits = 4;
    for (cbit, q) in [0usize, 1, 8, 9].into_iter().enumerate() {
        measured.add_measure(q, cbit);
    }
    let shot_plan = simulate(&measured).plan(Query::Counts(4000)).unwrap();
    assert_eq!(shot_plan.backend, ResolvedBackend::Statevector);
    assert_eq!(shot_plan.exactness, PlannedExactness::Exact);
    let counts = simulate(&measured)
        .require_exact()
        .seed(TEST_SEED)
        .sample_counts(4000)
        .unwrap();
    assert_eq!(counts.metadata.backend, ResolvedBackend::Statevector);
    let mut p1_emp = [0.0f64; 4];
    for (key, &n) in &counts.counts {
        let word = key[0];
        for (bit, slot) in p1_emp.iter_mut().enumerate() {
            if (word >> bit) & 1 == 1 {
                *slot += n as f64 / 4000.0;
            }
        }
    }
    for (bit, q) in [0usize, 1, 8, 9].into_iter().enumerate() {
        let exact = sv_m.marginals[q].1;
        assert!(
            (p1_emp[bit] - exact).abs() < 0.05,
            "cbit {bit} emp={} exact={exact}",
            p1_emp[bit]
        );
    }
}

#[test]
fn above_cap_30q_xy_qaoa_and_32q_hubbard_run_exact() {
    let cap_limits = Limits::new().max_statevector_qubits(28);
    let resolved = ResolvedLimits::resolve(Some(&cap_limits));

    // 30q (k=4) XY-QAOA: dim_sub = C(30, 4) = 27,405 << 2^28, above dense cap 28.
    let (c30, h30) = build_xy_qaoa_circuit(30, 4, 2, true, TEST_SEED);
    let p30 = simulate(&c30)
        .limits(cap_limits)
        .plan(Query::Observable(&h30))
        .unwrap();
    assert_eq!(p30.backend, ResolvedBackend::Statevector);
    assert_eq!(p30.exactness, PlannedExactness::Exact);
    assert!(p30.would_fail.is_none());

    let res30 = simulate(&c30)
        .limits(cap_limits)
        .require_exact()
        .seed(TEST_SEED)
        .observable_expectation(&h30)
        .unwrap();
    assert_eq!(res30.metadata.backend, ResolvedBackend::Statevector);
    assert!(res30.mean.is_finite());

    let m30 = simulate(&c30)
        .limits(cap_limits)
        .require_exact()
        .seed(TEST_SEED)
        .marginals()
        .unwrap();
    let total_particles: f64 = m30.marginals.iter().map(|&(_, p1)| p1).sum();
    assert!((total_particles - 4.0).abs() < 1e-12);

    let params30 = Parameters::all_rotations(&c30);
    let g30 = expectation_gradient_within(
        &c30,
        h30.terms(),
        &params30,
        TEST_SEED,
        &resolved,
        None,
        None,
    )
    .unwrap();
    assert!((g30.value - res30.mean).abs() < 1e-12);
    assert_eq!(g30.gradient.len(), params30.num_slots());
    assert!(g30.gradient.iter().all(|v| v.is_finite()));

    // 32q (4up, 4dn) 4x4 Hubbard: dim_sub = C(16, 4)^2 = 3,312,400 << 2^28, above dense cap 28.
    let (c32, h32) = build_hubbard_circuit(4, 4, 4, 4, 1, false, TEST_SEED);
    let p32 = simulate(&c32)
        .limits(cap_limits)
        .plan(Query::Observable(&h32))
        .unwrap();
    assert_eq!(p32.backend, ResolvedBackend::Statevector);
    assert_eq!(p32.exactness, PlannedExactness::Exact);
    assert!(p32.would_fail.is_none());

    let res32 = simulate(&c32)
        .limits(cap_limits)
        .require_exact()
        .seed(TEST_SEED)
        .observable_expectation(&h32)
        .unwrap();
    assert_eq!(res32.metadata.backend, ResolvedBackend::Statevector);
    assert!(res32.mean.is_finite());

    let params32 = Parameters::all_rotations(&c32);
    let gp32 = simulate(&c32)
        .limits(cap_limits)
        .plan(Query::Gradient {
            hamiltonian: &h32,
            parameters: &params32,
        })
        .unwrap();
    assert_eq!(gp32.backend, ResolvedBackend::Statevector);
    assert!(gp32.would_fail.is_none());

    let g32 = expectation_gradient_within(
        &c32,
        h32.terms(),
        &params32,
        TEST_SEED,
        &resolved,
        None,
        None,
    )
    .unwrap();
    assert!((g32.value - res32.mean).abs() < 1e-12);
    assert!(g32.gradient.iter().all(|v| v.is_finite()));
}

#[test]
fn subspace_sample_basis_states_skips_zero_probability_boundaries() {
    // 1. SingleHalfSplit (n=4, k=1): only interior basis state |0010> (bit 1 = 1) has amplitude 1;
    //    both flat index 0 and flat index len - 1 have zero amplitude.
    let mut c_half = Circuit::new(4, 0);
    c_half.add_gate(Gate::X, &[1]);
    add_xy_hop(&mut c_half, 0, 1, 0.0);
    add_xy_hop(&mut c_half, 1, 2, 0.0);
    add_xy_hop(&mut c_half, 2, 3, 0.0);

    let plan_half = detect_subspace_plan_unconstrained(&c_half, false).unwrap();
    assert_eq!(plan_half.kind, SubspaceKind::SingleHalfSplit);
    assert_eq!(plan_half.dim_sub, 4);
    let eng_half = SubspaceEngine::simulate(&plan_half).unwrap();
    let expected_half = 1usize << 1;

    let mut boundary_draws = vec![
        (0.0, 0),
        (0.0, 1),
        (0.5, 2),
        (1.0 - f64::EPSILON, 3),
        (1.0, 4),
    ];
    let samples = eng_half.sample_basis_states_with_draws(&mut boundary_draws);
    for shot in 0..5 {
        assert_eq!(
            samples.words()[shot] as usize,
            expected_half,
            "SingleHalfSplit emitted impossible state at shot {shot}"
        );
    }
    let rand_samples = eng_half.sample_basis_states(1024, TEST_SEED);
    for shot in 0..1024 {
        assert_eq!(rand_samples.words()[shot] as usize, expected_half);
    }

    // 2. Bipartite2Sector (n=6, two sectors {0,1,2} and {3,4,5} with k=1 each): only interior
    //    state |010_010> (bits 1 and 4 set) has amplitude 1; index 0 and index 8 are zero.
    let mut c_bip = Circuit::new(6, 0);
    c_bip.add_gate(Gate::X, &[1]);
    c_bip.add_gate(Gate::X, &[4]);
    add_xy_hop(&mut c_bip, 0, 1, 0.0);
    add_xy_hop(&mut c_bip, 1, 2, 0.0);
    add_xy_hop(&mut c_bip, 3, 4, 0.0);
    add_xy_hop(&mut c_bip, 4, 5, 0.0);

    let plan_bip = detect_subspace_plan_unconstrained(&c_bip, false).unwrap();
    assert_eq!(plan_bip.kind, SubspaceKind::Bipartite2Sector);
    assert_eq!(plan_bip.dim_sub, 9);
    let eng_bip = SubspaceEngine::simulate(&plan_bip).unwrap();
    let expected_bip = (1usize << 1) | (1usize << 4);

    let mut boundary_draws_bip = vec![
        (0.0, 0),
        (0.0, 1),
        (0.5, 2),
        (1.0 - f64::EPSILON, 3),
        (1.0, 4),
    ];
    let samples_bip = eng_bip.sample_basis_states_with_draws(&mut boundary_draws_bip);
    for shot in 0..5 {
        assert_eq!(
            samples_bip.words()[shot] as usize,
            expected_bip,
            "Bipartite2Sector emitted impossible state at shot {shot}"
        );
    }
    let rand_samples_bip = eng_bip.sample_basis_states(1024, TEST_SEED);
    for shot in 0..1024 {
        assert_eq!(rand_samples_bip.words()[shot] as usize, expected_bip);
    }
}

#[test]
fn subspace_detect_rejects_nan_and_inf_pauli_rotations_and_unitaries() {
    use crate::circuit::{Instruction, SmallVec};
    use crate::gates::PauliRotData;

    let push_raw_pr = |c: &mut Circuit, theta: f64, axes: &[PauliAxis], targets: &[usize]| {
        c.instructions.push(Instruction::Gate {
            gate: Gate::PauliRot(Box::new(PauliRotData {
                theta,
                axes: axes.to_vec(),
            })),
            targets: SmallVec::from_slice(targets),
        });
    };

    // 1. PauliRot(XX, NaN) paired with PauliRot(YY, 0.5) must be rejected.
    let mut c_w2_nan = Circuit::new(4, 0);
    c_w2_nan.add_gate(Gate::X, &[0]);
    push_raw_pr(
        &mut c_w2_nan,
        f64::NAN,
        &[PauliAxis::X, PauliAxis::X],
        &[0, 1],
    );
    c_w2_nan.add_pauli_rotation(0.5, &[PauliTerm::y(0), PauliTerm::y(1)]);
    assert!(
        detect_subspace_plan_unconstrained(&c_w2_nan, false).is_none(),
        "PauliRot(XX, NaN) + PauliRot(YY, 0.5) must be rejected"
    );

    // 2. Infinite rotation angles must be rejected.
    let mut c_w2_inf = Circuit::new(4, 0);
    c_w2_inf.add_gate(Gate::X, &[0]);
    push_raw_pr(
        &mut c_w2_inf,
        f64::INFINITY,
        &[PauliAxis::X, PauliAxis::X],
        &[0, 1],
    );
    push_raw_pr(
        &mut c_w2_inf,
        f64::INFINITY,
        &[PauliAxis::Y, PauliAxis::Y],
        &[0, 1],
    );
    assert!(detect_subspace_plan_unconstrained(&c_w2_inf, false).is_none());

    // 3. Weight-4 group with a NaN angle must be rejected.
    let mut c_w4_nan = Circuit::new(4, 0);
    c_w4_nan.add_gate(Gate::X, &[0]);
    c_w4_nan.add_gate(Gate::X, &[2]);
    add_uccsd_double_excitation(&mut c_w4_nan, 0, 1, 2, 3, 0.25);
    if let Some(Instruction::Gate {
        gate: Gate::PauliRot(data),
        ..
    }) = c_w4_nan.instructions.last_mut()
    {
        data.set_theta(f64::NAN);
    }
    assert!(detect_subspace_plan_unconstrained(&c_w4_nan, false).is_none());

    // 4. 4-qubit dense matrix containing NaN must be rejected by try_unitary4_as_mix4q.
    let mut mat = vec![Complex64::new(0.0, 0.0); 256];
    for i in 0..16 {
        mat[i * 16 + i] = Complex64::new(1.0, 0.0);
    }
    mat[0] = Complex64::new(f64::NAN, 0.0);
    assert!(super::detect::try_unitary4_as_mix4q(&[0, 1, 2, 3], &mat).is_none());
    mat[0] = Complex64::new(1.0, 0.0);
    mat[1] = Complex64::new(f64::NAN, 0.0);
    assert!(super::detect::try_unitary4_as_mix4q(&[0, 1, 2, 3], &mat).is_none());
}

fn paired_u1_parameters(circuit: &Circuit) -> (Parameters, Vec<f64>) {
    use crate::circuit::Instruction;

    let mut links = Vec::new();
    let mut base_values = Vec::new();
    let mut i = 0usize;
    while i < circuit.instructions.len() {
        let Instruction::Gate { gate, .. } = &circuit.instructions[i] else {
            i += 1;
            continue;
        };
        let Some(theta) = gate.angle() else {
            i += 1;
            continue;
        };
        let slot = base_values.len();
        base_values.push(theta);
        links.push(ParamLink {
            instruction: i,
            slot,
            scale: 1.0,
            offset: 0.0,
        });
        // Pair adjacent XX + YY hops into one shared U(1)-conserving parameter slot.
        if matches!(gate, Gate::PauliRot(_))
            && i + 1 < circuit.instructions.len()
            && let Instruction::Gate {
                gate: next_gate @ Gate::PauliRot(_),
                ..
            } = &circuit.instructions[i + 1]
            && next_gate.angle().is_some_and(|t| (t - theta).abs() < 1e-12)
        {
            links.push(ParamLink {
                instruction: i + 1,
                slot,
                scale: 1.0,
                offset: 0.0,
            });
            i += 2;
            continue;
        }
        i += 1;
    }
    (
        Parameters::from_links(links, base_values.len()),
        base_values,
    )
}

#[test]
fn prepared_adjoint_subspace_cached_evaluate_matches_one_shot_and_zero_angles() {
    use crate::PreparedCircuit;

    // 1. Bipartite 2-sector 16q Hubbard (2 up, 2 dn): compression = 65536 / 784 > 83x.
    let (hub_circ, hub_ham) = build_hubbard_circuit(2, 4, 2, 2, 2, false, TEST_SEED + 31);
    let (hub_params, hub_v0) = paired_u1_parameters(&hub_circ);
    let hub_v1: Vec<f64> = hub_v0
        .iter()
        .enumerate()
        .map(|(k, &v)| v * 0.7 - 0.13 + 0.02 * (k as f64))
        .collect();
    let hub_zeros = vec![0.0; hub_v0.len()];

    let mut hub_prepared = PreparedCircuit::new(hub_circ.clone(), hub_params.clone())
        .unwrap()
        .prepare_adjoint(&hub_ham)
        .unwrap();

    for (label, vals) in [("v0", &hub_v0), ("v1", &hub_v1), ("zeros", &hub_zeros)] {
        let got = hub_prepared.evaluate(vals).unwrap();
        let bound = hub_params.bind(&hub_circ, vals).unwrap();
        let expected = run_expectation_gradient(&bound, &hub_ham, &hub_params, TEST_SEED).unwrap();
        assert!(
            (got.value - expected.value).abs() < 1e-12,
            "hubbard {label} value mismatch: got={} ref={}",
            got.value,
            expected.value
        );
        for (s, (&g, &r)) in got.gradient.iter().zip(&expected.gradient).enumerate() {
            assert!(
                (g - r).abs() < 1e-11,
                "hubbard {label} grad[{s}] mismatch: got={g} ref={r}"
            );
        }
    }

    // Exercise evaluate_many (including parallel worker cloning when parallel is enabled).
    let batch_vals = [hub_v0.clone(), hub_v1.clone(), hub_zeros.clone()];
    let batch_got = hub_prepared.evaluate_many(&batch_vals).unwrap();
    for (vals, got) in batch_vals.iter().zip(&batch_got) {
        let bound = hub_params.bind(&hub_circ, vals).unwrap();
        let expected = run_expectation_gradient(&bound, &hub_ham, &hub_params, TEST_SEED).unwrap();
        assert!((got.value - expected.value).abs() < 1e-12);
        for (&g, &r) in got.gradient.iter().zip(&expected.gradient) {
            assert!((g - r).abs() < 1e-11);
        }
    }

    // 2. Single-sector half-split 18q XY-QAOA (k = 2): compression = 262144 / 153 > 1700x.
    let mut xy_circ = Circuit::new(18, 0);
    xy_circ.add_gate(Gate::X, &[0]);
    xy_circ.add_gate(Gate::X, &[9]);
    let mut rng = ChaCha8Rng::seed_from_u64(TEST_SEED + 41);
    for _ in 0..2 {
        for q in 0..18 {
            let g = rng.random_range(-0.4..0.4);
            xy_circ.add_gate(Gate::Rzz(g), &[q, (q + 1) % 18]);
        }
        for q in 0..18 {
            let b = rng.random_range(-0.35..0.35);
            add_xy_hop(&mut xy_circ, q, (q + 1) % 18, b);
        }
    }
    let mut xy_ham = PauliObservable::new();
    for q in 0..18 {
        let nxt = (q + 1) % 18;
        xy_ham
            .add_term(0.5, vec![PauliTerm::z(q), PauliTerm::z(nxt)])
            .unwrap();
        xy_ham
            .add_term(-0.25, vec![PauliTerm::x(q), PauliTerm::x(nxt)])
            .unwrap();
        xy_ham
            .add_term(-0.25, vec![PauliTerm::y(q), PauliTerm::y(nxt)])
            .unwrap();
    }
    let (xy_params, xy_v0) = paired_u1_parameters(&xy_circ);
    let xy_v1: Vec<f64> = xy_v0.iter().map(|&v| -0.6 * v + 0.19).collect();
    let mut xy_prepared = PreparedCircuit::new(xy_circ.clone(), xy_params.clone())
        .unwrap()
        .prepare_adjoint(&xy_ham)
        .unwrap();

    for (label, vals) in [("v0", &xy_v0), ("v1", &xy_v1)] {
        let got = xy_prepared.evaluate(vals).unwrap();
        let bound = xy_params.bind(&xy_circ, vals).unwrap();
        let expected = run_expectation_gradient(&bound, &xy_ham, &xy_params, TEST_SEED).unwrap();
        assert!(
            (got.value - expected.value).abs() < 1e-12,
            "xy_qaoa {label} value mismatch: got={} ref={}",
            got.value,
            expected.value
        );
        for (s, (&g, &r)) in got.gradient.iter().zip(&expected.gradient).enumerate() {
            assert!(
                (g - r).abs() < 1e-11,
                "xy_qaoa {label} grad[{s}] mismatch: got={g} ref={r}"
            );
        }
    }
}
