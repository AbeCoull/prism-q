//! Unit tests for native tensor-network overlap, subset probabilities, and
//! Braket amplitude contraction (both small circuits vs statevector and wide
//! >35-qubit circuits past the dense export cap).

use num_complex::Complex64;

use crate::backend::Backend;
use crate::backend::statevector::StatevectorBackend;
use crate::backend::tensornetwork::TensorNetworkBackend;
use crate::circuit::Circuit;
use crate::circuit::braket::{ResultSpec, Targets};
use crate::error::PrismError;
use crate::gates::Gate;
use crate::sim::ResultValue;
use crate::{BackendKind, CircuitBuilder, Limits, simulate};

const SEED: u64 = 42;
const EPS: f64 = 1e-10;

fn run_sv(circuit: &Circuit) -> StatevectorBackend {
    let mut sv = StatevectorBackend::new(SEED);
    sv.init(circuit.num_qubits, circuit.num_classical_bits)
        .unwrap();
    sv.apply_instructions(&circuit.instructions).unwrap();
    sv
}

fn run_tn(circuit: &Circuit) -> TensorNetworkBackend {
    let mut tn = TensorNetworkBackend::new(SEED);
    tn.init(circuit.num_qubits, circuit.num_classical_bits)
        .unwrap();
    tn.apply_instructions(&circuit.instructions).unwrap();
    tn
}

fn asymmetric_circuit(n: usize) -> Circuit {
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::Ry(0.35 + 0.19 * q as f64), &[q]);
        c.add_gate(Gate::Rz(0.21 + 0.13 * q as f64), &[q]);
    }
    for q in 0..n.saturating_sub(1) {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    for q in 0..n {
        c.add_gate(Gate::Rx(0.17 + 0.11 * q as f64), &[q]);
    }
    c
}

#[test]
fn native_overlap_sq_matches_statevector_and_handles_edge_cases() {
    // 0-qubit edge case.
    let c0 = Circuit::new(0, 0);
    assert!((run_tn(&c0).overlap_sq(&run_tn(&c0)).unwrap() - 1.0).abs() < EPS);

    // Identical, orthogonal, and general complex states on 6 qubits.
    let c1 = asymmetric_circuit(6);
    let mut c2 = asymmetric_circuit(6);
    c2.add_gate(Gate::Ry(0.83), &[2]);
    c2.add_gate(Gate::T, &[4]);

    let c_orth = Circuit::new(6, 0);
    let mut c_orth2 = Circuit::new(6, 0);
    c_orth2.add_gate(Gate::X, &[3]);

    let tn1 = run_tn(&c1);
    let tn2 = run_tn(&c2);
    let sv1 = run_sv(&c1);
    let sv2 = run_sv(&c2);

    assert!((tn1.overlap_sq(&tn1).unwrap() - 1.0).abs() < EPS);
    assert!(run_tn(&c_orth).overlap_sq(&run_tn(&c_orth2)).unwrap().abs() < EPS);

    let want = sv1.overlap_sq(&sv2).unwrap();
    let got = tn1.overlap_sq(&tn2).unwrap();
    assert!(
        (got - want).abs() < EPS,
        "general overlap: tn={got} vs sv={want}"
    );

    // Mixed backend fallback (TN vs SV and SV vs TN).
    assert!((tn1.overlap_sq(&sv2).unwrap() - want).abs() < EPS);
    assert!((sv1.overlap_sq(&tn2).unwrap() - want).abs() < EPS);

    // Width mismatch returns InvalidParameter.
    let c_wide = asymmetric_circuit(5);
    assert!(matches!(
        tn1.overlap_sq(&run_tn(&c_wide)),
        Err(PrismError::InvalidParameter { .. })
    ));

    // Non-unitary Kraus operator leaves unnormalized tensors; overlap_sq must normalize.
    let mut tn_nu = run_tn(&c1);
    let mut sv_nu = run_sv(&c1);
    let non_unitary = [
        [Complex64::new(0.6, 0.0), Complex64::new(0.0, 0.0)],
        [Complex64::new(0.0, 0.0), Complex64::new(0.3, 0.1)],
    ];
    tn_nu.apply_1q_matrix(1, &non_unitary).unwrap();
    sv_nu.apply_1q_matrix(1, &non_unitary).unwrap();
    let want_nu = sv_nu.overlap_sq(&sv2).unwrap();
    let got_nu = tn_nu.overlap_sq(&tn2).unwrap();
    assert!(
        (got_nu - want_nu).abs() < EPS,
        "non-unitary overlap: tn={got_nu} vs sv={want_nu}"
    );
}

#[test]
fn native_overlap_sq_works_past_dense_cap() {
    let n = 40;
    let c1 = crate::circuits::cz_chain_circuit(n, 2, SEED);
    let mut c_orth = c1.clone();
    c_orth.add_gate(Gate::X, &[20]);
    let mut c_rot = c1.clone();
    let theta = 0.7;
    c_rot.add_gate(Gate::Ry(theta), &[20]);

    let self_ov = simulate(&c1)
        .backend(BackendKind::TensorNetwork)
        .seed(SEED)
        .overlap(simulate(&c1).backend(BackendKind::TensorNetwork).seed(SEED))
        .unwrap();
    assert!(
        (self_ov.fidelity - 1.0).abs() < EPS,
        "40q self overlap {}",
        self_ov.fidelity
    );

    // Product of 40q states with a single flipped qubit at site 20 is orthogonal.
    let mut prod_a = Circuit::new(n, 0);
    let mut prod_b = Circuit::new(n, 0);
    for q in 0..n {
        prod_a.add_gate(Gate::H, &[q]);
        prod_b.add_gate(Gate::H, &[q]);
    }
    prod_b.add_gate(Gate::Z, &[20]);
    let orth_ov = simulate(&prod_a)
        .backend(BackendKind::TensorNetwork)
        .seed(SEED)
        .overlap(
            simulate(&prod_b)
                .backend(BackendKind::TensorNetwork)
                .seed(SEED),
        )
        .unwrap();
    assert!(
        orth_ov.fidelity.abs() < EPS,
        "40q orthogonal overlap {}",
        orth_ov.fidelity
    );

    // Shallow entangled 40q overlap: |<psi|Ry(theta)_20|psi>|^2 stays in [0, 1] and
    // matches <psi|cos(theta/2) I - i sin(theta/2) Y_20|psi>|^2.
    let rot_ov = simulate(&c1)
        .backend(BackendKind::TensorNetwork)
        .seed(SEED)
        .overlap(
            simulate(&c_rot)
                .backend(BackendKind::TensorNetwork)
                .seed(SEED),
        )
        .unwrap();
    let y20 = simulate(&c1)
        .backend(BackendKind::TensorNetwork)
        .seed(SEED)
        .expectation_values(&[vec![crate::PauliTerm::y(20)]])
        .unwrap()[0];
    let c = (0.5 * theta).cos();
    let s = (0.5 * theta).sin();
    let expected = c * c + s * s * y20 * y20;
    assert!(
        (rot_ov.fidelity - expected).abs() < EPS,
        "40q rotated overlap {} vs {expected}",
        rot_ov.fidelity
    );
}

#[test]
fn probabilities_of_tn_matches_statevector_all_orders() {
    let circuit = asymmetric_circuit(6);
    for qubits in [
        vec![0],
        vec![5],
        vec![0, 1],
        vec![1, 0],
        vec![3, 1],
        vec![4, 0, 2],
        vec![5, 4, 3, 2, 1, 0],
    ] {
        let want = simulate(&circuit)
            .backend(BackendKind::Statevector)
            .seed(SEED)
            .probabilities_of(&qubits)
            .unwrap();
        let got = simulate(&circuit)
            .backend(BackendKind::TensorNetwork)
            .seed(SEED)
            .probabilities_of(&qubits)
            .unwrap();
        assert_eq!(got.len(), want.len());
        for (idx, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() < EPS,
                "qubits={qubits:?} idx={idx}: tn={g} vs sv={w}"
            );
        }
    }

    // Mid-circuit measurement preserves exact match with Statevector.
    let mut mc = Circuit::new(4, 1);
    mc.add_gate(Gate::H, &[0]);
    mc.add_gate(Gate::Cx, &[0, 1]);
    mc.add_gate(Gate::Ry(0.6), &[2]);
    mc.add_gate(Gate::Cx, &[2, 3]);
    mc.add_measure(0, 0);
    mc.add_gate(Gate::Ry(0.4), &[1]);
    let want = simulate(&mc)
        .backend(BackendKind::Statevector)
        .seed(SEED)
        .probabilities_of(&[3, 1])
        .unwrap();
    let got = simulate(&mc)
        .backend(BackendKind::TensorNetwork)
        .seed(SEED)
        .probabilities_of(&[3, 1])
        .unwrap();
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() < EPS, "mid-measure: tn={g} vs sv={w}");
    }

    // require_exact rejects TensorNetworkBounded.
    assert!(matches!(
        simulate(&circuit)
            .backend(BackendKind::TensorNetworkBounded { tolerance: 1e-3 })
            .require_exact()
            .seed(SEED)
            .probabilities_of(&[3, 1]),
        Err(PrismError::IncompatibleBackend { .. })
    ));
}

#[test]
fn probabilities_of_tn_works_past_dense_cap() {
    let n = 40;
    let mut b = CircuitBuilder::new(n);
    // Entangled Bell-like pair on (0, 1) with Ry(0.6), flipped q[39], and a shallow
    // entangling chain across qubits 2..38 so the register cannot fit in dense 2^40.
    let theta = 0.6_f64;
    b.ry(theta, 0).cx(0, 1).x(39);
    for q in 2..38 {
        b.h(q);
    }
    for q in 2..37 {
        b.cz(q, q + 1);
    }
    let circuit = b.build();

    // Subset [39, 0, 1]: bit 0 = q[39] (=1), bit 1 = q[0], bit 2 = q[1] (=q[0]).
    // Nonzero entries: (q39=1, q0=0, q1=0) -> idx 0b001 = 1 with cos^2(theta/2),
    //                  (q39=1, q0=1, q1=1) -> idx 0b111 = 7 with sin^2(theta/2).
    let probs = simulate(&circuit)
        .backend(BackendKind::TensorNetwork)
        .seed(SEED)
        .probabilities_of(&[39, 0, 1])
        .unwrap();
    let p0 = (0.5 * theta).cos().powi(2);
    let p1 = (0.5 * theta).sin().powi(2);
    let expected = [0.0, p0, 0.0, 0.0, 0.0, 0.0, 0.0, p1];
    for (idx, (g, w)) in probs.iter().zip(&expected).enumerate() {
        assert!((g - w).abs() < EPS, "40q idx={idx}: got {g} vs {w}");
    }

    // Connected 40q chain: diagonal of reduced_density_matrix matches probabilities_of.
    let chain = crate::circuits::cz_chain_circuit(n, 2, SEED);
    let sub = [38, 1];
    let probs = simulate(&chain)
        .backend(BackendKind::TensorNetwork)
        .seed(SEED)
        .probabilities_of(&sub)
        .unwrap();
    let rdm = simulate(&chain)
        .backend(BackendKind::TensorNetwork)
        .seed(SEED)
        .reduced_density_matrix(&sub)
        .unwrap();
    let side = 1usize << sub.len();
    for (i, &prob) in probs.iter().enumerate() {
        let diag = rdm.data[i * side + i].re;
        assert!(
            (prob - diag).abs() < EPS,
            "40q chain idx={i}: probs={prob} vs rdm diag={diag}"
        );
    }
}

#[test]
fn braket_amplitude_tn_matches_statevector_and_preserves_bit_order() {
    let mut b = CircuitBuilder::new(4);
    b.h(0)
        .ry(0.7, 1)
        .rx(1.1, 2)
        .t(0)
        .s(2)
        .cx(0, 1)
        .cx(1, 3)
        .rz(0.9, 3);
    let circuit = b.build();

    let states: Vec<String> = [
        "1000", "0100", "0010", "0001", "1011", "0110", "0000", "1111",
    ]
    .into_iter()
    .map(String::from)
    .collect();
    let specs = vec![
        ResultSpec::Amplitude(states.clone()),
        ResultSpec::Probability(Targets::These(vec![3, 1])),
        ResultSpec::DensityMatrix(Targets::These(vec![2, 0])),
    ];

    let sv_res = simulate(&circuit)
        .backend(BackendKind::Statevector)
        .seed(SEED)
        .braket_results(&specs)
        .unwrap();
    let tn_res = simulate(&circuit)
        .backend(BackendKind::TensorNetwork)
        .seed(SEED)
        .braket_results(&specs)
        .unwrap();

    let ResultValue::Amplitude(sv_amps) = &sv_res[0] else {
        panic!("expected Amplitude");
    };
    let ResultValue::Amplitude(tn_amps) = &tn_res[0] else {
        panic!("expected Amplitude");
    };
    assert_eq!(sv_amps.len(), tn_amps.len());
    for ((sl, sa), (tl, ta)) in sv_amps.iter().zip(tn_amps) {
        assert_eq!(sl, tl);
        assert!((sa - ta).norm() < EPS, "bitstring {sl}: tn={ta} vs sv={sa}");
    }

    let ResultValue::Probability(sv_p) = &sv_res[1] else {
        panic!("expected Probability");
    };
    let ResultValue::Probability(tn_p) = &tn_res[1] else {
        panic!("expected Probability");
    };
    for (g, w) in tn_p.iter().zip(sv_p) {
        assert!((g - w).abs() < EPS, "braket prob: tn={g} vs sv={w}");
    }

    let ResultValue::DensityMatrix(sv_dm) = &sv_res[2] else {
        panic!("expected DensityMatrix");
    };
    let ResultValue::DensityMatrix(tn_dm) = &tn_res[2] else {
        panic!("expected DensityMatrix");
    };
    for (row_g, row_w) in tn_dm.iter().zip(sv_dm) {
        for (g, w) in row_g.iter().zip(row_w) {
            assert!((g - w).norm() < EPS, "braket dm: tn={g} vs sv={w}");
        }
    }

    // Invalid bitstrings and require_exact rejection.
    assert!(matches!(
        simulate(&circuit)
            .backend(BackendKind::TensorNetwork)
            .seed(SEED)
            .braket_results(&[ResultSpec::Amplitude(vec!["101".into()])]),
        Err(PrismError::InvalidParameter { .. })
    ));
    assert!(matches!(
        simulate(&circuit)
            .backend(BackendKind::TensorNetwork)
            .seed(SEED)
            .braket_results(&[ResultSpec::Amplitude(vec!["1020".into()])]),
        Err(PrismError::InvalidParameter { .. })
    ));
    assert!(matches!(
        simulate(&circuit)
            .backend(BackendKind::TensorNetworkBounded { tolerance: 1e-3 })
            .require_exact()
            .seed(SEED)
            .braket_results(&[ResultSpec::Amplitude(vec!["0000".into()])]),
        Err(PrismError::IncompatibleBackend { .. })
    ));
}

#[test]
fn braket_amplitude_tn_works_past_dense_cap() {
    let n = 40;
    let theta = 0.8_f64;
    let mut b = CircuitBuilder::new(n);
    // q[0] = |1>, q[1] = Ry(theta)|0>, (q[2], q[3]) = (|00> + e^{i pi/4}|11>)/sqrt(2),
    // q[4..39] = shallow CZ chain of |0> (remains |0..0> with known amplitude 1 on all-0),
    // q[39] = S H |0> = (|0> + i|1>)/sqrt(2).
    b.x(0).ry(theta, 1).h(2).t(2).cx(2, 3).h(39).s(39);
    for q in 4..38 {
        b.cz(q, q + 1);
    }
    let circuit = b.build();

    let make_bits = |q0: char, q1: char, q2: char, q3: char, q39: char| -> String {
        let mut s = vec!['0'; n];
        s[0] = q0;
        s[1] = q1;
        s[2] = q2;
        s[3] = q3;
        s[39] = q39;
        s.into_iter().collect()
    };

    let s_a = make_bits('1', '0', '0', '0', '1');
    let s_b = make_bits('1', '1', '1', '1', '1');
    let s_zero = make_bits('0', '0', '0', '0', '0');

    // Also pin a tight dense export cap (12 qubits) to guarantee no dense 2^40 export occurs.
    let limits = Limits::new().max_statevector_qubits(12);
    let specs = vec![
        ResultSpec::Amplitude(vec![s_a.clone(), s_b.clone(), s_zero.clone()]),
        ResultSpec::Probability(Targets::These(vec![0, 39])),
    ];
    let res = simulate(&circuit)
        .backend(BackendKind::TensorNetwork)
        .limits(limits)
        .seed(SEED)
        .braket_results(&specs)
        .unwrap();

    let inv_2 = 0.5_f64; // (1/sqrt(2)) * (1/sqrt(2))
    let t_phase = Complex64::from_polar(1.0, std::f64::consts::FRAC_PI_4);
    let i_unit = Complex64::new(0.0, 1.0);
    let exp_a = Complex64::new((0.5 * theta).cos() * inv_2, 0.0) * i_unit;
    let exp_b = Complex64::new((0.5 * theta).sin() * inv_2, 0.0) * t_phase * i_unit;
    let exp_zero = Complex64::new(0.0, 0.0);

    let ResultValue::Amplitude(amps) = &res[0] else {
        panic!("expected Amplitude");
    };
    assert_eq!(amps[0].0, s_a);
    assert_eq!(amps[1].0, s_b);
    assert_eq!(amps[2].0, s_zero);
    assert!(
        (amps[0].1 - exp_a).norm() < EPS,
        "40q amp A: got {} vs {exp_a}",
        amps[0].1
    );
    assert!(
        (amps[1].1 - exp_b).norm() < EPS,
        "40q amp B: got {} vs {exp_b}",
        amps[1].1
    );
    assert!(
        (amps[2].1 - exp_zero).norm() < EPS,
        "40q amp zero: got {} vs {exp_zero}",
        amps[2].1
    );

    // Braket Probability([0, 39]) has q[0] as MSB and q[39] as LSB:
    // q[0]=1, q[39]=0 -> idx 2 (0.5); q[0]=1, q[39]=1 -> idx 3 (0.5).
    let ResultValue::Probability(probs) = &res[1] else {
        panic!("expected Probability");
    };
    let exp_probs = [0.0, 0.0, 0.5, 0.5];
    for (g, w) in probs.iter().zip(&exp_probs) {
        assert!((g - w).abs() < EPS, "40q braket prob: got {g} vs {w}");
    }
}
