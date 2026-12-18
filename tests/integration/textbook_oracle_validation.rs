//! Independent textbook-oracle validation across backends, fusion, noise, and gradients.

use num_complex::Complex64;
use prism_q::backend::Backend;
use prism_q::backend::density_matrix::DensityMatrixBackend;
use prism_q::backend::statevector::StatevectorBackend;
use prism_q::circuit::{Circuit, Instruction};
use prism_q::gates::Gate;
use prism_q::sim::{BackendKind, simulate};
use prism_q::{
    CircuitBuilder, GateFilter, NoiseBuilder, NoiseChannel, Parameters, PauliObservable, PauliTerm,
};

use crate::common::textbook_oracle::{
    TextbookDensityMatrix, exact_binomial_pvalue, holm_bonferroni_all_pass, probability_metrics,
    statevector_metrics, textbook_pauli_expectation, textbook_probabilities, textbook_statevector,
};

fn build_universal_edge_circuit() -> Circuit {
    let mut b = CircuitBuilder::new(5);
    b.h(0)
        .rx(1e-7, 1)
        .ry(std::f64::consts::PI - 1e-6, 2)
        .rz(12.3456789, 3)
        .sx(4)
        .cx(4, 1) // reversed non-contiguous targets
        .cz(3, 0)
        .rzz(-0.73, 0, 4)
        .t(1)
        .tdg(2)
        .s(3)
        .sdg(4)
        .swap(1, 3)
        .ccx(0, 4, 2)
        .sxdg(2)
        .p(0.314159, 0);
    b.build()
}

fn build_clifford_circuit() -> Circuit {
    let mut b = CircuitBuilder::new(5);
    b.h(0)
        .s(1)
        .sdg(2)
        .sx(3)
        .sxdg(4)
        .cx(0, 3)
        .cz(4, 1)
        .swap(2, 0)
        .h(3)
        .cx(3, 4)
        .x(1)
        .y(2)
        .z(4);
    b.build()
}

fn build_product_circuit() -> Circuit {
    let mut b = CircuitBuilder::new(5);
    b.rx(0.4, 0)
        .ry(1.1, 1)
        .rz(-0.7, 2)
        .h(3)
        .t(3)
        .sx(4)
        .p(0.9, 4);
    b.build()
}

fn build_qft_and_inverse_circuit() -> Circuit {
    let mut c = prism_q::circuits::qft_circuit(4);
    let inv = c.inverse().unwrap();
    for inst in inv.instructions {
        c.instructions.push(inst);
    }
    c
}

#[test]
fn universal_backends_match_independent_textbook_oracle() {
    let circuit = build_universal_edge_circuit();
    let ref_sv = textbook_statevector(&circuit);
    let ref_probs = textbook_probabilities(&circuit);

    let backends = [
        BackendKind::Auto,
        BackendKind::Statevector,
        BackendKind::Sparse,
        BackendKind::Factored,
        BackendKind::Mps { max_bond_dim: 32 },
        BackendKind::Mpo { max_bond_dim: 32 },
        BackendKind::Camps { max_bond_dim: 32 },
        BackendKind::TensorNetwork,
        BackendKind::DensityMatrix,
    ];

    for kind in backends {
        let outcome = simulate(&circuit)
            .backend(kind.clone())
            .seed(42)
            .run()
            .unwrap();
        let probs = outcome
            .probabilities
            .as_ref()
            .expect("dense probabilities")
            .to_vec();
        let (tvd, max_p) = probability_metrics(&probs, &ref_probs);
        assert!(
            tvd < 1e-10 && max_p < 1e-10,
            "{kind:?} diverged from textbook oracle: tvd={tvd:.3e}, max_p={max_p:.3e}"
        );
    }

    // Statevector export fidelity + phase-aligned amplitude check
    for kind in [
        BackendKind::Statevector,
        BackendKind::Sparse,
        BackendKind::Factored,
        BackendKind::Mps { max_bond_dim: 32 },
    ] {
        let sv = simulate(&circuit)
            .backend(kind.clone())
            .seed(42)
            .state_vector()
            .unwrap();
        let (fid, max_amp, l2) = statevector_metrics(&sv, &ref_sv);
        assert!(
            (1.0 - fid).abs() < 1e-12 && max_amp < 1e-10 && l2 < 1e-10,
            "{kind:?} statevector diverged: 1-F={:.3e}, max_amp={max_amp:.3e}, l2={l2:.3e}",
            1.0 - fid
        );
    }

    // Unfused vs fused statevector both agree with textbook oracle
    let mut unfused = StatevectorBackend::new(42);
    unfused.init(circuit.num_qubits, 0).unwrap();
    unfused.apply_instructions(&circuit.instructions).unwrap();
    let unfused_sv = unfused.export_statevector().unwrap();
    let (fid_u, max_u, _) = statevector_metrics(&unfused_sv, &ref_sv);
    assert!((1.0 - fid_u).abs() < 1e-12 && max_u < 1e-11);

    let mut fused = StatevectorBackend::new(42);
    prism_q::sim::run_on(&mut fused, &circuit).unwrap();
    let fused_sv = fused.export_statevector().unwrap();
    let (fid_f, max_f, _) = statevector_metrics(&fused_sv, &ref_sv);
    assert!((1.0 - fid_f).abs() < 1e-12 && max_f < 1e-11);
}

#[test]
fn stabilizer_product_and_qft_match_textbook_oracle() {
    let cliff = build_clifford_circuit();
    let ref_cliff = textbook_probabilities(&cliff);
    for kind in [
        BackendKind::Stabilizer,
        BackendKind::FactoredStabilizer,
        BackendKind::Auto,
    ] {
        let out = simulate(&cliff)
            .backend(kind.clone())
            .seed(42)
            .run()
            .unwrap();
        let probs = out.probabilities.as_ref().unwrap().to_vec();
        let (tvd, max_p) = probability_metrics(&probs, &ref_cliff);
        assert!(
            tvd < 1e-11 && max_p < 1e-11,
            "{kind:?} clifford diverged: tvd={tvd:.3e}"
        );
    }

    let prod = build_product_circuit();
    let ref_prod = textbook_probabilities(&prod);
    let out = simulate(&prod)
        .backend(BackendKind::ProductState)
        .seed(42)
        .run()
        .unwrap();
    let probs = out.probabilities.as_ref().unwrap().to_vec();
    let (tvd, _) = probability_metrics(&probs, &ref_prod);
    assert!(tvd < 1e-11, "ProductState diverged: tvd={tvd:.3e}");

    // QFT followed by QFT^-1 restores |0000>
    let qft_roundtrip = build_qft_and_inverse_circuit();
    let ref_qft = textbook_probabilities(&qft_roundtrip);
    assert!((ref_qft[0] - 1.0).abs() < 1e-12);
    let out_qft = simulate(&qft_roundtrip).seed(42).run().unwrap();
    let probs_qft = out_qft.probabilities.as_ref().unwrap().to_vec();
    let (tvd, _) = probability_metrics(&probs_qft, &ref_qft);
    assert!(tvd < 1e-11, "QFT * QFT^-1 diverged: tvd={tvd:.3e}");

    // All 8 QftBlock flag combinations on a non-trivial 3-qubit state
    for inverse in [false, true] {
        for swaps in [false, true] {
            for big_endian in [false, true] {
                let mut c = Circuit::new(3, 0);
                c.add_gate(Gate::Ry(0.7), &[0]);
                c.add_gate(Gate::Rx(1.1), &[1]);
                c.add_gate(Gate::Cx, &[0, 2]);
                c.add_gate(
                    Gate::QftBlock {
                        start: 0,
                        num: 3,
                        inverse,
                        swaps,
                        big_endian,
                    },
                    &[0, 1, 2],
                );
                let ref_sv = textbook_statevector(&c);
                let act_sv = simulate(&c).seed(42).state_vector().unwrap();
                let (fid, max_amp, _) = statevector_metrics(&act_sv, &ref_sv);
                assert!(
                    (1.0 - fid).abs() < 1e-12 && max_amp < 1e-11,
                    "QftBlock(inv={inverse}, swaps={swaps}, be={big_endian}) diverged: max_amp={max_amp:.3e}"
                );
            }
        }
    }

    // 10-qubit fusion check crossing MIN_QUBITS_FOR_FUSION
    let wide = prism_q::circuits::hardware_efficient_ansatz(10, 2, 42);
    let ref_wide = textbook_statevector(&wide);
    let mut fused_wide = StatevectorBackend::new(42);
    prism_q::sim::run_on(&mut fused_wide, &wide).unwrap();
    let (fid_w, max_w, _) =
        statevector_metrics(&fused_wide.export_statevector().unwrap(), &ref_wide);
    assert!(
        (1.0 - fid_w).abs() < 1e-12 && max_w < 1e-10,
        "10q fused statevector diverged from textbook oracle: max_amp={max_w:.3e}"
    );
}

#[test]
fn pauli_expectations_and_noise_channels_match_textbook_oracle() {
    let circuit = build_universal_edge_circuit();
    let ref_sv = textbook_statevector(&circuit);
    let obs = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::x(1), PauliTerm::y(3)],
        vec![PauliTerm::z(0), PauliTerm::x(2), PauliTerm::z(4)],
    ];
    let res = simulate(&circuit)
        .seed(42)
        .expectation_values(&obs)
        .unwrap();
    for (i, term) in obs.iter().enumerate() {
        let expected = textbook_pauli_expectation(&ref_sv, term);
        assert!(
            (res[i] - expected).abs() < 1e-11,
            "observable {i}: got {}, textbook {expected}",
            res[i]
        );
    }

    // Noisy 3-qubit circuit: exact textbook density matrix vs PRISM-Q DensityMatrixBackend
    let mut noisy_b = CircuitBuilder::new(3);
    noisy_b.h(0).cx(0, 1).ry(0.7, 2).cx(1, 2);
    let noisy_c = noisy_b.build();

    let p_dep: f64 = 0.08;
    let gamma: f64 = 0.15;
    let noise = NoiseBuilder::new()
        .after_gates(
            GateFilter::all().arity(1),
            NoiseChannel::AmplitudeDamping { gamma },
        )
        .after_gates_joint(
            GateFilter::all().arity(2),
            NoiseChannel::TwoQubitDepolarizing { p: p_dep },
        )
        .build(&noisy_c)
        .unwrap();
    let dm_out = simulate(&noisy_c)
        .backend(BackendKind::DensityMatrix)
        .noise(&noise)
        .seed(42)
        .run()
        .unwrap();
    let dm_probs = dm_out.probabilities.as_ref().unwrap().to_vec();

    // Evolve independent textbook density matrix with explicit Kraus operators
    let mut tdm = TextbookDensityMatrix::new(3);
    let k_ad0 = vec![
        Complex64::new(1.0, 0.0),
        Complex64::new(0.0, 0.0),
        Complex64::new(0.0, 0.0),
        Complex64::new((1.0 - gamma).sqrt(), 0.0),
    ];
    let k_ad1 = vec![
        Complex64::new(0.0, 0.0),
        Complex64::new(gamma.sqrt(), 0.0),
        Complex64::new(0.0, 0.0),
        Complex64::new(0.0, 0.0),
    ];
    let dep2_kraus: Vec<Vec<Complex64>> = crate::common::depolarizing_2q_kraus(p_dep)
        .into_iter()
        .map(|m| m.iter().flat_map(|row| row.iter().copied()).collect())
        .collect();

    tdm.apply_gate(&Gate::H, &[0]);
    tdm.apply_kraus(&[0], &[k_ad0.clone(), k_ad1.clone()]);
    tdm.apply_gate(&Gate::Cx, &[0, 1]);
    tdm.apply_kraus(&[0, 1], &dep2_kraus);
    tdm.apply_gate(&Gate::Ry(0.7), &[2]);
    tdm.apply_kraus(&[2], &[k_ad0, k_ad1]);
    tdm.apply_gate(&Gate::Cx, &[1, 2]);
    tdm.apply_kraus(&[1, 2], &dep2_kraus);

    let (tvd, max_p) = probability_metrics(&dm_probs, &tdm.probabilities());
    assert!(
        tvd < 1e-11 && max_p < 1e-11,
        "Noisy DensityMatrix diverged from textbook Kraus oracle: tvd={tvd:.3e}, max_p={max_p:.3e}"
    );

    // Direct DensityMatrixBackend reset check against textbook Kraus reset
    let mut dm = DensityMatrixBackend::new(42);
    dm.init(2, 0).unwrap();
    dm.apply(&Instruction::Gate {
        gate: Gate::H,
        targets: smallvec::smallvec![0],
    })
    .unwrap();
    dm.apply(&Instruction::Gate {
        gate: Gate::Cx,
        targets: smallvec::smallvec![0, 1],
    })
    .unwrap();
    dm.apply(&Instruction::Reset { qubit: 0 }).unwrap();

    let mut tdm_reset = TextbookDensityMatrix::new(2);
    tdm_reset.apply_gate(&Gate::H, &[0]);
    tdm_reset.apply_gate(&Gate::Cx, &[0, 1]);
    tdm_reset.apply_reset(0);
    let dm_reset_probs = dm.probabilities().unwrap();
    let (tvd_r, _) = probability_metrics(&dm_reset_probs, &tdm_reset.probabilities());
    assert!(
        tvd_r < 1e-12,
        "Reset diverged from textbook oracle: tvd={tvd_r:.3e}"
    );
}

#[test]
fn sampling_distribution_passes_holm_bonferroni_against_textbook_oracle() {
    let mut b = CircuitBuilder::new(3);
    b.h(0).ry(1.1, 1).cx(0, 1).rx(0.7, 2).cx(1, 2);
    let mut circuit = b.build();
    circuit.num_classical_bits = 3;
    for q in 0..3 {
        circuit.add_measure(q, q);
    }

    let mut unitary = Circuit::new(3, 0);
    for inst in &circuit.instructions {
        if matches!(inst, Instruction::Gate { .. }) {
            unitary.instructions.push(inst.clone());
        }
    }
    let ref_probs = textbook_probabilities(&unitary);

    let shots = 20_000;
    let counts = simulate(&circuit).seed(42).sample_counts(shots).unwrap();
    let mut pvalues = Vec::with_capacity(ref_probs.len());
    for (outcome, &p) in ref_probs.iter().enumerate() {
        let key = vec![outcome as u64];
        let k = *counts.counts.get(&key).unwrap_or(&0) as usize;
        pvalues.push(exact_binomial_pvalue(k, shots, p));
    }
    assert!(
        holm_bonferroni_all_pass(&pvalues, 1e-4),
        "Holm-Bonferroni exact binomial check failed: pvalues={pvalues:?}"
    );
}

#[test]
fn adjoint_and_shift_gradients_match_textbook_finite_difference() {
    let mut template = Circuit::new(3, 0);
    template.add_gate(Gate::Ry(0.0), &[0]);
    template.add_gate(Gate::Rx(0.0), &[1]);
    template.add_gate(Gate::Cx, &[0, 1]);
    template.add_gate(Gate::Rz(0.0), &[1]); // shares parameter 0
    template.add_gate(Gate::Cx, &[1, 2]);
    template.add_gate(Gate::Ry(0.0), &[2]); // shares parameter 1

    let mut params = Parameters::new(2);
    params.link(0, 0);
    params.link(1, 1);
    params.link(3, 0);
    params.link(5, 1);

    let mut ham = PauliObservable::new();
    ham.add_term(0.7, vec![PauliTerm::z(0), PauliTerm::z(2)])
        .unwrap();
    ham.add_term(-0.4, vec![PauliTerm::x(1)]).unwrap();

    let values = [0.63, -1.17];
    let bound = params.bind(&template, &values).unwrap();
    let adj = simulate(&bound)
        .seed(42)
        .expectation_gradient(&ham, &params)
        .unwrap();
    let shift = simulate(&bound)
        .seed(42)
        .expectation_gradient_shift(&ham, &params)
        .unwrap();

    let eval_textbook = |vals: [f64; 2]| -> f64 {
        let c = params.bind(&template, &vals).unwrap();
        let sv = textbook_statevector(&c);
        ham.terms()
            .iter()
            .map(|(coeff, terms)| coeff * textbook_pauli_expectation(&sv, terms))
            .sum()
    };

    let h = 1e-6;
    for i in 0..2 {
        let mut plus = values;
        let mut minus = values;
        plus[i] += h;
        minus[i] -= h;
        let fd = (eval_textbook(plus) - eval_textbook(minus)) / (2.0 * h);
        assert!(
            (adj.gradient[i] - fd).abs() < 1e-7,
            "adjoint grad[{i}]={} vs textbook FD={fd}",
            adj.gradient[i]
        );
        assert!(
            (shift.gradient[i] - fd).abs() < 1e-7,
            "shift grad[{i}]={} vs textbook FD={fd}",
            shift.gradient[i]
        );
    }
}
