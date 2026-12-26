use super::*;
use crate::circuit::fusion::fuse_circuit;

#[test]
fn pinned_subspace_matches_manual_across_circuit_families() {
    let circuits = [
        (
            "hea_12",
            crate::circuits::hardware_efficient_ansatz(12, 4, 42),
        ),
        ("random_12", crate::circuits::random_circuit(12, 8, 42)),
        ("qaoa_12", crate::circuits::qaoa_circuit(12, 3, 42)),
        (
            "diag_mixed_12",
            crate::circuits::diagonal_mixed_circuit(12, 5, 42),
        ),
        ("qv_10", crate::circuits::quantum_volume_circuit(10, 4, 42)),
    ];
    for (name, circuit) in circuits {
        let expected = run_manual_state(&circuit);
        let fused = fuse_circuit(&circuit, true);
        let mut backend = StatevectorBackend::new(42);
        backend
            .init(fused.num_qubits, fused.num_classical_bits)
            .unwrap();
        backend.apply_instructions(&fused.instructions).unwrap();
        let got = backend.export_statevector().unwrap();
        assert_amps_close(&got, &expected, 1e-11);
        let _ = name;
    }
}

#[test]
fn pinned_subspace_tracks_measure_reset_and_manual_mutations() {
    let n = 10;
    let mut c = Circuit::new(n, 2);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Ry(0.4), &[2]);
    // Control on still-pinned-zero qubit 7 must be a no-op before 7 is touched.
    c.add_gate(Gate::Cx, &[7, 0]);
    c.add_measure(0, 0);
    c.add_reset(0);
    c.add_gate(Gate::Cx, &[0, 3]);
    c.add_gate(Gate::H, &[7]);
    c.add_gate(Gate::Cx, &[7, 4]);
    c.add_measure(7, 1);

    let expected = run_manual_state(&c);
    let mut backend = StatevectorBackend::new(42);
    backend.init(n, 2).unwrap();
    backend.apply_instructions(&c.instructions).unwrap();
    assert_amps_close(&backend.export_statevector().unwrap(), &expected, 1e-12);

    // Direct mutable slice access must invalidate pinned tracking.
    let mut mutated = StatevectorBackend::new(42);
    mutated.init(4, 0).unwrap();
    mutated.state_vector_mut()[0] = Complex64::new(0.0, 0.0);
    mutated.state_vector_mut()[0b1000] = Complex64::new(1.0, 0.0);
    mutated
        .apply(&Instruction::Gate {
            gate: Gate::Cx,
            targets: crate::circuit::smallvec![3, 0],
        })
        .unwrap();
    let amps = mutated.export_statevector().unwrap();
    assert!((amps[0b1001].re - 1.0).abs() < 1e-12);
}

#[test]
fn mixed_stage_reg3q_and_diagonal_match_manual() {
    let n = 14;
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::Ry(0.17 * (q + 1) as f64), &[q]);
    }
    // Consecutive low-bit {0, 1, 2} 1q/Cx/Swap sequence alongside 2q diagonal gates.
    for _ in 0..2 {
        c.add_gate(Gate::Rx(0.31), &[0]);
        c.add_gate(Gate::Cx, &[0, 1]);
        c.add_gate(Gate::Ry(-0.43), &[1]);
        c.add_gate(Gate::Cx, &[1, 2]);
        c.add_gate(Gate::Rz(0.27), &[2]);
        c.add_gate(Gate::Swap, &[0, 2]);
        c.add_gate(Gate::Cz, &[0, 1]);
        c.add_gate(Gate::Rzz(0.39), &[2, 3]);
        c.add_gate(Gate::Cz, &[1, 12]);
    }
    let expected = run_manual_state(&c);
    let fused = fuse_circuit(&c, true);
    let mut backend = StatevectorBackend::new(42);
    backend.init(n, 0).unwrap();
    backend.apply_instructions(&fused.instructions).unwrap();
    assert_amps_close(&backend.export_statevector().unwrap(), &expected, 1e-11);
}
