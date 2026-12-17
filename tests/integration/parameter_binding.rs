//! Parameter binding: agreement with independently constructed circuits, plan
//! reuse fidelity, and the rejection paths.

use num_complex::Complex64;
use prism_q::backend::Backend;
use prism_q::backend::statevector::StatevectorBackend;
use prism_q::circuit::fusion::{fuse_circuit, fuse_circuit_for_width};
use prism_q::{
    BackendKind, Circuit, CircuitBuilder, Gate, Instruction, ObservableExpectation, ParamLink,
    Parameters, PauliObservable, PauliTerm, PreparedCircuit, SaveSpec, SavedValue, circuits,
};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::common::SEED;

fn angles(count: usize, seed: u64) -> Vec<f64> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    (0..count)
        .map(|_| rng.random::<f64>() * std::f64::consts::TAU)
        .collect()
}

// Apply the fused stream verbatim so a second fusion pass cannot repair it.
fn statevector(circuit: &Circuit) -> Vec<Complex64> {
    let mut backend = StatevectorBackend::new(SEED);
    backend
        .init(circuit.num_qubits, circuit.num_classical_bits)
        .expect("init failed");
    backend
        .apply_instructions(&circuit.instructions)
        .expect("apply failed");
    backend.state_vector().to_vec()
}

fn assert_states_match(a: &[Complex64], b: &[Complex64], what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: dimension");
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        assert!(
            (x - y).norm() < 1e-12,
            "{what}: amplitude {i} differs, {x} vs {y}"
        );
    }
}

// Preserve block structure as well as the resulting state.
fn assert_streams_match(a: &Circuit, b: &Circuit, what: &str) {
    assert_eq!(
        a.instructions.len(),
        b.instructions.len(),
        "{what}: instruction count, {:?} vs {:?}",
        a.instructions.len(),
        b.instructions.len()
    );
    for (i, (x, y)) in a.instructions.iter().zip(&b.instructions).enumerate() {
        match (x, y) {
            (
                Instruction::Gate {
                    gate: gx,
                    targets: tx,
                },
                Instruction::Gate {
                    gate: gy,
                    targets: ty,
                },
            ) => {
                assert_eq!(
                    std::mem::discriminant(gx),
                    std::mem::discriminant(gy),
                    "{what}: instruction {i} gate kind, {gx:?} vs {gy:?}"
                );
                assert_eq!(tx, ty, "{what}: instruction {i} targets");
                assert_payloads_match(gx, gy, &format!("{what}: instruction {i}"));
            }
            (px, py) => assert_eq!(
                format!("{px:?}"),
                format!("{py:?}"),
                "{what}: instruction {i}"
            ),
        }
    }
}

fn assert_close(a: Complex64, b: Complex64, what: &str) {
    assert!((a - b).norm() < 1e-12, "{what}: {a} vs {b}");
}

fn assert_mat2(a: &[[Complex64; 2]; 2], b: &[[Complex64; 2]; 2], what: &str) {
    for r in 0..2 {
        for c in 0..2 {
            assert_close(a[r][c], b[r][c], &format!("{what} [{r}][{c}]"));
        }
    }
}

fn assert_mat4(a: &[[Complex64; 4]; 4], b: &[[Complex64; 4]; 4], what: &str) {
    for r in 0..4 {
        for c in 0..4 {
            assert_close(a[r][c], b[r][c], &format!("{what} [{r}][{c}]"));
        }
    }
}

fn assert_payloads_match(a: &Gate, b: &Gate, what: &str) {
    match (a, b) {
        (Gate::Fused(x), Gate::Fused(y)) => assert_mat2(x, y, what),
        (Gate::Fused2q(x), Gate::Fused2q(y)) => assert_mat4(x, y, what),
        (Gate::MultiFused(x), Gate::MultiFused(y)) => {
            assert_eq!(
                x.gates().len(),
                y.gates().len(),
                "{what}: multi_fused arity"
            );
            assert_eq!(x.all_diagonal(), y.all_diagonal(), "{what}: all_diagonal");
            for (k, (gx, gy)) in x.gates().iter().zip(y.gates()).enumerate() {
                assert_eq!(gx.0, gy.0, "{what}: multi_fused entry {k} qubit");
                assert_mat2(&gx.1, &gy.1, &format!("{what} entry {k}"));
            }
        }
        (Gate::Multi2q(x), Gate::Multi2q(y)) => {
            assert_eq!(x.gates().len(), y.gates().len(), "{what}: multi_2q arity");
            for (k, (gx, gy)) in x.gates().iter().zip(y.gates()).enumerate() {
                assert_eq!(
                    (gx.0, gx.1),
                    (gy.0, gy.1),
                    "{what}: multi_2q entry {k} pair"
                );
                assert_mat4(&gx.2, &gy.2, &format!("{what} entry {k}"));
            }
        }
        (Gate::BatchRzz(x), Gate::BatchRzz(y)) => {
            assert_eq!(x.edges().len(), y.edges().len(), "{what}: batch_rzz arity");
            for (k, (ex, ey)) in x.edges().iter().zip(y.edges()).enumerate() {
                assert_eq!(
                    (ex.0, ex.1),
                    (ey.0, ey.1),
                    "{what}: batch_rzz edge {k} pair"
                );
                assert!(
                    (ex.2 - ey.2).abs() < 1e-12,
                    "{what}: batch_rzz edge {k} angle, {} vs {}",
                    ex.2,
                    ey.2
                );
            }
        }
        (Gate::MultiPauliRot(x), Gate::MultiPauliRot(y)) => {
            assert_eq!(
                x.rotations().len(),
                y.rotations().len(),
                "{what}: multi_pauli_rot arity"
            );
            for (k, (rx, ry)) in x.rotations().iter().zip(y.rotations()).enumerate() {
                assert_eq!(
                    (rx.0, rx.1),
                    (ry.0, ry.1),
                    "{what}: multi_pauli_rot entry {k} masks"
                );
                assert!(
                    (rx.2 - ry.2).abs() < 1e-12,
                    "{what}: multi_pauli_rot entry {k} angle, {} vs {}",
                    rx.2,
                    ry.2
                );
            }
        }
        (
            Gate::Rx(x) | Gate::Ry(x) | Gate::Rz(x) | Gate::Rzz(x) | Gate::P(x),
            Gate::Rx(y) | Gate::Ry(y) | Gate::Rz(y) | Gate::Rzz(y) | Gate::P(y),
        ) => assert!((x - y).abs() < 1e-12, "{what}: angle, {x} vs {y}"),
        _ => {}
    }
}

// Keep native PauliRot gates whose angles must survive plan replay.
fn trotter_layer(n: usize) -> Circuit {
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::Ry(0.17 + 0.03 * q as f64), &[q]);
    }
    for q in 0..n - 2 {
        c.add_pauli_rotation(
            0.21 + 0.01 * q as f64,
            &[PauliTerm::x(q), PauliTerm::y(q + 1), PauliTerm::z(q + 2)],
        );
        c.add_pauli_rotation(0.13, &[PauliTerm::y(q), PauliTerm::x(q + 2)]);
        c.add_pauli_rotation(0.09, &[PauliTerm::z(q), PauliTerm::z(q + 1)]);
    }
    c
}

fn ansatz_cases() -> Vec<(&'static str, Circuit)> {
    vec![
        ("trotter/12", trotter_layer(12)),
        ("hea/6", circuits::hardware_efficient_ansatz(6, 2, SEED)),
        ("hea/12", circuits::hardware_efficient_ansatz(12, 3, SEED)),
        ("hea/16", circuits::hardware_efficient_ansatz(16, 2, SEED)),
        ("hea/20", circuits::hardware_efficient_ansatz(20, 2, SEED)),
        ("qaoa/12", circuits::qaoa_circuit(12, 2, SEED)),
        ("qaoa/14", circuits::qaoa_circuit(14, 2, SEED)),
        ("qaoa/15", circuits::qaoa_circuit(15, 2, SEED)),
        ("qaoa/16", circuits::qaoa_circuit(16, 2, SEED)),
        ("qaoa/17", circuits::qaoa_circuit(17, 2, SEED)),
        ("qaoa/20", circuits::qaoa_circuit(20, 2, SEED)),
        (
            "controlled_rotation/12",
            circuits::controlled_rotation_circuit(12, 2, SEED),
        ),
        (
            "controlled_rotation/16",
            circuits::controlled_rotation_circuit(16, 2, SEED),
        ),
        ("qv/12", circuits::quantum_volume_circuit(12, 3, SEED)),
        ("qv/16", circuits::quantum_volume_circuit(16, 2, SEED)),
    ]
}

#[test]
fn bound_fusion_matches_independent_fusion() {
    for (name, template) in ansatz_cases() {
        let params = Parameters::all_rotations(&template);
        let mut prepared = PreparedCircuit::new(template.clone(), params.clone()).unwrap();
        if matches!(name, "qaoa/16" | "qaoa/17") {
            assert!(prepared.reuses_fusion_plan(), "{name}");
        }
        for point in 0..8 {
            let values = angles(params.num_slots(), 1000 + point);
            let independent = params.bind(&template, &values).unwrap();
            let expected = fuse_circuit(&independent, true).into_owned();
            let got = prepared.bind_fused(&values).unwrap();
            assert_streams_match(got, &expected, &format!("{name} point {point}"));
        }
    }
}

#[test]
fn controlled_2q_replay_preserves_reversed_targets_and_global_phase() {
    let mut template = Circuit::new(12, 0);
    let mut matrix = Gate::Ry(0.41).matrix_2x2();
    for row in &mut matrix {
        for value in row {
            *value *= Complex64::from_polar(1.0, 0.73);
        }
    }
    for [control, target] in [[0, 11], [11, 0], [3, 7]] {
        template.add_gate(Gate::Rx(0.31), &[control]);
        template.add_gate(Gate::Ry(0.23), &[target]);
        template.add_gate(Gate::cu(matrix), &[control, target]);
        template.add_gate(Gate::Rz(0.17), &[control]);
        template.add_gate(Gate::Rx(0.51), &[target]);
    }
    let params = Parameters::all_rotations(&template);
    let mut prepared = PreparedCircuit::new(template.clone(), params.clone()).unwrap();
    assert!(prepared.reuses_fusion_plan());
    for point in 0..8 {
        let values = angles(params.num_slots(), 4200 + point);
        let independent = params.bind(&template, &values).unwrap();
        let expected = fuse_circuit(&independent, true).into_owned();
        let got = prepared.bind_fused(&values).unwrap();
        assert!(got.instructions.iter().any(|inst| matches!(
            inst,
            Instruction::Gate {
                gate: Gate::Fused2q(_) | Gate::Multi2q(_),
                ..
            }
        )));
        assert_streams_match(got, &expected, &format!("controlled point {point}"));
        assert_states_match(
            &statevector(got),
            &statevector(&independent),
            "controlled replay",
        );
    }
}

#[test]
fn n_bindings_match_n_independent_circuits_on_statevector() {
    for (name, template) in [
        ("hea/6", circuits::hardware_efficient_ansatz(6, 3, SEED)),
        ("hea/10", circuits::hardware_efficient_ansatz(10, 2, SEED)),
        ("hea/12", circuits::hardware_efficient_ansatz(12, 2, SEED)),
        ("qaoa/12", circuits::qaoa_circuit(12, 2, SEED)),
    ] {
        let params = Parameters::all_rotations(&template);
        let mut prepared = PreparedCircuit::new(template.clone(), params.clone()).unwrap();
        for point in 0..5 {
            let values = angles(params.num_slots(), 2000 + point);
            let independent = params.bind(&template, &values).unwrap();
            let expected = statevector(&independent);
            let got = statevector(prepared.bind_fused(&values).unwrap());
            assert_states_match(&got, &expected, &format!("{name} point {point}"));
        }
    }
}

// Absorbed PauliRot angles must rebind through the Mat4 recipe.
#[test]
fn rxx_angles_rebind_through_a_fused_template() {
    let n = 16;
    let mut template = Circuit::new(n, 0);
    for q in 0..n {
        template.add_gate(Gate::H, &[q]);
    }
    for q in 0..n - 1 {
        template.add_gate(Gate::Rz(0.31 + 0.02 * q as f64), &[q]);
        template.add_pauli_rotation(
            0.19 + 0.01 * q as f64,
            &[PauliTerm::x(q), PauliTerm::x(q + 1)],
        );
        template.add_gate(Gate::Ry(0.23), &[q + 1]);
    }

    let params = Parameters::all_rotations(&template);
    let mut prepared = PreparedCircuit::new(template.clone(), params.clone()).unwrap();
    for point in 0..5 {
        let values = angles(params.num_slots(), 4000 + point);
        let independent = params.bind(&template, &values).unwrap();
        let expected = statevector(&independent);
        let bound = prepared.bind_fused(&values).unwrap();
        assert!(
            bound.instructions.iter().any(|i| matches!(
                i,
                Instruction::Gate {
                    gate: Gate::Fused2q(_) | Gate::Multi2q(_),
                    ..
                }
            )),
            "point {point}: no anchored block in the bound stream, so the Mat4              recipe is not the path under test"
        );
        assert_states_match(
            &statevector(bound),
            &expected,
            &format!("rxx point {point}"),
        );
    }
}

// Generic neighbours allow plan capture; named gates would force the fallback.
#[test]
fn an_absorbed_pauli_rotation_rebinds_through_the_plan() {
    let n = 12;
    let mut template = Circuit::new(n, 0);
    for q in 0..n {
        template.add_gate(Gate::Ry(0.11 + 0.02 * q as f64), &[q]);
        template.add_gate(Gate::Rz(0.29 + 0.03 * q as f64), &[q]);
    }
    for q in (0..n - 1).step_by(2) {
        template.add_pauli_rotation(
            0.37 + 0.01 * q as f64,
            &[PauliTerm::x(q), PauliTerm::y(q + 1)],
        );
    }
    for q in 0..n {
        template.add_gate(Gate::Ry(0.19 + 0.02 * q as f64), &[q]);
    }

    let params = Parameters::all_rotations(&template);
    let mut prepared = PreparedCircuit::new(template.clone(), params.clone()).unwrap();
    assert!(prepared.reuses_fusion_plan(), "no fusion plan captured");
    assert!(
        prepared
            .bind_fused(&params.values(&template).unwrap())
            .unwrap()
            .instructions
            .iter()
            .all(|i| !matches!(
                i,
                Instruction::Gate {
                    gate: Gate::PauliRot(_),
                    ..
                }
            )),
        "a rotation survived fusion unabsorbed, so the replay path is not under test"
    );

    for point in 0..4 {
        let values = angles(params.num_slots(), 5000 + point);
        let independent = params.bind(&template, &values).unwrap();
        let expected = statevector(&independent);
        let bound = prepared.bind_fused(&values).unwrap();
        assert_states_match(
            &statevector(bound),
            &expected,
            &format!("absorbed pauli_rot point {point}"),
        );
    }
}

// Batched rotation angles rebind through one angle recipe per batch entry.
#[test]
fn batched_pauli_rotation_angles_rebind_through_the_plan() {
    for n in [16, 18] {
        let mut template = Circuit::new(n, 0);
        for (coefficient, factors) in circuits::jordan_wigner_hamiltonian(n, 120, SEED) {
            if factors.len() >= 3 {
                template.add_pauli_rotation(0.1 * coefficient, &factors);
            }
        }
        let params = Parameters::all_rotations(&template);
        let mut prepared = PreparedCircuit::new(template.clone(), params.clone()).unwrap();
        assert!(
            prepared.reuses_fusion_plan(),
            "{n}q: no fusion plan captured"
        );
        for point in 0..4 {
            let values = angles(params.num_slots(), 6000 + point);
            let independent = params.bind(&template, &values).unwrap();
            let expected = fuse_circuit(&independent, true).into_owned();
            let bound = prepared.bind_fused(&values).unwrap();
            assert!(
                bound.instructions.iter().any(|i| matches!(
                    i,
                    Instruction::Gate {
                        gate: Gate::MultiPauliRot(_),
                        ..
                    }
                )),
                "{n}q point {point}: no MultiPauliRot in the bound stream"
            );
            let what = format!("batched pauli_rot {n}q point {point}");
            assert_streams_match(bound, &expected, &what);
            assert_states_match(&statevector(bound), &statevector(&independent), &what);
        }
    }
}

// Past the last-level cache fusion stages the stream rather than batching it; a
// binding replays the staged structure. 22 qubits clears the floor on caches up to
// 32 MB.
#[test]
fn staged_templates_rebind_to_the_unfused_state() {
    for (name, template) in [
        ("hea/22", circuits::hardware_efficient_ansatz(22, 3, SEED)),
        ("qaoa/22", circuits::qaoa_circuit(22, 2, SEED)),
        ("trotter/22", trotter_layer(22)),
    ] {
        let params = Parameters::all_rotations(&template);
        let mut prepared = PreparedCircuit::new(template.clone(), params.clone()).unwrap();
        assert!(
            prepared.reuses_fusion_plan(),
            "{name}: no fusion plan captured"
        );
        for point in 0..3 {
            let values = angles(params.num_slots(), 3000 + point);
            let independent = params.bind(&template, &values).unwrap();
            let expected = statevector(&independent);
            let got = statevector(prepared.bind_fused(&values).unwrap());
            assert_states_match(&got, &expected, &format!("{name} point {point}"));
        }
    }
}

#[test]
fn plan_is_captured_for_the_ansatz_bench_shapes() {
    for (name, template) in ansatz_cases() {
        let params = Parameters::all_rotations(&template);
        let prepared = PreparedCircuit::new(template, params).unwrap();
        assert!(
            prepared.reuses_fusion_plan(),
            "{name}: no fusion plan captured"
        );
    }
}

// Identity elimination changes block structure and must invalidate plan replay.
#[test]
fn degenerate_angles_fall_back_and_stay_correct() {
    let template = circuits::hardware_efficient_ansatz(12, 3, SEED);
    let params = Parameters::all_rotations(&template);
    let mut prepared = PreparedCircuit::new(template.clone(), params.clone()).unwrap();

    for values in [
        vec![0.0; params.num_slots()],
        vec![std::f64::consts::PI; params.num_slots()],
        vec![std::f64::consts::FRAC_PI_2; params.num_slots()],
    ] {
        let independent = params.bind(&template, &values).unwrap();
        let expected = fuse_circuit(&independent, true).into_owned();
        let got = prepared.bind_fused(&values).unwrap();
        assert_streams_match(got, &expected, "degenerate binding");
        assert_states_match(
            &statevector(got),
            &statevector(&expected),
            "degenerate state",
        );
    }
}

#[test]
fn rebinding_the_same_values_is_stable() {
    let template = circuits::hardware_efficient_ansatz(12, 2, SEED);
    let params = Parameters::all_rotations(&template);
    let mut prepared = PreparedCircuit::new(template, params.clone()).unwrap();
    let values = angles(params.num_slots(), 7);

    let first = statevector(prepared.bind_fused(&values).unwrap());
    let other = angles(params.num_slots(), 8);
    let _ = prepared.bind_fused(&other).unwrap();
    let again = statevector(prepared.bind_fused(&values).unwrap());
    assert_states_match(&again, &first, "rebinding the same values");
}

#[test]
fn shared_slots_bind_every_linked_gate() {
    let mut template = Circuit::new(3, 0);
    template.add_gate(Gate::Ry(0.0), &[0]);
    template.add_gate(Gate::Cx, &[0, 1]);
    template.add_gate(Gate::Ry(0.0), &[1]);
    template.add_gate(Gate::Rz(0.0), &[2]);

    let params = Parameters::from_links(
        vec![
            ParamLink::new(0, 0),
            ParamLink::new(2, 0),
            ParamLink::new(3, 1),
        ],
        2,
    );

    let bound = params.bind(&template, &[0.6, 1.1]).unwrap();
    let mut expected = Circuit::new(3, 0);
    expected.add_gate(Gate::Ry(0.6), &[0]);
    expected.add_gate(Gate::Cx, &[0, 1]);
    expected.add_gate(Gate::Ry(0.6), &[1]);
    expected.add_gate(Gate::Rz(1.1), &[2]);
    assert_states_match(&statevector(&bound), &statevector(&expected), "shared slot");
}

#[test]
fn wrong_arity_is_rejected_without_panicking() {
    let template = circuits::hardware_efficient_ansatz(4, 1, SEED);
    let params = Parameters::all_rotations(&template);
    let mut prepared = PreparedCircuit::new(template, params.clone()).unwrap();

    assert!(prepared.bind_fused(&[]).is_err());
    assert!(
        prepared
            .bind_fused(&vec![0.1; params.num_slots() - 1])
            .is_err()
    );
    assert!(
        prepared
            .bind_fused(&vec![0.1; params.num_slots() + 1])
            .is_err()
    );
    assert!(prepared.bind_fused(&vec![0.1; params.num_slots()]).is_ok());
}

#[test]
fn non_finite_angle_is_rejected_without_panicking() {
    let template = circuits::hardware_efficient_ansatz(4, 1, SEED);
    let params = Parameters::all_rotations(&template);
    let mut prepared = PreparedCircuit::new(template, params.clone()).unwrap();

    let mut values = vec![0.1; params.num_slots()];
    values[0] = f64::NAN;
    assert!(prepared.bind_fused(&values).is_err());
    values[0] = f64::NEG_INFINITY;
    assert!(prepared.bind_fused(&values).is_err());
}

#[test]
fn out_of_range_link_is_rejected_without_panicking() {
    let template = circuits::hardware_efficient_ansatz(4, 1, SEED);
    let params = Parameters::from_links(vec![ParamLink::new(10_000, 0)], 1);
    assert!(PreparedCircuit::new(template, params).is_err());
}

#[test]
fn link_to_a_gate_without_an_angle_is_rejected() {
    let mut template = Circuit::new(2, 0);
    template.add_gate(Gate::H, &[0]);
    template.add_gate(Gate::Cx, &[0, 1]);
    let params = Parameters::from_links(vec![ParamLink::new(0, 0)], 1);
    assert!(PreparedCircuit::new(template, params).is_err());
}

#[test]
fn slot_that_no_gate_reads_binds_and_is_reported() {
    let template = circuits::hardware_efficient_ansatz(4, 1, SEED);
    let base = Parameters::all_rotations(&template);
    let widened = Parameters::from_links(base.links().to_vec(), base.num_slots() + 3);
    assert_eq!(
        widened.unread_slots(),
        (base.num_slots()..base.num_slots() + 3).collect::<Vec<_>>()
    );

    let mut prepared = PreparedCircuit::new(template.clone(), widened.clone()).unwrap();
    let values = angles(widened.num_slots(), 11);
    let narrow = base.bind(&template, &values[..base.num_slots()]).unwrap();
    let got = prepared.bind_fused(&values).unwrap();
    assert_states_match(
        &statevector(got),
        &statevector(&fuse_circuit(&narrow, true)),
        "widened slot set",
    );
}

// Read angles directly to detect missing replay sites.
#[test]
fn a_bound_pauli_rotation_reaches_the_fused_stream() {
    let template = trotter_layer(12);
    let params = Parameters::all_rotations(&template);
    let mut prepared = PreparedCircuit::new(template.clone(), params.clone()).unwrap();
    assert!(prepared.reuses_fusion_plan());

    let values = angles(params.num_slots(), 77);
    let fused = prepared.bind_fused(&values).unwrap();
    let bound: Vec<f64> = fused
        .instructions
        .iter()
        .filter_map(|inst| match inst {
            Instruction::Gate {
                gate: Gate::PauliRot(data),
                ..
            } => Some(data.theta()),
            _ => None,
        })
        .collect();
    let expected: Vec<f64> = params
        .links()
        .iter()
        .filter(|link| {
            matches!(
                template.instructions[link.instruction],
                Instruction::Gate {
                    gate: Gate::PauliRot(_),
                    ..
                }
            )
        })
        .map(|link| values[link.slot])
        .collect();
    assert_eq!(bound.len(), 20, "two native rotations per site, 10 sites");

    assert_eq!(bound, expected);
}

#[test]
fn unparameterized_template_is_unchanged() {
    let template = circuits::qft_circuit(12);
    let params = Parameters::new(0);
    let mut prepared = PreparedCircuit::new(template.clone(), params).unwrap();
    let expected = fuse_circuit(&template, true).into_owned();
    let got = prepared.bind_fused(&[]).unwrap();
    assert_streams_match(got, &expected, "unparameterized");
    assert_states_match(
        &statevector(got),
        &statevector(&expected),
        "unparameterized",
    );
}

// Losing diagonality must invalidate reordering even after absorption into Fused2q.
#[test]
fn binding_that_flips_1q_diagonality_falls_back() {
    let mut template = Circuit::new(12, 0);
    template.add_gate(Gate::Cx, &[0, 1]);
    template.add_gate(Gate::Ry(0.0), &[0]);
    template.add_gate(Gate::Rz(0.7), &[0]);

    let params = Parameters::all_rotations(&template);
    let mut prepared = PreparedCircuit::new(template.clone(), params.clone()).unwrap();
    assert!(prepared.reuses_fusion_plan());

    for values in [[1.1, 0.7], [std::f64::consts::FRAC_PI_3, 0.4], [0.0, 0.7]] {
        let independent = params.bind(&template, &values).unwrap();
        let expected = fuse_circuit(&independent, true).into_owned();
        let got = prepared.bind_fused(&values).unwrap();
        assert_streams_match(got, &expected, &format!("{values:?}"));
        assert_states_match(
            &statevector(got),
            &statevector(&expected),
            &format!("{values:?}"),
        );
    }
}

#[test]
fn run_matches_simulate_on_every_binding() {
    let template = circuits::hardware_efficient_ansatz(10, 3, SEED);
    let params = Parameters::all_rotations(&template);
    let mut prepared = PreparedCircuit::new(template.clone(), params.clone()).unwrap();

    for point in 0..4 {
        let values = angles(params.num_slots(), 5000 + point);
        let independent = params.bind(&template, &values).unwrap();
        let expected = prism_q::simulate(&independent)
            .seed(SEED)
            .run()
            .unwrap()
            .probabilities
            .expect("no probabilities")
            .to_vec();
        let got = prepared
            .run(&values, SEED)
            .unwrap()
            .probabilities
            .expect("no probabilities")
            .to_vec();
        assert_eq!(got.len(), expected.len());
        for (i, (a, b)) in got.iter().zip(&expected).enumerate() {
            assert!(
                (a - b).abs() < 1e-12,
                "point {point} outcome {i}: {a} vs {b}"
            );
        }
    }
}

// Repeated calls must restart the backend RNG.
#[test]
fn run_with_mid_circuit_measurement_is_independent_of_call_history() {
    let mut template = Circuit::new(3, 3);
    template.add_gate(Gate::H, &[0]);
    template.add_gate(Gate::Rx(0.0), &[1]);
    template.add_gate(Gate::Cx, &[0, 2]);
    template.add_measure(0, 0);
    template.add_gate(Gate::Rx(0.0), &[1]);
    template.add_gate(Gate::Cx, &[1, 2]);
    template.add_measure(1, 1);
    template.add_measure(2, 2);
    let params = Parameters::from_links(vec![ParamLink::new(1, 0), ParamLink::new(4, 1)], 2);
    let mut prepared = PreparedCircuit::new(template.clone(), params.clone()).unwrap();

    let a = [1.3, 0.4];
    let b = [0.7, 2.2];
    let c = [2.9, 1.1];
    for values in [a, a, a, b, a, c, b, a] {
        let independent = params.bind(&template, &values).unwrap();
        let expected = prism_q::simulate(&independent).seed(SEED).run().unwrap();
        let got = prepared.run(&values, SEED).unwrap();
        assert_eq!(got.classical_bits, expected.classical_bits, "{values:?}");
        if let (Some(got), Some(expected)) = (got.probabilities, expected.probabilities) {
            let (got, expected) = (got.to_vec(), expected.to_vec());
            assert_eq!(got.len(), expected.len());
            for (i, (x, y)) in got.iter().zip(&expected).enumerate() {
                assert!((x - y).abs() < 1e-12, "{values:?} outcome {i}: {x} vs {y}");
            }
        }
    }
}

// Density matrix execution requires the bound template without fused gates.
#[test]
fn run_on_a_backend_without_fused_gates_binds_unfused() {
    let template = circuits::hardware_efficient_ansatz(6, 2, SEED);
    let params = Parameters::all_rotations(&template);
    let mut prepared = PreparedCircuit::with_backend(
        template.clone(),
        params.clone(),
        prism_q::BackendKind::DensityMatrix,
    )
    .unwrap();

    for point in 0..3 {
        let values = angles(params.num_slots(), 6000 + point);
        let independent = params.bind(&template, &values).unwrap();
        let expected = prism_q::simulate(&independent)
            .backend(prism_q::BackendKind::DensityMatrix)
            .seed(SEED)
            .run()
            .unwrap()
            .probabilities
            .expect("no probabilities")
            .to_vec();
        let got = prepared
            .run(&values, SEED)
            .unwrap()
            .probabilities
            .expect("no probabilities")
            .to_vec();
        assert_eq!(got.len(), expected.len());
        for (i, (a, b)) in got.iter().zip(&expected).enumerate() {
            assert!(
                (a - b).abs() < 1e-12,
                "point {point} outcome {i}: {a} vs {b}"
            );
        }
    }
}

#[test]
fn a_clone_carries_the_plan_and_agrees() {
    let template = circuits::hardware_efficient_ansatz(12, 2, SEED);
    let params = Parameters::all_rotations(&template);
    let mut prepared = PreparedCircuit::new(template, params.clone()).unwrap();
    let mut copy = prepared.clone();
    assert!(copy.reuses_fusion_plan());

    let values = angles(params.num_slots(), 77);
    let a = statevector(prepared.bind_fused(&values).unwrap());
    let b = statevector(copy.bind_fused(&values).unwrap());
    assert_states_match(&a, &b, "clone");
}

// Inserting a gate invalidates the instruction indices stored in parameter links.
#[test]
fn editing_the_circuit_after_recording_links_is_rejected() {
    let mut template = Circuit::new(3, 0);
    for q in 0..3 {
        template.add_gate(Gate::Ry(0.1), &[q]);
        template.add_gate(Gate::Rz(0.2), &[q]);
    }
    let params = Parameters::all_rotations(&template);
    assert!(
        params
            .bind(&template, &vec![0.5; params.num_slots()])
            .is_ok()
    );

    let mut edited = template.clone();
    edited.instructions.insert(
        0,
        Instruction::Gate {
            gate: Gate::Rz(0.9),
            targets: prism_q::circuit::smallvec![0],
        },
    );
    assert!(
        params
            .bind(&edited, &vec![0.5; params.num_slots()])
            .is_err()
    );
}

#[test]
fn named_slots_resolve_both_ways() {
    let template = circuits::hardware_efficient_ansatz(4, 1, SEED);
    let base = Parameters::all_rotations(&template);
    let names: Vec<String> = (0..base.num_slots())
        .map(|k| format!("theta_{k}"))
        .collect();
    let named = base.clone().with_names(names);

    assert_eq!(named.name_of(0), Some("theta_0"));
    assert_eq!(named.slot_of("theta_3"), Some(3));
    assert_eq!(named.slot_of("nope"), None);
    assert_eq!(base.name_of(0), None);
}

#[test]
fn the_builder_lowers_a_pauli_rotation_the_way_the_circuit_does() {
    let factors = [PauliTerm::x(0), PauliTerm::y(1), PauliTerm::z(2)];
    let built = CircuitBuilder::new(3)
        .h(0)
        .pauli_rotation(0.7, &factors)
        .pauli_rotation(0.3, &[PauliTerm::z(0), PauliTerm::z(1)])
        .build();

    let mut direct = Circuit::new(3, 0);
    direct.add_gate(Gate::H, &[0]);
    direct.add_pauli_rotation(0.7, &factors);
    direct.add_pauli_rotation(0.3, &[PauliTerm::z(0), PauliTerm::z(1)]);

    assert_eq!(
        format!("{:?}", built.instructions),
        format!("{:?}", direct.instructions)
    );
}

#[test]
fn a_builder_pauli_rotation_takes_a_parameter_slot() {
    let mut builder = CircuitBuilder::new(3);
    builder
        .h(0)
        .pauli_rotation(0.1, &[PauliTerm::x(0), PauliTerm::y(1), PauliTerm::z(2)])
        .param(0);
    let (template, params) = builder.build_parametric();

    let bound = params.bind(&template, &[1.25]).expect("bind");
    assert_eq!(params.values(&bound).expect("values"), vec![1.25]);
}

// Python releases the GIL while the prepared backend runs.
#[test]
fn a_prepared_circuit_is_send() {
    fn assert_send<T: Send>() {}
    assert_send::<PreparedCircuit>();
}

fn pauli_strings(n: usize) -> Vec<Vec<PauliTerm>> {
    let mut strings: Vec<Vec<PauliTerm>> = (0..n).map(|q| vec![PauliTerm::z(q)]).collect();
    strings.push(vec![PauliTerm::x(0), PauliTerm::x(1)]);
    strings.push(vec![PauliTerm::y(2), PauliTerm::z(4), PauliTerm::x(n - 1)]);
    strings
}

// Exercise grouped Z and X moments, plus the Y pair expansion.
fn energy(n: usize) -> PauliObservable {
    let chain = (0..n - 1).map(|q| (1.0, vec![PauliTerm::z(q), PauliTerm::z(q + 1)]));
    let field = (0..n).map(|q| (0.5, vec![PauliTerm::x(q)]));
    let extra = [
        (0.25, vec![PauliTerm::y(0), PauliTerm::y(1)]),
        (-0.75, vec![]),
    ];
    PauliObservable::from_terms(chain.chain(field).chain(extra).collect::<Vec<_>>()).unwrap()
}

// Include degenerate bindings that invalidate plan replay.
fn bindings_with_fallback(slots: usize, seed: u64) -> Vec<Vec<f64>> {
    let mut points: Vec<Vec<f64>> = (0..3).map(|k| angles(slots, seed + k)).collect();
    points.push(vec![0.0; slots]);
    points.push(vec![std::f64::consts::PI; slots]);
    points.push(angles(slots, seed + 3));
    points.push(vec![std::f64::consts::FRAC_PI_2; slots]);
    points
}

fn assert_values_close(got: &[f64], expected: &[f64], what: &str) {
    assert_eq!(got.len(), expected.len(), "{what}");
    for (i, (a, b)) in got.iter().zip(expected).enumerate() {
        assert!((a - b).abs() < 1e-12, "{what} value {i}: {a} vs {b}");
    }
}

fn assert_observables_close(
    got: &ObservableExpectation,
    expected: &ObservableExpectation,
    what: &str,
) {
    assert_values_close(&[got.mean], &[expected.mean], &format!("{what} mean"));
    assert_eq!(
        got.variance.is_some(),
        expected.variance.is_some(),
        "{what}"
    );
    if let (Some(a), Some(b)) = (got.variance, expected.variance) {
        assert_values_close(&[a], &[b], &format!("{what} variance"));
    }
    match (&got.group_variances, &expected.group_variances) {
        (Some(a), Some(b)) => assert_values_close(a, b, &format!("{what} group variances")),
        (None, None) => {}
        _ => panic!("{what}: group variances present on one side only"),
    }
    assert_eq!(got.metadata.backend, expected.metadata.backend, "{what}");
}

// Eighteen qubits is where `Auto` offers the circuit to the tensor route first.
#[test]
fn expectation_values_match_simulate_on_every_binding() {
    for n in [12, 18] {
        let template = circuits::hardware_efficient_ansatz(n, 3, SEED);
        let params = Parameters::all_rotations(&template);
        let mut prepared = PreparedCircuit::new(template.clone(), params.clone()).unwrap();
        assert!(prepared.reuses_fusion_plan());
        let observables = pauli_strings(n);

        for (point, values) in bindings_with_fallback(params.num_slots(), 7000)
            .iter()
            .enumerate()
        {
            let independent = params.bind(&template, values).unwrap();
            let expected = prism_q::simulate(&independent)
                .seed(SEED)
                .expectation_values(&observables)
                .unwrap();
            let got = prepared
                .expectation_values(values, &observables, SEED)
                .unwrap();
            assert_values_close(&got, &expected, &format!("{n} qubits, point {point}"));
        }
    }
}

#[test]
fn observable_expectation_matches_simulate_on_every_binding() {
    let template = circuits::hardware_efficient_ansatz(12, 3, SEED);
    let params = Parameters::all_rotations(&template);
    let mut prepared = PreparedCircuit::new(template.clone(), params.clone()).unwrap();
    let observable = energy(12);

    for (point, values) in bindings_with_fallback(params.num_slots(), 7100)
        .iter()
        .enumerate()
    {
        let independent = params.bind(&template, values).unwrap();
        let expected = prism_q::simulate(&independent)
            .seed(SEED)
            .observable_expectation(&observable)
            .unwrap();
        assert!(expected.variance.is_some());
        let got = prepared
            .observable_expectation(values, &observable, SEED)
            .unwrap();
        assert_observables_close(&got, &expected, &format!("point {point}"));
    }
}

// Independent halves force decomposition without a held route.
fn independent_halves() -> Circuit {
    let mut c = Circuit::new(6, 0);
    for half in [0, 3] {
        for q in half..half + 3 {
            c.add_gate(Gate::Ry(0.3), &[q]);
            c.add_gate(Gate::Rz(0.4), &[q]);
        }
        c.add_gate(Gate::Cx, &[half, half + 1]);
        c.add_gate(Gate::Cx, &[half + 1, half + 2]);
        for q in half..half + 3 {
            c.add_gate(Gate::Rx(0.5), &[q]);
        }
    }
    c
}

// Cover grouped, per-term, unfused, and decomposed terminal routes.
#[test]
fn expectation_terminals_match_simulate_across_routes() {
    let ansatz = circuits::hardware_efficient_ansatz(6, 2, SEED);
    let observables = pauli_strings(6);
    let observable = energy(6);

    for (kind, template) in [
        (prism_q::BackendKind::Statevector, ansatz.clone()),
        (
            prism_q::BackendKind::Mps { max_bond_dim: 64 },
            ansatz.clone(),
        ),
        (prism_q::BackendKind::Factored, ansatz.clone()),
        (prism_q::BackendKind::DensityMatrix, ansatz),
        (prism_q::BackendKind::Auto, independent_halves()),
    ] {
        let params = Parameters::all_rotations(&template);
        let mut prepared =
            PreparedCircuit::with_backend(template.clone(), params.clone(), kind.clone()).unwrap();
        for (point, values) in bindings_with_fallback(params.num_slots(), 7200)
            .iter()
            .enumerate()
        {
            let what = format!("{kind:?} point {point}");
            let independent = params.bind(&template, values).unwrap();
            let sim = || {
                prism_q::simulate(&independent)
                    .backend(kind.clone())
                    .seed(SEED)
            };
            let expected = sim().expectation_values(&observables).unwrap();
            let got = prepared
                .expectation_values(values, &observables, SEED)
                .unwrap();
            assert_values_close(&got, &expected, &what);

            let expected = sim().observable_expectation(&observable).unwrap();
            let got = prepared
                .observable_expectation(values, &observable, SEED)
                .unwrap();
            assert_observables_close(&got, &expected, &what);
        }
    }
}

#[test]
fn expectation_terminals_reject_a_measured_template_as_simulate_does() {
    let mut template = Circuit::new(4, 1);
    template.instructions = circuits::hardware_efficient_ansatz(4, 1, SEED).instructions;
    template.add_measure(0, 0);
    let params = Parameters::all_rotations(&template);
    let mut prepared = PreparedCircuit::new(template, params.clone()).unwrap();
    let values = angles(params.num_slots(), 1);

    assert!(
        prepared
            .expectation_values(&values, &pauli_strings(4), SEED)
            .is_err()
    );
    assert!(
        prepared
            .observable_expectation(&values, &energy(4), SEED)
            .is_err()
    );
    assert!(prepared.run(&values, SEED).is_ok());
}

// Eight qubits splits across workers under `parallel`; fifteen runs in order.
#[test]
fn many_terminals_are_bit_identical_to_a_loop() {
    for n in [8, 15] {
        let template = circuits::hardware_efficient_ansatz(n, 2, SEED);
        let params = Parameters::all_rotations(&template);
        let points = bindings_with_fallback(params.num_slots(), 7300 + n as u64);
        let observables = pauli_strings(n);
        let observable = energy(n);

        let mut looped = PreparedCircuit::new(template.clone(), params.clone()).unwrap();
        let mut many = PreparedCircuit::new(template, params).unwrap();

        let runs = many.run_many(&points, SEED).unwrap();
        let values = many
            .expectation_values_many(&points, &observables, SEED)
            .unwrap();
        let energies = many
            .observable_expectation_many(&points, &observable, SEED)
            .unwrap();
        assert_eq!(runs.len(), points.len());
        assert_eq!(values.len(), points.len());
        assert_eq!(energies.len(), points.len());

        for (point, binding) in points.iter().enumerate() {
            let what = format!("{n} qubits, point {point}");
            let run = looped.run(binding, SEED).unwrap();
            assert_eq!(
                runs[point].probabilities.as_ref().unwrap().to_vec(),
                run.probabilities.unwrap().to_vec(),
                "{what}"
            );
            assert_eq!(
                values[point],
                looped
                    .expectation_values(binding, &observables, SEED)
                    .unwrap(),
                "{what}"
            );
            let energy = looped
                .observable_expectation(binding, &observable, SEED)
                .unwrap();
            assert_eq!(energies[point].mean, energy.mean, "{what}");
            assert_eq!(energies[point].variance, energy.variance, "{what}");
            assert_eq!(
                energies[point].group_variances, energy.group_variances,
                "{what}"
            );
        }
    }
}

#[test]
fn many_terminals_report_the_first_failing_binding() {
    let template = circuits::hardware_efficient_ansatz(4, 1, SEED);
    let params = Parameters::all_rotations(&template);
    let mut prepared = PreparedCircuit::new(template, params.clone()).unwrap();
    let good = angles(params.num_slots(), 3);
    let short = vec![0.1];
    let err = prepared
        .run_many(&[good.clone(), short, good], SEED)
        .unwrap_err();
    assert!(matches!(err, prism_q::PrismError::InvalidParameter { .. }));
    assert!(prepared.run_many::<Vec<f64>>(&[], SEED).unwrap().is_empty());
}

#[test]
fn run_many_with_mid_circuit_measurement_matches_simulate() {
    let mut template = Circuit::new(3, 3);
    template.add_gate(Gate::H, &[0]);
    template.add_gate(Gate::Rx(0.0), &[1]);
    template.add_gate(Gate::Cx, &[0, 2]);
    template.add_measure(0, 0);
    template.add_gate(Gate::Rx(0.0), &[1]);
    template.add_gate(Gate::Cx, &[1, 2]);
    template.add_measure(1, 1);
    template.add_measure(2, 2);
    let params = Parameters::from_links(vec![ParamLink::new(1, 0), ParamLink::new(4, 1)], 2);
    let mut prepared = PreparedCircuit::new(template.clone(), params.clone()).unwrap();

    let points: Vec<[f64; 2]> = (0..24)
        .map(|k| {
            let v = angles(2, 8000 + k % 5);
            [v[0], v[1]]
        })
        .collect();
    for seed in [SEED, 9] {
        let outcomes = prepared.run_many(&points, seed).unwrap();
        for (values, got) in points.iter().zip(&outcomes) {
            let independent = params.bind(&template, values).unwrap();
            let expected = prism_q::simulate(&independent).seed(seed).run().unwrap();
            assert_eq!(got.classical_bits, expected.classical_bits, "{values:?}");
        }
    }
}

fn density_matrix_cases() -> Vec<(String, Circuit)> {
    let mut cases = Vec::new();
    for n in [5, 6, 8, 10, 12] {
        cases.push((format!("qaoa/{n}"), circuits::qaoa_circuit(n, 2, SEED)));
        if n <= 10 {
            cases.push((
                format!("hea/{n}"),
                circuits::hardware_efficient_ansatz(n, 2, SEED),
            ));
        }
    }
    cases
}

// A 12-qubit mixture is a 24-qubit buffer, so the widest case keeps one generic
// binding and one that falls back off the plan.
fn density_matrix_points(n: usize, slots: usize, seed: u64) -> Vec<Vec<f64>> {
    let mut points = bindings_with_fallback(slots, seed);
    if n >= 12 {
        points = vec![points.swap_remove(3), points.swap_remove(0)];
    }
    points
}

fn saved_mixture(outcome: &prism_q::RunOutcome) -> &[Complex64] {
    match &outcome.saves[0].value {
        SavedValue::DensityMatrix(rho) => rho,
        other => panic!("expected a density matrix save, got {other:?}"),
    }
}

#[test]
fn prepared_streams_fuse_at_the_held_buffer_width() {
    let mut cases: Vec<(String, Circuit, BackendKind)> = density_matrix_cases()
        .into_iter()
        .map(|(name, c)| (name, c, BackendKind::DensityMatrix))
        .collect();
    for (name, c) in [
        ("qaoa/12", circuits::qaoa_circuit(12, 2, SEED)),
        ("hea/12", circuits::hardware_efficient_ansatz(12, 2, SEED)),
    ] {
        cases.push((name.to_string(), c, BackendKind::Statevector));
    }
    for (name, template, kind) in cases {
        let n = template.num_qubits;
        let mixture = matches!(kind, BackendKind::DensityMatrix);
        let width = if mixture { 2 * n } else { n };
        let params = Parameters::all_rotations(&template);
        let mut prepared =
            PreparedCircuit::with_backend(template.clone(), params.clone(), kind.clone()).unwrap();
        if name.starts_with("qaoa") {
            assert!(prepared.reuses_fusion_plan(), "{name} {kind:?}");
        }
        for (point, values) in density_matrix_points(n, params.num_slots(), 9100)
            .iter()
            .enumerate()
        {
            let what = format!("{name} {kind:?} point {point}");
            let independent = params.bind(&template, values).unwrap();
            let expected = fuse_circuit_for_width(&independent, true, width).into_owned();
            let got = prepared.bind_fused(values).unwrap();
            assert_streams_match(got, &expected, &what);
            if mixture && n >= 8 && point == 0 {
                assert!(
                    got.instructions.len() < template.instructions.len(),
                    "{what}: the buffer width admits fusion"
                );
            }
        }
    }
}

fn assert_prepared_density_matrix_matches_direct(name: &str, mut template: Circuit) {
    let n = template.num_qubits;
    let params = Parameters::all_rotations(&template);
    template.add_save(SaveSpec::DensityMatrix, "rho");
    let mut prepared =
        PreparedCircuit::with_backend(template.clone(), params.clone(), BackendKind::DensityMatrix)
            .unwrap();
    let points = density_matrix_points(n, params.num_slots(), 9200);
    let many = prepared.run_many(&points, SEED).unwrap();

    for (point, values) in points.iter().enumerate() {
        let what = format!("{name} point {point}");
        let independent = params.bind(&template, values).unwrap();
        let direct = prism_q::simulate(&independent)
            .backend(BackendKind::DensityMatrix)
            .seed(SEED)
            .run()
            .unwrap();
        let expected = saved_mixture(&direct);
        let looped = prepared.run(values, SEED).unwrap();
        for (label, got) in [
            ("run", saved_mixture(&looped)),
            ("run_many", saved_mixture(&many[point])),
        ] {
            assert_eq!(got.len(), expected.len(), "{what} {label}");
            for (i, (a, b)) in got.iter().zip(expected).enumerate() {
                assert!(
                    (a - b).norm() < 1e-12,
                    "{what} {label}: entry {i}, {a} vs {b}"
                );
            }
        }
    }
}

#[test]
fn prepared_density_matrix_matches_a_direct_run_on_small_bindings() {
    for (name, template) in density_matrix_cases() {
        if template.num_qubits < 10 {
            assert_prepared_density_matrix_matches_direct(&name, template);
        }
    }
}

#[test]
fn prepared_density_matrix_matches_a_direct_run_on_qaoa_10() {
    assert_prepared_density_matrix_matches_direct("qaoa/10", circuits::qaoa_circuit(10, 2, SEED));
}

#[test]
fn prepared_density_matrix_matches_a_direct_run_on_hea_10() {
    assert_prepared_density_matrix_matches_direct(
        "hea/10",
        circuits::hardware_efficient_ansatz(10, 2, SEED),
    );
}

#[test]
fn prepared_density_matrix_matches_a_direct_run_on_qaoa_12() {
    assert_prepared_density_matrix_matches_direct("qaoa/12", circuits::qaoa_circuit(12, 2, SEED));
}

// X and Y terms read the off-diagonal entries a probabilities check never sees.
fn assert_prepared_density_matrix_expectations_match_direct(name: &str, template: Circuit) {
    let n = template.num_qubits;
    let params = Parameters::all_rotations(&template);
    let mut observables = vec![
        vec![PauliTerm::x(0), PauliTerm::x(1)],
        vec![PauliTerm::y(1), PauliTerm::z(2), PauliTerm::x(n - 1)],
    ];
    observables.extend((0..n).map(|q| vec![PauliTerm::x(q)]));
    observables.extend((0..n).map(|q| vec![PauliTerm::y(q)]));
    let observable = energy(n);
    let mut prepared =
        PreparedCircuit::with_backend(template.clone(), params.clone(), BackendKind::DensityMatrix)
            .unwrap();

    for (point, values) in density_matrix_points(n, params.num_slots(), 9300)
        .iter()
        .enumerate()
    {
        let what = format!("{name} point {point}");
        let independent = params.bind(&template, values).unwrap();
        let sim = || {
            prism_q::simulate(&independent)
                .backend(BackendKind::DensityMatrix)
                .seed(SEED)
        };
        let expected = sim().expectation_values(&observables).unwrap();
        let got = prepared
            .expectation_values(values, &observables, SEED)
            .unwrap();
        assert_values_close(&got, &expected, &what);

        let expected = sim().observable_expectation(&observable).unwrap();
        let got = prepared
            .observable_expectation(values, &observable, SEED)
            .unwrap();
        assert_observables_close(&got, &expected, &what);
    }
}

#[test]
fn prepared_density_matrix_expectations_match_a_direct_run_small() {
    for (name, template) in density_matrix_cases() {
        if template.num_qubits < 10 {
            assert_prepared_density_matrix_expectations_match_direct(&name, template);
        }
    }
}

#[test]
fn prepared_density_matrix_expectations_match_a_direct_run_qaoa_10() {
    assert_prepared_density_matrix_expectations_match_direct(
        "qaoa/10",
        circuits::qaoa_circuit(10, 2, SEED),
    );
}

#[test]
fn prepared_density_matrix_expectations_match_a_direct_run_hea_10() {
    assert_prepared_density_matrix_expectations_match_direct(
        "hea/10",
        circuits::hardware_efficient_ansatz(10, 2, SEED),
    );
}

#[test]
fn prepared_density_matrix_expectations_match_a_direct_run_qaoa_12() {
    assert_prepared_density_matrix_expectations_match_direct(
        "qaoa/12",
        circuits::qaoa_circuit(12, 2, SEED),
    );
}

#[test]
fn diagonal_mixed_bindings_reuse_the_captured_plan() {
    let template = circuits::diagonal_mixed_circuit(16, 6, SEED);
    let params = Parameters::all_rotations(&template);
    let mut prepared = PreparedCircuit::new(template.clone(), params.clone()).unwrap();
    assert!(prepared.reuses_fusion_plan());
    for seed in [42, 43, 44] {
        let values = angles(params.num_slots(), seed);
        let independent = params.bind(&template, &values).unwrap();
        let expected = fuse_circuit(&independent, true);
        let actual = prepared.bind_fused(&values).unwrap();
        assert_streams_match(actual, &expected, "diagonal mixed replay");
        assert_states_match(
            &statevector(actual),
            &statevector(&independent),
            "diagonal mixed replay",
        );
    }
}

#[test]
fn partially_bound_template_with_unlinked_collapsing_gates_reuses_plan() {
    let mut template = Circuit::new(14, 0);
    // Unlinked rotations that collapse to Id, S, or Id, which would decline all_rotations capture.
    template.add_gate(Gate::P(0.0), &[0]);
    template.add_gate(Gate::P(0.0), &[0]);
    template.add_gate(Gate::P(std::f64::consts::FRAC_PI_4), &[1]);
    template.add_gate(Gate::P(std::f64::consts::FRAC_PI_4), &[1]);
    template.add_gate(Gate::Rz(0.2), &[2]);
    template.add_gate(Gate::Rz(-0.2), &[2]);
    template.add_gate(Gate::cphase(0.35), &[0, 3]);
    template.add_gate(Gate::cphase(0.45), &[0, 4]);
    // Linked rotations.
    let rx_idx = template.instructions.len();
    template.add_gate(Gate::Rx(0.3), &[5]);
    let rz_idx = template.instructions.len();
    template.add_gate(Gate::Rz(0.5), &[5]);
    let ry_idx = template.instructions.len();
    template.add_gate(Gate::Ry(0.4), &[6]);
    template.add_gate(Gate::Cx, &[5, 6]);
    let rzz_idx = template.instructions.len();
    template.add_gate(Gate::Rzz(0.25), &[7, 8]);

    let params = Parameters::from_links(
        vec![
            ParamLink::new(rx_idx, 0),
            ParamLink::new(rz_idx, 1),
            ParamLink::new(ry_idx, 2),
            ParamLink::new(rzz_idx, 3),
        ],
        4,
    );
    let mut prepared = PreparedCircuit::new(template.clone(), params.clone()).unwrap();
    assert!(prepared.reuses_fusion_plan());

    for values in [
        [0.41, -0.73, 1.12, -0.35],
        [0.0, 0.0, std::f64::consts::FRAC_PI_2, 0.0],
        [-1.05, 0.88, 0.27, 1.44],
    ] {
        let independent = params.bind(&template, &values).unwrap();
        let expected = fuse_circuit(&independent, true);
        let actual = prepared.bind_fused(&values).unwrap();
        assert_streams_match(actual, &expected, "partial binding");
        assert_states_match(
            &statevector(actual),
            &statevector(&independent),
            "partial binding",
        );
    }
}

#[test]
fn post_phase_1q_folding_reuses_plan_and_recovers_after_guard_trip() {
    let mut template = Circuit::new(14, 0);
    template.add_gate(Gate::H, &[2]);
    template.add_gate(Gate::cphase(0.2), &[0, 2]);
    let rz_idx = template.instructions.len();
    template.add_gate(Gate::Rz(0.35), &[2]);
    for q in [1usize, 3, 4, 5, 6, 7, 8, 9, 10, 11] {
        template.add_gate(Gate::cphase(0.15 + 0.01 * q as f64), &[0, q]);
    }
    let rx_idx = template.instructions.len();
    template.add_gate(Gate::Rx(0.4), &[11]);

    let params = Parameters::from_links(
        vec![ParamLink::new(rz_idx, 0), ParamLink::new(rx_idx, 1)],
        2,
    );
    let mut prepared = PreparedCircuit::new(template.clone(), params.clone()).unwrap();
    assert!(prepared.reuses_fusion_plan());

    let first = prepared.bind_fused(&[0.72, -0.51]).unwrap();
    assert!(first.instructions.iter().any(|inst| matches!(
        inst,
        Instruction::Gate {
            gate: Gate::BatchPhase(_),
            ..
        }
    )));
    assert!(first.instructions.iter().any(|inst| matches!(
        inst,
        Instruction::Gate {
            gate: Gate::Fused(_),
            targets,
        } if targets.as_slice() == [2]
    )));

    // Generic -> degenerate named collapse H * Rz(0) = H -> generic recovery.
    for values in [[0.72, -0.51], [0.0, 0.33], [-0.95, 1.18]] {
        let independent = params.bind(&template, &values).unwrap();
        let expected = fuse_circuit(&independent, true);
        let actual = prepared.bind_fused(&values).unwrap();
        assert_streams_match(actual, &expected, "post phase folding");
        assert_states_match(
            &statevector(actual),
            &statevector(&independent),
            "post phase folding",
        );
    }
}

#[test]
fn absorbed_diagonal_1q_guard_trip_falls_back_and_recovers() {
    let mut template = Circuit::new(14, 0);
    template.add_gate(Gate::cphase(0.25), &[0, 2]);
    template.add_gate(Gate::Rz(0.25), &[0]);
    template.add_gate(Gate::P(0.37), &[0]);
    let params = Parameters::all_rotations(&template);
    let mut prepared = PreparedCircuit::new(template.clone(), params.clone()).unwrap();
    assert!(prepared.reuses_fusion_plan());

    for values in [
        [0.45, 0.65],
        [0.0, 0.0],
        [0.0, std::f64::consts::FRAC_PI_2],
        [-0.85, 0.55],
    ] {
        let independent = params.bind(&template, &values).unwrap();
        let expected = fuse_circuit(&independent, true);
        let actual = prepared.bind_fused(&values).unwrap();
        assert_streams_match(actual, &expected, "absorbed diagonal 1q");
        assert_states_match(
            &statevector(actual),
            &statevector(&independent),
            "absorbed diagonal 1q",
        );
    }
}

#[test]
fn circuit_compose_and_inverse_fidelity_across_all_gate_variants() {
    use num_complex::Complex64;
    use prism_q::{ClassicalCondition, SaveSpec, simulate};

    let mut circuit = Circuit::new(4, 0);
    for (gate, targets) in [
        (Gate::Id, vec![0]),
        (Gate::X, vec![0]),
        (Gate::Y, vec![1]),
        (Gate::Z, vec![2]),
        (Gate::H, vec![0]),
        (Gate::S, vec![1]),
        (Gate::Sdg, vec![2]),
        (Gate::T, vec![0]),
        (Gate::Tdg, vec![1]),
        (Gate::SX, vec![2]),
        (Gate::SXdg, vec![3]),
        (Gate::Rx(0.37), vec![0]),
        (Gate::Ry(-0.51), vec![1]),
        (Gate::Rz(0.83), vec![2]),
        (Gate::P(0.61), vec![3]),
        (Gate::Rzz(0.44), vec![0, 1]),
        (Gate::Cx, vec![0, 1]),
        (Gate::Cz, vec![1, 2]),
        (Gate::Swap, vec![2, 3]),
        (Gate::Fused(Box::new(Gate::Rx(0.29).matrix_2x2())), vec![1]),
        (
            Gate::Fused2q(Box::new(Gate::Rzz(0.33).matrix_4x4())),
            vec![0, 2],
        ),
        (Gate::cu(Gate::Ry(0.41).matrix_2x2()), vec![0, 3]),
        (Gate::mcu(Gate::Rx(0.55).matrix_2x2(), 2), vec![0, 1, 2]),
        (
            Gate::QftBlock {
                start: 1,
                num: 3,
                inverse: false,
                big_endian: false,
                swaps: true,
            },
            vec![1, 2, 3],
        ),
    ] {
        circuit.add_gate(gate, &targets);
    }
    circuit.add_pauli_rotation(0.47, &[PauliTerm::x(0), PauliTerm::y(1), PauliTerm::z(3)]);
    // 2q diagonal unitary lowers to DiagonalBatch; 3q dense non-diagonal stays Gate::Unitary.
    let mut diag4 = vec![Complex64::new(0.0, 0.0); 16];
    for (idx, phase) in [0.0, 0.2, -0.35, 0.5].iter().enumerate() {
        diag4[idx * 4 + idx] = Complex64::from_polar(1.0, *phase);
    }
    circuit.add_unitary(diag4, &[0, 1]).unwrap();
    let mut u8 = vec![Complex64::new(0.0, 0.0); 64];
    for i in 0..8 {
        u8[i * 8 + i] = Complex64::new(1.0, 0.0);
    }
    let c = (0.37_f64).cos();
    let s = (0.37_f64).sin();
    u8[6 * 8 + 6] = Complex64::new(c, 0.0);
    u8[6 * 8 + 7] = Complex64::new(0.0, -s);
    u8[7 * 8 + 6] = Complex64::new(0.0, -s);
    u8[7 * 8 + 7] = Complex64::new(c, 0.0);
    circuit.add_unitary(u8, &[0, 1, 2]).unwrap();
    circuit.add_barrier(&[0, 1, 2, 3]);

    let inv = circuit.inverse().expect("inverse");
    let round = circuit.compose(&inv).expect("compose");
    let sv = simulate(&round).seed(42).state_vector().expect("sv");
    let fidelity = sv[0].norm_sqr();
    assert!(
        (fidelity - 1.0).abs() < 1e-12,
        "expected fidelity 1.0, got {fidelity}"
    );

    // Exercise fused batch variants (BatchPhase, BatchRzz, MultiFused, Multi2q, MultiPauliRot).
    let mut wide = Circuit::new(16, 0);
    for q in 0..16 {
        wide.add_gate(Gate::Rx(0.2 + 0.03 * q as f64), &[q]);
    }
    for q in (0..16).step_by(2) {
        wide.add_gate(Gate::Rzz(0.31), &[q, q + 1]);
    }
    for q in 0..16 {
        wide.add_gate(Gate::P(0.17 + 0.01 * q as f64), &[q]);
    }
    for q in (0..14).step_by(2) {
        wide.add_gate(Gate::Cx, &[q, q + 1]);
        wide.add_gate(Gate::Ry(0.4), &[q + 1]);
    }
    wide.add_pauli_rotation(0.25, &[PauliTerm::x(0), PauliTerm::y(1), PauliTerm::z(2)]);
    wide.add_pauli_rotation(-0.35, &[PauliTerm::y(3), PauliTerm::z(4), PauliTerm::x(5)]);
    let fused = fuse_circuit(&wide, true);
    let fused_round = fused
        .compose(&fused.inverse().expect("fused inverse"))
        .expect("fused compose");
    let fused_sv = simulate(&fused_round)
        .seed(42)
        .state_vector()
        .expect("fused sv");
    assert!(
        (fused_sv[0].norm_sqr() - 1.0).abs() < 1e-12,
        "fused inverse fidelity mismatch: {}",
        fused_sv[0].norm_sqr()
    );

    let mut builder = CircuitBuilder::new(4);
    builder.compose(&circuit).compose(&inv);
    let built_sv = simulate(&builder.build())
        .seed(42)
        .state_vector()
        .expect("builder compose sv");
    assert!((built_sv[0].norm_sqr() - 1.0).abs() < 1e-12);

    // Reject wider compose and non-unitary inverse.
    let small = Circuit::new(2, 0);
    assert!(small.compose(&circuit).is_err());

    let mut meas = Circuit::new(1, 1);
    meas.add_measure(0, 0);
    assert!(meas.inverse().is_err());

    let mut rst = Circuit::new(1, 0);
    rst.add_reset(0);
    assert!(rst.inverse().is_err());

    let mut cond = Circuit::new(1, 1);
    cond.instructions.push(prism_q::Instruction::Conditional {
        condition: ClassicalCondition::BitIsOne(0),
        gate: Gate::X,
        targets: prism_q::circuit::smallvec![0],
    });
    assert!(cond.inverse().is_err());

    let mut saved = Circuit::new(1, 0);
    saved.add_save(SaveSpec::StateVector, "mid");
    assert!(saved.inverse().is_err());
}

#[test]
fn prepared_circuit_noisy_vqe_sweep_and_custom_limits() {
    use prism_q::{Limits, NoiseModel, PrismError, simulate};

    let mut b = CircuitBuilder::new_with_classical(2, 2);
    b.ry(0.0, 0).param(0).cx(0, 1).rz(0.0, 1).param(1);
    let (template, params) = b.build_parametric();
    let model = NoiseModel::uniform_depolarizing(&template, 0.05);
    let obs = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::z(0), PauliTerm::z(1)],
    ];
    let ham = PauliObservable::from_terms([
        (1.0, vec![PauliTerm::z(0)]),
        (0.5, vec![PauliTerm::z(0), PauliTerm::z(1)]),
    ])
    .unwrap();
    let points = [[0.2, 0.4], [0.9, -0.3], [1.4, 0.7]];

    // Noisy exact expectations and parameter-shift gradients on DensityMatrix.
    let mut dm_prepared =
        PreparedCircuit::with_backend(template.clone(), params.clone(), BackendKind::DensityMatrix)
            .unwrap()
            .noise(model.clone())
            .unwrap();
    let batch_exp = dm_prepared
        .expectation_values_many(&points, &obs, 42)
        .unwrap();
    for (pt, got) in points.iter().zip(&batch_exp) {
        let bound = params.bind(&template, pt).unwrap();
        let expected = simulate(&bound)
            .backend(BackendKind::DensityMatrix)
            .noise(&model)
            .seed(42)
            .expectation_values(&obs)
            .unwrap();
        for (a, b) in got.iter().zip(&expected) {
            assert!((a - b).abs() < 1e-12, "dm exp mismatch: {a} vs {b}");
        }
    }
    assert!(
        dm_prepared
            .expectation_gradient(&points[0], &ham, 42)
            .is_err()
    );
    let shift = dm_prepared
        .expectation_gradient_shift(&points[0], &ham, 42)
        .unwrap();
    let bound0 = params.bind(&template, &points[0]).unwrap();
    let shift_ref = simulate(&bound0)
        .backend(BackendKind::DensityMatrix)
        .noise(&model)
        .seed(42)
        .expectation_gradient_shift(&ham, &params)
        .unwrap();
    assert!((shift.value - shift_ref.value).abs() < 1e-12);
    for (a, b) in shift.gradient.iter().zip(&shift_ref.gradient) {
        assert!((a - b).abs() < 1e-12);
    }

    // Noisy sampled expectations on Statevector.
    let mut sv_prepared =
        PreparedCircuit::with_backend(template.clone(), params.clone(), BackendKind::Statevector)
            .unwrap()
            .noise(model.clone())
            .unwrap();
    let sampled_many = sv_prepared
        .expectation_values_sampled_many(&points, &obs, 64, 7)
        .unwrap();
    for (pt, got) in points.iter().zip(&sampled_many) {
        let bound = params.bind(&template, pt).unwrap();
        let expected = simulate(&bound)
            .backend(BackendKind::Statevector)
            .noise(&model)
            .seed(7)
            .expectation_values_sampled(&obs, 64)
            .unwrap();
        assert_eq!(got.values, expected.values);
        assert_eq!(got.std_errors, expected.std_errors);
    }

    // Shots and sample_counts with noise on measured template.
    let mut meas_b = CircuitBuilder::new_with_classical(2, 2);
    meas_b
        .ry(0.0, 0)
        .param(0)
        .cx(0, 1)
        .rz(0.0, 1)
        .param(1)
        .measure_all();
    let (meas_template, meas_params) = meas_b.build_parametric();
    let meas_model = NoiseModel::uniform_depolarizing(&meas_template, 0.05);
    let mut shot_prepared = PreparedCircuit::with_backend(
        meas_template.clone(),
        meas_params.clone(),
        BackendKind::Statevector,
    )
    .unwrap()
    .noise(meas_model.clone())
    .unwrap();
    let shots_many = shot_prepared.shots_many(&points, 16, 11).unwrap();
    let counts_many = shot_prepared.sample_counts_many(&points, 16, 11).unwrap();
    for ((pt, got_shots), got_counts) in points.iter().zip(&shots_many).zip(&counts_many) {
        let bound = meas_params.bind(&meas_template, pt).unwrap();
        let expected_shots = simulate(&bound)
            .backend(BackendKind::Statevector)
            .noise(&meas_model)
            .seed(11)
            .shots(16)
            .unwrap();
        let expected_counts = simulate(&bound)
            .backend(BackendKind::Statevector)
            .noise(&meas_model)
            .seed(11)
            .sample_counts(16)
            .unwrap();
        assert_eq!(got_shots.shots, expected_shots.shots);
        assert_eq!(got_counts.counts, expected_counts.counts);
    }

    // Custom Limits via PreparedCircuit::with_limits.
    let tight = Limits::new().max_statevector_qubits(1);
    let mut limited = PreparedCircuit::with_limits(
        template.clone(),
        params.clone(),
        BackendKind::Statevector,
        tight,
    )
    .unwrap();
    let err = limited.run(&points[0], 42).unwrap_err();
    assert!(matches!(err, PrismError::ResourceLimit(_)));
}

#[test]
fn hygiene_noisy_entropy_and_centralized_observable_validation() {
    use prism_q::{NoiseModel, PrismError, Query, simulate};

    let circuit = CircuitBuilder::new_with_classical(2, 2)
        .h(0)
        .cx(0, 1)
        .build();
    let model = NoiseModel::uniform_depolarizing(&circuit, 0.02);

    for kind in [BackendKind::Auto, BackendKind::Statevector] {
        let err = simulate(&circuit)
            .backend(kind.clone())
            .noise(&model)
            .seed(42)
            .entanglement_entropy(&[0])
            .unwrap_err();
        let PrismError::IncompatibleBackend { ref reason, .. } = err else {
            panic!("kind {kind:?}: expected IncompatibleBackend, got {err:?}");
        };
        assert!(
            !reason.contains("DensityMatrix") && !reason.contains("density-matrix"),
            "reason should not suggest DensityMatrix: {reason}"
        );
        let plan = simulate(&circuit)
            .backend(kind)
            .noise(&model)
            .plan(Query::Entropy(&[0]))
            .expect("plan reports would_fail");
        assert_eq!(plan.would_fail.as_ref(), Some(&err));
    }

    for (kind, name) in [
        (BackendKind::DensityMatrix, "density_matrix"),
        (BackendKind::Mpo { max_bond_dim: 8 }, "mpo"),
    ] {
        let err = simulate(&circuit)
            .backend(kind.clone())
            .noise(&model)
            .seed(42)
            .entanglement_entropy(&[0])
            .unwrap_err();
        assert_eq!(
            err,
            PrismError::BackendUnsupported {
                backend: name.into(),
                operation: "Schmidt values of a mixed state".into(),
            }
        );
        let plan = simulate(&circuit)
            .backend(kind)
            .noise(&model)
            .plan(Query::Entropy(&[0]))
            .expect("plan reports would_fail");
        assert_eq!(plan.would_fail.as_ref(), Some(&err));
    }

    // Out-of-range observable fails immediately with InvalidQubit across routes.
    let bad_obs = vec![vec![PauliTerm::z(9)]];
    let bad_ham = PauliObservable::from_terms([(1.0, vec![PauliTerm::z(9)])]).unwrap();
    for kind in [
        BackendKind::DensityMatrix,
        BackendKind::Mpo { max_bond_dim: 4 },
        BackendKind::PauliPath {
            epsilon: 1e-4,
            max_terms: 100,
        },
    ] {
        let err = simulate(&circuit)
            .backend(kind.clone())
            .noise(&NoiseModel::uniform_depolarizing(&circuit, 0.01))
            .seed(42)
            .expectation_values(&bad_obs)
            .unwrap_err();
        assert!(
            matches!(
                err,
                PrismError::InvalidQubit {
                    index: 9,
                    register_size: 2
                }
            ),
            "kind {kind:?}: {err:?}"
        );
        let err = simulate(&circuit)
            .backend(kind)
            .noise(&NoiseModel::uniform_depolarizing(&circuit, 0.01))
            .seed(42)
            .observable_expectation(&bad_ham)
            .unwrap_err();
        assert!(matches!(err, PrismError::InvalidQubit { index: 9, .. }));
    }
}

#[test]
fn prepared_terminal_shots_and_counts_match_simulate_across_bindings() {
    use prism_q::simulate;

    let mut template = circuits::hardware_efficient_ansatz(12, 2, SEED);
    let params = Parameters::all_rotations(&template);
    template.num_classical_bits = 12;
    for q in 0..12 {
        template.add_measure(q, q);
    }

    let points = vec![
        angles(params.num_slots(), 9101),
        vec![0.0; params.num_slots()],
        angles(params.num_slots(), 9102),
    ];
    for kind in [BackendKind::Auto, BackendKind::Statevector] {
        let mut prepared =
            PreparedCircuit::with_backend(template.clone(), params.clone(), kind.clone()).unwrap();
        for (idx, pt) in points.iter().enumerate() {
            let bound = params.bind(&template, pt).unwrap();
            let got_shots = prepared.shots(pt, 32, SEED + idx as u64).unwrap();
            let exp_shots = simulate(&bound)
                .backend(kind.clone())
                .seed(SEED + idx as u64)
                .shots(32)
                .unwrap();
            assert_eq!(got_shots.shots, exp_shots.shots, "kind={kind:?} idx={idx}");
            assert_eq!(
                got_shots.metadata.backend, exp_shots.metadata.backend,
                "kind={kind:?} idx={idx}"
            );

            let got_counts = prepared.sample_counts(pt, 64, SEED + idx as u64).unwrap();
            let exp_counts = simulate(&bound)
                .backend(kind.clone())
                .seed(SEED + idx as u64)
                .sample_counts(64)
                .unwrap();
            assert_eq!(
                got_counts.counts, exp_counts.counts,
                "kind={kind:?} idx={idx}"
            );
            assert_eq!(
                got_counts.metadata.backend, exp_counts.metadata.backend,
                "kind={kind:?} idx={idx}"
            );
        }

        // Batch calls reuse persistent workers and match single-point results.
        let batch_shots = prepared.shots_many(&points, 16, SEED).unwrap();
        let batch_counts = prepared.sample_counts_many(&points, 16, SEED).unwrap();
        for ((pt, got_s), got_c) in points.iter().zip(&batch_shots).zip(&batch_counts) {
            let exp_s = prepared.shots(pt, 16, SEED).unwrap();
            let exp_c = prepared.sample_counts(pt, 16, SEED).unwrap();
            assert_eq!(got_s.shots, exp_s.shots);
            assert_eq!(got_c.counts, exp_c.counts);
        }
    }
}

#[test]
fn prepared_real_statevector_auto_observable_reuses_held_route() {
    use prism_q::{ResolvedBackend, simulate};

    let n = 20;
    let mut b = CircuitBuilder::new(n);
    let mut slot = 0usize;
    for layer in 0..5 {
        for q in 0..n {
            b.ry(0.2 + 0.01 * layer as f64, q).param(slot);
            slot += 1;
        }
        for q in 0..n {
            b.cx(q, (q + 2 * layer + 1) % n);
        }
    }
    let (template, params) = b.build_parametric();
    let observable = PauliObservable::from_terms([
        (1.0, vec![PauliTerm::z(0), PauliTerm::z(n - 1)]),
        (-0.5, vec![PauliTerm::x(5)]),
    ])
    .unwrap();

    let mut prepared = PreparedCircuit::new(template.clone(), params.clone()).unwrap();
    for seed_off in 0..2u64 {
        let pt = angles(params.num_slots(), 9200 + seed_off);
        let bound = params.bind(&template, &pt).unwrap();
        let got = prepared
            .observable_expectation(&pt, &observable, SEED)
            .unwrap();
        let expected = simulate(&bound)
            .seed(SEED)
            .observable_expectation(&observable)
            .unwrap();
        assert_eq!(got.metadata.backend, ResolvedBackend::RealStatevector);
        assert_eq!(got.metadata.backend, expected.metadata.backend);
        assert!(
            (got.mean - expected.mean).abs() < 1e-12,
            "mean mismatch: {} vs {}",
            got.mean,
            expected.mean
        );
    }
}

#[test]
fn prepared_worker_pool_persists_across_repeated_15q_and_16q_batches() {
    for n in [15usize, 16] {
        let template = circuits::hardware_efficient_ansatz(n, 1, SEED);
        let params = Parameters::all_rotations(&template);
        let observable = energy(n);
        let mut prepared = PreparedCircuit::new(template, params.clone()).unwrap();
        let batch_a: Vec<Vec<f64>> = (0..4)
            .map(|i| angles(params.num_slots(), 9300 + i))
            .collect();
        let batch_b: Vec<Vec<f64>> = (0..3)
            .map(|i| angles(params.num_slots(), 9400 + i))
            .collect();

        for batch in [&batch_a, &batch_b] {
            let got = prepared
                .observable_expectation_many(batch, &observable, SEED)
                .unwrap();
            for (pt, res) in batch.iter().zip(&got) {
                let single = prepared
                    .observable_expectation(pt, &observable, SEED)
                    .unwrap();
                assert!((res.mean - single.mean).abs() < 1e-12);
            }
        }
    }
}
