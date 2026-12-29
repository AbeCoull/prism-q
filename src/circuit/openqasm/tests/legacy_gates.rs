//! Gates from the OpenQASM 2 `qelib1.inc` that are built in by name.

use super::*;

fn unitary_columns(source: &str) -> Vec<Vec<num_complex::Complex64>> {
    use crate::backend::Backend;
    use crate::backend::statevector::StatevectorBackend;

    let circuit = parse(source).unwrap_or_else(|e| panic!("`{source}`: {e}"));
    let dim = 1usize << circuit.num_qubits;
    (0..dim)
        .map(|col| {
            let mut basis = vec![num_complex::Complex64::new(0.0, 0.0); dim];
            basis[col] = num_complex::Complex64::new(1.0, 0.0);
            let mut sv = StatevectorBackend::new(42);
            sv.init_from_amplitudes(basis, 0).unwrap();
            sv.apply_instructions(&circuit.instructions).unwrap();
            sv.export_statevector().unwrap()
        })
        .collect()
}

const QELIB1_LEGACY_GATES: &str = r#"
    gate u0_ref(gamma) q { U(0,0,0) q; }
    gate cu1_ref(lambda) a,b { u1(lambda/2) a; cx a,b; u1(-lambda/2) b; cx a,b; u1(lambda/2) b; }
    gate cu3_ref(theta,phi,lambda) c,t {
        u1((lambda+phi)/2) c;
        u1((lambda-phi)/2) t;
        cx c,t;
        u3(-theta/2,0,-(phi+lambda)/2) t;
        cx c,t;
        u3(theta/2,phi,0) t;
    }
    gate c3sqrtx_ref a,b,c,d {
        h d; cu1_ref(pi/8) a,d; h d;
        cx a,b;
        h d; cu1_ref(-pi/8) b,d; h d;
        cx a,b;
        h d; cu1_ref(pi/8) b,d; h d;
        cx b,c;
        h d; cu1_ref(-pi/8) c,d; h d;
        cx a,c;
        h d; cu1_ref(pi/8) c,d; h d;
        cx b,c;
        h d; cu1_ref(-pi/8) c,d; h d;
        cx a,c;
        h d; cu1_ref(pi/8) c,d; h d;
    }
"#;

#[test]
fn qelib1_legacy_gates_match_their_qelib1_definitions() {
    let cases = [
        (2, "cu1(pi/2) q[0],q[1];", "cu1_ref(pi/2) q[0],q[1];"),
        (2, "cu1(-0.9) q[1],q[0];", "cu1_ref(-0.9) q[1],q[0];"),
        (
            2,
            "cu3(0.7,-1.3,2.1) q[0],q[1];",
            "cu3_ref(0.7,-1.3,2.1) q[0],q[1];",
        ),
        (
            2,
            "cu3(2.5,0.4,-0.8) q[1],q[0];",
            "cu3_ref(2.5,0.4,-0.8) q[1],q[0];",
        ),
        (1, "u0(0.4) q[0];", "u0_ref(0.4) q[0];"),
        (
            4,
            "c3sqrtx q[0],q[1],q[2],q[3];",
            "c3sqrtx_ref q[0],q[1],q[2],q[3];",
        ),
        (
            4,
            "c3sqrtx q[2],q[0],q[3],q[1];",
            "c3sqrtx_ref q[2],q[0],q[3],q[1];",
        ),
        (
            3,
            "ctrl @ cu3(0.7,-1.3,2.1) q[2],q[0],q[1];",
            "ctrl @ cu3_ref(0.7,-1.3,2.1) q[2],q[0],q[1];",
        ),
        (
            2,
            "inv @ cu3(0.7,-1.3,2.1) q[0],q[1];",
            "inv @ cu3_ref(0.7,-1.3,2.1) q[0],q[1];",
        ),
        (
            3,
            "ctrl @ cu1(1.1) q[2],q[0],q[1];",
            "ctrl @ cu1_ref(1.1) q[2],q[0],q[1];",
        ),
        (
            2,
            "ctrl @ u0(0.4) q[1],q[0];",
            "ctrl @ u0_ref(0.4) q[1],q[0];",
        ),
        (
            4,
            "inv @ c3sqrtx q[0],q[1],q[2],q[3];",
            "inv @ c3sqrtx_ref q[0],q[1],q[2],q[3];",
        ),
    ];
    for (width, call, reference) in cases {
        let program = |body: &str| {
            format!(
                "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[{width}];\n\
                 {QELIB1_LEGACY_GATES}\n{body}"
            )
        };
        let got = unitary_columns(&program(call));
        let want = unitary_columns(&program(reference));
        for (got, want) in got.iter().zip(&want) {
            crate::test_support::assert_amps_close(got, want, 1e-12);
        }
    }
}

#[test]
fn cu1_is_a_controlled_phase() {
    let c =
        parse("OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[2];\ncu1(pi/2) q[0],q[1];").unwrap();
    assert_eq!(c.instructions.len(), 1);
    let Instruction::Gate { gate, targets } = &c.instructions[0] else {
        panic!("expected a gate, got {:?}", c.instructions[0]);
    };
    assert_eq!(targets.as_slice(), &[0, 1]);
    let phase = gate.controlled_phase().expect("a controlled phase");
    assert!((phase - num_complex::Complex64::new(0.0, 1.0)).norm() < 1e-12);
}

/// The angle of the only gate in `source`, an `rx`.
fn rx_angle(source: &str) -> f64 {
    let circuit = parse(source).unwrap_or_else(|e| panic!("`{source}`: {e}"));
    match circuit.instructions.as_slice() {
        [
            Instruction::Gate {
                gate: Gate::Rx(angle),
                ..
            },
        ] => *angle,
        other => panic!("`{source}`: expected one rx, got {other:?}"),
    }
}

fn assert_angle(source: &str, expected: f64) {
    let angle = rx_angle(source);
    assert!(
        (angle - expected).abs() < 1e-12,
        "`{source}`: got {angle}, expected {expected}"
    );
}

// OpenQASM 2 has reals only, and `^` is a power binding tighter than a sign.
#[test]
fn a_version_2_angle_is_real_arithmetic() {
    use std::f64::consts::PI;
    for (angle, expected) in [
        ("1/2", 0.5),
        ("3/4*pi", 0.75 * PI),
        ("(1+1)/(2+2)", 0.5),
        ("7/2/2", 1.75),
        ("sin(1/2)", 0.5f64.sin()),
        ("ln(2)/3", 2.0f64.ln() / 3.0),
        ("2^3", 8.0),
        ("2^3^2", 512.0),
        ("2^-1", 0.5),
        ("-2^2", -4.0),
        ("2*3^2", 18.0),
        ("1/2^2", 0.25),
        ("pi^2/4", PI * PI / 4.0),
        ("3*pi/4", 0.75 * PI),
    ] {
        for version in ["2.0", "2"] {
            assert_angle(
                &format!("OPENQASM {version};\nqreg q[1];\nrx({angle}) q[0];"),
                expected,
            );
        }
    }
}

#[test]
fn a_version_2_gate_body_and_its_arguments_are_real_arithmetic() {
    assert_angle(
        "OPENQASM 2.0;\nqreg q[1];\ngate g(a) x { rx(a/2 + 1/2) x; }\ng(1/4) q[0];",
        0.625,
    );
    assert_angle(
        "OPENQASM 2.0;\nqreg q[1];\ngate g(a) x { rx(a^2) x; }\ng(3) q[0];",
        9.0,
    );
}

#[test]
fn a_version_3_angle_keeps_integer_division_and_exclusive_or() {
    for header in ["OPENQASM 3.0;\n", "OPENQASM 3;\n", ""] {
        for (angle, expected) in [("1/2", 0.0), ("7/2", 3.0), ("2^3", 1.0), ("2**3", 8.0)] {
            assert_angle(&format!("{header}qubit[1] q;\nrx({angle}) q[0];"), expected);
        }
    }
}

// Sizes, subscripts and subroutine arguments still count in whole numbers.
#[test]
fn a_version_2_header_leaves_integers_outside_angles_alone() {
    let circuit = parse("OPENQASM 2.0;\nqreg q[7/2];\nx q[3/2];").unwrap();
    assert_eq!(circuit.num_qubits, 3);
    assert!(matches!(
        &circuit.instructions[..],
        [Instruction::Gate { targets, .. }] if targets.as_slice() == [1]
    ));
    assert_angle(
        "OPENQASM 2.0;\nqreg q[1];\narray[float[64], 2] a = {0.25, 0.75};\nrx(a[3/2]/3) q[0];",
        0.25,
    );
    assert_angle(
        "OPENQASM 2.0;\nqreg q[1];\ndef f(int n, qubit a) { rx(n) a; }\nf(3, q[0]);",
        3.0,
    );
}

#[test]
fn a_version_2_angle_divided_by_zero_is_rejected() {
    assert!(matches!(
        parse("OPENQASM 2.0;\nqreg q[1];\nrx(1/0) q[0];"),
        Err(PrismError::Parse { line: 3, .. })
    ));
}
