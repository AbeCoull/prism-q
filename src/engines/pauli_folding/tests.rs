use std::collections::HashMap;
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

use num_complex::Complex64;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::*;
use crate::backend::Backend;
use crate::backend::statevector::StatevectorBackend;
use crate::circuit::SmallVec;
use crate::pauli::PauliTerm;
use crate::sim::clifford_register::{
    MAX_REGISTER_QUBITS, RegisterExpectations, SplitSampler, TerminalSampler, register_price,
};
use crate::sim::stabilizer_rank::{run_stabilizer_rank, run_stabilizer_rank_shots};
use crate::sim::{BackendKind, ResolvedBackend, simulate};
use crate::test_support::assert_close;

/// Synthesize a Clifford gate sequence equal to `prefix` (up to global phase) by
/// right-reducing its inverse tableau to the identity.
fn synthesize_clifford(prefix: &SignedCliffordPrefix) -> Vec<(Gate, Vec<usize>)> {
    let n = prefix.num_qubits();
    let mut tab = prefix.clone();
    let mut right_gates: Vec<(Gate, Vec<usize>)> = Vec::new();
    let apply = |tab: &mut SignedCliffordPrefix,
                 log: &mut Vec<(Gate, Vec<usize>)>,
                 gate: Gate,
                 targets: &[usize]| {
        tab.fold_right_state_gate(&gate, targets)
            .expect("Clifford folds into tableau");
        log.push((gate, targets.to_vec()));
    };

    for q in 0..n {
        for j in q..n {
            let has_x = (tab.inv_z[q].x[j >> 6] >> (j & 63)) & 1 == 1;
            let has_z = (tab.inv_z[q].z[j >> 6] >> (j & 63)) & 1 == 1;
            if has_x {
                if has_z {
                    apply(&mut tab, &mut right_gates, Gate::S, &[j]);
                }
                apply(&mut tab, &mut right_gates, Gate::H, &[j]);
            }
        }
        let pivot = (q..n)
            .find(|&j| (tab.inv_z[q].z[j >> 6] >> (j & 63)) & 1 == 1)
            .expect("inv_z row has nontrivial Z support");
        for j in (pivot + 1)..n {
            if (tab.inv_z[q].z[j >> 6] >> (j & 63)) & 1 == 1 {
                apply(&mut tab, &mut right_gates, Gate::Cx, &[j, pivot]);
            }
        }
        if pivot != q {
            apply(&mut tab, &mut right_gates, Gate::Cx, &[pivot, q]);
            apply(&mut tab, &mut right_gates, Gate::Cx, &[q, pivot]);
            apply(&mut tab, &mut right_gates, Gate::Cx, &[pivot, q]);
        }
        if tab.inv_z[q].phase4 == 2 {
            apply(&mut tab, &mut right_gates, Gate::X, &[q]);
        }

        for j in (q + 1)..n {
            let has_x = (tab.inv_x[q].x[j >> 6] >> (j & 63)) & 1 == 1;
            let has_z = (tab.inv_x[q].z[j >> 6] >> (j & 63)) & 1 == 1;
            match (has_x, has_z) {
                (false, false) => {}
                (true, false) => apply(&mut tab, &mut right_gates, Gate::Cx, &[q, j]),
                (false, true) => apply(&mut tab, &mut right_gates, Gate::Cz, &[q, j]),
                (true, true) => {
                    apply(&mut tab, &mut right_gates, Gate::S, &[j]);
                    apply(&mut tab, &mut right_gates, Gate::Cx, &[q, j]);
                    apply(&mut tab, &mut right_gates, Gate::Sdg, &[j]);
                }
            }
        }
        if (tab.inv_x[q].z[q >> 6] >> (q & 63)) & 1 == 1 {
            apply(&mut tab, &mut right_gates, Gate::S, &[q]);
        }
        if tab.inv_x[q].phase4 == 2 {
            apply(&mut tab, &mut right_gates, Gate::Z, &[q]);
        }
    }

    // `prefix * V_0 * ... * V_{L-1} = I` implies `prefix = V_{L-1}^dag * ... * V_0^dag`,
    // so applying `V_0^dag` first and `V_{L-1}^dag` last reproduces `prefix`.
    right_gates
        .into_iter()
        .map(|(gate, targets)| {
            let inv = match gate {
                Gate::S => Gate::Sdg,
                Gate::Sdg => Gate::S,
                other => other,
            };
            (inv, targets)
        })
        .collect()
}

/// Evolve `|0...0>` through a [`FoldedCliffordFrame`] to a dense statevector (for small `n`).
fn folded_statevector(frame: &FoldedCliffordFrame) -> Vec<Complex64> {
    let n = frame.prefix.num_qubits();
    assert!(n <= 18, "dense test verification limited to n <= 18");
    let mut amps = vec![Complex64::new(0.0, 0.0); 1usize << n];
    amps[0] = Complex64::new(1.0, 0.0);
    for gadget in &frame.gadgets {
        let x = gadget.pauli.x[0] as usize;
        let z = gadget.pauli.z[0] as usize;
        let quarter = (u32::from(gadget.pauli.phase4) + (x & z).count_ones()) & 3;
        let (sin, cos) = gadget.half_angle().sin_cos();
        let coeff = Complex64::new(0.0, -sin) * Complex64::i().powu(quarter);
        let sign = |b: usize| {
            if (b & z).count_ones() & 1 == 1 {
                -coeff
            } else {
                coeff
            }
        };
        if x == 0 {
            for (b, amp) in amps.iter_mut().enumerate() {
                *amp *= cos + sign(b);
            }
        } else {
            let low = x & x.wrapping_neg();
            for b in 0..amps.len() {
                if b & low != 0 {
                    continue;
                }
                let b2 = b ^ x;
                let (a, a2) = (amps[b], amps[b2]);
                amps[b] = a * cos + sign(b2) * a2;
                amps[b2] = a2 * cos + sign(b) * a;
            }
        }
    }

    let mut sv = StatevectorBackend::new(42);
    sv.init_from_amplitudes(amps, 0).unwrap();
    for (gate, targets) in synthesize_clifford(&frame.prefix) {
        sv.apply(&Instruction::Gate {
            gate,
            targets: SmallVec::from_slice(&targets),
        })
        .unwrap();
    }
    sv.state_vector().to_vec()
}

fn reference_statevector(circuit: &Circuit) -> Vec<Complex64> {
    let stripped = circuit.without_measurements();
    let mut sv = StatevectorBackend::new(42);
    sv.init(stripped.num_qubits, 0).unwrap();
    for inst in &stripped.instructions {
        sv.apply(inst).unwrap();
    }
    sv.state_vector().to_vec()
}

fn assert_folded_matches_statevector(label: &str, circuit: &Circuit, tol: f64) {
    let frame = FoldedCliffordFrame::fold(circuit).unwrap();
    let got = folded_statevector(&frame);
    let want = reference_statevector(circuit);
    let overlap: Complex64 = got.iter().zip(&want).map(|(a, b)| a.conj() * b).sum();
    let fidelity = overlap.norm_sqr();
    assert!(
        (1.0 - fidelity).abs() < tol,
        "{label}: |1 - fidelity| = {:.3e} (tol {tol:.1e})",
        (1.0 - fidelity).abs()
    );
    let got_probs: Vec<f64> = got.iter().map(|a| a.norm_sqr()).collect();
    let want_probs: Vec<f64> = want.iter().map(|a| a.norm_sqr()).collect();
    assert_close(label, &got_probs, &want_probs, tol);
}

/// Append a standard 7-T Clifford+T Toffoli gate on `(a, b, c)`.
fn add_ccx_ct(circuit: &mut Circuit, a: usize, b: usize, c: usize) {
    circuit.add_gate(Gate::H, &[c]);
    circuit.add_gate(Gate::Cx, &[b, c]);
    circuit.add_gate(Gate::Tdg, &[c]);
    circuit.add_gate(Gate::Cx, &[a, c]);
    circuit.add_gate(Gate::T, &[c]);
    circuit.add_gate(Gate::Cx, &[b, c]);
    circuit.add_gate(Gate::Tdg, &[c]);
    circuit.add_gate(Gate::Cx, &[a, c]);
    circuit.add_gate(Gate::T, &[b]);
    circuit.add_gate(Gate::T, &[c]);
    circuit.add_gate(Gate::H, &[c]);
    circuit.add_gate(Gate::Cx, &[a, b]);
    circuit.add_gate(Gate::T, &[a]);
    circuit.add_gate(Gate::Tdg, &[b]);
    circuit.add_gate(Gate::Cx, &[a, b]);
}

/// Compute-uncompute Toffoli V-ladder on `n = 2*stages + 2` qubits (`2*stages` CCX gates,
/// `14*stages` T/Tdg gates), matching standard multi-controlled-X ancilla ladders.
fn toffoli_ladder(n: usize) -> Circuit {
    assert!(n >= 4 && n.is_multiple_of(2));
    let stages = (n - 2) / 2;
    let mut c = Circuit::new(n, n);
    for q in 0..n - 1 {
        c.add_gate(Gate::H, &[q]);
    }
    for i in 0..stages {
        add_ccx_ct(&mut c, 2 * i, 2 * i + 1, 2 * i + 2);
    }
    c.add_gate(Gate::Cx, &[2 * stages, 2 * stages + 1]);
    for i in (0..stages).rev() {
        add_ccx_ct(&mut c, 2 * i, 2 * i + 1, 2 * i + 2);
    }
    c.measure_all();
    c
}

/// Cuccaro ripple-carry adder on `bits` bits (`2*bits + 2` qubits, `2*bits` CCX gates).
fn cuccaro_adder(bits: usize) -> Circuit {
    let n = 2 * bits + 2;
    let mut c = Circuit::new(n, n);
    // Put input registers in superposition while keeping carry ancilla `0` in `|0>`.
    for i in 0..bits {
        c.add_gate(Gate::H, &[1 + 2 * i]);
        c.add_gate(Gate::H, &[2 + 2 * i]);
    }
    let maj = |c: &mut Circuit, x: usize, y: usize, z: usize| {
        c.add_gate(Gate::Cx, &[z, y]);
        c.add_gate(Gate::Cx, &[z, x]);
        add_ccx_ct(c, x, y, z);
    };
    let uma = |c: &mut Circuit, x: usize, y: usize, z: usize| {
        add_ccx_ct(c, x, y, z);
        c.add_gate(Gate::Cx, &[z, x]);
        c.add_gate(Gate::Cx, &[x, y]);
    };
    // Qubit layout: 0 = c_in, (2i+1) = b_i, (2i+2) = a_i, (2*bits+1) = c_out.
    maj(&mut c, 0, 1, 2);
    for i in 1..bits {
        maj(&mut c, 2 * i, 2 * i + 1, 2 * i + 2);
    }
    c.add_gate(Gate::Cx, &[2 * bits, 2 * bits + 1]);
    for i in (1..bits).rev() {
        uma(&mut c, 2 * i, 2 * i + 1, 2 * i + 2);
    }
    uma(&mut c, 0, 1, 2);
    c.measure_all();
    c
}

/// Banded QFT-like Clifford+T circuit using controlled-S/Sdg (3 T/Tdg gates each)
/// across distance up to 6 plus H layers.
fn qft_like_ct(n: usize) -> Circuit {
    let mut c = Circuit::new(n, n);
    for q in 0..n {
        c.add_gate(Gate::H, &[q]);
    }
    for i in 0..n {
        c.add_gate(Gate::H, &[i]);
        for j in (i + 1)..(i + 7).min(n) {
            if (j - i) % 2 == 1 {
                c.add_gate(Gate::T, &[i]);
                c.add_gate(Gate::T, &[j]);
                c.add_gate(Gate::Cx, &[i, j]);
                c.add_gate(Gate::Tdg, &[j]);
                c.add_gate(Gate::Cx, &[i, j]);
            } else {
                c.add_gate(Gate::Tdg, &[i]);
                c.add_gate(Gate::Tdg, &[j]);
                c.add_gate(Gate::Cx, &[i, j]);
                c.add_gate(Gate::T, &[j]);
                c.add_gate(Gate::Cx, &[i, j]);
            }
        }
    }
    c.measure_all();
    c
}

/// QAOA Trotter circuit with arbitrary continuous `Rzz`/`Rz`/`Rx` angles and repeated
/// commuting cost layers.
fn qaoa_trotter(n: usize, layers: usize) -> Circuit {
    let mut c = Circuit::new(n, n);
    for q in 0..n {
        c.add_gate(Gate::H, &[q]);
    }
    for l in 0..layers {
        let gamma = 0.23 * (l + 1) as f64;
        let beta = 0.17 * (l + 1) as f64;
        for q in 0..n - 1 {
            c.add_gate(Gate::Rzz(gamma), &[q, q + 1]);
            // Second commuting term on the same edge folds with the first.
            c.add_gate(Gate::Rzz(0.11), &[q, q + 1]);
        }
        for q in 0..n {
            c.add_gate(Gate::Rz(0.19), &[q]);
            c.add_gate(Gate::Rz(-0.19), &[q]);
        }
        for q in 0..n {
            c.add_gate(Gate::Rx(beta), &[q]);
        }
    }
    c.measure_all();
    c
}

/// Triangular 6.6.6 color-code layout for odd distance `d` (`d=3`: 7 data, 3 faces -> 13q;
/// `d=5`: 19 data, 9 faces -> 37q).
fn color_code_faces(d: usize) -> (usize, Vec<Vec<usize>>) {
    let bound = (9 * d as i64 + 1) / 2;
    let span = 3 * d as i64;
    let mut vertices = Vec::new();
    for a in -span..=span {
        for b in -span..=span {
            let up = (
                (3 * a + 1, 3 * b + 1),
                [((a, b), 0), ((a + 1, b), 2), ((a, b + 1), 4)],
            );
            let down = (
                (3 * a + 2, 3 * b + 2),
                [((a + 1, b), 1), ((a + 1, b + 1), 3), ((a, b + 1), 5)],
            );
            for (sum, corners) in [up, down] {
                let (sa, sb) = sum;
                if sa >= sb && sa + 2 * sb >= 1 && 2 * sa + sb <= bound {
                    vertices.push((sum, corners));
                }
            }
        }
    }
    vertices.sort_by_key(|&((sa, sb), _)| (sb, sa));
    let mut faces: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    for (qubit, (_, corners)) in vertices.iter().enumerate() {
        for &(centre, _) in corners {
            faces.entry(centre).or_default().push(qubit);
        }
    }
    let mut faces: Vec<((i64, i64), Vec<usize>)> =
        faces.into_iter().filter(|(_, qs)| qs.len() >= 4).collect();
    faces.sort_by_key(|&((a, b), _)| (b, a));
    (
        vertices.len(),
        faces.into_iter().map(|(_, qs)| qs).collect(),
    )
}

/// Distance-`d` triangular color-code circuit with `rounds` unitary X/Z stabilizer
/// extraction rounds interleaved with transversal T on every data qubit.
fn ic_color_code_t(distance: usize, rounds: usize) -> Circuit {
    let (num_data, faces) = color_code_faces(distance);
    let num_faces = faces.len();
    let n = num_data + 2 * num_faces;
    let mut c = Circuit::new(n, n);
    for q in 0..num_data {
        c.add_gate(Gate::H, &[q]);
    }
    for _ in 0..rounds {
        for (f, data) in faces.iter().enumerate() {
            let x_anc = num_data + f;
            c.add_gate(Gate::H, &[x_anc]);
            for &d in data {
                c.add_gate(Gate::Cx, &[x_anc, d]);
            }
            c.add_gate(Gate::H, &[x_anc]);
        }
        for (f, data) in faces.iter().enumerate() {
            let z_anc = num_data + num_faces + f;
            for &d in data {
                c.add_gate(Gate::Cx, &[d, z_anc]);
            }
        }
        for q in 0..num_data {
            c.add_gate(Gate::T, &[q]);
        }
    }
    c.measure_all();
    c
}

/// Unfolded Clifford-register width (for verifying `k_orig -> k_eff` compression).
fn unfolded_register_width(circuit: &Circuit) -> usize {
    let n = circuit.num_qubits;
    let mut prefix = SignedCliffordPrefix::identity(n);
    let mut slot: Vec<Option<usize>> = vec![None; n];
    let mut width = 0usize;
    for inst in &circuit.instructions {
        let Instruction::Gate { gate, targets } = inst else {
            continue;
        };
        if matches!(gate, Gate::T | Gate::Tdg) {
            let p = prefix.conjugate_z(targets[0]);
            if let Some(anchor) =
                (0..n).find(|&j| slot[j].is_none() && (p.x[j >> 6] >> (j & 63)) & 1 == 1)
            {
                for (i, s) in slot.iter().enumerate() {
                    if i != anchor && s.is_none() && (p.x[i >> 6] >> (i & 63)) & 1 == 1 {
                        prefix
                            .fold_right_state_gate(&Gate::Cx, &[anchor, i])
                            .unwrap();
                    }
                }
                slot[anchor] = Some(width);
                width += 1;
            }
        } else {
            prefix.apply_state_gate(gate, targets).unwrap();
        }
    }
    width
}

#[test]
fn edge_cases_merge_absorb_cancel_zero_eliminate_and_respect_barriers() {
    // 1. Sign flip via X conjugation: H(0); T(0); Z(0); T(0); Z(0) => X_0 (+pi/4) + (-X_0) (+pi/4) = 0.
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::T, &[0]);
    c.add_gate(Gate::Z, &[0]);
    c.add_gate(Gate::T, &[0]);
    c.add_gate(Gate::Z, &[0]);
    c.add_gate(Gate::H, &[0]);
    let frame = FoldedCliffordFrame::fold(&c).unwrap();
    assert_eq!(frame.gadgets.len(), 0);
    assert_eq!(frame.merged_count, 1);
    assert_folded_matches_statevector("sign flip cancellation", &c, 1e-13);

    // 2. pi/2 Clifford absorption: T + T = S, and multi-qubit PauliRot(pi/4) + PauliRot(pi/4).
    let mut c = Circuit::new(3, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::T, &[1]);
    c.add_gate(Gate::T, &[1]);
    c.add_gate(Gate::H, &[2]);
    c.add_pauli_rotation(
        FRAC_PI_4,
        &[PauliTerm::x(0), PauliTerm::y(1), PauliTerm::z(2)],
    );
    c.add_pauli_rotation(
        FRAC_PI_4,
        &[PauliTerm::x(0), PauliTerm::y(1), PauliTerm::z(2)],
    );
    let frame = FoldedCliffordFrame::fold(&c).unwrap();
    assert_eq!(frame.gadgets.len(), 0);
    assert_eq!(frame.clifford_absorbed_count, 2);
    assert_folded_matches_statevector("pi/2 Clifford absorption", &c, 1e-13);

    // 3. pi Pauli absorption: 3*pi/4 + pi/4 = pi, and Rz(pi/2) + Rz(pi/2) = Z.
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::H, &[1]);
    c.add_gate(Gate::Rz(3.0 * FRAC_PI_4), &[0]);
    c.add_gate(Gate::T, &[0]);
    c.add_gate(Gate::Rzz(FRAC_PI_2), &[0, 1]);
    c.add_gate(Gate::Rzz(FRAC_PI_2), &[0, 1]);
    let frame = FoldedCliffordFrame::fold(&c).unwrap();
    assert_eq!(frame.gadgets.len(), 0);
    assert_folded_matches_statevector("pi Pauli absorption", &c, 1e-13);

    // 4. 3*pi/2 Clifford absorption: Tdg + Tdg = Sdg, and 2*pi full cancellation: 8*T = I.
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Tdg, &[0]);
    c.add_gate(Gate::Tdg, &[0]);
    c.add_gate(Gate::H, &[1]);
    for _ in 0..8 {
        c.add_gate(Gate::T, &[1]);
    }
    let frame = FoldedCliffordFrame::fold(&c).unwrap();
    assert_eq!(frame.gadgets.len(), 0);
    assert_folded_matches_statevector("3pi/2 absorption and 2pi cancel", &c, 1e-13);

    // 5. Right-boundary |0> Z-only elimination (including commuting past an earlier gadget).
    let mut c = Circuit::new(3, 0);
    c.add_gate(Gate::T, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::T, &[1]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::H, &[2]);
    c.add_gate(Gate::T, &[2]);
    // Pure Z on qubit 0 commutes past X_2 and reaches |0>.
    c.add_gate(Gate::Tdg, &[0]);
    let frame = FoldedCliffordFrame::fold(&c).unwrap();
    assert_eq!(frame.gadgets.len(), 1);
    assert_eq!(frame.zero_eliminated_count, 3);
    assert_folded_matches_statevector("|0> Z-only elimination", &c, 1e-13);

    // 6. Non-commuting barrier prevents invalid merge: H T H T H Tdg.
    let mut c = Circuit::new(1, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::T, &[0]); // X_0
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::T, &[0]); // Z_0 (anticommutes with X_0)
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Tdg, &[0]); // X_0 (blocked by Z_0, must NOT cancel first X_0)
    let frame = FoldedCliffordFrame::fold(&c).unwrap();
    assert_eq!(frame.gadgets.len(), 3);
    assert_eq!(frame.merged_count, 0);
    assert_folded_matches_statevector("non-commuting barrier", &c, 1e-13);
}

#[test]
fn complete_collapse_to_zero_gadgets_works_across_all_register_engines() {
    let mut c = Circuit::new(4, 4);
    for q in 0..4 {
        c.add_gate(Gate::H, &[q]);
    }
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::T, &[1]);
    c.add_gate(Gate::Cx, &[2, 3]);
    c.add_gate(Gate::T, &[1]); // merges with first T(1) into Clifford
    c.add_gate(Gate::H, &[2]);
    c.add_gate(Gate::T, &[3]);
    c.add_gate(Gate::Tdg, &[3]); // cancels to identity
    c.add_gate(Gate::Cx, &[1, 2]);
    c.add_gate(Gate::H, &[0]);
    let unitary = c.clone();
    c.measure_all();

    let frame = FoldedCliffordFrame::fold_clifford_t(&c).unwrap();
    assert_eq!(frame.gadgets.len(), 0);

    // TerminalSampler / run_stabilizer_rank exact probabilities.
    let want_probs = simulate(&unitary)
        .backend(BackendKind::Statevector)
        .seed(42)
        .run()
        .unwrap()
        .probabilities
        .unwrap()
        .to_vec();
    let sr = run_stabilizer_rank(&unitary, 42).unwrap();
    assert_eq!(sr.num_terms, 1);
    assert_close("zero-gadget probs", &sr.probabilities, &want_probs, 1e-13);

    // SplitSampler exact distribution and shots.
    let split = SplitSampler::compile(&c).unwrap().unwrap();
    assert_close(
        "zero-gadget split",
        &split.distribution(),
        &want_probs,
        1e-13,
    );
    let shots = run_stabilizer_rank_shots(&c, 64, 42).unwrap();
    assert_eq!(shots.shots.len(), 64);

    // RegisterExpectations exact values.
    let observables = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::x(1), PauliTerm::z(2)],
        vec![PauliTerm::y(0), PauliTerm::y(3)],
    ];
    let want_exp = simulate(&unitary)
        .backend(BackendKind::Statevector)
        .seed(42)
        .expectation_values(&observables)
        .unwrap();
    let got_exp = RegisterExpectations::plan(&unitary, &observables)
        .unwrap()
        .values();
    assert_close("zero-gadget expectations", &got_exp, &want_exp, 1e-13);
}

#[test]
fn exact_equivalence_on_structured_circuits() {
    // 10q Toffoli ladder (exact statevector check)
    let toff10 = toffoli_ladder(10);
    assert_folded_matches_statevector("toffoli_ladder_10q", &toff10, 1e-13);

    // 4-bit (10q) Cuccaro adder (exact statevector check)
    let add10 = cuccaro_adder(4);
    assert_folded_matches_statevector("cuccaro_adder_4b_10q", &add10, 1e-13);

    // 10q QFT-like Clifford+T (exact statevector check)
    let qft10 = qft_like_ct(10);
    assert_folded_matches_statevector("qft_like_ct_10q", &qft10, 1e-13);

    // 10q QAOA Trotter with continuous Rzz/Rz/Rx angles (exact statevector check)
    let qaoa10 = qaoa_trotter(10, 2);
    let qaoa_frame = FoldedCliffordFrame::fold(&qaoa10).unwrap();
    assert!(
        qaoa_frame.gadgets.len() < qaoa_frame.original_rotations,
        "expected QAOA folding reduction"
    );
    assert_folded_matches_statevector("qaoa_trotter_10q_l2", &qaoa10, 1e-13);

    // 13q ic-d3-t color code (exact statevector + SplitSampler + expectations check)
    let ic3 = ic_color_code_t(3, 5);
    assert_folded_matches_statevector("ic_d3_t_13q", &ic3, 1e-13);
    let ic3_unitary = ic3.without_measurements();
    let ic3_want_probs = simulate(&ic3_unitary)
        .backend(BackendKind::Statevector)
        .seed(42)
        .run()
        .unwrap()
        .probabilities
        .unwrap()
        .to_vec();
    let ic3_sampler = TerminalSampler::compile_every_qubit(&ic3, MAX_REGISTER_QUBITS)
        .unwrap()
        .unwrap();
    assert_close(
        "ic_d3_t probs",
        &ic3_sampler.distribution(),
        &ic3_want_probs,
        1e-13,
    );
    let ic3_split = SplitSampler::compile(&ic3).unwrap().unwrap();
    assert_close(
        "ic_d3_t split",
        &ic3_split.distribution(),
        &ic3_want_probs,
        1e-13,
    );
    let obs = vec![
        vec![PauliTerm::z(0)],
        vec![
            PauliTerm::x(0),
            PauliTerm::x(1),
            PauliTerm::x(2),
            PauliTerm::x(3),
        ],
        vec![PauliTerm::z(7), PauliTerm::z(10)],
    ];
    let want_exp = simulate(&ic3_unitary)
        .backend(BackendKind::Statevector)
        .seed(42)
        .expectation_values(&obs)
        .unwrap();
    let got_exp = RegisterExpectations::plan(&ic3_unitary, &obs)
        .unwrap()
        .values();
    assert_close("ic_d3_t expectations", &got_exp, &want_exp, 1e-13);
}

#[test]
fn compression_ratios_and_ic_d5_t_split_sampler_admission() {
    // Toffoli ladder: >= 40% T reduction at 16q and 32q.
    for n in [16usize, 32] {
        let c = toffoli_ladder(n);
        let frame = FoldedCliffordFrame::fold_clifford_t(&c).unwrap();
        let red = 1.0 - (frame.gadgets.len() as f64 / frame.original_rotations as f64);
        assert!(
            red >= 0.40,
            "toffoli_ladder_{n}q: t {} -> {} ({:.1}% < 40%)",
            frame.original_rotations,
            frame.gadgets.len(),
            100.0 * red
        );
    }

    // Cuccaro adder: >= 40% T reduction at 7b (16q) and 15b (32q).
    for bits in [7usize, 15] {
        let c = cuccaro_adder(bits);
        let frame = FoldedCliffordFrame::fold_clifford_t(&c).unwrap();
        let red = 1.0 - (frame.gadgets.len() as f64 / frame.original_rotations as f64);
        assert!(
            red >= 0.40,
            "cuccaro_adder_{bits}b: t {} -> {} ({:.1}% < 40%)",
            frame.original_rotations,
            frame.gadgets.len(),
            100.0 * red
        );
    }

    // QFT-like Clifford+T: >= 50% T reduction at 16q and 32q.
    for n in [16usize, 32] {
        let c = qft_like_ct(n);
        let frame = FoldedCliffordFrame::fold_clifford_t(&c).unwrap();
        let red = 1.0 - (frame.gadgets.len() as f64 / frame.original_rotations as f64);
        assert!(
            red >= 0.50,
            "qft_like_ct_{n}q: t {} -> {} ({:.1}% < 50%)",
            frame.original_rotations,
            frame.gadgets.len(),
            100.0 * red
        );
    }

    // ic-d3-t (13q): t 35 -> 7 (80%), k 10 -> 7.
    let ic3 = ic_color_code_t(3, 5);
    assert_eq!(ic3.num_qubits, 13);
    let ic3_frame = FoldedCliffordFrame::fold_clifford_t(&ic3).unwrap();
    assert_eq!(ic3_frame.original_rotations, 35);
    assert_eq!(ic3_frame.gadgets.len(), 7);
    assert_eq!(unfolded_register_width(&ic3), 10);
    let (k3_eff, _) = register_price(&ic3, MAX_REGISTER_QUBITS).unwrap().unwrap();
    assert_eq!(k3_eff, 7);

    // ic-d5-t (37q): t 95 -> 19 (80%), k 28 -> 19 <= 20, accepted by SplitSampler and Auto.
    let ic5 = ic_color_code_t(5, 5);
    assert_eq!(ic5.num_qubits, 37);
    let ic5_frame = FoldedCliffordFrame::fold_clifford_t(&ic5).unwrap();
    assert_eq!(ic5_frame.original_rotations, 95);
    assert_eq!(ic5_frame.gadgets.len(), 19);
    assert_eq!(unfolded_register_width(&ic5), 28);
    let (k5_eff, _) = register_price(&ic5, MAX_REGISTER_QUBITS).unwrap().unwrap();
    assert_eq!(k5_eff, 19);
    assert!(k5_eff <= MAX_REGISTER_QUBITS);

    let sampler = SplitSampler::compile(&ic5)
        .unwrap()
        .expect("folded ic-d5-t fits inside SplitSampler");
    let shots = sampler.sample(32, 42);
    assert_eq!(shots.len(), 32);
    assert!(shots.iter().all(|s| s.len() == 37));

    let auto_shots = simulate(&ic5)
        .backend(BackendKind::Auto)
        .seed(42)
        .shots(32)
        .unwrap();
    assert_eq!(auto_shots.metadata.backend, ResolvedBackend::StabilizerRank);
    assert_eq!(auto_shots.shots.len(), 32);
}

#[test]
fn random_clifford_plus_general_rotations_match_statevector() {
    let cliffords_1q = [
        Gate::H,
        Gate::S,
        Gate::Sdg,
        Gate::SX,
        Gate::SXdg,
        Gate::X,
        Gate::Y,
        Gate::Z,
    ];
    let axes = [PauliAxis::X, PauliAxis::Y, PauliAxis::Z];
    for seed in 0..30u64 {
        let mut rng = ChaCha8Rng::seed_from_u64(7000 + seed);
        let n = 3 + (seed as usize % 5);
        let mut c = Circuit::new(n, 0);
        for _ in 0..(20 + 4 * n) {
            match rng.random_range(0..10) {
                0..=3 => {
                    let g = cliffords_1q[rng.random_range(0..cliffords_1q.len())].clone();
                    c.add_gate(g, &[rng.random_range(0..n)]);
                }
                4..=5 => {
                    let a = rng.random_range(0..n);
                    let b = (a + rng.random_range(1..n)) % n;
                    let g = [Gate::Cx, Gate::Cz, Gate::Swap][rng.random_range(0..3)].clone();
                    c.add_gate(g, &[a, b]);
                }
                6 => {
                    let g = if rng.random_bool(0.5) {
                        Gate::T
                    } else {
                        Gate::Tdg
                    };
                    c.add_gate(g, &[rng.random_range(0..n)]);
                }
                7 => {
                    let angle = if rng.random_bool(0.4) {
                        (rng.random_range(-4..=4) as f64) * FRAC_PI_4
                    } else {
                        rng.random_range(-PI..PI)
                    };
                    let q = rng.random_range(0..n);
                    match rng.random_range(0..4) {
                        0 => c.add_gate(Gate::Rz(angle), &[q]),
                        1 => c.add_gate(Gate::P(angle), &[q]),
                        2 => c.add_gate(Gate::Rx(angle), &[q]),
                        _ => c.add_gate(Gate::Ry(angle), &[q]),
                    }
                }
                8 => {
                    let a = rng.random_range(0..n);
                    let b = (a + rng.random_range(1..n)) % n;
                    let angle = rng.random_range(-PI..PI);
                    c.add_gate(Gate::Rzz(angle), &[a, b]);
                }
                _ => {
                    let a = rng.random_range(0..n);
                    let b = (a + rng.random_range(1..n)) % n;
                    let factors = [
                        PauliTerm::new(a, axes[rng.random_range(0..3)]),
                        PauliTerm::new(b, axes[rng.random_range(0..3)]),
                    ];
                    let angle = if rng.random_bool(0.4) {
                        FRAC_PI_2
                    } else {
                        rng.random_range(-PI..PI)
                    };
                    c.add_pauli_rotation(angle, &factors);
                }
            }
        }
        assert_folded_matches_statevector(&format!("random general seed {seed}"), &c, 1e-13);
    }
}

#[test]
fn multi_word_folding_above_64_qubits() {
    let n = 80;
    let mut c = Circuit::new(n, n);
    // Z-only on qubit 70 reaches |0> and is eliminated.
    c.add_gate(Gate::T, &[70]);
    // Pair across word 0 (qubit 5) and word 1 (qubit 72) merges into Clifford S/CZ.
    c.add_gate(Gate::H, &[5]);
    c.add_gate(Gate::H, &[72]);
    c.add_gate(Gate::Cx, &[5, 72]);
    c.add_gate(Gate::T, &[72]);
    c.add_gate(Gate::T, &[72]);
    // Surviving single T on qubit 75.
    c.add_gate(Gate::H, &[75]);
    c.add_gate(Gate::T, &[75]);
    // Cancelling pair on qubit 75 separated by a commuting gadget on qubit 10.
    c.add_gate(Gate::H, &[10]);
    c.add_gate(Gate::T, &[10]);
    c.add_gate(Gate::Tdg, &[75]);
    c.measure_all();

    let frame = FoldedCliffordFrame::fold_clifford_t(&c).unwrap();
    assert_eq!(frame.zero_eliminated_count, 1);
    assert_eq!(frame.clifford_absorbed_count, 1);
    assert_eq!(frame.gadgets.len(), 1);
    assert_eq!(frame.gadgets[0].pauli.x[0], 1u64 << 10);
    assert_eq!(frame.gadgets[0].pauli.x[1], 0);

    // SplitSampler handles the 80-qubit circuit with 1 surviving anchor cleanly.
    let sampler = SplitSampler::compile(&c).unwrap().unwrap();
    let shots = sampler.sample(32, 42);
    assert_eq!(shots.len(), 32);
    assert!(shots.iter().all(|s| s.len() == n));
}

#[test]
fn seeded_shots_on_folded_circuits_match_statevector_and_are_deterministic() {
    for (label, circuit) in [
        ("toffoli_ladder_6q", toffoli_ladder(6)),
        ("cuccaro_adder_2b_6q", cuccaro_adder(2)),
        ("qft_like_ct_6q", qft_like_ct(6)),
    ] {
        let want = simulate(&circuit.without_measurements())
            .backend(BackendKind::Statevector)
            .seed(42)
            .run()
            .unwrap()
            .probabilities
            .unwrap()
            .to_vec();
        let num_shots = 16_000;
        let run1 = run_stabilizer_rank_shots(&circuit, num_shots, 42).unwrap();
        let run2 = run_stabilizer_rank_shots(&circuit, num_shots, 42).unwrap();
        assert_eq!(run1.shots, run2.shots, "{label}: seeded shots differ");

        let mut empirical = vec![0.0f64; 1 << circuit.num_qubits];
        for shot in &run1.shots {
            let idx = shot
                .iter()
                .enumerate()
                .fold(0usize, |acc, (b, &bit)| acc | (usize::from(bit) << b));
            empirical[idx] += 1.0 / num_shots as f64;
        }
        let tvd: f64 = 0.5
            * empirical
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .sum::<f64>();
        assert!(tvd < 0.03, "{label}: TVD {tvd:.4} too large");
    }
}
