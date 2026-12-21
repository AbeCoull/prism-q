//! Kani proofs and unit tests for gate fusion cancellation, reordering, and RZZ invariants.

#[cfg(test)]
use std::borrow::Cow;

#[cfg(test)]
use super::super::Circuit;
use super::super::Instruction;
#[cfg(test)]
use super::super::replay::Tracer;
#[cfg(test)]
use super::passes_1q::{cancel_self_inverse_pairs, reorder_1q_gates};
use super::passes_1q::{clear_pending, is_cancelling_pair};
use super::passes_2q::same_unordered_pair;
#[cfg(test)]
use super::rzz::fuse_rzz;
use crate::gates::Gate;

fn discrete_2q_inst(kind: u8, q0: usize, q1: usize) -> Instruction {
    let gate = match kind % 4 {
        0 => Gate::Cx,
        1 => Gate::Cz,
        2 => Gate::Swap,
        _ => Gate::Rzz(0.5),
    };
    Instruction::Gate {
        gate,
        targets: smallvec::smallvec![q0, q1],
    }
}

fn check_cancelling_pair_invariants(k1: u8, a0: usize, a1: usize, k2: u8, b0: usize, b1: usize) {
    let i1 = discrete_2q_inst(k1, a0, a1);
    let i2 = discrete_2q_inst(k2, b0, b1);
    let c12 = is_cancelling_pair(&i1, &i2);
    let c21 = is_cancelling_pair(&i2, &i1);
    assert_eq!(c12, c21);

    if c12 {
        assert_eq!(k1 % 4, k2 % 4);
        match k1 % 4 {
            0 => assert_eq!((a0, a1), (b0, b1)),
            1 | 2 => assert!(same_unordered_pair(a0, a1, b0, b1)),
            _ => panic!("non-self-inverse gate must not cancel"),
        }
    }
}

fn check_same_unordered_pair_equiv(
    a0: usize,
    a1: usize,
    b0: usize,
    b1: usize,
    c0: usize,
    c1: usize,
) {
    assert!(same_unordered_pair(a0, a1, a0, a1));
    assert!(same_unordered_pair(a0, a1, a1, a0));
    assert_eq!(
        same_unordered_pair(a0, a1, b0, b1),
        same_unordered_pair(b0, b1, a0, a1)
    );
    if same_unordered_pair(a0, a1, b0, b1) && same_unordered_pair(b0, b1, c0, c1) {
        assert!(same_unordered_pair(a0, a1, c0, c1));
    }
}

fn check_clear_pending_both_endpoints(k: u8, q0: usize, q1: usize, hit_second: bool) {
    let instructions = [discrete_2q_inst(k, q0, q1)];
    let mut pending = [None, None, None];
    pending[q0] = Some(0);
    pending[q1] = Some(0);
    let other = 3 - q0 - q1;
    pending[other] = Some(7);

    let target = if hit_second { q1 } else { q0 };
    clear_pending(target, &instructions, &mut pending);
    assert_eq!(pending[q0], None);
    assert_eq!(pending[q1], None);
    assert_eq!(pending[other], Some(7));
}

#[cfg(test)]
fn check_cancel_self_inverse_circuit(ops: &[(u8, usize, usize)]) {
    let mut circuit = Circuit::new(3, 0);
    for &(k, q0, q1) in ops {
        match k % 5 {
            0 => circuit.add_gate(Gate::H, &[q0]),
            1 => circuit.add_gate(Gate::Z, &[q0]),
            2 => circuit.add_gate(Gate::Cx, &[q0, q1]),
            3 => circuit.add_gate(Gate::Cz, &[q0, q1]),
            _ => circuit.add_gate(Gate::Swap, &[q0, q1]),
        }
    }
    let in_len = circuit.instructions.len();
    let mut tracer = Tracer::off();
    let out = cancel_self_inverse_pairs(&circuit, &mut tracer);
    let out_len = out.instructions.len();
    assert!(out_len <= in_len);
    assert_eq!((in_len - out_len) % 2, 0);
    assert_eq!(matches!(out, Cow::Borrowed(_)), out_len == in_len);
    for inst in &out.instructions {
        if let Instruction::Gate { targets, .. } = inst {
            for &t in targets {
                assert!(t < 3);
            }
        }
    }
}

#[cfg(test)]
fn check_reorder_1q_preserves_count_and_barriers(q0: usize, q1: usize, diag: bool) {
    let mut circuit = Circuit::new(3, 0);
    let g1 = if diag { Gate::Z } else { Gate::H };
    // Include a diagonal Z on the CX control after CX so reordering actually triggers (`changed == true`).
    circuit.add_gate(Gate::Cx, &[q0, q1]);
    circuit.add_gate(g1, &[q1]);
    circuit.add_gate(Gate::Z, &[q0]);

    let in_len = circuit.instructions.len();
    let mut tracer = Tracer::off();
    let out = reorder_1q_gates(Cow::Borrowed(&circuit), &mut tracer);
    assert!(matches!(out, Cow::Owned(_)));
    assert_eq!(out.instructions.len(), in_len);

    // Z on the CX control commutes ahead of CX(q0, q1), while H/Z on the CX target must remain after CX.
    let pos_cx = out
        .instructions
        .iter()
        .position(|inst| matches!(inst, Instruction::Gate { gate: Gate::Cx, .. }))
        .expect("CX preserved");
    let pos_ctrl_z = out
        .instructions
        .iter()
        .position(|inst| {
            matches!(
                inst,
                Instruction::Gate {
                    gate: Gate::Z,
                    targets,
                } if targets.as_slice() == [q0]
            )
        })
        .expect("control Z preserved");
    let pos_tgt_1q = out
        .instructions
        .iter()
        .position(|inst| {
            matches!(
                inst,
                Instruction::Gate {
                    gate: Gate::H | Gate::Z,
                    targets,
                } if targets.as_slice() == [q1]
            )
        })
        .expect("target 1q gate preserved");
    assert!(pos_ctrl_z < pos_cx);
    assert!(pos_cx < pos_tgt_1q);
}

#[cfg(test)]
fn check_fuse_rzz_drop_invariant(q0: usize, q1: usize, has_rzz: bool) {
    let mut circuit = Circuit::new(3, 0);
    circuit.add_gate(Gate::Cx, &[q0, q1]);
    if has_rzz {
        circuit.add_gate(Gate::Rz(0.5), &[q1]);
    } else {
        circuit.add_gate(Gate::Rx(0.5), &[q1]);
    }
    circuit.add_gate(Gate::Cx, &[q0, q1]);

    let in_len = circuit.instructions.len();
    let mut tracer = Tracer::off();
    let out = fuse_rzz(&circuit, &mut tracer);
    if has_rzz {
        assert!(matches!(out, Cow::Owned(_)));
        assert_eq!(out.instructions.len(), in_len - 2);
        assert!(matches!(
            out.instructions[0],
            Instruction::Gate {
                gate: Gate::Rzz(_),
                ..
            }
        ));
    } else {
        assert!(matches!(out, Cow::Borrowed(_)));
        assert_eq!(out.instructions.len(), in_len);
    }
}

#[cfg(kani)]
mod proofs {
    use super::*;

    #[kani::proof]
    fn fusion_is_cancelling_pair_symmetric_and_exact() {
        let k1: u8 = kani::any();
        let k2: u8 = kani::any();
        let a0: usize = kani::any();
        let a1: usize = kani::any();
        let b0: usize = kani::any();
        let b1: usize = kani::any();
        kani::assume(a0 < 4 && a1 < 4 && a0 != a1);
        kani::assume(b0 < 4 && b1 < 4 && b0 != b1);
        check_cancelling_pair_invariants(k1, a0, a1, k2, b0, b1);
    }

    #[kani::proof]
    fn fusion_same_unordered_pair_equivalence() {
        let a0: usize = kani::any();
        let a1: usize = kani::any();
        let b0: usize = kani::any();
        let b1: usize = kani::any();
        let c0: usize = kani::any();
        let c1: usize = kani::any();
        kani::assume(a0 != a1 && b0 != b1 && c0 != c1);
        check_same_unordered_pair_equiv(a0, a1, b0, b1, c0, c1);
    }

    #[kani::proof]
    #[kani::unwind(4)]
    fn fusion_clear_pending_clears_both_endpoints() {
        let k: u8 = kani::any();
        let q0: usize = kani::any();
        let q1: usize = kani::any();
        let hit_second: bool = kani::any();
        kani::assume(q0 < 3 && q1 < 3 && q0 != q1);
        check_clear_pending_both_endpoints(k, q0, q1, hit_second);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fusion_proof_invariants() {
        for k1 in 0..4u8 {
            for k2 in 0..4u8 {
                for a0 in 0..3 {
                    for a1 in 0..3 {
                        if a0 == a1 {
                            continue;
                        }
                        for b0 in 0..3 {
                            for b1 in 0..3 {
                                if b0 == b1 {
                                    continue;
                                }
                                check_cancelling_pair_invariants(k1, a0, a1, k2, b0, b1);
                                check_same_unordered_pair_equiv(a0, a1, b0, b1, b1, b0);
                            }
                        }
                    }
                }
            }
        }
        for q0 in 0..3 {
            for q1 in 0..3 {
                if q0 == q1 {
                    continue;
                }
                check_clear_pending_both_endpoints(0, q0, q1, false);
                check_clear_pending_both_endpoints(1, q0, q1, true);
                check_cancel_self_inverse_circuit(&[(2, q0, q1), (2, q0, q1), (0, q0, q1)]);
                check_cancel_self_inverse_circuit(&[(3, q0, q1), (3, q1, q0)]);
                check_cancel_self_inverse_circuit(&[(2, q0, q1), (2, q1, q0)]);
                check_reorder_1q_preserves_count_and_barriers(q0, q1, false);
                check_reorder_1q_preserves_count_and_barriers(q0, q1, true);
                check_fuse_rzz_drop_invariant(q0, q1, true);
                check_fuse_rzz_drop_invariant(q0, q1, false);
            }
        }
    }
}
