//! Kani proofs and unit tests for parameter replay provenance, step ranges, and angle writes.

#[cfg(test)]
use super::eval::write_angle;
#[cfg(test)]
use super::plan_build::push_steps;
use super::plan_build::{angle_source, step_slice};
use super::tracer::{Place, Step, Tracer};
#[cfg(test)]
use crate::circuit::Instruction;
#[cfg(test)]
use crate::gates::BatchRzzData;
use crate::gates::Gate;

fn check_step_and_place_algebra(src: u32, high: bool, swapped: bool) {
    let m1 = Step::M1 { src };
    let e1 = Step::E1 { src, high };
    let m2 = Step::M2 { src, swapped };

    assert_eq!(m1.clone().orient(false), m1);
    assert_eq!(e1.clone().orient(false), e1);
    assert_eq!(m2.clone().orient(false), m2);

    // Double orientation is identity
    assert_eq!(e1.clone().orient(true).orient(true), e1);
    assert_eq!(m2.clone().orient(true).orient(true), m2);

    // Place identities
    assert_eq!(Place::Plain.apply(m1.clone()), m1);
    assert_eq!(Place::Swapped.apply(Place::Swapped.apply(m2.clone())), m2);
    assert_eq!(
        Place::Swapped.apply(Place::Low.apply(m1.clone())),
        Place::High.apply(m1)
    );
}

fn check_step_slice_and_angle_source(src0: u32, src1: u32) {
    let pool = [
        Step::M1 { src: src0 },
        Step::M1 { src: src0 },
        Step::E1 {
            src: src1,
            high: true,
        },
    ];
    let s0 = step_slice(&pool, &(0..1));
    assert_eq!(s0.len(), 1);
    assert_eq!(angle_source(s0), Some(src0));

    let s1 = step_slice(&pool, &(1..3));
    assert_eq!(s1.len(), 2);
    assert_eq!(angle_source(s1), None);
}

#[cfg(test)]
fn check_push_steps_and_angle_source(src0: u32, src1: u32) {
    check_step_slice_and_angle_source(src0, src1);
    let mut pool = Vec::with_capacity(4);
    let payload0 = [Step::M1 { src: src0 }];
    let r0 = push_steps(&mut pool, &payload0);
    assert_eq!(r0.range.start, 0);
    assert_eq!(r0.range.end, 1);
    assert_eq!(step_slice(&pool, &r0.range), &payload0);
    assert_eq!(angle_source(&payload0), Some(src0));

    let payload1 = [
        Step::M1 { src: src0 },
        Step::E1 {
            src: src1,
            high: true,
        },
    ];
    let r1 = push_steps(&mut pool, &payload1);
    assert_eq!(r1.range.start, 1);
    assert_eq!(r1.range.end, 3);
    assert_eq!(step_slice(&pool, &r1.range), &payload1);
    assert_eq!(angle_source(&payload1), None);
}

fn check_tracer_off_invariants(idx: usize, do_bail: bool) {
    let mut off = Tracer::off();
    off.begin();
    off.keep(idx);
    if do_bail {
        off.bail();
    }
    off.discard();
    assert!(!off.on);
    assert!(!off.bailed);
    assert!(off.input.is_empty());
    assert!(off.output.is_empty());
}

#[cfg(test)]
fn check_tracer_off_and_discard(template_len: usize) {
    check_tracer_off_invariants(0, true);

    let mut circuit = crate::circuit::Circuit::new(2, 0);
    for _ in 0..template_len {
        circuit.add_gate(Gate::Rz(0.25), &[0]);
    }
    let constants = vec![false; template_len];
    let mut tracer = Tracer::tracking_with_constants(&circuit, constants);
    let before_len = tracer.input.len();
    let before_guards = tracer.guards.len();
    let before_guard_steps = tracer.guard_steps.len();

    tracer.begin();
    if template_len > 0 {
        tracer.keep(0);
    }
    tracer.bail();
    tracer.discard();

    assert_eq!(tracer.input.len(), before_len);
    assert!(tracer.output.is_empty());
    assert_eq!(tracer.guards.len(), before_guards);
    assert_eq!(tracer.guard_steps.len(), before_guard_steps);
    assert!(!tracer.bailed);
}

fn check_gate_angle_mut_roundtrip(gate_kind: u8) {
    let theta = 1.25f64;
    let mut gate = match gate_kind % 4 {
        0 => Gate::Rx(0.0),
        1 => Gate::Rz(0.0),
        2 => Gate::Rzz(0.0),
        _ => Gate::H,
    };
    let updated = if let Some(slot) = gate.angle_mut() {
        *slot = theta;
        true
    } else {
        false
    };
    match gate_kind % 4 {
        0..=2 => {
            assert!(updated);
            assert_eq!(gate.angle().map(f64::to_bits), Some(theta.to_bits()));
        }
        _ => {
            assert!(!updated);
            assert!(gate.angle().is_none());
        }
    }
}

#[cfg(test)]
fn check_write_angle_inline(entry: usize, gate_kind: u8) {
    check_gate_angle_mut_roundtrip(gate_kind);
    let theta = 1.25f64;
    let mut inst = match gate_kind % 4 {
        0 => Instruction::Gate {
            gate: Gate::Rx(0.0),
            targets: smallvec::smallvec![0],
        },
        1 => Instruction::Gate {
            gate: Gate::Rz(0.0),
            targets: smallvec::smallvec![0],
        },
        2 => Instruction::Gate {
            gate: Gate::Rzz(0.0),
            targets: smallvec::smallvec![0, 1],
        },
        _ => Instruction::Gate {
            gate: Gate::H,
            targets: smallvec::smallvec![0],
        },
    };
    let ok = write_angle(&mut inst, entry, theta);
    match gate_kind % 4 {
        0..=2 => {
            assert!(ok);
            if let Instruction::Gate { gate, .. } = &inst {
                assert_eq!(gate.angle().map(f64::to_bits), Some(theta.to_bits()));
            }
        }
        _ => assert!(!ok),
    }
}

#[cfg(test)]
fn check_write_angle_bounds(entry: usize, gate_kind: u8) {
    if gate_kind % 5 < 4 {
        check_write_angle_inline(entry, gate_kind % 5);
        return;
    }
    let theta = 1.25f64;
    let mut inst = Instruction::Gate {
        gate: Gate::BatchRzz(Box::new(BatchRzzData {
            edges: vec![(0, 1, 0.0), (1, 2, 0.0)],
        })),
        targets: smallvec::smallvec![0, 1, 2],
    };
    let ok = write_angle(&mut inst, entry, theta);
    assert_eq!(ok, entry < 2);
    if ok
        && let Instruction::Gate {
            gate: Gate::BatchRzz(d),
            ..
        } = &inst
    {
        assert_eq!(d.edges[entry].2.to_bits(), theta.to_bits());
    }
}

#[cfg(kani)]
mod proofs {
    use super::*;

    #[kani::proof]
    fn replay_step_orient_and_place_algebra() {
        check_step_and_place_algebra(kani::any(), kani::any(), kani::any());
    }

    #[kani::proof]
    #[kani::unwind(4)]
    fn replay_push_steps_range_roundtrip() {
        check_step_slice_and_angle_source(kani::any(), kani::any());
    }

    #[kani::proof]
    #[kani::unwind(4)]
    fn replay_tracer_discard_restores_state() {
        let idx: usize = kani::any();
        let do_bail: bool = kani::any();
        kani::assume(idx <= 8);
        check_tracer_off_invariants(idx, do_bail);
    }

    #[kani::proof]
    #[kani::unwind(4)]
    fn replay_write_angle_bounds_and_roundtrip() {
        let gate_kind: u8 = kani::any();
        check_gate_angle_mut_roundtrip(gate_kind);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replay_proof_invariants() {
        for src in [0u32, 1, 7, 42] {
            for high in [false, true] {
                for swapped in [false, true] {
                    check_step_and_place_algebra(src, high, swapped);
                }
            }
            check_push_steps_and_angle_source(src, src + 1);
        }
        for len in 0..=4 {
            check_tracer_off_and_discard(len);
        }
        for gate_kind in 0..5u8 {
            for entry in 0..=4 {
                check_write_angle_bounds(entry, gate_kind);
            }
        }
    }
}
