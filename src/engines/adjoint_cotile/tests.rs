use super::*;

use crate::backend::pauli_eval::{pauli_sandwiches_from_masks, pauli_sandwiches_real_im};
use crate::backend::real_statevector::RealStatevectorBackend;
use crate::backend::statevector::StatevectorBackend;
use crate::circuit::{Circuit, Parameters};
use crate::engines::adjoint_gradient::{
    SweepSetup, build_lambda_and_value, build_lambda_and_value_real, reduce_adjoint_observable,
    run_forward_pass_from, run_planned_backward_sweep,
};
use crate::limits::ResolvedLimits;
use crate::observable::PauliObservable;
use crate::pauli::PauliTerm;

#[test]
fn complex_cotile_matches_planned_sweep_across_tile_boundaries() {
    // 10-qubit circuit forced onto 5-qubit tiles (low_bits=2, high_budget=3) covering
    // contiguous, subcube, diagonal, PauliRot (num_y=0,1,2,3 and wide global fallback),
    // Cx (inner, outer control, and control > target), Cz, Swap, Cu, Fused, Fused2q,
    // Id, non-trainable rotations, sparse zero-subcube skips, and angle patching.
    let n = 10;
    let mut c = Circuit::new(n, 0);
    // Sparse prefix so some subcubes remain all-zero before entanglers spread amplitude.
    for q in [0, 3, 7] {
        c.add_gate(Gate::H, &[q]);
    }
    let mut params = Parameters::new(5);
    for layer in 0..2 {
        c.add_gate(Gate::Id, &[layer]);
        // Fixed (unlinked) rotation alongside trainable rotations.
        c.add_gate(Gate::Rx(0.27), &[1]);
        for q in 0..n {
            c.add_gate(Gate::Ry(0.25 + 0.07 * (layer * n + q) as f64), &[q]);
            params.link_affine(c.instructions.len() - 1, (layer + q) % 5, 1.3, -0.1);
            c.add_gate(Gate::Rz(0.31 + 0.05 * q as f64), &[q]);
            params.link(c.instructions.len() - 1, (layer + q + 1) % 5);
            c.add_gate(Gate::Rx(-0.4 + 0.06 * q as f64), &[q]);
            params.link(c.instructions.len() - 1, (layer + q + 2) % 5);
        }
        for q in 0..n - 1 {
            c.add_gate(Gate::Cx, &[q, q + 1]);
        }
        // Outer control and control > target Cx.
        c.add_gate(Gate::Cx, &[n - 1, 0]);
        c.add_gate(Gate::Swap, &[1, n - 2]);
        c.add_gate(Gate::Cz, &[0, n - 1]);
        c.add_gate(Gate::Cz, &[n - 2, n - 1]);
        c.add_gate(Gate::P(0.53), &[n - 1]);
        params.link(c.instructions.len() - 1, 4);
        // Fused diagonal, Fused non-diagonal, Cu, and Fused2q (both target orders).
        c.add_gate(Gate::Fused(Box::new(Gate::Rz(0.41).matrix_2x2())), &[2]);
        c.add_gate(Gate::Fused(Box::new(Gate::Rx(0.37).matrix_2x2())), &[6]);
        c.add_gate(Gate::Cu(Box::new(Gate::Ry(0.55).matrix_2x2())), &[0, 4]);
        c.add_gate(
            Gate::Fused2q(Box::new(Gate::Rzz(0.33).matrix_4x4())),
            &[4, 2],
        );
        c.add_gate(
            Gate::Fused2q(Box::new(
                Gate::Cu(Box::new(Gate::Rx(0.29).matrix_2x2())).matrix_4x4(),
            )),
            &[6, 8],
        );
        for q in 0..n - 1 {
            c.add_gate(Gate::Rzz(0.19 + 0.04 * q as f64), &[q, q + 1]);
            params.link(c.instructions.len() - 1, (q + 3) % 5);
        }
        // PauliRot: num_y = 0 (with outer_z), 1, 2, 3, and wide global fallback (> high_budget).
        c.add_pauli_rotation(0.38, &[PauliTerm::x(0), PauliTerm::x(5), PauliTerm::z(9)]);
        params.link(c.instructions.len() - 1, 0);
        c.add_pauli_rotation(0.42, &[PauliTerm::x(0), PauliTerm::y(5), PauliTerm::z(9)]);
        params.link(c.instructions.len() - 1, 1);
        c.add_pauli_rotation(0.29, &[PauliTerm::y(1), PauliTerm::y(6)]);
        params.link(c.instructions.len() - 1, 2);
        c.add_pauli_rotation(-0.31, &[PauliTerm::y(0), PauliTerm::y(5), PauliTerm::y(8)]);
        params.link(c.instructions.len() - 1, 3);
        c.add_pauli_rotation(
            0.22,
            &[
                PauliTerm::x(2),
                PauliTerm::y(4),
                PauliTerm::x(6),
                PauliTerm::y(8),
            ],
        );
        params.link(c.instructions.len() - 1, 4);
        c.add_gate(
            Gate::Mcu(Box::new(crate::gates::McuData {
                num_controls: 2,
                mat: Gate::Rx(0.6).matrix_2x2(),
            })),
            &[0, 5, 9],
        );
    }

    let obs = PauliObservable::from_terms([
        (1.0, vec![PauliTerm::z(0), PauliTerm::x(5), PauliTerm::y(9)]),
        (-0.6, vec![PauliTerm::x(2), PauliTerm::z(7)]),
        (0.4, vec![PauliTerm::z(4)]),
    ])
    .unwrap();

    let limits = ResolvedLimits::process_default();
    let (masked, in_cone, kept) = reduce_adjoint_observable(&c, obs.terms()).unwrap();
    let setup = SweepSetup::build(&params, &in_cone, &kept).unwrap();
    let mut plan = ComplexCoTilePlan::build_with(
        &c,
        setup.sweep,
        &setup.trainable,
        TileBudget {
            tile_bits: 5,
            low_bits: 2,
            high_budget: 3,
        },
    );

    let mut phi_ref = StatevectorBackend::with_limits(42, &limits);
    let mut lam_ref = StatevectorBackend::with_limits(42, &limits);
    let mut phi_co = StatevectorBackend::with_limits(42, &limits);
    let mut lam_co = StatevectorBackend::with_limits(42, &limits);

    let test_circuits = [
        ("initial", c.clone()),
        (
            "rebound",
            params.bind(&c, &[-0.7, 0.4, 1.2, -0.3, 0.9]).unwrap(),
        ),
        (
            "zeros",
            params.bind(&c, &[0.0, 0.0, 0.0, 0.0, 0.0]).unwrap(),
        ),
    ];
    for (label, cur) in &test_circuits {
        plan.patch_angles(cur);
        run_forward_pass_from(&mut phi_ref, cur, &kept, None, None).unwrap();
        let (_, lam_vec) = build_lambda_and_value(phi_ref.state_vector(), &masked).unwrap();
        lam_ref.init_from_state(lam_vec.clone(), 0).unwrap();
        phi_co
            .init_from_state(phi_ref.state_vector().to_vec(), 0)
            .unwrap();
        lam_co.init_from_state(lam_vec, 0).unwrap();

        let mut grad_ref = vec![0.0; params.num_slots()];
        run_planned_backward_sweep(
            cur,
            &setup,
            &mut phi_ref,
            &mut lam_ref,
            &mut grad_ref,
            |lam, st, masks| {
                Ok(pauli_sandwiches_from_masks(
                    lam.state_vector(),
                    st.state_vector(),
                    masks,
                ))
            },
        )
        .unwrap();

        let mut grad_co = vec![0.0; params.num_slots()];
        plan.execute(cur, &mut phi_co, &mut lam_co, |s, im| {
            setup.accumulate(s, im, &mut grad_co);
        })
        .unwrap();

        for (slot, (&got, &want)) in grad_co.iter().zip(&grad_ref).enumerate() {
            assert!(
                (got - want).abs() < 1e-11,
                "complex cotile {label} slot {slot}: got {got}, want {want}"
            );
        }
    }
}

#[test]
fn real_cotile_matches_planned_sweep_across_tile_boundaries() {
    let n = 10;
    let mut c = Circuit::new(n, 0);
    // Sparse prefix to exercise zero-subcube skip paths.
    for q in [0, 4, 8] {
        c.add_gate(Gate::H, &[q]);
    }
    let mut params = Parameters::new(4);
    for layer in 0..2 {
        c.add_gate(Gate::Id, &[layer]);
        c.add_gate(Gate::Ry(0.31), &[1]);
        for q in 0..n {
            c.add_gate(Gate::Ry(0.2 + 0.08 * (layer * n + q) as f64), &[q]);
            params.link_affine(c.instructions.len() - 1, (layer + q) % 4, 1.1, 0.05);
        }
        for q in 0..n - 1 {
            c.add_gate(Gate::Cx, &[q, q + 1]);
        }
        c.add_gate(Gate::Cx, &[n - 1, 0]);
        c.add_gate(Gate::Cz, &[0, n - 1]);
        c.add_gate(Gate::Swap, &[2, n - 2]);
        c.add_gate(Gate::Z, &[n - 1]);
        c.add_gate(Gate::Fused(Box::new(Gate::Z.matrix_2x2())), &[3]);
        c.add_gate(Gate::Fused(Box::new(Gate::Ry(0.39).matrix_2x2())), &[6]);
        c.add_gate(Gate::Cu(Box::new(Gate::Ry(0.51).matrix_2x2())), &[0, 4]);
        c.add_gate(
            Gate::Fused2q(Box::new(
                Gate::Cu(Box::new(Gate::Ry(0.27).matrix_2x2())).matrix_4x4(),
            )),
            &[4, 2],
        );
        c.add_gate(
            Gate::Fused2q(Box::new(
                Gate::Cu(Box::new(Gate::Ry(0.44).matrix_2x2())).matrix_4x4(),
            )),
            &[6, 8],
        );
        // Odd-Y PauliRot: num_y = 1, num_y = 3 (y_neg = true), and wide global fallback.
        c.add_pauli_rotation(0.35, &[PauliTerm::x(1), PauliTerm::y(6), PauliTerm::z(9)]);
        params.link(c.instructions.len() - 1, 1);
        c.add_pauli_rotation(-0.28, &[PauliTerm::y(0), PauliTerm::y(5), PauliTerm::y(8)]);
        params.link(c.instructions.len() - 1, 2);
        c.add_pauli_rotation(
            0.24,
            &[
                PauliTerm::y(2),
                PauliTerm::x(4),
                PauliTerm::x(6),
                PauliTerm::x(8),
            ],
        );
        params.link(c.instructions.len() - 1, 3);
        c.add_gate(
            Gate::Mcu(Box::new(crate::gates::McuData {
                num_controls: 2,
                mat: Gate::Ry(0.45).matrix_2x2(),
            })),
            &[0, 5, 9],
        );
    }

    let obs = PauliObservable::from_terms([
        (1.0, vec![PauliTerm::z(0), PauliTerm::z(5), PauliTerm::x(9)]),
        (-0.7, vec![PauliTerm::x(2), PauliTerm::x(7)]),
        (0.5, vec![PauliTerm::z(4)]),
    ])
    .unwrap();

    let limits = ResolvedLimits::process_default();
    let (masked, in_cone, kept) = reduce_adjoint_observable(&c, obs.terms()).unwrap();
    let setup = SweepSetup::build(&params, &in_cone, &kept).unwrap();
    let mut plan = RealCoTilePlan::build_with(
        &c,
        setup.sweep,
        &setup.trainable,
        TileBudget {
            tile_bits: 5,
            low_bits: 2,
            high_budget: 3,
        },
    );

    let mut phi_ref = RealStatevectorBackend::with_limits(42, &limits);
    let mut lam_ref = RealStatevectorBackend::with_limits(42, &limits);
    let mut phi_co = RealStatevectorBackend::with_limits(42, &limits);
    let mut lam_co = RealStatevectorBackend::with_limits(42, &limits);

    let test_circuits = [
        ("initial", c.clone()),
        ("rebound", params.bind(&c, &[-0.6, 0.9, -1.1, 0.3]).unwrap()),
        ("zeros", params.bind(&c, &[0.0, 0.0, 0.0, 0.0]).unwrap()),
    ];
    for (label, cur) in &test_circuits {
        plan.patch_angles(cur);
        run_forward_pass_from(&mut phi_ref, cur, &kept, None, None).unwrap();
        let (_, lam_vec) =
            build_lambda_and_value_real(phi_ref.real_state_vector(), &masked).unwrap();
        lam_ref.init_from_real_state(lam_vec.clone(), 0).unwrap();
        phi_co
            .init_from_real_state(phi_ref.real_state_vector().to_vec(), 0)
            .unwrap();
        lam_co.init_from_real_state(lam_vec, 0).unwrap();

        let mut grad_ref = vec![0.0; params.num_slots()];
        run_planned_backward_sweep(
            cur,
            &setup,
            &mut phi_ref,
            &mut lam_ref,
            &mut grad_ref,
            |lam, st, masks| {
                Ok(pauli_sandwiches_real_im(
                    lam.real_state_vector(),
                    st.real_state_vector(),
                    masks,
                ))
            },
        )
        .unwrap();

        let mut grad_co = vec![0.0; params.num_slots()];
        plan.execute(cur, &mut phi_co, &mut lam_co, |s, im| {
            setup.accumulate(s, im, &mut grad_co);
        })
        .unwrap();

        for (slot, (&got, &want)) in grad_co.iter().zip(&grad_ref).enumerate() {
            assert!(
                (got - want).abs() < 1e-11,
                "real cotile {label} slot {slot}: got {got}, want {want}"
            );
        }
    }
}
