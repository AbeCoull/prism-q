use std::borrow::Cow;
use std::sync::Arc;

use num_complex::Complex64;

use super::*;
use crate::circuit::Instruction;
use crate::engines::adjoint_gradient::{
    Footprint, SweepPlan, gather_lambda_chunk, group_terms_by_xmask, kept_subcircuit, plan_sweep,
};
use crate::gates::{Gate, GeneratorKind};
use crate::observable::i_pow;
use crate::sim::unified_pauli::PauliTerm;

fn z_obs(qubit: usize) -> PauliObservable {
    PauliObservable::from_terms([(1.0, vec![PauliTerm::z(qubit)])]).unwrap()
}

#[test]
fn single_rx_gradient_matches_analytic() {
    // Rx(θ)|0>, <Z> = cos θ, d/dθ = -sin θ.
    let theta = 0.7;
    let mut c = Circuit::new(1, 0);
    c.add_gate(Gate::Rx(theta), &[0]);
    let mut params = Parameters::new(1);
    params.link(0, 0);

    let g = run_expectation_gradient(&c, &z_obs(0), &params, 42).unwrap();
    assert!((g.value - theta.cos()).abs() < 1e-12);
    assert!((g.gradient[0] - (-theta.sin())).abs() < 1e-9);
}

#[test]
fn ry_generator_carries_num_y() {
    // Ry(θ)|0>, <Z> = cos θ, d/dθ = -sin θ. Generator Y has num_y = 1.
    let theta = 1.3;
    let mut c = Circuit::new(1, 0);
    c.add_gate(Gate::Ry(theta), &[0]);
    let mut params = Parameters::new(1);
    params.link(0, 0);

    let g = run_expectation_gradient(&c, &z_obs(0), &params, 42).unwrap();
    assert!((g.gradient[0] - (-theta.sin())).abs() < 1e-9);
}

#[test]
fn phase_projector_gradient() {
    // H then P(θ): |ψ> = (|0> + e^{iθ}|1>)/√2, <X> = cos θ, d/dθ = -sin θ.
    let theta = 0.9;
    let mut c = Circuit::new(1, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::P(theta), &[0]);
    let mut params = Parameters::new(1);
    params.link(1, 0);

    let obs = PauliObservable::from_terms([(1.0, vec![PauliTerm::x(0)])]).unwrap();
    let g = run_expectation_gradient(&c, &obs, &params, 42).unwrap();
    assert!((g.value - theta.cos()).abs() < 1e-12);
    assert!((g.gradient[0] - (-theta.sin())).abs() < 1e-9);
}

#[test]
fn shared_parameter_accumulates() {
    // Two Rx gates on separate qubits sharing one slot; each contributes
    // -sin θ to <Z0 + Z1>, so the shared gradient is -2 sin θ.
    let theta = 0.4;
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::Rx(theta), &[0]);
    c.add_gate(Gate::Rx(theta), &[1]);
    let mut params = Parameters::new(1);
    params.link(0, 0);
    params.link(1, 0);

    let obs =
        PauliObservable::from_terms([(1.0, vec![PauliTerm::z(0)]), (1.0, vec![PauliTerm::z(1)])])
            .unwrap();
    let g = run_expectation_gradient(&c, &obs, &params, 42).unwrap();
    assert_eq!(g.gradient.len(), 1);
    assert!((g.gradient[0] - (-2.0 * theta.sin())).abs() < 1e-9);
}

/// The shift gradient from shifted statevector runs, which only `Auto` may replace.
fn shift_by_runs(
    circuit: &Circuit,
    ham: &PauliObservable,
    params: &Parameters,
) -> ExpectationGradient {
    crate::sim::simulate(circuit)
        .backend(BackendKind::Statevector)
        .seed(42)
        .expectation_gradient_shift(ham, params)
        .unwrap()
}

fn hea_with_shared_slots(n: usize) -> (Circuit, Parameters) {
    let circuit = crate::circuits::hardware_efficient_ansatz(n, 2, 7);
    let mut params = Parameters::new(3);
    let rotations = circuit.instructions.iter().enumerate().filter(|(_, inst)| {
        matches!(
            inst,
            Instruction::Gate {
                gate: Gate::Ry(_) | Gate::Rz(_),
                ..
            }
        )
    });
    for (k, (i, _)) in rotations.enumerate() {
        params.link(i, k % 3);
    }
    (circuit, params)
}

fn slot_per_link(params: &Parameters) -> Parameters {
    let links = params.links();
    Parameters::from_links(
        links
            .iter()
            .enumerate()
            .map(|(slot, link)| ParamLink::new(link.instruction, slot))
            .collect(),
        links.len(),
    )
}

fn weighted_energy(ham: &[(f64, Vec<PauliTerm>)], per_term: Vec<f64>) -> f64 {
    ham.iter()
        .zip(per_term)
        .map(|((coeff, _), v)| coeff * v)
        .sum()
}

// Ten qubits splits the links across workers under `parallel` and replays a
// fusion plan; the reference sums the same prepared terms in link order on
// one thread, so the bits must agree. Gates neither term sees contribute an exact
// zero rather than the rounding left by two equal evaluations.
#[test]
fn shift_gradient_matches_a_sequential_sum_bit_for_bit() {
    let (circuit, params) = hea_with_shared_slots(10);
    let ham = PauliObservable::from_terms([
        (0.5, vec![PauliTerm::z(0), PauliTerm::z(1)]),
        (1.5, vec![PauliTerm::x(3)]),
    ])
    .unwrap();
    let observables: Vec<Vec<PauliTerm>> = ham.terms().iter().map(|(_, t)| t.clone()).collect();
    let links = params.links();
    let sites = slot_per_link(&params);
    let base = sites.values(&circuit).unwrap();
    let mut prepared = PreparedCircuit::new(circuit.clone(), sites).unwrap();
    assert!(prepared.reuses_fusion_plan());
    let mut energy = |values: &[f64]| {
        weighted_energy(
            ham.terms(),
            prepared
                .expectation_values(values, &observables, 42)
                .unwrap(),
        )
    };
    let shift = std::f64::consts::FRAC_PI_2;
    let mut expected = vec![0.0; 3];
    let selected = shift_terms(&circuit, links, &observables, false);
    assert!(selected.iter().any(ShiftTerms::is_empty));
    for (k, link) in links.iter().enumerate() {
        if selected[k].is_empty() {
            continue;
        }
        let mut values = base.clone();
        values[k] = base[k] + shift;
        let plus = energy(&values);
        values[k] = base[k] - shift;
        let minus = energy(&values);
        expected[link.slot] += 0.5 * (plus - minus);
    }

    let g = shift_by_runs(&circuit, &ham, &params);
    assert_eq!(g.gradient, expected);
}

// Angles of pi/2 on half the rotations shift to 0 and pi, which collapse a
// fused block to the identity or a named gate and force the replay onto the
// full pass pipeline.
#[test]
fn shift_gradient_matches_fresh_fusion_on_degenerate_shifts() {
    for n in [6, 10] {
        let (mut circuit, params) = hea_with_shared_slots(n);
        for link in params.links().iter().step_by(2) {
            *angle_mut(&mut circuit.instructions[link.instruction]) = std::f64::consts::FRAC_PI_2;
        }
        let ham = PauliObservable::from_terms(
            (0..n - 1)
                .map(|q| (1.0, vec![PauliTerm::z(q), PauliTerm::z(q + 1)]))
                .chain([(0.7, vec![PauliTerm::x(2)])]),
        )
        .unwrap();
        let observables: Vec<Vec<PauliTerm>> = ham.terms().iter().map(|(_, t)| t.clone()).collect();
        let energy = |c: &Circuit| {
            weighted_energy(
                ham.terms(),
                super::super::run_expectation_values_with(
                    BackendKind::Auto,
                    c,
                    &observables,
                    42,
                    &ResolvedLimits::process_default(),
                )
                .unwrap(),
            )
        };
        let shift = std::f64::consts::FRAC_PI_2;
        let mut expected = vec![0.0; params.num_slots()];
        for link in params.links() {
            let mut shifted = circuit.clone();
            let base = *angle_mut(&mut shifted.instructions[link.instruction]);
            *angle_mut(&mut shifted.instructions[link.instruction]) = base + shift;
            let plus = energy(&shifted);
            *angle_mut(&mut shifted.instructions[link.instruction]) = base - shift;
            let minus = energy(&shifted);
            expected[link.slot] += 0.5 * (plus - minus);
        }

        if n == 10 {
            let sites = slot_per_link(&params);
            let base = sites.values(&circuit).unwrap();
            let mut prepared = PreparedCircuit::new(circuit.clone(), sites).unwrap();
            assert!(prepared.reuses_fusion_plan());
            let replayed = prepared.bind_fused(&base).unwrap().instructions.len();
            let fell_back = (0..base.len()).any(|k| {
                let mut values = base.clone();
                values[k] -= shift;
                prepared.bind_fused(&values).unwrap().instructions.len() != replayed
            });
            assert!(fell_back, "no shifted binding left the captured plan");
        }

        let g = run_expectation_gradient_shift(&circuit, &ham, &params, 42).unwrap();
        assert!((g.value - energy(&circuit)).abs() < 1e-10, "{n}q value");
        for (slot, (got, want)) in g.gradient.iter().zip(&expected).enumerate() {
            assert!(
                (got - want).abs() < 1e-10,
                "{n}q slot {slot}: {got} vs {want}"
            );
        }
    }
}

#[test]
fn empty_params_returns_value_only() {
    let mut c = Circuit::new(1, 0);
    c.add_gate(Gate::Rx(0.5), &[0]);
    let g = run_expectation_gradient(&c, &z_obs(0), &Parameters::new(0), 42).unwrap();
    assert!(g.gradient.is_empty());
    assert!((g.value - 0.5f64.cos()).abs() < 1e-12);
}

#[test]
fn nondifferentiable_trainable_gate_is_rejected() {
    let mut c = Circuit::new(1, 0);
    c.add_gate(Gate::H, &[0]);
    let mut params = Parameters::new(1);
    params.link(0, 0);
    assert!(run_expectation_gradient(&c, &z_obs(0), &params, 42).is_err());
}

#[test]
fn nonunitary_circuit_is_rejected() {
    let mut c = Circuit::new(1, 1);
    c.add_gate(Gate::Rx(0.3), &[0]);
    c.add_measure(0, 0);
    assert!(run_expectation_gradient(&c, &z_obs(0), &Parameters::new(0), 42).is_err());
}

#[test]
fn single_term_hamiltonian_matches_analytic() {
    // Ry(theta)|0>, <X> = sin theta, d/dtheta = cos theta.
    let theta = 0.6;
    let mut c = Circuit::new(1, 0);
    c.add_gate(Gate::Ry(theta), &[0]);
    let params = Parameters::all_rotations(&c);

    let obs = PauliObservable::from_terms([(1.0, vec![PauliTerm::x(0)])]).unwrap();
    let g = run_expectation_gradient(&c, &obs, &params, 42).unwrap();
    assert!((g.value - theta.sin()).abs() < 1e-12);
    assert!((g.gradient[0] - theta.cos()).abs() < 1e-12);
}

#[test]
fn diagonal_hamiltonian_matches_analytic() {
    // Two independent Ry rotations under Z0, Z1 and Z0Z1: every term is
    // diagonal, so nothing moves an amplitude.
    let (a, b) = (0.4, 1.1);
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::Ry(a), &[0]);
    c.add_gate(Gate::Ry(b), &[1]);
    let params = Parameters::all_rotations(&c);

    let obs = PauliObservable::from_terms([
        (1.0, vec![PauliTerm::z(0)]),
        (0.5, vec![PauliTerm::z(1)]),
        (0.25, vec![PauliTerm::z(0), PauliTerm::z(1)]),
    ])
    .unwrap();
    let g = run_expectation_gradient(&c, &obs, &params, 42).unwrap();
    let value = a.cos() + 0.5 * b.cos() + 0.25 * a.cos() * b.cos();
    assert!((g.value - value).abs() < 1e-12);
    assert!((g.gradient[0] - (-a.sin() - 0.25 * a.sin() * b.cos())).abs() < 1e-12);
    assert!((g.gradient[1] - (-0.5 * b.sin() - 0.25 * a.cos() * b.sin())).abs() < 1e-12);
}

#[test]
fn grouped_x_mask_terms_match_parameter_shift() {
    // X0, Y0, X0Z1 and Y0Z2 all carry the X mask of qubit 0, four terms
    // reading the same amplitude.
    let mut c = Circuit::new(3, 0);
    c.add_gate(Gate::Ry(0.4), &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Rx(0.9), &[1]);
    c.add_gate(Gate::Cx, &[1, 2]);
    c.add_gate(Gate::Rz(0.3), &[2]);
    let params = Parameters::all_rotations(&c);

    let obs = PauliObservable::from_terms([
        (1.0, vec![PauliTerm::x(0)]),
        (-0.5, vec![PauliTerm::y(0)]),
        (0.75, vec![PauliTerm::x(0), PauliTerm::z(1)]),
        (0.25, vec![PauliTerm::y(0), PauliTerm::z(2)]),
    ])
    .unwrap();
    let adjoint = run_expectation_gradient(&c, &obs, &params, 42).unwrap();
    let shift = run_expectation_gradient_shift(&c, &obs, &params, 42).unwrap();
    assert!((adjoint.value - shift.value).abs() < 1e-12);
    for (slot, (&got, &want)) in adjoint.gradient.iter().zip(&shift.gradient).enumerate() {
        assert!((got - want).abs() < 1e-12, "slot {slot}: {got} vs {want}");
    }
}

#[test]
fn parallel_threshold_width_matches_parameter_shift() {
    // 2^15 amplitudes, the width at which the gather fans out to Rayon.
    let mut c = Circuit::new(15, 0);
    c.add_gate(Gate::Ry(0.3), &[0]);
    c.add_gate(Gate::Cx, &[0, 7]);
    c.add_gate(Gate::Rx(0.8), &[7]);
    c.add_gate(Gate::Cx, &[7, 14]);
    c.add_gate(Gate::Rz(0.5), &[14]);
    let params = Parameters::all_rotations(&c);

    let obs = PauliObservable::from_terms([
        (1.0, vec![PauliTerm::z(0)]),
        (0.5, vec![PauliTerm::x(7)]),
        (-0.25, vec![PauliTerm::y(7), PauliTerm::z(14)]),
        (0.75, vec![PauliTerm::x(7), PauliTerm::z(0)]),
    ])
    .unwrap();
    let adjoint = run_expectation_gradient(&c, &obs, &params, 42).unwrap();
    let shift = run_expectation_gradient_shift(&c, &obs, &params, 42).unwrap();
    assert!((adjoint.value - shift.value).abs() < 1e-12);
    for (slot, (&got, &want)) in adjoint.gradient.iter().zip(&shift.gradient).enumerate() {
        assert!((got - want).abs() < 1e-12, "slot {slot}: {got} vs {want}");
    }
}

#[test]
fn the_gather_matches_a_term_by_term_reference() {
    // Sum the terms one at a time, the shape the gather replaces, and
    // compare on one register. Split across two chunks so the gather's base
    // arithmetic is covered as well.
    let dim = 1usize << 6;
    let phi: Vec<Complex64> = (0..dim)
        .map(|i| Complex64::new((i as f64 * 0.37).sin(), (i as f64 * 0.11).cos()))
        .collect();
    let masked = vec![
        (1.0, 0usize, 0b101usize, 0u32),
        (-0.5, 0b010, 0b100, 1),
        (0.75, 0b010, 0b001, 0),
        (0.25, 0b110, 0b011, 2),
    ];

    let mut want = vec![Complex64::new(0.0, 0.0); dim];
    for &(coeff, xmask, zmask, num_y) in &masked {
        let factor = Complex64::new(coeff, 0.0) * i_pow(num_y);
        for (j, &amp) in phi.iter().enumerate() {
            let sign = if (j & zmask).count_ones() & 1 == 1 {
                -1.0
            } else {
                1.0
            };
            want[j ^ xmask] += factor * sign * amp;
        }
    }
    let want_value: f64 = phi.iter().zip(&want).map(|(p, l)| (p.conj() * l).re).sum();

    let groups = group_terms_by_xmask(&masked);
    let mut got = vec![Complex64::new(0.0, 0.0); dim];
    let (lo, hi) = got.split_at_mut(dim / 2);
    let got_value =
        gather_lambda_chunk(&groups, &phi, 0, lo) + gather_lambda_chunk(&groups, &phi, dim / 2, hi);

    assert!((want_value - got_value).abs() < 1e-12);
    for (i, (w, g)) in want.iter().zip(&got).enumerate() {
        assert!((w - g).norm() < 1e-12, "slot {i}: {w} vs {g}");
    }
}

#[test]
fn pauli_rot_generators_commute_on_an_even_anticommuting_count() {
    use crate::sim::unified_pauli::PauliAxis;
    let gate = |axes: &[PauliAxis], targets: &[usize]| {
        Footprint::pauli(
            generator_masks(GeneratorKind::RotPauli(axes), targets),
            targets,
        )
    };
    let x0y1 = gate(&[PauliAxis::X, PauliAxis::Y], &[0, 1]);
    let y0x1 = gate(&[PauliAxis::Y, PauliAxis::X], &[0, 1]);
    let wide = gate(
        &[PauliAxis::Y, PauliAxis::X, PauliAxis::X, PauliAxis::X],
        &[0, 1, 2, 3],
    );
    let x1y2 = gate(&[PauliAxis::X, PauliAxis::Y], &[1, 2]);

    assert!(x0y1.commutes_with(&y0x1));
    assert!(x0y1.commutes_with(&x0y1));
    assert!(!wide.commutes_with(&x1y2));
    assert!(wide.commutes_with(&y0x1));
}

#[test]
fn footprints_commute_through_control_and_target_actions() {
    let cx = Footprint::of(&Gate::Cx, &[0, 1]);
    let commutes = |gate: Gate, targets: &[usize]| {
        let f = Footprint::of(&gate, targets);
        assert_eq!(f.commutes_with(&cx), cx.commutes_with(&f));
        f.commutes_with(&cx)
    };
    assert!(commutes(Gate::Rz(0.3), &[0]));
    assert!(commutes(Gate::Rx(0.3), &[1]));
    assert!(commutes(Gate::Cz, &[0, 2]));
    assert!(commutes(Gate::H, &[2]));
    assert!(!commutes(Gate::Rz(0.3), &[1]));
    assert!(!commutes(Gate::Ry(0.3), &[0]));
    assert!(!commutes(Gate::Rzz(0.3), &[0, 1]));
    assert!(!commutes(Gate::H, &[0]));
    assert!(!commutes(Gate::Cx, &[1, 0]));
}

fn plan_for(circuit: &Circuit, params: &Parameters) -> SweepPlan {
    let mut linked: Vec<usize> = params.links().iter().map(|l| l.instruction).collect();
    linked.sort_unstable();
    let start = linked[0];
    let sweep: Vec<usize> = (start..circuit.instructions.len()).collect();
    let trainable: Vec<bool> = sweep
        .iter()
        .map(|i| linked.binary_search(i).is_ok())
        .collect();
    let footprints: Vec<Footprint> = sweep
        .iter()
        .map(|&i| {
            let Instruction::Gate { gate, targets } = &circuit.instructions[i] else {
                unreachable!()
            };
            Footprint::of(gate, targets)
        })
        .collect();
    plan_sweep(&footprints, &trainable, circuit.num_qubits)
}

// Interleaved Ry and Rz on each qubit evaluate as one Rz step and one Ry
// step per layer, where a run that must commute internally splits at every
// qubit.
#[test]
fn a_hardware_efficient_layer_takes_two_steps() {
    let (n, layers) = (8, 3);
    let circuit = crate::circuits::hardware_efficient_ansatz(n, layers, 7);
    let plan = plan_for(&circuit, &Parameters::all_rotations(&circuit));
    assert_eq!(plan.evaluate.len(), 2 * n * layers);
    assert!(
        plan.last_step <= 2 * layers,
        "{} steps for {layers} layers",
        plan.last_step + 1
    );
    let stretches = plan
        .invert
        .iter()
        .map(|&(t, _)| t)
        .collect::<std::collections::BTreeSet<_>>();
    assert!(stretches.len() <= 2 * layers);
}

#[test]
fn a_qaoa_layer_takes_two_steps() {
    let circuit = crate::circuits::qaoa_circuit(8, 3, 7);
    let plan = plan_for(&circuit, &Parameters::all_rotations(&circuit));
    assert_eq!(plan.last_step, 5);
}

#[test]
fn the_plan_never_inverts_the_earliest_trainable_gate_or_an_idle_one() {
    let mut c = Circuit::new(3, 0);
    c.add_gate(Gate::Ry(0.4), &[0]);
    c.add_gate(Gate::H, &[2]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Rz(0.7), &[1]);
    let mut params = Parameters::new(2);
    params.link(0, 0);
    params.link(3, 1);

    let plan = plan_for(&c, &params);
    let inverted: Vec<usize> = plan.invert.iter().map(|&(_, s)| s).collect();
    assert_eq!(inverted, [3, 2]);
    assert_eq!(plan.last_step, 1);
}

fn assert_adjoint_matches_shift(circuit: &Circuit, ham: &PauliObservable, params: &Parameters) {
    let adjoint = run_expectation_gradient(circuit, ham, params, 42).unwrap();
    let shift = run_expectation_gradient_shift(circuit, ham, params, 42).unwrap();
    let n = circuit.num_qubits;
    assert!((adjoint.value - shift.value).abs() < 1e-10, "{n}q value");
    for (slot, (got, want)) in adjoint.gradient.iter().zip(&shift.gradient).enumerate() {
        assert!(
            (got - want).abs() < 1e-10,
            "{n}q slot {slot}: {got} vs {want}"
        );
    }
}

fn mixed_hamiltonian(n: usize) -> PauliObservable {
    PauliObservable::from_terms(
        (0..n - 1)
            .map(|q| {
                (
                    0.5 + 0.1 * q as f64,
                    vec![PauliTerm::z(q), PauliTerm::z(q + 1)],
                )
            })
            .chain([
                (0.7, vec![PauliTerm::x(1)]),
                (-0.4, vec![PauliTerm::y(0), PauliTerm::x(n - 1)]),
            ]),
    )
    .unwrap()
}

// Widths on both sides of the fusion floors, so the inverted stretches run
// both unfused and through the 1q, 2q, and batch passes.
#[test]
fn frontier_sweep_matches_parameter_shift_on_hea_and_qaoa() {
    for n in [5, 12, 16] {
        let ham = mixed_hamiltonian(n);
        let (hea, shared) = hea_with_shared_slots(n);
        assert_adjoint_matches_shift(&hea, &ham, &shared);
        assert_adjoint_matches_shift(&hea, &ham, &Parameters::all_rotations(&hea));

        let qaoa = crate::circuits::qaoa_circuit(n, 2, 11);
        let mut params = Parameters::new(4);
        for (k, link) in Parameters::all_rotations(&qaoa).links().iter().enumerate() {
            let layer = k / (2 * n - 1);
            let mixer = k % (2 * n - 1) >= n - 1;
            params.link(link.instruction, 2 * layer + usize::from(mixer));
        }
        assert_adjoint_matches_shift(&qaoa, &ham, &params);
    }
}

// Fixed gates of every commutation kind sit between trainable ones, some
// trainable gates share a slot, one rotation stays fixed, and a fixed
// prefix precedes the earliest trainable gate.
#[test]
fn frontier_sweep_matches_parameter_shift_with_fixed_gates_between() {
    use crate::sim::unified_pauli::PauliAxis;
    for n in [4, 12, 16] {
        let mut c = Circuit::new(n, 0);
        for q in 0..n {
            c.add_gate(Gate::H, &[q]);
        }
        for layer in 0..2 {
            for q in 0..n {
                let angle = 0.3 + 0.17 * (q + layer * n) as f64;
                c.add_gate(Gate::Ry(angle), &[q]);
                c.add_gate(if q % 3 == 0 { Gate::T } else { Gate::SX }, &[q]);
                c.add_gate(Gate::Rz(angle * 0.5), &[q]);
            }
            for q in (layer..n - 1).step_by(2) {
                c.add_gate(Gate::Cx, &[q, q + 1]);
                c.add_gate(Gate::Rzz(0.2 + 0.05 * q as f64), &[q, q + 1]);
            }
            c.add_gate(Gate::Cz, &[0, n - 1]);
            c.add_gate(Gate::Swap, &[1, 2]);
            c.add_gate(Gate::P(0.6), &[n - 1]);
            c.add_pauli_rotation(
                0.45,
                &[
                    PauliTerm::new(0, PauliAxis::X),
                    PauliTerm::new(2, PauliAxis::Y),
                    PauliTerm::new(3, PauliAxis::Z),
                ],
            );
            c.add_gate(Gate::Rx(0.9), &[n / 2]);
        }

        let mut params = Parameters::new(5);
        let rotations = c
                .instructions
                .iter()
                .enumerate()
                .filter(|(_, inst)| {
                    matches!(inst, Instruction::Gate { gate, .. } if gate.pauli_generator().is_some())
                })
                .map(|(i, _)| i)
                .collect::<Vec<_>>();
        for (k, &i) in rotations.iter().enumerate() {
            if k % 7 != 3 {
                params.link(i, k % 5);
            }
        }
        assert_adjoint_matches_shift(&c, &mixed_hamiltonian(n), &params);
    }
}

#[test]
fn a_full_light_cone_borrows_the_circuit_it_was_cut_from() {
    let mut c = Circuit::new(2, 1);
    c.add_gate(Gate::Rx(0.3), &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Ry(0.7), &[1]);

    let all: Vec<usize> = (0..c.instructions.len()).collect();
    assert!(matches!(kept_subcircuit(&c, &all), Cow::Borrowed(_)));

    let pruned = kept_subcircuit(&c, &[0, 2]);
    assert!(matches!(pruned, Cow::Owned(_)));
    assert_eq!(pruned.num_qubits, c.num_qubits);
    assert_eq!(pruned.num_classical_bits, c.num_classical_bits);
    let gates: Vec<&Gate> = pruned
        .instructions
        .iter()
        .map(|inst| {
            let Instruction::Gate { gate, .. } = inst else {
                unreachable!()
            };
            gate
        })
        .collect();
    assert!(matches!(gates.as_slice(), [Gate::Rx(_), Gate::Ry(_)]));
}

fn assert_gradients_close(label: &str, got: &ExpectationGradient, want: &ExpectationGradient) {
    assert!((got.value - want.value).abs() < 1e-10, "{label} value");
    assert_eq!(got.gradient.len(), want.gradient.len(), "{label} length");
    for (slot, (g, w)) in got.gradient.iter().zip(&want.gradient).enumerate() {
        assert!((g - w).abs() < 1e-10, "{label} slot {slot}: {g} vs {w}");
    }
}

fn split_cone_tensor_circuit(n: usize) -> (Circuit, Parameters, Vec<f64>) {
    let mut c = Circuit::new(n, 0);
    // Shallow 2-qubit component on qubits 0..2 so <Z(0)> stays well under the TN peak cap.
    c.add_gate(Gate::Ry(0.41), &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Rz(0.73), &[1]);
    // Deep brickwork on qubits 2..n so wide observables exceed AUTO_EXPECTATION_PEAK_BOUND.
    for layer in 0..8 {
        for q in 2..n {
            c.add_gate(Gate::Ry(0.31 + 0.05 * q as f64), &[q]);
            c.add_gate(Gate::Rz(0.57), &[q]);
        }
        for q in (2 + (layer % 2)..n - 1).step_by(2) {
            c.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    let mut params = Parameters::new(3);
    params.link(0, 0);
    params.link(2, 1);
    let mut extra_links = 0usize;
    for (idx, inst) in c.instructions.iter().enumerate().skip(3) {
        if matches!(
            inst,
            Instruction::Gate {
                gate: Gate::Ry(_),
                ..
            }
        ) && extra_links < 4
        {
            params.link(idx, 2);
            extra_links += 1;
        }
    }
    let values = vec![0.41, 0.73, 0.31];
    (c, params, values)
}

#[test]
fn prepared_shift_caches_tensor_vs_sv_verdict_once_per_call() {
    let n = super::super::route::TENSOR_ROUTE_MIN_QUBITS.max(18);
    let (template, params, values) = split_cone_tensor_circuit(n);
    let dense_obs =
        PauliObservable::from_terms([(1.0, (2..n).map(PauliTerm::z).collect::<Vec<_>>())]).unwrap();
    let shallow_obs = PauliObservable::from_terms([(1.0, vec![PauliTerm::z(0)])]).unwrap();

    let mut auto_prep = PreparedCircuit::new(template.clone(), params.clone()).unwrap();
    let mut sv_prep =
        PreparedCircuit::with_backend(template, params.clone(), BackendKind::Statevector).unwrap();
    // The shifted runs themselves, which `Auto` skips where the gradient compiles.
    let mut auto_shift = |obs: &PauliObservable| {
        let (links, slots) = (params.links(), params.num_slots());
        prepared_shift(
            &mut auto_prep,
            &values,
            links,
            slots,
            obs.terms(),
            42,
            false,
            false,
        )
        .unwrap()
    };

    super::super::batch::TENSOR_EXPECTATION_DECISIONS.with(|c| c.set(0));
    let dense_auto = auto_shift(&dense_obs);
    let decisions = super::super::batch::TENSOR_EXPECTATION_DECISIONS.with(|c| c.get());
    assert_eq!(
        decisions, 1,
        "held SV fallback must decide TN vs SV only once per prepared_shift call"
    );
    let dense_sv = sv_prep
        .expectation_gradient_shift(&values, &dense_obs, 42)
        .unwrap();
    assert_gradients_close("dense fallback", &dense_auto, &dense_sv);

    // The next call on the same PreparedCircuit with a shallow observable must not be stuck on UseHeld.
    super::super::batch::TENSOR_EXPECTATION_DECISIONS.with(|c| c.set(0));
    let shallow_auto = auto_shift(&shallow_obs);
    let tn_decisions = super::super::batch::TENSOR_EXPECTATION_DECISIONS.with(|c| c.get());
    assert!(
        tn_decisions > 1,
        "shallow observable on the same PreparedCircuit must re-enter TN path"
    );
    let shallow_sv = sv_prep
        .expectation_gradient_shift(&values, &shallow_obs, 42)
        .unwrap();
    assert_gradients_close("shallow tn", &shallow_auto, &shallow_sv);
}

#[test]
fn prepared_shift_split_workers_matches_sequential_at_tensor_width() {
    let n = super::super::route::TENSOR_ROUTE_MIN_QUBITS.max(18);
    let (template, params, _) = split_cone_tensor_circuit(n);
    let sites = slot_per_link(&params);
    let base = sites.values(&template).unwrap();
    let mut seq_prep = PreparedCircuit::new(template.clone(), sites.clone()).unwrap();
    let mut par_prep = PreparedCircuit::new(template, sites).unwrap();

    for (label, obs) in [
        (
            "dense_held",
            PauliObservable::from_terms([(1.0, (2..n).map(PauliTerm::z).collect::<Vec<_>>())])
                .unwrap(),
        ),
        (
            "shallow_tn",
            PauliObservable::from_terms([(1.0, vec![PauliTerm::z(0)])]).unwrap(),
        ),
    ] {
        let seq = prepared_shift(
            &mut seq_prep,
            &base,
            params.links(),
            params.num_slots(),
            obs.terms(),
            42,
            false,
            false,
        )
        .unwrap();
        let par = prepared_shift(
            &mut par_prep,
            &base,
            params.links(),
            params.num_slots(),
            obs.terms(),
            42,
            false,
            true,
        )
        .unwrap();
        assert_gradients_close(label, &par, &seq);
    }
}

/// Every bindable kind between fixed gates, a third of the angles at 0, pi/2 or pi.
fn mixed_rotation_circuit(n: usize, seed: u64) -> Circuit {
    use rand::{RngExt, SeedableRng};
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
    let special = [0.0, std::f64::consts::FRAC_PI_2, std::f64::consts::PI];
    let mut c = Circuit::new(n, 0);
    for _ in 0..4 * n {
        let angle = if rng.random_range(0..3) == 0 {
            special[rng.random_range(0..3)]
        } else {
            rng.random::<f64>() * 6.0 - 3.0
        };
        let a = rng.random_range(0..n);
        let b = (a + rng.random_range(1..n)) % n;
        match rng.random_range(0..12) {
            0 => c.add_gate(Gate::Rx(angle), &[a]),
            1 => c.add_gate(Gate::Ry(angle), &[a]),
            2 => c.add_gate(Gate::Rz(angle), &[a]),
            3 => c.add_gate(Gate::P(angle), &[a]),
            4 => c.add_gate(Gate::Rzz(angle), &[a, b]),
            5 => c.add_pauli_rotation(angle, &[PauliTerm::x(a), PauliTerm::y(b)]),
            6 => c.add_gate(Gate::H, &[a]),
            7 => c.add_gate(Gate::T, &[a]),
            8 => c.add_gate(Gate::S, &[a]),
            9 => c.add_gate(Gate::Cz, &[a, b]),
            10 => c.add_gate(Gate::Swap, &[a, b]),
            _ => c.add_gate(Gate::Cx, &[a, b]),
        };
    }
    c
}

#[test]
fn a_term_left_out_of_a_shift_does_not_move() {
    let n = 5;
    let hamiltonian = mixed_hamiltonian(n);
    let observables: Vec<Vec<PauliTerm>> =
        hamiltonian.terms().iter().map(|(_, t)| t.clone()).collect();
    let values = |c: &Circuit| {
        super::super::run_expectation_values_with(
            BackendKind::Statevector,
            c,
            &observables,
            42,
            &ResolvedLimits::process_default(),
        )
        .unwrap()
    };
    let mut left_out = 0;
    for seed in 0..60 {
        let circuit = mixed_rotation_circuit(n, seed);
        let params = Parameters::all_rotations(&circuit);
        let selected = shift_terms(&circuit, params.links(), &observables, true);
        for (link, terms) in params.links().iter().zip(&selected) {
            let ShiftTerms::Only(kept) = terms else {
                continue;
            };
            let at = |delta: f64| {
                let mut shifted = circuit.clone();
                *angle_mut(&mut shifted.instructions[link.instruction]) += delta;
                values(&shifted)
            };
            let (plus, minus) = (at(1.1), at(-0.4));
            for index in (0..observables.len()).filter(|index| !kept.contains(index)) {
                left_out += 1;
                assert!(
                    (plus[index] - minus[index]).abs() < 1e-12,
                    "seed {seed} instruction {} term {index}",
                    link.instruction
                );
            }
        }
    }
    assert!(left_out > 500, "only {left_out} terms left out");
}

#[test]
fn per_term_shift_matches_the_adjoint_at_special_angles() {
    let n = 5;
    let hamiltonian = mixed_hamiltonian(n);
    for seed in 0..40 {
        let circuit = mixed_rotation_circuit(n, seed);
        let params = Parameters::all_rotations(&circuit);
        let adjoint = run_expectation_gradient(&circuit, &hamiltonian, &params, 42).unwrap();
        for kind in [BackendKind::TensorNetwork, BackendKind::Statevector] {
            let shift = crate::simulate(&circuit)
                .backend(kind.clone())
                .seed(42)
                .expectation_gradient_shift(&hamiltonian, &params)
                .unwrap();
            assert_gradients_close(&format!("seed {seed} {kind:?}"), &shift, &adjoint);
        }
    }
}

#[test]
fn a_shift_reads_only_the_terms_its_gate_can_move() {
    let n = 6;
    let circuit = crate::circuits::qaoa_circuit(n, 1, 7);
    let observables: Vec<Vec<PauliTerm>> = (0..n - 1)
        .map(|q| vec![PauliTerm::z(q), PauliTerm::z(q + 1)])
        .collect();
    let links: Vec<ParamLink> = vec![ParamLink::new(0, 0), ParamLink::new(n - 1, 1)];
    assert_eq!(
        shift_terms(&circuit, &links, &observables, true),
        [ShiftTerms::Only(vec![0, 1]), ShiftTerms::Only(vec![0])]
    );
    assert_eq!(
        shift_terms(&circuit, &links, &observables, false),
        [ShiftTerms::All, ShiftTerms::All]
    );

    let mut trailing = circuit;
    trailing.add_gate(Gate::Rz(0.3), &[0]);
    let last = [ParamLink::new(trailing.instructions.len() - 1, 0)];
    for per_term in [true, false] {
        assert!(shift_terms(&trailing, &last, &observables, per_term)[0].is_empty());
    }
}

fn shift_compiles(
    circuit: &Circuit,
    ham: &PauliObservable,
    params: &Parameters,
    reuse: ShiftReuse,
) -> bool {
    compile_shift(&BackendKind::Auto, circuit, ham.terms(), params, reuse).is_some()
}

/// Rotations and Paulis on every axis, a constant, and a zero coefficient.
fn every_axis_observable(n: usize) -> PauliObservable {
    PauliObservable::from_terms([
        (0.75, vec![PauliTerm::z(0), PauliTerm::z(1)]),
        (-0.4, vec![PauliTerm::x(n - 1)]),
        (0.3, vec![PauliTerm::y(1), PauliTerm::z(n - 2)]),
        (0.0, vec![PauliTerm::x(2)]),
        (0.15, vec![]),
    ])
    .unwrap()
}

#[test]
fn compiled_shift_matches_the_shifted_runs() {
    let n = 10;
    let ham = every_axis_observable(n);
    let mut checked = 0;
    for circuit in [
        crate::circuits::qaoa_circuit(n, 1, 7),
        crate::circuits::hardware_efficient_ansatz(n, 1, 7),
        mixed_rotation_circuit(n, 3),
        mixed_rotation_circuit(n, 11),
    ] {
        let params = Parameters::all_rotations(&circuit);
        let Some(compiled) = compile_shift(
            &BackendKind::Auto,
            &circuit,
            ham.terms(),
            &params,
            ShiftReuse::Held,
        ) else {
            continue;
        };
        checked += 1;
        let (value, gradient) = compiled.evaluate(None);
        let got = ExpectationGradient { value, gradient };
        assert_gradients_close("template", &got, &shift_by_runs(&circuit, &ham, &params));

        let mut values = params.values(&circuit).unwrap();
        for (k, value) in values.iter_mut().enumerate() {
            *value = 0.9 * *value - 0.17 * (k % 5) as f64;
        }
        let mut bound = circuit.clone();
        params.bind_into(&circuit, &values, &mut bound).unwrap();
        let (value, gradient) = compiled.evaluate(Some(&values));
        let got = ExpectationGradient { value, gradient };
        assert_gradients_close("rebound", &got, &shift_by_runs(&bound, &ham, &params));
    }
    assert!(checked >= 3, "only {checked} circuits compiled");
}

// Slots drive several gates at their own scale and offset, one gate has two links, and
// the prepared circuit must follow every binding rather than the template's angles.
#[test]
fn prepared_compiled_shift_follows_each_binding() {
    let n = 10;
    let template = crate::circuits::qaoa_circuit(n, 1, 7);
    let all = Parameters::all_rotations(&template);
    let mut links: Vec<ParamLink> = all
        .links()
        .iter()
        .enumerate()
        .map(|(k, link)| ParamLink {
            instruction: link.instruction,
            slot: k % 3,
            scale: 1.0 - 0.4 * (k % 4) as f64,
            offset: 0.05 * k as f64,
        })
        .collect();
    links.push(ParamLink {
        slot: 3,
        ..links[0]
    });
    let params = Parameters::from_links(links, 4);
    let ham = every_axis_observable(n);
    assert!(shift_compiles(&template, &ham, &params, ShiftReuse::Held));

    let mut auto = PreparedCircuit::new(template.clone(), params.clone()).unwrap();
    let mut runs =
        PreparedCircuit::with_backend(template, params, BackendKind::Statevector).unwrap();
    let points = [
        [0.3, -0.8, 1.1, 0.2],
        [0.0, 0.0, 0.0, 0.0],
        [1.9, 0.4, -0.6, -1.3],
    ];
    let batch = auto
        .expectation_gradient_shift_many(&points, &ham, 42)
        .unwrap();
    for (values, row) in points.iter().zip(&batch) {
        let got = auto.expectation_gradient_shift(values, &ham, 42).unwrap();
        let want = runs.expectation_gradient_shift(values, &ham, 42).unwrap();
        assert_gradients_close("binding", &got, &want);
        assert_eq!(&got, row);
    }

    let other = z_obs(4);
    let got = auto
        .expectation_gradient_shift(&points[0], &other, 42)
        .unwrap();
    let want = runs
        .expectation_gradient_shift(&points[0], &other, 42)
        .unwrap();
    assert_gradients_close("another observable", &got, &want);
    assert!(
        auto.expectation_gradient_shift(&points[0][..2], &other, 42)
            .is_err()
    );
    assert!(
        auto.expectation_gradient_shift(&[f64::NAN; 4], &other, 42)
            .is_err()
    );
    assert!(
        auto.expectation_gradient_shift(&points[0], &z_obs(n), 42)
            .is_err()
    );
}

/// Two Trotter steps of a square Ising lattice pulled back from its global Z parity.
fn lattice_parity(rows: usize, cols: usize) -> (Circuit, PauliObservable) {
    let n = rows * cols;
    let mut circuit = Circuit::new(n, 0);
    for step in 0..2 {
        let angle = 0.3 + 0.1 * step as f64;
        for q in 0..n {
            if q % cols + 1 < cols {
                circuit.add_pauli_rotation(angle, &[PauliTerm::x(q), PauliTerm::x(q + 1)]);
            }
            if q + cols < n {
                circuit.add_pauli_rotation(angle, &[PauliTerm::x(q), PauliTerm::x(q + cols)]);
            }
        }
        for q in 0..n {
            circuit.add_gate(Gate::Rz(0.5 - angle + 0.02 * q as f64), &[q]);
            circuit.add_gate(Gate::Rx(0.9 * angle), &[q]);
        }
    }
    let parity = PauliObservable::from_terms([(1.0, (0..n).map(PauliTerm::z).collect())]);
    (circuit, parity.unwrap())
}

#[test]
fn a_shift_too_wide_for_the_plain_dag_compiles_to_the_quotient() {
    let (circuit, parity) = lattice_parity(2, 9);
    let params = Parameters::all_rotations(&circuit);
    for reuse in [ShiftReuse::Once, ShiftReuse::Held] {
        let compiled = compile_shift(&BackendKind::Auto, &circuit, parity.terms(), &params, reuse);
        assert!(compiled.is_some(), "{reuse:?}");
    }
    let plain = PauliDagOptions::default()
        .with_max_terms(4 * SHIFT_DAG_MAX_TERMS)
        .with_prune_threshold(0.0);
    let plain = PauliDagAd::compile(&circuit, &parity, &params, None, &plain).unwrap();
    assert!(!plain.is_exact(), "the plain DAG holds too many strings");
    let want = shift_by_runs(&circuit, &parity, &params);
    let got = run_expectation_gradient_shift(&circuit, &parity, &params, 42).unwrap();
    assert_gradients_close("once", &got, &want);

    let exact = crate::sim::simulate(&circuit).seed(42).require_exact();
    let plan = exact
        .plan(crate::sim::Query::GradientShift {
            hamiltonian: &parity,
            parameters: &params,
        })
        .unwrap();
    assert_eq!(
        plan.backend,
        crate::sim::ResolvedBackend::DeterministicPauli
    );
    let exact = crate::sim::simulate(&circuit).seed(42).require_exact();
    assert!(exact.expectation_gradient_shift(&parity, &params).is_ok());

    let mut prepared = PreparedCircuit::new(circuit.clone(), params.clone()).unwrap();
    let mut values = params.values(&circuit).unwrap();
    for value in &mut values {
        *value = 0.4 - 1.3 * *value;
    }
    let bound = params.bind(&circuit, &values).unwrap();
    let want = shift_by_runs(&bound, &parity, &params);
    for _ in 0..2 {
        let got = prepared
            .expectation_gradient_shift(&values, &parity, 42)
            .unwrap();
        assert_gradients_close("held", &got, &want);
    }
}

#[test]
fn a_prepared_quotient_is_held_until_the_request_changes() {
    use crate::engines::unified_pauli::quotient::PauliQuotientOptions;
    let (circuit, parity) = lattice_parity(2, 5);
    let params = Parameters::all_rotations(&circuit);
    let values = params.values(&circuit).unwrap();
    let mut prepared = PreparedCircuit::new(circuit.clone(), params).unwrap();
    let auto = PauliQuotientOptions::default();
    let first = prepared.compile_pauli_quotient(&parity, &auto).unwrap();
    let again = prepared.compile_pauli_quotient(&parity, &auto).unwrap();
    assert!(Arc::ptr_eq(&first, &again));
    let want = prepared.expectation_gradient(&values, &parity, 42).unwrap();
    let (value, gradient) = first.eval_and_grad(&values).unwrap();
    assert_gradients_close("prepared", &ExpectationGradient { value, gradient }, &want);

    let weighted = PauliObservable::from_terms([(2.0, parity.terms()[0].1.clone())]).unwrap();
    let double = prepared.compile_pauli_quotient(&weighted, &auto).unwrap();
    assert!(!Arc::ptr_eq(&first, &double));
    assert!((double.eval(&values).unwrap() - 2.0 * value).abs() < 1e-12);

    let tight = auto.clone().with_max_terms(4);
    let refused = prepared
        .compile_pauli_quotient(&parity, &tight)
        .unwrap_err();
    assert!(matches!(refused, PrismError::ResourceLimit(_)));
    let held = prepared
        .compile_pauli_quotient(&parity, &tight)
        .unwrap_err();
    assert_eq!(refused, held);
    assert!(prepared.compile_pauli_quotient(&parity, &auto).is_ok());

    let noise = NoiseModel::uniform_depolarizing(&circuit, 0.01);
    let mut noisy = prepared.noise(noise).unwrap();
    let refused = noisy.compile_pauli_quotient(&parity, &auto).unwrap_err();
    assert!(matches!(refused, PrismError::IncompatibleBackend { .. }));
}

#[test]
fn a_shift_that_spreads_too_far_runs_the_shifted_evaluations() {
    let n = 12;
    let circuit = crate::circuits::hardware_efficient_ansatz(n, 6, 7);
    let params = Parameters::all_rotations(&circuit);
    let ham = every_axis_observable(n);
    for reuse in [ShiftReuse::Once, ShiftReuse::Held] {
        assert!(!shift_compiles(&circuit, &ham, &params, reuse));
    }
    let want = shift_by_runs(&circuit, &ham, &params);
    let got = run_expectation_gradient_shift(&circuit, &ham, &params, 42).unwrap();
    assert_gradients_close("declined", &got, &want);
    let mut prepared = PreparedCircuit::new(circuit.clone(), params.clone()).unwrap();
    let values = params.values(&circuit).unwrap();
    for _ in 0..2 {
        let got = prepared
            .expectation_gradient_shift(&values, &ham, 42)
            .unwrap();
        assert_gradients_close("declined, held", &got, &want);
    }
}

#[test]
fn only_auto_compiles_a_shift() {
    let circuit = crate::circuits::qaoa_circuit(12, 1, 7);
    let params = Parameters::all_rotations(&circuit);
    let ham = z_obs(0);
    assert!(shift_compiles(&circuit, &ham, &params, ShiftReuse::Once));
    for kind in [
        BackendKind::Statevector,
        BackendKind::Sparse,
        BackendKind::Mps { max_bond_dim: 8 },
    ] {
        let compiled = compile_shift(&kind, &circuit, ham.terms(), &params, ShiftReuse::Held);
        assert!(compiled.is_none());
    }
}

#[test]
fn a_batch_of_compiled_shifts_matches_one_binding_at_a_time() {
    let circuit = crate::circuits::hardware_efficient_ansatz(12, 3, 7);
    let params = Parameters::all_rotations(&circuit);
    let terms = (0..11).map(|q| (0.5, vec![PauliTerm::z(q), PauliTerm::z(q + 1)]));
    let ham = PauliObservable::from_terms(terms).unwrap();
    let mut prepared = PreparedCircuit::new(circuit.clone(), params.clone()).unwrap();
    let start = params.values(&circuit).unwrap();
    let mut points: Vec<Vec<f64>> = (0..200)
        .map(|b| start.iter().map(|v| v + 0.01 * b as f64).collect())
        .collect();
    let got = prepared
        .expectation_gradient_shift_many(&points, &ham, 42)
        .unwrap();
    for (values, got) in points.iter().zip(&got) {
        let want = prepared
            .expectation_gradient_shift(values, &ham, 42)
            .unwrap();
        assert_eq!(*got, want);
    }
    points[150].pop();
    points[170][0] = f64::NAN;
    let first = prepared
        .expectation_gradient_shift(&points[150], &ham, 42)
        .unwrap_err();
    let batch = prepared
        .expectation_gradient_shift_many(&points, &ham, 42)
        .unwrap_err();
    assert_eq!(batch.to_string(), first.to_string());
}
