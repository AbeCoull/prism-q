//! The compiled graph: values, gradients, limits.

use super::super::run_pauli_quotient;
use super::super::{CompiledPauliQuotient, PauliQuotientOptions, QuotientOrdering};
use super::*;
use crate::circuit::Circuit;
use crate::error::{PrismError, ResourceKind};
use crate::gates::Gate;
use crate::sim::gradient::run_expectation_gradient;
use crate::{Parameters, PauliObservable, PauliTerm};

const ORDERINGS: [QuotientOrdering; 5] = [
    QuotientOrdering::Auto,
    QuotientOrdering::Original,
    QuotientOrdering::Greedy,
    QuotientOrdering::Wavefront,
    QuotientOrdering::Beam,
];

fn options(ordering: QuotientOrdering) -> PauliQuotientOptions {
    PauliQuotientOptions::default().with_ordering(ordering)
}

/// Clifford gates, fixed rotations and rotations sharing `slots` parameters through links
/// of either sign with offsets.
fn mixed_circuit(
    rng: &mut ChaCha8Rng,
    n: usize,
    gates: usize,
    slots: usize,
) -> (Circuit, Parameters) {
    let mut c = Circuit::new(n, 0);
    let mut params = Parameters::new(slots);
    for _ in 0..gates {
        let q = rng.random_range(0..n);
        let r = (q + rng.random_range(1..n)) % n;
        let angle = rng.random::<f64>() * 6.0 - 3.0;
        let linked = match rng.random_range(0..16) {
            0 => {
                c.add_gate(Gate::H, &[q]);
                false
            }
            1 => {
                c.add_gate(Gate::S, &[q]);
                false
            }
            2 | 3 => {
                c.add_gate(Gate::Cx, &[q, r]);
                false
            }
            4 => {
                c.add_gate(Gate::Cz, &[q, r]);
                false
            }
            5 => {
                c.add_gate(Gate::T, &[q]);
                false
            }
            6 => {
                c.add_gate(Gate::SXdg, &[q]);
                false
            }
            7 => {
                c.add_gate(Gate::Ry(angle), &[q]);
                false
            }
            8 => {
                c.add_gate(Gate::Rz(std::f64::consts::FRAC_PI_2), &[q]);
                true
            }
            9 => {
                c.add_gate(Gate::P(angle), &[q]);
                true
            }
            10 | 11 => {
                c.add_gate(Gate::Rx(angle), &[q]);
                true
            }
            12 => {
                c.add_gate(Gate::Ry(angle), &[q]);
                true
            }
            13 => {
                c.add_gate(Gate::Rzz(angle), &[q, r]);
                true
            }
            _ => {
                let letters = [PauliTerm::x, PauliTerm::y, PauliTerm::z];
                let factors: Vec<PauliTerm> =
                    (0..n).map(|q| letters[rng.random_range(0..3)](q)).collect();
                c.add_pauli_rotation(angle, &factors);
                true
            }
        };
        if linked {
            let scale = [1.0, -1.0, 0.5, -2.0][rng.random_range(0..4)];
            let offset = [0.0, 0.7][rng.random_range(0..2)];
            params.link_affine(
                c.instructions.len() - 1,
                rng.random_range(0..slots),
                scale,
                offset,
            );
        }
    }
    (c, params)
}

fn mixed_observable(rng: &mut ChaCha8Rng, n: usize) -> PauliObservable {
    let terms = (0..4).map(|k| {
        let factors = (0..n)
            .filter_map(|q| match rng.random_range(0..5) {
                0 => Some(PauliTerm::x(q)),
                1 => Some(PauliTerm::y(q)),
                2 => Some(PauliTerm::z(q)),
                _ => None,
            })
            .collect::<Vec<_>>();
        (0.8 - 0.5 * k as f64, if k == 3 { vec![] } else { factors })
    });
    PauliObservable::from_terms(terms.collect::<Vec<_>>()).unwrap()
}

#[test]
fn values_and_gradients_match_the_statevector_adjoint() {
    let mut rng = seeded(42);
    let mut largest = 0.0f64;
    for case in 0..60 {
        let n = 2 + case % 5;
        let slots = 6;
        let (template, params) = mixed_circuit(&mut rng, n, 30, slots);
        let h = mixed_observable(&mut rng, n);
        let bindings: Vec<Vec<f64>> = (0..11)
            .map(|k| {
                (0..slots)
                    .map(|_| match k {
                        0 => 0.0,
                        1 => std::f64::consts::FRAC_PI_2 * f64::from(rng.random_range(-4..5)),
                        _ => rng.random::<f64>() * 7.0 - 3.5,
                    })
                    .collect()
            })
            .collect();
        let want: Vec<_> = bindings
            .iter()
            .map(|v| {
                let bound = params.bind(&template, v).unwrap();
                run_expectation_gradient(&bound, &h, &params, 42).unwrap()
            })
            .collect();
        for ordering in ORDERINGS {
            for antiunitary in [false, true] {
                let options = options(ordering)
                    .with_antiunitary(antiunitary)
                    .with_expected_evaluations(1 + 20 * (case % 2));
                let compiled =
                    CompiledPauliQuotient::compile(&template, &h, &params, &options).unwrap();
                let many = compiled.eval_many(&bindings).unwrap();
                let grads = compiled.eval_and_grad_many(&bindings).unwrap();
                for (k, want) in want.iter().enumerate() {
                    let single = compiled.eval(&bindings[k]).unwrap();
                    let (value, gradient) = &grads[k];
                    for got in [single, many[k], *value] {
                        assert!(
                            (got - want.value).abs() < 1e-11,
                            "case {case} {ordering:?} binding {k}: {got} against {}",
                            want.value
                        );
                    }
                    for (g, w) in gradient.iter().zip(&want.gradient) {
                        assert!(
                            (g - w).abs() < 1e-10,
                            "case {case} {ordering:?}: {g} against {w}"
                        );
                        largest = largest.max(g.abs());
                    }
                }
                if !antiunitary {
                    let bound = params.bind(&template, &bindings[5]).unwrap();
                    let fixed = run_pauli_quotient(&bound, &h, &options).unwrap();
                    assert!((fixed.value - want[5].value).abs() < 1e-11);
                }
            }
        }
    }
    assert!(largest > 0.5, "the gradients are not all trivial");
}

/// `n`-site chain circuit in gate form, with one parameter per gate.
fn chain_circuit(n: usize, rounds: usize) -> (Circuit, Parameters) {
    let mut c = Circuit::new(n, 0);
    for r in 0..rounds {
        for q in 0..n - 1 {
            c.add_pauli_rotation(
                0.4 + 0.1 * r as f64,
                &[PauliTerm::x(q), PauliTerm::x(q + 1)],
            );
        }
        for q in 0..n {
            c.add_gate(Gate::Rz(0.3 + 0.01 * q as f64), &[q]);
        }
        for q in 0..n {
            c.add_gate(Gate::Rx(0.7 - 0.1 * r as f64), &[q]);
        }
    }
    let params = Parameters::all_rotations(&c);
    (c, params)
}

fn z_parity(n: usize) -> PauliObservable {
    PauliObservable::from_terms([(1.0, (0..n).map(PauliTerm::z).collect())]).unwrap()
}

#[test]
fn chain_parity_agrees_with_dense_and_stays_small_past_it() {
    let (c, params) = chain_circuit(10, 3);
    let h = z_parity(10);
    let values = params.values(&c).unwrap();
    let want = run_expectation_gradient(&c, &h, &params, 42).unwrap();
    let compiled =
        CompiledPauliQuotient::compile(&c, &h, &params, &options(QuotientOrdering::Auto)).unwrap();
    let (value, gradient) = compiled.eval_and_grad(&values).unwrap();
    assert!((value - want.value).abs() < 1e-12);
    for (g, w) in gradient.iter().zip(&want.gradient) {
        assert!((g - w).abs() < 1e-12);
    }

    let mut peaks = Vec::new();
    for n in [16, 40, 128] {
        let (c, params) = chain_circuit(n, 3);
        let compiled = CompiledPauliQuotient::compile(
            &c,
            &z_parity(n),
            &params,
            &options(QuotientOrdering::Auto),
        )
        .unwrap();
        let report = compiled.report();
        assert_eq!(report.original_width, 2 * n as u32);
        assert!(report.width <= 8, "{n} sites: {} bits", report.width);
        peaks.push(report.peak_terms);
    }
    assert_eq!(
        peaks[1], peaks[2],
        "the strings held do not grow with the chain"
    );
}

#[test]
fn limits_stop_a_compile_with_the_resource_that_ran_out() {
    let (c, params) = chain_circuit(12, 3);
    let h = z_parity(12);
    let base = || options(QuotientOrdering::Original);
    let cases = [
        (base().with_max_terms(8), ResourceKind::Terms),
        (base().with_max_nodes(8), ResourceKind::Nodes),
        (base().with_max_edges(8), ResourceKind::Edges),
        (base().with_max_compile_bytes(500), ResourceKind::HostBytes),
        (
            options(QuotientOrdering::Auto).with_max_workspace_bytes(64),
            ResourceKind::HostBytes,
        ),
        (
            options(QuotientOrdering::Auto).with_max_edges(100),
            ResourceKind::Edges,
        ),
    ];
    for (options, resource) in cases {
        match CompiledPauliQuotient::compile(&c, &h, &params, &options) {
            Err(PrismError::ResourceLimit(limit)) => {
                assert_eq!(limit.resource, resource);
                assert!(limit.required > limit.limit);
            }
            other => panic!("{options:?} gave {:?}", other.map(|c| c.report().clone())),
        }
    }
    let err = run_pauli_quotient(&c, &h, &base().with_max_terms(8)).unwrap_err();
    assert!(matches!(err, PrismError::ResourceLimit(l) if l.resource == ResourceKind::Terms));
}

#[test]
fn invalid_requests_are_refused() {
    let mut c = Circuit::new(2, 1);
    c.add_gate(Gate::Rx(0.3), &[0]);
    let params = Parameters::all_rotations(&c);
    let h = PauliObservable::from_terms([(1.0, vec![PauliTerm::z(0)])]).unwrap();
    let auto = PauliQuotientOptions::default();
    let compiled = CompiledPauliQuotient::compile(&c, &h, &params, &auto).unwrap();
    assert!(compiled.eval(&[]).is_err());
    assert!(compiled.eval(&[f64::NAN]).is_err());
    assert!(compiled.eval_many(&[[0.1], [f64::INFINITY]]).is_err());
    assert!(compiled.eval_and_grad_many(&[[f64::NAN]]).is_err());
    assert!(
        compiled
            .eval_and_grad_into(&[0.1], &mut [0.0; 2], &mut Default::default())
            .is_err()
    );
    let wide = PauliObservable::from_terms([(1.0, vec![PauliTerm::z(5)])]).unwrap();
    assert!(CompiledPauliQuotient::compile(&c, &wide, &params, &auto).is_err());
    let no_beam = auto.clone().with_beam_width(0);
    assert!(CompiledPauliQuotient::compile(&c, &h, &params, &no_beam).is_err());
    c.add_measure(0, 0);
    assert!(CompiledPauliQuotient::compile(&c, &h, &params, &auto).is_err());
    assert!(run_pauli_quotient(&c, &h, &auto).is_err());
}

#[test]
fn trivial_inputs_evaluate() {
    let auto = PauliQuotientOptions::default();
    let empty = Circuit::new(3, 0);
    let params = Parameters::new(2);
    let h = PauliObservable::from_terms([
        (2.0, vec![]),
        (0.5, vec![PauliTerm::z(1)]),
        (7.0, vec![PauliTerm::x(2)]),
        (0.0, vec![PauliTerm::z(0)]),
    ])
    .unwrap();
    let compiled = CompiledPauliQuotient::compile(&empty, &h, &params, &auto).unwrap();
    assert_eq!(compiled.report().vanishing_terms, 2);
    assert_eq!(
        compiled.eval_and_grad(&[1.0, 2.0]).unwrap(),
        (2.5, vec![0.0, 0.0])
    );
    assert_eq!(
        compiled.eval_many::<[f64; 2]>(&[]).unwrap(),
        Vec::<f64>::new()
    );
    let none = PauliObservable::from_terms(Vec::<(f64, Vec<PauliTerm>)>::new());
    if let Ok(none) = none {
        assert_eq!(run_pauli_quotient(&empty, &none, &auto).unwrap().value, 0.0);
    }
}

#[test]
fn a_linked_angle_stays_symbolic_at_a_clifford_template() {
    let mut c = Circuit::new(1, 0);
    c.add_gate(Gate::Rx(0.0), &[0]);
    c.add_gate(Gate::Rx(std::f64::consts::PI), &[0]);
    let params = Parameters::all_rotations(&c);
    let h = PauliObservable::from_terms([(1.0, vec![PauliTerm::z(0)])]).unwrap();
    let compiled =
        CompiledPauliQuotient::compile(&c, &h, &params, &PauliQuotientOptions::default()).unwrap();
    let (value, gradient) = compiled.eval_and_grad(&[0.4, 0.9]).unwrap();
    assert!((value - 1.3f64.cos()).abs() < 1e-15);
    assert!(gradient.iter().all(|g| (g + 1.3f64.sin()).abs() < 1e-15));
}

/// Real circuits keep `K`, which kills every string with an odd number of `Y`.
#[test]
fn antiunitary_sweep_shrinks_real_circuits_and_changes_no_value() {
    let mut rng = seeded(17);
    let n = 8;
    let mut c = Circuit::new(n, 0);
    for _ in 0..3 {
        for q in 0..n {
            c.add_gate(Gate::Ry(rng.random::<f64>()), &[q]);
        }
        for q in 0..n - 1 {
            c.add_gate(Gate::Cz, &[q, q + 1]);
        }
    }
    let params = Parameters::all_rotations(&c);
    let odd = PauliObservable::from_terms([(1.0, vec![PauliTerm::y(3), PauliTerm::z(4)])]).unwrap();
    let values = params.values(&c).unwrap();
    let base = options(QuotientOrdering::Original);
    let off =
        CompiledPauliQuotient::compile(&c, &odd, &params, &base.clone().with_antiunitary(false))
            .unwrap();
    let on = CompiledPauliQuotient::compile(&c, &odd, &params, &base).unwrap();
    assert!(off.report().built_edges > 0);
    assert_eq!(on.report().built_edges, 0);
    assert!(off.eval(&values).unwrap().abs() < 1e-13);
    assert_eq!(on.eval(&values).unwrap(), 0.0);
}

#[test]
fn compiles_and_batches_repeat_to_the_bit() {
    let mut rng = seeded(8);
    let (circuit, params) = mixed_circuit(&mut rng, 6, 40, 5);
    let h = mixed_observable(&mut rng, 6);
    let rows: Vec<Vec<f64>> = (0..1000)
        .map(|_| (0..5).map(|_| rng.random::<f64>() * 6.0).collect())
        .collect();
    let options = PauliQuotientOptions::default().with_expected_evaluations(100);
    let compile = || CompiledPauliQuotient::compile(&circuit, &h, &params, &options).unwrap();
    let (first, second) = (compile(), compile());
    assert_eq!(first.report().edges, second.report().edges);
    let values = first.eval_many(&rows).unwrap();
    assert_eq!(values, second.eval_many(&rows).unwrap());
    let grads = first.eval_and_grad_many(&rows).unwrap();
    assert_eq!(grads, second.eval_and_grad_many(&rows).unwrap());
    for (k, row) in rows.iter().enumerate().step_by(97) {
        assert_eq!(values[k], first.eval(row).unwrap());
        assert_eq!(grads[k], first.eval_and_grad(row).unwrap());
    }
}

#[test]
fn gradients_match_finite_differences_past_the_statevector() {
    let (circuit, params) = chain_circuit(40, 2);
    let compiled = CompiledPauliQuotient::compile(
        &circuit,
        &PauliObservable::from_terms([(1.0, vec![PauliTerm::z(20), PauliTerm::z(21)])]).unwrap(),
        &params,
        &options(QuotientOrdering::Auto),
    )
    .unwrap();
    let mut values = params.values(&circuit).unwrap();
    let (_, gradient) = compiled.eval_and_grad(&values).unwrap();
    assert!(gradient.iter().any(|g| g.abs() > 0.1));
    let step = 1e-5;
    for k in 0..values.len() {
        let at = values[k];
        values[k] = at + step;
        let above = compiled.eval(&values).unwrap();
        values[k] = at - step;
        let below = compiled.eval(&values).unwrap();
        values[k] = at;
        let slope = (above - below) / (2.0 * step);
        assert!(
            (slope - gradient[k]).abs() < 1e-8,
            "{slope} at {k}, got {}",
            gradient[k]
        );
    }
}

#[test]
fn a_thorough_compile_of_one_term_fits_wherever_a_quick_one_does() {
    let mut rng = seeded(16);
    for case in 0..40 {
        let (circuit, params) = mixed_circuit(&mut rng, 6, 40, 5);
        let terms = mixed_observable(&mut rng, 6).terms()[..1].to_vec();
        let h = PauliObservable::from_terms(terms).unwrap();
        let quick = PauliQuotientOptions::default();
        let compile = |options: &_| CompiledPauliQuotient::compile(&circuit, &h, &params, options);
        let report = compile(&quick).unwrap().report().clone();
        let tight = quick
            .with_max_nodes(report.built_nodes)
            .with_max_edges(report.built_edges.max(1));
        for beam in [1, 4, usize::MAX] {
            let thorough = tight.clone().with_expected_evaluations(100);
            let compiled = compile(&thorough.with_beam_width(beam));
            let kept = compiled.unwrap_or_else(|e| panic!("case {case} beam {beam}: {e}"));
            assert!(kept.report().built_edges <= report.built_edges);
        }
    }
}

#[test]
fn terms_share_the_graph_limits() {
    let (c, params) = chain_circuit(10, 2);
    let term = |q| (1.0, vec![PauliTerm::z(q), PauliTerm::z(q + 1)]);
    let whole = PauliObservable::from_terms((0..9).map(term)).unwrap();
    let auto = PauliQuotientOptions::default();
    let compiled = CompiledPauliQuotient::compile(&c, &whole, &params, &auto).unwrap();
    let edges = compiled.report().built_edges;
    let fits = auto.clone().with_max_edges(edges);
    assert!(CompiledPauliQuotient::compile(&c, &whole, &params, &fits).is_ok());
    let short = auto.with_max_edges(edges - 1);
    let err = CompiledPauliQuotient::compile(&c, &whole, &params, &short).unwrap_err();
    assert!(matches!(err, PrismError::ResourceLimit(l) if l.resource == ResourceKind::Edges));
}

#[test]
fn fixed_angles_far_past_a_turn_keep_their_value() {
    let z = PauliObservable::from_terms([(1.0, vec![PauliTerm::z(0)])]).unwrap();
    let auto = PauliQuotientOptions::default();
    for angle in [1e4, -3e9, 1e16, 1e17, -1e300] {
        for extra in [0.0, 0.7] {
            let mut c = Circuit::new(1, 0);
            c.add_gate(Gate::Rx(angle), &[0]);
            c.add_gate(Gate::Rx(extra), &[0]);
            let want = angle.cos() * extra.cos() - angle.sin() * extra.sin();
            let got = run_pauli_quotient(&c, &z, &auto).unwrap().value;
            assert!((got - want).abs() < 1e-12, "{angle}: {got} against {want}");
        }
    }
}
