use super::*;
use crate::circuit::Circuit;
use crate::sim;

fn statevector_pauli_expectation(
    circuit: &Circuit,
    pauli_factors: &[(usize, MpsPauliAxis)],
) -> Complex64 {
    // Build dense amplitudes and contract the Pauli expectation directly.
    let n = circuit.num_qubits;
    let mut backend = crate::backend::statevector::StatevectorBackend::new(42);
    crate::backend::Backend::init(&mut backend, n, 0).unwrap();
    crate::backend::Backend::apply_instructions(&mut backend, &circuit.instructions).unwrap();
    let amps = crate::backend::Backend::export_statevector(&backend).unwrap();

    // ⟨ψ|P|ψ⟩ = Σ_{x,y} ψ*_x P_{x,y} ψ_y
    // For a Pauli string P = ⊗ P_i, the matrix element is non-zero
    // only when y differs from x by the X-bits of P, and the value
    // is (-1)^(z_bits·y) · i^(num_y_factors).
    let mut x_mask = 0usize;
    let mut z_mask = 0usize;
    let mut num_y = 0usize;
    for &(q, axis) in pauli_factors {
        match axis {
            MpsPauliAxis::X => x_mask |= 1 << q,
            MpsPauliAxis::Z => z_mask |= 1 << q,
            MpsPauliAxis::Y => {
                x_mask |= 1 << q;
                z_mask |= 1 << q;
                num_y += 1;
            }
        }
    }
    let i_factor = match num_y % 4 {
        0 => Complex64::new(1.0, 0.0),
        1 => Complex64::new(0.0, 1.0),
        2 => Complex64::new(-1.0, 0.0),
        _ => Complex64::new(0.0, -1.0),
    };
    let mut sum = Complex64::new(0.0, 0.0);
    for x in 0..(1 << n) {
        let y = x ^ x_mask;
        let sign = if (z_mask & y).count_ones() & 1 == 1 {
            -1.0
        } else {
            1.0
        };
        sum += amps[x].conj() * (Complex64::new(sign, 0.0) * i_factor) * amps[y];
    }
    sum
}

// The sampler picks each site from `site_conditional_weights`, so the
// product of the conditionals along a path is the probability it draws
// that path with. Comparing it to the dense vector pins the sampled
// distribution exactly rather than statistically, and covers the
// site-to-logical mapping the SWAP-routed layout leaves behind.
#[test]
fn mps_conditional_path_probabilities_match_the_dense_vector() {
    let mut c = Circuit::new(5, 0);
    for q in 0..5 {
        c.add_gate(Gate::Ry(0.4 + 0.2 * q as f64), &[q]);
    }
    c.add_gate(Gate::Cx, &[0, 3]);
    c.add_gate(Gate::Cx, &[4, 1]);
    c.add_gate(Gate::T, &[2]);
    c.add_gate(Gate::Cx, &[2, 0]);
    let b = run_mps(&c);

    let dense = b.probabilities().unwrap();
    let right = b.right_environments();
    let max_bond = b
        .sites
        .iter()
        .map(|site| site.bond_left.max(site.bond_right))
        .max()
        .unwrap();

    for (basis, &expected) in dense.iter().enumerate() {
        assert!(
            expected > 1e-6,
            "basis {basis} carries probability {expected:.3e}; the case is meant to have \
             full support so every conditional is exercised"
        );

        let mut left = vec![ZERO; max_bond];
        let mut w = vec![ZERO; 2 * max_bond];
        left[0] = ONE;
        let mut joint = 1.0f64;
        for (site, right_env) in right.iter().enumerate() {
            let br = b.sites[site].bond_right;
            let prob = b.site_conditional_weights(site, &left, right_env, &mut w);
            let bit = (basis >> b.logical_for_site(site)) & 1;
            joint *= prob[bit] / (prob[0] + prob[1]);

            let scale = 1.0 / prob[bit].sqrt();
            left[..br].copy_from_slice(&w[bit * br..(bit + 1) * br]);
            for value in &mut left[..br] {
                *value *= scale;
            }
            left[br..].fill(ZERO);
        }
        assert!(
            (joint - expected).abs() < 1e-12,
            "basis {basis}: conditional path gives {joint}, dense vector gives {expected}"
        );
    }
}

#[test]
fn mps_pauli_expectation_z_string_matches_statevector_on_h_t_circuit() {
    let mut c = Circuit::new(3, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::T, &[0]);
    c.add_gate(Gate::Cx, &[1, 2]);
    let mps = run_mps(&c);

    for factors in [
        vec![(0usize, MpsPauliAxis::Z)],
        vec![(1, MpsPauliAxis::Z)],
        vec![(2, MpsPauliAxis::Z)],
        vec![(0, MpsPauliAxis::Z), (1, MpsPauliAxis::Z)],
        vec![(0, MpsPauliAxis::Z), (2, MpsPauliAxis::Z)],
        vec![
            (0, MpsPauliAxis::Z),
            (1, MpsPauliAxis::Z),
            (2, MpsPauliAxis::Z),
        ],
    ] {
        let mps_val = mps.pauli_expectation(&factors).unwrap();
        let sv_val = statevector_pauli_expectation(&c, &factors);
        assert!(
            (mps_val - sv_val).norm() < 1e-8,
            "factors={factors:?}: mps={mps_val:?}, sv={sv_val:?}"
        );
    }
}

#[test]
fn mps_pauli_expectation_mixed_xyz_matches_statevector() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::T, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    let mps = run_mps(&c);

    for factors in [
        vec![(0usize, MpsPauliAxis::X)],
        vec![(0, MpsPauliAxis::Y)],
        vec![(1, MpsPauliAxis::X), (0, MpsPauliAxis::Z)],
        vec![(0, MpsPauliAxis::Y), (1, MpsPauliAxis::Y)],
    ] {
        let mps_val = mps.pauli_expectation(&factors).unwrap();
        let sv_val = statevector_pauli_expectation(&c, &factors);
        assert!(
            (mps_val - sv_val).norm() < 1e-8,
            "factors={factors:?}: mps={mps_val:?}, sv={sv_val:?}"
        );
    }
}

#[test]
fn mps_pauli_expectation_odd_y_strings_match_statevector() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::S, &[0]);
    c.add_gate(Gate::H, &[1]);
    c.add_gate(Gate::T, &[1]);
    let mps = run_mps(&c);

    let h = std::f64::consts::FRAC_1_SQRT_2;
    for (factors, expected) in [
        (vec![(0usize, MpsPauliAxis::Y)], 1.0),
        (vec![(1, MpsPauliAxis::Y)], h),
        (vec![(0, MpsPauliAxis::Y), (1, MpsPauliAxis::X)], h),
        (vec![(1, MpsPauliAxis::Y), (0, MpsPauliAxis::Y)], h),
    ] {
        let mps_val = mps.pauli_expectation(&factors).unwrap();
        let sv_val = statevector_pauli_expectation(&c, &factors);
        assert!(
            (sv_val - Complex64::new(expected, 0.0)).norm() < 1e-10,
            "factors={factors:?}: sv={sv_val:?}, expected {expected}"
        );
        assert!(
            (mps_val - sv_val).norm() < 1e-8,
            "factors={factors:?}: mps={mps_val:?}, sv={sv_val:?}"
        );
    }
}

#[test]
fn mps_pauli_expectation_returns_one_for_normalized_state() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::T, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    let mps = run_mps(&c);
    let val = mps.pauli_expectation(&[]).unwrap();
    assert!(
        (val - Complex64::new(1.0, 0.0)).norm() < 1e-10,
        "⟨ψ|ψ⟩ = {val:?}, expected 1"
    );
}

fn pauli_matrix_entry(axis: Option<MpsPauliAxis>, j: usize, k: usize) -> Complex64 {
    match (axis, j, k) {
        (None, 0, 0) | (None, 1, 1) => ONE,
        (None, _, _) => ZERO,
        (Some(MpsPauliAxis::X), 0, 1) | (Some(MpsPauliAxis::X), 1, 0) => ONE,
        (Some(MpsPauliAxis::X), _, _) => ZERO,
        (Some(MpsPauliAxis::Y), 0, 1) => Complex64::new(0.0, -1.0),
        (Some(MpsPauliAxis::Y), 1, 0) => Complex64::new(0.0, 1.0),
        (Some(MpsPauliAxis::Y), _, _) => ZERO,
        (Some(MpsPauliAxis::Z), 0, 0) => ONE,
        (Some(MpsPauliAxis::Z), 1, 1) => Complex64::new(-1.0, 0.0),
        (Some(MpsPauliAxis::Z), _, _) => ZERO,
    }
}

// The index loops the two environment steps ran before they became matrix
// products, kept as the reference the products answer to.
fn reference_pauli_env(
    a: &SiteTensor,
    env: &[Complex64],
    axis: Option<MpsPauliAxis>,
) -> Vec<Complex64> {
    let (bl, br) = (a.bond_left, a.bond_right);
    let mut tmp = vec![ZERO; bl * 2 * br];
    for alpha in 0..bl {
        for j in 0..2 {
            for alpha_p in 0..br {
                let a_val = a.data[a.idx(alpha, j, alpha_p)].conj();
                for beta in 0..bl {
                    tmp[beta * (2 * br) + j * br + alpha_p] += a_val * env[alpha * bl + beta];
                }
            }
        }
    }
    let mut new_env = vec![ZERO; br * br];
    for beta in 0..bl {
        for j in 0..2 {
            for k in 0..2 {
                let m_jk = pauli_matrix_entry(axis, j, k);
                for beta_p in 0..br {
                    let ma_val = m_jk * a.data[a.idx(beta, k, beta_p)];
                    for alpha_p in 0..br {
                        new_env[alpha_p * br + beta_p] +=
                            tmp[beta * (2 * br) + j * br + alpha_p] * ma_val;
                    }
                }
            }
        }
    }
    new_env
}

fn reference_right_env(t: &SiteTensor, env: &[Complex64]) -> Vec<Complex64> {
    let (bl, br) = (t.bond_left, t.bond_right);
    let mut tmp = vec![ZERO; bl * 2 * br];
    for alpha in 0..bl {
        for i in 0..2 {
            for beta in 0..br {
                let a = t.data[t.idx(alpha, i, beta)];
                let dst = (alpha * 2 + i) * br;
                for beta_p in 0..br {
                    tmp[dst + beta_p] += a * env[beta * br + beta_p];
                }
            }
        }
    }
    let mut new_env = vec![ZERO; bl * bl];
    for alpha_p in 0..bl {
        for i in 0..2 {
            for beta_p in 0..br {
                let a = t.data[t.idx(alpha_p, i, beta_p)].conj();
                for alpha in 0..bl {
                    new_env[alpha * bl + alpha_p] += tmp[(alpha * 2 + i) * br + beta_p] * a;
                }
            }
        }
    }
    new_env
}

// Shapes run largest first through one scratch set, so a stale window from a
// wider site would show in a narrower one. Under `parallel` the bond-64 and
// wider shapes take faer for both passes, (64, 32) and (32, 64) for one pass
// each, and the rest the scalar loops; without it every shape is scalar.
#[test]
fn env_contractions_match_the_reference_loops() {
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let mut random = |len: usize| -> Vec<Complex64> {
        (0..len)
            .map(|_| Complex64::new(rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5))
            .collect()
    };
    let mut b = MpsBackend::new(42, 1024);
    b.init(1, 0).unwrap();
    let (mut tmp, mut out) = (Vec::new(), Vec::new());
    for (bl, br) in [
        (64, 64),
        (96, 40),
        (40, 96),
        (64, 32),
        (32, 64),
        (48, 48),
        (16, 16),
        (3, 5),
        (5, 3),
        (2, 1),
        (1, 2),
        (1, 1),
    ] {
        b.sites[0] = SiteTensor {
            bond_left: bl,
            bond_right: br,
            data: random(bl * 2 * br),
        };
        let left = random(bl * bl);
        let right = random(br * br);
        let close = |actual: &[Complex64], expected: &[Complex64], label: &str| {
            assert_eq!(actual.len(), expected.len(), "{label} ({bl}, {br}): length");
            let scale = expected.iter().map(|x| x.norm()).fold(1.0, f64::max);
            for (i, (x, e)) in actual.iter().zip(expected).enumerate() {
                assert!(
                    (x - e).norm() <= 1e-12 * scale,
                    "{label} ({bl}, {br})[{i}]: {x} against {e}"
                );
            }
        };

        for axis in [
            None,
            Some(MpsPauliAxis::X),
            Some(MpsPauliAxis::Y),
            Some(MpsPauliAxis::Z),
        ] {
            b.contract_pauli_env(0, &left, axis, &mut tmp, &mut out);
            close(
                &out,
                &reference_pauli_env(&b.sites[0], &left, axis),
                &format!("pauli env {axis:?}"),
            );
        }
        b.contract_right_env(0, &right, &mut tmp, &mut out);
        close(&out, &reference_right_env(&b.sites[0], &right), "right env");
    }
}

// Fourteen qubits put the middle sites at bond 64 with nothing truncated, so
// the windowed route crosses the faer floor under `parallel` and still has an
// exact state to answer to.
#[test]
fn pauli_expectations_at_bond_64_match_statevector() {
    let circuit = crate::circuits::brickwork_circuit(14, 12, 0xDEAD_BEEF);
    let mut b = MpsBackend::new(42, 64);
    b.init(14, 0).unwrap();
    b.apply_instructions(&circuit.instructions).unwrap();
    assert_eq!(b.current_max_bond_dim(), 64);
    assert!(b.truncation_discarded() < 1e-20);

    let mut observables: Vec<Vec<PauliTerm>> = (0..14).map(|q| vec![PauliTerm::z(q)]).collect();
    observables.extend((0..13).map(|q| vec![PauliTerm::x(q), PauliTerm::x(q + 1)]));
    observables.extend((0..12).map(|q| vec![PauliTerm::y(q), PauliTerm::z(q + 2)]));
    observables.push(vec![PauliTerm::x(0), PauliTerm::y(6), PauliTerm::z(13)]);
    observables.push(vec![PauliTerm::y(7)]);

    let mut sv = crate::backend::statevector::StatevectorBackend::new(42);
    sv.init(14, 0).unwrap();
    sv.apply_instructions(&circuit.instructions).unwrap();
    let reference = sv.pauli_expectations(&observables).unwrap();

    let windowed = b.pauli_expectations(&observables).unwrap();
    for ((observable, value), expected) in observables.iter().zip(windowed).zip(reference) {
        let factors = mps_pauli_factors(observable);
        let plain = b.pauli_expectation(&factors).unwrap().re;
        assert!(
            (value - expected).abs() < 1e-10,
            "{factors:?}: windowed {value}, statevector {expected}"
        );
        assert!(
            (plain - expected).abs() < 1e-10,
            "{factors:?}: plain {plain}, statevector {expected}"
        );
    }
}

#[test]
fn test_measure_deterministic() {
    let mut c = Circuit::new(1, 1);
    c.add_gate(Gate::X, &[0]);
    c.add_measure(0, 0);
    let b = run_mps(&c);
    assert!(b.classical_results()[0]);
}

#[test]
fn test_measure_seeded() {
    let mut c = Circuit::new(1, 1);
    c.add_gate(Gate::H, &[0]);
    c.add_measure(0, 0);
    let b1 = run_mps(&c);
    let b2 = run_mps(&c);
    assert_eq!(b1.classical_results()[0], b2.classical_results()[0]);
}

#[test]
fn test_probabilities_cap() {
    let mut b = MpsBackend::new(42, 64);
    b.init(usize::BITS as usize, 0).unwrap();
    assert!(b.probabilities().is_err());
}

#[test]
fn test_measure_after_non_adjacent_routing_uses_logical_qubit() {
    let mut c = Circuit::new(5, 1);
    c.add_gate(Gate::X, &[0]);
    c.add_gate(Gate::Cx, &[0, 4]);
    c.add_measure(4, 0);
    assert_mps_matches_statevector(&c);

    let b = run_mps(&c);
    assert_eq!(b.classical_results(), &[true]);
}

#[test]
fn test_reset_after_non_adjacent_routing_uses_logical_qubit() {
    let mut c = Circuit::new(5, 0);
    c.add_gate(Gate::X, &[0]);
    c.add_gate(Gate::Cx, &[0, 4]);
    c.add_reset(0);
    c.add_gate(Gate::H, &[4]);
    assert_mps_matches_statevector(&c);
}

#[test]
fn is_qubit_in_zero_state_basic() {
    use crate::circuit::Circuit;

    let mut c = Circuit::new(3, 0);
    c.add_gate(Gate::X, &[1]);
    let b = run_mps(&c);
    assert!(b.is_qubit_in_zero_state(0, 1e-10).unwrap());
    assert!(!b.is_qubit_in_zero_state(1, 1e-10).unwrap());
    assert!(b.is_qubit_in_zero_state(2, 1e-10).unwrap());
}

#[test]
fn is_qubit_in_zero_state_superposition_not_zero() {
    use crate::circuit::Circuit;

    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::H, &[0]);
    let b = run_mps(&c);
    assert!(!b.is_qubit_in_zero_state(0, 1e-10).unwrap());
    assert!(b.is_qubit_in_zero_state(1, 1e-10).unwrap());
}

#[test]
fn is_qubit_in_zero_state_entangled_marginal_nonzero() {
    use crate::circuit::Circuit;

    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    let b = run_mps(&c);
    assert!(!b.is_qubit_in_zero_state(0, 1e-10).unwrap());
    assert!(!b.is_qubit_in_zero_state(1, 1e-10).unwrap());
}

// One scratch pair reused across overlaps of different bond shapes must give
// the same values as fresh-allocation calls; stale contents from a larger
// pair must not leak into a smaller one.
#[test]
fn inner_product_scratch_reuse_matches_fresh() {
    let run = |depth: usize, seed: u64| {
        let circuit = crate::circuits::brickwork_circuit(8, depth, seed);
        let mut b = MpsBackend::new(42, 64);
        b.init(8, 0).unwrap();
        b.apply_instructions(&circuit.instructions).unwrap();
        b
    };
    let big = run(8, 42);
    let small = run(2, 43);

    let mut tmp = Vec::new();
    let mut next_env = Vec::new();
    for (bra, ket) in [(&big, &small), (&small, &small), (&big, &big)] {
        let reused = bra
            .inner_product_with_scratch(ket, &mut tmp, &mut next_env)
            .unwrap();
        let fresh = bra.inner_product(ket).unwrap();
        assert_eq!(reused, fresh);
    }
}

// The center site is under no isometry claim, so a projection there leaves
// every other site exactly as canonical as it was. A measurement elsewhere
// walks the center onto the site it is about to write, which is what lets the
// record survive rather than being dropped for the next cut to rebuild.
#[test]
fn a_projection_takes_the_center_and_keeps_it() {
    let center = 2;
    for site in [center, center + 1] {
        let mut measured = chain_with_center(center);
        measured
            .apply(&Instruction::Measure {
                qubit: site,
                classical_bit: 0,
            })
            .unwrap();
        assert_eq!(measured.center, Some(site), "measurement at site {site}");
        measured.assert_gauge(site);

        let mut reset = chain_with_center(center);
        reset.reset(site).unwrap();
        assert_eq!(reset.center, Some(site), "reset at site {site}");
        reset.assert_gauge(site);
    }
}

// The first measurement on a chain carrying no record establishes one, and the
// weights it then reads off the center site are the Born weights of the dense
// vector. Every site, so the walk is checked in both directions.
#[test]
fn born_weights_on_a_fresh_chain_match_the_dense_vector() {
    let n = 6;
    let base = mps_after(&crate::circuits::brickwork_circuit(n, 4, 42), 4096);
    assert_eq!(base.center, None, "the fixture arrived gauged");
    let dense = base.export_statevector().unwrap();
    let norm = base.pauli_expectation(&[]).unwrap().re;

    for site in 0..n {
        let mut b = base.clone();
        let weights = b.born_weights(site).unwrap();
        assert_eq!(b.center, Some(site));
        b.assert_gauge(site);

        let expected: f64 = dense
            .iter()
            .enumerate()
            .filter(|(index, _)| (index >> site) & 1 == 1)
            .map(|(_, amplitude)| amplitude.norm_sqr())
            .sum();
        // Against the chain's own norm rather than against their sum, so a
        // scale on both weights fails here instead of cancelling.
        assert!(
            (weights[1] - norm * expected).abs() < 1e-12,
            "site {site} reads {} against {}",
            weights[1],
            norm * expected
        );
        assert!(
            (weights[0] + weights[1] - norm).abs() < 1e-12,
            "site {site} weights sum to {} against a norm of {norm}",
            weights[0] + weights[1]
        );
    }
}

// A chain no cut can take weight from has no use for a center: the exact
// constructor holds an unbounded cap and a threshold of zero, so a record left
// by a measurement would put a walk on every later gate for an error no cut
// makes.
#[test]
fn an_exact_chain_keeps_no_center_through_a_measurement() {
    let n = 6;
    let mut b = MpsBackend::new_exact(42);
    b.init(n, 1).unwrap();
    b.apply_instructions(&crate::circuits::brickwork_circuit(n, 4, 42).instructions)
        .unwrap();
    assert_eq!(b.center, None);

    b.apply(&Instruction::Measure {
        qubit: 2,
        classical_bit: 0,
    })
    .unwrap();
    assert_eq!(b.center, None, "an exact chain kept a record");
    assert_eq!(b.truncation_discarded(), 0.0);

    let mark = b.center_steps;
    b.dispatch_gate(&Gate::Cx, &[3, 4]).unwrap();
    assert_eq!(
        b.center_steps, mark,
        "a gate after the measurement walked for a cut that cannot lose"
    );

    b.reset(4).unwrap();
    assert_eq!(b.center, None, "a reset kept a record");

    // The other arm of the same predicate: a threshold of zero under a finite
    // cap can still lose weight, so that chain does keep the record.
    let mut capped = MpsBackend::new(42, 8);
    capped.set_svd_epsilon(0.0);
    capped.init(n, 1).unwrap();
    capped
        .apply_instructions(&crate::circuits::brickwork_circuit(n, 4, 42).instructions)
        .unwrap();
    capped
        .apply(&Instruction::Measure {
            qubit: 2,
            classical_bit: 0,
        })
        .unwrap();
    assert_eq!(
        capped.center,
        Some(2),
        "a capped chain dropped the record a later cut needs"
    );
}

// ---- Schmidt values ----

fn statevector_schmidt_values(circuit: &Circuit, subsystem: &[usize]) -> Vec<f64> {
    let mut sv = crate::backend::statevector::StatevectorBackend::new(42);
    sv.init(circuit.num_qubits, 0).unwrap();
    sv.apply_instructions(&circuit.instructions).unwrap();
    sv.schmidt_values(subsystem).unwrap()
}

// Spectra of different lengths differ only in a tail of dropped values, so
// the shorter one is read as padded with zeros.
fn assert_spectra_close(actual: &[f64], expected: &[f64], eps: f64, label: &str) {
    for i in 0..actual.len().max(expected.len()) {
        let a = actual.get(i).copied().unwrap_or(0.0);
        let e = expected.get(i).copied().unwrap_or(0.0);
        assert!(
            (a - e).abs() < eps,
            "{label}: value {i} reads {a} against {e} ({actual:?} against {expected:?})"
        );
    }
}

fn assert_center_at_bond(b: &MpsBackend, bond: usize) {
    let center = b.center.expect("the cut recorded a center");
    assert!(
        center == bond || center == bond + 1,
        "center {center} is not on bond {bond}"
    );
    b.assert_gauge(center);
}

// Every cut of a chain whose ranks run 2, 4, 8, 16 against the dense
// spectrum. The run stays under the gauge rank, so the center is recorded at
// the right end: the first cut walks it to site 1, the second reads the same
// site for nothing, and each cut after that pays one step; the entropy call
// at the same cut pays nothing.
#[test]
fn schmidt_values_match_the_statevector_across_every_cut() {
    let n = 12;
    let circuit = crate::circuits::brickwork_circuit(n, 8, 42);
    let mut b = mps_after(&circuit, 4096);
    assert_eq!(
        b.center, None,
        "the run took the center under the gauge rank"
    );
    let rest = n - 1;
    b.establish_center(rest);
    let discarded = b.truncation_discarded();
    let mark = b.center_steps;

    for cut in 1..n {
        let subsystem: Vec<usize> = (0..cut).collect();
        let values = b.schmidt_values(&subsystem).unwrap();
        let expected = statevector_schmidt_values(&circuit, &subsystem);
        assert_eq!(
            values.len(),
            1 << cut.min(n - cut).min(4),
            "rank at cut {cut}"
        );
        assert!(
            values.windows(2).all(|w| w[0] >= w[1]),
            "cut {cut} is not descending: {values:?}"
        );
        assert_spectra_close(&values, &expected, 1e-10, &format!("cut {cut}"));
        assert_center_at_bond(&b, cut - 1);

        let squares: f64 = values.iter().map(|s| s * s).sum();
        assert!(
            (squares - 1.0).abs() < 1e-12,
            "cut {cut} squares sum to {squares}"
        );
        let entropy = b.entanglement_entropy(&subsystem).unwrap();
        let expected: f64 = -values.iter().map(|s| s * s * (s * s).ln()).sum::<f64>();
        assert!(
            (entropy - expected).abs() < 1e-12,
            "cut {cut} entropy {entropy}"
        );
    }

    assert_eq!(b.truncation_discarded(), discarded);
    assert_eq!(b.center_steps - mark, (rest - 1) + (n - 3));
}

// The two routes read the same bond: the one-SVD route from the center site,
// the reduced-density route from the eigenvalues over the smaller side.
#[test]
fn the_one_svd_route_matches_the_reduced_density_route_at_the_same_cut() {
    let mut b = chain_with_center_at_the_right_end();
    let n = b.num_qubits;
    for cut in 1..n {
        let one_svd = b.schmidt_values_at_bond(cut - 1);
        let side: Vec<usize> = if 2 * cut <= n {
            (0..cut).collect()
        } else {
            (cut..n).collect()
        };
        let by_rdm = b.schmidt_values_by_reduced_density(&side).unwrap();
        assert_spectra_close(&by_rdm, &one_svd, 1e-9, &format!("cut {cut}"));
        assert_center_at_bond(&b, cut - 1);
    }
}

// A gate on a far pair routes by swaps that stay, so the chain order differs
// from the logical order afterwards: a logically contiguous subsystem can
// take the reduced-density route and a logically scattered one the one-SVD
// route. Both answer the logical question.
#[test]
fn a_cut_that_is_not_contiguous_in_chain_order_matches_the_statevector() {
    let n = 8;
    let mut circuit = crate::circuits::brickwork_circuit(n, 6, 42);
    circuit.add_gate(Gate::Cx, &[0, 5]);
    circuit.add_gate(Gate::Ry(0.4), &[5]);
    circuit.add_gate(Gate::Cx, &[7, 2]);
    let mut b = mps_after(&circuit, 4096);
    assert_ne!(b.logical_to_site, (0..n).collect::<Vec<_>>());
    let booked = b.truncation_discarded();

    for subsystem in [
        vec![0],
        vec![0, 1],
        vec![1, 2, 3, 4],
        vec![0, 2],
        vec![1, 3, 5],
        vec![2, 3, 4],
        vec![0, 1, 2, 4, 5, 6, 7],
        vec![5, 7],
    ] {
        let values = b.schmidt_values(&subsystem).unwrap();
        let expected = statevector_schmidt_values(&circuit, &subsystem);
        assert_spectra_close(&values, &expected, 1e-9, &format!("{subsystem:?}"));
        b.assert_gauge(b.center.expect("the cut recorded a center"));
        assert_eq!(b.truncation_discarded(), booked);
    }
}

// A truncated chain books weight during the run. The walk to a cut is exact,
// so the figure stays, the state stays, and the center lands on the cut.
#[test]
fn the_schmidt_walk_books_nothing_and_leaves_the_center_at_the_cut() {
    let n = 8;
    let mut b = mps_after(&crate::circuits::brickwork_circuit(n, 6, 42), 4);
    let booked = b.truncation_discarded();
    assert!(booked > 0.0, "the fixture never truncated");
    let before = b.export_statevector().unwrap();

    for bond in [5usize, 1, 6, 0, 3, 4] {
        let subsystem: Vec<usize> = (0..=bond).collect();
        let values = b.schmidt_values(&subsystem).unwrap();
        let squares: f64 = values.iter().map(|s| s * s).sum();
        assert!(
            (squares - 1.0).abs() < 1e-12,
            "bond {bond} squares sum to {squares}"
        );
        assert!(
            values.len() <= 4,
            "bond {bond} holds {} values under a cap of 4",
            values.len()
        );
        assert_center_at_bond(&b, bond);
        assert_eq!(
            b.truncation_discarded(),
            booked,
            "bond {bond} booked weight"
        );
    }

    let after = b.export_statevector().unwrap();
    for (i, (x, y)) in before.iter().zip(&after).enumerate() {
        assert!(
            (x - y).norm() < 1e-13,
            "amplitude {i} moved from {x} to {y}"
        );
    }
}

/// `X q0` beside a Bell pair on q1 and q2. A bond cap of one keeps half the
/// pair's weight, so the chain carries a squared norm of 0.5 while q0 is
/// certainly one.
fn truncated_bell_beside_a_one() -> Circuit {
    let mut c = Circuit::new(3, 3);
    c.add_gate(Gate::X, &[0]);
    c.add_gate(Gate::H, &[1]);
    c.add_gate(Gate::Cx, &[1, 2]);
    c
}

// The gate after the read keeps the measurement mid-circuit, so every shot
// runs it on the chain rather than sampling the final distribution.
#[test]
fn a_truncated_chain_measures_a_certain_qubit_every_time() {
    let mut c = truncated_bell_beside_a_one();
    c.add_measure(0, 0);
    c.add_gate(Gate::H, &[2]);
    let result = sim::simulate(&c)
        .backend(sim::BackendKind::Mps { max_bond_dim: 1 })
        .seed(42)
        .shots(200)
        .unwrap();
    let zeros = result.shots.iter().filter(|shot| !shot[0]).count();
    assert_eq!(zeros, 0, "q0 read zero in {zeros} of 200 shots");

    let mut c = truncated_bell_beside_a_one();
    c.add_measure(0, 0);
    for seed in 0..64 {
        let mut b = MpsBackend::new(seed, 1);
        b.init(3, 3).unwrap();
        b.apply_instructions(&c.instructions).unwrap();
        assert!(b.classical_results()[0], "seed {seed} read q0 as zero");
    }
}

#[test]
fn a_truncated_chain_resets_and_reads_normalized_weights() {
    let mut b = mps_after(&truncated_bell_beside_a_one(), 1);
    assert!((b.qubit_probability(0).unwrap() - 1.0).abs() < EPS);
    let rho = b.reduced_density_matrix_1q(1).unwrap();
    assert!((rho[0][0].re + rho[1][1].re - 1.0).abs() < EPS, "{rho:?}");
    assert!((b.project_z_outcome(0, true).unwrap() - 1.0).abs() < EPS);

    let circuit = truncated_bell_beside_a_one();
    for seed in 0..16 {
        let mut b = MpsBackend::new(seed, 1);
        b.init(3, 0).unwrap();
        b.apply_instructions(&circuit.instructions).unwrap();
        b.apply(&Instruction::Reset { qubit: 0 }).unwrap();
        let p1 = b.qubit_probability(0).unwrap();
        assert!(
            p1.abs() < EPS,
            "seed {seed}: q0 reads one with {p1} after a reset"
        );
    }
}

#[test]
fn damping_keeps_the_center_through_a_sweep() {
    use crate::backend::sealed::Sealed;

    let keep = 0.99_f64.sqrt();
    for n in [12, 16, 24] {
        let mut centered = mps_after(&crate::circuits::brickwork_circuit(n, 6, 42), 4);
        centered.establish_center(0);
        let mut reference = centered.clone();
        let start = centered.center_steps;
        for q in 0..n - 1 {
            centered.dispatch_gate(&Gate::Cx, &[q, q + 1]).unwrap();
            reference.dispatch_gate(&Gate::Cx, &[q, q + 1]).unwrap();
            for target in [q, q + 1] {
                let p1 = centered.damping_probability(target).unwrap().unwrap();
                let old = reference.qubit_probability(target).unwrap();
                for (b, p1) in [(&mut centered, p1), (&mut reference, old)] {
                    let inv = 1.0 / (1.0 - 0.01 * p1).sqrt();
                    b.apply_1q_matrix(target, &[[ONE * inv, ZERO], [ZERO, ONE * (keep * inv)]])
                        .unwrap();
                }
            }
        }
        let walked = centered.center_steps - start;
        let rebuilt = reference.center_steps - start;
        eprintln!(
            "{n} qubits, {} damping events: {rebuilt} center steps before, {walked} after",
            2 * (n - 1)
        );
        assert!(walked <= 3 * (n - 1));
        assert!(walked < rebuilt);
    }
}

/// A Bell pair whose first site is scaled by 1e-16, so the chain carries a
/// squared norm of 1e-32, under `NORM_CLAMP_MIN`, with half of it on each
/// outcome.
fn underweight_bell(seed: u64) -> MpsBackend {
    let mut c = Circuit::new(2, 2);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    let mut b = MpsBackend::new(seed, 4);
    b.init(2, 2).unwrap();
    b.apply_instructions(&c.instructions).unwrap();
    b.center = None;
    for x in &mut b.sites[0].data {
        *x *= 1e-16;
    }
    b
}

fn measure(b: &mut MpsBackend, qubit: usize, classical_bit: usize) -> bool {
    b.apply(&Instruction::Measure {
        qubit,
        classical_bit,
    })
    .unwrap();
    b.classical_results()[classical_bit]
}

#[test]
fn a_low_weight_chain_collapses_on_measurement() {
    for seed in 0..16 {
        let mut b = underweight_bell(seed);
        let first = measure(&mut b, 0, 0);
        let p1 = b.qubit_probability(0).unwrap();
        assert!(
            p1.min(1.0 - p1) < EPS,
            "seed {seed}: q0 reads one with {p1} after it was measured"
        );
        assert_eq!(measure(&mut b, 0, 1), first, "seed {seed}: q0 read twice");
    }
}

#[test]
fn a_low_weight_bell_pair_reads_correlated_bits() {
    for seed in 0..16 {
        let mut b = underweight_bell(seed);
        let q0 = measure(&mut b, 0, 0);
        assert_eq!(measure(&mut b, 1, 1), q0, "seed {seed}: the pair disagreed");
    }
}

#[test]
fn a_low_weight_chain_resets() {
    for seed in 0..16 {
        let mut b = underweight_bell(seed);
        b.apply(&Instruction::Reset { qubit: 0 }).unwrap();
        let p1 = b.qubit_probability(0).unwrap();
        assert!(
            p1.abs() < EPS,
            "seed {seed}: q0 reads one with {p1} after a reset"
        );
    }
}

#[test]
fn a_low_weight_chain_keeps_a_branch_with_half_its_weight() {
    for outcome in [false, true] {
        let mut b = underweight_bell(42);
        let p = b.project_z_outcome(0, outcome).unwrap();
        assert!((p - 0.5).abs() < EPS, "outcome {outcome} kept {p}");
    }
}

#[test]
fn a_chain_with_no_weight_left_refuses_to_collapse() {
    for factor in [0.0, f64::NAN] {
        let fresh = || {
            let mut b = underweight_bell(42);
            for x in &mut b.sites[0].data {
                *x *= factor;
            }
            b
        };
        let measure = Instruction::Measure {
            qubit: 0,
            classical_bit: 0,
        };
        assert!(fresh().apply(&measure).is_err(), "{factor}: measured");
        assert!(fresh().reset(0).is_err(), "{factor}: reset");
        assert!(fresh().project_z_outcome(0, false).is_err(), "{factor}");
        assert!(
            fresh().sample_basis_states(8, 42).is_err(),
            "{factor}: sampled"
        );
    }
}

#[test]
fn a_low_weight_bell_pair_samples_correlated_bits() {
    let shots = 256;
    let samples = underweight_bell(42).sample_basis_states(shots, 42).unwrap();
    let mut ones = 0;
    for shot in 0..shots {
        assert_eq!(samples.bit(shot, 0), samples.bit(shot, 1), "shot {shot}");
        ones += usize::from(samples.bit(shot, 0));
    }
    assert!(
        (64..192).contains(&ones),
        "q0 read one in {ones} of {shots}"
    );
}

#[test]
fn single_site_density_matches_the_statevector_wherever_the_center_sits() {
    let n = 7;
    let circuit = crate::circuits::random_circuit(n, 6, 42);
    let mut sv = crate::backend::statevector::StatevectorBackend::new(42);
    sv.init(n, 0).unwrap();
    sv.apply_instructions(&circuit.instructions).unwrap();
    let expected: Vec<_> = (0..n)
        .map(|q| sv.reduced_density_matrix_1q(q).unwrap())
        .collect();

    let mut b = mps_after(&circuit, 1 << 10);
    let mut centers = vec![None];
    centers.extend((0..n).map(Some));
    for center in centers {
        match center {
            Some(site) if b.center.is_some() => b.move_center(site),
            Some(site) => b.establish_center(site),
            None => b.center = None,
        }
        for (q, want) in expected.iter().enumerate() {
            let got = b.reduced_density_matrix_1q(q).unwrap();
            for (g, w) in got.as_flattened().iter().zip(want.as_flattened()) {
                assert!(
                    (g - w).norm() < 1e-10,
                    "center {center:?} qubit {q}: {got:?} vs {want:?}"
                );
            }
        }
    }
}

// The route the windowed sweep replaced: every left and right identity
// environment stored, and each window walked from its prefix to a trace
// against the right environment at its last site.
fn stored_environment_expectations(b: &MpsBackend, observables: &[Vec<PauliTerm>]) -> Vec<f64> {
    let prefixes = b.pauli_env_prefixes();
    let rights = b.right_environments();
    let norm = prefixes[b.num_qubits][0].re;
    let (mut tmp, mut env, mut next) = (Vec::new(), Vec::new(), Vec::new());
    observables
        .iter()
        .map(|observable| {
            let site_axis = b.pauli_site_axes(&mps_pauli_factors(observable)).unwrap();
            let Some(first) = site_axis.iter().position(Option::is_some) else {
                return 1.0;
            };
            let last = site_axis.iter().rposition(Option::is_some).unwrap();
            b.contract_pauli_env(
                first,
                &prefixes[first],
                site_axis[first],
                &mut tmp,
                &mut env,
            );
            for (site, &axis) in site_axis.iter().enumerate().take(last + 1).skip(first + 1) {
                b.contract_pauli_env(site, &env, axis, &mut tmp, &mut next);
                std::mem::swap(&mut env, &mut next);
            }
            let cols = b.sites[last].bond_right;
            let right = &rights[last];
            let mut value = ZERO;
            for bra in 0..cols {
                for ket in 0..cols {
                    value += env[bra * cols + ket] * right[ket * cols + bra];
                }
            }
            value.re / norm
        })
        .collect()
}

// Random tensors are neither normalized nor in any gauge, and the layout is
// shuffled, so nothing but the contraction itself can line the two routes up.
// Bonds up to 70 put the middle steps on faer under `parallel`.
#[test]
fn windowed_expectations_match_stored_environments_on_random_chains() {
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    for (n, max_bond) in [(1, 1), (2, 2), (3, 4), (6, 5), (9, 16), (12, 70)] {
        let mut bonds = vec![1usize; n + 1];
        for bond in &mut bonds[1..n] {
            *bond = rng.random_range(1..=max_bond);
        }
        let mut b = MpsBackend::new(42, 1024);
        b.init(n, 0).unwrap();
        for (site, tensor) in b.sites.iter_mut().enumerate() {
            let (bl, br) = (bonds[site], bonds[site + 1]);
            *tensor = SiteTensor {
                bond_left: bl,
                bond_right: br,
                data: (0..bl * 2 * br)
                    .map(|_| Complex64::new(rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5))
                    .collect(),
            };
        }
        b.center = None;
        let shuffled = |rng: &mut ChaCha8Rng| {
            let mut order: Vec<usize> = (0..n).collect();
            for i in (1..n).rev() {
                order.swap(i, rng.random_range(0..=i));
            }
            order
        };
        let layout = shuffled(&mut rng);
        for (qubit, &site) in layout.iter().enumerate() {
            b.logical_to_site[qubit] = site;
            b.site_to_logical[site] = qubit;
        }

        let axis = |rng: &mut ChaCha8Rng, qubit: usize| match rng.random_range(0..3) {
            0 => PauliTerm::x(qubit),
            1 => PauliTerm::y(qubit),
            _ => PauliTerm::z(qubit),
        };
        let mut observables: Vec<Vec<PauliTerm>> = vec![Vec::new()];
        for qubit in 0..n {
            observables.push(vec![axis(&mut rng, qubit)]);
        }
        for _ in 0..3 * n {
            let mut qubits = shuffled(&mut rng);
            qubits.truncate(rng.random_range(1..=n.min(4)));
            observables.push(qubits.into_iter().map(|q| axis(&mut rng, q)).collect());
        }

        let windowed = b.pauli_expectations(&observables).unwrap();
        let stored = stored_environment_expectations(&b, &observables);
        for ((observable, w), s) in observables.iter().zip(&windowed).zip(&stored) {
            assert!(
                (w - s).abs() <= 1e-12 * s.abs().max(1.0),
                "n={n}, max bond {max_bond}, {observable:?}: windowed {w}, stored {s}"
            );
        }
    }
}

#[test]
fn schmidt_density_faer_evd_handles_rank_deficient_and_large_rho() {
    // 1) Pure product state reduced density matrix at dim=16 (dim*dim = 256 -> faer_hermitian_eigenvalues).
    let dim = 16usize;
    let mut rank1_rho = vec![ZERO; dim * dim];
    rank1_rho[0] = ONE;
    // Inject tiny Hermitian rounding noise on off-zero modes.
    rank1_rho[5 * dim + 5] = Complex64::new(-1e-17, 0.0);
    rank1_rho[7 * dim + 7] = Complex64::new(1e-17, 0.0);
    let vals = schmidt::schmidt_values_from_density(&rank1_rho, dim);
    assert_eq!(vals.len(), 1);
    assert!((vals[0] - 1.0).abs() < 1e-12);

    // 2) Entangled 8q brickwork state over non-contiguous 4q subsystem (dim=16).
    let circuit = crate::circuits::brickwork_circuit(8, 6, 42);
    let mut mps = mps_after(&circuit, 128);
    let mut sv = crate::backend::statevector::StatevectorBackend::new(42);
    sv.init(8, 0).unwrap();
    sv.apply_instructions(&circuit.instructions).unwrap();

    let sub = [0usize, 2, 4, 6];
    let got = mps.schmidt_values(&sub).unwrap();
    let want = sv.schmidt_values(&sub).unwrap();
    assert_eq!(got.len(), want.len());
    for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
        assert!((g - w).abs() < 1e-11, "s[{i}]: {g} vs {w}");
    }
}

#[test]
fn projective_depolarizing_1q_collapses_bell_pair_and_maximally_mixes() {
    let mut bell = MpsBackend::new(42, 16);
    bell.init(2, 0).unwrap();
    bell.apply(&Instruction::Gate {
        gate: Gate::H,
        targets: crate::circuit::SmallVec::from_slice(&[0]),
    })
    .unwrap();
    bell.apply(&Instruction::Gate {
        gate: Gate::Cx,
        targets: crate::circuit::SmallVec::from_slice(&[0, 1]),
    })
    .unwrap();
    assert_eq!(bell.current_max_bond_dim(), 2);

    let obs = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::z(1)],
        vec![PauliTerm::x(0)],
        vec![PauliTerm::y(0)],
        vec![PauliTerm::z(0), PauliTerm::z(1)],
        vec![PauliTerm::x(0), PauliTerm::x(1)],
    ];

    for target_q in [0usize, 1] {
        let mut rng = ChaCha8Rng::seed_from_u64(100 + target_q as u64);
        let samples = 2_000usize;
        let mut sums = vec![0.0_f64; obs.len()];
        for i in 0..samples {
            let mut state = bell.clone();
            state
                .apply_depolarizing_projective_1q(target_q, &mut rng)
                .unwrap();
            assert_eq!(
                state.current_max_bond_dim(),
                1,
                "projecting qubit {target_q} of a Bell pair must collapse bond dim to 1"
            );
            if i < 16 {
                let center = state.center.expect("bounded MPS preserves center");
                state.assert_gauge(center);
                let norm = state.pauli_expectation(&[]).unwrap().re;
                assert!(
                    (norm - 1.0).abs() < 1e-12,
                    "post-projection norm {norm} off unity"
                );
            }
            let vals = state.pauli_expectations(&obs).unwrap();
            for (acc, v) in sums.iter_mut().zip(vals) {
                *acc += v;
            }
        }
        let sigma = 1.0 / (samples as f64).sqrt();
        for (k, &sum) in sums.iter().enumerate() {
            let mean = sum / samples as f64;
            assert!(
                mean.abs() <= 4.0 * sigma,
                "target_q={target_q} observable {k}: mean {mean:.4} exceeds 4 sigma ({:.4})",
                4.0 * sigma
            );
        }
    }
}

#[test]
fn projective_depolarizing_1q_handles_edge_states_and_truncated_chain() {
    let mut rng = ChaCha8Rng::seed_from_u64(777);

    // Single-qubit states covering delta > 0, delta < 0, real/complex rho01, and zero off-diagonal.
    let mut prep_gates: Vec<Vec<Gate>> = vec![
        vec![],
        vec![Gate::X],
        vec![Gate::H],
        vec![Gate::H, Gate::S],
        vec![Gate::Ry(2.1), Gate::Rz(0.8)],
        vec![Gate::Ry(0.6), Gate::Rz(-1.3)],
    ];
    for gates in prep_gates.drain(..) {
        let mut mps = MpsBackend::new(42, 8);
        mps.init(1, 0).unwrap();
        for gate in gates {
            mps.apply(&Instruction::Gate {
                gate,
                targets: crate::circuit::SmallVec::from_slice(&[0]),
            })
            .unwrap();
        }
        mps.apply_depolarizing_projective_1q(0, &mut rng).unwrap();
        let norm = mps.pauli_expectation(&[]).unwrap().re;
        assert!((norm - 1.0).abs() < 1e-12, "1q norm {norm}");
    }

    // Truncated chain with squared norm well below 1.
    let mut trunc = MpsBackend::new(42, 1);
    trunc.init(3, 0).unwrap();
    let mut circuit = Circuit::new(3, 0);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    circuit.add_gate(Gate::H, &[1]);
    circuit.add_gate(Gate::Cx, &[1, 2]);
    trunc.apply_instructions(&circuit.instructions).unwrap();
    assert!(trunc.truncation_discarded() > 0.1);
    trunc.apply_depolarizing_projective_1q(1, &mut rng).unwrap();
    let norm = trunc.pauli_expectation(&[]).unwrap().re;
    assert!((norm - 1.0).abs() < 1e-12, "truncated norm {norm}");
    let center = trunc.center.expect("center stays recorded");
    trunc.assert_gauge(center);
}

#[test]
fn projective_depolarizing_2q_zero_qr_and_unbiased_partial_trace() {
    // Adjacent pair on an entangled 6q chain with center on the pair: zero extra QR steps.
    let circuit = crate::circuits::hardware_efficient_ansatz(6, 4, 42);
    let mut mps = MpsBackend::new(42, 16);
    mps.init(6, 0).unwrap();
    mps.apply_instructions(&circuit.instructions).unwrap();
    mps.establish_center(3);
    let steps_before = mps.center_steps;
    let mut rng = ChaCha8Rng::seed_from_u64(99);
    mps.apply_depolarizing_projective_2q_toward(2, 3, Some(4), &mut rng)
        .unwrap();
    assert_eq!(
        mps.center_steps, steps_before,
        "adjacent projective 2q jump at the center should take zero QR steps"
    );
    let center = mps.center.expect("center stays recorded");
    mps.assert_gauge(center);
    let norm = mps.pauli_expectation(&[]).unwrap().re;
    assert!((norm - 1.0).abs() < 1e-12);

    // Statistical verification: depolarizing (q1, q2) zeroes all observables on
    // {q1, q2} while preserving exact reduced expectations on {q0, q3}.
    let c4 = crate::circuits::hardware_efficient_ansatz(4, 3, 17);
    let mut base = MpsBackend::new(42, 16);
    base.init(4, 0).unwrap();
    base.apply_instructions(&c4.instructions).unwrap();

    let obs = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::x(0)],
        vec![PauliTerm::z(3)],
        vec![PauliTerm::z(0), PauliTerm::z(3)],
        vec![PauliTerm::z(1)],
        vec![PauliTerm::y(2)],
        vec![PauliTerm::z(1), PauliTerm::z(2)],
        vec![PauliTerm::x(0), PauliTerm::z(1)],
    ];
    let exact_before = base.pauli_expectations(&obs).unwrap();
    let expected = [
        exact_before[0],
        exact_before[1],
        exact_before[2],
        exact_before[3],
        0.0,
        0.0,
        0.0,
        0.0,
    ];

    let samples = 2_000usize;
    let mut sums = vec![0.0_f64; obs.len()];
    let mut rng = ChaCha8Rng::seed_from_u64(314);
    for _ in 0..samples {
        let mut state = base.clone();
        state
            .apply_depolarizing_projective_2q(1, 2, &mut rng)
            .unwrap();
        let vals = state.pauli_expectations(&obs).unwrap();
        for (acc, v) in sums.iter_mut().zip(vals) {
            *acc += v;
        }
    }
    let sigma = 1.0 / (samples as f64).sqrt();
    for (k, (&sum, &want)) in sums.iter().zip(&expected).enumerate() {
        let mean = sum / samples as f64;
        assert!(
            (mean - want).abs() <= 4.0 * sigma,
            "observable {k}: mean {mean:.4} vs expected {want:.4}"
        );
    }
}

#[test]
fn batched_gemm_mps_and_shadow_sampling_are_bit_exact_across_thread_counts() {
    use crate::backend::statevector::StatevectorBackend;

    let n = 10;
    let circuit = crate::circuits::brickwork_circuit(n, 8, 0xCAFE_1234);
    let mut sv = StatevectorBackend::new(42);
    sv.init(n, 0).unwrap();
    sv.apply_instructions(&circuit.instructions).unwrap();
    let exact_probs = sv.probabilities().unwrap();

    let mut mps_par = MpsBackend::new(42, 64);
    mps_par.init(n, 0).unwrap();
    mps_par.apply_instructions(&circuit.instructions).unwrap();
    let mut mps_seq = mps_par.clone();

    let shots = 2048usize;
    let par_samples = mps_par.sample_basis_states(shots, 777).unwrap();

    #[cfg(feature = "parallel")]
    let seq_samples = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| mps_seq.sample_basis_states(shots, 777).unwrap());
    #[cfg(not(feature = "parallel"))]
    let seq_samples = mps_seq.sample_basis_states(shots, 777).unwrap();

    assert_eq!(par_samples.words(), seq_samples.words());

    // Distribution matches exact statevector probabilities.
    let mut counts = vec![0usize; 1 << n];
    for s in 0..shots {
        counts[par_samples.words()[s] as usize] += 1;
    }
    let mut max_err = 0.0f64;
    for (idx, &p) in exact_probs.iter().enumerate() {
        let emp = counts[idx] as f64 / shots as f64;
        max_err = max_err.max((emp - p).abs());
    }
    assert!(max_err < 0.03, "batched MPS sampling max_err={max_err:.4}");

    // Local Pauli shadows: bit-exact across thread counts.
    let n_words = n.div_ceil(64);
    let snaps = 512usize;
    let mut basis_x = vec![0u64; snaps * n_words];
    let mut basis_z = vec![0u64; snaps * n_words];
    let mut rng = ChaCha8Rng::seed_from_u64(123);
    for snap in 0..snaps {
        basis_x[snap] = rng.random::<u64>() & ((1u64 << n) - 1);
        basis_z[snap] = rng.random::<u64>() & ((1u64 << n) - 1);
    }
    let sh_par = mps_par
        .sample_local_pauli_shadows(&basis_x, &basis_z, snaps, 999)
        .unwrap();
    #[cfg(feature = "parallel")]
    let sh_seq = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| {
            mps_seq
                .sample_local_pauli_shadows(&basis_x, &basis_z, snaps, 999)
                .unwrap()
        });
    #[cfg(not(feature = "parallel"))]
    let sh_seq = mps_seq
        .sample_local_pauli_shadows(&basis_x, &basis_z, snaps, 999)
        .unwrap();
    assert_eq!(sh_par, sh_seq);
}

#[test]
fn block_sparse_u1_and_z2_direct_sampling_matches_exact_and_is_bit_exact() {
    use crate::backend::statevector::StatevectorBackend;

    // 1. U(1) XXZ chain (both untruncated and truncated).
    let n = 10;
    let mut c_u1 = Circuit::new(n, 0);
    for q in (1..n).step_by(2) {
        c_u1.add_gate(Gate::X, &[q]);
    }
    for layer in 0..6 {
        for q in (layer % 2..n - 1).step_by(2) {
            let dt = 0.3;
            let e_zz = Complex64::from_polar(1.0, -dt * 0.5);
            let e_opp = Complex64::from_polar(1.0, dt * 0.5);
            let c_val = (2.0 * dt * 0.8).cos();
            let s_val = (2.0 * dt * 0.8).sin();
            let mat = [
                [e_zz, ZERO, ZERO, ZERO],
                [
                    ZERO,
                    e_opp * c_val,
                    e_opp * Complex64::new(0.0, -s_val),
                    ZERO,
                ],
                [
                    ZERO,
                    e_opp * Complex64::new(0.0, -s_val),
                    e_opp * c_val,
                    ZERO,
                ],
                [ZERO, ZERO, ZERO, e_zz],
            ];
            c_u1.add_gate(Gate::Fused2q(Box::new(mat)), &[q, q + 1]);
        }
        for q in 0..n {
            c_u1.add_gate(Gate::Rz(0.1 * (q as f64 - 4.5)), &[q]);
        }
    }

    let mut sv = StatevectorBackend::new(42);
    sv.init(n, 0).unwrap();
    sv.apply_instructions(&c_u1.instructions).unwrap();
    let exact_probs = sv.probabilities().unwrap();

    let mut mps = MpsBackend::new(42, 64);
    mps.init(n, 0).unwrap();
    mps.apply_instructions(&c_u1.instructions).unwrap();
    assert!(mps.sym_chain.is_some());

    let shots = 4096usize;
    let par_samples = mps.sample_basis_states(shots, 555).unwrap();
    let mut mps2 = MpsBackend::new(42, 64);
    mps2.init(n, 0).unwrap();
    mps2.apply_instructions(&c_u1.instructions).unwrap();
    #[cfg(feature = "parallel")]
    let seq_samples = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(|| mps2.sample_basis_states(shots, 555).unwrap());
    #[cfg(not(feature = "parallel"))]
    let seq_samples = mps2.sample_basis_states(shots, 555).unwrap();
    assert_eq!(par_samples.words(), seq_samples.words());

    let mut counts = vec![0usize; 1 << n];
    for s in 0..shots {
        let bits = par_samples.words()[s] as usize;
        assert_eq!(bits.count_ones() as usize, n / 2, "U(1) charge violated");
        counts[bits] += 1;
    }
    let mut max_err = 0.0f64;
    for (idx, &p) in exact_probs.iter().enumerate() {
        let emp = counts[idx] as f64 / shots as f64;
        max_err = max_err.max((emp - p).abs());
    }
    assert!(
        max_err < 0.03,
        "U(1) block-sparse sampling max_err={max_err:.4}"
    );

    // Truncated U(1) triggers block-sparse right-canonicalization and matches dense distribution.
    let mut mps_trunc = MpsBackend::new(42, 8);
    mps_trunc.init(n, 0).unwrap();
    mps_trunc.apply_instructions(&c_u1.instructions).unwrap();
    assert!(mps_trunc.sym_chain.is_some());
    let dense_probs = mps_trunc.probabilities().unwrap();
    let trunc_samples = mps_trunc.sample_basis_states(shots, 666).unwrap();
    let mut t_counts = vec![0usize; 1 << n];
    for s in 0..shots {
        let bits = trunc_samples.words()[s] as usize;
        assert_eq!(bits.count_ones() as usize, n / 2);
        t_counts[bits] += 1;
    }
    let mut t_max_err = 0.0f64;
    for (idx, &p) in dense_probs.iter().enumerate() {
        let emp = t_counts[idx] as f64 / shots as f64;
        t_max_err = t_max_err.max((emp - p).abs());
    }
    assert!(
        t_max_err < 0.03,
        "truncated U(1) block-sparse sampling max_err={t_max_err:.4}"
    );
}

#[test]
fn reduced_density_gemm_matches_statevector_across_centers_and_gaps() {
    use crate::backend::statevector::StatevectorBackend;

    let n = 10;
    let circuit = crate::circuits::brickwork_circuit(n, 8, 0xABCD_1234);

    let mut sv = StatevectorBackend::new(42);
    sv.init(n, 0).unwrap();
    sv.apply_instructions(&circuit.instructions).unwrap();

    let mut mps = MpsBackend::new(42, 64);
    mps.init(n, 0).unwrap();
    mps.apply_instructions(&circuit.instructions).unwrap();
    assert!(mps.current_max_bond_dim() >= 16);

    // Test 1q RDM with center on site, left of site, right of site, and None.
    for target in [0usize, 4, 9] {
        let ref_1q = sv.reduced_density_matrix_1q(target).unwrap();
        for center_opt in [Some(0usize), Some(target), Some(n - 1), None] {
            let mut m = mps.clone();
            match center_opt {
                Some(c) => m.establish_center(c),
                None => m.center = None,
            }
            let got = m.reduced_density_matrix_1q(target).unwrap();
            for r in 0..2 {
                for c in 0..2 {
                    assert!(
                        (got[r][c] - ref_1q[r][c]).norm() < 1e-12,
                        "1q RDM target={target} center={center_opt:?} ({r},{c})"
                    );
                }
            }
        }
    }

    // Test multi-site RDM (contiguous and gapped) with GEMM contraction.
    for sub in [&[2usize, 3][..], &[1, 4], &[2, 5, 7]] {
        let ref_rdm = sv.reduced_density_matrix(sub).unwrap();
        let got_rdm = mps.reduced_density_matrix(sub).unwrap();
        assert_eq!(got_rdm.len(), ref_rdm.len());
        for (idx, (a, b)) in got_rdm.iter().zip(&ref_rdm).enumerate() {
            assert!(
                (a - b).norm() < 1e-12,
                "multi-site RDM sub={sub:?} idx={idx} diff={:.3e}",
                (a - b).norm()
            );
        }
    }
}

#[test]
fn u1_postselection_and_normalize_invalidate_cached_sym_chain() {
    let mut c = Circuit::new(4, 0);
    c.add_gate(Gate::X, &[0]);
    c.add_gate(Gate::X, &[2]);
    c.add_pauli_rotation(0.7, &[PauliTerm::x(0), PauliTerm::x(1)]);
    c.add_pauli_rotation(0.7, &[PauliTerm::y(0), PauliTerm::y(1)]);
    c.add_pauli_rotation(0.5, &[PauliTerm::x(2), PauliTerm::x(3)]);
    c.add_pauli_rotation(0.5, &[PauliTerm::y(2), PauliTerm::y(3)]);
    c.add_pauli_rotation(0.4, &[PauliTerm::x(1), PauliTerm::x(2)]);
    c.add_pauli_rotation(0.4, &[PauliTerm::y(1), PauliTerm::y(2)]);

    // Session flow: U(1) prefix populates sym_chain, then unnormalized project
    // followed by normalize must clear it before sampling.
    let mut session =
        crate::Session::new(4, crate::BackendKind::Mps { max_bond_dim: 64 }, 42).unwrap();
    session.apply_circuit(&c).unwrap();
    let p = session.project(0, true, false).unwrap();
    assert!(p > 0.05 && p < 0.95, "unexpected branch prob {p}");

    let norm_sq = session.normalize().unwrap();
    assert!((norm_sq - p).abs() < 1e-12, "norm_sq={norm_sq} vs p={p}");

    let post_norm_shots = session.sample(100).unwrap();
    assert!(
        post_norm_shots.iter().all(|&bits| (bits & 1) == 1),
        "normalized postselection must keep q0 == 1 in all sampled shots"
    );

    // Direct backend checks: verify sym_chain is populated by the U(1) prefix
    // and cleared independently by project_qubit(normalize=false) and normalize_state.
    let mut mps_proj = MpsBackend::new(42, 64);
    mps_proj.init(4, 0).unwrap();
    mps_proj.apply_instructions(&c.instructions).unwrap();
    assert!(
        mps_proj.sym_chain.is_some(),
        "fixture must populate cached U(1) sym_chain"
    );

    let mut mps_norm = MpsBackend::new(42, 64);
    mps_norm.init(4, 0).unwrap();
    mps_norm.apply_instructions(&c.instructions).unwrap();
    assert!(mps_norm.sym_chain.is_some());
    mps_norm.normalize_state().unwrap();
    assert!(
        mps_norm.sym_chain.is_none(),
        "normalize_state must clear cached sym_chain"
    );

    mps_proj.project_qubit(0, true, false).unwrap();
    assert!(
        mps_proj.sym_chain.is_none(),
        "unnormalized project_qubit must clear cached sym_chain"
    );
    let samples = mps_proj.sample_basis_states(100, 99).unwrap();
    for shot in 0..100 {
        assert!(
            samples.bit(shot, 0),
            "shot {shot} sampled q0=0 after projecting q0=1"
        );
    }

    // Impossible postselection must error without corrupting the state.
    assert!(mps_proj.project_qubit(0, false, false).is_err());
    let after_err = mps_proj.sample_basis_states(32, 100).unwrap();
    for shot in 0..32 {
        assert!(after_err.bit(shot, 0));
    }
}
