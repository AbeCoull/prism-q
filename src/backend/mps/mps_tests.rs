use super::*;
use crate::circuit::Circuit;
use crate::sim;
use crate::test_support::assert_probs_close;

const EPS: f64 = 1e-10;

fn run_mps(circuit: &Circuit) -> MpsBackend {
    let mut b = MpsBackend::new(42, 64);
    sim::run_on(&mut b, circuit).unwrap();
    b
}

fn run_mps_probs(circuit: &Circuit) -> Vec<f64> {
    let b = run_mps(circuit);
    b.probabilities().unwrap()
}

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
fn test_svd_2x2() {
    let a = vec![
        Complex64::new(3.0, 0.0),
        Complex64::new(1.0, 0.0),
        Complex64::new(2.0, 0.0),
        Complex64::new(4.0, 0.0),
    ];
    let r = svd(&a, 2, 2);
    assert_eq!(r.s.len(), 2);
    assert!(r.s[0] >= r.s[1]);

    let mut recon = [ZERO; 4];
    for c in 0..2 {
        for row in 0..2 {
            for kk in 0..2 {
                recon[c * 2 + row] += r.u[kk * r.u_rows + row]
                    * Complex64::new(r.s[kk], 0.0)
                    * r.vt[kk * r.vt_cols + c];
            }
        }
    }
    for i in 0..4 {
        assert!(
            (recon[i] - a[i]).norm() < 1e-10,
            "recon[{i}] = {:?}, expected {:?}",
            recon[i],
            a[i]
        );
    }
}

#[test]
fn test_svd_rank_deficient() {
    let a = vec![
        Complex64::new(1.0, 0.0),
        Complex64::new(2.0, 0.0),
        Complex64::new(2.0, 0.0),
        Complex64::new(4.0, 0.0),
    ];
    let r = svd(&a, 2, 2);
    assert!(r.s[1] < 1e-10, "second singular value should be ~0");
}

#[test]
fn test_svd_identity() {
    let a = vec![ONE, ZERO, ZERO, ONE];
    let r = svd(&a, 2, 2);
    assert!((r.s[0] - 1.0).abs() < 1e-10);
    assert!((r.s[1] - 1.0).abs() < 1e-10);
}

#[test]
fn svd_jacobi_keeps_the_singular_vectors_orthonormal_across_six_decades() {
    // `U0 diag(s) V0^H` with `U0` and `V0` orthonormalized by Gram-Schmidt
    // has spectrum `s` to rounding, and the factors must come back orthonormal
    // at every scale, not only on the leading values.
    let n = 8;
    let unitary = |seed: u64| {
        let mut state = seed;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        let mut q: Vec<Complex64> = (0..n * n).map(|_| Complex64::new(next(), next())).collect();
        for j in 0..n {
            for _pass in 0..2 {
                for i in 0..j {
                    let dot: Complex64 = (0..n).map(|r| q[i * n + r].conj() * q[j * n + r]).sum();
                    for r in 0..n {
                        let qi = q[i * n + r];
                        q[j * n + r] -= dot * qi;
                    }
                }
            }
            let norm = l2_norm(&q[j * n..(j + 1) * n]);
            for r in 0..n {
                q[j * n + r] /= norm;
            }
        }
        q
    };
    let u0 = unitary(1);
    let v0 = unitary(2);
    let s: Vec<f64> = (0..n).map(|k| 10f64.powf(-6.0 * k as f64 / 7.0)).collect();
    let mut a = vec![ZERO; n * n];
    for c in 0..n {
        for r in 0..n {
            for k in 0..n {
                a[c * n + r] += u0[k * n + r] * s[k] * v0[k * n + c].conj();
            }
        }
    }

    // The construction itself carries rounding of order `eps * s[0] / s[k]`
    // into the tail, so the spectrum is held to an absolute figure.
    let res = svd_jacobi(&a, n, n);
    for (k, (got, want)) in res.s.iter().zip(&s).enumerate() {
        assert!((got - want).abs() < 1e-12, "s[{k}] = {got} expected {want}");
    }
    for j in 0..n {
        for k in 0..n {
            let u: Complex64 = (0..n)
                .map(|r| res.u[j * res.u_rows + r].conj() * res.u[k * res.u_rows + r])
                .sum();
            let v: Complex64 = (0..n)
                .map(|c| res.vt[j * res.vt_cols + c] * res.vt[k * res.vt_cols + c].conj())
                .sum();
            let delta = if j == k { ONE } else { ZERO };
            assert!((u - delta).norm() < 1e-13, "u[{j}].u[{k}] = {u}");
            assert!((v - delta).norm() < 1e-13, "vt[{j}].vt[{k}] = {v}");
        }
    }
}

#[cfg(feature = "parallel")]
#[test]
fn svd_faer_recovers_the_vectors_divide_and_conquer_loses() {
    // An upper bidiagonal cut from a 48-qubit grid circuit's two-site update:
    // a rank-deficient head of paired values over a tail of rounding noise.
    // faer's divide-and-conquer returns NaN singular vectors on it with `Ok`.
    const DIAG: [f64; 129] = [
        1.631e-2, 2.797e-2, 2.896e-2, 2.864e-2, 2.736e-2, 2.881e-2, 2.85e-2, 2.889e-2, 2.078e-2,
        2.136e-3, 1.66e-3, 2.081e-3, 2.151e-3, 2.009e-3, 1.604e-3, 2.195e-3, 2.822e-3, 2.153e-2,
        2.794e-2, 2.847e-2, 2.794e-2, 2.896e-2, 2.951e-2, 2.75e-2, 2.725e-2, 6.897e-3, 1.945e-3,
        1.767e-3, 1.135e-3, 1.212e-3, 2.492e-3, 1.776e-3, 2.576e-3, 2.142e-2, 2.863e-2, 2.906e-2,
        2.922e-2, 2.903e-2, 2.863e-2, 2.869e-2, 1.86e-2, 1.758e-3, 1.905e-3, 1.483e-3, 1.916e-3,
        1.087e-3, 1.108e-3, 2.727e-3, 1.475e-2, 2.857e-2, 2.837e-2, 2.927e-2, 2.932e-2, 2.87e-2,
        2.842e-2, 1.612e-2, 1.239e-3, 1.613e-3, 1.265e-3, 1.665e-3, 1.998e-3, 4.238e-4, 6.345e-3,
        2.706e-2, 2.948e-2, 2.927e-2, 2.948e-2, 2.899e-2, 2.949e-2, 2.69e-2, 3.169e-3, 1.077e-3,
        1.688e-3, 1.23e-3, 1.521e-4, 1.199e-3, 8.489e-3, 2.818e-2, 2.915e-2, 2.92e-2, 2.954e-2,
        2.93e-2, 5.88e-3, 1.206e-3, 7.965e-4, 4.392e-4, 6.59e-5, 1.388e-3, 3.034e-2, 1.536e-11,
        1.96e-11, 1.163e-11, 1.318e-11, 7.775e-12, 9.866e-12, 7.446e-12, 1.242e-11, 1.478e-11,
        1.071e-11, 1.273e-11, 1.115e-11, 1.263e-11, 1.089e-11, 7.849e-12, 1.455e-11, 1.038e-11,
        9.003e-12, 1.593e-11, 7.31e-12, 1.448e-11, 8.048e-12, 6.573e-12, 6.432e-12, 6.738e-12,
        9.909e-12, 6.377e-12, 8.434e-12, 7.743e-12, 7.441e-12, 6.933e-12, 8.584e-12, 8.339e-12,
        6.069e-12, 9.82e-12, 6.569e-12, 6.468e-12, 5.549e-12, 5.477e-12, 9.348e-12,
    ];
    const SUPER: [f64; 128] = [
        5.937e-3, 7.349e-4, 2.138e-3, 9.829e-4, 2.358e-3, 2.655e-3, 2.421e-3, 2.215e-3, 2.005e-2,
        2.843e-2, 2.9e-2, 2.884e-2, 2.823e-2, 2.852e-2, 2.822e-2, 2.883e-2, 1.854e-2, 3.185e-3,
        1.435e-3, 1.534e-3, 1.125e-3, 2.047e-3, 1.312e-3, 1.768e-3, 7.574e-3, 2.803e-2, 2.916e-2,
        2.872e-2, 2.903e-2, 2.883e-2, 2.856e-2, 2.862e-2, 1.985e-2, 1.93e-3, 8.886e-4, 1.252e-3,
        1.619e-3, 1.661e-3, 1.924e-3, 1.162e-3, 2.169e-2, 2.976e-2, 2.815e-2, 2.869e-2, 2.915e-2,
        2.957e-2, 2.806e-2, 2.537e-2, 1.448e-3, 1.022e-3, 1.854e-3, 1.291e-3, 1.511e-3, 1.56e-3,
        2.24e-3, 2.521e-2, 2.866e-2, 2.903e-2, 2.91e-2, 2.855e-2, 2.959e-2, 2.833e-2, 1.032e-2,
        1.111e-3, 1.147e-3, 6.973e-4, 1.049e-3, 1.469e-3, 1.554e-3, 1.134e-2, 2.853e-2, 2.917e-2,
        2.946e-2, 2.877e-2, 2.865e-2, 2.887e-2, 4.5e-3, 4.341e-4, 1.299e-3, 1.723e-3, 4.404e-4,
        1.329e-4, 2.819e-2, 2.997e-2, 2.958e-2, 2.891e-2, 3.034e-2, 3.805e-4, 7.664e-10, 2.537e-11,
        1.059e-11, 1.456e-11, 7.312e-12, 8.344e-12, 8.848e-12, 9.03e-12, 1.576e-11, 8.806e-12,
        9.904e-12, 1.321e-11, 1.141e-11, 1.286e-11, 8.591e-12, 9.696e-12, 1.646e-11, 7.711e-12,
        1.288e-11, 9.204e-12, 1.082e-11, 1.114e-11, 6.571e-12, 6.335e-12, 6.736e-12, 8.403e-12,
        8.866e-12, 6.2e-12, 6.842e-12, 9.474e-12, 6.725e-12, 6.705e-12, 8.766e-12, 7.767e-12,
        6.287e-12, 9.288e-12, 6.274e-12, 5.536e-12, 5.135e-12, 7.812e-12,
    ];
    let n = DIAG.len();
    let mut a = vec![ZERO; n * n];
    for i in 0..n {
        a[i * n + i] = Complex64::new(DIAG[i], 0.0);
        if i + 1 < n {
            a[(i + 1) * n + i] = Complex64::new(SUPER[i], 0.0);
        }
    }
    let finite = |z: &Complex64| z.re.is_finite() && z.im.is_finite();

    let raw = faer::MatRef::from_column_major_slice(&a, n, n)
        .thin_svd()
        .unwrap();
    let raw_u = raw.U();
    assert!(
        (0..n).any(|j| (0..n).any(|i| !finite(&raw_u[(i, j)]))),
        "faer's divide-and-conquer no longer fails on this input"
    );

    let r = svd_faer(&a, n, n);
    assert!(r.u.iter().chain(&r.vt).all(finite));
    assert!(r.s.windows(2).all(|w| w[0] >= w[1]));
    let norm = l2_norm(&a);
    let mut err = 0.0f64;
    for c in 0..n {
        for row in 0..n {
            let x: Complex64 = (0..n)
                .map(|k| r.u[k * r.u_rows + row] * r.s[k] * r.vt[k * r.vt_cols + c])
                .sum();
            err += (x - a[c * n + row]).norm_sqr();
        }
    }
    assert!(
        err.sqrt() < 1e-13 * norm,
        "relative reconstruction error {}",
        err.sqrt() / norm
    );

    let sv = svd_singular_values(&a, n, n);
    assert_eq!(sv.len(), r.s.len());
    for (k, (&got, &want)) in sv.iter().zip(&r.s).enumerate() {
        assert!((got - want).abs() < 1e-12, "s[{k}]: {got} vs {want}");
    }
}

// A 128 by 128 product of rank 64 with a graded spectrum, the shape of a SWAP
// through a saturated bond. faer's divide-and-conquer returns finite factors
// that reconstruct it only to 1e-8, which an exact-bond chain carries into its
// amplitudes.
#[cfg(feature = "parallel")]
#[test]
fn svd_faer_rejects_an_inaccurate_divide_and_conquer() {
    use rand::SeedableRng;
    let (n, rank) = (128usize, 64usize);
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let mut entry =
        |scale: f64| Complex64::new(rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5) * scale;
    let left: Vec<Complex64> = (0..n * rank).map(|_| entry(1.0)).collect();
    let right: Vec<Complex64> = (0..rank * n)
        .map(|i| entry(0.85f64.powi((i % rank) as i32)))
        .collect();
    let mut a = vec![ZERO; n * n];
    for c in 0..n {
        for p in 0..rank {
            let weight = right[c * rank + p];
            for r in 0..n {
                a[c * n + r] += left[p * n + r] * weight;
            }
        }
    }
    let relative_error = |u: &dyn Fn(usize, usize) -> Complex64,
                          s: &[f64],
                          vt: &dyn Fn(usize, usize) -> Complex64| {
        let mut err = 0.0f64;
        for c in 0..n {
            for r in 0..n {
                let x: Complex64 = (0..n).map(|k| u(r, k) * s[k] * vt(k, c)).sum();
                err += (x - a[c * n + r]).norm_sqr();
            }
        }
        err.sqrt() / l2_norm(&a)
    };

    let raw = faer::MatRef::from_column_major_slice(&a, n, n)
        .thin_svd()
        .unwrap();
    let raw_s: Vec<f64> = (0..n).map(|k| raw.S()[k].re).collect();
    let raw_error = relative_error(&|r, k| raw.U()[(r, k)], &raw_s, &|k, c| {
        raw.V()[(c, k)].conj()
    });
    assert!(
        raw_error > 1e-10,
        "faer's divide-and-conquer no longer fails on this input ({raw_error:e})"
    );

    let res = svd_faer(&a, n, n);
    let error = relative_error(&|r, k| res.u[k * res.u_rows + r], &res.s, &|k, c| {
        res.vt[k * res.vt_cols + c]
    });
    assert!(error < 1e-13, "relative reconstruction error {error:e}");

    let sv = svd_singular_values(&a, n, n);
    assert_eq!(sv.len(), res.s.len());
    for (k, (&got, &want)) in sv.iter().zip(&res.s).enumerate() {
        assert!((got - want).abs() < 1e-12, "s[{k}]: {got} vs {want}");
    }
}

#[test]
fn test_svd_wide_matrix() {
    let a = vec![
        Complex64::new(1.0, 0.0),
        Complex64::new(0.0, 1.0),
        Complex64::new(2.0, 0.0),
        Complex64::new(0.0, -1.0),
        Complex64::new(3.0, 0.0),
        Complex64::new(1.0, 1.0),
    ];
    let r = svd(&a, 2, 3);
    assert_eq!(r.u_rows, 2);
    assert_eq!(r.vt_cols, 3);

    let mut recon = [ZERO; 6];
    for c in 0..3 {
        for row in 0..2 {
            for kk in 0..2 {
                recon[c * 2 + row] += r.u[kk * r.u_rows + row]
                    * Complex64::new(r.s[kk], 0.0)
                    * r.vt[kk * r.vt_cols + c];
            }
        }
    }
    for i in 0..6 {
        assert!(
            (recon[i] - a[i]).norm() < 1e-10,
            "recon[{i}] = {:?}, expected {:?}",
            recon[i],
            a[i]
        );
    }
}

#[test]
fn test_init_zero_state() {
    let mut b = MpsBackend::new(42, 64);
    b.init(3, 0).unwrap();
    assert_eq!(b.sites.len(), 3);
    for s in &b.sites {
        assert_eq!(s.bond_left, 1);
        assert_eq!(s.bond_right, 1);
        assert_eq!(s.data.len(), 2);
        assert!((s.data[0] - ONE).norm() < EPS);
        assert!((s.data[1] - ZERO).norm() < EPS);
    }
}

#[test]
fn test_x_gate() {
    let mut c = Circuit::new(1, 0);
    c.add_gate(Gate::X, &[0]);
    assert_probs_close(&run_mps_probs(&c), &[0.0, 1.0], EPS);
}

#[test]
fn test_h_gate() {
    let mut c = Circuit::new(1, 0);
    c.add_gate(Gate::H, &[0]);
    assert_probs_close(&run_mps_probs(&c), &[0.5, 0.5], EPS);
}

#[test]
fn test_hh_is_identity() {
    let mut c = Circuit::new(1, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::H, &[0]);
    assert_probs_close(&run_mps_probs(&c), &[1.0, 0.0], EPS);
}

#[test]
fn test_rz_preserves_zero() {
    let mut c = Circuit::new(1, 0);
    c.add_gate(Gate::Rz(1.234), &[0]);
    assert_probs_close(&run_mps_probs(&c), &[1.0, 0.0], EPS);
}

#[test]
fn test_rx_pi() {
    let mut c = Circuit::new(1, 0);
    c.add_gate(Gate::Rx(std::f64::consts::PI), &[0]);
    assert_probs_close(&run_mps_probs(&c), &[0.0, 1.0], EPS);
}

#[test]
fn test_bell_state() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    assert_probs_close(&run_mps_probs(&c), &[0.5, 0.0, 0.0, 0.5], EPS);
}

#[test]
fn test_bell_bond_dim() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    let b = run_mps(&c);
    assert_eq!(b.sites[0].bond_right, 2);
    assert_eq!(b.sites[1].bond_left, 2);
}

#[test]
fn test_cx_no_flip() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::Cx, &[0, 1]);
    assert_probs_close(&run_mps_probs(&c), &[1.0, 0.0, 0.0, 0.0], EPS);
}

#[test]
fn test_cz_phase() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::X, &[0]);
    c.add_gate(Gate::X, &[1]);
    c.add_gate(Gate::Cz, &[0, 1]);
    assert_probs_close(&run_mps_probs(&c), &[0.0, 0.0, 0.0, 1.0], EPS);
}

#[test]
fn test_swap() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::X, &[1]);
    c.add_gate(Gate::Swap, &[0, 1]);
    assert_probs_close(&run_mps_probs(&c), &[0.0, 1.0, 0.0, 0.0], EPS);
}

#[test]
fn test_ghz_3() {
    let mut c = Circuit::new(3, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Cx, &[1, 2]);
    let probs = run_mps_probs(&c);
    assert_probs_close(&probs, &[0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5], EPS);
}

#[test]
fn test_non_adjacent_cx() {
    let mut c = Circuit::new(3, 0);
    c.add_gate(Gate::X, &[0]);
    c.add_gate(Gate::Cx, &[0, 2]);
    assert_probs_close(
        &run_mps_probs(&c),
        &[0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        EPS,
    );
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
fn test_fused_gate() {
    let h_mat = Gate::H.matrix_2x2();
    let t_mat = Gate::T.matrix_2x2();
    let mut fused = [[ZERO; 2]; 2];
    for i in 0..2 {
        for j in 0..2 {
            for k in 0..2 {
                fused[i][j] += t_mat[i][k] * h_mat[k][j];
            }
        }
    }

    let mut c1 = Circuit::new(1, 0);
    c1.add_gate(Gate::H, &[0]);
    c1.add_gate(Gate::T, &[0]);
    let p1 = run_mps_probs(&c1);

    let mut c2 = Circuit::new(1, 0);
    c2.add_gate(Gate::Fused(Box::new(fused)), &[0]);
    let p2 = run_mps_probs(&c2);

    assert_probs_close(&p1, &p2, EPS);
}

#[test]
fn test_supports_fused_gates() {
    let b = MpsBackend::new(42, 64);
    assert!(b.supports_fused_gates());
}

#[test]
fn test_probabilities_cap() {
    let mut b = MpsBackend::new(42, 64);
    b.init(usize::BITS as usize, 0).unwrap();
    assert!(b.probabilities().is_err());
}

#[test]
fn test_mcu_matrix_toffoli() {
    let x_mat = Gate::X.matrix_2x2();
    let gate = mcu_matrix(2, &x_mat);
    // 8×8 matrix: identity for states 0..5, then X on target for states 6,7
    // state 6 = |110⟩, state 7 = |111⟩ → swap these
    assert!((gate[6 * 8 + 6] - ZERO).norm() < 1e-12); // 6→6 should be 0
    assert!((gate[7 * 8 + 6] - ONE).norm() < 1e-12); // 6→7
    assert!((gate[6 * 8 + 7] - ONE).norm() < 1e-12); // 7→6
    assert!((gate[7 * 8 + 7] - ZERO).norm() < 1e-12); // 7→7 should be 0
    // Diagonal entries for 0..5 should be 1
    for s in 0..6 {
        assert!((gate[s * 8 + s] - ONE).norm() < 1e-12, "state {s}");
    }
}

fn assert_mps_matches_statevector(circuit: &crate::circuit::Circuit) {
    use crate::backend::statevector::StatevectorBackend;

    let mut sv = StatevectorBackend::new(42);
    sv.init(circuit.num_qubits, circuit.num_classical_bits)
        .unwrap();
    for inst in &circuit.instructions {
        sv.apply(inst).unwrap();
    }
    let sv_probs = sv.probabilities().unwrap();

    let mut mps = MpsBackend::new(42, 128);
    mps.init(circuit.num_qubits, circuit.num_classical_bits)
        .unwrap();
    for inst in &circuit.instructions {
        mps.apply(inst).unwrap();
    }
    let mps_probs = mps.probabilities().unwrap();

    for (i, (a, b)) in sv_probs.iter().zip(&mps_probs).enumerate() {
        assert!((a - b).abs() < 1e-10, "prob[{i}]: sv={a}, mps={b}");
    }
}

#[test]
fn test_toffoli_adjacent() {
    use crate::circuit::Circuit;
    use crate::gates::McuData;

    let x_mat = Gate::X.matrix_2x2();
    let mut c = Circuit::new(3, 0);
    // Set controls to |1⟩
    c.add_gate(Gate::X, &[0]);
    c.add_gate(Gate::X, &[1]);
    // Toffoli: should flip target
    c.add_gate(
        Gate::Mcu(Box::new(McuData {
            mat: x_mat,
            num_controls: 2,
        })),
        &[0, 1, 2],
    );
    assert_mps_matches_statevector(&c);
}

#[test]
fn test_toffoli_no_flip() {
    use crate::circuit::Circuit;
    use crate::gates::McuData;

    let x_mat = Gate::X.matrix_2x2();
    let mut c = Circuit::new(3, 0);
    // Only one control is set, should NOT flip target
    c.add_gate(Gate::X, &[0]);
    c.add_gate(
        Gate::Mcu(Box::new(McuData {
            mat: x_mat,
            num_controls: 2,
        })),
        &[0, 1, 2],
    );
    assert_mps_matches_statevector(&c);
}

#[test]
fn test_toffoli_non_adjacent() {
    use crate::circuit::Circuit;
    use crate::gates::McuData;

    let x_mat = Gate::X.matrix_2x2();
    let mut c = Circuit::new(5, 0);
    c.add_gate(Gate::X, &[0]);
    c.add_gate(Gate::X, &[2]);
    c.add_gate(
        Gate::Mcu(Box::new(McuData {
            mat: x_mat,
            num_controls: 2,
        })),
        &[0, 2, 4],
    );
    assert_mps_matches_statevector(&c);
}

#[test]
fn test_cccx() {
    use crate::circuit::Circuit;
    use crate::gates::McuData;

    let x_mat = Gate::X.matrix_2x2();
    let mut c = Circuit::new(4, 0);
    c.add_gate(Gate::X, &[0]);
    c.add_gate(Gate::X, &[1]);
    c.add_gate(Gate::X, &[2]);
    c.add_gate(
        Gate::Mcu(Box::new(McuData {
            mat: x_mat,
            num_controls: 3,
        })),
        &[0, 1, 2, 3],
    );
    assert_mps_matches_statevector(&c);
}

#[test]
fn test_mcu_arbitrary_unitary() {
    use crate::circuit::Circuit;
    use crate::gates::McuData;

    let ry_mat = Gate::Ry(std::f64::consts::FRAC_PI_4).matrix_2x2();
    let mut c = Circuit::new(3, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::X, &[1]);
    c.add_gate(
        Gate::Mcu(Box::new(McuData {
            mat: ry_mat,
            num_controls: 2,
        })),
        &[0, 1, 2],
    );
    assert_mps_matches_statevector(&c);
}

#[test]
fn test_non_adjacent_layout_tracks_logical_targets() {
    let mut c = Circuit::new(6, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::X, &[5]);
    c.add_gate(Gate::Cx, &[0, 5]);
    c.add_gate(Gate::Ry(0.37), &[0]);
    c.add_gate(Gate::Rz(-0.52), &[5]);
    c.add_gate(Gate::Swap, &[0, 3]);
    c.add_gate(Gate::S, &[3]);
    c.add_gate(Gate::Cx, &[1, 4]);
    c.add_gate(Gate::H, &[4]);
    assert_mps_matches_statevector(&c);
}

#[test]
fn canonicalize_logical_order_preserves_state() {
    let mut c = Circuit::new(6, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::X, &[5]);
    c.add_gate(Gate::Cx, &[0, 5]);
    c.add_gate(Gate::Ry(0.37), &[2]);
    c.add_gate(Gate::Cz, &[2, 5]);

    let mut b = run_mps(&c);
    let before = b.export_statevector().unwrap();
    b.canonicalize_logical_order().unwrap();
    assert_eq!(b.logical_to_site, vec![0, 1, 2, 3, 4, 5]);
    let after = b.export_statevector().unwrap();
    for (i, (a, e)) in after.iter().zip(&before).enumerate() {
        assert!(
            (*a - *e).norm() < EPS,
            "amp[{i}] differs: actual={a:?}, expected={e:?}"
        );
    }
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

#[test]
fn test_batch_phase_decomposition() {
    use crate::circuit::Circuit;
    use crate::gates::BatchPhaseData;

    let phase1 = Complex64::from_polar(1.0, 0.5);
    let phase2 = Complex64::from_polar(1.0, 1.2);

    let mut c = Circuit::new(3, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::H, &[1]);
    c.add_gate(Gate::H, &[2]);
    c.add_gate(
        Gate::BatchPhase(Box::new(BatchPhaseData {
            phases: smallvec::smallvec![(1, phase1), (2, phase2)],
        })),
        &[0, 1, 2],
    );
    assert_mps_matches_statevector(&c);
}

// Dispatch resolves sites before the bubble, and the one-phase case goes
// through the logical entry point instead, so a routed layout is what tells a
// mapping done once from one done twice.
#[test]
fn a_one_phase_batch_follows_the_routed_layout() {
    use crate::gates::BatchPhaseData;

    let n = 8;
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::H, &[q]);
    }
    c.add_gate(Gate::Cz, &[0, 5]);
    c.add_gate(
        Gate::BatchPhase(Box::new(BatchPhaseData {
            phases: smallvec::smallvec![(2, Complex64::from_polar(1.0, 0.9))],
        })),
        &[5, 2],
    );
    for q in 0..n {
        c.add_gate(Gate::H, &[q]);
    }
    assert_mps_matches_statevector(&c);
}

#[test]
fn svd_epsilon_default_is_pinned() {
    let b = MpsBackend::new(42, 64);
    assert_eq!(b.svd_epsilon, 1e-12);
}

#[test]
#[should_panic(expected = "svd epsilon")]
fn svd_epsilon_rejects_one() {
    MpsBackend::new(42, 64).set_svd_epsilon(1.0);
}

// Uncapped brickwork saturates its width ceiling, so a raised threshold must
// show as a lower peak bond, a reported discard, and a realized error within
// a small factor of that discard (the estimate is first order, not a
// certificate, and the factor it understates by grows with the number of
// truncating SVDs; 10x is headroom, not a measured ratio).
#[test]
fn raised_epsilon_lowers_bond_and_reports_the_discard() {
    let circuit = crate::circuits::brickwork_circuit(14, 20, 42);

    let mut exact = MpsBackend::new(42, 4096);
    exact.init(14, 0).unwrap();
    exact.apply_instructions(&circuit.instructions).unwrap();
    let reference = exact.export_statevector().unwrap();
    let exact_bond = exact.current_max_bond_dim();

    let mut b = MpsBackend::new(42, 4096);
    b.set_svd_epsilon(1e-3);
    b.init(14, 0).unwrap();
    b.apply_instructions(&circuit.instructions).unwrap();

    assert!(
        b.current_max_bond_dim() < exact_bond,
        "raised threshold left the peak bond at {} against {exact_bond}",
        b.current_max_bond_dim()
    );
    let discarded = b.truncation_discarded();
    assert!(discarded > 0.0, "raised threshold reported no discard");
    match b.exactness() {
        crate::sim::Exactness::Approximate {
            fidelity_lower_bound: Some(bound),
        } => assert!((bound - (1.0 - discarded)).abs() < 1e-15),
        other => panic!("expected a reported bound, got {other:?}"),
    }

    let v = b.export_statevector().unwrap();
    let inner: Complex64 = reference.iter().zip(&v).map(|(r, x)| r.conj() * x).sum();
    let realized_err = 1.0 - inner.norm_sqr();
    assert!(
        realized_err < 10.0 * discarded,
        "realized error {realized_err:.3e} against reported discard {discarded:.3e}"
    );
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

// The cap ladder, which the epsilon test above does not reach: that one holds
// cap 4096 and varies the SVD threshold instead. The export is normalized, so
// the overlap reads direction error alone, and lost norm is read off the chain
// itself; an unnormalized overlap would count the same discarded weight twice,
// once as lost norm and once as direction error. Both
// halves stay inside the reported discard, at 0.69 and 0.72 of it by cap 64,
// and both go vacuous at cap 4, whose discard has passed 1. Monotonicity holds
// for this fixture rather than by construction: no canonical gauge is kept, so
// the subspace one cap keeps does not nest inside the next.
#[test]
fn tighter_caps_lose_more_and_report_it() {
    let circuit = crate::circuits::brickwork_circuit(14, 20, 42);

    let mut exact = MpsBackend::new(42, 4096);
    exact.init(14, 0).unwrap();
    exact.apply_instructions(&circuit.instructions).unwrap();
    let reference = exact.export_statevector().unwrap();
    assert!(exact.truncation_discarded() < 1e-20);

    // 2^7 bounds the Schmidt rank of any 14-qubit chain, so the 256 default
    // cannot truncate at this width and the ladder below is the coverage.
    let exact_bond = exact.current_max_bond_dim();
    assert!(exact_bond > 64, "caps under {exact_bond} have to truncate");

    let mut tighter_error = f64::INFINITY;
    for cap in [4usize, 16, 64] {
        let mut b = MpsBackend::new(42, cap);
        b.init(14, 0).unwrap();
        b.apply_instructions(&circuit.instructions).unwrap();

        let v = b.export_statevector().unwrap();
        let kept = b.pauli_expectation(&[]).unwrap().re;
        let inner: Complex64 = reference.iter().zip(&v).map(|(r, x)| r.conj() * x).sum();
        let realized = 1.0 - inner.norm_sqr();
        let discarded = b.truncation_discarded();

        assert!(
            realized <= tighter_error,
            "cap {cap} realized {realized:.3e}, no better than {tighter_error:.3e} at the cap below it"
        );
        tighter_error = realized;

        assert!(
            realized < 1.5 * discarded,
            "cap {cap} realized {realized:.3e} against reported discard {discarded:.3e}"
        );
        assert!(
            1.0 - kept < 1.5 * discarded,
            "cap {cap} kept only {kept:.3e} of the weight against reported discard {discarded:.3e}"
        );
    }
}

fn mps_after(circuit: &Circuit, cap: usize) -> MpsBackend {
    let mut b = MpsBackend::new(42, cap);
    b.init(circuit.num_qubits, 0).unwrap();
    b.apply_instructions(&circuit.instructions).unwrap();
    b
}

// At a threshold of zero only the cap can make a cut lose, so a chain under
// the cap is the one path that never records a center.
fn exact_mps_after(circuit: &Circuit, cap: usize) -> MpsBackend {
    let mut b = MpsBackend::new(42, cap);
    b.set_svd_epsilon(0.0);
    b.init(circuit.num_qubits, 0).unwrap();
    b.apply_instructions(&circuit.instructions).unwrap();
    b
}

fn bell_pairs(n: usize) -> Circuit {
    let mut c = Circuit::new(n, 0);
    for q in (0..n).step_by(2) {
        c.add_gate(Gate::H, &[q]);
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    c
}

// A chain of CX gates off one flipped qubit: every gate runs the two-qubit
// path and no cut carries more than one singular value.
fn classical_cascade(n: usize) -> Circuit {
    let mut c = Circuit::new(n, 0);
    c.add_gate(Gate::X, &[0]);
    for q in 0..n - 1 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    c
}

fn interior_bonds(b: &MpsBackend) -> Vec<usize> {
    b.sites[..b.sites.len() - 1]
        .iter()
        .map(|t| t.bond_right)
        .collect()
}

// A sweep to the far end is a canonicalization: it factorizes every site it
// crosses whatever gauge that site was in. The shapes cover a saturated chain,
// an odd width, a truncated chain, interior bonds of 1, and a product state.
#[test]
fn move_center_makes_every_other_site_an_isometry() {
    for (label, circuit, cap, bond_range) in [
        (
            "brickwork_8",
            crate::circuits::brickwork_circuit(8, 6, 42),
            4096,
            (2, 8),
        ),
        (
            "brickwork_7",
            crate::circuits::brickwork_circuit(7, 6, 43),
            4096,
            (2, 8),
        ),
        (
            "brickwork_8_cap4",
            crate::circuits::brickwork_circuit(8, 6, 42),
            4,
            (2, 4),
        ),
        ("bell_pairs_6", bell_pairs(6), 4096, (1, 2)),
        ("product_5", Circuit::new(5, 0), 4096, (1, 1)),
    ] {
        let n = circuit.num_qubits;
        let mut b = mps_after(&circuit, cap);
        b.establish_center(n - 1);
        b.assert_gauge(n - 1);

        let bonds = interior_bonds(&b);
        assert_eq!(
            (*bonds.iter().min().unwrap(), *bonds.iter().max().unwrap()),
            bond_range,
            "{label} bond profile {bonds:?}"
        );

        for target in (0..n).rev() {
            b.move_center(target);
            b.assert_gauge(target);
        }
        for target in 0..n {
            b.move_center(target);
            b.assert_gauge(target);
        }
    }
}

// Every ordered pair of positions, so a move that loses a singular value or
// mismatches a reshape shows up as a changed amplitude or a changed norm.
#[test]
fn moving_the_center_between_any_two_sites_preserves_the_state() {
    let n = 6;
    let mut base = mps_after(&crate::circuits::brickwork_circuit(n, 6, 42), 4096);
    base.establish_center(n - 1);
    let reference = base.export_statevector().unwrap();
    let reference_norm = base.pauli_expectation(&[]).unwrap().re;

    for from in 0..n {
        for to in 0..n {
            let mut b = base.clone();
            b.move_center(from);
            b.move_center(to);
            b.assert_gauge(to);

            let norm = b.pauli_expectation(&[]).unwrap().re;
            assert!(
                (norm - reference_norm).abs() < 1e-12,
                "norm {norm} after {from} -> {to}, expected {reference_norm}"
            );
            let v = b.export_statevector().unwrap();
            for (i, (r, x)) in reference.iter().zip(&v).enumerate() {
                assert!(
                    (r - x).norm() < 1e-12,
                    "amplitude {i} moved to {x} from {r} after {from} -> {to}"
                );
            }
        }
    }
}

// Drift: each step refactorizes the site it leaves, so the isometry error is
// that factorization's own and must not accumulate over a long walk. The
// fixture reaches bond 16 under a cap of 32, so no step truncates.
#[test]
fn repeated_center_moves_do_not_degrade_the_isometry() {
    let n = 8;
    let mut b = mps_after(&crate::circuits::brickwork_circuit(n, 8, 42), 32);
    b.establish_center(n - 1);
    let reference = b.export_statevector().unwrap();
    let bonds = interior_bonds(&b);
    let first = b.gauge_deviation(n - 1);

    let mut worst = first;
    let mut steps = 0usize;
    for _ in 0..30 {
        for target in (0..n).rev() {
            b.move_center(target);
            worst = worst.max(b.gauge_deviation(target));
        }
        for target in 0..n {
            b.move_center(target);
            worst = worst.max(b.gauge_deviation(target));
        }
        steps += 2 * (n - 1);
    }
    assert_eq!(steps, 420);

    assert!(
        worst <= GAUGE_TOLERANCE,
        "gauge deviation reached {worst:.3e} over {steps} steps, from {first:.3e}"
    );
    assert_eq!(
        interior_bonds(&b),
        bonds,
        "a walk that truncates nothing must leave the bond profile alone"
    );
    let v = b.export_statevector().unwrap();
    for (i, (r, x)) in reference.iter().zip(&v).enumerate() {
        assert!(
            (r - x).norm() < 1e-12,
            "amplitude {i} moved to {x} from {r} over {steps} steps"
        );
    }
}

// The two write conventions differ only in which site keeps diag(S), so they
// leave the same state under a different gauge: the weight site is the center
// the update leaves behind, and the update picks it from the side the center
// arrives on.
#[test]
fn a_two_site_update_weights_the_side_the_center_travels_toward() {
    let n = 6;
    let left_site = 2;
    let gate = Gate::Cx.matrix_4x4();

    let mut base = mps_after(&crate::circuits::brickwork_circuit(n, 6, 42), 4096);
    base.establish_center(left_site);

    let mut weighted_right = base.clone();
    weighted_right
        .apply_adjacent_two_qubit(&gate, left_site, true)
        .unwrap();
    assert_eq!(weighted_right.center, Some(left_site + 1));

    let mut weighted_left = base.clone();
    weighted_left.move_center(left_site + 1);
    weighted_left
        .apply_adjacent_two_qubit(&gate, left_site, true)
        .unwrap();
    assert_eq!(weighted_left.center, Some(left_site));

    // The kernel factorizes with `svd`, whose isometry is looser than the one a
    // center move writes: the U side reads 5.1e-14 on this fixture against
    // 1.6e-15 for the V dagger side, so both are held to a bound the SVD
    // meets rather than to the move's 1e-14.
    for (center, deviation) in [
        (left_site + 1, weighted_right.gauge_deviation(left_site + 1)),
        (left_site, weighted_left.gauge_deviation(left_site)),
    ] {
        assert!(
            deviation < 1e-12,
            "site {center} carries a gauge deviation of {deviation:.3e}"
        );
    }

    assert_ne!(
        weighted_right.sites[left_site].data, weighted_left.sites[left_site].data,
        "both directions wrote the same left site, so the convention did nothing"
    );

    let expected = weighted_right.export_statevector().unwrap();
    let actual = weighted_left.export_statevector().unwrap();
    for (i, (e, a)) in expected.iter().zip(&actual).enumerate() {
        assert!(
            (e - a).norm() < 1e-12,
            "amplitude {i} reads {a} weighting left against {e} weighting right"
        );
    }
}

#[test]
fn thin_qr_drops_a_dependent_column_and_keeps_the_product() {
    // Column 2 is three times column 0, so the factorization has rank 2 and
    // still has to reproduce all three columns.
    let (rows, cols) = (4usize, 3usize);
    let c0 = [1.0, 2.0, -1.0, 0.5];
    let c1 = [0.0, 1.0, 1.0, -2.0];
    let mut a = vec![ZERO; rows * cols];
    for i in 0..rows {
        a[i] = Complex64::new(c0[i], 0.0);
        a[rows + i] = Complex64::new(c1[i], 0.0);
        a[2 * rows + i] = Complex64::new(3.0 * c0[i], 0.0);
    }

    let mut qr = ThinQr::default();
    qr.factorize(&a, rows, cols);
    assert_eq!(qr.rank, 2);
    for i in 0..qr.rank {
        for j in 0..qr.rank {
            let dot: Complex64 = (0..rows)
                .map(|k| qr.q[i * rows + k].conj() * qr.q[j * rows + k])
                .sum();
            let want = if i == j { ONE } else { ZERO };
            assert!((dot - want).norm() < 1e-14, "column {i} against {j}: {dot}");
        }
    }
    for j in 0..cols {
        for k in 0..rows {
            let got: Complex64 = (0..qr.rank)
                .map(|i| qr.q[i * rows + k] * qr.r[i * cols + j])
                .sum();
            assert!(
                (got - a[j * rows + k]).norm() < 1e-13,
                "column {j} row {k}: {got} against {}",
                a[j * rows + k]
            );
        }
    }
}

// Wide enough to take the blocked Householder arm under `parallel`, and the
// same contract as the small cases: an isometry, and a product that reproduces
// the input.
#[test]
fn thin_qr_of_a_wide_matrix_is_an_isometry_that_reproduces_the_input() {
    use rand::{RngExt, SeedableRng};
    let (rows, cols) = (128usize, 128usize);
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(42);
    let a: Vec<Complex64> = (0..rows * cols)
        .map(|_| Complex64::new(rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5))
        .collect();

    let mut qr = ThinQr::default();
    qr.factorize(&a, rows, cols);
    assert_eq!(qr.rank, cols);
    for i in 0..qr.rank {
        for j in 0..qr.rank {
            let dot: Complex64 = (0..rows)
                .map(|k| qr.q[i * rows + k].conj() * qr.q[j * rows + k])
                .sum();
            let want = if i == j { ONE } else { ZERO };
            assert!((dot - want).norm() < 1e-12, "column {i} against {j}: {dot}");
        }
    }
    for j in 0..cols {
        for k in 0..rows {
            let got: Complex64 = (0..qr.rank)
                .map(|i| qr.q[i * rows + k] * qr.r[i * cols + j])
                .sum();
            assert!(
                (got - a[j * rows + k]).norm() < 1e-12,
                "column {j} row {k}: {got} against {}",
                a[j * rows + k]
            );
        }
    }
}

#[test]
fn thin_qr_of_a_zero_matrix_is_still_an_isometry() {
    let (rows, cols) = (4usize, 2usize);
    let mut qr = ThinQr::default();

    // On buffers a dense factorization has already filled, since that is how
    // the walk reaches this: the kept column reads a norm of 1.4 if the zero
    // case takes what it finds there.
    let dense: Vec<Complex64> = (0..rows * cols)
        .map(|i| Complex64::new(i as f64 + 1.0, 0.5))
        .collect();
    qr.factorize(&dense, rows, cols);
    assert_eq!(qr.rank, 2);

    qr.factorize(&vec![ZERO; rows * cols], rows, cols);
    assert_eq!(qr.rank, 1);
    assert!((l2_norm(&qr.q[..rows]) - 1.0).abs() < 1e-15);
    assert!(qr.r[..cols].iter().all(|x| x.norm() == 0.0));
}

// Four columns against two rows: the cap stops the loop at rank 2, and the two
// columns it kept already span every column, so the pair it drops carries the
// factorization's rounding and the product still reproduces the input.
#[test]
fn thin_qr_books_only_rounding_when_it_runs_out_of_rank() {
    let (rows, cols) = (2usize, 4usize);
    let a: Vec<Complex64> = (0..rows * cols)
        .map(|i| Complex64::new(1.0 + i as f64, 0.5 * i as f64 - 1.0))
        .collect();

    let mut qr = ThinQr::default();
    qr.factorize(&a, rows, cols);
    assert_eq!(qr.rank, 2);
    assert!(
        qr.discarded < 1e-28,
        "the rank cap dropped {:.3e} of relative weight",
        qr.discarded
    );
    for j in 0..cols {
        for k in 0..rows {
            let got: Complex64 = (0..qr.rank)
                .map(|i| qr.q[i * rows + k] * qr.r[i * cols + j])
                .sum();
            assert!(
                (got - a[j * rows + k]).norm() < 1e-14,
                "column {j} row {k}: {got} against {}",
                a[j * rows + k]
            );
        }
    }
}

// Squared 2-norm distance between two chains over one site layout, taken on
// the stored tensors: a truncated chain is not normalized and every read
// rescales, which would hide the very weight under test.
fn squared_distance(a: &MpsBackend, b: &MpsBackend) -> f64 {
    a.pauli_expectation(&[]).unwrap().re - 2.0 * a.inner_product(b).unwrap().re
        + b.pauli_expectation(&[]).unwrap().re
}

// Apply `gate` to `base` twice, once with room for every singular value and
// once under `cap`, and return what the capped run booked against the distance
// it moved the state.
//
// The booked figure is the fraction of the cut's weight that went, so on a
// chain whose norm a projection or a Kraus branch has already taken below one
// it is that fraction of the norm that the distance can be compared against.
fn one_cut(base: &MpsBackend, cap: usize, gate: impl Fn(&mut MpsBackend)) -> (f64, f64) {
    let mut kept = base.clone();
    kept.max_bond_dim = usize::MAX;
    kept.svd_epsilon = 0.0;
    kept.reset_truncation_tracking();
    gate(&mut kept);
    assert!(
        kept.truncation_discarded() < 1e-30,
        "the reference run lost {:.3e}",
        kept.truncation_discarded()
    );

    let mut cut = base.clone();
    cut.max_bond_dim = cap;
    cut.reset_truncation_tracking();
    gate(&mut cut);

    let norm = base.pauli_expectation(&[]).unwrap().re;
    (
        cut.truncation_discarded() * norm,
        squared_distance(&kept, &cut),
    )
}

fn cx_at(left_site: usize) -> impl Fn(&mut MpsBackend) {
    move |b: &mut MpsBackend| {
        b.apply_adjacent_two_qubit(&Gate::Cx.matrix_4x4(), left_site, true)
            .unwrap();
    }
}

// The property the center exists for: against an orthonormal environment the
// weight a cut drops is the squared 2-norm distance it moves the state, so the
// number the cut books is the error it made rather than a bound on it. Held per
// cut, since the strict bound over a sequence is the square of the summed
// square roots and a whole-circuit version would test that looser claim
// instead. Without the center, cap 3 here books 0.28 against a realized 0.13.
#[test]
fn a_capped_cut_books_the_error_it_makes() {
    let base = mps_after(&crate::circuits::brickwork_circuit(8, 6, 42), 4096);
    for cap in [2usize, 3, 5] {
        let (booked, realized) = one_cut(&base, cap, cx_at(3));
        assert!(booked > 1e-3, "cap {cap} truncated nothing to check");
        assert!(
            (realized - booked).abs() < 1e-14,
            "cap {cap} booked {booked:.15e} and moved the state {realized:.15e}"
        );
    }
}

// Under the cap and under the gauge rank, a chain whose cuts drop nothing the
// factorization resolves takes the path it took before, untouched.
#[test]
fn a_chain_under_the_cap_stays_off_the_walk() {
    for (label, circuit, cap, peak) in [
        ("cascade_6", classical_cascade(6), 32, 1),
        ("bell_pairs_6", bell_pairs(6), 32, 2),
        (
            "brickwork_10_d4",
            crate::circuits::brickwork_circuit(10, 4, 42),
            256,
            4,
        ),
    ] {
        let b = mps_after(&circuit, cap);
        assert_eq!(b.current_max_bond_dim(), peak, "{label} bond peak");
        assert_eq!(
            b.center, None,
            "{label} recorded a center under a cap of {cap}"
        );
        assert_eq!(
            b.center_steps, 0,
            "{label} walked the chain under a cap of {cap}"
        );
    }

    // The boundary, so the assertion above is a predicate and not an accident:
    // a rank-4 cut clears a cap of 4 and does not clear a cap of 3.
    let circuit = crate::circuits::brickwork_circuit(10, 2, 42);
    assert_eq!(mps_after(&circuit, 4).current_max_bond_dim(), 2);
    assert_eq!(mps_after(&circuit, 4).center, None);
    assert!(mps_after(&circuit, 3).center.is_some());
}

// Under the gauge rank a threshold cut is judged by what it drops: a value
// the factorization resolves takes the center before it is cut, one at the
// factorization's own rounding does not. `Rzz` on `|++>` leaves the pair with
// Schmidt values `cos(t/2)` and `sin(t/2)`, so the angle places the second
// value on either side of the resolution while both sit under the default
// threshold.
#[test]
fn a_cut_gauges_when_it_drops_what_the_factorization_resolves() {
    for (angle, gauged) in [(2e-13, true), (2e-17, false)] {
        let mut circuit = Circuit::new(6, 0);
        for q in 0..6 {
            circuit.add_gate(Gate::H, &[q]);
        }
        circuit.add_gate(Gate::Rzz(angle), &[2, 3]);
        let b = mps_after(&circuit, 64);
        assert_eq!(b.current_max_bond_dim(), 1, "angle {angle:e}");
        assert_eq!(b.center.is_some(), gauged, "angle {angle:e}");
        if gauged {
            assert!(
                b.truncation_discarded() > 1e-27,
                "angle {angle:e} booked nothing"
            );
        } else {
            assert_eq!(b.center_steps, 0);
        }
    }
}

// At the gauge rank the threshold alone takes the center, whatever the cuts
// drop, and the mark outlives the bonds that set it.
#[test]
fn a_chain_whose_bonds_reach_the_gauge_rank_takes_the_center() {
    let circuit = crate::circuits::brickwork_circuit(14, 24, 42);
    let b = mps_after(&circuit, 4096);
    assert_eq!(b.current_max_bond_dim(), GAUGE_RANK);
    assert!(b.center.is_some(), "no center at the gauge rank");
    assert_eq!(b.bond_high_water, GAUGE_RANK);

    let mut b = exact_mps_after(&circuit, 4096);
    assert_eq!(b.center, None, "a threshold of zero took the center");
    assert!(b.bond_high_water >= GAUGE_RANK);
    b.set_svd_epsilon(1e-12);
    cx_at(0)(&mut b);
    assert!(
        b.center.is_some(),
        "the high-water mark did not take the center"
    );
}

// A center that claims more than the chain has is worse than none: a move
// repairs the span it walks and leaves the rest wrong. Check every step of a
// run rather than the end of one.
#[test]
fn the_gauge_holds_through_a_circuit_that_drives_the_policy() {
    let n = 8;
    let circuit = crate::circuits::brickwork_circuit(n, 10, 42);
    let mut b = MpsBackend::new(42, 8);
    b.init(n, 0).unwrap();

    let mut checked = 0usize;
    for instruction in &circuit.instructions {
        b.apply(instruction).unwrap();
        if let Some(center) = b.center {
            // The kernel factorizes with `svd`, whose isometry is looser than
            // the walk's QR, so this is the bound the SVD meets rather than the
            // 1e-14 a move is held to.
            let worst = b.gauge_deviation(center);
            assert!(
                worst < 1e-12,
                "gauge deviation {worst:.3e} about center {center}"
            );
            checked += 1;
        }
    }

    assert!(
        checked > 50,
        "the policy engaged for {checked} of {} instructions",
        circuit.instructions.len()
    );
    assert!(b.truncation_discarded() > 0.0, "the cap never bit");
}

fn chain_with_center(center: usize) -> MpsBackend {
    let mut b = MpsBackend::new(42, 4096);
    b.init(6, 1).unwrap();
    b.apply_instructions(&crate::circuits::brickwork_circuit(6, 6, 42).instructions)
        .unwrap();
    b.establish_center(center);
    b
}

// A write that is not an isometry breaks the gauge on a site the record claims
// one for, and a later move would repair the span it walks and leave that site
// wrong. Drop the record instead, so the next cut rebuilds.
#[test]
fn a_non_unitary_write_off_the_center_drops_it() {
    let center = 2;
    let damping = [[ONE, ZERO], [ZERO, Complex64::new(0.5, 0.0)]];

    let mut kraus = chain_with_center(center);
    kraus.apply_1q_matrix(center + 1, &damping).unwrap();
    assert_eq!(kraus.center, None, "a Kraus branch kept the record");

    // What dropping it buys: the cut after a Kraus branch still books the error
    // it makes, because it rebuilds rather than trusting a stale record.
    let (booked, realized) = one_cut(&kraus, 3, cx_at(3));
    assert!(booked > 1e-3, "the cut truncated nothing to check");
    assert!(
        (realized - booked).abs() < 1e-14,
        "after a Kraus branch the cut booked {booked:.15e} and moved the state {realized:.15e}"
    );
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

// End to end: a chain of Schmidt rank 2 under a cap of 3 drives the policy on
// every pair away from the ends, while the state itself never loses a singular
// value, which leaves the comparison exact rather than tolerant of truncation.
#[test]
fn a_policy_driven_circuit_matches_the_statevector() {
    let n = 6;
    let mut circuit = Circuit::new(n, 0);
    circuit.add_gate(Gate::Ry(0.7), &[0]);
    for q in 0..n - 1 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    for q in 0..n - 1 {
        circuit.add_gate(Gate::Rz(0.3 + q as f64), &[q]);
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }

    let b = mps_after(&circuit, 3);
    assert!(b.center.is_some(), "the fixture never drove the policy");
    assert_eq!(b.current_max_bond_dim(), 2);
    // The walk is exact and books nothing, which the CAMPS T-gate path reads
    // as a hard error when it is not so.
    assert!(b.center_steps > 0, "the walk never moved the center");
    assert_eq!(b.truncation_discarded(), 0.0);

    let mut sv = crate::backend::statevector::StatevectorBackend::new(42);
    sv.init(n, 0).unwrap();
    sv.apply_instructions(&circuit.instructions).unwrap();

    let expected = sv.export_statevector().unwrap();
    let actual = b.export_statevector().unwrap();
    for (i, (e, a)) in expected.iter().zip(&actual).enumerate() {
        assert!(
            (e - a).norm() < 1e-15,
            "amplitude {i} reads {a} against {e}"
        );
    }
}

// The parking rule is what makes the policy affordable: the update leaves the
// center on the far side of the pair in the direction of travel, so a run of
// adjacent gates carries it along without a factorization of its own.
#[test]
fn a_run_of_adjacent_gates_carries_the_center_along() {
    let n = 10;
    let mut b = MpsBackend::new(42, 4);
    b.init(n, 0).unwrap();
    b.apply_instructions(&crate::circuits::brickwork_circuit(n, 6, 42).instructions)
        .unwrap();
    assert!(b.center.is_some(), "the fixture never drove the policy");
    b.move_center(n - 2);

    // Rightward: the run pays the reach to the first pair and one step to turn
    // the center around, after which each pair already has it on its left.
    let mark = b.center_steps;
    for q in 0..n - 1 {
        b.dispatch_gate(&Gate::Cx, &[q, q + 1]).unwrap();
    }
    assert_eq!(
        b.center_steps - mark,
        n - 2,
        "rightward run of {} gates",
        n - 1
    );

    // Leftward: the pair the center already sits on takes the weight on its
    // left instead, which turns the run around for nothing.
    let mark = b.center_steps;
    for q in (0..n - 1).rev() {
        b.dispatch_gate(&Gate::Cx, &[q, q + 1]).unwrap();
    }
    assert_eq!(b.center_steps - mark, 0, "leftward run of {} gates", n - 1);

    // A routed hop is monotone as well: the swaps march the pair together from
    // the far end inward, so the center pays the jump to the first swap and
    // nothing after it.
    assert_eq!(b.center, Some(0));
    let mark = b.center_steps;
    b.dispatch_gate(&Gate::Cx, &[1, 7]).unwrap();
    assert_eq!(b.center_steps - mark, 7, "hop from site 1 to site 7");
}

// A block gate decomposes left to right and leaves the weight on the last site
// of the block, so the center ends there and the walk owes only the distance
// into the block.
#[test]
fn a_block_gate_leaves_the_center_at_the_block_end() {
    use crate::gates::McuData;

    let n = 10;
    let mut b = MpsBackend::new(42, 4);
    b.init(n, 0).unwrap();
    b.apply_instructions(&crate::circuits::brickwork_circuit(n, 6, 42).instructions)
        .unwrap();
    // From the left of the block, so the walk into it and the re-point after
    // it land on different sites: a center left at the near edge reads a gauge
    // deviation of 9.6e-1 there.
    b.move_center(1);

    let mark = b.center_steps;
    let mat = [[ZERO, ONE], [ONE, ZERO]];
    b.dispatch_gate(
        &Gate::Mcu(Box::new(McuData {
            num_controls: 2,
            mat,
        })),
        &[3, 4, 5],
    )
    .unwrap();

    let center = b.center.expect("the block gate dropped the center");
    assert_eq!(center, 5);
    assert_eq!(b.center_steps - mark, 2, "the walk stops at the near edge");
    let worst = b.gauge_deviation(center);
    assert!(
        worst < 1e-13,
        "gauge deviation {worst:.3e} after a block gate"
    );
}

// Bubble routing makes its own kernel calls rather than going through the
// two-qubit entry point, so the policy has to reach it there.
#[test]
fn bubble_routing_keeps_the_center() {
    use crate::gates::BatchPhaseData;

    let n = 8;
    let mut b = MpsBackend::new(42, 4);
    b.init(n, 0).unwrap();
    b.apply_instructions(&crate::circuits::brickwork_circuit(n, 6, 42).instructions)
        .unwrap();
    assert!(b.center.is_some(), "the fixture never drove the policy");

    b.dispatch_gate(
        &Gate::BatchPhase(Box::new(BatchPhaseData {
            phases: smallvec::smallvec![
                (1, Complex64::from_polar(1.0, 0.5)),
                (5, Complex64::from_polar(1.0, 1.2)),
                (6, Complex64::from_polar(1.0, 2.1)),
            ],
        })),
        &[3],
    )
    .unwrap();

    let center = b.center.expect("bubble routing dropped the center");
    let worst = b.gauge_deviation(center);
    assert!(
        worst < 1e-13,
        "gauge deviation {worst:.3e} about center {center}"
    );
}

fn mcu_at(control_pair: [usize; 3]) -> impl Fn(&mut MpsBackend) {
    use crate::gates::McuData;

    let gate = Gate::Mcu(Box::new(McuData {
        num_controls: 2,
        mat: [[ZERO, ONE], [ONE, ZERO]],
    }));
    move |b: &mut MpsBackend| {
        b.dispatch_gate(&gate, &control_pair).unwrap();
    }
}

// The gauge is not bookkeeping. A cut against a non-orthogonal environment
// keeps a different subspace, so it lands further from the state the uncapped
// run holds: 2.0x, 1.5x and 4.8x further on the three caps below, and 1.8x on
// the block gate. A center claimed but not held is the only way left to reach
// such a cut, which is why the invalidation rules exist.
#[test]
fn a_centered_cut_lands_closer_than_one_in_the_wrong_gauge() {
    let base = mps_after(&crate::circuits::brickwork_circuit(8, 6, 42), 4096);
    let mut stale = base.clone();
    stale.center = Some(3);

    for cap in [2usize, 3, 5] {
        let (_, centered) = one_cut(&base, cap, cx_at(3));
        let (_, ungauged) = one_cut(&stale, cap, cx_at(3));
        assert!(
            centered < 0.9 * ungauged,
            "cap {cap} moved the state {centered:.6e} centered against {ungauged:.6e} ungauged"
        );
    }

    let (_, centered) = one_cut(&base, 3, mcu_at([3, 4, 5]));
    let (_, ungauged) = one_cut(&stale, 3, mcu_at([3, 4, 5]));
    assert!(
        centered < 0.9 * ungauged,
        "the block gate moved the state {centered:.6e} centered against {ungauged:.6e} ungauged"
    );
}

// A raised threshold cuts real weight on a chain whose bonds never approach
// the cap, so the cap alone does not decide whether the gauge matters. At 0.2
// this cut books 1.700606e-2 and moves the state by the same, where an
// ungauged one books 6.900e-3 against a realized 9.587e-3, understating by
// 28% the error it made.
#[test]
fn a_raised_epsilon_gauges_a_chain_under_the_cap() {
    let mut base = mps_after(&crate::circuits::brickwork_circuit(8, 6, 42), 4096);
    base.set_svd_epsilon(0.2);

    let (booked, realized) = one_cut(&base, 4096, cx_at(3));
    assert!(booked > 1e-3, "the raised threshold cut nothing to check");
    assert!(
        (realized - booked).abs() < 1e-14,
        "booked {booked:.15e} against a realized {realized:.15e}"
    );

    // A threshold of zero cuts nothing, so it leaves the chain on the
    // unchanged path.
    let exact = exact_mps_after(&crate::circuits::brickwork_circuit(8, 6, 42), 4096);
    assert_eq!(exact.center, None);
    assert_eq!(exact.center_steps, 0);
}

// The block decomposition truncates at every one of its cuts, so it needs a
// trigger of its own rather than only inheriting a center the two-qubit path
// left behind.
#[test]
fn a_block_gate_establishes_a_center_of_its_own() {
    let base = exact_mps_after(&crate::circuits::brickwork_circuit(8, 6, 42), 4096);
    assert_eq!(base.center, None);

    let (booked, realized) = one_cut(&base, 3, mcu_at([3, 4, 5]));

    let mut cut = base.clone();
    cut.max_bond_dim = 3;
    mcu_at([3, 4, 5])(&mut cut);
    assert_eq!(cut.center, Some(5));
    assert!(cut.center_steps > 0, "the block gate never walked");

    // Three sites decompose in two cuts and the total sums both, so it answers
    // for the accumulation rather than for one cut: 1.514759e-1 booked against
    // a realized 1.457433e-1, over rather than under.
    assert!(
        booked >= realized && booked < 1.1 * realized,
        "the block booked {booked:.6e} against a realized {realized:.6e}"
    );
}

// The block decomposition cuts where the two-site kernel does, so a block on
// a chain under both gauge marks owes the same spectrum retry: a value the
// factorization resolves takes the center before the block is cut again, one
// at the factorization's own rounding does not. A controlled phase of `angle`
// on three sites of a product of plus states leaves the block a Schmidt value
// of about `angle / 4`, which the angle places on either side of the
// resolution while both sit under the default threshold.
#[test]
fn a_block_gate_gauges_when_it_drops_what_the_factorization_resolves() {
    use crate::gates::McuData;

    for (angle, gauged) in [(2e-13, true), (2e-17, false)] {
        let mut circuit = Circuit::new(6, 0);
        for q in 0..6 {
            circuit.add_gate(Gate::H, &[q]);
        }
        circuit.add_gate(
            Gate::Mcu(Box::new(McuData {
                num_controls: 2,
                mat: [[ONE, ZERO], [ZERO, Complex64::from_polar(1.0, angle)]],
            })),
            &[2, 3, 4],
        );

        let b = mps_after(&circuit, 64);
        assert_eq!(b.current_max_bond_dim(), 1, "angle {angle:e}");
        assert_eq!(b.center.is_some(), gauged, "angle {angle:e}");
        if gauged {
            assert!(
                b.truncation_discarded() > 0.0,
                "angle {angle:e} booked nothing"
            );
        } else {
            assert_eq!(b.center_steps, 0, "angle {angle:e}");
        }
    }
}

// The retry end to end: the first cut keeps every value it has, the second
// drops one the factorization resolves and aborts, and what comes out of the
// second pass is the state the dense vector holds. The rollback itself is
// pinned field by field below.
#[test]
fn a_block_retry_lands_on_the_statevector() {
    use crate::gates::McuData;

    let n = 6;
    let mut circuit = Circuit::new(n, 0);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    let prefix = mps_after(&circuit, 64);
    assert_eq!(prefix.center, None, "the prefix gauged before the block");
    assert_eq!(prefix.current_max_bond_dim(), 2);

    circuit.add_gate(
        Gate::Mcu(Box::new(McuData {
            num_controls: 2,
            mat: Gate::Ry(2e-13).matrix_2x2(),
        })),
        &[0, 1, 2],
    );

    let b = mps_after(&circuit, 64);
    assert!(b.center.is_some(), "the block never retried");
    assert!(b.center_steps > 0, "the retry never walked");
    assert!(b.truncation_discarded() > 0.0, "the retry booked nothing");
    assert_eq!(b.current_max_bond_dim(), 2);

    let mut sv = crate::backend::statevector::StatevectorBackend::new(42);
    sv.init(n, 0).unwrap();
    sv.apply_instructions(&circuit.instructions).unwrap();

    let expected = sv.export_statevector().unwrap();
    let actual = b.export_statevector().unwrap();
    for (i, (e, a)) in expected.iter().zip(&actual).enumerate() {
        assert!(
            (e - a).norm() < 1e-12,
            "amplitude {i} reads {a} against {e}"
        );
    }
}

// The rollback, field by field, taken straight off the aborted attempt rather
// than through the retry that follows it. The two angle pairs make different
// fields answer: under the resolution the first cut truncates and books while
// writing one value, over the threshold it writes two and raises the bond
// high-water mark. Both abort on the second cut.
#[test]
fn the_block_rollback_puts_back_every_field_it_touched() {
    let n = 6;
    let mut circuit = Circuit::new(n, 0);
    for q in 0..n {
        circuit.add_gate(Gate::H, &[q]);
    }

    for (first, expected_water) in [(2e-17, 1usize), (2e-6, 2)] {
        // Diagonal over three sites: a phase across the block's first cut, and
        // one across its second that the factorization resolves.
        let mut gate = vec![ZERO; 64];
        for state in 0..8usize {
            let mut angle = 0.0;
            if state & 6 == 6 {
                angle += first;
            }
            if state & 3 == 3 {
                angle += 2e-13;
            }
            gate[state * 8 + state] = Complex64::from_polar(1.0, angle);
        }

        let mut b = mps_after(&circuit, 64);
        assert_eq!(b.center, None, "the chain gauged before the block");
        assert_eq!(b.bond_high_water, 1);
        let sites = b.sites.clone();
        let booked = b.truncation_discarded();

        let mut attempt = b.clone();
        assert!(
            !attempt.cut_block(&gate, 8, 0, 3),
            "first {first:e}: the attempt did not abort"
        );
        assert_eq!(
            attempt.bond_high_water, 1,
            "first {first:e}: the attempt left its high-water mark"
        );
        assert_eq!(
            attempt.truncation_discarded(),
            booked,
            "first {first:e}: the attempt left its booking"
        );
        for (site, (x, y)) in attempt.sites.iter().zip(&sites).enumerate() {
            assert_eq!(
                (x.bond_left, x.bond_right),
                (y.bond_left, y.bond_right),
                "first {first:e}: site {site} shape"
            );
            assert!(
                x.data == y.data,
                "first {first:e}: site {site} data differs"
            );
        }

        // What the attempt would have left behind, so the assertions above are
        // predicates rather than accidents: the gauged pass writes the same
        // first cut, and its mark is the one the rollback had to undo.
        b.establish_center(0);
        assert!(b.cut_block(&gate, 8, 0, 3));
        assert_eq!(
            b.bond_high_water, expected_water,
            "first {first:e}: the cut never wrote the mark the rollback undoes"
        );
    }
}

// The rollback puts back the booking and the high-water mark as well as the
// sites. The block below carries a controlled phase across its first cut small
// enough to sit under the resolution, which that cut books and continues past,
// and one across its second cut over it, which aborts: a booking left in place
// would be counted twice. Without the restore this reads 2.500180312933e-27
// against the 2.500180287933e-27 a chain gauged up front produces.
#[test]
fn a_block_retry_puts_back_what_the_attempt_booked() {
    let n = 6;
    let mut circuit = Circuit::new(n, 0);
    for q in 0..n {
        circuit.add_gate(Gate::H, &[q]);
    }

    // Diagonal over the three sites of the block, with the first site of the
    // block in the high bit: a phase on its first pair and one on its second.
    let mut gate = vec![ZERO; 64];
    for s in 0..8usize {
        let mut angle = 0.0;
        if s & 6 == 6 {
            angle += 2e-17;
        }
        if s & 3 == 3 {
            angle += 2e-13;
        }
        gate[s * 8 + s] = Complex64::from_polar(1.0, angle);
    }

    let mut retried = mps_after(&circuit, 64);
    assert_eq!(retried.center, None, "the chain gauged before the block");
    retried.apply_adjacent_n_qubit(&gate, 8, 0).unwrap();
    assert!(retried.center.is_some(), "the block never retried");

    let mut reference = mps_after(&circuit, 64);
    reference.establish_center(0);
    reference.apply_adjacent_n_qubit(&gate, 8, 0).unwrap();

    assert_eq!(
        retried.truncation_discarded(),
        reference.truncation_discarded(),
        "the attempt left its booking behind"
    );
    assert_eq!(retried.bond_high_water, reference.bond_high_water);
    for (site, (x, y)) in retried.sites.iter().zip(&reference.sites).enumerate() {
        assert_eq!(
            (x.bond_left, x.bond_right),
            (y.bond_left, y.bond_right),
            "site {site} shape"
        );
        assert!(x.data == y.data, "site {site} data differs");
    }
}

// End to end, which is what a caller sees: the error the whole run carries
// against the untruncated chain, and how close the reported total lands to it.
// The ungauged path read an infidelity of 3.566e-2 here against a booked
// 5.463e-2, so the state is 258 times further out than this one and the figure
// describing it misses by 53%.
#[test]
fn a_capped_run_lands_where_it_says_it_does() {
    let circuit = crate::circuits::brickwork_circuit(14, 24, 0xDEAD_BEEF);
    let n = circuit.num_qubits;

    let mut exact = MpsBackend::new(42, 1 << 20);
    exact.init(n, 0).unwrap();
    exact.apply_instructions(&circuit.instructions).unwrap();
    assert!(
        exact.truncation_discarded() < 1e-20,
        "the reference truncated"
    );

    let mut capped = MpsBackend::new(42, 64);
    capped.init(n, 0).unwrap();
    capped.apply_instructions(&circuit.instructions).unwrap();

    let overlap = exact.inner_product(&capped).unwrap().norm_sqr();
    let infidelity = 1.0
        - overlap
            / (exact.pauli_expectation(&[]).unwrap().re
                * capped.pauli_expectation(&[]).unwrap().re);
    assert!(
        infidelity < 1e-3,
        "the capped run sits {infidelity:.6e} from the untruncated one"
    );

    // The total sums one figure per cut, so it answers for the accumulation
    // and is not owed exactness here, only the right size.
    let booked = capped.truncation_discarded();
    assert!(
        (infidelity - booked).abs() < 0.1 * booked,
        "booked {booked:.6e} against a realized {infidelity:.6e}"
    );
}

// The construction default cuts at 1e-12 of the largest value, and what such
// a cut books is what it loses only against an orthonormal environment. At
// 12 qubits an ungauged cut of that size still lands at rounding, which is
// what made a threshold below which the gauge could be skipped look right;
// at 18 qubits the ungauged bond-512 environment turns the same cut into an
// infidelity of 4.1e-8 booked as 6.9e-26. The floor is the rounding of two
// f64 runs of a thousand gates, which the booked figure cannot answer for.
#[test]
fn a_default_epsilon_cut_books_what_it_loses_at_width() {
    // The 18-qubit arm runs every cut through the in-crate sweep without
    // `parallel` and takes minutes there, so that arm is measured with faer.
    let widths: &[usize] = if cfg!(feature = "parallel") {
        &[12, 16, 18]
    } else {
        &[12, 16]
    };
    for &n in widths {
        let circuit = crate::circuits::brickwork_circuit(n, 24, 0xDEAD_BEEF);

        let mut sv = crate::backend::statevector::StatevectorBackend::new(42);
        sv.init(n, 0).unwrap();
        sv.apply_instructions(&circuit.instructions).unwrap();
        let reference = sv.export_statevector().unwrap();

        let b = mps_after(&circuit, 1 << 20);
        let v = b.export_statevector().unwrap();
        let inner: Complex64 = reference.iter().zip(&v).map(|(r, x)| r.conj() * x).sum();
        let infidelity = 1.0 - inner.norm_sqr();
        let booked = b.truncation_discarded();
        assert!(
            infidelity <= 10.0 * booked + 1e-13,
            "{n} qubits: realized {infidelity:.3e} against a booked {booked:.3e}"
        );
    }
}

// The middle bond binds where the pair bonds do not: a chain carrying a bond
// wider than the rank feeding it cannot lose weight the wider bond suggests.
#[test]
fn the_middle_bond_caps_the_rank_a_two_site_cut_carries() {
    assert_eq!(cut_rank(20, 2, 20), 8);
    assert_eq!(cut_rank(20, 64, 20), 40);
    assert_eq!(cut_rank(1, 64, 64), 2);
    assert_eq!(cut_rank(64, 16, 8), 16);
}

// Eight sites at a cap nothing reaches, so the walk is on every pair once a
// center is recorded and no cut discards more than rounding, which leaves
// two gate orders agreeing to rounding rather than to the truncation error.
fn chain_with_center_at_the_right_end() -> MpsBackend {
    let n = 8;
    let mut b = MpsBackend::new(42, 4096);
    b.init(n, 1).unwrap();
    b.apply_instructions(&crate::circuits::brickwork_circuit(n, 6, 42).instructions)
        .unwrap();
    b.establish_center(n - 1);
    assert!(b.truncation_discarded() < 1e-30);
    b
}

// Brick layers with fixed angles: rotations on every qubit, then an
// entangling gate on each pair of the parity the layer index sets, written
// left to right or, on `snaked` layers, right to left.
fn brick_layers(
    n: usize,
    depth: usize,
    entangler: impl Fn(usize) -> Gate,
    snaked: impl Fn(usize) -> bool,
) -> Circuit {
    let mut c = Circuit::new(n, 1);
    for layer in 0..depth {
        for q in 0..n {
            let angle = 0.1 + 0.37 * (layer * n + q) as f64;
            c.add_gate(Gate::Ry(angle), &[q]);
            c.add_gate(Gate::Rz(angle * 0.5), &[q]);
        }
        let mut pairs: Vec<usize> = (layer % 2..n - 1).step_by(2).collect();
        if snaked(layer) {
            pairs.reverse();
        }
        for q in pairs {
            c.add_gate(entangler(q), &[q, q + 1]);
        }
    }
    c
}

fn applied_one_at_a_time(mut b: MpsBackend, circuit: &Circuit) -> MpsBackend {
    for instruction in &circuit.instructions {
        b.apply(instruction).unwrap();
    }
    b
}

fn applied_as_a_batch(mut b: MpsBackend, circuit: &Circuit) -> MpsBackend {
    b.apply_instructions(&circuit.instructions).unwrap();
    b
}

fn assert_chains_identical(a: &MpsBackend, b: &MpsBackend, label: &str) {
    assert_eq!(a.center, b.center, "{label}: center");
    assert_eq!(a.center_steps, b.center_steps, "{label}: center steps");
    for (site, (x, y)) in a.sites.iter().zip(&b.sites).enumerate() {
        assert_eq!(
            (x.bond_left, x.bond_right),
            (y.bond_left, y.bond_right),
            "{label}: site {site} shape"
        );
        assert!(x.data == y.data, "{label}: site {site} data differs");
    }
}

// The snake: with the center at the right end, the even layers here start
// from their last pair and the odd ones from their first, so each layer costs
// its interior steps and nothing to reach it. The batch must produce exactly
// the run that the snaked circuit produces gate by gate, and the state the
// written order produces up to rounding.
#[test]
fn a_brick_layer_enters_from_the_end_the_center_is_at() {
    let warm = chain_with_center_at_the_right_end();
    let n = warm.num_qubits;
    let written = brick_layers(n, 4, |_| Gate::Cz, |_| false);
    let snaked = brick_layers(n, 4, |_| Gate::Cz, |layer| layer % 2 == 0);

    let reordered = applied_as_a_batch(warm.clone(), &written);
    let reference = applied_one_at_a_time(warm.clone(), &snaked);
    let plain = applied_one_at_a_time(warm.clone(), &written);

    // Four layers of three interior steps, plus one on the third: it starts
    // with the center on the left site of its last pair, so the update parks
    // the weight on the right and the walk steps back across it. Written
    // order pays the width of the chain back to the first pair on every
    // layer.
    assert_eq!(reference.center_steps - warm.center_steps, 13);
    assert_eq!(plain.center_steps - warm.center_steps, 35);
    assert_chains_identical(&reordered, &reference, "batch against snaked");

    let expected = plain.export_statevector().unwrap();
    let actual = reordered.export_statevector().unwrap();
    for (i, (e, a)) in expected.iter().zip(&actual).enumerate() {
        assert!(
            (e - a).norm() < 1e-13,
            "amplitude {i} reads {a} against {e}"
        );
    }
}

// Anything that is not such a gate ends a run where it stands, so a divider
// inside a layer that the walk would otherwise enter from the far end leaves
// the layer applied as written on both sides of it.
#[test]
fn a_run_does_not_cross_a_barrier() {
    use crate::circuit::{ClassicalCondition, SmallVec};

    let warm = chain_with_center_at_the_right_end();
    let n = warm.num_qubits;
    let layer = |divider: Option<Instruction>| {
        let mut c = Circuit::new(n, 1);
        c.add_gate(Gate::Cz, &[0, 1]);
        if let Some(divider) = divider {
            c.instructions.push(divider);
        }
        for q in (2..n - 1).step_by(2) {
            c.add_gate(Gate::Cz, &[q, q + 1]);
        }
        c
    };

    let whole = layer(None);
    assert_eq!(
        applied_as_a_batch(warm.clone(), &whole).center_steps - warm.center_steps,
        3,
        "the undivided layer is the fixture the reorder fires on"
    );
    assert_eq!(
        applied_one_at_a_time(warm.clone(), &whole).center_steps - warm.center_steps,
        10
    );

    let dividers: Vec<(&str, Instruction)> = vec![
        (
            "barrier",
            Instruction::Barrier {
                qubits: SmallVec::from_slice(&[0, 1]),
            },
        ),
        (
            "measure",
            Instruction::Measure {
                qubit: 0,
                classical_bit: 0,
            },
        ),
        ("reset", Instruction::Reset { qubit: 0 }),
        (
            "conditional",
            Instruction::Conditional {
                condition: ClassicalCondition::BitIsOne(0),
                gate: Gate::X,
                targets: SmallVec::from_slice(&[0]),
            },
        ),
        (
            "region",
            crate::circuit::guarded(
                ClassicalCondition::BitIsOne(0),
                vec![
                    Instruction::Gate {
                        gate: Gate::X,
                        targets: SmallVec::from_slice(&[0]),
                    },
                    Instruction::Reset { qubit: 0 },
                ],
            )
            .unwrap(),
        ),
        (
            "rotation",
            Instruction::Gate {
                gate: Gate::Ry(0.3),
                targets: SmallVec::from_slice(&[n - 1]),
            },
        ),
        (
            "routed pair",
            Instruction::Gate {
                gate: Gate::Cz,
                targets: SmallVec::from_slice(&[0, n - 1]),
            },
        ),
    ];
    for (label, divider) in dividers {
        let divided = layer(Some(divider));
        let batch = applied_as_a_batch(warm.clone(), &divided);
        let one_at_a_time = applied_one_at_a_time(warm.clone(), &divided);
        assert_chains_identical(&batch, &one_at_a_time, label);
        assert!(
            batch.center_steps - warm.center_steps >= 6,
            "{label}: the run crossed the divider"
        );
    }
}

// A sequence that is not a run of disjoint adjacent pairs with increasing
// left sites is applied as written: overlapping pairs, pairs written right to
// left, and pairs that need routing.
#[test]
fn a_sequence_that_is_not_a_brick_layer_is_applied_as_written() {
    let warm = chain_with_center_at_the_right_end();
    let n = warm.num_qubits;

    let mut ladder = Circuit::new(n, 1);
    for q in 0..n - 1 {
        ladder.add_gate(Gate::Cx, &[q, q + 1]);
    }
    let mut leftward = Circuit::new(n, 1);
    for q in (0..n - 1).rev().step_by(2) {
        leftward.add_gate(Gate::Cz, &[q, q + 1]);
    }
    let mut hop_first = Circuit::new(n, 1);
    hop_first.add_gate(Gate::Cz, &[0, 5]);
    for q in (2..n - 1).step_by(2) {
        hop_first.add_gate(Gate::Cz, &[q, q + 1]);
    }
    let matched = crate::circuits::matched_brickwork_circuit(n, 4, 42);

    for (label, circuit) in [
        ("ladder", &ladder),
        ("leftward", &leftward),
        ("hop first", &hop_first),
        ("matched", &matched),
    ] {
        let batch = applied_as_a_batch(warm.clone(), circuit);
        let one_at_a_time = applied_one_at_a_time(warm.clone(), circuit);
        assert_chains_identical(&batch, &one_at_a_time, label);
    }
}

// The fused forms carry the same layers as lists inside one gate, so they
// take the same walk and land on the same bits as the written gates.
#[test]
fn fused_pair_lists_take_the_same_walk() {
    use crate::circuit::SmallVec;
    use crate::gates::{BatchRzzData, Multi2qData};

    let warm = chain_with_center_at_the_right_end();
    let n = warm.num_qubits;
    let angle = |q: usize| 0.2 + 0.11 * q as f64;
    let written = brick_layers(n, 4, |q| Gate::Rzz(angle(q)), |_| false);

    let mut multi = Circuit::new(n, 1);
    let mut batched = Circuit::new(n, 1);
    let mut gates = Vec::new();
    let mut edges = Vec::new();
    let mut qubits: SmallVec<[usize; 4]> = SmallVec::new();
    let flush = |gates: &mut Vec<_>, edges: &mut Vec<_>, qubits: &mut SmallVec<[usize; 4]>| {
        let mut out = Vec::new();
        if !gates.is_empty() {
            let data = Multi2qData {
                gates: std::mem::take(gates),
            };
            out.push(Instruction::Gate {
                gate: Gate::Multi2q(Box::new(data)),
                targets: qubits.clone(),
            });
            let data = BatchRzzData {
                edges: std::mem::take(edges),
            };
            out.push(Instruction::Gate {
                gate: Gate::BatchRzz(Box::new(data)),
                targets: std::mem::take(qubits),
            });
        }
        out
    };
    for instruction in &written.instructions {
        match instruction {
            Instruction::Gate {
                gate: Gate::Rzz(theta),
                targets,
            } => {
                gates.push((targets[0], targets[1], Gate::Rzz(*theta).matrix_4x4()));
                edges.push((targets[0], targets[1], *theta));
                qubits.extend_from_slice(targets);
            }
            other => {
                if let [m, b] = flush(&mut gates, &mut edges, &mut qubits).as_slice() {
                    multi.instructions.push(m.clone());
                    batched.instructions.push(b.clone());
                }
                multi.instructions.push(other.clone());
                batched.instructions.push(other.clone());
            }
        }
    }
    if let [m, b] = flush(&mut gates, &mut edges, &mut qubits).as_slice() {
        multi.instructions.push(m.clone());
        batched.instructions.push(b.clone());
    }

    let reordered = applied_as_a_batch(warm.clone(), &written);
    assert_eq!(reordered.center_steps - warm.center_steps, 13);
    let multi = applied_as_a_batch(warm.clone(), &multi);
    assert_chains_identical(&multi, &reordered, "multi2q");
    let batched = applied_as_a_batch(warm.clone(), &batched);
    assert_chains_identical(&batched, &reordered, "batch rzz");
}

// An overlapping pair list inside a fused payload is applied as written as
// well: the scan inside the arm stops at the second pair, so the list lands
// on the same bits as the gates applied one at a time.
#[test]
fn an_overlapping_pair_list_in_a_fused_payload_is_applied_as_written() {
    use crate::circuit::SmallVec;
    use crate::gates::{BatchRzzData, Multi2qData};

    let warm = chain_with_center_at_the_right_end();
    let n = warm.num_qubits;
    let qubits: SmallVec<[usize; 4]> = (0..n).collect();

    let mut ladder = Circuit::new(n, 1);
    let mut gates = Vec::new();
    for q in 0..n - 1 {
        ladder.add_gate(Gate::Cx, &[q, q + 1]);
        gates.push((q, q + 1, Gate::Cx.matrix_4x4()));
    }
    let mut multi = warm.clone();
    multi
        .apply(&Instruction::Gate {
            gate: Gate::Multi2q(Box::new(Multi2qData { gates })),
            targets: qubits.clone(),
        })
        .unwrap();
    assert_chains_identical(
        &multi,
        &applied_one_at_a_time(warm.clone(), &ladder),
        "multi2q",
    );

    let mut rzz_ladder = Circuit::new(n, 1);
    let mut edges = Vec::new();
    for q in 0..n - 1 {
        let theta = 0.3 + 0.2 * q as f64;
        rzz_ladder.add_gate(Gate::Rzz(theta), &[q, q + 1]);
        edges.push((q, q + 1, theta));
    }
    let mut batched = warm.clone();
    batched
        .apply(&Instruction::Gate {
            gate: Gate::BatchRzz(Box::new(BatchRzzData { edges })),
            targets: qubits,
        })
        .unwrap();
    assert_chains_identical(
        &batched,
        &applied_one_at_a_time(warm.clone(), &rzz_ladder),
        "batch rzz",
    );
}

// The snake changes which cuts truncate against which environment, so the
// realized error of a capped run must land where the written order lands it,
// not merely where the booked total says.
#[test]
fn the_snake_loses_no_more_than_the_written_order() {
    let circuit = crate::circuits::brickwork_circuit(18, 24, 0xDEAD_BEEF);
    let n = circuit.num_qubits;

    let mut exact = MpsBackend::new(42, 1 << 20);
    exact.init(n, 0).unwrap();
    exact.apply_instructions(&circuit.instructions).unwrap();
    assert!(
        exact.truncation_discarded() < 1e-20,
        "the reference truncated"
    );
    let exact_norm = exact.pauli_expectation(&[]).unwrap().re;

    let infidelity = |capped: &MpsBackend| {
        let overlap = exact.inner_product(capped).unwrap().norm_sqr();
        1.0 - overlap / (exact_norm * capped.pauli_expectation(&[]).unwrap().re)
    };

    let mut snake = MpsBackend::new(42, 64);
    snake.init(n, 0).unwrap();
    snake.apply_instructions(&circuit.instructions).unwrap();
    let mut written = MpsBackend::new(42, 64);
    written.init(n, 0).unwrap();
    for instruction in &circuit.instructions {
        written.apply(instruction).unwrap();
    }
    assert!(
        snake.center_steps < written.center_steps,
        "the snake never fired"
    );

    let snake_error = infidelity(&snake);
    let written_error = infidelity(&written);
    assert!(
        snake_error <= 1.05 * written_error,
        "the snake sits {snake_error:.6e} from the reference against {written_error:.6e}"
    );
}

// Fusion hands a brick layer over in pieces, a `Multi2q` with the leftover
// pairs as `Fused2q` gates or a second list, so a run has to be counted in
// gate entries across the instructions rather than in instructions.
#[test]
fn a_brick_layer_split_across_fused_instructions_still_enters_from_the_near_end() {
    use crate::circuit::SmallVec;
    use crate::gates::Multi2qData;

    let warm = chain_with_center_at_the_right_end();
    let n = warm.num_qubits;
    let written = brick_layers(n, 4, |_| Gate::Cz, |_| false);

    let mut split = Circuit::new(n, 1);
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    let mut layer = 0;
    let list = |pairs: &[(usize, usize)]| Instruction::Gate {
        gate: Gate::Multi2q(Box::new(Multi2qData {
            gates: pairs
                .iter()
                .map(|&(q0, q1)| (q0, q1, Gate::Cz.matrix_4x4()))
                .collect(),
        })),
        targets: pairs.iter().flat_map(|&(q0, q1)| [q0, q1]).collect(),
    };
    let fused = |(q0, q1): (usize, usize)| Instruction::Gate {
        gate: Gate::Fused2q(Box::new(Gate::Cz.matrix_4x4())),
        targets: SmallVec::from_slice(&[q0, q1]),
    };
    let flush = |pairs: &mut Vec<(usize, usize)>, layer: &mut usize, out: &mut Circuit| {
        if pairs.is_empty() {
            return;
        }
        let m = pairs.len();
        if layer.is_multiple_of(2) {
            out.instructions.push(list(&pairs[..m - 2]));
            out.instructions.push(fused(pairs[m - 2]));
            out.instructions.push(fused(pairs[m - 1]));
        } else {
            out.instructions.push(list(&pairs[..m - 1]));
            out.instructions.push(list(&pairs[m - 1..]));
        }
        pairs.clear();
        *layer += 1;
    };
    for instruction in &written.instructions {
        match instruction {
            Instruction::Gate {
                gate: Gate::Cz,
                targets,
            } => pairs.push((targets[0], targets[1])),
            other => {
                flush(&mut pairs, &mut layer, &mut split);
                split.instructions.push(other.clone());
            }
        }
    }
    flush(&mut pairs, &mut layer, &mut split);
    assert_eq!(layer, 4);

    let reordered = applied_as_a_batch(warm.clone(), &written);
    assert_eq!(reordered.center_steps - warm.center_steps, 13);
    let from_pieces = applied_as_a_batch(warm.clone(), &split);
    assert_chains_identical(&from_pieces, &reordered, "split layers");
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

// A 24-layer brickwork carried on by ten Hadamard and CX ladders: the bonds
// saturate the width, so every cut runs in gauge and the run books a total the
// statevector can be held against.
fn brickwork_then_ladders(n: usize) -> Circuit {
    let mut circuit = crate::circuits::brickwork_circuit(n, 24, 0xDEAD_BEEF);
    for _ in 0..10 {
        for q in 0..n {
            circuit.add_gate(Gate::H, &[q]);
        }
        for q in 0..n - 1 {
            circuit.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    circuit
}

// A dropped column leaves a residual no larger than the relative tolerance
// times its own norm, so a whole factorization sheds at most that squared,
// about 1e-28 of relative weight, whatever it is handed. The rank cap is the
// smaller of rows and columns and so is never below the rank of the matrix,
// which means that once the loop has kept that many orthonormal columns they
// span the whole column space and every column after them orthogonalizes down
// to the same rounding. Both arms below are chains a projection left rank
// deficient, the second one narrow enough that the factorization is handed
// four columns against two rows.
#[test]
fn the_walk_drops_a_column_only_where_it_carries_rounding() {
    let mut b = mps_after(&crate::circuits::brickwork_circuit(8, 6, 42), 4096);
    b.establish_center(0);
    let mark = b.qr_discarded;
    b.project_z_outcome(3, false).unwrap();
    let before = interior_bonds(&b);
    b.establish_center(0);
    b.move_center(7);
    b.move_center(0);

    let after = interior_bonds(&b);
    assert!(
        after.iter().zip(&before).any(|(a, b)| a < b),
        "the walk dropped no column: bonds {before:?} against {after:?}"
    );
    let dropped = b.qr_discarded - mark;
    assert!(
        dropped < 1e-28,
        "the walk discarded {dropped:.3e} of relative weight, past its own rounding"
    );

    // Successive projections leave a site whose stored right bond is more than
    // twice its left, which is the case the rank cap decides rather than the
    // tolerance. This host reads 1.7e-96 out of the walk that crosses it.
    let mut b = mps_after(&crate::circuits::brickwork_circuit(8, 6, 42), 4096);
    b.project_z_outcome(0, false).unwrap();
    b.project_z_outcome(1, false).unwrap();
    let (site, t) = b
        .sites
        .iter()
        .enumerate()
        .find(|(_, t)| t.bond_right > 2 * t.bond_left)
        .expect("no site hands the factorization more columns than rows");
    let shape = (t.bond_left, t.bond_right);
    let mark = b.qr_discarded;
    b.move_center(7);

    assert!(
        b.sites[site].bond_right < shape.1,
        "site {site} kept its bond of {} against {} rows",
        shape.1,
        2 * shape.0
    );
    let dropped = b.qr_discarded - mark;
    assert!(
        dropped < 1e-28,
        "the rank cap discarded {dropped:.3e} of relative weight"
    );
}

// What the reported total answers for is the squared 2-norm error. Uncapped,
// the run below lands 6.07e-13 from the statevector, whose square 3.68e-25 is
// what the booked 3.57e-25 covers; under a cap of 80 the pair reads 5.42e-2
// against 6.39e-2. Comparing the booked figure against the distance itself
// reads twelve orders too small.
#[test]
fn a_gauged_run_lands_where_its_booked_weight_says() {
    let n = 14;
    let circuit = brickwork_then_ladders(n);

    let mut sv = crate::backend::statevector::StatevectorBackend::new(42);
    sv.init(n, 0).unwrap();
    sv.apply_instructions(&circuit.instructions).unwrap();
    let reference = sv.export_statevector().unwrap();

    for cap in [80usize, 1 << 20] {
        let b = mps_after(&circuit, cap);
        assert!(b.center.is_some(), "cap {cap} never drove the policy");
        assert_eq!(b.qr_discarded, 0.0, "cap {cap}: the walk dropped a column");

        let booked = b.truncation_discarded();
        assert!(booked > 0.0, "cap {cap} never truncated");
        let v = b.export_statevector().unwrap();
        let realized: f64 = reference
            .iter()
            .zip(&v)
            .map(|(r, x)| (r - x).norm_sqr())
            .sum();
        assert!(
            realized < 1.5 * booked && booked < 1.5 * realized,
            "cap {cap} booked {booked:.3e} against a realized {realized:.3e}"
        );
    }
}

// The row `mps/brickwork_d24/b256/12` prices the two-site update at bond with
// neither the cap nor the walk, so the fixture has to peak under the rank at
// which a threshold cut takes the center as well as under its cap. Held
// against the constant itself: lowering it to the fixture's peak would put the
// walk back on every cut of the row.
#[test]
fn the_ungauged_bench_row_stays_off_the_walk() {
    let b = mps_after(
        &crate::circuits::brickwork_circuit(12, 24, 0xDEAD_BEEF),
        256,
    );
    let peak = b.current_max_bond_dim();
    assert!(
        (2..GAUGE_RANK).contains(&peak),
        "peak bond {peak} leaves the row off the ungauged path"
    );
    assert_eq!(b.center, None, "the row recorded a center");
    assert_eq!(b.center_steps, 0, "the row walked");
    assert!(
        b.truncation_discarded() < 1e-20,
        "the row truncates, so it prices the cap"
    );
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

// Ten-qubit brickwork at depth 6 widens the middle cut to bond 8, so a cap of
// 64 holds it whole and a cap of 4 cuts real weight.
#[test]
fn a_run_that_never_cuts_weight_reports_exact_at_any_cap() {
    let circuit = crate::circuits::brickwork_circuit(10, 6, 42);
    let mut b = MpsBackend::new(42, 64);
    sim::run_on(&mut b, &circuit).unwrap();
    let bond = b.bond_report().unwrap();
    assert!(bond.peak > 1 && !bond.saturated(), "{bond:?}");
    assert_eq!(b.exactness(), crate::sim::Exactness::Exact);
}

#[test]
fn a_run_that_cuts_at_the_cap_reports_approximate() {
    let circuit = crate::circuits::brickwork_circuit(10, 6, 42);
    let mut b = MpsBackend::new(42, 4);
    sim::run_on(&mut b, &circuit).unwrap();
    assert!(b.bond_report().unwrap().saturated());
    match b.exactness() {
        crate::sim::Exactness::Approximate {
            fidelity_lower_bound: Some(bound),
        } => assert!(bound < 1.0, "{bound}"),
        other => panic!("expected a reported bound, got {other:?}"),
    }
}

#[test]
fn exactness_holds_up_to_the_discard_bound() {
    let mut b = MpsBackend::new(42, 4);
    b.init(2, 0).unwrap();
    b.truncation_discarded = EXACT_DISCARD_BOUND;
    assert_eq!(b.exactness(), crate::sim::Exactness::Exact);
    b.truncation_discarded = EXACT_DISCARD_BOUND.next_up();
    assert!(matches!(
        b.exactness(),
        crate::sim::Exactness::Approximate {
            fidelity_lower_bound: Some(_)
        }
    ));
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
fn shift_center_rank_drop_and_faer_crossover_preserve_lengths_and_state() {
    // 1) Rank drop after growing scratch_absorb: ensure swap sets exact site.data.len().
    let circuit = crate::circuits::brickwork_circuit(8, 6, 42);
    let mut b = mps_after(&circuit, 64);
    b.establish_center(0);
    b.move_center(7);
    let peak_cap = b.scratch_absorb.capacity();
    assert!(peak_cap > 0);
    // Disentangle a site by projecting onto |0>, dropping rank on subsequent sweeps.
    for q in [2usize, 5] {
        b.project_z_outcome(q, false).unwrap();
    }
    let expected = b.export_statevector().unwrap();
    b.move_center(0);
    b.assert_gauge(0);
    b.move_center(7);
    b.assert_gauge(7);
    for (idx, site) in b.sites.iter().enumerate() {
        assert_eq!(
            site.data.len(),
            site.bond_left * 2 * site.bond_right,
            "site {idx} data len mismatch after rank drop"
        );
    }
    let actual = b.export_statevector().unwrap();
    for (i, (a, e)) in actual.iter().zip(&expected).enumerate() {
        assert!((a - e).norm() < 1e-12, "amp {i}: {a} vs {e}");
    }

    // 2) Synthetic chain crossing MIN_FAER_GEMM_WORK (chi=64, bond=64, 2*br=64 -> 262_144).
    let mut rng = ChaCha8Rng::seed_from_u64(17);
    let mut rand_data = |len: usize| -> Vec<Complex64> {
        (0..len)
            .map(|_| Complex64::new(rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5))
            .collect()
    };
    let mut big = MpsBackend::new(42, 128);
    big.init(4, 0).unwrap();
    let dims = [(1usize, 32usize), (32, 64), (64, 32), (32, 1)];
    for (site, &(bl, br)) in dims.iter().enumerate() {
        big.sites[site] = SiteTensor {
            bond_left: bl,
            bond_right: br,
            data: rand_data(bl * 2 * br),
        };
    }
    let before = big.export_statevector().unwrap();
    big.center = Some(1);
    big.shift_center_right(1);
    assert_eq!(
        big.sites[1].data.len(),
        big.sites[1].bond_left * 2 * big.sites[1].bond_right
    );
    assert_eq!(
        big.sites[2].data.len(),
        big.sites[2].bond_left * 2 * big.sites[2].bond_right
    );
    let after_right = big.export_statevector().unwrap();
    for (i, (a, e)) in after_right.iter().zip(&before).enumerate() {
        assert!((a - e).norm() < 1e-11, "right shift amp {i}: {a} vs {e}");
    }
    big.shift_center_left(2);
    assert_eq!(
        big.sites[1].data.len(),
        big.sites[1].bond_left * 2 * big.sites[1].bond_right
    );
    assert_eq!(
        big.sites[2].data.len(),
        big.sites[2].bond_left * 2 * big.sites[2].bond_right
    );
    let after_left = big.export_statevector().unwrap();
    for (i, (a, e)) in after_left.iter().zip(&before).enumerate() {
        assert!((a - e).norm() < 1e-11, "left shift amp {i}: {a} vs {e}");
    }
}

#[test]
fn mps_clone_leaves_all_scratch_and_svd_workspaces_empty() {
    let circuit = crate::circuits::brickwork_circuit(8, 8, 42);
    let mut b = mps_after(&circuit, 64);
    b.establish_center(0);
    b.move_center(7);
    let _ = b.schmidt_values(&[0, 1, 2]).unwrap();
    assert!(b.scratch_theta.capacity() > 0);
    assert!(b.scratch_mat.capacity() > 0);
    assert!(b.scratch_absorb.capacity() > 0);
    assert!(b.qr.q.capacity() > 0);
    assert!(b.qr.r.capacity() > 0);
    assert!(b.svd.result.u.capacity() > 0);
    assert!(b.svd.result.s.capacity() > 0);
    assert!(b.svd.result.vt.capacity() > 0);

    let cloned = b.clone();
    assert_eq!(cloned.scratch_theta.capacity(), 0);
    assert_eq!(cloned.scratch_mat.capacity(), 0);
    assert_eq!(cloned.scratch_absorb.capacity(), 0);
    assert_eq!(cloned.qr.q.capacity(), 0);
    assert_eq!(cloned.qr.r.capacity(), 0);
    assert_eq!(cloned.svd.result.u.capacity(), 0);
    assert_eq!(cloned.svd.result.s.capacity(), 0);
    assert_eq!(cloned.svd.result.vt.capacity(), 0);
}

#[test]
fn cut_adjacent_pair_fused_matches_dense_across_shapes_and_non_unitary_gates() {
    let mut rng = ChaCha8Rng::seed_from_u64(99);
    let mut non_unitary = [[ZERO; 4]; 4];
    for row in &mut non_unitary {
        for cell in row {
            *cell = Complex64::new(rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5);
        }
    }
    let mut rand_data = |len: usize| -> Vec<Complex64> {
        (0..len)
            .map(|_| Complex64::new(rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5))
            .collect()
    };

    for &(bl, bond_mid, br) in &[(1, 1, 1), (1, 4, 16), (16, 4, 1), (32, 8, 32), (32, 64, 32)] {
        for &left_is_first in &[true, false] {
            let mut b = MpsBackend::new(42, 1024);
            b.svd_epsilon = 0.0;
            b.init(4, 0).unwrap();
            b.sites[0] = SiteTensor {
                bond_left: 1,
                bond_right: bl,
                data: rand_data(2 * bl),
            };
            b.sites[1] = SiteTensor {
                bond_left: bl,
                bond_right: bond_mid,
                data: rand_data(bl * 2 * bond_mid),
            };
            b.sites[2] = SiteTensor {
                bond_left: bond_mid,
                bond_right: br,
                data: rand_data(bond_mid * 2 * br),
            };
            b.sites[3] = SiteTensor {
                bond_left: br,
                bond_right: 1,
                data: rand_data(br * 2),
            };
            let before = b.export_statevector().unwrap();

            // Apply the 2q gate to qubits (1, 2) or (2, 1) directly on `before` as reference.
            let mut expected = vec![ZERO; 16];
            let g = if left_is_first {
                non_unitary
            } else {
                swap_gate_qubits(&non_unitary)
            };
            for (basis_out, slot) in expected.iter_mut().enumerate() {
                let q1p = (basis_out >> 1) & 1;
                let q2p = (basis_out >> 2) & 1;
                let mut acc = ZERO;
                for q1 in 0..2usize {
                    for q2 in 0..2usize {
                        let basis_in = (basis_out & !0b0110) | (q1 << 1) | (q2 << 2);
                        acc += g[q1p * 2 + q2p][q1 * 2 + q2] * before[basis_in];
                    }
                }
                *slot = acc;
            }

            let ok = b.cut_adjacent_pair(&non_unitary, 1, left_is_first).unwrap();
            assert!(ok);
            let exp_norm = l2_norm(&expected);
            for z in &mut expected {
                *z /= exp_norm;
            }
            let actual = b.export_statevector().unwrap();
            for (i, (a, e)) in actual.iter().zip(&expected).enumerate() {
                assert!(
                    (a - e).norm() < 1e-11,
                    "shape ({bl},{bond_mid},{br}) left_first={left_is_first} amp {i}: {a} vs {e}"
                );
            }
        }
    }
}

#[test]
fn contract_n_sites_gemm_matches_reference_across_faer_threshold() {
    let mut rng = ChaCha8Rng::seed_from_u64(123);
    let mut rand_data = |len: usize| -> Vec<Complex64> {
        (0..len)
            .map(|_| Complex64::new(rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5))
            .collect()
    };

    // At k=2 (3 sites): bl=16, cur_dim=4 -> bl*cur_dim=64, bond_mid=64, 2*next_right=128 (524_288 >= MIN_FAER_GEMM_WORK).
    let mut b = MpsBackend::new(42, 256);
    b.init(5, 0).unwrap();
    let dims = [(1usize, 16usize), (16, 48), (48, 64), (64, 64), (64, 1)];
    for (site, &(bl, br)) in dims.iter().enumerate() {
        b.sites[site] = SiteTensor {
            bond_left: bl,
            bond_right: br,
            data: rand_data(bl * 2 * br),
        };
    }

    let (theta, bl, br) = b.contract_n_sites(1, 3);
    assert_eq!(bl, 16);
    assert_eq!(br, 64);
    assert_eq!(theta.len(), bl * 8 * br);

    // Direct scalar reference contraction of sites 1, 2, 3.
    let s1 = &b.sites[1];
    let s2 = &b.sites[2];
    let s3 = &b.sites[3];
    for alpha in 0..bl {
        for i in 0..2 {
            for j in 0..2 {
                for k in 0..2 {
                    for beta in 0..br {
                        let mut ref_val = ZERO;
                        for g1 in 0..s1.bond_right {
                            let a1 = s1.data[s1.idx(alpha, i, g1)];
                            for g2 in 0..s2.bond_right {
                                ref_val +=
                                    a1 * s2.data[s2.idx(g1, j, g2)] * s3.data[s3.idx(g2, k, beta)];
                            }
                        }
                        let s = (i * 2 + j) * 2 + k;
                        let got = theta[alpha * (8 * br) + s * br + beta];
                        assert!(
                            (got - ref_val).norm() < 1e-11,
                            "theta[{alpha},{s},{beta}]: {got} vs {ref_val}"
                        );
                    }
                }
            }
        }
    }
}

#[cfg(feature = "parallel")]
#[test]
fn thin_qr_faer_tall_square_wide_and_rank_deficient_reuse() {
    let mut rng = ChaCha8Rng::seed_from_u64(77);
    let mut rand_col_major = |rows: usize, cols: usize| -> Vec<Complex64> {
        (0..rows * cols)
            .map(|_| Complex64::new(rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5))
            .collect()
    };

    let check_qr = |qr: &ThinQr, a: &[Complex64], rows: usize, cols: usize, label: &str| {
        let k = qr.rank;
        assert_eq!(k, rows.min(cols), "{label}: rank");
        for c1 in 0..k {
            for c2 in 0..k {
                let dot: Complex64 = (0..rows)
                    .map(|r| qr.q[c1 * rows + r].conj() * qr.q[c2 * rows + r])
                    .sum();
                let target = if c1 == c2 { ONE } else { ZERO };
                assert!(
                    (dot - target).norm() < 1e-12,
                    "{label}: Q^H Q[{c1},{c2}] = {dot}"
                );
            }
        }
        let norm = l2_norm(a).max(1.0);
        let mut err = 0.0f64;
        for c in 0..cols {
            for r in 0..rows {
                let recon: Complex64 = (0..k)
                    .map(|p| qr.q[p * rows + r] * qr.r[p * cols + c])
                    .sum();
                err += (recon - a[c * rows + r]).norm_sqr();
            }
        }
        assert!(
            err.sqrt() < 1e-11 * norm,
            "{label}: reconstruction error {}",
            err.sqrt() / norm
        );
    };

    let mut qr = ThinQr::default();

    // Tall (256x128), wide (128x256), square (128x128), all >= QR_FAER_MIN_ELEMS (16384).
    for &(rows, cols, label) in &[(256, 128, "tall"), (128, 256, "wide"), (128, 128, "square")] {
        let a = rand_col_major(rows, cols);
        qr.factorize(&a, rows, cols);
        check_qr(&qr, &a, rows, cols, label);
    }

    // Rank-deficient 128x128 (rank 32).
    let (n, rank) = (128usize, 32usize);
    let left = rand_col_major(n, rank);
    let right = rand_col_major(rank, n);
    let mut rank_def = vec![ZERO; n * n];
    for c in 0..n {
        for r in 0..n {
            rank_def[c * n + r] = (0..rank)
                .map(|p| left[p * n + r] * right[c * rank + p])
                .sum();
        }
    }
    qr.factorize(&rank_def, n, n);
    check_qr(&qr, &rank_def, n, n, "rank_deficient");

    // All-zero 128x128 after shrinking/reusing.
    let zeros = vec![ZERO; n * n];
    qr.factorize(&zeros, n, n);
    check_qr(&qr, &zeros, n, n, "zero");
}

#[test]
fn svd_workspace_reuse_across_shapes_and_paths() {
    let mut rng = ChaCha8Rng::seed_from_u64(55);
    let mut ws = SvdWorkspace::default();

    for &(m, n) in &[(300, 32), (6, 4), (32, 300), (4, 6), (24, 16), (8, 8)] {
        let k = m.min(n);
        let a: Vec<Complex64> = (0..m * n)
            .map(|_| Complex64::new(rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5))
            .collect();
        svd_with_workspace(&mut ws, &a, m, n);
        let r = &ws.result;
        assert_eq!(r.u_rows, m);
        assert_eq!(r.vt_cols, n);
        assert_eq!(r.s.len(), k);
        assert_eq!(r.u.len(), m * k);
        assert_eq!(r.vt.len(), k * n);
        assert!(r.s.windows(2).all(|w| w[0] >= w[1]));

        let norm = l2_norm(&a).max(1.0);
        let mut err = 0.0f64;
        for c in 0..n {
            for row in 0..m {
                let x: Complex64 = (0..k)
                    .map(|p| r.u[p * r.u_rows + row] * r.s[p] * r.vt[p * r.vt_cols + c])
                    .sum();
                err += (x - a[c * m + row]).norm_sqr();
            }
        }
        assert!(
            err.sqrt() < 1e-11 * norm,
            "({m}, {n}) reconstruction error {}",
            err.sqrt() / norm
        );
    }
}

#[test]
fn svd_singular_values_matches_full_svd_across_shapes() {
    let mut rng = ChaCha8Rng::seed_from_u64(88);
    let mut ws = SvdWorkspace::default();

    for &(m, n) in &[(300, 32), (32, 300), (12, 8), (8, 12), (20, 20)] {
        let a: Vec<Complex64> = (0..m * n)
            .map(|_| Complex64::new(rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5))
            .collect();
        let full = svd(&a, m, n);
        let s_only = svd_singular_values_with_workspace(&mut ws, &a, m, n).to_vec();
        let s_convenience = svd_singular_values(&a, m, n);
        assert_eq!(s_only.len(), full.s.len());
        assert_eq!(s_convenience.len(), full.s.len());
        for (i, ((&g1, &g2), &w)) in s_only.iter().zip(&s_convenience).zip(&full.s).enumerate() {
            assert!((g1 - w).abs() < 1e-12, "({m},{n}) ws s[{i}]: {g1} vs {w}");
            assert!((g2 - w).abs() < 1e-12, "({m},{n}) vec s[{i}]: {g2} vs {w}");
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
fn min_fidelity_estimate_aborts_brickwork_before_last_gate() {
    let circuit = crate::circuits::brickwork_circuit(10, 24, 42);
    let len = circuit.instructions.len();
    assert!(len > 10);

    let mut step_unfloored = MpsBackend::new(42, 2);
    step_unfloored.init(circuit.num_qubits, 0).unwrap();
    let mut first_breach = None;
    for (idx, inst) in circuit.instructions.iter().enumerate() {
        step_unfloored.apply(inst).unwrap();
        let est = (1.0 - step_unfloored.truncation_discarded()).max(0.0);
        if est < 0.5 && first_breach.is_none() {
            first_breach = Some((idx, step_unfloored.truncation_discarded()));
        }
    }
    let (breach_idx, breach_discarded) =
        first_breach.expect("bond-2 brickwork should drop below 0.5");
    assert!(
        breach_idx < len - 1,
        "expected breach before last gate: {breach_idx} vs {len}"
    );
    let step_full_discarded = step_unfloored.truncation_discarded();
    assert!(breach_discarded < step_full_discarded);

    let limits = crate::limits::ResolvedLimits::resolve(Some(
        &crate::Limits::new().min_fidelity_estimate(0.5),
    ));
    let mut step_floored = MpsBackend::with_limits(42, 2, &limits);
    step_floored.init(circuit.num_qubits, 0).unwrap();
    let mut failed_at = None;
    for (idx, inst) in circuit.instructions.iter().enumerate() {
        if let Err(err) = step_floored.apply(inst) {
            assert!(
                matches!(
                    &err,
                    crate::PrismError::IncompatibleBackend { backend, reason }
                        if backend == "Mps" && reason.contains("min_fidelity_estimate")
                ),
                "{err:?}"
            );
            failed_at = Some(idx);
            break;
        }
    }
    assert_eq!(failed_at, Some(breach_idx));
    assert_eq!(step_floored.truncation_discarded(), breach_discarded);

    let mut batch_unfloored = MpsBackend::new(42, 2);
    batch_unfloored.init(circuit.num_qubits, 0).unwrap();
    batch_unfloored
        .apply_instructions(&circuit.instructions)
        .unwrap();
    let batch_full_discarded = batch_unfloored.truncation_discarded();

    let mut batch_floored = MpsBackend::with_limits(42, 2, &limits);
    batch_floored.init(circuit.num_qubits, 0).unwrap();
    let err = batch_floored
        .apply_instructions(&circuit.instructions)
        .unwrap_err();
    assert!(
        matches!(
            &err,
            crate::PrismError::IncompatibleBackend { backend, reason }
                if backend == "Mps" && reason.contains("min_fidelity_estimate")
        ),
        "{err:?}"
    );
    assert!(
        batch_floored.truncation_discarded() < batch_full_discarded,
        "batch run should abort mid-circuit: {} vs {}",
        batch_floored.truncation_discarded(),
        batch_full_discarded
    );
}

#[test]
fn min_fidelity_estimate_survives_cut_block_trial_rollback() {
    let n = 6;
    let mut circuit = Circuit::new(n, 0);
    for q in 0..n {
        circuit.add_gate(Gate::H, &[q]);
    }

    let mut gate = vec![ZERO; 64];
    for s in 0..8usize {
        let mut angle = 0.0;
        if s & 6 == 6 {
            angle += 2e-17;
        }
        if s & 3 == 3 {
            angle += 2e-13;
        }
        gate[s * 8 + s] = Complex64::from_polar(1.0, angle);
    }

    let limits = crate::limits::ResolvedLimits::resolve(Some(
        &crate::Limits::new().min_fidelity_estimate(0.999999),
    ));
    let mut retried = MpsBackend::with_limits(42, 64, &limits);
    retried.init(n, 0).unwrap();
    retried.apply_instructions(&circuit.instructions).unwrap();
    assert_eq!(retried.center, None);
    retried.apply_adjacent_n_qubit(&gate, 8, 0).unwrap();
    assert!(retried.center.is_some());

    let mut reference = mps_after(&circuit, 64);
    reference.establish_center(0);
    reference.apply_adjacent_n_qubit(&gate, 8, 0).unwrap();
    assert_eq!(
        retried.truncation_discarded(),
        reference.truncation_discarded()
    );
}

#[test]
fn min_fidelity_estimate_aborts_apply_n_qubit_gate_before_trailing_gates() {
    use crate::gates::McuData;

    let mut circuit = Circuit::new(4, 0);
    for q in 0..4 {
        circuit.add_gate(Gate::H, &[q]);
    }
    circuit.add_gate(Gate::Cx, &[0, 1]);
    circuit.add_gate(Gate::Cx, &[2, 3]);
    circuit.add_gate(
        Gate::Mcu(Box::new(McuData {
            num_controls: 2,
            mat: Gate::H.matrix_2x2(),
        })),
        &[0, 2, 3],
    );
    for _ in 0..4 {
        for q in 0..4 {
            circuit.add_gate(Gate::T, &[q]);
            circuit.add_gate(Gate::H, &[q]);
        }
        circuit.add_gate(Gate::Cx, &[0, 1]);
        circuit.add_gate(Gate::Cx, &[2, 3]);
        circuit.add_gate(Gate::Cx, &[1, 2]);
    }

    let mut unfloored = MpsBackend::new(42, 2);
    unfloored.init(4, 0).unwrap();
    unfloored.apply_instructions(&circuit.instructions).unwrap();
    let full_discarded = unfloored.truncation_discarded();
    assert!((1.0 - full_discarded).max(0.0) < 0.9999);

    let limits = crate::limits::ResolvedLimits::resolve(Some(
        &crate::Limits::new().min_fidelity_estimate(0.9999),
    ));
    let mut floored = MpsBackend::with_limits(42, 2, &limits);
    floored.init(4, 0).unwrap();
    let err = floored
        .apply_instructions(&circuit.instructions)
        .unwrap_err();
    assert!(
        matches!(
            &err,
            crate::PrismError::IncompatibleBackend { backend, .. } if backend == "Mps"
        ),
        "{err:?}"
    );
    assert!(
        floored.truncation_discarded() < full_discarded,
        "expected abort before trailing gates: {} vs {}",
        floored.truncation_discarded(),
        full_discarded
    );
}

#[test]
fn min_fidelity_estimate_one_aborts_tiny_truncation_past_exact_bound() {
    let limits = crate::limits::ResolvedLimits::resolve(Some(
        &crate::Limits::new().min_fidelity_estimate(1.0),
    ));

    for theta in [2e-10, 2e-7] {
        let mut circuit = Circuit::new(2, 0);
        circuit.add_gate(Gate::H, &[0]);
        circuit.add_gate(Gate::H, &[1]);
        circuit.add_gate(Gate::Rzz(theta), &[0, 1]);

        let mut unfloored = MpsBackend::new(42, 1);
        unfloored.init(2, 0).unwrap();
        unfloored.apply_instructions(&circuit.instructions).unwrap();
        assert!(unfloored.truncation_discarded() > EXACT_DISCARD_BOUND);
        assert!(matches!(
            unfloored.exactness(),
            crate::sim::Exactness::Approximate { .. }
        ));

        let mut floored = MpsBackend::with_limits(42, 1, &limits);
        floored.init(2, 0).unwrap();
        let err = floored
            .apply_instructions(&circuit.instructions)
            .unwrap_err();
        assert!(
            matches!(
                &err,
                crate::PrismError::IncompatibleBackend { backend, reason }
                    if backend == "Mps"
                        && reason.contains("discarded ")
                        && reason.contains("min_fidelity_estimate floor 1")
            ),
            "theta={theta}: {err:?}"
        );
    }
}

#[cfg(feature = "parallel")]
#[test]
fn cholesky_qr_right_and_left_match_householder_and_fall_back_on_ill_conditioned() {
    use super::svd::{ThinQr, absorb_lower_left, absorb_upper_right};
    use rand::RngExt;

    let mut rng = ChaCha8Rng::seed_from_u64(0xC01E_5E11);
    let rows = 128;
    let cols = 64;

    // Build well-conditioned (single-pass) and moderately conditioned (two-pass) matrices,
    // plus an ill-conditioned matrix (cond ~ 1e9) that must decline CholeskyQR2.
    let make_graded = |rng: &mut ChaCha8Rng, min_scale: f64| -> Vec<Complex64> {
        let mut a = vec![ZERO; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                let s = min_scale.powf(c as f64 / (cols - 1) as f64);
                a[r * cols + c] = Complex64::new(
                    (rng.random::<f64>() - 0.5) * s,
                    (rng.random::<f64>() - 0.5) * s,
                );
            }
        }
        a
    };

    let mut qr = ThinQr::default();
    let rhs: Vec<Complex64> = (0..cols * 20)
        .map(|_| Complex64::new(rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5))
        .collect();

    for min_scale in [0.9, 1e-4] {
        let a_right = make_graded(&mut rng, min_scale);
        assert!(
            qr.try_cholesky_qr_right(&a_right, rows, cols),
            "min_scale={min_scale} should use CholeskyQR"
        );
        // Check Q^H Q = I to 1e-13.
        let mut max_orth = 0.0f64;
        for c1 in 0..cols {
            for c2 in 0..cols {
                let mut sum = ZERO;
                for r in 0..rows {
                    sum += qr.q[r * cols + c1].conj() * qr.q[r * cols + c2];
                }
                let target = if c1 == c2 { ONE } else { ZERO };
                max_orth = max_orth.max((sum - target).norm());
            }
        }
        assert!(
            max_orth < 1e-13,
            "right orthogonality err {max_orth:.3e} at min_scale={min_scale}"
        );

        // Check Q * (R * rhs) == A * rhs via absorb_upper_right.
        let mut r_rhs = vec![ZERO; cols * 20];
        absorb_upper_right(&mut r_rhs, &qr.r[..cols * cols], &rhs, cols, 20);
        let mut qr_rhs = vec![ZERO; rows * 20];
        crate::backend::gemm::gemm_nn(&mut qr_rhs, &qr.q[..rows * cols], &r_rhs, rows, cols, 20);
        let mut a_rhs = vec![ZERO; rows * 20];
        crate::backend::gemm::gemm_nn(&mut a_rhs, &a_right, &rhs, rows, cols, 20);
        let diff: f64 = qr_rhs
            .iter()
            .zip(&a_rhs)
            .map(|(x, y)| (x - y).norm_sqr())
            .sum::<f64>()
            .sqrt();
        let ref_norm: f64 = a_rhs.iter().map(|y| y.norm_sqr()).sum::<f64>().sqrt();
        assert!(
            diff / ref_norm < 1e-13,
            "right product err {:.3e} at min_scale={min_scale}",
            diff / ref_norm
        );

        // Leftward move: A_left is (cols x rows) row-major = A_right^T.
        let mut a_left = vec![ZERO; cols * rows];
        for r in 0..rows {
            for c in 0..cols {
                a_left[c * rows + r] = a_right[r * cols + c];
            }
        }
        assert!(
            qr.try_cholesky_qr_left(&a_left, cols, rows),
            "left min_scale={min_scale} should use CholeskyQR"
        );
        let mut max_orth_l = 0.0f64;
        for c1 in 0..cols {
            for c2 in 0..cols {
                let mut sum = ZERO;
                for r in 0..rows {
                    sum += qr.q[c1 * rows + r] * qr.q[c2 * rows + r].conj();
                }
                let target = if c1 == c2 { ONE } else { ZERO };
                max_orth_l = max_orth_l.max((sum - target).norm());
            }
        }
        assert!(
            max_orth_l < 1e-13,
            "left orthogonality err {max_orth_l:.3e} at min_scale={min_scale}"
        );

        let lhs: Vec<Complex64> = (0..20 * cols)
            .map(|_| Complex64::new(rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5))
            .collect();
        let mut lhs_l = vec![ZERO; 20 * cols];
        absorb_lower_left(&mut lhs_l, &lhs, &qr.r[..cols * cols], 20, cols);
        let mut lhs_lq = vec![ZERO; 20 * rows];
        crate::backend::gemm::gemm_nn(&mut lhs_lq, &lhs_l, &qr.q[..cols * rows], 20, cols, rows);
        let mut lhs_a = vec![ZERO; 20 * rows];
        crate::backend::gemm::gemm_nn(&mut lhs_a, &lhs, &a_left, 20, cols, rows);
        let diff_l: f64 = lhs_lq
            .iter()
            .zip(&lhs_a)
            .map(|(x, y)| (x - y).norm_sqr())
            .sum::<f64>()
            .sqrt();
        let ref_l: f64 = lhs_a.iter().map(|y| y.norm_sqr()).sum::<f64>().sqrt();
        assert!(
            diff_l / ref_l < 1e-13,
            "left product err {:.3e} at min_scale={min_scale}",
            diff_l / ref_l
        );
    }

    // Ill-conditioned (cond ~ 1e9) and rank-deficient matrices must fall back cleanly.
    let ill = make_graded(&mut rng, 1e-9);
    assert!(!qr.try_cholesky_qr_right(&ill, rows, cols));
    let zero_mat = vec![ZERO; rows * cols];
    assert!(!qr.try_cholesky_qr_right(&zero_mat, rows, cols));
    assert!(!qr.try_cholesky_qr_left(&zero_mat, cols, rows));
}

#[cfg(feature = "parallel")]
#[test]
fn gram_evd_cut_matches_faer_svd_for_both_weight_sides_and_falls_back_on_steep_spectrum() {
    use super::svd::{
        SvdWorkspace, WeightSide, svd_faer, try_gram_evd_factor, write_gram_evd_sites,
    };
    use rand::RngExt;

    let mut rng = ChaCha8Rng::seed_from_u64(0x68A3_E7D1);
    let m = 128;
    let n = 128;
    let cap = 64;

    let a: Vec<Complex64> = (0..m * n)
        .map(|_| Complex64::new(rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5))
        .collect();
    let ref_svd = svd_faer(&a, m, n);

    // Reconstruct the exact rank-cap truncated matrix A_cap = U_cap * S_cap * V_cap^H in row-major.
    let mut ref_trunc = vec![ZERO; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut sum = ZERO;
            for k in 0..cap {
                sum += ref_svd.u[k * m + r] * ref_svd.s[k] * ref_svd.vt[k * n + c];
            }
            ref_trunc[r * n + c] = sum;
        }
    }
    let ref_norm: f64 = ref_trunc.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();

    let mut ws = SvdWorkspace::default();
    for weight in [WeightSide::Right, WeightSide::Left] {
        let (chi, actual_weight) =
            try_gram_evd_factor(&mut ws, &a, (m, n, cap), weight, DEFAULT_SVD_EPSILON, cap)
                .expect("random 128x128 capped at 64 should use Gram-EVD");
        assert_eq!(chi, cap);
        assert_eq!(actual_weight, weight);

        for (i, (&got, &want)) in ws.result.s[..cap].iter().zip(&ref_svd.s[..cap]).enumerate() {
            assert!(
                (got - want).abs() <= 1e-11 * ref_svd.s[0],
                "{weight:?} s[{i}]: got {got} vs {want}"
            );
        }

        let mut left = Vec::new();
        let mut right = Vec::new();
        write_gram_evd_sites(&ws, &a, m, n, chi, weight, (&mut left, &mut right));

        let mut prod = vec![ZERO; m * n];
        crate::backend::gemm::gemm_nn(&mut prod, &left, &right, m, chi, n);
        let diff: f64 = prod
            .iter()
            .zip(&ref_trunc)
            .map(|(x, y)| (x - y).norm_sqr())
            .sum::<f64>()
            .sqrt();
        assert!(
            diff / ref_norm < 1e-11,
            "{weight:?} truncated reconstruction error {:.3e}",
            diff / ref_norm
        );

        // Verify the unweighted side is an isometry to 1e-13.
        let mut max_orth = 0.0f64;
        match weight {
            WeightSide::Right => {
                for c1 in 0..chi {
                    for c2 in 0..chi {
                        let mut sum = ZERO;
                        for r in 0..m {
                            sum += left[r * chi + c1].conj() * left[r * chi + c2];
                        }
                        let target = if c1 == c2 { ONE } else { ZERO };
                        max_orth = max_orth.max((sum - target).norm());
                    }
                }
            }
            WeightSide::Left => {
                for r1 in 0..chi {
                    for r2 in 0..chi {
                        let mut sum = ZERO;
                        for c in 0..n {
                            sum += right[r1 * n + c] * right[r2 * n + c].conj();
                        }
                        let target = if r1 == r2 { ONE } else { ZERO };
                        max_orth = max_orth.max((sum - target).norm());
                    }
                }
            }
        }
        assert!(
            max_orth < 1e-13,
            "{weight:?} isometry deviation {max_orth:.3e}"
        );
    }

    // Steeply decaying spectrum must fall back to full SVD.
    let mut steep = vec![ZERO; m * n];
    for c in 0..n {
        let s = 10.0f64.powf(-(c as f64) * 0.2);
        steep[c * m + c] = Complex64::new(s, 0.0);
    }
    assert!(
        try_gram_evd_factor(
            &mut ws,
            &steep,
            (m, n, cap),
            WeightSide::Right,
            DEFAULT_SVD_EPSILON,
            cap
        )
        .is_none()
    );
}

#[cfg(feature = "parallel")]
#[test]
fn full_rank_bypass_matches_input_exactly_and_declines_rank_deficient() {
    let (m, n) = (64usize, 128usize);
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let a: Vec<Complex64> = (0..m * n)
        .map(|_| Complex64::new(rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5))
        .collect();
    let mut ws = SvdWorkspace::default();
    let mut left = Vec::new();
    let mut right = Vec::new();
    let (chi, weight) = try_full_rank_no_svd(
        &mut ws,
        &a,
        (m, n, 64),
        DEFAULT_SVD_EPSILON,
        64,
        (&mut left, &mut right),
    )
    .expect("well-conditioned 64x128 under cap 64 should bypass SVD");
    assert_eq!((chi, weight), (m, WeightSide::Right));
    let mut prod = vec![ZERO; m * n];
    crate::backend::gemm::gemm_nn(&mut prod, &left, &right, m, chi, n);
    for r in 0..m {
        for c in 0..n {
            assert!((prod[r * n + c] - a[c * m + r]).norm() < 1e-14);
        }
    }

    // Rank-deficient input (rank 32 < 64) must fall back so SVD shrinks the bond.
    let mut low_rank = vec![ZERO; m * n];
    for c in 0..32 {
        low_rank[c * m + c] = ONE;
    }
    assert!(
        try_full_rank_no_svd(
            &mut ws,
            &low_rank,
            (m, n, 64),
            DEFAULT_SVD_EPSILON,
            64,
            (&mut left, &mut right),
        )
        .is_none()
    );
}

#[cfg(feature = "parallel")]
#[test]
fn brickwork_at_bond_64_keeps_gauge_through_gram_evd_and_cholesky_qr() {
    let n = 16;
    let circuit = crate::circuits::brickwork_circuit(n, 16, 42);
    let mut mps = MpsBackend::new(42, 64);
    mps.init(n, 0).unwrap();
    mps.apply_instructions(&circuit.instructions).unwrap();
    let center = mps.center.expect("capped brickwork establishes a center");
    let dev = mps.gauge_deviation(center);
    assert!(
        dev < 1e-13,
        "bond-64 brickwork gauge deviation {dev:.3e} exceeds 1e-13"
    );
    assert_eq!(mps.current_max_bond_dim(), 64);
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
