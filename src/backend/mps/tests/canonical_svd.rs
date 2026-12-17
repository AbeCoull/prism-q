#[cfg(feature = "parallel")]
use super::super::svd::try_full_rank_no_svd;
use super::super::svd::{
    cut_rank, l2_norm, svd_singular_values_with_workspace, svd_with_workspace,
};
use super::*;
use crate::circuit::Circuit;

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

// The middle bond binds where the pair bonds do not: a chain carrying a bond
// wider than the rank feeding it cannot lose weight the wider bond suggests.
#[test]
fn the_middle_bond_caps_the_rank_a_two_site_cut_carries() {
    assert_eq!(cut_rank(20, 2, 20), 8);
    assert_eq!(cut_rank(20, 64, 20), 40);
    assert_eq!(cut_rank(1, 64, 64), 2);
    assert_eq!(cut_rank(64, 16, 8), 16);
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

#[cfg(feature = "parallel")]
#[test]
fn cholesky_qr_right_and_left_match_householder_and_fall_back_on_ill_conditioned() {
    use super::super::svd::{ThinQr, absorb_lower_left, absorb_upper_right};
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

    for min_scale in [0.9, 1e-4, 1e-9, 1e-12] {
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

    // Direct 1-pass CholeskyQR1 test (near-isometry -> ResultInL1 + zero-copy r <-> l1 swap),
    // plus k == 1 edge case (4096 x 1) and cross-size ThinQr buffer reuse.
    let mut near_iso = vec![ZERO; rows * cols];
    for c in 0..cols {
        near_iso[c * cols + c] = Complex64::new(2.5, 0.0);
        for r in 0..rows {
            near_iso[r * cols + c] += Complex64::new(
                (rng.random::<f64>() - 0.5) * 1e-4,
                (rng.random::<f64>() - 0.5) * 1e-4,
            );
        }
    }
    assert!(qr.try_cholesky_qr_right(&near_iso, rows, cols));
    let mut r_rhs_1p = vec![ZERO; cols * 20];
    absorb_upper_right(&mut r_rhs_1p, &qr.r[..cols * cols], &rhs, cols, 20);
    let mut qr_rhs_1p = vec![ZERO; rows * 20];
    crate::backend::gemm::gemm_nn(
        &mut qr_rhs_1p,
        &qr.q[..rows * cols],
        &r_rhs_1p,
        rows,
        cols,
        20,
    );
    let mut a_rhs_1p = vec![ZERO; rows * 20];
    crate::backend::gemm::gemm_nn(&mut a_rhs_1p, &near_iso, &rhs, rows, cols, 20);
    let diff_1p: f64 = qr_rhs_1p
        .iter()
        .zip(&a_rhs_1p)
        .map(|(x, y)| (x - y).norm_sqr())
        .sum::<f64>()
        .sqrt();
    let ref_1p: f64 = a_rhs_1p.iter().map(|y| y.norm_sqr()).sum::<f64>().sqrt();
    assert!(
        diff_1p / ref_1p < 1e-13,
        "1-pass product err {:.3e}",
        diff_1p / ref_1p
    );
    let col1: Vec<Complex64> = (0..4096)
        .map(|i| Complex64::new((i as f64 + 1.0).sin(), (i as f64).cos()))
        .collect();
    assert!(qr.try_cholesky_qr_right(&col1, 4096, 1));
    assert_eq!(qr.rank, 1);

    // Adversarial equal-diagonal, strongly off-diagonal matrix (Kahan-style) at both
    // unit scale and tiny scale (1e-85, where unscaled ||G1||_F^2 would underflow to 0):
    // diag(L1) is flat so a diagonal-only 1-pass shortcut would lose orthogonality;
    // the scale-safe Gram Frobenius guard forces Pass 2 / sCholQR3 and preserves O(u).
    for scale in [1.0, 1e-85] {
        let mut kahan_like = vec![ZERO; rows * cols];
        for c in 0..cols {
            kahan_like[c * cols + c] = Complex64::new(scale, 0.0);
            for r in 0..c {
                kahan_like[r * cols + c] = Complex64::new(-0.35 * scale, 0.05 * scale);
            }
        }
        assert!(
            qr.try_cholesky_qr_right(&kahan_like, rows, cols),
            "kahan-like matrix (scale={scale:.0e}) should succeed via Pass 2 / sCholQR3"
        );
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
            "kahan-like matrix (scale={scale:.0e}) orth err {max_orth:.3e}"
        );
    }

    // Truly ill-conditioned near-dependent columns (kappa ~ 1e16), exact rank-deficient,
    // and zero matrices must fall back cleanly to Householder QR.
    let mut near_dep = make_graded(&mut rng, 0.5);
    for r in 0..rows {
        let dep = near_dep[r * cols] + near_dep[r * cols + 1] * 1e-16;
        near_dep[r * cols + (cols - 1)] = dep;
    }
    assert!(!qr.try_cholesky_qr_right(&near_dep, rows, cols));
    let mut rank_def = make_graded(&mut rng, 0.5);
    for r in 0..rows {
        let dep = rank_def[r * cols] + rank_def[r * cols + 1];
        rank_def[r * cols + (cols - 1)] = dep;
    }
    assert!(!qr.try_cholesky_qr_right(&rank_def, rows, cols));
    let zero_mat = vec![ZERO; rows * cols];
    assert!(!qr.try_cholesky_qr_right(&zero_mat, rows, cols));
    assert!(!qr.try_cholesky_qr_left(&zero_mat, cols, rows));
}

#[cfg(feature = "parallel")]
#[test]
fn gram_evd_cut_matches_faer_svd_for_both_weight_sides_and_falls_back_on_steep_spectrum() {
    use super::super::svd::{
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
