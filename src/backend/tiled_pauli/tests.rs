use super::*;
use crate::engines::adjoint_gradient::{gather_lambda_chunk, group_terms_by_xmask};
use crate::observable::{OperatorTable, pauli_masks};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

#[test]
fn tiled_complex_and_moments_match_reference_on_jw_hamiltonian() {
    let n = 10usize;
    let dim = 1usize << n;
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let phi: Vec<Complex64> = (0..dim)
        .map(|_| Complex64::new(rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5))
        .collect();
    let terms = crate::circuits::jordan_wigner_hamiltonian(n, 400, 0xDEAD_BEEF);
    let masked: Vec<(f64, usize, usize, u32)> = terms
        .iter()
        .map(|(c, factors)| {
            let (x, z, y) = pauli_masks(factors, n).unwrap();
            (*c, x, z, y)
        })
        .collect();
    let groups = group_terms_by_xmask(&masked);

    let mut ref_lambda = vec![Complex64::new(0.0, 0.0); dim];
    let ref_val = gather_lambda_chunk(&groups, &phi, 0, &mut ref_lambda);

    let mut tiled_lambda = vec![Complex64::new(0.0, 0.0); dim];
    let tiled_val = build_lambda_and_value_tiled(&phi, &masked, &mut tiled_lambda);

    assert!((ref_val - tiled_val).abs() < 1e-12);
    let max_err = ref_lambda
        .iter()
        .zip(&tiled_lambda)
        .map(|(a, b)| (*a - *b).norm())
        .fold(0.0f64, f64::max);
    assert!(max_err < 1e-12, "max lambda err {max_err}");

    let table_terms: Vec<(f64, (usize, usize, u32))> =
        masked.iter().map(|&(c, x, z, y)| (c, (x, z, y))).collect();
    let table = OperatorTable::new(&table_terms);
    let (s0, s1, s2) = operator_moment_partials_tiled(&phi, &table);
    let ref_s0: f64 = phi.iter().map(|a| a.norm_sqr()).sum();
    let ref_s2: f64 = ref_lambda.iter().map(|a| a.norm_sqr()).sum();
    assert!((s0 - ref_s0).abs() < 1e-11);
    assert!((s1 - ref_val).abs() < 1e-11);
    assert!((s2 - ref_s2).abs() < 1e-10);
}

#[test]
fn tiled_real_lambda_matches_complex_reference() {
    let n = 10usize;
    let dim = 1usize << n;
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let phi_real: Vec<f64> = (0..dim).map(|_| rng.random::<f64>() - 0.5).collect();
    let phi_cpx: Vec<Complex64> = phi_real.iter().map(|&r| Complex64::new(r, 0.0)).collect();
    let terms = crate::circuits::jordan_wigner_hamiltonian(n, 300, 0xDEAD_BEEF);
    let masked: Vec<(f64, usize, usize, u32)> = terms
        .iter()
        .filter_map(|(c, factors)| {
            let (x, z, y) = pauli_masks(factors, n).unwrap();
            if y.is_multiple_of(2) {
                Some((*c, x, z, y))
            } else {
                None
            }
        })
        .collect();
    let cpx_groups = group_terms_by_xmask(&masked);

    let mut ref_lambda = vec![Complex64::new(0.0, 0.0); dim];
    let ref_val = gather_lambda_chunk(&cpx_groups, &phi_cpx, 0, &mut ref_lambda);

    let mut tiled_lambda = vec![0.0f64; dim];
    let tiled_val = build_real_lambda_and_value_tiled(&phi_real, &masked, &mut tiled_lambda);

    assert!((ref_val - tiled_val).abs() < 1e-12);
    let max_err = ref_lambda
        .iter()
        .zip(&tiled_lambda)
        .map(|(a, &b)| (a.re - b).abs().max(a.im.abs()))
        .fold(0.0f64, f64::max);
    assert!(max_err < 1e-12, "max real lambda err {max_err}");
}

#[test]
fn tiled_expectation_sums_match_scalar_reference() {
    let n = 9usize;
    let dim = 1usize << n;
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let state: Vec<Complex64> = (0..dim)
        .map(|_| Complex64::new(rng.random::<f64>() - 0.5, rng.random::<f64>() - 0.5))
        .collect();
    let terms = crate::circuits::jordan_wigner_hamiltonian(n, 250, 0xDEAD_BEEF);
    let mut z_only = Vec::new();
    let mut general = Vec::new();
    for (_, factors) in &terms {
        let (x, z, _) = pauli_masks(factors, n).unwrap();
        if x == 0 {
            z_only.push(z);
        } else {
            general.push((x, z));
        }
    }
    let (tz, tg, tnorm) = expectation_sums_tiled(&state, &z_only, &general);

    let mut ref_z = vec![0.0f64; z_only.len()];
    let mut ref_g = vec![Complex64::new(0.0, 0.0); general.len()];
    let mut ref_norm = 0.0;
    for (j, &amp) in state.iter().enumerate() {
        let n2 = amp.norm_sqr();
        ref_norm += n2;
        for (slot, &zm) in ref_z.iter_mut().zip(&z_only) {
            *slot += parity_sign(j & zm) * n2;
        }
        for (slot, &(xm, zm)) in ref_g.iter_mut().zip(&general) {
            *slot += state[j ^ xm].conj() * amp * parity_sign(j & zm);
        }
    }
    assert!((tnorm - ref_norm).abs() < 1e-11);
    for (a, b) in tz.iter().zip(&ref_z) {
        assert!((a - b).abs() < 1e-11);
    }
    for (a, b) in tg.iter().zip(&ref_g) {
        assert!((*a - *b).norm() < 1e-11);
    }
}

#[test]
fn tiled_real_moments_and_expectations_match_complex_reference() {
    let n = 10usize;
    let dim = 1usize << n;
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let phi_real: Vec<f64> = (0..dim).map(|_| rng.random::<f64>() - 0.5).collect();
    let phi_cpx: Vec<Complex64> = phi_real.iter().map(|&r| Complex64::new(r, 0.0)).collect();
    let terms = crate::circuits::jordan_wigner_hamiltonian(n, 300, 0xDEAD_BEEF);

    let mut z_only = Vec::new();
    let mut general = Vec::new();
    let mut signed_even = Vec::new();
    let mut table_terms = Vec::new();
    for (c, factors) in &terms {
        let (x, z, y) = pauli_masks(factors, n).unwrap();
        table_terms.push((*c, (x, z, y)));
        if y.is_multiple_of(2) {
            let sign = if (y & 3) == 2 { -1.0 } else { 1.0 };
            signed_even.push((*c * sign, x, z));
            if x == 0 {
                z_only.push(z);
            } else {
                general.push((x, z));
            }
        }
    }

    let (rz, rg, rnorm) = expectation_sums_real_tiled(&phi_real, &z_only, &general);
    let (cz, cg, cnorm) = expectation_sums_tiled(&phi_cpx, &z_only, &general);
    assert!((rnorm - cnorm).abs() < 1e-11);
    for (a, b) in rz.iter().zip(&cz) {
        assert!((a - b).abs() < 1e-11);
    }
    for (a, b) in rg.iter().zip(&cg) {
        assert!((a - b.re).abs() < 1e-11 && b.im.abs() < 1e-11);
    }

    let (rs0, rs1, rs2) = operator_moment_partials_real_tiled(&phi_real, &signed_even);
    let even_table_terms: Vec<(f64, (usize, usize, u32))> = table_terms
        .iter()
        .copied()
        .filter(|&(_, (_, _, y))| y.is_multiple_of(2))
        .collect();
    let even_table = OperatorTable::new(&even_table_terms);
    let (cs0, cs1, cs2) = operator_moment_partials_tiled(&phi_cpx, &even_table);
    assert!((rs0 - cs0).abs() < 1e-11);
    assert!((rs1 - cs1).abs() < 1e-11);
    assert!((rs2 - cs2).abs() < 1e-10);
}
