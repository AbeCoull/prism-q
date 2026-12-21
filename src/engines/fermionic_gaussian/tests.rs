//! Unit and gate tests for AS-SFGS (Gates A0, A1, A2).

use num_complex::Complex64;
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::backend::Backend;
use crate::backend::statevector::StatevectorBackend;
use crate::circuit::Circuit;
use crate::gates::Gate;
use crate::pauli::{PauliAxis, PauliTerm};

use super::lower::{
    add_bdg, add_fsim, add_fswap, add_givens, add_heisenberg, add_jw_hopping, add_jw_pairing,
};
use super::overlap::{overlap_and_inverse, overlap_complex};
use super::pfaffian::{
    PfaffianScratch, pfaffian_and_inverse_in_place, pfaffian_parlett_reid_in_place,
};
use super::ratios::diag_2q_ratio_from_inv;
use super::state::{BitString, BranchScratch, GaussianBranch, MAX_Z_BOUND};
use super::{AsSfgsOptions, AsSfgsState};

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
const ONE: Complex64 = Complex64::new(1.0, 0.0);

fn rand_complex(rng: &mut ChaCha8Rng, scale: f64) -> Complex64 {
    let re: f64 = rng.random_range(-scale..scale);
    let im: f64 = rng.random_range(-scale..scale);
    Complex64::new(re, im)
}

fn rand_branch(n: usize, pivot_mask: usize, rng: &mut ChaCha8Rng, z_scale: f64) -> GaussianBranch {
    let pivot = BitString::from_usize(n, pivot_mask);
    let mut br = GaussianBranch::basis_state(pivot);
    for p in 0..n {
        for q in (p + 1)..n {
            let v = rand_complex(rng, z_scale);
            br.z[p * n + q] = v;
            br.z[q * n + p] = -v;
        }
    }
    let alpha = Complex64::from_polar(rng.random_range(0.4..1.8), rng.random_range(-3.0..3.0));
    br.log_abs_alpha = alpha.norm().ln();
    br.phase_alpha = alpha / alpha.norm();
    let mut pf_scratch = PfaffianScratch::with_capacity(2 * n);
    br.recompute_gamma_exact(&mut pf_scratch);
    br
}

/// Independent brute-force Fock-space expansion of a GaussianBranch into all `2^n`
/// computational basis amplitudes directly via `c_tilde_p^dag c_tilde_q^dag` operators
/// (used ONLY as an independent mathematical oracle in Gate A0!).
fn brute_force_fock_vector(br: &GaussianBranch) -> Vec<Complex64> {
    let n = br.n;
    let dim = 1usize << n;
    let mut state = vec![ZERO; dim];
    let x_mask = br.pivot.to_usize();
    state[x_mask] = br.phase_alpha * br.log_abs_alpha.exp();

    // Apply each commuting factor exp(Z_{pq} c_tilde_p^dag c_tilde_q^dag) = 1 + Z_{pq} c_tilde_p^dag c_tilde_q^dag
    // for p < q in Fock space directly!
    for p in 0..n {
        for q in (p + 1)..n {
            let z_pq = br.z[p * n + q];
            if z_pq == ZERO {
                continue;
            }
            let xp = br.pivot.get(p);
            let xq = br.pivot.get(q);
            let mut next = state.clone();
            for (mask, &amp) in state.iter().enumerate() {
                if amp == ZERO {
                    continue;
                }
                let bp = ((mask >> p) & 1) != 0;
                let bq = ((mask >> q) & 1) != 0;
                // c_tilde_q^dag acts first on |mask>: nonzero iff bq == xq.
                if bq != xq || bp != xp {
                    continue;
                }
                // Sign of c_tilde_q^dag passing bits < q in `mask`:
                let s_q = ((mask & ((1usize << q) - 1)).count_ones() & 1) as i32;
                let mid = mask ^ (1usize << q);
                // Sign of c_tilde_p^dag passing bits < p in `mid`:
                let s_p = ((mid & ((1usize << p) - 1)).count_ones() & 1) as i32;
                let dst = mid ^ (1usize << p);
                let sign = if ((s_p + s_q) & 1) == 1 { -1.0 } else { 1.0 };
                next[dst] += amp * z_pq * sign;
            }
            state = next;
        }
    }
    state
}

fn sv_run(circuit: &Circuit) -> StatevectorBackend {
    let mut sv = StatevectorBackend::new(42);
    sv.init(circuit.num_qubits, 0).unwrap();
    for inst in &circuit.instructions {
        sv.apply(inst).unwrap();
    }
    sv
}

fn exact_rdm_purity(amps: &[Complex64], n: usize, subsystem: &[usize]) -> f64 {
    let k = subsystem.len();
    let d_a = 1usize << k;
    let mut in_a = vec![false; n];
    for &q in subsystem {
        in_a[q] = true;
    }
    let comp: Vec<usize> = (0..n).filter(|&q| !in_a[q]).collect();
    let d_b = 1usize << comp.len();

    let mut rho = vec![ZERO; d_a * d_a];
    for a1 in 0..d_a {
        let mut mask_a1 = 0usize;
        for (bit_pos, &q) in subsystem.iter().enumerate() {
            if ((a1 >> bit_pos) & 1) != 0 {
                mask_a1 |= 1usize << q;
            }
        }
        for a2 in 0..d_a {
            let mut mask_a2 = 0usize;
            for (bit_pos, &q) in subsystem.iter().enumerate() {
                if ((a2 >> bit_pos) & 1) != 0 {
                    mask_a2 |= 1usize << q;
                }
            }
            let mut sum = ZERO;
            for b in 0..d_b {
                let mut mask_b = 0usize;
                for (bit_pos, &q) in comp.iter().enumerate() {
                    if ((b >> bit_pos) & 1) != 0 {
                        mask_b |= 1usize << q;
                    }
                }
                sum += amps[mask_a1 | mask_b] * amps[mask_a2 | mask_b].conj();
            }
            rho[a1 * d_a + a2] = sum;
        }
    }

    let mut tr = 0.0;
    for i in 0..d_a {
        for j in 0..d_a {
            tr += (rho[i * d_a + j] * rho[j * d_a + i]).re;
        }
    }
    tr
}

// ============================================================================
// GATE A0: Algebraic Unit Proof
// ============================================================================

#[test]
fn gate_a0_parlett_reid_pfaffian_and_inverse() {
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    for m in [2usize, 4, 6, 8, 12, 20, 32] {
        let mut a = vec![ZERO; m * m];
        for i in 0..m {
            for j in (i + 1)..m {
                let v = rand_complex(&mut rng, 1.5);
                a[i * m + j] = v;
                a[j * m + i] = -v;
            }
        }
        let mut a_pf = a.clone();
        let mut a_inv = a.clone();
        let mut w = vec![ZERO; m * m];
        let mut scratch = PfaffianScratch::with_capacity(m);

        let pf1 = pfaffian_parlett_reid_in_place(&mut a_pf, m, &mut scratch);
        let (pf2, ok) = pfaffian_and_inverse_in_place(&mut a_inv, m, &mut scratch, &mut w);
        assert!(ok, "random skew-symmetric m={m} should be invertible");

        let rel_pf =
            (pf1.to_complex() - pf2.to_complex()).norm() / pf1.to_complex().norm().max(1.0);
        assert!(rel_pf < 1e-13, "Pfaffian mismatch at m={m}: {rel_pf}");

        // Check skew-symmetry of W and A * W == I to < 1e-12.
        let mut max_err = 0.0f64;
        for i in 0..m {
            for j in 0..m {
                max_err = max_err.max((w[i * m + j] + w[j * m + i]).norm());
                let mut sum = ZERO;
                for k in 0..m {
                    sum += a[i * m + k] * w[k * m + j];
                }
                let target = if i == j { ONE } else { ZERO };
                max_err = max_err.max((sum - target).norm());
            }
        }
        assert!(max_err < 1e-12, "M * W != I at m={m}: max_err={max_err}");
    }

    // Explicitly verify the `n >= 20` same-pivot `faer` block inversion path vs exact `M * W == I`.
    let br_r = rand_branch(22, 0b10_1010_0101_0111_0011_0011, &mut rng, 0.45);
    let br_s = rand_branch(22, 0b10_1010_0101_0111_0011_0011, &mut rng, 0.45);
    let mut scratch = PfaffianScratch::with_capacity(44);
    let mut inv_w = Vec::new();
    let (ov_log, meta, ok) = overlap_and_inverse(&br_r, &br_s, &mut scratch, &mut inv_w).unwrap();
    assert!(ok && meta.d == 0 && meta.m == 44);
    let ov_ref = overlap_complex(&br_r, &br_s, &mut scratch);
    assert!(
        (ov_log.to_complex() - ov_ref).norm() / ov_ref.norm().max(1.0) < 1e-13,
        "same-pivot faer overlap mismatch"
    );
    let mut full_m = Vec::new();
    super::overlap::build_overlap_matrix(&br_r, &br_s, &mut full_m, true).unwrap();
    let m = meta.m;
    let mut max_err = 0.0f64;
    for i in 0..m {
        for j in 0..m {
            max_err = max_err.max((inv_w[i * m + j] + inv_w[j * m + i]).norm());
            let mut sum = ZERO;
            for k in 0..m {
                sum += full_m[i * m + k] * inv_w[k * m + j];
            }
            let tgt = if i == j { ONE } else { ZERO };
            max_err = max_err.max((sum - tgt).norm());
        }
    }
    assert!(
        max_err < 1e-11,
        "same-pivot faer M * W != I: max_err={max_err}"
    );

    // Explicitly verify the `n >= 20, d = 4` block-Schur `faer` inversion path vs exact `M * W == I`.
    let br_s4 = rand_branch(22, 0b10_1010_0101_0111_0011_1100, &mut rng, 0.45);
    let (ov_log4, meta4, ok4) =
        overlap_and_inverse(&br_r, &br_s4, &mut scratch, &mut inv_w).unwrap();
    assert!(ok4 && meta4.d == 4 && meta4.m == 40);
    let ov_ref4 = overlap_complex(&br_r, &br_s4, &mut scratch);
    assert!(
        (ov_log4.to_complex() - ov_ref4).norm() / ov_ref4.norm().max(1.0) < 1e-13,
        "block-Schur d=4 faer overlap mismatch"
    );
    super::overlap::build_overlap_matrix(&br_r, &br_s4, &mut full_m, true).unwrap();
    let m4 = meta4.m;
    let mut max_err4 = 0.0f64;
    for i in 0..m4 {
        for j in 0..m4 {
            max_err4 = max_err4.max((inv_w[i * m4 + j] + inv_w[j * m4 + i]).norm());
            let mut sum = ZERO;
            for k in 0..m4 {
                sum += full_m[i * m4 + k] * inv_w[k * m4 + j];
            }
            let tgt = if i == j { ONE } else { ZERO };
            max_err4 = max_err4.max((sum - tgt).norm());
        }
    }
    assert!(
        max_err4 < 1e-11,
        "block-Schur d=4 faer M * W != I: max_err={max_err4}"
    );
}

#[test]
fn gate_a0_exhaustive_overlap_and_amplitudes_n4_and_n6() {
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let mut scratch = PfaffianScratch::with_capacity(12);

    // Exhaustive ALL 64 even-parity and ALL 64 odd-parity pivot pairs on n = 4.
    for parity in [0u32, 1u32] {
        let pivots: Vec<usize> = (0usize..16)
            .filter(|m| m.count_ones() % 2 == parity)
            .collect();
        assert_eq!(pivots.len(), 8);
        let branches: Vec<GaussianBranch> = pivots
            .iter()
            .map(|&mask| rand_branch(4, mask, &mut rng, 0.9))
            .collect();
        let fock_vecs: Vec<Vec<Complex64>> = branches.iter().map(brute_force_fock_vector).collect();

        // Check ALL single computational-basis amplitudes <y | phi_r> to < 1e-13.
        for (r, br) in branches.iter().enumerate() {
            for (mask, &exp) in fock_vecs[r].iter().enumerate().take(16) {
                let y = BitString::from_usize(4, mask);
                let got = br.amplitude(&y, &mut scratch);
                let err = (got - exp).norm();
                assert!(
                    err < 1e-13,
                    "n=4 amplitude mismatch parity={parity} r={r} mask={mask:04b}: got={got}, exp={exp}"
                );
            }
        }

        // Check ALL 64 pairs (r, s) including interleaved U/D, occupied U, and Hermiticity.
        for r in 0..branches.len() {
            for s in 0..branches.len() {
                let exact: Complex64 = fock_vecs[r]
                    .iter()
                    .zip(&fock_vecs[s])
                    .map(|(a, b)| a.conj() * b)
                    .sum();
                let got = overlap_complex(&branches[r], &branches[s], &mut scratch);
                let err = (got - exact).norm();
                assert!(
                    err < 1e-13,
                    "n=4 overlap mismatch parity={parity} xr={:04b} xs={:04b}: got={got}, exact={exact}, err={err}",
                    pivots[r],
                    pivots[s]
                );
            }
        }
    }

    // Random & targeted interleaved / occupied-U pairs on n = 6 (50 pairs).
    for _ in 0..50 {
        let mr = rng.random_range(0usize..64);
        let mut ms = rng.random_range(0usize..64);
        if mr.count_ones() % 2 != ms.count_ones() % 2 {
            ms ^= 1;
        }
        let br = rand_branch(6, mr, &mut rng, 0.8);
        let bs = rand_branch(6, ms, &mut rng, 0.8);
        let vr = brute_force_fock_vector(&br);
        let vs = brute_force_fock_vector(&bs);
        let exact: Complex64 = vr.iter().zip(&vs).map(|(a, b)| a.conj() * b).sum();
        let got_rs = overlap_complex(&br, &bs, &mut scratch);
        let got_sr = overlap_complex(&bs, &br, &mut scratch);
        assert!(
            (got_rs - exact).norm() < 1e-12,
            "n=6 overlap err: {}",
            (got_rs - exact).norm()
        );
        assert!(
            (got_rs - got_sr.conj()).norm() < 1e-12,
            "n=6 Hermiticity err: {}",
            (got_rs - got_sr.conj()).norm()
        );
    }
}

#[test]
fn gate_a0_pivot_flip_projector_and_4x4_lemma() {
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let mut b_scratch = BranchScratch::with_qubits(6);

    // 1. Pivot flip invariance across all pairs (p < q) on n = 6.
    let br = rand_branch(6, 0b101010, &mut rng, 1.2);
    let orig_vec = brute_force_fock_vector(&br);
    for p in 0..6 {
        for q in (p + 1)..6 {
            let mut flipped = br.clone();
            flipped.pivot_flip_pair(p, q, &mut b_scratch);
            let flip_vec = brute_force_fock_vector(&flipped);
            let max_diff = orig_vec
                .iter()
                .zip(&flip_vec)
                .map(|(a, b)| (a - b).norm())
                .fold(0.0f64, f64::max);
            assert!(
                max_diff < 1e-12,
                "pivot flip ({p},{q}) changed state by {max_diff}"
            );
        }
    }

    // 2. Exact 1-mode projector |b><b|_p + Gamma Schur update on n = 6.
    let mut norm_br = br.clone();
    let n_scale = norm_br.renormalize_exact(&mut b_scratch.pf);
    assert!(n_scale > 0.0);
    let norm_vec = brute_force_fock_vector(&norm_br);
    for p in 0..6 {
        for bit in [false, true] {
            let mut proj = norm_br.clone();
            let prob = proj.apply_projector_1q(p, bit, &mut b_scratch).unwrap();
            let got_vec: Vec<Complex64> = brute_force_fock_vector(&proj)
                .into_iter()
                .map(|v| v * prob.sqrt())
                .collect();
            let mut max_diff = 0.0f64;
            for (mask, &amp) in norm_vec.iter().enumerate() {
                let keep = (((mask >> p) & 1) != 0) == bit;
                let exp = if keep { amp } else { ZERO };
                max_diff = max_diff.max((got_vec[mask] - exp).norm());
            }
            assert!(
                max_diff < 1e-12,
                "projector p={p} bit={bit} diff={max_diff}"
            );

            // Check incremental Gamma matches exact recomputed Gamma.
            let g_inc = proj.gamma.clone();
            proj.recompute_gamma_exact(&mut b_scratch.pf);
            let g_diff = g_inc
                .iter()
                .zip(&proj.gamma)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            assert!(
                g_diff < 1e-12,
                "projector Gamma drift p={p} bit={bit}: {g_diff}"
            );
        }
    }

    // 3. 4x4 Pfaffian Matrix Determinant Lemma across ALL (p, q) covering U x U, U x D, D x D.
    let br_r = rand_branch(6, 0b010100, &mut rng, 0.7);
    let br_s = rand_branch(6, 0b001100, &mut rng, 0.7); // U = {0,1,4,5}? bits 2,3 differ -> D={2,3}
    let vr = brute_force_fock_vector(&br_r);
    let vs = brute_force_fock_vector(&br_s);
    let mut inv_w = Vec::new();
    let (ov_log, meta, ok) =
        overlap_and_inverse(&br_r, &br_s, &mut b_scratch.pf, &mut inv_w).unwrap();
    assert!(ok);
    let ov = ov_log.to_complex();

    for p in 0..6 {
        for q in (p + 1)..6 {
            let dp = [rand_complex(&mut rng, 1.0), rand_complex(&mut rng, 1.0)];
            let dq = [rand_complex(&mut rng, 1.0), rand_complex(&mut rng, 1.0)];
            let ratio = diag_2q_ratio_from_inv(
                &br_r,
                &br_s,
                &meta,
                &inv_w,
                p,
                dp,
                q,
                dq,
                &mut b_scratch.pf,
            );
            let got = ov * ratio;
            let mut exact = ZERO;
            for mask in 0usize..64 {
                let bp = (mask >> p) & 1;
                let bq = (mask >> q) & 1;
                exact += vr[mask].conj() * vs[mask] * dp[bp] * dq[bq];
            }
            let err = (got - exact).norm();
            assert!(
                err < 1e-12,
                "4x4 Pfaffian lemma mismatch (p={p}, q={q}): got={got}, exact={exact}, err={err}"
            );
        }
    }
}

// ============================================================================
// GATE A1: Small-n Exact Ground Truth vs StatevectorBackend (n = 6, 8, 10, 12)
// ============================================================================

fn build_mixed_fermionic_circuit(
    n: usize,
    depth: usize,
    seed: u64,
    odd_parity: bool,
    include_interactions: bool,
) -> (Circuit, BitString) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut c = Circuit::new(n, 0);
    let mut init_bits = BitString::zeros(n);

    // Prepare Neel-like initial state (even or odd parity).
    let mut num_ones = 0usize;
    for q in (0..n).step_by(2) {
        c.add_gate(Gate::X, &[q]);
        init_bits.set(q, true);
        num_ones += 1;
    }
    if (num_ones % 2 == 1) != odd_parity {
        c.add_gate(Gate::X, &[n - 1]);
        init_bits.flip(n - 1);
    }

    for layer in 0..depth {
        // 1q Rz fields.
        for q in 0..n {
            c.add_gate(Gate::Rz(rng.random_range(-0.9..0.9)), &[q]);
        }
        // Nearest-neighbor brickwork: Givens, BdG, fSWAP, or fSim/Heisenberg.
        let start = layer % 2;
        let mut q = start;
        while q + 1 < n {
            let theta = rng.random_range(-0.7..0.7);
            if include_interactions && (q + layer) % 3 == 0 {
                let phi = rng.random_range(-0.6..0.6);
                add_fsim(&mut c, q, theta, phi);
            } else if (q + layer) % 4 == 1 {
                add_bdg(&mut c, q, theta * 0.5);
            } else if (q + layer) % 5 == 2 {
                add_fswap(&mut c, q);
            } else {
                add_givens(&mut c, q, theta);
            }
            q += 2;
        }
        // Non-local 2D / expander JW hopping & pairing on arbitrary (p < q).
        let p = (layer * 3) % (n - 2);
        let q_far = (p + 2 + (layer % (n - p - 2).max(1))).min(n - 1);
        if p < q_far {
            let ang = rng.random_range(-0.5..0.5);
            if layer % 2 == 0 {
                add_jw_hopping(&mut c, p, q_far, ang);
            } else {
                add_jw_pairing(&mut c, p, q_far, ang);
            }
        }
        // Arbitrary-pair Rzz / Cz / Heisenberg when interactions enabled.
        if include_interactions {
            let a = layer % n;
            let b = (layer + 3) % n;
            if a != b {
                if layer % 2 == 0 {
                    c.add_gate(Gate::Rzz(rng.random_range(-0.5..0.5)), &[a, b]);
                } else {
                    c.add_gate(Gate::Cz, &[a, b]);
                }
            }
            if layer == 0 && n >= 4 {
                add_heisenberg(&mut c, 1, 0.35, 0.25);
            }
        }
    }
    (c, init_bits)
}

#[test]
fn gate_a1_exact_amplitudes_echoes_strings_purity_vs_sv() {
    // Test pure Gaussian (R=1, arbitrary n=6, 8, 10, 12) and interacting untruncated circuits.
    for &(n, odd_parity) in &[(6usize, false), (8, true), (10, false), (12, true)] {
        // 1. Pure Gaussian (R=1): deep 1D + non-local JW hopping/pairing + fSWAP.
        let (c_gauss, init_bits) =
            build_mixed_fermionic_circuit(n, 4, 42 + n as u64, odd_parity, false);
        let sv = sv_run(&c_gauss);
        let sv_amps = sv.state_vector();

        let mut sfgs = AsSfgsState::simulate(
            &c_gauss,
            &AsSfgsOptions {
                r_max: 64,
                initial_state: None,
            },
        )
        .unwrap();
        assert_eq!(sfgs.rank(), 1, "pure Gaussian must stay rank 1");
        assert!(sfgs.diagnostics.max_abs_z <= MAX_Z_BOUND + 1e-12);

        let sfgs_amps = sfgs.to_statevector();
        let max_amp_err = sv_amps
            .iter()
            .zip(&sfgs_amps)
            .map(|(a, b)| (a - b).norm())
            .fold(0.0f64, f64::max);
        assert!(
            max_amp_err < 1e-11,
            "Gaussian n={n} max_amp_err={max_amp_err}"
        );

        // Loschmidt echo against initial basis state.
        let echo_sfgs = sfgs.loschmidt_echo(&init_bits);
        let echo_sv = sv_amps[init_bits.to_usize()].norm_sqr();
        assert!(
            (echo_sfgs - echo_sv).abs() < 1e-11,
            "Gaussian n={n} echo err: {}",
            (echo_sfgs - echo_sv).abs()
        );

        // Weight-n non-local JW string order <X_0 Z_1..Z_{n-2} X_{n-1}> and all 4 endpoint axes.
        for &(ax_i, ax_j) in &[
            (PauliAxis::X, PauliAxis::X),
            (PauliAxis::Y, PauliAxis::Y),
            (PauliAxis::X, PauliAxis::Y),
            (PauliAxis::Y, PauliAxis::X),
        ] {
            let mut terms = vec![PauliTerm::new(0, ax_i)];
            for k in 1..(n - 1) {
                terms.push(PauliTerm::z(k));
            }
            terms.push(PauliTerm::new(n - 1, ax_j));
            let exp_sv = sv.pauli_expectations(&[terms]).unwrap()[0];
            let exp_sfgs = sfgs.expectation_jw_string(0, n - 1, ax_i, ax_j);
            assert!(
                (exp_sfgs - exp_sv).abs() < 1e-11,
                "Gaussian n={n} JW string ({ax_i:?},{ax_j:?}) err: {}",
                (exp_sfgs - exp_sv).abs()
            );
        }

        // Renyi-2 purity on contiguous subsystem for R=1 (equals exact qubit RDM purity).
        let sub: Vec<usize> = (1..(1 + (n / 2))).collect();
        let p_sfgs = sfgs.renyi2_purity(&sub);
        let p_sv = exact_rdm_purity(sv_amps, n, &sub);
        assert!(
            (p_sfgs - p_sv).abs() < 1e-11,
            "Gaussian n={n} Renyi-2 purity err: {}",
            (p_sfgs - p_sv).abs()
        );
    }

    // 2. Interacting untruncated circuits (n = 6, 8, 10) with Rzz, Cz, fSim, Heisenberg, JW hopping.
    for &(n, odd_parity) in &[(6usize, false), (8, true), (10, false)] {
        let (c_int, init_bits) =
            build_mixed_fermionic_circuit(n, 2, 100 + n as u64, odd_parity, true);
        let sv = sv_run(&c_int);
        let sv_amps = sv.state_vector();

        let mut sfgs = AsSfgsState::simulate(
            &c_int,
            &AsSfgsOptions {
                r_max: 256,
                initial_state: None,
            },
        )
        .unwrap();
        assert_eq!(sfgs.diagnostics.num_compressions, 0, "untruncated run");
        assert!(sfgs.diagnostics.max_abs_z <= MAX_Z_BOUND + 1e-12);

        let sfgs_amps = sfgs.to_statevector();
        let max_amp_err = sv_amps
            .iter()
            .zip(&sfgs_amps)
            .map(|(a, b)| (a - b).norm())
            .fold(0.0f64, f64::max);
        assert!(
            max_amp_err < 1e-11,
            "Interacting n={n} max_amp_err={max_amp_err}"
        );

        // Check <Z_q>, <Z_p Z_q>, weight-n JW string order, and Loschmidt echo.
        let z_sv = sv.pauli_expectations(&[vec![PauliTerm::z(n / 2)]]).unwrap()[0];
        let z_sfgs = sfgs.expectation_z(n / 2);
        assert!((z_sfgs - z_sv).abs() < 1e-11, "Interacting n={n} Z err");

        let zz_sv = sv
            .pauli_expectations(&[vec![PauliTerm::z(0), PauliTerm::z(n - 1)]])
            .unwrap()[0];
        let zz_sfgs = sfgs.expectation_zz(0, n - 1);
        assert!((zz_sfgs - zz_sv).abs() < 1e-11, "Interacting n={n} ZZ err");

        for &(ax_i, ax_j) in &[
            (PauliAxis::X, PauliAxis::X),
            (PauliAxis::Y, PauliAxis::Y),
            (PauliAxis::X, PauliAxis::Y),
            (PauliAxis::Y, PauliAxis::X),
        ] {
            let mut terms = vec![PauliTerm::new(0, ax_i)];
            for k in 1..(n - 1) {
                terms.push(PauliTerm::z(k));
            }
            terms.push(PauliTerm::new(n - 1, ax_j));
            let exp_sv = sv.pauli_expectations(&[terms]).unwrap()[0];
            let exp_sfgs = sfgs.expectation_jw_string(0, n - 1, ax_i, ax_j);
            assert!(
                (exp_sfgs - exp_sv).abs() < 1e-11,
                "Interacting n={n} JW string ({ax_i:?},{ax_j:?}) got={exp_sfgs}, sv={exp_sv}"
            );
        }

        let echo_sfgs = sfgs.loschmidt_echo(&init_bits);
        let echo_sv = sv_amps[init_bits.to_usize()].norm_sqr();
        assert!(
            (echo_sfgs - echo_sv).abs() < 1e-11,
            "Interacting n={n} echo err"
        );
    }

    // 3. Multi-branch (R > 1) exact Renyi-2 purity on n = 6 with 2 interactions (R == 4).
    let mut c_pur = Circuit::new(6, 0);
    c_pur.add_gate(Gate::X, &[0]);
    c_pur.add_gate(Gate::X, &[3]);
    add_givens(&mut c_pur, 0, 0.55);
    add_givens(&mut c_pur, 2, 0.48);
    add_bdg(&mut c_pur, 4, 0.52);
    add_givens(&mut c_pur, 1, 0.61);
    add_givens(&mut c_pur, 3, 0.57);
    c_pur.add_gate(Gate::Rzz(0.45), &[1, 2]);
    c_pur.add_gate(Gate::Rzz(0.38), &[3, 4]);
    add_jw_hopping(&mut c_pur, 0, 5, 0.5);
    let sv_pur = sv_run(&c_pur);
    let mut sfgs_pur = AsSfgsState::simulate(
        &c_pur,
        &AsSfgsOptions {
            r_max: 16,
            initial_state: None,
        },
    )
    .unwrap();
    assert!(
        sfgs_pur.rank() >= 4,
        "expected R >= 4, got {}",
        sfgs_pur.rank()
    );
    let pur_sfgs = sfgs_pur.renyi2_purity(&[0, 1, 2]);
    let pur_sv = exact_rdm_purity(sv_pur.state_vector(), 6, &[0, 1, 2]);
    assert!(
        (pur_sfgs - pur_sv).abs() < 1e-11,
        "Multi-branch Renyi-2 purity err: got={pur_sfgs}, sv={pur_sv}"
    );
}

#[test]
fn gate_a1_autoregressive_sampling_tvd_50k_shots() {
    // 1. Interacting 6-qubit circuit with R >= 4 (both Split A and orthogonal Split B/C branches)
    //    exercising the full Woodbury + prefix-tree + singular-fallback sampler.
    let mut c = Circuit::new(6, 0);
    c.add_gate(Gate::X, &[0]);
    c.add_gate(Gate::X, &[3]);
    add_givens(&mut c, 0, 0.65);
    add_givens(&mut c, 2, 0.58);
    add_bdg(&mut c, 4, 0.52);
    add_givens(&mut c, 1, 0.61);
    add_jw_hopping(&mut c, 0, 5, 0.48);
    c.add_gate(Gate::Rzz(0.65), &[0, 3]);
    c.add_gate(Gate::Cz, &[2, 5]);
    add_givens(&mut c, 1, 0.53);
    add_bdg(&mut c, 3, 0.41);

    let sv = sv_run(&c);
    let exact_probs = sv.probabilities().unwrap();
    let sfgs = AsSfgsState::simulate(
        &c,
        &AsSfgsOptions {
            r_max: 16,
            initial_state: None,
        },
    )
    .unwrap();
    assert!(sfgs.rank() >= 4, "expected R >= 4, got {}", sfgs.rank());

    let n_shots = 50_000usize;
    let samples = sfgs.sample_bitstrings(n_shots, 42);
    assert_eq!(samples.len(), n_shots);

    let mut counts = vec![0usize; 64];
    for bs in &samples {
        counts[bs.to_usize()] += 1;
    }
    let tvd: f64 = 0.5
        * counts
            .iter()
            .zip(&exact_probs)
            .map(|(&cnt, &p)| ((cnt as f64 / n_shots as f64) - p).abs())
            .sum::<f64>();
    assert!(
        tvd < 0.015,
        "Autoregressive sampling TVD (R={}) at 50k shots exceeded 0.015: tvd={tvd:.5}",
        sfgs.rank()
    );

    // 2. Pure Gaussian (R = 1) fast Majorana covariance sampler TVD at 50k shots.
    let (c_g, _) = build_mixed_fermionic_circuit(6, 4, 777, false, false);
    let sv_g = sv_run(&c_g);
    let probs_g = sv_g.probabilities().unwrap();
    let sfgs_g = AsSfgsState::simulate(
        &c_g,
        &AsSfgsOptions {
            r_max: 16,
            initial_state: None,
        },
    )
    .unwrap();
    assert_eq!(sfgs_g.rank(), 1);
    let samples_g = sfgs_g.sample_bitstrings(n_shots, 42);
    let mut counts_g = vec![0usize; 64];
    for bs in &samples_g {
        counts_g[bs.to_usize()] += 1;
    }
    let tvd_g: f64 = 0.5
        * counts_g
            .iter()
            .zip(&probs_g)
            .map(|(&cnt, &p)| ((cnt as f64 / n_shots as f64) - p).abs())
            .sum::<f64>();
    assert!(
        tvd_g < 0.015,
        "Gaussian R=1 sampling TVD at 50k shots exceeded 0.015: tvd={tvd_g:.5}"
    );
}

#[test]
fn gate_a1_truncated_certified_fidelity_bound_and_woodbury_drift() {
    // Run n = 8 and n = 10 interacting circuits with rank truncation across multiple R_max
    // AND enough consecutive Rzz compressions (>= 10) to trigger K_ref = 8 refresh drift audit!
    for &(n, r_max) in &[(8usize, 4usize), (8, 8), (10, 6), (10, 12)] {
        let mut rng = ChaCha8Rng::seed_from_u64(42 + (n * 17 + r_max) as u64);
        let mut c = Circuit::new(n, 0);
        for q in (0..n).step_by(2) {
            c.add_gate(Gate::X, &[q]);
        }
        // 3 Trotter layers of hopping + full layer of Rzz interactions (triggers K_ref=8 refresh!).
        for layer in 0..3 {
            for q in (layer % 2..n - 1).step_by(2) {
                add_givens(&mut c, q, rng.random_range(0.3..0.8));
            }
            add_jw_hopping(&mut c, 0, n - 1, 0.35);
            // Contiguous batch of 6 Rzz interactions per layer -> 18 total interactions!
            for e in 0..6 {
                let p = (e * 2 + layer) % n;
                let q = (p + 1 + (e % 2)) % n;
                if p != q {
                    c.add_gate(Gate::Rzz(rng.random_range(0.15..0.40)), &[p, q]);
                }
            }
        }

        let sv = sv_run(&c);
        let sv_amps = sv.state_vector();
        let sfgs = AsSfgsState::simulate(
            &c,
            &AsSfgsOptions {
                r_max,
                initial_state: None,
            },
        )
        .unwrap();

        let sfgs_amps = sfgs.to_statevector();
        let sfgs_norm_sq: f64 = sfgs_amps.iter().map(|a| a.norm_sqr()).sum();
        let ip: Complex64 = sv_amps
            .iter()
            .zip(&sfgs_amps)
            .map(|(a, b)| a.conj() * b)
            .sum();
        let f_exact = (ip.norm_sqr() / sfgs_norm_sq).clamp(0.0, 1.0);
        let f_lb = sfgs.diagnostics.f_lb;

        assert!(
            f_exact >= f_lb - 1e-12,
            "KS-A1 VIOLATION n={n} R_max={r_max}: F_exact={f_exact:.10} < F_lb={f_lb:.10}"
        );
        assert!(
            f_exact >= sfgs.diagnostics.f_lb_euclidean - 1e-12,
            "KS-A1 EUCLIDEAN VIOLATION n={n} R_max={r_max}: F_exact={f_exact:.10} < F_lb_euc={:.10}",
            sfgs.diagnostics.f_lb_euclidean
        );
        assert!(
            sfgs.diagnostics.max_refresh_drift < 1e-11,
            "Woodbury refresh drift exceeded 1e-11: {}",
            sfgs.diagnostics.max_refresh_drift
        );
        assert!(
            sfgs.diagnostics.max_abs_z <= MAX_Z_BOUND + 1e-12,
            "Pivot invariant violated: max_abs_z={}",
            sfgs.diagnostics.max_abs_z
        );
        assert!(
            sfgs.diagnostics.kappa_cancel < 1e4,
            "KS-A2 cancellation blowup: kappa_cancel={}",
            sfgs.diagnostics.kappa_cancel
        );
    }
}

// ============================================================================
// GATE A2: Deliberate Breakdown Certification (n = 12 vs SV and n = 48)
// ============================================================================

#[test]
fn gate_a2_deliberate_breakdown_certification() {
    // 1. n = 12 deep matchgate + 40 strong CZ/Rzz(pi/2) gates at R_max = 16 vs exact SV.
    {
        let n = 12usize;
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let mut c = Circuit::new(n, 0);
        for q in (0..n).step_by(2) {
            c.add_gate(Gate::X, &[q]);
        }
        for layer in 0..10 {
            for q in (layer % 2..n - 1).step_by(2) {
                add_givens(&mut c, q, rng.random_range(0.5..1.1));
            }
            for q in ((layer + 1) % 2..n - 1).step_by(2) {
                add_bdg(&mut c, q, rng.random_range(0.3..0.8));
            }
            // 4 strong CZ / Rzz(pi/2) per layer -> 40 strong quartic gates total!
            for k in 0..4 {
                let p = (layer * 3 + k * 2) % n;
                let q = (p + 1 + (k % 3)) % n;
                if p != q {
                    if k % 2 == 0 {
                        c.add_gate(Gate::Cz, &[p, q]);
                    } else {
                        c.add_gate(Gate::Rzz(std::f64::consts::FRAC_PI_2), &[p, q]);
                    }
                }
            }
        }

        let sv = sv_run(&c);
        let sv_amps = sv.state_vector();
        let sfgs = AsSfgsState::simulate(
            &c,
            &AsSfgsOptions {
                r_max: 16,
                initial_state: None,
            },
        )
        .unwrap();

        let sfgs_amps = sfgs.to_statevector();
        let norm_sq: f64 = sfgs_amps.iter().map(|a| a.norm_sqr()).sum();
        let ip: Complex64 = sv_amps
            .iter()
            .zip(&sfgs_amps)
            .map(|(a, b)| a.conj() * b)
            .sum();
        let f_exact = (ip.norm_sqr() / norm_sq).clamp(0.0, 1.0);

        assert!(
            sfgs.diagnostics.sum_eps_step > 1.0,
            "Gate A2 n=12 must certify breakdown with sum_eps_step > 1.0, got {}",
            sfgs.diagnostics.sum_eps_step
        );
        assert_eq!(
            sfgs.diagnostics.f_lb, 0.0,
            "Gate A2 n=12 must report F_lb == 0.0"
        );
        assert_eq!(
            sfgs.diagnostics.f_lb_euclidean, 0.0,
            "Gate A2 n=12 must report F_lb_euclidean == 0.0"
        );
        assert!(
            f_exact < 0.9,
            "Gate A2 n=12 exact fidelity should drop: {f_exact}"
        );
        assert!(sfgs.diagnostics.max_abs_z <= MAX_Z_BOUND + 1e-12);
    }

    // 2. n = 48 deep matchgate + 40 strong CZ/Rzz(pi/2) gates at R_max = 16.
    {
        let n = 48usize;
        let mut rng = ChaCha8Rng::seed_from_u64(42);
        let mut c = Circuit::new(n, 0);
        for q in (0..n).step_by(2) {
            c.add_gate(Gate::X, &[q]);
        }
        for layer in 0..8 {
            for q in (layer % 2..n - 1).step_by(2) {
                add_givens(&mut c, q, rng.random_range(0.5..1.0));
            }
            for k in 0..5 {
                let p = (layer * 7 + k * 5) % n;
                let q = (p + 1) % n;
                if k % 2 == 0 {
                    c.add_gate(Gate::Cz, &[p, q]);
                } else {
                    c.add_gate(Gate::Rzz(std::f64::consts::FRAC_PI_2), &[p, q]);
                }
            }
        }

        let sfgs = AsSfgsState::simulate(
            &c,
            &AsSfgsOptions {
                r_max: 16,
                initial_state: None,
            },
        )
        .unwrap();
        assert!(
            sfgs.diagnostics.sum_eps_step > 1.0,
            "Gate A2 n=48 must certify breakdown with sum_eps_step > 1.0, got {}",
            sfgs.diagnostics.sum_eps_step
        );
        assert_eq!(
            sfgs.diagnostics.f_lb, 0.0,
            "Gate A2 n=48 must report F_lb == 0.0"
        );
        assert_eq!(
            sfgs.diagnostics.f_lb_euclidean, 0.0,
            "Gate A2 n=48 must report F_lb_euclidean == 0.0"
        );
        assert!(sfgs.diagnostics.max_abs_z <= MAX_Z_BOUND + 1e-12);
        assert!(sfgs.diagnostics.max_refresh_drift < 1e-11);
    }
}
