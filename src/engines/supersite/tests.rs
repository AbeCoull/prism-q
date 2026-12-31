use super::*;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

fn build_clustered_circuit(
    patch_sizes: &[usize],
    intra_depth: usize,
    cross_edges: &[(usize, usize)],
    seed: u64,
) -> Circuit {
    let total: usize = patch_sizes.iter().sum();
    let mut offsets = Vec::with_capacity(patch_sizes.len());
    let mut acc = 0;
    for &b in patch_sizes {
        offsets.push(acc);
        acc += b;
    }
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut c = Circuit::new(total, 0);

    let add_intra = |c: &mut Circuit, rng: &mut ChaCha8Rng, layers: usize| {
        for layer in 0..layers {
            for (p, &b) in patch_sizes.iter().enumerate() {
                let off = offsets[p];
                for q in 0..b {
                    c.add_gate(Gate::Rx(rng.random_range(-1.5..1.5)), &[off + q]);
                    c.add_gate(Gate::Rz(rng.random_range(-1.5..1.5)), &[off + q]);
                }
                let start = layer % 2;
                let mut q = start;
                while q + 1 < b {
                    c.add_gate(Gate::Cx, &[off + q, off + q + 1]);
                    c.add_gate(
                        Gate::Rzz(rng.random_range(-0.9..0.9)),
                        &[off + q, off + q + 1],
                    );
                    q += 2;
                }
            }
        }
    };

    add_intra(&mut c, &mut rng, intra_depth / 2);
    for &(pa, pb) in cross_edges {
        let qa = offsets[pa] + rng.random_range(0..patch_sizes[pa]);
        let qb = offsets[pb] + rng.random_range(0..patch_sizes[pb]);
        c.add_gate(Gate::Cx, &[qa, qb]);
        c.add_gate(Gate::Rzz(rng.random_range(-0.8..0.8)), &[qb, qa]);
        add_intra(&mut c, &mut rng, 1);
    }
    add_intra(&mut c, &mut rng, intra_depth - intra_depth / 2);
    c
}

fn statevector_pauli_expectation(state: &[Complex64], terms: &[PauliTerm]) -> f64 {
    let mut ket = state.to_vec();
    for &term in terms {
        apply_pauli_in_place(&mut ket, term.qubit, term.axis);
    }
    inner_product(state, &ket).re
}

#[test]
fn supersite_exact_parity_two_patches_16q() {
    let patches = [8, 8];
    let edges = [(0, 1), (1, 0), (0, 1)];
    let circuit = build_clustered_circuit(&patches, 6, &edges, 42);

    let mut sv = StatevectorBackend::new(42);
    sv.init(16, 0).unwrap();
    sv.apply_instructions(&circuit.instructions).unwrap();

    let opts = SuperSiteOptions::default()
        .with_max_bond_dim(64)
        .with_svd_epsilon(0.0);
    let mut ss = SuperSiteState::new(&patches, opts).unwrap();
    ss.apply_circuit(&circuit).unwrap();

    let exported = ss.export_statevector().unwrap();
    let max_err = sv
        .state
        .iter()
        .zip(exported.iter())
        .map(|(a, b)| (*a - *b).norm())
        .fold(0.0f64, f64::max);
    assert!(max_err < 1e-12, "max amplitude error {max_err:.3e}");

    let obs = [
        PauliTerm::x(0),
        PauliTerm::y(7),
        PauliTerm::z(8),
        PauliTerm::x(15),
    ];
    let ss_exp = ss.pauli_expectation(&obs).unwrap();
    let sv_exp = statevector_pauli_expectation(&sv.state, &obs);
    assert!(
        (ss_exp - sv_exp).abs() < 1e-12,
        "Pauli expectation mismatch: ss={ss_exp} sv={sv_exp}"
    );
}

#[test]
fn supersite_exact_parity_three_patches_with_long_range_link() {
    let patches = [5, 5, 5];
    let edges = [(0, 1), (1, 2), (0, 2), (2, 0)];
    let circuit = build_clustered_circuit(&patches, 4, &edges, 0xDEAD_BEEF);

    let mut sv = StatevectorBackend::new(42);
    sv.init(15, 0).unwrap();
    sv.apply_instructions(&circuit.instructions).unwrap();

    let opts = SuperSiteOptions::default()
        .with_max_bond_dim(64)
        .with_svd_epsilon(0.0);
    let mut ss = SuperSiteState::new(&patches, opts).unwrap();
    ss.apply_circuit(&circuit).unwrap();

    let exported = ss.export_statevector().unwrap();
    let max_err = sv
        .state
        .iter()
        .zip(exported.iter())
        .map(|(a, b)| (*a - *b).norm())
        .fold(0.0f64, f64::max);
    assert!(max_err < 1e-12, "max amplitude error {max_err:.3e}");

    let obs = [PauliTerm::z(2), PauliTerm::x(7), PauliTerm::y(13)];
    let ss_exp = ss.pauli_expectation(&obs).unwrap();
    let sv_exp = statevector_pauli_expectation(&sv.state, &obs);
    assert!((ss_exp - sv_exp).abs() < 1e-12);
}

pub(super) fn random_tall(rows: usize, cols: usize, seed: u64) -> Vec<Complex64> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    (0..rows * cols)
        .map(|_| Complex64::new(rng.random_range(-1.0..1.0), rng.random_range(-1.0..1.0)))
        .collect()
}

/// Orthogonal columns with norms spaced evenly in exponent over `1e-1..1e-14`.
pub(super) fn decaying_columns(rows: usize, n: usize) -> Vec<Complex64> {
    let mut u = tsqr_tall_skinny(&random_tall(rows, n, 42), rows, n).q;
    for (c, col) in u.chunks_exact_mut(rows).enumerate() {
        let s = 10f64.powf(-1.0 - 13.0 * c as f64 / (n - 1) as f64);
        col.iter_mut().for_each(|z| *z *= s);
    }
    u
}

#[test]
fn supersite_tsqr_preserves_ill_conditioned_spectrum() {
    // Steeply decaying singular values 10^-1 .. 10^-14 where Gram EVD floors at ~1e-8.
    let rows = 16384usize;
    let cols = 14usize;
    let expected_s: Vec<f64> = (0..cols).map(|c| 10f64.powi(-(c as i32 + 1))).collect();
    let a = decaying_columns(rows, cols);

    let qr = tsqr_tall_skinny(&a, rows, cols);
    let mut r_col = vec![ZERO; qr.rank * cols];
    for c in 0..cols {
        for r in 0..qr.rank {
            r_col[c * qr.rank + r] = qr.r[r * cols + c];
        }
    }
    let mut ws = SvdWorkspace::default();
    svd_with_workspace(&mut ws, &r_col, qr.rank, cols);

    for (k, (&got, &want)) in ws.result.s.iter().zip(expected_s.iter()).enumerate() {
        let rel = (got - want).abs() / want;
        assert!(
            rel < 1e-2,
            "singular value {k}: got {got:.3e}, want {want:.3e}, rel {rel:.3e}"
        );
    }
}

#[test]
fn supersite_truncation_bound_and_memory_cap() {
    let patches = [6, 6];
    let edges = [(0, 1); 6];
    let circuit = build_clustered_circuit(&patches, 4, &edges, 42);

    let mut sv = StatevectorBackend::new(42);
    sv.init(12, 0).unwrap();
    sv.apply_instructions(&circuit.instructions).unwrap();

    let opts = SuperSiteOptions::default()
        .with_max_bond_dim(4)
        .with_svd_epsilon(0.0);
    let mut ss = SuperSiteState::new(&patches, opts).unwrap();
    ss.apply_circuit(&circuit).unwrap();

    let report = ss.report();
    assert!(report.peak_bond_dim <= 4);
    assert!(report.truncation_discarded > 0.0);
    let approx = ss.export_statevector().unwrap();
    let norm_sq = inner_product(&approx, &approx).re;
    let fid = inner_product(&sv.state, &approx).norm_sqr() / norm_sq;
    assert!(
        fid + 1e-12 >= report.fidelity_lower_bound,
        "actual fidelity {fid} fell below lower bound {}",
        report.fidelity_lower_bound
    );

    let tight = SuperSiteOptions::default().with_max_memory_bytes(Some(1024));
    let err = SuperSiteState::new(&[10, 10], tight).unwrap_err();
    assert!(matches!(err, PrismError::ResourceLimit(_)));
}

#[test]
fn supersite_gate_left_of_the_previous_one_discards_only_the_schmidt_tail() {
    let patches = [3, 3, 3, 3];
    let edges = [(0, 1), (1, 2), (2, 3), (0, 1), (1, 2), (2, 3)];
    let opts = SuperSiteOptions::default()
        .with_max_bond_dim(5)
        .with_svd_epsilon(0.0);
    let mut ss = SuperSiteState::new(&patches, opts).unwrap();
    ss.apply_circuit(&build_clustered_circuit(&patches, 4, &edges, 42))
        .unwrap();

    let mut exact = StatevectorBackend::new(42);
    exact.init(12, 0).unwrap();
    exact.state = ss.export_statevector().unwrap();
    let before = ss.truncation_discarded();

    let mut gate = Circuit::new(12, 0);
    gate.add_gate(Gate::Rzz(0.7), &[1, 4]);
    exact.apply_instructions(&gate.instructions).unwrap();
    ss.apply_circuit(&gate).unwrap();
    let discarded = ss.truncation_discarded() - before;

    // Rows are the 512 states of patches 1 to 3, columns the 8 states of patch 0.
    let mut mat = vec![ZERO; 4096];
    for (i, &amp) in exact.state.iter().enumerate() {
        mat[(i & 7) * 512 + (i >> 3)] = amp;
    }
    let mut ws = SvdWorkspace::default();
    svd_with_workspace(&mut ws, &mat, 512, 8);
    let weights: Vec<f64> = ws.result.s.iter().map(|s| s * s).collect();
    let tail = weights[5..].iter().sum::<f64>() / weights.iter().sum::<f64>();
    assert!(tail > 1e-3, "the step must truncate, tail {tail:.3e}");

    let approx = ss.export_statevector().unwrap();
    let norms = inner_product(&exact.state, &exact.state).re * inner_product(&approx, &approx).re;
    let lost = 1.0 - inner_product(&exact.state, &approx).norm_sqr() / norms;
    assert!(
        (discarded - tail).abs() < 1e-12 && (lost - tail).abs() < 1e-12,
        "discarded {discarded:.6e}, fidelity lost {lost:.6e}, Schmidt tail {tail:.6e}"
    );
}

fn assert_supersite_matches_statevector(patch_sizes: &[usize], circuit: &Circuit) {
    let n = circuit.num_qubits;
    let mut sv = StatevectorBackend::new(0);
    sv.init(n, 0).unwrap();
    sv.apply_instructions(&circuit.instructions).unwrap();

    let opts = SuperSiteOptions::default()
        .with_max_bond_dim(64)
        .with_svd_epsilon(0.0);
    let mut ss = SuperSiteState::new(patch_sizes, opts).unwrap();
    ss.apply_circuit(circuit).unwrap();
    let exported = ss.export_statevector().unwrap();

    let max_err = sv
        .state
        .iter()
        .zip(exported.iter())
        .map(|(a, b)| (*a - *b).norm())
        .fold(0.0f64, f64::max);
    assert!(max_err < 1e-12, "max amplitude error {max_err:.3e}");
}

#[test]
fn supersite_remaps_unfused_diagonal_batch_on_nonzero_offset_patch() {
    let mut c = Circuit::new(4, 0);
    c.add_gate(Gate::X, &[2]);
    c.add_gate(Gate::X, &[3]);
    let i = Complex64::new(0.0, 1.0);
    let mut diag = vec![ZERO; 16];
    diag[0] = ONE;
    diag[5] = i;
    diag[10] = -ONE;
    diag[15] = i;
    c.add_unitary(diag, &[2, 3]).unwrap();

    let opts = SuperSiteOptions::default()
        .with_max_bond_dim(16)
        .with_svd_epsilon(0.0);
    let mut ss = SuperSiteState::new(&[2, 2], opts).unwrap();
    ss.apply_circuit(&c).unwrap();
    let exported = ss.export_statevector().unwrap();
    assert!(
        (exported[12] - i).norm() < 1e-12,
        "expected amp[12] = 0+1i, got {:?}",
        exported[12]
    );
    assert_supersite_matches_statevector(&[2, 2], &c);
}

#[test]
fn supersite_remaps_all_batch_and_fused_gates_on_nonzero_offset_patch() {
    use crate::gates::{
        BatchPhaseData, BatchRzzData, DiagEntry, DiagonalBatchData, Multi2qData, MultiFusedData,
        MultiPauliRotData,
    };
    use smallvec::smallvec;

    // Build a circuit with gates confined to patch 1 (qubits 2..5, offset = 2),
    // exercising fused circuits and every embedded-qubit Gate variant directly.
    let mut c = Circuit::new(5, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Ry(0.4), &[1]);
    c.add_gate(Gate::H, &[2]);
    c.add_gate(Gate::Rx(0.7), &[3]);
    c.add_gate(Gate::Ry(-0.5), &[4]);
    c.add_gate(Gate::Cx, &[2, 3]);
    c.add_gate(Gate::Rzz(0.3), &[3, 4]);
    c.add_gate(Gate::Cz, &[2, 4]);

    // Pre-fused circuit passed into SuperSiteState::apply_circuit.
    let fused = fuse_circuit(&c, true);
    assert_supersite_matches_statevector(&[2, 3], &fused);

    // Direct test of every embedded-qubit Gate variant on patch 1 (offset = 2).
    let mut direct = Circuit::new(5, 0);
    direct.add_gate(Gate::H, &[2]);
    direct.add_gate(Gate::H, &[3]);
    direct.add_gate(Gate::H, &[4]);

    let rx = Gate::Rx(0.6).matrix_2x2();
    let ry = Gate::Ry(-0.8).matrix_2x2();
    direct.instructions.push(Instruction::Gate {
        gate: Gate::MultiFused(Box::new(MultiFusedData::new(vec![(2, rx), (4, ry)]))),
        targets: smallvec![2, 4],
    });

    direct.instructions.push(Instruction::Gate {
        gate: Gate::BatchPhase(Box::new(BatchPhaseData::new([
            (3, Complex64::from_polar(1.0, 0.45)),
            (4, Complex64::from_polar(1.0, -0.75)),
        ]))),
        targets: smallvec![2, 3, 4],
    });

    direct.instructions.push(Instruction::Gate {
        gate: Gate::BatchRzz(Box::new(BatchRzzData::new(vec![
            (2, 3, 0.35),
            (3, 4, -0.55),
        ]))),
        targets: smallvec![2, 3, 4],
    });

    direct.instructions.push(Instruction::Gate {
        gate: Gate::DiagonalBatch(Box::new(DiagonalBatchData::new(vec![
            DiagEntry::Phase1q {
                qubit: 2,
                d0: ONE,
                d1: Complex64::from_polar(1.0, 0.25),
            },
            DiagEntry::Phase2q {
                q0: 2,
                q1: 3,
                phase: Complex64::from_polar(1.0, 0.9),
            },
            DiagEntry::Parity2q {
                q0: 3,
                q1: 4,
                same: Complex64::from_polar(1.0, -0.2),
                diff: Complex64::from_polar(1.0, 0.2),
            },
        ]))),
        targets: smallvec![2, 3, 4],
    });

    let cx_mat = Gate::Cx.matrix_4x4();
    let rzz_mat = Gate::Rzz(0.5).matrix_4x4();
    direct.instructions.push(Instruction::Gate {
        gate: Gate::Multi2q(Box::new(Multi2qData::new(vec![
            (2, 3, cx_mat),
            (3, 4, rzz_mat),
        ]))),
        targets: smallvec![2, 3, 4],
    });

    direct.instructions.push(Instruction::Gate {
        gate: Gate::MultiPauliRot(Box::new(MultiPauliRotData {
            rotations: vec![
                ((1 << 2) | (1 << 3), (1 << 3) | (1 << 4), 0.4),
                (1 << 4, (1 << 2) | (1 << 4), -0.65),
            ],
        })),
        targets: smallvec![2, 3, 4],
    });

    direct.instructions.push(Instruction::Gate {
        gate: Gate::QftBlock {
            start: 2,
            num: 3,
            inverse: false,
            swaps: true,
            big_endian: false,
        },
        targets: smallvec![2, 3, 4],
    });

    assert_supersite_matches_statevector(&[2, 3], &direct);
}

#[test]
fn supersite_rejects_batch_gate_with_cross_patch_embedded_qubit() {
    use crate::gates::BatchPhaseData;
    use smallvec::smallvec;

    let mut c = Circuit::new(4, 0);
    c.instructions.push(Instruction::Gate {
        gate: Gate::BatchPhase(Box::new(BatchPhaseData::new([(
            1,
            Complex64::new(-1.0, 0.0),
        )]))),
        targets: smallvec![2],
    });

    let mut ss = SuperSiteState::new(&[2, 2], SuperSiteOptions::default()).unwrap();
    let err = ss.apply_circuit(&c).unwrap_err();
    assert!(matches!(err, PrismError::BackendUnsupported { .. }));
}
