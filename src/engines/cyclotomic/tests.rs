use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

use num_complex::Complex64;

use crate::backend::Backend;
use crate::backend::statevector::StatevectorBackend;
use crate::circuit::builder::CircuitBuilder;
use crate::circuit::{Circuit, Instruction, smallvec};
use crate::error::PrismError;
use crate::gates::{Gate, McuData};
use crate::pauli::PauliTerm;

use super::field::{PRIMES, PrimeField};
use super::lower::{
    EncodedOp, GPU_TILE_HI_QUBITS, GPU_TILE_LO_QUBITS, GPU_TILE_QUBITS, lower_circuit,
    schedule_tiles,
};
use super::{
    CyclotomicOptions, check_clifford_t_equivalence, check_clifford_t_zero_support, run_host_state,
};

fn build_clifford_t_circuit(n: usize, depth: usize, seed: u64) -> Circuit {
    use rand::RngExt;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut b = CircuitBuilder::new(n);
    for q in 0..n {
        b.h(q);
    }
    for layer in 0..depth {
        for q in 0..n {
            match rng.random_range(0..9u8) {
                0 => {
                    b.h(q);
                }
                1 => {
                    b.t(q);
                }
                2 => {
                    b.tdg(q);
                }
                3 => {
                    b.s(q);
                }
                4 => {
                    b.sdg(q);
                }
                5 => {
                    b.x(q);
                }
                6 => {
                    b.y(q);
                }
                7 => {
                    b.z(q);
                }
                _ => {
                    b.sx(q);
                }
            }
        }
        let start = layer % 2;
        let mut q = start;
        while q + 1 < n {
            match rng.random_range(0..3u8) {
                0 => {
                    b.cx(q, q + 1);
                }
                1 => {
                    b.cz(q, q + 1);
                }
                _ => {
                    b.swap(q, q + 1);
                }
            }
            q += 2;
        }
    }
    b.build()
}

#[test]
fn prime_field_identities_hold_for_all_three_primes() {
    for idx in 0..PRIMES.len() {
        let f = PrimeField::for_index(idx);
        assert_eq!(f.p.wrapping_mul(f.p_inv_neg), u32::MAX);
        assert_eq!(f.decode_mont(f.mont_one), 1);
        assert_eq!(f.decode_mont(f.mont_mul(f.mont_one, f.mont_one)), 1);

        // w16^2 == w8, w8^2 == i, i^2 == -1, w8^8 == 1, w16^16 == 1.
        assert_eq!(f.mont_mul(f.w16, f.w16), f.w8);
        assert_eq!(f.mont_mul(f.w8, f.w8), f.imag);
        assert_eq!(f.mont_mul(f.imag, f.imag), f.neg(f.mont_one));
        assert_eq!(f.mont_mul(f.w8, f.w8_inv), f.mont_one);
        assert!(f.is_16th_root_of_unity(f.w16));
        assert!(f.is_16th_root_of_unity(f.w8));
        assert!(f.is_16th_root_of_unity(f.imag));
        assert!(!f.is_16th_root_of_unity(0));
        assert!(!f.is_16th_root_of_unity(f.to_mont(2)));

        // 2 * (1/sqrt(2))^2 == 1.
        let two = f.to_mont(2);
        let half = f.mont_mul(f.inv_sqrt2, f.inv_sqrt2);
        assert_eq!(f.mont_mul(two, half), f.mont_one);

        // SX^2 == X: sx_diag^2 + sx_off^2 == 0 and 2 * sx_diag * sx_off == 1.
        let d2 = f.mont_mul(f.sx_diag, f.sx_diag);
        let o2 = f.mont_mul(f.sx_off, f.sx_off);
        assert_eq!(f.add(d2, o2), 0);
        let prod = f.mont_mul(f.sx_diag, f.sx_off);
        assert_eq!(f.mont_mul(two, prod), f.mont_one);
    }
}

#[test]
fn host_zero_support_matches_statevector_on_all_supported_gates() {
    let mut b = CircuitBuilder::new(5);
    b.h(0)
        .t(0)
        .s(1)
        .x(2)
        .y(3)
        .z(4)
        .sx(1)
        .sxdg(2)
        .cx(0, 1)
        .cz(1, 2)
        .swap(2, 3)
        .rz(3.0 * FRAC_PI_4, 0)
        .p(-FRAC_PI_4, 1)
        .rx(FRAC_PI_2, 2)
        .ry(-FRAC_PI_2, 3)
        .rzz(FRAC_PI_4, 3, 4)
        .ccx(0, 1, 4)
        .tdg(4)
        .sdg(3)
        .h(2);
    let mut circuit = b.build();
    circuit.add_pauli_rotation(
        FRAC_PI_4,
        &[PauliTerm::x(0), PauliTerm::y(2), PauliTerm::z(4)],
    );
    circuit.instructions.push(Instruction::Gate {
        gate: Gate::Cu(Box::new(Gate::T.matrix_2x2())),
        targets: smallvec![1, 3],
    });
    circuit.instructions.push(Instruction::Gate {
        gate: Gate::Mcu(Box::new(McuData::new(Gate::Z.matrix_2x2(), 2))),
        targets: smallvec![0, 2, 3],
    });

    let mut sv = StatevectorBackend::new(42);
    sv.init(circuit.num_qubits, 0).unwrap();
    for inst in &circuit.instructions {
        sv.apply(inst).unwrap();
    }
    let amps = sv.export_statevector().unwrap();
    let expected_nonzero: Vec<bool> = amps.iter().map(|c| c.norm() > 1e-12).collect();
    let expected_count = expected_nonzero.iter().filter(|&&nz| nz).count() as u64;
    let queries: Vec<u64> = (0..amps.len() as u64).collect();

    let report = check_clifford_t_zero_support(
        &circuit,
        &queries,
        None,
        CyclotomicOptions::default().with_num_primes(2),
    )
    .unwrap();
    assert!(!report.used_gpu);
    assert_eq!(report.support_count, expected_count);
    assert_eq!(report.queried_nonzero, expected_nonzero);
    assert_eq!(report.forbidden_leak_count, 0);
    assert_eq!(report.first_forbidden_basis, None);

    // Equivalence against itself with exact phase across multiple basis probes.
    let eq = check_clifford_t_equivalence(
        &circuit,
        &circuit,
        CyclotomicOptions::default()
            .with_num_primes(3)
            .with_ignore_global_phase(false)
            .with_probe_inputs(4),
    )
    .unwrap();
    assert!(eq.equivalent);
    assert!(eq.exact_phase);
    assert_eq!(eq.mismatch_count, 0);
    assert_eq!(eq.first_mismatch_basis, None);
    assert_eq!(eq.probes_run, 4);
}

#[test]
fn equivalence_distinguishes_exact_global_phase_and_relative_phase() {
    // T = e^{i pi/8} Rz(pi/4): equivalent up to global phase, NOT exact phase.
    let mut lhs = CircuitBuilder::new(2);
    lhs.h(0).t(0).cx(0, 1);
    let lhs = lhs.build();

    let mut rhs = CircuitBuilder::new(2);
    rhs.h(0).rz(FRAC_PI_4, 0).cx(0, 1);
    let rhs = rhs.build();

    let up_to_phase = check_clifford_t_equivalence(
        &lhs,
        &rhs,
        CyclotomicOptions::default().with_probe_inputs(4),
    )
    .unwrap();
    assert!(up_to_phase.equivalent);
    assert!(!up_to_phase.exact_phase);

    let strict = check_clifford_t_equivalence(
        &lhs,
        &rhs,
        CyclotomicOptions::default().with_ignore_global_phase(false),
    )
    .unwrap();
    assert!(!strict.equivalent);
    assert_eq!(strict.first_mismatch_basis, Some(0));

    // Relative phase difference (I vs Z on q0): agrees on |00> (phase +1),
    // fails on |01> (phase -1) when probe_inputs >= 2!
    let id_c = CircuitBuilder::new(2).build();
    let mut z_c = CircuitBuilder::new(2);
    z_c.z(0);
    let z_c = z_c.build();

    let single_probe = check_clifford_t_equivalence(
        &id_c,
        &z_c,
        CyclotomicOptions::default().with_probe_inputs(1),
    )
    .unwrap();
    assert!(single_probe.equivalent);

    let multi_probe = check_clifford_t_equivalence(
        &id_c,
        &z_c,
        CyclotomicOptions::default().with_probe_inputs(2),
    )
    .unwrap();
    assert!(!multi_probe.equivalent);
    assert_eq!(multi_probe.first_mismatch_basis, Some(1));
}

#[test]
fn forbidden_syndrome_mask_detects_exact_leakage_and_clean_subspaces() {
    // GHZ_4 = (|0000> + |1111>) / sqrt(2): parity of adjacent bits is 0.
    // Bits (q0, q1) masked by 0b0011 are 0b00 or 0b11, never 0b01 or 0b10.
    // Zero state on q2, q3 when preparing Bell on (0, 1) has (x & 0b1100) == 0.
    let mut bell = CircuitBuilder::new(4);
    bell.h(0).cx(0, 1).t(1);
    let bell = bell.build();

    let clean = check_clifford_t_zero_support(
        &bell,
        &[0b0000, 0b0011, 0b0001],
        Some((0b1100, 0b0000)),
        CyclotomicOptions::default(),
    )
    .unwrap();
    assert_eq!(clean.support_count, 2);
    assert_eq!(clean.queried_nonzero, vec![true, true, false]);
    assert_eq!(clean.forbidden_leak_count, 0);
    assert_eq!(clean.first_forbidden_basis, None);

    // Adding H on q2 leaks into bit 2 (basis states 0b0100 and 0b0111).
    let mut leaky = CircuitBuilder::new(4);
    leaky.h(0).cx(0, 1).t(1).h(2);
    let leaky = leaky.build();

    let report = check_clifford_t_zero_support(
        &leaky,
        &[],
        Some((0b1100, 0b0000)),
        CyclotomicOptions::default(),
    )
    .unwrap();
    assert_eq!(report.support_count, 4);
    assert_eq!(report.forbidden_leak_count, 2);
    assert_eq!(report.first_forbidden_basis, Some(0b0100));
}

#[test]
fn dag_tile_schedule_preserves_exact_state_on_14q_clifford_t() {
    let circuit = build_clifford_t_circuit(14, 10, 42);
    let ops = lower_circuit(&circuit).unwrap();
    let tiles = schedule_tiles(circuit.num_qubits, &ops);
    assert!(!tiles.is_empty());

    let mut flat_from_tiles = Vec::new();
    for tile in &tiles {
        assert_eq!(tile.hi_qubits.len(), GPU_TILE_HI_QUBITS);
        for w in tile.hi_qubits.windows(2) {
            assert!(w[0] < w[1], "hi_qubits must be strictly sorted");
        }
        assert!(tile.hi_qubits[0] as usize >= GPU_TILE_LO_QUBITS);
        assert!((tile.hi_qubits[GPU_TILE_HI_QUBITS - 1] as usize) < circuit.num_qubits);
        for &op in &tile.ops {
            let (q0, q1) = op.qubits();
            assert!(q0 < GPU_TILE_LO_QUBITS || tile.hi_qubits.contains(&(q0 as u32)));
            if let Some(b) = q1 {
                assert!(b < GPU_TILE_LO_QUBITS || tile.hi_qubits.contains(&(b as u32)));
            }
            flat_from_tiles.push(op);
        }
    }
    assert_eq!(flat_from_tiles.len(), ops.len());

    let field = PrimeField::for_index(0);
    let enc_orig: Vec<EncodedOp> = ops
        .iter()
        .map(|&op| EncodedOp::encode(op, &field, |q| q as u32))
        .collect();
    let enc_sched: Vec<EncodedOp> = flat_from_tiles
        .iter()
        .map(|&op| EncodedOp::encode(op, &field, |q| q as u32))
        .collect();

    let mut s_orig = vec![0u32; 1 << circuit.num_qubits];
    let mut s_sched = vec![0u32; 1 << circuit.num_qubits];
    run_host_state(&mut s_orig, circuit.num_qubits, 0, &enc_orig, &field);
    run_host_state(&mut s_sched, circuit.num_qubits, 0, &enc_sched, &field);
    assert_eq!(s_orig, s_sched);
    const { assert!(GPU_TILE_QUBITS == 10) };

    for &(n, depth) in &[(24usize, 16usize), (26, 16), (28, 16)] {
        let wide = build_clifford_t_circuit(n, depth, 0xDEAD_BEEF);
        let wide_ops = lower_circuit(&wide).unwrap();
        let wide_tiles = schedule_tiles(n, &wide_ops);
        assert!(
            wide_tiles.len() <= 35,
            "unexpectedly high tile count for n={n} d={depth}: {}",
            wide_tiles.len()
        );
    }
}

#[test]
fn unsupported_gates_and_invalid_options_return_typed_errors() {
    let mut non_ct = CircuitBuilder::new(2);
    non_ct.rz(0.12345, 0);
    let non_ct = non_ct.build();
    let err = check_clifford_t_zero_support(&non_ct, &[], None, CyclotomicOptions::default())
        .unwrap_err();
    assert!(matches!(err, PrismError::BackendUnsupported { .. }));

    let mut rx_pi4 = CircuitBuilder::new(2);
    rx_pi4.rx(FRAC_PI_4, 0);
    let rx_pi4 = rx_pi4.build();
    assert!(matches!(
        check_clifford_t_zero_support(&rx_pi4, &[], None, CyclotomicOptions::default()),
        Err(PrismError::BackendUnsupported { .. })
    ));

    let mut measured = CircuitBuilder::new_with_classical(2, 1);
    measured.h(0).measure(0, 0);
    let measured = measured.build();
    assert!(matches!(
        check_clifford_t_zero_support(&measured, &[], None, CyclotomicOptions::default()),
        Err(PrismError::BackendUnsupported { .. })
    ));

    let ok = CircuitBuilder::new(2).h(0).build();
    assert!(matches!(
        check_clifford_t_zero_support(
            &ok,
            &[],
            None,
            CyclotomicOptions::default().with_num_primes(0)
        ),
        Err(PrismError::InvalidParameter { .. })
    ));
    assert!(matches!(
        check_clifford_t_zero_support(
            &ok,
            &[],
            None,
            CyclotomicOptions::default().with_num_primes(4)
        ),
        Err(PrismError::InvalidParameter { .. })
    ));
    assert!(matches!(
        check_clifford_t_zero_support(&ok, &[4], None, CyclotomicOptions::default()),
        Err(PrismError::InvalidParameter { .. })
    ));
    let other_width = CircuitBuilder::new(3).build();
    assert!(matches!(
        check_clifford_t_equivalence(&ok, &other_width, CyclotomicOptions::default()),
        Err(PrismError::InvalidParameter { .. })
    ));

    // Verify full 2*pi multiple of Rz / Rx is accepted without error.
    let mut full_turn = CircuitBuilder::new(1);
    full_turn.rz(2.0 * PI, 0).rx(2.0 * PI, 0).ry(PI, 0);
    let full_turn = full_turn.build();
    let r = check_clifford_t_zero_support(&full_turn, &[0, 1], None, CyclotomicOptions::default())
        .unwrap();
    assert_eq!(r.queried_nonzero, vec![false, true]);
    let _ = Complex64::new(0.0, 0.0);
}
