use super::TensorNetworkBackend;
use super::tci::{TciConfig, sample_tci};
use crate::backend::Backend;
use crate::backend::statevector::StatevectorBackend;
use crate::circuit::Circuit;
use crate::error::PrismError;
use crate::gates::Gate;
use crate::limits::Limits;
use crate::metadata::{Exactness, ResolvedBackend};
use crate::{BackendKind, simulate};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

fn brick_grid_circuit(rows: usize, cols: usize, depth: usize, seed: u64) -> Circuit {
    let n = rows * cols;
    let mut c = Circuit::new(n, 0);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    for d in 0..depth {
        for q in 0..n {
            let theta = rng.random::<f64>() * std::f64::consts::PI;
            let phi = rng.random::<f64>() * std::f64::consts::TAU;
            c.add_gate(Gate::Ry(theta), &[q]);
            c.add_gate(Gate::Rz(phi), &[q]);
        }
        let parity = d % 2;
        for r in 0..rows {
            for col in (parity..cols - 1).step_by(2) {
                c.add_gate(Gate::Cz, &[r * cols + col, r * cols + col + 1]);
            }
        }
        for r in (parity..rows - 1).step_by(2) {
            for col in 0..cols {
                c.add_gate(Gate::Cz, &[r * cols + col, (r + 1) * cols + col]);
            }
        }
    }
    for q in 0..n {
        c.add_gate(Gate::Ry(rng.random::<f64>() * std::f64::consts::PI), &[q]);
    }
    c
}

#[test]
fn tci_matches_statevector_distribution_on_2d_brick_grid() {
    let unmeasured = brick_grid_circuit(3, 4, 3, 42);
    let sv_probs = simulate(&unmeasured)
        .backend(BackendKind::Statevector)
        .seed(42)
        .run()
        .unwrap()
        .probabilities
        .unwrap()
        .to_vec();

    let mut circuit = unmeasured;
    circuit.measure_all();

    // Lower dense cap so TCI engages at 12q for `>= 200` shots.
    let limits = Limits::new().max_probability_qubits(8);
    let result = simulate(&circuit)
        .backend(BackendKind::TensorNetworkTci {
            max_bond_dim: 48,
            tolerance: 1e-4,
        })
        .limits(limits)
        .seed(42)
        .shots(20_000)
        .unwrap();

    assert_eq!(result.metadata.backend, ResolvedBackend::TensorNetwork);
    match result.metadata.exactness {
        Exactness::Approximate {
            fidelity_lower_bound: Some(f),
        } => assert!(f > 0.99, "expected high fidelity bound, got {f}"),
        other => panic!("expected Approximate with fidelity bound, got {other:?}"),
    }

    // Check single-qubit Z marginals against exact Statevector within sampling error.
    let n = circuit.num_qubits;
    let counts = result.counts();
    let total = counts.values().sum::<u64>() as f64;
    for q in 0..n {
        let mut exact_p1 = 0.0f64;
        for (idx, &p) in sv_probs.iter().enumerate() {
            if (idx >> q) & 1 == 1 {
                exact_p1 += p;
            }
        }
        let mut emp_p1 = 0.0f64;
        for (bits, &count) in &counts {
            if ((bits[q / 64] >> (q % 64)) & 1) == 1 {
                emp_p1 += count as f64;
            }
        }
        emp_p1 /= total;
        assert!(
            (emp_p1 - exact_p1).abs() < 0.025,
            "qubit {q} marginal mismatch: empirical={emp_p1:.4} exact={exact_p1:.4}"
        );
    }
}

#[test]
fn tci_needle_guard_rejects_hidden_basis_state_needle() {
    // Connect all 16 qubits in one block with CZ so independent-block splitting cannot
    // factor the register, while preparing a single computational-basis needle `|s*>`
    // (up to global sign) that random initial probes miss.
    let n = 16;
    let mut c = Circuit::new(n, 0);
    let secret: u16 = 0b1011_0010_0111_0100;
    for q in 0..n {
        if ((secret >> q) & 1) == 1 {
            c.add_gate(Gate::X, &[q]);
        }
    }
    for q in 0..(n - 1) {
        c.add_gate(Gate::Cz, &[q, q + 1]);
    }
    c.measure_all();

    let limits = Limits::new().max_probability_qubits(8);
    let err = simulate(&c)
        .backend(BackendKind::TensorNetworkTci {
            max_bond_dim: 16,
            tolerance: 1e-4,
        })
        .limits(limits)
        .seed(42)
        .shots(256)
        .unwrap_err();
    assert!(
        matches!(err, PrismError::IncompatibleBackend { ref backend, .. } if backend == "TensorNetworkTci"),
        "expected TensorNetworkTci needle-guard rejection, got {err:?}"
    );
}

#[test]
fn tci_needle_guard_rejects_rank_starved_entangled_grid() {
    let mut c = brick_grid_circuit(4, 4, 3, 99);
    c.measure_all();
    let limits = Limits::new().max_probability_qubits(8);
    let err = simulate(&c)
        .backend(BackendKind::TensorNetworkTci {
            max_bond_dim: 2,
            tolerance: 1e-4,
        })
        .limits(limits)
        .seed(42)
        .shots(256)
        .unwrap_err();
    assert!(
        matches!(err, PrismError::IncompatibleBackend { ref backend, .. } if backend == "TensorNetworkTci"),
        "expected TensorNetworkTci rejection on rank-starved grid, got {err:?}"
    );
}

#[test]
fn tci_validation_require_exact_and_auto_non_preemption() {
    let mut c = brick_grid_circuit(2, 3, 2, 7);
    c.measure_all();

    assert!(matches!(
        simulate(&c)
            .backend(BackendKind::TensorNetworkTci {
                max_bond_dim: 0,
                tolerance: 1e-4,
            })
            .seed(42)
            .shots(32),
        Err(PrismError::InvalidParameter { .. })
    ));
    assert!(matches!(
        simulate(&c)
            .backend(BackendKind::TensorNetworkTci {
                max_bond_dim: 16,
                tolerance: 0.0,
            })
            .seed(42)
            .shots(32),
        Err(PrismError::InvalidParameter { .. })
    ));
    assert!(matches!(
        simulate(&c)
            .backend(BackendKind::TensorNetworkTci {
                max_bond_dim: 16,
                tolerance: 1.0,
            })
            .seed(42)
            .shots(32),
        Err(PrismError::InvalidParameter { .. })
    ));

    assert!(matches!(
        simulate(&c)
            .backend(BackendKind::TensorNetworkTci {
                max_bond_dim: 16,
                tolerance: 1e-4,
            })
            .require_exact()
            .seed(42)
            .shots(32),
        Err(PrismError::IncompatibleBackend { ref backend, .. })
            if backend == "TensorNetworkTci"
    ));

    // Below TCI_MIN_SHOTS (200), above-cap sampling runs exact sequential TN sweep.
    let limits = Limits::new().max_probability_qubits(4);
    let small = simulate(&c)
        .backend(BackendKind::TensorNetworkTci {
            max_bond_dim: 16,
            tolerance: 1e-4,
        })
        .limits(limits)
        .seed(42)
        .shots(32)
        .unwrap();
    assert_eq!(small.counts().values().sum::<u64>(), 32);

    // Auto never selects TCI (uses exact or MPS routing on a shallow 30q grid).
    let mut wide = brick_grid_circuit(5, 6, 2, 42);
    wide.measure_all();
    let plan = simulate(&wide)
        .backend(BackendKind::Auto)
        .plan(crate::sim::Query::Shots(1000))
        .unwrap();
    assert_ne!(plan.backend, ResolvedBackend::TensorNetwork);
}

#[test]
fn tci_30q_shallow_2d_grid_passes_needle_guard_and_samples_high_shots() {
    let mut circuit = brick_grid_circuit(5, 6, 2, 0xDEAD_BEEF);
    circuit.measure_all();
    let limits = Limits::new().max_probability_qubits(16);
    let result = simulate(&circuit)
        .backend(BackendKind::TensorNetworkTci {
            max_bond_dim: 64,
            tolerance: 1e-4,
        })
        .limits(limits)
        .seed(42)
        .shots(1024)
        .unwrap();
    assert_eq!(result.metadata.backend, ResolvedBackend::TensorNetwork);
    assert_eq!(result.counts().values().sum::<u64>(), 1024);
    match result.metadata.exactness {
        Exactness::Approximate {
            fidelity_lower_bound: Some(f),
        } => assert!(f > 0.98, "30q TCI fidelity lower bound too low: {f}"),
        other => panic!("expected Approximate with fidelity bound, got {other:?}"),
    }
}

#[test]
fn direct_tci_core_matches_statevector_amplitudes_and_norm() {
    let circuit = brick_grid_circuit(3, 3, 2, 123);
    let mut sv = StatevectorBackend::new(42);
    sv.init(circuit.num_qubits, 0).unwrap();
    for inst in &circuit.instructions {
        sv.apply(inst).unwrap();
    }
    let mut tn = TensorNetworkBackend::new(42);
    tn.init(circuit.num_qubits, 0).unwrap();
    for inst in &circuit.instructions {
        tn.apply(inst).unwrap();
    }
    let (_samples, report) = sample_tci(
        &tn,
        TciConfig {
            max_bond_dim: 32,
            tolerance: 1e-4,
        },
        256,
        42,
    )
    .unwrap();
    assert!(
        (report.norm_sq - 1.0).abs() < 1e-3,
        "norm_sq={}",
        report.norm_sq
    );
    assert!(
        report.val_rel_err < 1e-3,
        "val_rel_err={}",
        report.val_rel_err
    );
    assert!(report.oracle_calls > 0);
    assert!(report.max_bond_used >= 1);
}
