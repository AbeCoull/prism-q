//! Oversize guards for the growth-path memory ceilings, configured per request
//! via `Limits`. Every rejection is decided before the growth allocation, so no
//! test allocates an oversize state.

use crate::common::caps;
use num_complex::Complex64;
use prism_q::gates::Gate;
use prism_q::{BackendKind, Circuit, Limits, simulate};

// Merge cap 8: a factored merge past 8 qubits rejects, and so does a stabilizer
// cluster merge past 8. MPS workspace cap 2^8 = 256 amplitudes. Sparse cap 6:
// the map may hold at most 64 entries. The statevector cap stays untouched:
// these ceilings must bind on their own.
const MERGE_CAP: usize = 8;
const SPARSE_ENTRY_CAP: usize = 1 << 6;

fn growth_limits() -> Limits {
    Limits::new()
        .max_factored_merge_qubits(8)
        .max_mps_workspace_qubits(8)
        .max_sparse_qubits(6)
        .max_stabilizer_cluster_qubits(8)
}

// Two independent blocks built by CX chains, then one bridging CX whose merge
// would need a dense block of `left + right` qubits.
fn bridged_blocks(left: usize, right: usize) -> Circuit {
    let n = left + right;
    let mut c = Circuit::new(n, 0);
    c.add_gate(Gate::H, &[0]);
    for q in 1..left {
        c.add_gate(Gate::Cx, &[q - 1, q]);
    }
    c.add_gate(Gate::H, &[left]);
    for q in left + 1..n {
        c.add_gate(Gate::Cx, &[q - 1, q]);
    }
    c.add_gate(Gate::Cx, &[left - 1, left]);
    c
}

// Brickwork of Ry layers and CX ladders: bond dimension doubles per brick
// until the cap, so the MPS workspace grows deterministically.
fn dense_entangler(n: usize, layers: usize) -> Circuit {
    let mut c = Circuit::new(n, 0);
    for layer in 0..layers {
        for q in 0..n {
            c.add_gate(Gate::Ry(0.3 + 0.1 * (layer * n + q) as f64), &[q]);
        }
        let offset = layer % 2;
        for q in (offset..n - 1).step_by(2) {
            c.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    c
}

fn h_wall(n: usize, hs: usize) -> Circuit {
    let mut c = Circuit::new(n, 0);
    for q in 0..hs {
        c.add_gate(Gate::H, &[q]);
    }
    c
}

#[test]
fn factored_merge_over_the_cap_is_rejected() {
    let circuit = bridged_blocks(5, 5);
    let err = simulate(&circuit)
        .backend(BackendKind::Factored)
        .limits(growth_limits())
        .seed(42)
        .run()
        .unwrap_err();
    caps::assert_cap_rejection(err, "factored");
}

#[test]
fn factored_merge_at_the_cap_still_runs() {
    let circuit = bridged_blocks(MERGE_CAP / 2, MERGE_CAP / 2);
    simulate(&circuit)
        .backend(BackendKind::Factored)
        .limits(growth_limits())
        .seed(42)
        .run()
        .expect("an at-cap merge must run");
}

#[test]
fn sparse_densifying_circuit_is_rejected() {
    // Seven branching gates plus a CX chain keep one connected component whose
    // support doubles to 128 entries, past the 64-entry cap.
    let mut circuit = h_wall(8, 7);
    for q in 1..8 {
        circuit.add_gate(Gate::Cx, &[q - 1, q]);
    }
    let err = simulate(&circuit)
        .backend(BackendKind::Sparse)
        .limits(growth_limits())
        .seed(42)
        .run()
        .unwrap_err();
    caps::assert_cap_rejection(err, "sparse");
}

#[test]
fn sparse_state_at_the_cap_still_runs() {
    let mut circuit = h_wall(8, 6);
    for q in 1..8 {
        circuit.add_gate(Gate::Cx, &[q - 1, q]);
    }
    let outcome = simulate(&circuit)
        .backend(BackendKind::Sparse)
        .limits(growth_limits())
        .seed(42)
        .run()
        .expect("an at-cap state must run");
    let probs = outcome.probabilities.expect("probabilities");
    let nonzero = probs.iter().filter(|&p| p > 0.0).count();
    assert_eq!(nonzero, SPARSE_ENTRY_CAP);
}

#[test]
fn mps_workspace_over_the_cap_is_rejected() {
    let circuit = dense_entangler(8, 6);
    let err = simulate(&circuit)
        .backend(BackendKind::Mps {
            max_bond_dim: 1 << 20,
        })
        .limits(growth_limits())
        .seed(42)
        .run()
        .unwrap_err();
    caps::assert_cap_rejection(err, "mps");
}

// The N-site path holds the assembled 4^n gate matrix and its reordered copy
// at peak, which is 2^(2n + 1) amplitudes for n = controls + 1. Four controls
// needs 2048 against the cap's 256; two controls needs 128 and fits.
fn wide_mcu(n: usize, num_controls: u8) -> Circuit {
    let mut c = Circuit::new(n, 0);
    let x = [
        [Complex64::new(0.0, 0.0), Complex64::new(1.0, 0.0)],
        [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
    ];
    let targets: Vec<usize> = (0..=num_controls as usize).collect();
    c.add_gate(Gate::mcu(x, num_controls), &targets);
    c
}

#[test]
fn mps_mcu_gate_matrix_over_the_cap_is_rejected() {
    let circuit = wide_mcu(8, 4);
    let err = simulate(&circuit)
        .backend(BackendKind::Mps {
            max_bond_dim: 1 << 20,
        })
        .limits(growth_limits())
        .seed(42)
        .run()
        .unwrap_err();
    caps::assert_cap_rejection(err, "mps");
}

#[test]
fn mps_narrow_mcu_still_runs() {
    let circuit = wide_mcu(8, 2);
    simulate(&circuit)
        .backend(BackendKind::Mps {
            max_bond_dim: 1 << 20,
        })
        .limits(growth_limits())
        .seed(42)
        .run()
        .expect("an MCU within the cap must run");
}

#[test]
fn stabilizer_cluster_merge_over_the_cap_is_rejected() {
    let circuit = bridged_blocks(5, 5);
    let err = simulate(&circuit)
        .backend(BackendKind::FactoredStabilizer)
        .limits(growth_limits())
        .seed(42)
        .run()
        .unwrap_err();
    caps::assert_cap_rejection(err, "factored-stabilizer");
}

#[test]
fn stabilizer_cluster_merge_at_the_cap_still_runs() {
    let circuit = bridged_blocks(MERGE_CAP / 2, MERGE_CAP / 2);
    simulate(&circuit)
        .backend(BackendKind::FactoredStabilizer)
        .limits(growth_limits())
        .seed(42)
        .run()
        .expect("an at-cap cluster merge must run");
}

#[test]
fn mps_low_bond_circuit_still_runs() {
    let circuit = bridged_blocks(2, 2);
    simulate(&circuit)
        .backend(BackendKind::Mps {
            max_bond_dim: 1 << 20,
        })
        .limits(growth_limits())
        .seed(42)
        .run()
        .expect("a low-bond circuit must run");
}
