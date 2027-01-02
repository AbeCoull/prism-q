use super::*;
use crate::circuit::Circuit;
use crate::sim;

mod canonical_svd;
mod environments;
mod gates;
mod measure_observables;
mod multisym;
mod tebd_routing;
mod truncation;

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

fn chain_with_center(center: usize) -> MpsBackend {
    let mut b = MpsBackend::new(42, 4096);
    b.init(6, 1).unwrap();
    b.apply_instructions(&crate::circuits::brickwork_circuit(6, 6, 42).instructions)
        .unwrap();
    b.establish_center(center);
    b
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
