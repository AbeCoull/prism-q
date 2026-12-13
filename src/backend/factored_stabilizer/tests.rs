use crate::backend::Backend;
use crate::backend::factored_stabilizer::FactoredStabilizerBackend;
use crate::backend::stabilizer::StabilizerBackend;
use crate::circuit::Circuit;
use crate::gates::Gate;
use crate::pauli::PauliTerm;
use crate::test_support::{assert_probs_close, group_strings};

fn run_both(circuit: &Circuit, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let mut mono = StabilizerBackend::new(seed);
    mono.init(circuit.num_qubits, circuit.num_classical_bits)
        .unwrap();
    for inst in &circuit.instructions {
        mono.apply(inst).unwrap();
    }
    let mono_probs = mono.probabilities().unwrap();

    let mut fact = FactoredStabilizerBackend::new(seed);
    fact.init(circuit.num_qubits, circuit.num_classical_bits)
        .unwrap();
    for inst in &circuit.instructions {
        fact.apply(inst).unwrap();
    }
    let fact_probs = fact.probabilities().unwrap();

    (mono_probs, fact_probs)
}

fn run_vs_statevector(circuit: &Circuit, seed: u64) -> (Vec<f64>, Vec<f64>) {
    use crate::backend::statevector::StatevectorBackend;

    let mut sv = StatevectorBackend::new(seed);
    sv.init(circuit.num_qubits, circuit.num_classical_bits)
        .unwrap();
    let mut fact = FactoredStabilizerBackend::new(seed);
    fact.init(circuit.num_qubits, circuit.num_classical_bits)
        .unwrap();
    for inst in &circuit.instructions {
        sv.apply(inst).unwrap();
        fact.apply(inst).unwrap();
    }

    (sv.probabilities().unwrap(), fact.probabilities().unwrap())
}

#[test]
fn single_qubit_h() {
    let mut c = Circuit::new(1, 0);
    c.add_gate(Gate::H, &[0]);
    let (mono, fact) = run_both(&c, 42);
    assert_probs_close(&mono, &fact, 1e-12);
}

#[test]
fn bell_state() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    let (mono, fact) = run_both(&c, 42);
    assert_probs_close(&mono, &fact, 1e-12);
}

#[test]
fn ghz_3() {
    let mut c = Circuit::new(3, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Cx, &[1, 2]);
    let (mono, fact) = run_both(&c, 42);
    assert_probs_close(&mono, &fact, 1e-12);
}

#[test]
fn ghz_8() {
    let n = 8;
    let circ = crate::circuits::ghz_circuit(n);
    let (mono, fact) = run_both(&circ, 42);
    assert_probs_close(&mono, &fact, 1e-12);
}

#[test]
fn independent_bell_pairs() {
    let circ = crate::circuits::independent_bell_pairs(4);
    let (mono, fact) = run_both(&circ, 42);
    assert_probs_close(&mono, &fact, 1e-12);
}

#[test]
fn clifford_heavy_small() {
    let circ = crate::circuits::clifford_heavy_circuit(6, 5, 0xDEAD_BEEF);
    let (mono, fact) = run_both(&circ, 42);
    assert_probs_close(&mono, &fact, 1e-12);
}

#[test]
fn clifford_heavy_10q() {
    let circ = crate::circuits::clifford_heavy_circuit(10, 10, 0xDEAD_BEEF);
    let (mono, fact) = run_both(&circ, 42);
    assert_probs_close(&mono, &fact, 1e-12);
}

#[test]
fn local_blocks_4x4() {
    let circ = crate::circuits::local_clifford_blocks(4, 4, 5, 0xDEAD_BEEF);
    let (mono, fact) = run_both(&circ, 42);
    assert_probs_close(&mono, &fact, 1e-12);
}

#[test]
fn local_blocks_5x3() {
    let circ = crate::circuits::local_clifford_blocks(5, 3, 8, 0xDEAD_BEEF);
    let (mono, fact) = run_both(&circ, 42);
    assert_probs_close(&mono, &fact, 1e-12);
}

#[test]
fn all_clifford_gates() {
    let mut c = Circuit::new(4, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::S, &[1]);
    c.add_gate(Gate::Sdg, &[2]);
    c.add_gate(Gate::X, &[3]);
    c.add_gate(Gate::Y, &[0]);
    c.add_gate(Gate::Z, &[1]);
    c.add_gate(Gate::SX, &[2]);
    c.add_gate(Gate::SXdg, &[3]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Cz, &[2, 3]);
    c.add_gate(Gate::Swap, &[1, 2]);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::H, &[1]);
    c.add_gate(Gate::H, &[2]);
    c.add_gate(Gate::H, &[3]);
    c.add_gate(Gate::Cx, &[0, 3]);
    c.add_gate(Gate::Cz, &[1, 2]);
    let (mono, fact) = run_both(&c, 42);
    assert_probs_close(&mono, &fact, 1e-12);
}

#[test]
fn measurement_bell() {
    let mut c = Circuit::new(2, 2);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_measure(0, 0);
    c.add_measure(1, 1);

    let mut mono = StabilizerBackend::new(42);
    mono.init(2, 2).unwrap();
    for inst in &c.instructions {
        mono.apply(inst).unwrap();
    }

    let mut fact = FactoredStabilizerBackend::new(42);
    fact.init(2, 2).unwrap();
    for inst in &c.instructions {
        fact.apply(inst).unwrap();
    }

    assert_eq!(mono.classical_results(), fact.classical_results());
}

#[test]
fn measurement_ghz_all() {
    for seed in [42, 123, 999, 7777] {
        let n = 5;
        let mut c = Circuit::new(n, n);
        c.add_gate(Gate::H, &[0]);
        for q in 0..n - 1 {
            c.add_gate(Gate::Cx, &[q, q + 1]);
        }
        for q in 0..n {
            c.add_measure(q, q);
        }

        let mut mono = StabilizerBackend::new(seed);
        mono.init(n, n).unwrap();
        for inst in &c.instructions {
            mono.apply(inst).unwrap();
        }

        let mut fact = FactoredStabilizerBackend::new(seed);
        fact.init(n, n).unwrap();
        for inst in &c.instructions {
            fact.apply(inst).unwrap();
        }

        assert_eq!(
            mono.classical_results(),
            fact.classical_results(),
            "seed={}",
            seed
        );
    }
}

#[test]
fn split_after_bell_measure() {
    let mut fact = FactoredStabilizerBackend::new(42);
    fact.init(4, 2).unwrap();

    let mut c = Circuit::new(4, 2);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::H, &[2]);
    c.add_gate(Gate::Cx, &[2, 3]);
    c.add_measure(0, 0);
    c.add_measure(2, 1);

    for inst in &c.instructions {
        fact.apply(inst).unwrap();
    }

    let active_count = fact.subs.iter().filter(|s| s.is_some()).count();
    assert!(
        active_count >= 2,
        "expected split after measurement, got {} active sub-tableaux",
        active_count
    );
}

// One merged cluster, not two that were never merged: measuring either half of
// a Bell pair leaves a product state, so the cluster must factor back apart.
#[test]
fn split_after_measuring_a_merged_cluster() {
    let mut fact = FactoredStabilizerBackend::new(42);
    fact.init(2, 1).unwrap();

    let mut c = Circuit::new(2, 1);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_measure(0, 0);

    for inst in &c.instructions {
        fact.apply(inst).unwrap();
    }

    let active_count = fact.subs.iter().filter(|s| s.is_some()).count();
    assert_eq!(
        active_count, 2,
        "a measured Bell pair is a product state and must split, got {} active sub-tableaux",
        active_count
    );
}

// A collapsed GHZ chain factors into one cluster per qubit, past 64 components.
#[test]
fn split_into_more_than_64_components() {
    let n = 100;
    let mut fact = FactoredStabilizerBackend::new(42);
    fact.init(n, 1).unwrap();

    let mut c = Circuit::new(n, 1);
    c.add_gate(Gate::H, &[0]);
    for q in 0..n - 1 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    c.add_measure(0, 0);

    for inst in &c.instructions {
        fact.apply(inst).unwrap();
    }

    let active_count = fact.subs.iter().filter(|s| s.is_some()).count();
    assert_eq!(
        active_count, n,
        "a measured GHZ chain is a product state and must split per qubit, got {} active \
         sub-tableaux",
        active_count
    );
}

// The deterministic measurement branch reads destabilizer bits, so a
// measurement on a cluster whose gates ran after the last materialization
// must rebuild them first. State is |11>, so measuring q1 must read 1; stale
// destabilizers from the gate-only window read 0.
#[test]
fn deterministic_measure_after_gates_rebuilds_destabilizers() {
    let mut fact = FactoredStabilizerBackend::new(42);
    fact.init(2, 1).unwrap();

    let mut c = Circuit::new(2, 1);
    c.add_gate(Gate::X, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_measure(1, 0);

    for inst in &c.instructions {
        fact.apply(inst).unwrap();
    }

    assert!(
        fact.classical_results()[0],
        "measuring q1 of |11> must read 1"
    );
}

// A merge drops the destabilizer rows of both sides, so a deterministic
// measurement after a cross-cluster gate must rebuild them for the merged
// tableau.
#[test]
fn deterministic_measure_after_merge() {
    let mut fact = FactoredStabilizerBackend::new(42);
    fact.init(2, 3).unwrap();

    let mut c = Circuit::new(2, 3);
    c.add_gate(Gate::X, &[0]);
    c.add_measure(0, 0);
    c.add_measure(1, 1);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_measure(1, 2);

    for inst in &c.instructions {
        fact.apply(inst).unwrap();
    }

    let bits = fact.classical_results();
    assert!(bits[0], "measuring q0 of |1> must read 1");
    assert!(!bits[1], "measuring q1 of |0> must read 0");
    assert!(bits[2], "after CX(0,1) on |10>, measuring q1 must read 1");
}

#[test]
fn product_state_stays_factored() {
    let mut fact = FactoredStabilizerBackend::new(42);
    fact.init(4, 0).unwrap();

    let c = Circuit::new(4, 0);
    let mut c = c;
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::S, &[1]);
    c.add_gate(Gate::X, &[2]);
    c.add_gate(Gate::Y, &[3]);

    for inst in &c.instructions {
        fact.apply(inst).unwrap();
    }

    let active_count = fact.subs.iter().filter(|s| s.is_some()).count();
    assert_eq!(active_count, 4, "1q gates should not trigger merges");
}

#[test]
fn merge_then_probabilities() {
    let mut fact = FactoredStabilizerBackend::new(42);
    fact.init(4, 0).unwrap();

    let mut c = Circuit::new(4, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::H, &[2]);

    for inst in &c.instructions {
        fact.apply(inst).unwrap();
    }

    let active_count = fact.subs.iter().filter(|s| s.is_some()).count();
    assert_eq!(active_count, 3, "CX(0,1) merges q0,q1; q2,q3 stay separate");

    let probs = fact.probabilities().unwrap();
    assert_eq!(probs.len(), 16);

    let total: f64 = probs.iter().sum();
    assert!((total - 1.0).abs() < 1e-10);
}

#[test]
fn clifford_random_pairs_12q() {
    let circ = crate::circuits::clifford_random_pairs(12, 5, 0xDEAD_BEEF);
    let (mono, fact) = run_both(&circ, 42);
    assert_probs_close(&mono, &fact, 1e-12);
}

#[test]
fn diag_cz_only() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::H, &[1]);
    c.add_gate(Gate::Cz, &[0, 1]);
    let (mono, fact) = run_both(&c, 42);
    assert_probs_close(&mono, &fact, 1e-12);
}

#[test]
fn diag_swap_only() {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Swap, &[0, 1]);
    let (mono, fact) = run_both(&c, 42);
    assert_probs_close(&mono, &fact, 1e-12);
}

#[test]
fn diag_single_block_3q() {
    let circ = crate::circuits::local_clifford_blocks(1, 3, 8, 0xDEAD_BEEF);
    let (mono, fact) = run_both(&circ, 42);
    assert_probs_close(&mono, &fact, 1e-12);
}

#[test]
fn diag_two_blocks_3q() {
    let circ = crate::circuits::local_clifford_blocks(2, 3, 8, 0xDEAD_BEEF);
    let (mono, fact) = run_both(&circ, 42);
    assert_probs_close(&mono, &fact, 1e-12);
}

#[test]
fn diag_three_blocks_3q() {
    let circ = crate::circuits::local_clifford_blocks(3, 3, 8, 0xDEAD_BEEF);
    let (mono, fact) = run_both(&circ, 42);
    assert_probs_close(&mono, &fact, 1e-12);
}

#[test]
fn diag_four_blocks_3q() {
    let circ = crate::circuits::local_clifford_blocks(4, 3, 8, 0xDEAD_BEEF);
    let (mono, fact) = run_both(&circ, 42);
    assert_probs_close(&mono, &fact, 1e-12);
}

#[test]
fn diag_five_blocks_3q() {
    let circ = crate::circuits::local_clifford_blocks(5, 3, 8, 0xDEAD_BEEF);
    let (mono, fact) = run_both(&circ, 42);
    assert_probs_close(&mono, &fact, 1e-12);
}

// CZ and SWAP only, no CX: the pairwise CZs build three disjoint blocks,
// each SWAP bridges two of them, and the later CZs land inside the merged
// tableau on remapped local indices.
#[test]
fn diag_cz_swap_sequence() {
    let mut c = Circuit::new(6, 0);
    for q in 0..6 {
        c.add_gate(Gate::H, &[q]);
    }
    c.add_gate(Gate::Cz, &[0, 1]);
    c.add_gate(Gate::Cz, &[2, 3]);
    c.add_gate(Gate::Cz, &[4, 5]);
    c.add_gate(Gate::S, &[1]);
    c.add_gate(Gate::S, &[3]);
    c.add_gate(Gate::S, &[5]);
    c.add_gate(Gate::Swap, &[1, 2]);
    c.add_gate(Gate::Cz, &[0, 3]);
    c.add_gate(Gate::Swap, &[3, 4]);
    c.add_gate(Gate::Cz, &[2, 5]);
    for q in 0..6 {
        c.add_gate(Gate::H, &[q]);
    }
    let (sv, fact) = run_vs_statevector(&c, 42);
    assert_probs_close(&sv, &fact, 1e-12);
}

#[test]
fn diag_merge_via_cx() {
    let mut c = Circuit::new(4, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::H, &[2]);
    c.add_gate(Gate::Cx, &[2, 3]);
    c.add_gate(Gate::Cx, &[1, 2]);
    let (mono, fact) = run_both(&c, 42);
    assert_probs_close(&mono, &fact, 1e-12);
}

#[test]
fn diag_merge_via_swap() {
    let mut c = Circuit::new(4, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::H, &[2]);
    c.add_gate(Gate::Cx, &[2, 3]);
    c.add_gate(Gate::Swap, &[1, 2]);
    let (mono, fact) = run_both(&c, 42);
    assert_probs_close(&mono, &fact, 1e-12);
}

#[test]
fn diag_1q_then_merge() {
    let mut c = Circuit::new(4, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::S, &[1]);
    c.add_gate(Gate::Sdg, &[2]);
    c.add_gate(Gate::X, &[3]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Cx, &[2, 3]);
    c.add_gate(Gate::Cx, &[1, 2]);
    let (mono, fact) = run_both(&c, 42);
    assert_probs_close(&mono, &fact, 1e-12);
}

#[test]
fn diag_full_1q_merge_cz_swap() {
    let mut c = Circuit::new(4, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::S, &[1]);
    c.add_gate(Gate::Sdg, &[2]);
    c.add_gate(Gate::X, &[3]);
    c.add_gate(Gate::Y, &[0]);
    c.add_gate(Gate::Z, &[1]);
    c.add_gate(Gate::SX, &[2]);
    c.add_gate(Gate::SXdg, &[3]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Cz, &[2, 3]);
    c.add_gate(Gate::Swap, &[1, 2]);
    let (mono, fact) = run_both(&c, 42);
    assert_probs_close(&mono, &fact, 1e-12);
}

#[test]
fn diag_full_1q_merge_all_cx() {
    let mut c = Circuit::new(4, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::S, &[1]);
    c.add_gate(Gate::Sdg, &[2]);
    c.add_gate(Gate::X, &[3]);
    c.add_gate(Gate::Y, &[0]);
    c.add_gate(Gate::Z, &[1]);
    c.add_gate(Gate::SX, &[2]);
    c.add_gate(Gate::SXdg, &[3]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Cx, &[2, 3]);
    c.add_gate(Gate::Cx, &[1, 2]);
    let (mono, fact) = run_both(&c, 42);
    assert_probs_close(&mono, &fact, 1e-12);
}

#[test]
fn diag_post_merge_h() {
    let mut c = Circuit::new(4, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::S, &[1]);
    c.add_gate(Gate::Sdg, &[2]);
    c.add_gate(Gate::X, &[3]);
    c.add_gate(Gate::Y, &[0]);
    c.add_gate(Gate::Z, &[1]);
    c.add_gate(Gate::SX, &[2]);
    c.add_gate(Gate::SXdg, &[3]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Cz, &[2, 3]);
    c.add_gate(Gate::Swap, &[1, 2]);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::H, &[1]);
    c.add_gate(Gate::H, &[2]);
    c.add_gate(Gate::H, &[3]);
    let (mono, fact) = run_both(&c, 42);
    assert_probs_close(&mono, &fact, 1e-12);
}

#[test]
fn diag_post_merge_h_cx() {
    let mut c = Circuit::new(4, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::S, &[1]);
    c.add_gate(Gate::Sdg, &[2]);
    c.add_gate(Gate::X, &[3]);
    c.add_gate(Gate::Y, &[0]);
    c.add_gate(Gate::Z, &[1]);
    c.add_gate(Gate::SX, &[2]);
    c.add_gate(Gate::SXdg, &[3]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Cz, &[2, 3]);
    c.add_gate(Gate::Swap, &[1, 2]);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::H, &[1]);
    c.add_gate(Gate::H, &[2]);
    c.add_gate(Gate::H, &[3]);
    c.add_gate(Gate::Cx, &[0, 3]);
    let (mono, fact) = run_both(&c, 42);
    assert_probs_close(&mono, &fact, 1e-12);
}

// Three Bell blocks are joined into one tableau by a CX and a SWAP, then the
// H, CX and CZ tail runs entirely on the merged sub-tableau, where every
// target has been remapped to a local index by the merge.
#[test]
fn diag_post_merge_h_cx_cz() {
    let mut c = Circuit::new(6, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::H, &[2]);
    c.add_gate(Gate::Cx, &[2, 3]);
    c.add_gate(Gate::H, &[4]);
    c.add_gate(Gate::Cx, &[4, 5]);
    c.add_gate(Gate::Cx, &[1, 2]);
    c.add_gate(Gate::Swap, &[3, 4]);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::H, &[3]);
    c.add_gate(Gate::H, &[5]);
    c.add_gate(Gate::Cx, &[5, 0]);
    c.add_gate(Gate::Cz, &[1, 4]);
    c.add_gate(Gate::Cx, &[2, 5]);
    c.add_gate(Gate::Cz, &[0, 3]);
    let (sv, fact) = run_vs_statevector(&c, 42);
    assert_probs_close(&sv, &fact, 1e-12);
}

#[test]
fn diag_verify_via_statevector() {
    use crate::backend::statevector::StatevectorBackend;

    let mut c = Circuit::new(4, 0);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::S, &[1]);
    c.add_gate(Gate::Sdg, &[2]);
    c.add_gate(Gate::X, &[3]);
    c.add_gate(Gate::Y, &[0]);
    c.add_gate(Gate::Z, &[1]);
    c.add_gate(Gate::SX, &[2]);
    c.add_gate(Gate::SXdg, &[3]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Cz, &[2, 3]);
    c.add_gate(Gate::Swap, &[1, 2]);

    let mut sv = StatevectorBackend::new(42);
    sv.init(4, 0).unwrap();
    let mut fact = FactoredStabilizerBackend::new(42);
    fact.init(4, 0).unwrap();

    for (step, inst) in c.instructions.iter().enumerate() {
        sv.apply(inst).unwrap();
        fact.apply(inst).unwrap();

        let active_count = fact.subs.iter().filter(|s| s.is_some()).count();
        let total_qubits: usize = fact
            .subs
            .iter()
            .filter_map(|s| s.as_ref())
            .map(|s| s.n)
            .sum();
        if active_count == 1 && total_qubits == 4 {
            let sv_vec = sv.export_statevector().unwrap();
            let fact_vec = fact.export_statevector().unwrap();
            let mut differs = false;
            for i in 0..16 {
                if (sv_vec[i].re - fact_vec[i].re).abs() > 1e-10
                    || (sv_vec[i].im - fact_vec[i].im).abs() > 1e-10
                {
                    differs = true;
                    break;
                }
            }
            if differs {
                eprintln!("STATEVECTOR DIVERGES at step {} ({:?}):", step, inst);
                for i in 0..16 {
                    let s = sv_vec[i];
                    let f = fact_vec[i];
                    if s.norm() > 1e-12 || f.norm() > 1e-12 {
                        let diff = if (s.re - f.re).abs() > 1e-10 || (s.im - f.im).abs() > 1e-10 {
                            " DIFF"
                        } else {
                            ""
                        };
                        eprintln!(
                            "  |{:04b}⟩ sv={:.4}+{:.4}i  fact={:.4}+{:.4}i{}",
                            i, s.re, s.im, f.re, f.im, diff
                        );
                    }
                }
                panic!("Diverged at step {}", step);
            } else {
                eprintln!("Step {} ({:?}): statevectors match", step, inst);
            }
        } else {
            eprintln!(
                "Step {} ({:?}): {} subs, skipping sv compare",
                step, inst, active_count
            );
        }
    }
}

#[test]
fn non_clifford_rejected() {
    let mut fact = FactoredStabilizerBackend::new(42);
    fact.init(2, 0).unwrap();
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::T, &[0]);
    let result = fact.apply(&c.instructions[0]);
    assert!(result.is_err());
}

#[test]
fn par_path_128q_all_clifford_gates() {
    let n = 130;
    let mut c = Circuit::new(n, 0);
    for q in 0..n {
        c.add_gate(Gate::H, &[q]);
        c.add_gate(Gate::S, &[q]);
        c.add_gate(Gate::Sdg, &[q]);
        c.add_gate(Gate::X, &[q]);
        c.add_gate(Gate::Y, &[q]);
        c.add_gate(Gate::Z, &[q]);
        c.add_gate(Gate::SX, &[q]);
        c.add_gate(Gate::SXdg, &[q]);
    }
    for q in 0..n - 1 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    c.add_gate(Gate::Cz, &[0, n - 1]);
    c.add_gate(Gate::Swap, &[1, n - 2]);
    let mut mono = StabilizerBackend::new(42);
    expectations_on(&mut mono, &c, &[]);
    let observables = group_strings(&mono);
    let expected = mono.pauli_expectations(&observables).unwrap();
    let got = expectations_on(&mut FactoredStabilizerBackend::new(42), &c, &observables);
    assert_eq!(got, expected);
}

// Pins the interleaved-measure bench shape: a linear cluster state on qubits
// 1..n with qubit 0 re-attached as a leaf each round. The leaf measurement must
// split off only the leaf, leaving the chain one entangled cluster, so every
// round's measurement lands on the full cluster with gates applied since the
// last one.
#[test]
fn interleaved_leaf_measure_keeps_chain_entangled() {
    let n = 12;
    let rounds = 5;
    let mut fact = FactoredStabilizerBackend::new(42);
    fact.init(n, rounds).unwrap();

    let mut init = Circuit::new(n, rounds);
    for q in 1..n {
        init.add_gate(Gate::H, &[q]);
    }
    for q in 1..n - 1 {
        init.add_gate(Gate::Cz, &[q, q + 1]);
    }
    for inst in &init.instructions {
        fact.apply(inst).unwrap();
    }

    for round in 0..rounds {
        let mut layer = Circuit::new(n, rounds);
        for q in 0..n {
            layer.add_gate(Gate::S, &[q]);
        }
        layer.add_gate(Gate::H, &[0]);
        layer.add_gate(Gate::Cz, &[0, 1]);
        for inst in &layer.instructions {
            fact.apply(inst).unwrap();
        }

        let merged_count = fact.subs.iter().filter(|s| s.is_some()).count();
        assert_eq!(
            merged_count, 1,
            "round {}: expected one merged cluster before the measurement, got {}",
            round, merged_count
        );

        let mut measure = Circuit::new(n, rounds);
        measure.add_measure(0, round);
        fact.apply(&measure.instructions[0]).unwrap();

        let active_count = fact.subs.iter().filter(|s| s.is_some()).count();
        assert_eq!(
            active_count, 2,
            "round {}: the measured leaf must split off alone, got {} active sub-tableaux",
            round, active_count
        );
        let chain = fact.qubit_to_sub[1];
        assert_eq!(
            fact.subs[chain].as_ref().unwrap().n,
            n - 1,
            "round {}: the chain must stay one cluster of {} qubits",
            round,
            n - 1
        );
    }
}

fn expectations_on(
    backend: &mut dyn Backend,
    circuit: &Circuit,
    observables: &[Vec<PauliTerm>],
) -> Vec<f64> {
    backend
        .init(circuit.num_qubits, circuit.num_classical_bits)
        .unwrap();
    for inst in &circuit.instructions {
        backend.apply(inst).unwrap();
    }
    backend.pauli_expectations(observables).unwrap()
}

#[test]
fn pauli_expectations_multiply_across_clusters() {
    let circ = crate::circuits::independent_bell_pairs(2);
    let observables = vec![
        vec![],
        vec![PauliTerm::z(0)],
        vec![PauliTerm::z(0), PauliTerm::z(1)],
        vec![PauliTerm::z(0), PauliTerm::z(2)],
        vec![
            PauliTerm::z(0),
            PauliTerm::z(1),
            PauliTerm::z(2),
            PauliTerm::z(3),
        ],
        vec![
            PauliTerm::x(0),
            PauliTerm::x(1),
            PauliTerm::y(2),
            PauliTerm::y(3),
        ],
        vec![
            PauliTerm::y(0),
            PauliTerm::x(1),
            PauliTerm::x(2),
            PauliTerm::x(3),
        ],
    ];
    let got = expectations_on(&mut FactoredStabilizerBackend::new(42), &circ, &observables);
    assert_eq!(got, vec![1.0, 0.0, 1.0, 0.0, 1.0, -1.0, 0.0]);
    let mono = expectations_on(&mut StabilizerBackend::new(42), &circ, &observables);
    assert_eq!(got, mono);
}

#[test]
fn pauli_expectations_match_the_monolithic_tableau_after_merges() {
    use crate::pauli::PauliAxis;
    use rand::{RngExt, SeedableRng};
    let n = 10;
    let circ = crate::circuits::clifford_heavy_circuit(n, 6, 0xDEAD_BEEF);
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(9);
    let axes = [PauliAxis::X, PauliAxis::Y, PauliAxis::Z];
    let observables: Vec<Vec<PauliTerm>> = (0..40)
        .map(|_| {
            (0..n)
                .filter_map(|q| {
                    axes.get(rng.random_range(0..4))
                        .map(|&axis| PauliTerm::new(q, axis))
                })
                .collect()
        })
        .collect();
    let mut mono_backend = StabilizerBackend::new(42);
    expectations_on(&mut mono_backend, &circ, &[]);
    let mut observables = observables;
    observables.extend(group_strings(&mono_backend));
    let mono = mono_backend.pauli_expectations(&observables).unwrap();
    let fact = expectations_on(&mut FactoredStabilizerBackend::new(42), &circ, &observables);
    assert!(mono[40..].iter().all(|v| v.abs() == 1.0));
    assert!(mono[40..].contains(&-1.0));
    assert!(mono[..40].contains(&0.0));
    assert_eq!(fact, mono);
}

#[test]
fn pauli_expectations_follow_a_measurement_split() {
    let mut circ = Circuit::new(3, 1);
    circ.add_gate(Gate::H, &[0]);
    circ.add_gate(Gate::Cx, &[0, 1]);
    circ.add_gate(Gate::Cx, &[1, 2]);
    circ.add_measure(0, 0);
    circ.add_gate(Gate::H, &[2]);
    let observables = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::z(1)],
        vec![PauliTerm::x(2)],
        vec![PauliTerm::z(0), PauliTerm::z(1), PauliTerm::x(2)],
        vec![PauliTerm::z(2)],
    ];
    let mut fact = FactoredStabilizerBackend::new(42);
    let got = expectations_on(&mut fact, &circ, &observables);
    let sign = if fact.classical_results()[0] {
        -1.0
    } else {
        1.0
    };
    assert_eq!(got, vec![sign, sign, sign, sign, 0.0]);
}

// The bulk path groups gates into runs and hands each run to the word batcher,
// where the per-instruction path applies one gate at a time. A brick layer that
// places every CX collapses the register to one cluster, which is the only
// shape wide enough for the batcher to engage.
#[test]
fn bulk_gate_runs_match_the_per_instruction_path() {
    use crate::backend::Backend;

    let n = 300;
    let mut circuit = crate::circuits::clifford_heavy_circuit(n, 6, 42);
    circuit.num_classical_bits = n;
    for q in 0..n {
        circuit.add_measure(q, q);
    }

    let mut stepwise = FactoredStabilizerBackend::new(42);
    stepwise.init(n, n).unwrap();
    for instruction in &circuit.instructions {
        stepwise.apply(instruction).unwrap();
    }

    let mut bulk = FactoredStabilizerBackend::new(42);
    bulk.init(n, n).unwrap();
    bulk.apply_instructions(&circuit.instructions).unwrap();

    assert_eq!(
        stepwise.classical_results(),
        bulk.classical_results(),
        "bulk gate runs disagree with the per-instruction path"
    );
}

#[test]
fn shifted_bit_runs_match_the_bit_loop_across_word_boundaries() {
    use crate::backend::factored_stabilizer::{or_shifted_bits, position_runs};
    use rand::{RngExt, SeedableRng};
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(42);
    for _ in 0..200 {
        let src_n = rng.random_range(1..200usize);
        let other_n = rng.random_range(0..200usize);
        let mut merged: Vec<bool> = (0..src_n).map(|_| true).collect();
        merged.extend((0..other_n).map(|_| false));
        for i in (1..merged.len()).rev() {
            merged.swap(i, rng.random_range(0..=i));
        }
        let positions: Vec<usize> = merged
            .iter()
            .enumerate()
            .filter(|&(_, &mine)| mine)
            .map(|(pos, _)| pos)
            .collect();
        let src_nw = src_n.div_ceil(64);
        let dst_nw = (src_n + other_n).div_ceil(64);
        let src: Vec<u64> = (0..src_nw).map(|_| rng.random()).collect();

        let mut expected = vec![0u64; dst_nw];
        for (local, &merged) in positions.iter().enumerate() {
            if src[local / 64] >> (local % 64) & 1 != 0 {
                expected[merged / 64] |= 1 << (merged % 64);
            }
        }
        let mut got = vec![0u64; dst_nw];
        for &(start, len, shift) in &position_runs(&positions) {
            or_shifted_bits(&src, start, len, shift, &mut got);
        }
        assert_eq!(got, expected, "src_n={src_n} other_n={other_n}");
    }
}

fn row_bit(sub: &super::SubTableau, row: usize, axis: usize, q: usize) -> bool {
    sub.xz[row * sub.stride() + axis + q / 64] >> (q % 64) & 1 != 0
}

fn symplectic(sub: &super::SubTableau, a: usize, b: usize) -> bool {
    let nw = sub.num_words;
    let (ra, rb) = (a * sub.stride(), b * sub.stride());
    let mut parity = 0u32;
    for w in 0..nw {
        parity ^= (sub.xz[ra + w] & sub.xz[rb + nw + w]).count_ones()
            ^ (sub.xz[ra + nw + w] & sub.xz[rb + w]).count_ones();
    }
    parity & 1 == 1
}

// The invariant `Destabs::Reduced` names: destabilizer q is the unit Pauli on
// the axis opposite qubit q's pivot, stabilizer n + q is the only stabilizer
// set at that pivot, and the rows form a symplectic basis.
fn assert_reduced(sub: &super::SubTableau) {
    assert_eq!(sub.destabs, super::Destabs::Reduced);
    let n = sub.n;
    let nw = sub.num_words;
    for q in 0..n {
        let other = if row_bit(sub, q, nw, q) { nw } else { 0 };
        assert!(
            sub.is_unit_row(q, other, q),
            "destabilizer {q} is not a unit"
        );
        let pivot = nw - other;
        for r in n..2 * n {
            assert_eq!(
                row_bit(sub, r, pivot, q),
                r == n + q,
                "pivot of qubit {q} set in stabilizer row {r}"
            );
        }
    }
    for i in 0..n {
        for j in 0..n {
            assert!(
                !symplectic(sub, n + i, n + j),
                "stabilizers {i} and {j} anticommute"
            );
            assert_eq!(
                symplectic(sub, i, n + j),
                i == j,
                "destabilizer {i} against stabilizer {j}"
            );
        }
    }
}

// Components of a cluster by a fresh reduction of a copy followed by a union
// of every stabilizer row's support, the split check measurement used to run.
fn reference_components(sub: &super::SubTableau) -> usize {
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    let n = sub.n;
    let nw = sub.num_words;
    let mut xz = sub.xz.clone();
    let mut phase = sub.phase.clone();
    crate::backend::stabilizer::kernels::rowops::materialize_destabilizers(
        &mut xz, &mut phase, n, nw,
    );
    let mut parent: Vec<usize> = (0..n).collect();
    for r in n..2 * n {
        let mut first = None;
        for q in 0..n {
            let at = r * 2 * nw + q / 64;
            if (xz[at] | xz[at + nw]) >> (q % 64) & 1 == 0 {
                continue;
            }
            match first {
                None => first = Some(q),
                Some(f) => {
                    let (a, b) = (find(&mut parent, f), find(&mut parent, q));
                    parent[a] = b;
                }
            }
        }
    }
    (0..n).filter(|&q| find(&mut parent, q) == q).count()
}

fn random_clifford_with_measurements(n: usize, steps: usize, seed: u64) -> Circuit {
    use rand::{RngExt, SeedableRng};
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
    let one_q = [
        Gate::H,
        Gate::S,
        Gate::Sdg,
        Gate::SX,
        Gate::SXdg,
        Gate::X,
        Gate::Y,
        Gate::Z,
    ];
    let two_q = [Gate::Cx, Gate::Cz, Gate::Swap];
    let mut c = Circuit::new(n, steps);
    let mut bit = 0;
    for _ in 0..steps {
        let roll = rng.random_range(0..20);
        let a = rng.random_range(0..n);
        if roll < 8 {
            c.add_gate(one_q[rng.random_range(0..one_q.len())].clone(), &[a]);
        } else if roll < 15 {
            let mut b = rng.random_range(0..n);
            while b == a {
                b = rng.random_range(0..n);
            }
            c.add_gate(two_q[rng.random_range(0..two_q.len())].clone(), &[a, b]);
        } else if roll < 18 {
            c.add_measure(a, bit);
            bit += 1;
        } else {
            c.add_reset(a);
        }
    }
    c
}

// Measurement keeps every cluster reduced, collapses to the dense tableau's
// outcomes for the same seed, and leaves the measured cluster split into the
// components a fresh reduction finds.
#[test]
fn measurement_keeps_clusters_reduced_and_matches_the_dense_tableau() {
    use crate::circuit::Instruction;
    for (n, steps) in [(6usize, 300usize), (12, 600), (70, 1500), (150, 3000)] {
        for seed in 42..48u64 {
            let circuit = random_clifford_with_measurements(n, steps, seed);
            let mut mono = StabilizerBackend::new(seed);
            mono.init(n, circuit.num_classical_bits).unwrap();
            let mut fact = FactoredStabilizerBackend::new(seed);
            fact.init(n, circuit.num_classical_bits).unwrap();
            for inst in &circuit.instructions {
                let measured = match inst {
                    Instruction::Measure { qubit, .. } | Instruction::Reset { qubit } => {
                        Some(*qubit)
                    }
                    _ => None,
                };
                let before: Vec<usize> = measured
                    .map(|q| {
                        fact.subs[fact.qubit_to_sub[q]]
                            .as_ref()
                            .unwrap()
                            .qubits
                            .to_vec()
                    })
                    .unwrap_or_default();
                mono.apply(inst).unwrap();
                fact.apply(inst).unwrap();
                for &q in &before {
                    let sub = fact.subs[fact.qubit_to_sub[q]].as_ref().unwrap();
                    assert_reduced(sub);
                    assert_eq!(
                        reference_components(sub),
                        1,
                        "n={n} seed={seed}: the cluster of qubit {q} still factors"
                    );
                }
            }
            assert_eq!(
                mono.classical_results(),
                fact.classical_results(),
                "n={n} seed={seed}"
            );
            if n <= 12 {
                let (a, b) = (mono.probabilities().unwrap(), fact.probabilities().unwrap());
                assert_probs_close(&a, &b, 1e-12);
            }
            let observables: Vec<Vec<PauliTerm>> = (0..n.min(40))
                .map(|q| vec![PauliTerm::z(q), PauliTerm::x((q + 1) % n)])
                .chain((0..n.min(40)).map(|q| vec![PauliTerm::z(q)]))
                .collect();
            assert_eq!(
                mono.pauli_expectations(&observables).unwrap(),
                fact.pauli_expectations(&observables).unwrap(),
                "n={n} seed={seed}"
            );
        }
    }
}

// Measuring every qubit of one wide cluster, in either order and through the
// bulk path, matches the dense tableau and ends with one cluster per qubit.
#[test]
fn measure_all_on_one_wide_cluster_matches_the_dense_tableau() {
    for reverse in [false, true] {
        let n = 200;
        let mut circuit = crate::circuits::clifford_heavy_circuit(n, 8, 42);
        circuit.num_classical_bits = n;
        for i in 0..n {
            let q = if reverse { n - 1 - i } else { i };
            circuit.add_measure(q, i);
        }
        let mut mono = StabilizerBackend::new(42);
        mono.init(n, n).unwrap();
        for inst in &circuit.instructions {
            mono.apply(inst).unwrap();
        }
        let mut fact = FactoredStabilizerBackend::new(42);
        fact.init(n, n).unwrap();
        fact.apply_instructions(&circuit.instructions).unwrap();
        assert_eq!(mono.classical_results(), fact.classical_results());
        assert_eq!(fact.subs.iter().flatten().count(), n);
    }
}

#[test]
fn bit_runs_match_the_bit_loop_across_word_boundaries() {
    use crate::backend::factored_stabilizer::{consecutive_runs, or_bit_run};
    use rand::{RngExt, SeedableRng};
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(42);
    for _ in 0..200 {
        let n = rng.random_range(1..300usize);
        let src: Vec<u64> = (0..n.div_ceil(64)).map(|_| rng.random()).collect();
        let keep: Vec<usize> = (0..n).filter(|_| rng.random_bool(0.7)).collect();
        let mut expected = vec![0u64; keep.len().div_ceil(64).max(1)];
        for (to, &from) in keep.iter().enumerate() {
            if src[from / 64] >> (from % 64) & 1 != 0 {
                expected[to / 64] |= 1 << (to % 64);
            }
        }
        let mut got = vec![0u64; expected.len()];
        for &(start, len, to) in &consecutive_runs(&keep) {
            or_bit_run(&src, start, len, &mut got, to);
        }
        assert_eq!(got, expected, "n={n}");
    }
}

// A reduced tableau for the state stabilized by Y0 Z1 and X0 Y1, pivots Z on
// qubit 0 and X on qubit 1. The qubit-0 stabilizer also carries X on qubit 0,
// the pivot shape no reduction produces but pivot exchanges can, so measuring
// qubit 0 moves its pivot inside its own row.
#[test]
fn measurement_moves_a_pivot_inside_its_own_row() {
    let words = vec![1, 0, 0, 2, 1, 3, 3, 2, 0, 0];
    let phases = vec![false; 5];
    for order in [[0usize, 1], [1, 0]] {
        for seed in 42..50u64 {
            let mut mono = StabilizerBackend::new(seed);
            mono.init_from_tableau(2, words.clone(), phases.clone(), 2)
                .unwrap();
            let mut fact = FactoredStabilizerBackend::new(seed);
            fact.init_from_tableau(2, words.clone(), phases.clone(), 2)
                .unwrap();
            fact.subs[0].as_mut().unwrap().destabs = super::Destabs::Reduced;
            assert_reduced(fact.subs[0].as_ref().unwrap());
            for (bit, &q) in order.iter().enumerate() {
                let mut c = Circuit::new(2, 2);
                c.add_measure(q, bit);
                mono.apply(&c.instructions[0]).unwrap();
                fact.apply(&c.instructions[0]).unwrap();
                for sub in fact.subs.iter().flatten() {
                    assert_reduced(sub);
                }
            }
            assert_eq!(mono.classical_results(), fact.classical_results());
            assert_probs_close(
                &mono.probabilities().unwrap(),
                &fact.probabilities().unwrap(),
                1e-12,
            );
        }
    }
}

// A register split into many clusters by mid-circuit measurements, cut along
// random subsystems: the per-cluster ranks sum to the dense tableau's.
#[test]
fn entanglement_entropy_matches_the_dense_tableau_across_many_clusters() {
    use rand::{RngExt, SeedableRng};
    let n = 90;
    let circuit = random_clifford_with_measurements(n, 1500, 42);
    let mut mono = StabilizerBackend::new(42);
    mono.init(n, circuit.num_classical_bits).unwrap();
    let mut fact = FactoredStabilizerBackend::new(42);
    fact.init(n, circuit.num_classical_bits).unwrap();
    for inst in &circuit.instructions {
        mono.apply(inst).unwrap();
        fact.apply(inst).unwrap();
    }
    assert!(fact.subs.iter().flatten().count() > 10);
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(42);
    for _ in 0..50 {
        let mut subsystem: Vec<usize> = (0..n).filter(|_| rng.random_bool(0.4)).collect();
        if subsystem.is_empty() {
            subsystem.push(0);
        }
        for i in (1..subsystem.len()).rev() {
            subsystem.swap(i, rng.random_range(0..=i));
        }
        assert_eq!(
            fact.entanglement_entropy(&subsystem).unwrap(),
            mono.entanglement_entropy(&subsystem).unwrap(),
            "subsystem {subsystem:?}"
        );
    }
}

#[test]
fn block_probabilities_declined_at_64_qubits() {
    let mut c = Circuit::new(64, 0);
    for q in 0..64 {
        c.add_gate(Gate::H, &[q]);
    }
    let mut fact = FactoredStabilizerBackend::new(42);
    fact.init(64, 0).unwrap();
    for inst in &c.instructions {
        fact.apply(inst).unwrap();
    }
    assert!(fact.block_probabilities().is_none());
}

#[test]
fn interleaved_wide_cluster_gates_buffer_per_cluster_and_match_stabilizer() {
    use rand::{RngExt, SeedableRng};

    // Two disjoint 200-qubit clusters (num_words = 4 >= MIN_WORDS_FOR_BATCH)
    // with interleaved single-cluster gates, a barrier, a mid-stream cross-cluster
    // merge on a subset, and terminal measurements.
    let cluster_w = 200;
    let n = 2 * cluster_w;
    let mut c = Circuit::new(n, n);
    // Entangle each cluster independently so both reach num_words == 4.
    for block in 0..2 {
        let base = block * cluster_w;
        c.add_gate(Gate::H, &[base]);
        for q in 0..cluster_w - 1 {
            c.add_gate(Gate::Cx, &[base + q, base + q + 1]);
        }
    }

    let one_q = [
        Gate::H,
        Gate::S,
        Gate::Sdg,
        Gate::SX,
        Gate::SXdg,
        Gate::X,
        Gate::Y,
        Gate::Z,
    ];
    let two_q = [Gate::Cx, Gate::Cz, Gate::Swap];
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(0xBEEF);

    // Strictly alternate gates between cluster 0 and cluster 1 so the old
    // single-run loop would flush on every instruction.
    for step in 0..600 {
        let base = (step % 2) * cluster_w;
        let a = base + rng.random_range(0..cluster_w);
        if rng.random_bool(0.5) {
            c.add_gate(one_q[rng.random_range(0..one_q.len())].clone(), &[a]);
        } else {
            let mut b = base + rng.random_range(0..cluster_w);
            while b == a {
                b = base + rng.random_range(0..cluster_w);
            }
            c.add_gate(two_q[rng.random_range(0..two_q.len())].clone(), &[a, b]);
        }
        if step == 300 {
            c.add_barrier(&(0..n).collect::<Vec<_>>());
        }
    }

    // Compare measurement-free state before measurements via Pauli expectations.
    let observables: Vec<Vec<PauliTerm>> = (0..40)
        .map(|i| vec![PauliTerm::z(i * 9 % n), PauliTerm::x((i * 17 + 3) % n)])
        .collect();

    let mut mono = StabilizerBackend::new(42);
    mono.init(n, n).unwrap();
    mono.apply_instructions(&c.instructions).unwrap();

    let mut fact = FactoredStabilizerBackend::new(42);
    fact.init(n, n).unwrap();
    fact.apply_instructions(&c.instructions).unwrap();

    assert_eq!(fact.subs.iter().flatten().count(), 2);
    assert_eq!(
        fact.pauli_expectations(&observables).unwrap(),
        mono.pauli_expectations(&observables).unwrap()
    );

    // Now add terminal measurements across all 400 qubits and compare outcomes.
    for q in 0..n {
        c.add_measure(q, q);
    }
    let mut mono_m = StabilizerBackend::new(42);
    mono_m.init(n, n).unwrap();
    mono_m.apply_instructions(&c.instructions).unwrap();

    let mut fact_m = FactoredStabilizerBackend::new(42);
    fact_m.init(n, n).unwrap();
    fact_m.apply_instructions(&c.instructions).unwrap();

    assert_eq!(mono_m.classical_results(), fact_m.classical_results());
    assert_eq!(fact_m.subs.iter().flatten().count(), n);
    for sub in fact_m.subs.iter().flatten() {
        assert_reduced(sub);
    }
}

#[test]
fn lazy_destabilizers_apply_only_to_measurement_free_streams() {
    let n = 12;
    let gates_only = crate::circuits::clifford_heavy_circuit(n, 6, 42);

    // 1. Measurement-free stream via apply_instructions skips destabilizer updates.
    let mut fact_free = FactoredStabilizerBackend::new(42);
    fact_free.init(n, 0).unwrap();
    fact_free
        .apply_instructions(&gates_only.instructions)
        .unwrap();
    assert!(
        fact_free
            .subs
            .iter()
            .flatten()
            .any(|sub| sub.destabs == super::Destabs::Stale),
        "measurement-free apply_instructions should run in lazy destabilizer mode"
    );

    let mut mono_free = StabilizerBackend::new(42);
    mono_free.init(n, 0).unwrap();
    mono_free
        .apply_instructions(&gates_only.instructions)
        .unwrap();
    assert_probs_close(
        &fact_free.probabilities().unwrap(),
        &mono_free.probabilities().unwrap(),
        1e-12,
    );

    // 2. Stream with measurements stays eager (never stale) on gates and matches Stabilizer.
    let mut with_meas = gates_only.clone();
    with_meas.num_classical_bits = 4;
    with_meas.add_measure(0, 0);
    with_meas.add_measure(1, 1);
    with_meas.add_gate(Gate::H, &[2]);
    with_meas.add_gate(Gate::Cx, &[2, 3]);
    with_meas.add_measure(2, 2);
    with_meas.add_gate(Gate::H, &[4]);
    with_meas.add_gate(Gate::Cx, &[4, 5]);

    let mut fact_meas = FactoredStabilizerBackend::new(42);
    fact_meas.init(n, 4).unwrap();
    fact_meas
        .apply_instructions(&with_meas.instructions)
        .unwrap();
    for sub in fact_meas.subs.iter().flatten() {
        assert_ne!(
            sub.destabs,
            super::Destabs::Stale,
            "measuring stream must not leave clusters with stale destabilizers"
        );
    }

    let mut mono_meas = StabilizerBackend::new(42);
    mono_meas.init(n, 4).unwrap();
    mono_meas
        .apply_instructions(&with_meas.instructions)
        .unwrap();
    assert_eq!(fact_meas.classical_results(), mono_meas.classical_results());
    assert_probs_close(
        &fact_meas.probabilities().unwrap(),
        &mono_meas.probabilities().unwrap(),
        1e-12,
    );

    // 3. Explicit lazy mode via apply() stays stale on gates until first measurement.
    let mut lazy_step = FactoredStabilizerBackend::new(42).with_lazy_destab();
    lazy_step.init(4, 2).unwrap();
    let mut c = Circuit::new(4, 2);
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Cx, &[1, 2]);
    for inst in &c.instructions {
        lazy_step.apply(inst).unwrap();
    }
    let ss0 = lazy_step.qubit_to_sub[0];
    assert_eq!(
        lazy_step.subs[ss0].as_ref().unwrap().destabs,
        super::Destabs::Stale
    );

    // Measuring clears lazy mode so subsequent gates stay Live.
    let mut m_circ = Circuit::new(4, 2);
    m_circ.add_measure(0, 0);
    m_circ.add_gate(Gate::H, &[1]);
    m_circ.add_gate(Gate::Cx, &[1, 3]);
    for inst in &m_circ.instructions {
        lazy_step.apply(inst).unwrap();
    }
    let ss1 = lazy_step.qubit_to_sub[1];
    assert_eq!(
        lazy_step.subs[ss1].as_ref().unwrap().destabs,
        super::Destabs::Live
    );
}

#[test]
fn batched_consecutive_measurements_and_conditionals_split_accurately() {
    use crate::circuit::{ClassicalCondition, Instruction, smallvec};

    // Build two 12-qubit cluster chains, measure runs of consecutive qubits
    // interrupted by a conditional gate and an intermediate gate, then finish
    // with a terminal measurement run.
    let n = 24;
    let mut c = Circuit::new(n, n);
    for base in [0usize, 12] {
        for q in base..base + 12 {
            c.add_gate(Gate::H, &[q]);
        }
        for q in base..base + 11 {
            c.add_gate(Gate::Cz, &[q, q + 1]);
        }
    }

    // Consecutive run of measurements cutting both chains in half.
    c.add_measure(5, 0);
    c.add_measure(6, 1);
    c.add_measure(17, 2);
    c.add_measure(18, 3);
    c.add_reset(5);
    c.add_reset(17);

    // Classical conditional breaks the measurement batch and acts on the split pieces.
    c.instructions.push(Instruction::Conditional {
        condition: ClassicalCondition::BitIsOne(0),
        gate: Gate::X,
        targets: smallvec![4],
    });
    c.instructions.push(Instruction::Conditional {
        condition: ClassicalCondition::BitIsOne(2),
        gate: Gate::Cx,
        targets: smallvec![16, 19],
    });

    // Another consecutive measurement batch, followed by a terminal run.
    c.add_measure(4, 4);
    c.add_measure(7, 5);
    c.add_gate(Gate::S, &[0]);
    c.add_gate(Gate::Cz, &[0, 2]);
    c.add_measure(19, 6);
    c.add_measure(20, 7);

    for seed in 42..50u64 {
        let mut mono = StabilizerBackend::new(seed);
        mono.init(n, n).unwrap();
        mono.apply_instructions(&c.instructions).unwrap();

        let mut fact = FactoredStabilizerBackend::new(seed);
        fact.init(n, n).unwrap();
        fact.apply_instructions(&c.instructions).unwrap();

        assert_eq!(
            mono.classical_results(),
            fact.classical_results(),
            "seed {seed}"
        );
        for sub in fact.subs.iter().flatten() {
            assert_eq!(
                reference_components(sub),
                1,
                "seed {seed}: cluster {:?} still factors after batched measurement split",
                sub.qubits
            );
        }
        let observables: Vec<Vec<PauliTerm>> = (0..n)
            .map(|q| vec![PauliTerm::z(q)])
            .chain((0..n - 1).map(|q| vec![PauliTerm::x(q), PauliTerm::z(q + 1)]))
            .collect();
        assert_eq!(
            mono.pauli_expectations(&observables).unwrap(),
            fact.pauli_expectations(&observables).unwrap(),
            "seed {seed}"
        );
    }

    // Wide GHZ-256 terminal measure-all exercises measure_live + split_all_diagonal.
    let ghz_n = 256;
    let mut ghz = crate::circuits::ghz_circuit(ghz_n);
    ghz.num_classical_bits = ghz_n;
    for q in 0..ghz_n {
        ghz.add_measure(q, q);
    }
    let mut mono_ghz = StabilizerBackend::new(42);
    mono_ghz.init(ghz_n, ghz_n).unwrap();
    mono_ghz.apply_instructions(&ghz.instructions).unwrap();

    let mut fact_ghz = FactoredStabilizerBackend::new(42);
    fact_ghz.init(ghz_n, ghz_n).unwrap();
    fact_ghz.apply_instructions(&ghz.instructions).unwrap();

    assert_eq!(mono_ghz.classical_results(), fact_ghz.classical_results());
    assert_eq!(fact_ghz.subs.iter().flatten().count(), ghz_n);
    for sub in fact_ghz.subs.iter().flatten() {
        assert_reduced(sub);
    }
}
