//! Kani proofs and unit tests for resource-limit derivation, overflow guards, and layering.

use super::{
    Layers, Limit, LimitKnob, LimitSource, Limits, dense_qubits_for_budget, memory,
    stabilizer_cluster_qubits_for_budget, stabilizer_tableau_words,
};

fn check_dense_qubits_bound(budget: u64, bytes_per_basis_state: u64) {
    let q = dense_qubits_for_budget(budget, bytes_per_basis_state);
    assert!(q < usize::BITS as usize);
    let denom = bytes_per_basis_state.max(1);
    if budget < denom {
        assert_eq!(q, 0);
    } else {
        let used = (1u128 << q) * (denom as u128);
        assert!(used <= budget as u128);
        if q + 1 < usize::BITS as usize {
            let next = (1u128 << (q + 1)) * (denom as u128);
            assert!(next > budget as u128);
        }
    }
}

fn check_stabilizer_budget(budget: u64) {
    let q = stabilizer_cluster_qubits_for_budget(budget);
    let budget_words = u128::from(budget) / 8 / 2;
    assert!(q >= 1);
    if budget_words < stabilizer_tableau_words(1) {
        assert_eq!(q, 1);
    } else {
        assert!(stabilizer_tableau_words(q as u128) <= budget_words);
        let next = (q as u128) + 1;
        assert!(stabilizer_tableau_words(next) > budget_words);
    }
}

fn check_capped_allocation(num_qubits: usize, cap_val: usize) {
    let cap = Limit {
        value: cap_val,
        source: LimitSource::Request,
    };
    let res = memory::check_state_allocation("test", num_qubits, cap, LimitKnob::StatevectorQubits);
    let expected_ok = num_qubits < usize::BITS as usize && num_qubits <= cap_val;
    assert_eq!(res.is_ok(), expected_ok);

    let mut env = Limits::new();
    env.max_probability_qubits = Some(cap_val);
    let resolved = Layers::base(None, &env, None).finish();
    let len_res = memory::statevector_probability_len("test", num_qubits, &resolved);
    assert_eq!(len_res.is_ok(), expected_ok);
    if let Ok(len) = len_res {
        assert_eq!(len, 1usize << num_qubits);
    }
}

fn check_layers_invariants(
    budget: Option<u64>,
    sv_override: Option<usize>,
    dm_override: Option<usize>,
    tn_slices: Option<usize>,
    auto_mps_bond: Option<usize>,
) {
    let mut env = Limits::new();
    env.max_statevector_qubits = sv_override;
    env.max_density_matrix_qubits = dm_override;
    env.max_tn_slices = tn_slices;
    env.auto_mps_bond_dim = auto_mps_bond;
    let resolved = Layers::base(budget, &env, None).finish();

    let half = resolved.statevector_qubits.value / 2;
    assert!(resolved.density_matrix_qubits.value <= half);
    match dm_override {
        Some(cap) if cap <= half => assert_eq!(resolved.density_matrix_qubits.value, cap),
        _ => assert_eq!(resolved.density_matrix_qubits.value, half),
    }
    assert!(resolved.tn_slices.value >= 1);
    assert!(resolved.auto_mps_bond_dim.value >= 1);
}

#[cfg(kani)]
mod proofs {
    use super::*;

    #[kani::proof]
    fn limits_dense_qubits_for_budget_exact_bound() {
        const BPS: [u64; 7] = [0, 1, 8, 16, 24, 32, 48];
        let budget: u64 = kani::any();
        let idx: usize = kani::any();
        kani::assume(idx < BPS.len());
        check_dense_qubits_bound(budget, BPS[idx]);
    }

    #[kani::proof]
    #[kani::unwind(9)]
    fn limits_stabilizer_cluster_qubits_respects_budget() {
        let budget: u64 = kani::any();
        kani::assume(budget <= 1u64 << 14);
        check_stabilizer_budget(budget);
    }

    #[kani::proof]
    #[kani::unwind(16)]
    fn limits_capped_output_len_no_shift_overflow() {
        let num_qubits: usize = kani::any();
        let cap_val: usize = kani::any();
        kani::assume(num_qubits <= 128);
        kani::assume(cap_val <= 128);
        check_capped_allocation(num_qubits, cap_val);
    }

    #[kani::proof]
    #[kani::unwind(9)]
    fn limits_layers_finish_invariants() {
        let has_budget: bool = kani::any();
        let budget = if has_budget {
            let shift: u32 = kani::any();
            kani::assume(shift < 14);
            Some(1u64 << shift)
        } else {
            None
        };
        let sv_override = if kani::any() {
            let q: usize = kani::any();
            kani::assume(q <= 40);
            Some(q)
        } else {
            None
        };
        let dm_override = if kani::any() {
            let q: usize = kani::any();
            kani::assume(q <= 40);
            Some(q)
        } else {
            None
        };
        let tn_slices = if kani::any() {
            let s: usize = kani::any();
            kani::assume(s <= 16);
            Some(s)
        } else {
            None
        };
        let auto_mps_bond = if kani::any() {
            let b: usize = kani::any();
            kani::assume(b <= 16);
            Some(b)
        } else {
            None
        };
        check_layers_invariants(budget, sv_override, dm_override, tn_slices, auto_mps_bond);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limits_proof_invariants() {
        for bps in [0u64, 1, 8, 16, 24, 32, 48] {
            for budget in [0u64, 1, 7, 15, 16, 31, 32, 1024, 1 << 20, 1 << 34] {
                check_dense_qubits_bound(budget, bps);
            }
        }
        for budget in [0u64, 8, 16, 24, 64, 1024, 1 << 20, 1 << 30] {
            check_stabilizer_budget(budget);
        }
        for q in [0usize, 1, 10, 30, 63, 64, 100] {
            for cap in [0usize, 8, 30, 63, 64, 100] {
                check_capped_allocation(q, cap);
            }
        }
        for budget in [None, Some(0), Some(1 << 16), Some(1 << 30)] {
            for sv in [None, Some(0), Some(8), Some(20)] {
                for dm in [None, Some(0), Some(6), Some(30)] {
                    check_layers_invariants(budget, sv, dm, Some(0), Some(0));
                    check_layers_invariants(budget, sv, dm, None, Some(4));
                }
            }
        }
    }
}
