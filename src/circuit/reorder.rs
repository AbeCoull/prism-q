//! Exact 1D path order recovery for MPS and MPO chains.
//!
//! Detects circuits whose two-qubit interaction graph (including optional two-qubit
//! noise channels) is a disjoint union of simple paths on permuted qubit indices,
//! and recovers the exact nearest-neighbor permutation in O(n + m) time. Already-1D
//! circuits and graphs with degree >= 3 or cycles abort immediately.

use crate::circuit::Instruction;
use crate::circuit::noise::NoiseModel;
use crate::gates::{DiagEntry, Gate};

/// Minimum register width for 1D linear order recovery.
pub(crate) const MIN_1D_REORDER_QUBITS: usize = 4;

/// Bijection mapping logical qubit indices to contiguous 1D chain sites such that
/// every two-qubit interaction has `|old_to_new[a] - old_to_new[b]| == 1`.
pub(crate) struct LinearOrder1d {
    pub(crate) old_to_new: Vec<usize>,
    pub(crate) new_to_old: Vec<usize>,
}

/// Recover an exact zero-excess-span 1D site order for `instructions` and optional
/// `noise`, returning `None` when the circuit is already nearest-neighbor 1D, has no
/// two-qubit interactions, contains unsupported wide operations, or is not isomorphic
/// to a disjoint union of paths.
pub(crate) fn recover_1d_order(
    num_qubits: usize,
    instructions: &[Instruction],
    noise: Option<&NoiseModel>,
) -> Option<LinearOrder1d> {
    if num_qubits < MIN_1D_REORDER_QUBITS || instructions.is_empty() {
        return None;
    }

    let mut nbr = vec![[usize::MAX; 2]; num_qubits];
    let mut deg = vec![0u8; num_qubits];
    let mut has_non_adjacent = false;
    let mut edge_count = 0usize;

    let mut add_edge = |a: usize, b: usize| -> bool {
        if a == b {
            return true;
        }
        if a >= num_qubits || b >= num_qubits {
            return false;
        }
        if a.abs_diff(b) != 1 {
            has_non_adjacent = true;
        }
        let da = deg[a] as usize;
        if nbr[a][..da].contains(&b) {
            return true;
        }
        let db = deg[b] as usize;
        if da == 2 || db == 2 {
            return false;
        }
        nbr[a][da] = b;
        deg[a] += 1;
        nbr[b][db] = a;
        deg[b] += 1;
        edge_count += 1;
        true
    };

    for inst in instructions {
        match inst {
            Instruction::Gate { gate, targets } => match gate {
                Gate::Id
                | Gate::X
                | Gate::Y
                | Gate::Z
                | Gate::H
                | Gate::S
                | Gate::Sdg
                | Gate::T
                | Gate::Tdg
                | Gate::SX
                | Gate::SXdg
                | Gate::Rx(_)
                | Gate::Ry(_)
                | Gate::Rz(_)
                | Gate::P(_)
                | Gate::Fused(_)
                | Gate::MultiFused(_) => {}
                Gate::Cx
                | Gate::Cz
                | Gate::Swap
                | Gate::Rzz(_)
                | Gate::Cu(_)
                | Gate::Fused2q(_) => {
                    if !add_edge(targets[0], targets[1]) {
                        return None;
                    }
                }
                Gate::BatchRzz(data) => {
                    for &(a, b, _) in data.edges() {
                        if !add_edge(a, b) {
                            return None;
                        }
                    }
                }
                Gate::Multi2q(data) => {
                    for &(a, b, _) in data.gates() {
                        if !add_edge(a, b) {
                            return None;
                        }
                    }
                }
                Gate::DiagonalBatch(data) => {
                    for entry in data.entries() {
                        if let DiagEntry::Phase2q { q0, q1, .. }
                        | DiagEntry::Parity2q { q0, q1, .. } = *entry
                            && !add_edge(q0, q1)
                        {
                            return None;
                        }
                    }
                }
                Gate::BatchPhase(data) => {
                    let ctrl = targets[0];
                    for &(q, _) in data.phases() {
                        if !add_edge(ctrl, q) {
                            return None;
                        }
                    }
                }
                Gate::PauliRot(_) | Gate::Mcu(_) => match targets.len() {
                    0 | 1 => {}
                    2 => {
                        if !add_edge(targets[0], targets[1]) {
                            return None;
                        }
                    }
                    _ => return None,
                },
                Gate::MultiPauliRot(data) => {
                    for &(xmask, zmask, _) in &data.rotations {
                        let mask = xmask | zmask;
                        let weight = mask.count_ones();
                        if weight == 2 {
                            let a = mask.trailing_zeros() as usize;
                            let b = (mask & (mask - 1)).trailing_zeros() as usize;
                            if !add_edge(a, b) {
                                return None;
                            }
                        } else if weight > 2 {
                            return None;
                        }
                    }
                }
                Gate::QftBlock { .. } | Gate::Unitary(_) => return None,
            },
            Instruction::Barrier { .. }
            | Instruction::Measure { .. }
            | Instruction::Reset { .. } => {}
            Instruction::Conditional { .. } | Instruction::Region(_) | Instruction::Save { .. } => {
                return None;
            }
        }
    }

    if let Some(nm) = noise {
        for ev in nm.after_gate.iter().flatten() {
            match ev.qubits.len() {
                0 | 1 => {}
                2 => {
                    if !add_edge(ev.qubits[0], ev.qubits[1]) {
                        return None;
                    }
                }
                _ => return None,
            }
        }
    }

    if !has_non_adjacent || edge_count == 0 || !deg.contains(&2) {
        return None;
    }

    let mut visited = vec![false; num_qubits];
    let mut new_to_old = Vec::with_capacity(num_qubits);

    for start in 0..num_qubits {
        if deg[start] != 1 || visited[start] {
            continue;
        }
        let mut prev = usize::MAX;
        let mut cur = start;
        loop {
            visited[cur] = true;
            new_to_old.push(cur);
            let d = deg[cur] as usize;
            let mut next = usize::MAX;
            for &cand in &nbr[cur][..d] {
                if cand != prev {
                    next = cand;
                    break;
                }
            }
            if next == usize::MAX || visited[next] {
                break;
            }
            prev = cur;
            cur = next;
        }
    }

    for (q, &d) in deg.iter().enumerate() {
        if d == 0 && !visited[q] {
            visited[q] = true;
            new_to_old.push(q);
        }
    }

    // Any remaining unvisited vertex belongs to a pure cycle, which cannot embed with span 1.
    if new_to_old.len() != num_qubits {
        return None;
    }

    let mut old_to_new = vec![0usize; num_qubits];
    for (site, &old_q) in new_to_old.iter().enumerate() {
        old_to_new[old_q] = site;
    }

    Some(LinearOrder1d {
        old_to_new,
        new_to_old,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::circuit::Circuit;

    #[test]
    fn already_1d_chain_returns_none() {
        let mut c = Circuit::new(12, 0);
        for q in 0..11 {
            c.add_gate(Gate::Cx, &[q, q + 1]);
        }
        assert!(recover_1d_order(c.num_qubits, &c.instructions, None).is_none());
    }

    #[test]
    fn permuted_1d_chain_recovers_zero_excess_span() {
        let perm = [5, 0, 9, 2, 7, 1, 8, 3, 6, 4];
        let mut c = Circuit::new(perm.len(), 0);
        for i in 0..(perm.len() - 1) {
            c.add_gate(Gate::Cx, &[perm[i], perm[i + 1]]);
        }
        let order = recover_1d_order(c.num_qubits, &c.instructions, None)
            .expect("permuted 1D path must recover");
        for i in 0..(perm.len() - 1) {
            let sa = order.old_to_new[perm[i]];
            let sb = order.old_to_new[perm[i + 1]];
            assert_eq!(sa.abs_diff(sb), 1);
        }
        for (site, &q) in order.new_to_old.iter().enumerate() {
            assert_eq!(order.old_to_new[q], site);
        }
    }

    #[test]
    fn ring_and_grid_reject_cleanly() {
        let mut ring = Circuit::new(8, 0);
        for q in 0..8 {
            ring.add_gate(Gate::Cx, &[q, (q + 1) % 8]);
        }
        assert!(recover_1d_order(ring.num_qubits, &ring.instructions, None).is_none());

        let mut star = Circuit::new(6, 0);
        star.add_gate(Gate::Cx, &[0, 1]);
        star.add_gate(Gate::Cx, &[0, 2]);
        star.add_gate(Gate::Cx, &[0, 3]);
        assert!(recover_1d_order(star.num_qubits, &star.instructions, None).is_none());
    }
}
