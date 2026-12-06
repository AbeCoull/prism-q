//! Phase lookup tables shared by CPU and GPU batched diagonal gate kernels.

use num_complex::Complex64;
use smallvec::SmallVec;

use super::{BatchPhaseData, BatchRzzData, DiagEntry, DiagonalBatchData};

pub(crate) const BATCH_PHASE_GROUP_SIZE: usize = 10;
pub(crate) const BATCH_PHASE_TABLE_SIZE: usize = 1024;
pub(crate) const MAX_BATCH_PHASE_GROUPS: usize = 4;

pub(crate) const BATCH_RZZ_GROUP_SIZE: usize = 8;
pub(crate) const BATCH_RZZ_TABLE_SIZE: usize = 256;
pub(crate) const MAX_BATCH_RZZ_GROUPS: usize = 4;

const _: () = assert!(
    MAX_BATCH_PHASE_GROUPS * BATCH_PHASE_GROUP_SIZE == BatchPhaseData::MAX_PHASES
        && MAX_BATCH_RZZ_GROUPS * BATCH_RZZ_GROUP_SIZE == BatchRzzData::MAX_EDGES,
    "fusion splits these runs against the gate-level cap, which must match the table shape"
);

pub(crate) const DIAG_BATCH_MAX_QUBITS_PER_GROUP: usize = DiagonalBatchData::MAX_QUBITS_PER_GROUP;
pub(crate) const DIAG_BATCH_TABLE_SIZE: usize = 1 << DIAG_BATCH_MAX_QUBITS_PER_GROUP;
pub(crate) const MAX_DIAG_BATCH_GROUPS: usize = DiagonalBatchData::MAX_GROUPS;

const ONE: Complex64 = Complex64::new(1.0, 0.0);

#[derive(Clone, Copy)]
pub(crate) struct BatchRzzGroup {
    pub(crate) table: [Complex64; BATCH_RZZ_TABLE_SIZE],
    pub(crate) q0s: [usize; BATCH_RZZ_GROUP_SIZE],
    pub(crate) q1s: [usize; BATCH_RZZ_GROUP_SIZE],
    pub(crate) len: usize,
}

impl BatchRzzGroup {
    pub(crate) const EMPTY: Self = Self {
        table: [ONE; BATCH_RZZ_TABLE_SIZE],
        q0s: [0; BATCH_RZZ_GROUP_SIZE],
        q1s: [0; BATCH_RZZ_GROUP_SIZE],
        len: 0,
    };
}

pub(crate) fn build_batch_rzz_tables(
    edges: &[(usize, usize, f64)],
    groups: &mut [BatchRzzGroup; MAX_BATCH_RZZ_GROUPS],
) -> usize {
    let num_groups = edges.len().div_ceil(BATCH_RZZ_GROUP_SIZE);
    assert!(
        num_groups <= MAX_BATCH_RZZ_GROUPS,
        "BatchRzz carries {} edges, past the {} the group tables hold",
        edges.len(),
        BatchRzzData::MAX_EDGES
    );

    for (g, group) in groups.iter_mut().enumerate().take(num_groups) {
        let start = g * BATCH_RZZ_GROUP_SIZE;
        let end = (start + BATCH_RZZ_GROUP_SIZE).min(edges.len());
        let group_len = end - start;
        group.len = group_len;

        for (k, &(q0, q1, _)) in edges[start..end].iter().enumerate() {
            group.q0s[k] = q0;
            group.q1s[k] = q1;
        }

        for (bits, entry) in group.table.iter_mut().enumerate() {
            let mut angle = 0.0f64;
            for k in 0..group_len {
                let theta = edges[start + k].2;
                let parity = (bits >> k) & 1;
                angle += if parity == 0 {
                    -theta / 2.0
                } else {
                    theta / 2.0
                };
            }
            *entry = Complex64::from_polar(1.0, angle);
        }
    }
    num_groups
}

#[derive(Clone, Copy)]
pub(crate) struct BatchPhaseGroup {
    pub(crate) table: [Complex64; BATCH_PHASE_TABLE_SIZE],
    pub(crate) shifts: [usize; BATCH_PHASE_GROUP_SIZE],
    pub(crate) len: usize,
    pub(crate) pext_mask: u64,
}

impl BatchPhaseGroup {
    pub(crate) const EMPTY: Self = Self {
        table: [ONE; BATCH_PHASE_TABLE_SIZE],
        shifts: [0; BATCH_PHASE_GROUP_SIZE],
        len: 0,
        pext_mask: 0,
    };
}

/// Build lookup tables for batched controlled-phase application.
///
/// Partitions `phases` into groups of up to 10. For each group, builds a
/// 1024-entry table mapping every combination of target-bit patterns to the
/// combined phase. Returns the number of groups filled.
pub(crate) fn build_batch_phase_tables(
    phases: &[(usize, Complex64)],
    groups: &mut [BatchPhaseGroup; MAX_BATCH_PHASE_GROUPS],
) -> usize {
    let num_groups = phases.len().div_ceil(BATCH_PHASE_GROUP_SIZE);
    assert!(
        num_groups <= MAX_BATCH_PHASE_GROUPS,
        "BatchPhase carries {} entries, past the {} the group tables hold",
        phases.len(),
        BatchPhaseData::MAX_PHASES
    );

    for (g, group) in groups.iter_mut().enumerate().take(num_groups) {
        let start = g * BATCH_PHASE_GROUP_SIZE;
        let end = (start + BATCH_PHASE_GROUP_SIZE).min(phases.len());
        let group_len = end - start;
        group.len = group_len;

        let mut sorted: [(usize, Complex64); BATCH_PHASE_GROUP_SIZE] =
            [(0, ONE); BATCH_PHASE_GROUP_SIZE];
        sorted[..group_len].copy_from_slice(&phases[start..end]);
        sorted[..group_len].sort_unstable_by_key(|&(q, _)| q);

        let mut mask = 0u64;
        for (j, &(q, _)) in sorted.iter().enumerate().take(group_len) {
            group.shifts[j] = q;
            mask |= 1u64 << q;
        }
        group.pext_mask = mask;

        group.table[0] = ONE;
        for (j, &(_, phase)) in sorted.iter().enumerate().take(group_len) {
            let prev_entries = 1usize << j;
            for k in 0..prev_entries {
                group.table[k | prev_entries] = group.table[k] * phase;
            }
        }
    }
    num_groups
}

/// Pre-built LUT data for `apply_diagonal_batch`.
///
/// Returned by [`build_diagonal_batch_tables`]. The statevector backend consumes this
/// directly; the GPU backend uploads the tables and per-group metadata to the device and
/// launches a batched kernel.
pub(crate) struct DiagBatchTables {
    pub(crate) tables: [[Complex64; DIAG_BATCH_TABLE_SIZE]; MAX_DIAG_BATCH_GROUPS],
    pub(crate) unique_qubits: SmallVec<[usize; 32]>,
    pub(crate) group_sizes: [usize; MAX_DIAG_BATCH_GROUPS],
    /// Per-group PEXT masks used by the x86_64 BMI2 CPU path only. The GPU path
    /// rebuilds the equivalent `group_shifts` array from `unique_qubits + group_sizes`
    /// because PTX has no PEXT; non-x86_64 CPU builds do not use this either. Kept
    /// populated regardless so the struct has one layout.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    pub(crate) group_pext_masks: [u64; MAX_DIAG_BATCH_GROUPS],
    pub(crate) num_groups: usize,
}

impl DiagBatchTables {
    pub(crate) fn empty() -> Self {
        Self {
            tables: [[ONE; DIAG_BATCH_TABLE_SIZE]; MAX_DIAG_BATCH_GROUPS],
            unique_qubits: SmallVec::new(),
            group_sizes: [0; MAX_DIAG_BATCH_GROUPS],
            group_pext_masks: [0; MAX_DIAG_BATCH_GROUPS],
            num_groups: 0,
        }
    }
}

/// Root of `x` in the qubit-affinity forest, with path halving.
fn find_root(parent: &mut [u8; 64], mut x: u8) -> u8 {
    while parent[x as usize] != x {
        parent[x as usize] = parent[parent[x as usize] as usize];
        x = parent[x as usize];
    }
    x
}

/// Group `entries` by qubit affinity and build per-group phase LUTs.
///
/// A two-qubit entry folds its phase into a single group's table, so both of its qubits
/// have to share a group. Qubits joined by such entries therefore form components, and the
/// components are packed into groups as units, largest first.
///
/// Returns `None` when a component is wider than `DIAG_BATCH_MAX_QUBITS_PER_GROUP` or the
/// packing needs more than `MAX_DIAG_BATCH_GROUPS` groups. Both cases need the per-element
/// fallback path. Returns `Some` with `num_groups == 0` when `entries` is empty.
#[cfg(any(test, feature = "gpu"))]
pub(crate) fn build_diagonal_batch_tables(entries: &[DiagEntry]) -> Option<DiagBatchTables> {
    let mut out = DiagBatchTables::empty();
    fill_diagonal_batch_tables(entries, &mut out).then_some(out)
}

/// [`build_diagonal_batch_tables`] into a reused `out`, touching only the table prefix
/// each group indexes. Returns false when the entries are not groupable; `out` is then
/// stale and the caller takes the per-element fallback.
pub(crate) fn fill_diagonal_batch_tables(entries: &[DiagEntry], out: &mut DiagBatchTables) -> bool {
    let mut unique_qubits = SmallVec::<[usize; 32]>::new();
    let add_qubit = |q: usize, uq: &mut SmallVec<[usize; 32]>| {
        if !uq.contains(&q) {
            uq.push(q);
        }
    };
    for e in entries {
        match e {
            DiagEntry::Phase1q { qubit, .. } => add_qubit(*qubit, &mut unique_qubits),
            DiagEntry::Phase2q { q0, q1, .. } | DiagEntry::Parity2q { q0, q1, .. } => {
                add_qubit(*q0, &mut unique_qubits);
                add_qubit(*q1, &mut unique_qubits);
            }
        }
    }
    unique_qubits.sort_unstable();
    let num_unique = unique_qubits.len();

    if num_unique == 0 {
        out.unique_qubits.clear();
        out.group_sizes = [0; MAX_DIAG_BATCH_GROUPS];
        out.group_pext_masks = [0; MAX_DIAG_BATCH_GROUPS];
        out.num_groups = 0;
        return true;
    }

    let mut dense = [0u8; 64];
    for (idx, &q) in unique_qubits.iter().enumerate() {
        dense[q] = idx as u8;
    }
    let mut parent: [u8; 64] = std::array::from_fn(|i| i as u8);
    for e in entries {
        if let DiagEntry::Phase2q { q0, q1, .. } | DiagEntry::Parity2q { q0, q1, .. } = e {
            let ra = find_root(&mut parent, dense[*q0]);
            let rb = find_root(&mut parent, dense[*q1]);
            if ra != rb {
                parent[ra as usize] = rb;
            }
        }
    }

    let mut comp_of = [0u8; 64];
    let mut comp_len: SmallVec<[usize; 64]> = SmallVec::new();
    let mut slot_of = [u8::MAX; 64];
    for &q in &unique_qubits {
        let root = find_root(&mut parent, dense[q]) as usize;
        if slot_of[root] == u8::MAX {
            slot_of[root] = comp_len.len() as u8;
            comp_len.push(0);
        }
        comp_of[q] = slot_of[root];
        comp_len[slot_of[root] as usize] += 1;
    }
    let mut order: SmallVec<[u8; 64]> = (0..comp_len.len() as u8).collect();
    order.sort_unstable_by_key(|&c| std::cmp::Reverse(comp_len[c as usize]));

    let mut group_of_comp = [0u8; 64];
    let mut group_sizes = [0usize; MAX_DIAG_BATCH_GROUPS];
    for &c in &order {
        let len = comp_len[c as usize];
        let Some(g) = group_sizes
            .iter()
            .position(|&used| used + len <= DIAG_BATCH_MAX_QUBITS_PER_GROUP)
        else {
            return false;
        };
        group_of_comp[c as usize] = g as u8;
        group_sizes[g] += len;
    }
    let num_groups = group_sizes.iter().filter(|&&size| size > 0).count();

    let mut qubit_group = [0u8; 64];
    let mut qubit_pos = [0u8; 64];
    let mut group_pext_masks = [0u64; MAX_DIAG_BATCH_GROUPS];
    let sorted = std::mem::take(&mut unique_qubits);
    for (g, mask) in group_pext_masks.iter_mut().enumerate().take(num_groups) {
        let members = sorted
            .iter()
            .filter(|&&q| group_of_comp[comp_of[q] as usize] as usize == g);
        for (pos, &q) in members.enumerate() {
            qubit_group[q] = g as u8;
            qubit_pos[q] = pos as u8;
            *mask |= 1u64 << q;
            unique_qubits.push(q);
        }
    }

    let tables = &mut out.tables;
    for (table, &k) in tables.iter_mut().zip(&group_sizes).take(num_groups) {
        table[..1 << k].fill(ONE);
    }

    for e in entries {
        match e {
            DiagEntry::Phase1q { qubit, d0, d1 } => {
                let g = qubit_group[*qubit] as usize;
                let p = qubit_pos[*qubit] as usize;
                let k = group_sizes[g];
                for (bits, entry) in tables[g][..1 << k].iter_mut().enumerate() {
                    if (bits >> p) & 1 == 1 {
                        *entry *= d1;
                    } else {
                        *entry *= d0;
                    }
                }
            }
            DiagEntry::Phase2q { q0, q1, phase } => {
                let g = qubit_group[*q0] as usize;
                let p0 = qubit_pos[*q0] as usize;
                let p1 = qubit_pos[*q1] as usize;
                debug_assert_eq!(g, qubit_group[*q1] as usize);
                let k = group_sizes[g];
                for (bits, entry) in tables[g][..1 << k].iter_mut().enumerate() {
                    if ((bits >> p0) & 1 == 1) && ((bits >> p1) & 1 == 1) {
                        *entry *= phase;
                    }
                }
            }
            DiagEntry::Parity2q { q0, q1, same, diff } => {
                let g = qubit_group[*q0] as usize;
                let p0 = qubit_pos[*q0] as usize;
                let p1 = qubit_pos[*q1] as usize;
                debug_assert_eq!(g, qubit_group[*q1] as usize);
                let k = group_sizes[g];
                for (bits, entry) in tables[g][..1 << k].iter_mut().enumerate() {
                    let parity = ((bits >> p0) ^ (bits >> p1)) & 1;
                    *entry *= if parity == 0 { *same } else { *diff };
                }
            }
        }
    }

    out.unique_qubits = unique_qubits;
    out.group_sizes = group_sizes;
    out.group_pext_masks = group_pext_masks;
    out.num_groups = num_groups;
    true
}
