//! Greedy multi-qubit tile planner for the real PTM density-matrix engine.
//!
//! Because each DM qubit occupies a contiguous 2-bit pair `(2*q, 2*q + 1)` in
//! the real `4^n` buffer, both 1q and 2q unitaries and channels (including 2q
//! depolarizing and general 2q Kraus maps) pack into the same `tile_q`-qubit
//! tile (`tile_q <= 6` on GPU = 32 KiB SMEM, `<= 6` on CPU = 32 KiB L1d).

use smallvec::SmallVec;

use super::ops::PtmOp;

#[cfg(feature = "gpu")]
pub(crate) const PTM_GPU_TILE_Q: usize = 6;
#[cfg(feature = "gpu")]
pub(crate) const PTM_GPU_MAX_OPS: usize = 64;
#[cfg(feature = "gpu")]
pub(crate) const PTM_GPU_MAX_COEFS: usize = 2048;

pub(crate) const PTM_CPU_TILE_Q: usize = 6;
pub(crate) const PTM_CPU_MAX_OPS: usize = 256;
pub(crate) const PTM_CPU_MAX_COEFS: usize = usize::MAX;

#[derive(Clone, Debug)]
pub(crate) struct PtmTile {
    /// Sorted global DM qubit indices covered by this tile (`<= tile_q`).
    pub(crate) qubits: SmallVec<[usize; 8]>,
    /// Indices into the `ops` slice executed in order inside this tile.
    pub(crate) op_indices: Vec<usize>,
}

/// Partition `ops` on an `n`-qubit PTM register into dependency-preserving tiles.
///
/// `anchor_q` pins the lowest `anchor_q` qubits (`0..anchor_q`) into every tile
/// when `n > tile_q` so global memory accesses stay coalesced (1 qubit = 4 f64s
/// = 32 B GPU sector; 2 qubits = 16 f64s = 128 B CPU cache line pair).
pub(crate) fn plan_ptm_tiles(
    ops: &[PtmOp],
    n: usize,
    tile_q: usize,
    anchor_q: usize,
    max_ops: usize,
    max_coefs: usize,
) -> Vec<PtmTile> {
    if ops.is_empty() || n == 0 {
        return Vec::new();
    }

    let tile_q = tile_q.min(n);
    if n <= tile_q {
        let qubits: SmallVec<[usize; 8]> = (0..n).collect();
        let mut tiles = Vec::new();
        let mut cur = Vec::new();
        let mut coefs = 0usize;
        for (i, op) in ops.iter().enumerate() {
            let c = op.coef_count();
            if !cur.is_empty() && (cur.len() >= max_ops || coefs + c > max_coefs) {
                tiles.push(PtmTile {
                    qubits: qubits.clone(),
                    op_indices: std::mem::take(&mut cur),
                });
                coefs = 0;
            }
            cur.push(i);
            coefs += c;
        }
        if !cur.is_empty() {
            tiles.push(PtmTile {
                qubits,
                op_indices: cur,
            });
        }
        return tiles;
    }

    let shapes: Vec<(u64, u64, usize)> = ops
        .iter()
        .map(|op| (op.touched(), op.moved(), op.coef_count()))
        .collect();
    let anchor_q = anchor_q.min(tile_q.saturating_sub(2));
    let anchor_mask = (1u64 << anchor_q) - 1;
    let budget = (tile_q - anchor_q) as u32;
    let all_mask = (1u64 << n) - 1;
    let skip_limit = 6 * n;

    let mut rem: Vec<usize> = (0..ops.len()).collect();
    let mut tiles = Vec::new();
    let mut taken = Vec::new();
    let mut front = Vec::new();

    let scan = |rem: &[usize],
                allowed: u64,
                taken: &mut Vec<usize>,
                front: &mut Vec<u64>,
                collect_front: bool| {
        taken.clear();
        if collect_front {
            front.clear();
        }
        let room = budget - (allowed & !anchor_mask).count_ones();
        let (mut blocked_touched, mut blocked_moved) = (0u64, 0u64);
        let (mut skipped, mut coefs) = (0usize, 0usize);
        for &idx in rem {
            let (touched, moved, op_coefs) = shapes[idx];
            let blocked = (touched & blocked_moved) | (moved & blocked_touched) != 0;
            if !blocked {
                let missing = touched & !allowed;
                let fits = taken.len() < max_ops && coefs + op_coefs <= max_coefs;
                if missing == 0 && fits {
                    taken.push(idx);
                    coefs += op_coefs;
                    continue;
                }
                if collect_front && missing != 0 && missing.count_ones() <= room {
                    front.push(missing);
                }
            }
            blocked_touched |= touched;
            blocked_moved |= moved;
            skipped += 1;
            if skipped > skip_limit || blocked_moved == all_mask {
                break;
            }
        }
    };

    while !rem.is_empty() {
        let mut high = 0u64;
        scan(&rem, anchor_mask, &mut taken, &mut front, true);
        let mut base = taken.len();
        loop {
            let mut seen: SmallVec<[u64; 32]> = SmallVec::new();
            let mut best: Option<(u64, usize)> = None;
            let candidates = std::mem::take(&mut front);
            for &missing in &candidates {
                if seen.len() == 32 {
                    break;
                }
                if seen.contains(&missing) {
                    continue;
                }
                seen.push(missing);
                scan(
                    &rem,
                    anchor_mask | high | missing,
                    &mut taken,
                    &mut front,
                    false,
                );
                let count = taken.len();
                if count <= base {
                    continue;
                }
                let better = best.is_none_or(|(b_m, b_c)| {
                    (count - base) * b_m.count_ones() as usize
                        > (b_c - base) * missing.count_ones() as usize
                });
                if better {
                    best = Some((missing, count));
                }
            }
            front = candidates;
            let Some((missing, count)) = best else {
                break;
            };
            high |= missing;
            base = count;
            scan(&rem, anchor_mask | high, &mut taken, &mut front, true);
        }

        scan(&rem, anchor_mask | high, &mut taken, &mut front, false);
        if taken.is_empty() {
            let first = rem[0];
            high = shapes[first].0 & !anchor_mask;
            taken.push(first);
        }

        // Pad mask up to `tile_q` qubits with lowest unused qubits so every tile has fixed width.
        let mut mask = anchor_mask | high;
        for q in 0..n {
            if mask.count_ones() as usize >= tile_q {
                break;
            }
            mask |= 1u64 << q;
        }
        let mut qubits: SmallVec<[usize; 8]> = SmallVec::new();
        for q in 0..n {
            if (mask >> q) & 1 != 0 {
                qubits.push(q);
            }
        }

        let mut next = taken.iter().peekable();
        rem.retain(|k| {
            if next.peek() == Some(&k) {
                next.next();
                false
            } else {
                true
            }
        });
        tiles.push(PtmTile {
            qubits,
            op_indices: taken.clone(),
        });
    }

    tiles
}
