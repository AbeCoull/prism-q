//! Dense kernels over factored sub-state slices: branch norms, collapse and
//! extraction, local qubit relocation, Kronecker merges, and product
//! component factorization.

use num_complex::Complex64;
use smallvec::SmallVec;

use crate::backend::simd;
use crate::backend::statevector::kernels::apply_swap;

#[cfg(feature = "parallel")]
use crate::backend::{
    MIN_PAR_ELEMS, PARALLEL_THRESHOLD_QUBITS, chunk_min_len as par_chunk_min_len,
};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Shortest contiguous run a split or single-qubit merge copies under Rayon.
#[cfg(feature = "parallel")]
const MIN_PAR_RUN: usize = 1 << (PARALLEL_THRESHOLD_QUBITS - 1);

/// Probability that bit `local` of a normalized sub-state reads one.
pub(super) fn branch_norm_sqr(state: &[Complex64], local: usize) -> f64 {
    let half = 1usize << local;

    #[cfg(feature = "parallel")]
    if state.len() >= 1 << PARALLEL_THRESHOLD_QUBITS {
        if half >= MIN_PAR_ELEMS {
            let chunks_per_half = half / MIN_PAR_ELEMS;
            return state
                .par_chunks(MIN_PAR_ELEMS)
                .enumerate()
                .filter(|(c, _)| (c / chunks_per_half) & 1 == 1)
                .map(|(_, chunk)| simd::norm_sqr_sum(chunk))
                .sum();
        }
        return state
            .par_chunks((half << 1).max(MIN_PAR_ELEMS))
            .map(|chunk| branch_norm_sqr_seq(chunk, half))
            .sum();
    }
    branch_norm_sqr_seq(state, half)
}

#[inline(always)]
fn branch_norm_sqr_seq(state: &[Complex64], half: usize) -> f64 {
    if half < 4 {
        return state
            .iter()
            .enumerate()
            .filter(|(i, _)| i & half != 0)
            .map(|(_, amp)| amp.norm_sqr())
            .sum();
    }
    state
        .chunks_exact(half << 1)
        .map(|block| simd::norm_sqr_sum(&block[half..]))
        .sum()
}

/// Scale the `outcome` branch of bit `local` by `scale` onto the branch
/// `lands_on_one` names and zero the other.
pub(super) fn collapse_in_place(
    state: &mut [Complex64],
    local: usize,
    outcome: bool,
    lands_on_one: bool,
    scale: f64,
) {
    let half = 1usize << local;
    let factor = Complex64::new(scale, 0.0);
    let zero = Complex64::new(0.0, 0.0);
    for block in state.chunks_exact_mut(half << 1) {
        let (lo, hi) = block.split_at_mut(half);
        match (outcome, lands_on_one) {
            (false, _) => {
                simd::scale_complex_slice(lo, factor);
                hi.fill(zero);
            }
            (true, true) => {
                simd::scale_complex_slice(hi, factor);
                lo.fill(zero);
            }
            (true, false) => {
                simd::scale_complex_to_slice(lo, hi, factor);
                hi.fill(zero);
            }
        }
    }
}

/// Keep the amplitudes whose bit `local` equals `outcome`, scaled by `scale`,
/// compacted in place into a sub-state one qubit narrower. Bits above `local`
/// shift down by one; capacity is kept for a later merge to grow back into.
pub(super) fn extract_branch(state: &mut Vec<Complex64>, local: usize, outcome: bool, scale: f64) {
    let half = 1usize << local;
    let offset = if outcome { half } else { 0 };
    let len = state.len() >> 1;

    if half < 4 {
        let low = half - 1;
        for j in 0..len {
            state[j] = state[((j & !low) << 1) | offset | (j & low)] * scale;
        }
    } else {
        let factor = Complex64::new(scale, 0.0);
        // Run `c` moves from `2c * half + offset` down to `c * half`. Past the
        // first run the two ranges are disjoint, and ascending order reads
        // every run before anything lands on it.
        for c in 0..len / half {
            let src = 2 * c * half + offset;
            let dst = c * half;
            if src == dst {
                scale_run_in_place(&mut state[..half], factor);
            } else {
                let (lo, hi) = state.split_at_mut(src);
                scale_run(&mut lo[dst..dst + half], &hi[..half], factor);
            }
        }
    }
    state.truncate(len);
}

/// Tensor a one-qubit state into bit `pos` of `state` in place, shifting the
/// bits at and above `pos` up by one.
pub(super) fn insert_qubit(state: &mut Vec<Complex64>, pos: usize, single: [Complex64; 2]) {
    let len = state.len();
    let half = 1usize << pos;
    state.resize(len << 1, Complex64::new(0.0, 0.0));

    if half < 4 {
        let low = half - 1;
        // Descending: index `j` writes at or above `j`, so no unread source
        // is overwritten.
        for j in (0..len).rev() {
            let amp = state[j];
            let base = ((j & !low) << 1) | (j & low);
            state[base | half] = amp * single[1];
            state[base] = amp * single[0];
        }
        return;
    }
    for c in (0..len / half).rev() {
        if c == 0 {
            let (lo, hi) = state.split_at_mut(half);
            scale_run(&mut hi[..half], lo, single[1]);
            scale_run_in_place(lo, single[0]);
        } else {
            let (lo, hi) = state.split_at_mut(2 * c * half);
            let src = &lo[c * half..(c + 1) * half];
            let (dst0, dst1) = hi[..2 * half].split_at_mut(half);
            scale_run(dst0, src, single[0]);
            scale_run(dst1, src, single[1]);
        }
    }
}

#[inline(always)]
fn scale_run(dst: &mut [Complex64], src: &[Complex64], factor: Complex64) {
    #[cfg(feature = "parallel")]
    if dst.len() >= MIN_PAR_RUN {
        dst.par_chunks_mut(MIN_PAR_ELEMS)
            .zip(src.par_chunks(MIN_PAR_ELEMS))
            .for_each(|(d, s)| simd::scale_complex_to_slice(d, s, factor));
        return;
    }
    simd::scale_complex_to_slice(dst, src, factor);
}

#[inline(always)]
fn scale_run_in_place(run: &mut [Complex64], factor: Complex64) {
    #[cfg(feature = "parallel")]
    if run.len() >= MIN_PAR_RUN {
        run.par_chunks_mut(MIN_PAR_ELEMS)
            .for_each(|chunk| simd::scale_complex_slice(chunk, factor));
        return;
    }
    simd::scale_complex_slice(run, factor);
}

/// Kronecker product where `low_state` occupies the low `low_n` bits of the
/// merged index and `high_state` occupies the upper `high_n` bits.
///
/// `merged[h * low_dim + l] = low_state[l] * high_state[h]`. Inner loop is a
/// contiguous SIMD scaled copy, parallelized across `h` for large merges.
pub(super) fn kron_low_high(
    low_state: &[Complex64],
    high_state: &[Complex64],
    low_n: usize,
    high_n: usize,
) -> Vec<Complex64> {
    let low_dim = 1usize << low_n;
    let high_dim = 1usize << high_n;
    let total_dim = low_dim * high_dim;
    let mut merged = vec![Complex64::new(0.0, 0.0); total_dim];

    #[cfg(feature = "parallel")]
    if (low_n + high_n) >= PARALLEL_THRESHOLD_QUBITS {
        merged
            .par_chunks_mut(low_dim)
            .with_min_len(par_chunk_min_len(low_dim))
            .enumerate()
            .for_each(|(h, chunk)| {
                simd::scale_complex_to_slice(chunk, low_state, high_state[h]);
            });
        return merged;
    }

    for (h, chunk) in merged.chunks_mut(low_dim).enumerate() {
        simd::scale_complex_to_slice(chunk, low_state, high_state[h]);
    }
    merged
}

/// Factor a rank-1 `2x2` matrix `M = |u><v|` with unit-norm `|u>`, returning
/// `Some((u, v))`, or `None` when `M` is zero or full rank.
pub(super) fn factor_rank1_2x2(
    matrix: &[[Complex64; 2]; 2],
) -> Option<([Complex64; 2], [Complex64; 2])> {
    let [[a, b], [c, d]] = *matrix;
    let norm_sqr = a.norm_sqr() + b.norm_sqr() + c.norm_sqr() + d.norm_sqr();
    if norm_sqr == 0.0 {
        return None;
    }
    let det = a * d - b * c;
    if det.norm_sqr() > 1e-24 * norm_sqr * norm_sqr {
        return None;
    }

    let col0_sqr = a.norm_sqr() + c.norm_sqr();
    let col1_sqr = b.norm_sqr() + d.norm_sqr();
    let u = if col0_sqr >= col1_sqr {
        let inv = 1.0 / col0_sqr.sqrt();
        [a * inv, c * inv]
    } else {
        let inv = 1.0 / col1_sqr.sqrt();
        [b * inv, d * inv]
    };
    let v = [
        u[0].conj() * a + u[1].conj() * c,
        u[0].conj() * b + u[1].conj() * d,
    ];
    Some((u, v))
}

/// Project out bit `local` by contracting with `<v| = [v0, v1]`, compacting
/// `psi_rest[r] = v0 * psi[idx(r, 0)] + v1 * psi[idx(r, 1)]` in place into a
/// sub-state one qubit narrower.
pub(super) fn extract_rank1_branch(
    state: &mut Vec<Complex64>,
    local: usize,
    v0: Complex64,
    v1: Complex64,
) {
    let zero = Complex64::new(0.0, 0.0);
    if v0 == zero {
        extract_branch_complex(state, local, true, v1);
        return;
    }
    if v1 == zero {
        extract_branch_complex(state, local, false, v0);
        return;
    }

    let half = 1usize << local;
    let len = state.len() >> 1;
    if half < 4 {
        let low = half - 1;
        for j in 0..len {
            let base = ((j & !low) << 1) | (j & low);
            state[j] = v0 * state[base] + v1 * state[base | half];
        }
    } else {
        for c in 0..len / half {
            let src0 = 2 * c * half;
            let src1 = src0 + half;
            let dst = c * half;
            for k in 0..half {
                state[dst + k] = v0 * state[src0 + k] + v1 * state[src1 + k];
            }
        }
    }
    state.truncate(len);
}

fn extract_branch_complex(
    state: &mut Vec<Complex64>,
    local: usize,
    outcome: bool,
    factor: Complex64,
) {
    let half = 1usize << local;
    let offset = if outcome { half } else { 0 };
    let len = state.len() >> 1;

    if half < 4 {
        let low = half - 1;
        for j in 0..len {
            state[j] = state[((j & !low) << 1) | offset | (j & low)] * factor;
        }
    } else {
        for c in 0..len / half {
            let src = 2 * c * half + offset;
            let dst = c * half;
            if src == dst {
                scale_run_in_place(&mut state[..half], factor);
            } else {
                let (lo, hi) = state.split_at_mut(src);
                scale_run(&mut lo[dst..dst + half], &hi[..half], factor);
            }
        }
    }
    state.truncate(len);
}

/// Relocate local bit `old_pos` to `new_pos`, shifting intervening bits by one
/// toward `old_pos` so the remaining local qubit order stays sorted.
pub(super) fn move_local_qubit(
    state: &mut Vec<Complex64>,
    num_qubits: usize,
    old_pos: usize,
    new_pos: usize,
) {
    if old_pos == new_pos {
        return;
    }
    if old_pos.abs_diff(new_pos) == 1 {
        apply_swap(state, num_qubits, old_pos, new_pos);
        return;
    }

    let lo = old_pos.min(new_pos);
    let hi = old_pos.max(new_pos);
    let d = hi - lo;
    let run_len = 1usize << lo;
    let win_mask = (1usize << (d + 1)) - 1;
    let low_d_mask = (1usize << d) - 1;
    let move_up = old_pos < new_pos;

    let map_run = |dst_r: usize| -> usize {
        let dst_w = dst_r & win_mask;
        let src_w = if move_up {
            ((dst_w & low_d_mask) << 1) | ((dst_w >> d) & 1)
        } else {
            (dst_w >> 1) | ((dst_w & 1) << d)
        };
        (dst_r & !win_mask) | src_w
    };

    let mut dst = vec![Complex64::new(0.0, 0.0); state.len()];

    #[cfg(feature = "parallel")]
    if num_qubits >= PARALLEL_THRESHOLD_QUBITS {
        let src = state.as_slice();
        if run_len >= MIN_PAR_ELEMS {
            dst.par_chunks_mut(run_len)
                .enumerate()
                .for_each(|(dst_r, chunk)| {
                    let src_r = map_run(dst_r);
                    chunk.copy_from_slice(&src[src_r * run_len..(src_r + 1) * run_len]);
                });
        } else {
            let runs_per_chunk = (MIN_PAR_ELEMS / run_len).max(1);
            let chunk_elems = runs_per_chunk * run_len;
            dst.par_chunks_mut(chunk_elems)
                .enumerate()
                .for_each(|(chunk_idx, chunk)| {
                    let base_r = chunk_idx * runs_per_chunk;
                    for (off, run_dst) in chunk.chunks_exact_mut(run_len).enumerate() {
                        let src_r = map_run(base_r + off);
                        run_dst.copy_from_slice(&src[src_r * run_len..(src_r + 1) * run_len]);
                    }
                });
        }
        *state = dst;
        return;
    }

    for (dst_r, run_dst) in dst.chunks_exact_mut(run_len).enumerate() {
        let src_r = map_run(dst_r);
        run_dst.copy_from_slice(&state[src_r * run_len..(src_r + 1) * run_len]);
    }
    *state = dst;
}

/// General Kronecker product where dst and src bits are interleaved across
/// the merged index. Uses BMI2 `pext` when available and Rayon above
/// `PARALLEL_THRESHOLD_QUBITS`.
pub(super) fn kron_scatter(
    dst_state: &[Complex64],
    src_state: &[Complex64],
    dst_bit_positions: &[usize],
    src_bit_positions: &[usize],
    total_dim: usize,
) -> Vec<Complex64> {
    debug_assert!(dst_bit_positions.windows(2).all(|w| w[0] < w[1]));
    debug_assert!(src_bit_positions.windows(2).all(|w| w[0] < w[1]));

    let mut merged = vec![Complex64::new(0.0, 0.0); total_dim];

    #[cfg(target_arch = "x86_64")]
    let bmi2_masks = if simd::has_bmi2() {
        let dst_mask = dst_bit_positions
            .iter()
            .fold(0u64, |acc, &bit| acc | (1u64 << bit));
        let src_mask = src_bit_positions
            .iter()
            .fold(0u64, |acc, &bit| acc | (1u64 << bit));
        Some((dst_mask, src_mask))
    } else {
        None
    };

    #[cfg(feature = "parallel")]
    if total_dim >= 1 << PARALLEL_THRESHOLD_QUBITS {
        merged
            .par_chunks_mut(MIN_PAR_ELEMS)
            .enumerate()
            .for_each(|(chunk_idx, chunk)| {
                let base = chunk_idx * MIN_PAR_ELEMS;
                #[cfg(target_arch = "x86_64")]
                if let Some((dst_mask, src_mask)) = bmi2_masks {
                    // SAFETY: BMI2 detected.
                    unsafe {
                        kron_scatter_chunk_bmi2(
                            chunk, base, dst_state, src_state, dst_mask, src_mask,
                        );
                    }
                    return;
                }
                kron_scatter_chunk_scalar(
                    chunk,
                    base,
                    dst_state,
                    src_state,
                    dst_bit_positions,
                    src_bit_positions,
                );
            });
        return merged;
    }

    #[cfg(target_arch = "x86_64")]
    if let Some((dst_mask, src_mask)) = bmi2_masks {
        // SAFETY: BMI2 detected.
        unsafe {
            kron_scatter_chunk_bmi2(&mut merged, 0, dst_state, src_state, dst_mask, src_mask);
        }
        return merged;
    }

    kron_scatter_chunk_scalar(
        &mut merged,
        0,
        dst_state,
        src_state,
        dst_bit_positions,
        src_bit_positions,
    );
    merged
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
unsafe fn kron_scatter_chunk_bmi2(
    chunk: &mut [Complex64],
    base: usize,
    dst_state: &[Complex64],
    src_state: &[Complex64],
    dst_mask: u64,
    src_mask: u64,
) {
    use std::arch::x86_64::_pext_u64;

    for (offset, amp) in chunk.iter_mut().enumerate() {
        let merged_idx = (base + offset) as u64;
        let dst_local = _pext_u64(merged_idx, dst_mask) as usize;
        let src_local = _pext_u64(merged_idx, src_mask) as usize;
        *amp = dst_state[dst_local] * src_state[src_local];
    }
}

fn kron_scatter_chunk_scalar(
    chunk: &mut [Complex64],
    base: usize,
    dst_state: &[Complex64],
    src_state: &[Complex64],
    dst_bit_positions: &[usize],
    src_bit_positions: &[usize],
) {
    for (offset, amp) in chunk.iter_mut().enumerate() {
        let merged_idx = base + offset;
        let mut dst_local = 0usize;
        for (local_bit, &merged_bit) in dst_bit_positions.iter().enumerate() {
            dst_local |= ((merged_idx >> merged_bit) & 1) << local_bit;
        }
        let mut src_local = 0usize;
        for (local_bit, &merged_bit) in src_bit_positions.iter().enumerate() {
            src_local |= ((merged_idx >> merged_bit) & 1) << local_bit;
        }
        *amp = dst_state[dst_local] * src_state[src_local];
    }
}

fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

fn uf_union(parent: &mut [usize], a: usize, b: usize) -> bool {
    let ra = uf_find(parent, a);
    let rb = uf_find(parent, b);
    if ra == rb {
        return false;
    }
    parent[rb] = ra;
    true
}

/// Find the finest tensor-product partition of a `num_qubits` dense state.
///
/// Returns `None` when the state is zero, has fewer than two qubits, or forms a
/// single entangled component. Otherwise returns the maximum-magnitude pivot
/// index and the sorted local-qubit list of each product component.
pub(super) fn find_product_components(
    state: &[Complex64],
    num_qubits: usize,
) -> Option<(usize, Vec<SmallVec<[usize; 8]>>)> {
    if num_qubits < 2 {
        return None;
    }
    let dim = state.len();
    let mut pivot = 0usize;
    let mut p_norm_sqr = 0.0f64;
    let probe_count = dim.min(64);
    let stride = (dim / probe_count).max(1);
    for k in 0..probe_count {
        let idx = if k + 1 == probe_count {
            dim - 1
        } else {
            k * stride
        };
        let n2 = state[idx].norm_sqr();
        if n2 > p_norm_sqr {
            p_norm_sqr = n2;
            pivot = idx;
        }
    }
    let strong_floor = 0.25 / dim as f64;
    if p_norm_sqr < strong_floor {
        for (i, amp) in state.iter().enumerate() {
            let n2 = amp.norm_sqr();
            if n2 > p_norm_sqr {
                p_norm_sqr = n2;
                pivot = i;
            }
        }
    }
    if p_norm_sqr == 0.0 {
        return None;
    }

    let c_p = state[pivot];
    let inv_p = Complex64::new(1.0, 0.0) / c_p;
    let tol_sqr = 1e-22 * p_norm_sqr;

    let mut parent: SmallVec<[usize; 16]> = (0..num_qubits).collect();
    let mut num_comps = num_qubits;

    // Pairwise pre-pass merges generic entangled blocks in O(k^2) without
    // scanning the full amplitude vector.
    for a in 0..num_qubits {
        let sa = state[pivot ^ (1usize << a)];
        for b in (a + 1)..num_qubits {
            if uf_find(&mut parent, a) == uf_find(&mut parent, b) {
                continue;
            }
            let sb = state[pivot ^ (1usize << b)];
            let sab = state[pivot ^ (1usize << a) ^ (1usize << b)];
            let pred = sa * (sb * inv_p);
            if (sab - pred).norm_sqr() > tol_sqr {
                uf_union(&mut parent, a, b);
                num_comps -= 1;
                if num_comps == 1 {
                    return None;
                }
            }
        }
    }

    // Refine with minimum-weight multi-body violations (e.g. GHZ-like states
    // whose pairwise cross-ratios vanish). A minimum-weight violator always
    // lies wholly inside one true component, so merging its bits never merges
    // across a true product cut.
    let zero = Complex64::new(0.0, 0.0);
    let mut min_possible_w = 3usize;
    let mut comp_masks: SmallVec<[usize; 16]> = SmallVec::new();
    let mut root_to_slot: SmallVec<[usize; 16]> = smallvec::smallvec![usize::MAX; num_qubits];

    loop {
        comp_masks.clear();
        root_to_slot.fill(usize::MAX);
        for q in 0..num_qubits {
            let r = uf_find(&mut parent, q);
            let slot = if root_to_slot[r] == usize::MAX {
                let s = comp_masks.len();
                root_to_slot[r] = s;
                comp_masks.push(0);
                s
            } else {
                root_to_slot[r]
            };
            comp_masks[slot] |= 1usize << q;
        }

        let mut best_w = usize::MAX;
        let mut best_d = 0usize;
        if comp_masks.len() == 2 {
            let (m0, m1) = (comp_masks[0], comp_masks[1]);
            for (i, &amp) in state.iter().enumerate() {
                let d = i ^ pivot;
                let d0 = d & m0;
                let d1 = d & m1;
                if d0 == 0 || d1 == 0 {
                    continue;
                }
                let w = d.count_ones() as usize;
                if w < min_possible_w || w >= best_w {
                    continue;
                }
                let prod = state[pivot ^ d0] * (state[pivot ^ d1] * inv_p);
                if (amp - prod).norm_sqr() > tol_sqr {
                    best_w = w;
                    best_d = d;
                    if best_w == min_possible_w {
                        break;
                    }
                }
            }
        } else {
            for (i, &amp) in state.iter().enumerate() {
                let d = i ^ pivot;
                let w = d.count_ones() as usize;
                if w < min_possible_w || w >= best_w {
                    continue;
                }
                let mut prod = zero;
                let mut touched = 0usize;
                for &cm in &comp_masks {
                    let sub_d = d & cm;
                    if sub_d != 0 {
                        if sub_d == d {
                            touched = 1;
                            break;
                        }
                        let factor = state[pivot ^ sub_d];
                        if touched == 0 {
                            prod = factor;
                        } else {
                            prod *= factor * inv_p;
                        }
                        touched += 1;
                        if prod == zero {
                            touched = 2;
                            break;
                        }
                    }
                }
                if touched >= 2 && (amp - prod).norm_sqr() > tol_sqr {
                    best_w = w;
                    best_d = d;
                    if best_w == min_possible_w {
                        break;
                    }
                }
            }
        }

        if best_w == usize::MAX {
            break;
        }

        let first = best_d.trailing_zeros() as usize;
        let mut bits = best_d & (best_d - 1);
        while bits != 0 {
            let q = bits.trailing_zeros() as usize;
            if uf_union(&mut parent, first, q) {
                num_comps -= 1;
                if num_comps == 1 {
                    return None;
                }
            }
            bits &= bits - 1;
        }
        min_possible_w = best_w;
    }

    let mut components: Vec<SmallVec<[usize; 8]>> = Vec::with_capacity(num_comps);
    root_to_slot.fill(usize::MAX);
    for q in 0..num_qubits {
        let r = uf_find(&mut parent, q);
        let slot = if root_to_slot[r] == usize::MAX {
            let s = components.len();
            root_to_slot[r] = s;
            components.push(SmallVec::new());
            s
        } else {
            root_to_slot[r]
        };
        components[slot].push(q);
    }
    Some((pivot, components))
}

/// Extract the tensor-factor amplitude vectors for `components` around `pivot`,
/// preserving exact joint norm and global phase while normalizing factors
/// `1..` to unit norm.
pub(super) fn extract_component_states(
    state: &[Complex64],
    pivot: usize,
    components: &[SmallVec<[usize; 8]>],
) -> Vec<Vec<Complex64>> {
    let c_p = state[pivot];
    let mut states = Vec::with_capacity(components.len());
    let mut norms = Vec::with_capacity(components.len());

    for comp in components {
        let m = comp.len();
        let comp_mask = comp.iter().fold(0usize, |acc, &b| acc | (1usize << b));
        let base = pivot & !comp_mask;
        let dim = 1usize << m;
        let mut raw = vec![Complex64::new(0.0, 0.0); dim];
        if comp_mask == dim - 1 {
            raw.copy_from_slice(&state[base..base + dim]);
        } else {
            let mut mask_bits = 0usize;
            for slot in raw.iter_mut() {
                *slot = state[base | mask_bits];
                mask_bits = mask_bits.wrapping_sub(comp_mask) & comp_mask;
            }
        }
        let norm = simd::norm_sqr_sum(&raw).sqrt();
        states.push(raw);
        norms.push(norm);
    }

    let mut scale_0 = Complex64::new(1.0, 0.0);
    for (raw, &norm) in states[1..].iter_mut().zip(&norms[1..]) {
        let inv = Complex64::new(1.0 / norm, 0.0);
        simd::scale_complex_slice(raw, inv);
        scale_0 *= Complex64::new(norm, 0.0) / c_p;
    }
    simd::scale_complex_slice(&mut states[0], scale_0);
    states
}
