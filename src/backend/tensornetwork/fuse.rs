//! Local tensor compaction for deferred tensor-network queries.

use num_complex::Complex64;

use super::LegId;
use super::plan::{
    ContractionPlan, DIAG_ZERO_SQ_TOL, greedy_plan, has_branching_2q_topology,
    is_better_refined_plan, is_diagonal_rank4, needs_refinement, open_output_elements,
    plan_network, plan_network_with_mode, refine_network, refine_network_with_mode, refine_plan,
    split_rank4_with_mode,
};
use super::tensor::Tensor;

/// Minimum greedy total element count to run Stage B compaction on an unrefined
/// doubled reduced density matrix cone.
pub(super) const STAGE_B_UNREFINED_MIN_TOTAL: usize = 1 << 12;

/// Outcome of one [`compact_tensors`] call.
pub(super) struct CompactResult {
    #[cfg(test)]
    pub(super) changed: bool,
    pub(super) has_stage_b_work: bool,
}

#[inline]
fn is_diagonal_rank2(t: &Tensor) -> bool {
    t.shape.as_slice() == [2, 2]
        && t.data[1].norm_sqr() <= DIAG_ZERO_SQ_TOL
        && t.data[2].norm_sqr() <= DIAG_ZERO_SQ_TOL
}

#[inline]
fn has_distinct_legs(legs: &[LegId]) -> bool {
    match legs {
        [] | [_] => true,
        [a, b] => a != b,
        [a, b, c, d] => a != b && a != c && a != d && b != c && b != d && c != d,
        _ => {
            for (i, &li) in legs.iter().enumerate() {
                if legs[i + 1..].contains(&li) {
                    return false;
                }
            }
            true
        }
    }
}

#[inline]
fn shared_leg_count(a: &[LegId], b: &[LegId]) -> usize {
    let mut count = 0;
    for &la in a {
        if b.contains(&la) {
            count += 1;
        }
    }
    count
}

#[inline]
fn other_holder(holders: [usize; 2], u: usize) -> usize {
    if holders[0] == u {
        holders[1]
    } else {
        holders[0]
    }
}

#[inline]
fn replace_holder(holders: &mut [usize; 2], old: usize, new: usize) {
    if holders[0] == old {
        holders[0] = new;
    } else if holders[1] == old {
        holders[1] = new;
    }
}

#[inline]
fn retire_leg_and_move_holder(
    leg_holders: &mut [[usize; 2]],
    leg_count: &mut [u8],
    shared_leg: LegId,
    moved_leg: LegId,
    from: usize,
    to: usize,
) {
    leg_count[shared_leg] = 0;
    leg_holders[shared_leg] = [usize::MAX; 2];
    replace_holder(&mut leg_holders[moved_leg], from, to);
}

#[inline]
fn split_pair_mut(tensors: &mut [Tensor], a: usize, b: usize) -> (&mut Tensor, &Tensor) {
    if a < b {
        let (left, right) = tensors.split_at_mut(b);
        (&mut left[a], &right[0])
    } else {
        let (left, right) = tensors.split_at_mut(a);
        (&mut right[0], &left[b])
    }
}

/// R1: contract `[2, 2]` tensor `a` with `[2, 2]` tensor `b` over their single
/// shared leg (`a.legs[sa] == b.legs[sb]`), writing the result into `a`.
#[inline]
fn contract_r1_in_place(a: &mut Tensor, sa: usize, b: &Tensor, sb: usize) {
    let fa = 1 - sa;
    let fb = 1 - sb;
    let a_sf = if sa == 1 { 2 } else { 1 };
    let a_sk = 3 - a_sf;
    let b_sk = if sb == 0 { 2 } else { 1 };
    let b_sg = 3 - b_sk;
    let ad = &a.data;
    let bd = &b.data;
    let mut out = [Complex64::new(0.0, 0.0); 4];
    for f in 0..2 {
        let a0 = ad[f * a_sf];
        let a1 = ad[f * a_sf + a_sk];
        out[f * 2] = a0 * bd[0] + a1 * bd[b_sk];
        out[f * 2 + 1] = a0 * bd[b_sg] + a1 * bd[b_sk + b_sg];
    }
    a.data.copy_from_slice(&out);
    let a_free_leg = a.legs[fa];
    let b_free_leg = b.legs[fb];
    a.legs[0] = a_free_leg;
    a.legs[1] = b_free_leg;
}

/// R2: contract `[2]` tensor `v` with `[2, 2]` tensor `m` over `v.legs[0] == m.legs[sm]`,
/// writing the result into `v`.
#[inline]
fn contract_r2_in_place(v: &mut Tensor, m: &Tensor, sm: usize) {
    let fm = 1 - sm;
    let m_sk = if sm == 0 { 2 } else { 1 };
    let m_sf = 3 - m_sk;
    let v0 = v.data[0];
    let v1 = v.data[1];
    let md = &m.data;
    v.data[0] = v0 * md[0] + v1 * md[m_sk];
    v.data[1] = v0 * md[m_sf] + v1 * md[m_sk + m_sf];
    v.legs[0] = m.legs[fm];
}

/// R3: absorb `[2, 2]` tensor `m` into `[2, 2, 2, 2]` tensor `t` along axis `st`,
/// replacing `t.legs[st]` in place so `[out0, out1, in0, in1]` diagonal pairing
/// is preserved.
#[inline]
fn contract_r3_in_place(t: &mut Tensor, st: usize, m: &Tensor, sm: usize) {
    let fm = 1 - sm;
    let m_sf = if sm == 1 { 2 } else { 1 };
    let m_sk = 3 - m_sf;
    let md = &m.data;
    let u00 = md[0];
    let u01 = md[m_sk];
    let u10 = md[m_sf];
    let u11 = md[m_sf + m_sk];
    let step = 1usize << (3 - st);
    let block = step * 2;
    for base in (0..16).step_by(block) {
        for off in 0..step {
            let i0 = base + off;
            let i1 = i0 + step;
            let x0 = t.data[i0];
            let x1 = t.data[i1];
            t.data[i0] = u00 * x0 + u01 * x1;
            t.data[i1] = u10 * x0 + u11 * x1;
        }
    }
    t.legs[st] = m.legs[fm];
}

/// R4: contract `[2, 2, 2, 2]` tensors `a` and `b` sharing two internal legs
/// (`a.legs[sa[0]] == b.legs[sb[0]]`, `a.legs[sa[1]] == b.legs[sb[1]]`) into `a`,
/// returning `b`'s free axis indices placed into slots `sa[0]` and `sa[1]`.
#[inline]
fn contract_r4_in_place(a: &mut Tensor, sa: [usize; 2], b: &Tensor, sb: [usize; 2]) -> [usize; 2] {
    let [sa0, sa1] = sa;
    let [sb0, sb1] = sb;
    let mut fa = [0usize; 2];
    let mut fi = 0;
    for ax in 0..4 {
        if ax != sa0 && ax != sa1 {
            fa[fi] = ax;
            fi += 1;
        }
    }
    let [fa0, fa1] = fa;
    let [fb0, fb1] = if sb0 ^ 2 != sb1 {
        [sb0 ^ 2, sb1 ^ 2]
    } else {
        let mut fb = [0usize; 2];
        let mut fj = 0;
        for ax in 0..4 {
            if ax != sb0 && ax != sb1 {
                fb[fj] = ax;
                fj += 1;
            }
        }
        fb
    };
    let s_fa0 = 1usize << (3 - fa0);
    let s_fa1 = 1usize << (3 - fa1);
    let s_sa0 = 1usize << (3 - sa0);
    let s_sa1 = 1usize << (3 - sa1);
    let s_fb0 = 1usize << (3 - fb0);
    let s_fb1 = 1usize << (3 - fb1);
    let s_sb0 = 1usize << (3 - sb0);
    let s_sb1 = 1usize << (3 - sb1);
    let ad = &a.data;
    let bd = &b.data;
    let mut out = [Complex64::new(0.0, 0.0); 16];
    for i in 0..4 {
        let a_base = (i >> 1) * s_fa0 + (i & 1) * s_fa1;
        let a0 = ad[a_base];
        let a1 = ad[a_base + s_sa1];
        let a2 = ad[a_base + s_sa0];
        let a3 = ad[a_base + s_sa0 + s_sa1];
        for j in 0..4 {
            let b_base = (j >> 1) * s_fb0 + (j & 1) * s_fb1;
            let out_idx = a_base + (j >> 1) * s_sa0 + (j & 1) * s_sa1;
            out[out_idx] = a0 * bd[b_base]
                + a1 * bd[b_base + s_sb1]
                + a2 * bd[b_base + s_sb0]
                + a3 * bd[b_base + s_sb0 + s_sb1];
        }
    }
    a.data.copy_from_slice(&out);
    a.legs[sa0] = b.legs[fb0];
    a.legs[sa1] = b.legs[fb1];
    [fb0, fb1]
}

fn find_r4_partner(
    tensors: &[Tensor],
    u: usize,
    alive: &[bool],
    leg_holders: &[[usize; 2]],
    leg_count: &[u8],
    preserve_diagonal: bool,
) -> Option<(usize, [usize; 2], [usize; 2])> {
    let tu = &tensors[u];
    let mut candidates = [(usize::MAX, 0usize); 4];
    let mut cand_len = 0usize;
    for ax in 0..4 {
        let leg = tu.legs[ax];
        if leg_count[leg] != 2 {
            continue;
        }
        let v = other_holder(leg_holders[leg], u);
        if v == u || !alive[v] {
            continue;
        }
        if let Some(&(_, first_ax)) = candidates[..cand_len].iter().find(|&&(c, _)| c == v) {
            let tv = &tensors[v];
            if tv.shape.as_slice() != [2, 2, 2, 2]
                || !has_distinct_legs(&tv.legs)
                || shared_leg_count(&tu.legs, &tv.legs) != 2
            {
                continue;
            }
            let sa = [first_ax, ax];
            let sb0 = tv
                .legs
                .iter()
                .position(|&l| l == tu.legs[sa[0]])
                .expect("shared leg exists on partner");
            let sb1 = tv
                .legs
                .iter()
                .position(|&l| l == tu.legs[sa[1]])
                .expect("shared leg exists on partner");
            let sb = [sb0, sb1];
            if preserve_diagonal {
                let diag_u = is_diagonal_rank4(tu);
                let diag_v = is_diagonal_rank4(tv);
                if diag_u != diag_v {
                    continue;
                }
                if diag_u && (sa[0] ^ 2 == sa[1] || sb[0] ^ 2 == sb[1]) {
                    continue;
                }
            }
            return Some((v, sa, sb));
        }
        candidates[cand_len] = (v, ax);
        cand_len += 1;
    }
    None
}

fn has_stage_b_work_with_tables(
    tensors: &[Tensor],
    alive: &[bool],
    leg_holders: &[[usize; 2]],
    leg_count: &[u8],
) -> bool {
    for (u, t) in tensors.iter().enumerate() {
        if !alive[u] || !is_diagonal_rank4(t) {
            continue;
        }
        let mut r4_neighbors = [usize::MAX; 4];
        let mut r4_len = 0usize;
        for &leg in &t.legs {
            if leg_count[leg] != 2 {
                continue;
            }
            let v = other_holder(leg_holders[leg], u);
            if v == u || !alive[v] {
                continue;
            }
            let other = &tensors[v];
            if other.shape.as_slice() == [2, 2]
                && has_distinct_legs(&other.legs)
                && shared_leg_count(&t.legs, &other.legs) == 1
            {
                return true;
            }
            if other.shape.as_slice() == [2, 2, 2, 2]
                && has_distinct_legs(&other.legs)
                && !is_diagonal_rank4(other)
            {
                if r4_neighbors[..r4_len].contains(&v)
                    && shared_leg_count(&t.legs, &other.legs) == 2
                {
                    return true;
                }
                r4_neighbors[r4_len] = v;
                r4_len += 1;
            }
        }
    }
    false
}

/// Locally compact small rank-1, rank-2, and rank-4 tensors across degree-2
/// internal legs to fixed point, preserving every open leg id and never
/// inventing new leg ids.
///
/// When `preserve_diagonal` is true, diagonal `[2, 2, 2, 2]` tensors absorb
/// only diagonal `[2, 2]` neighbors and merge only with other diagonal
/// `[2, 2, 2, 2]` tensors so downstream diagonal splitting remains intact.
/// `CompactResult::has_stage_b_work` reports whether a subsequent call with
/// `preserve_diagonal = false` can compact further.
pub(super) fn compact_tensors(tensors: &mut Vec<Tensor>, preserve_diagonal: bool) -> CompactResult {
    let n = tensors.len();
    if n <= 1 {
        return CompactResult {
            #[cfg(test)]
            changed: false,
            has_stage_b_work: false,
        };
    }

    let mut has_rank2 = false;
    let mut rank4_count = 0usize;
    let mut max_leg = 0usize;
    for t in tensors.iter() {
        if t.shape.as_slice() == [2, 2] {
            has_rank2 = true;
        } else if t.shape.as_slice() == [2, 2, 2, 2] {
            rank4_count += 1;
        }
        for &leg in &t.legs {
            max_leg = max_leg.max(leg);
        }
    }
    if !has_rank2 && rank4_count < 2 {
        return CompactResult {
            #[cfg(test)]
            changed: false,
            has_stage_b_work: false,
        };
    }

    let mut leg_holders = vec![[usize::MAX; 2]; max_leg + 1];
    let mut leg_count = vec![0u8; max_leg + 1];
    for (idx, t) in tensors.iter().enumerate() {
        for &leg in &t.legs {
            let c = leg_count[leg];
            if c < 2 {
                leg_holders[leg][c as usize] = idx;
            }
            leg_count[leg] = c.saturating_add(1);
        }
    }

    let mut alive = vec![true; n];
    let mut any_changed = false;

    loop {
        let mut progress = false;

        if has_rank2 {
            // Pass 1: R2 ([2] + [2, 2]) and R1 ([2, 2] + [2, 2]).
            for u in 0..n {
                if !alive[u] {
                    continue;
                }
                if tensors[u].shape.as_slice() == [2] {
                    while leg_count[tensors[u].legs[0]] == 2 {
                        let leg = tensors[u].legs[0];
                        let v = other_holder(leg_holders[leg], u);
                        if v == u
                            || !alive[v]
                            || tensors[v].shape.as_slice() != [2, 2]
                            || !has_distinct_legs(&tensors[v].legs)
                        {
                            break;
                        }
                        let sm = usize::from(tensors[v].legs[1] == leg);
                        let free_leg = tensors[v].legs[1 - sm];
                        let (tu, tv) = split_pair_mut(tensors, u, v);
                        contract_r2_in_place(tu, tv, sm);
                        retire_leg_and_move_holder(
                            &mut leg_holders,
                            &mut leg_count,
                            leg,
                            free_leg,
                            v,
                            u,
                        );
                        alive[v] = false;
                        progress = true;
                    }
                } else if tensors[u].shape.as_slice() == [2, 2]
                    && has_distinct_legs(&tensors[u].legs)
                {
                    let mut merged = true;
                    while merged {
                        merged = false;
                        for sa in 0..2 {
                            let leg = tensors[u].legs[sa];
                            if leg_count[leg] != 2 {
                                continue;
                            }
                            let v = other_holder(leg_holders[leg], u);
                            if v == u || !alive[v] {
                                continue;
                            }
                            if tensors[v].shape.as_slice() == [2, 2]
                                && has_distinct_legs(&tensors[v].legs)
                                && shared_leg_count(&tensors[u].legs, &tensors[v].legs) == 1
                            {
                                let sb = usize::from(tensors[v].legs[1] == leg);
                                let free_leg = tensors[v].legs[1 - sb];
                                let (tu, tv) = split_pair_mut(tensors, u, v);
                                contract_r1_in_place(tu, sa, tv, sb);
                                retire_leg_and_move_holder(
                                    &mut leg_holders,
                                    &mut leg_count,
                                    leg,
                                    free_leg,
                                    v,
                                    u,
                                );
                                alive[v] = false;
                                progress = true;
                                merged = true;
                                break;
                            }
                        }
                    }
                }
            }

            // Pass 2: R3 ([2, 2] into [2, 2, 2, 2]).
            for u in 0..n {
                if !alive[u]
                    || tensors[u].shape.as_slice() != [2, 2, 2, 2]
                    || !has_distinct_legs(&tensors[u].legs)
                {
                    continue;
                }
                for st in 0..4 {
                    loop {
                        let leg = tensors[u].legs[st];
                        if leg_count[leg] != 2 {
                            break;
                        }
                        let v = other_holder(leg_holders[leg], u);
                        if v == u
                            || !alive[v]
                            || tensors[v].shape.as_slice() != [2, 2]
                            || !has_distinct_legs(&tensors[v].legs)
                            || shared_leg_count(&tensors[u].legs, &tensors[v].legs) != 1
                        {
                            break;
                        }
                        if preserve_diagonal
                            && is_diagonal_rank4(&tensors[u])
                            && !is_diagonal_rank2(&tensors[v])
                        {
                            break;
                        }
                        let sm = usize::from(tensors[v].legs[1] == leg);
                        let free_leg = tensors[v].legs[1 - sm];
                        let (tu, tv) = split_pair_mut(tensors, u, v);
                        contract_r3_in_place(tu, st, tv, sm);
                        retire_leg_and_move_holder(
                            &mut leg_holders,
                            &mut leg_count,
                            leg,
                            free_leg,
                            v,
                            u,
                        );
                        alive[v] = false;
                        progress = true;
                    }
                }
            }
        }

        // Pass 3: R4 (two [2, 2, 2, 2] tensors sharing two internal legs).
        if rank4_count >= 2 {
            for u in 0..n {
                if !alive[u]
                    || tensors[u].shape.as_slice() != [2, 2, 2, 2]
                    || !has_distinct_legs(&tensors[u].legs)
                {
                    continue;
                }
                while let Some((v, sa, sb)) = find_r4_partner(
                    tensors,
                    u,
                    &alive,
                    &leg_holders,
                    &leg_count,
                    preserve_diagonal,
                ) {
                    let l_s0 = tensors[u].legs[sa[0]];
                    let l_s1 = tensors[u].legs[sa[1]];
                    let (tu, tv) = split_pair_mut(tensors, u, v);
                    let [fb0, fb1] = contract_r4_in_place(tu, sa, tv, sb);
                    let l_fb0 = tv.legs[fb0];
                    let l_fb1 = tv.legs[fb1];
                    retire_leg_and_move_holder(&mut leg_holders, &mut leg_count, l_s0, l_fb0, v, u);
                    retire_leg_and_move_holder(&mut leg_holders, &mut leg_count, l_s1, l_fb1, v, u);
                    alive[v] = false;
                    progress = true;
                }
            }
        }

        if !progress {
            break;
        }
        any_changed = true;
    }

    let has_stage_b_work = preserve_diagonal
        && rank4_count > 0
        && has_stage_b_work_with_tables(tensors, &alive, &leg_holders, &leg_count);

    if any_changed {
        let mut idx = 0usize;
        tensors.retain(|_| {
            let keep = alive[idx];
            idx += 1;
            keep
        });
    }

    CompactResult {
        #[cfg(test)]
        changed: any_changed,
        has_stage_b_work,
    }
}

pub(super) fn double_ket_owned(ket: Vec<Tensor>, bra_legs: &[LegId]) -> Vec<Tensor> {
    let mut network = Vec::with_capacity(ket.len() * 2);
    for tensor in ket {
        let bra = Tensor {
            data: tensor.data.iter().map(Complex64::conj).collect(),
            shape: tensor.shape.clone(),
            legs: tensor.legs.iter().map(|&leg| bra_legs[leg]).collect(),
        };
        network.push(tensor);
        network.push(bra);
    }
    network
}

/// Choose between a Stage B network whose greedy plan cleared refinement
/// thresholds and low-rank splitting on `diag_net`, without triggering HyperCut
/// when splitting still exceeds refinement thresholds.
fn resolve_stage_b_fast_path(
    mut diag_net: Vec<Tensor>,
    diag_boundary_start: usize,
    diag_greedy_peak: usize,
    allow_non_diag_rank2: bool,
    fused_net: Vec<Tensor>,
    fused_boundary_start: usize,
    fused_greedy: ContractionPlan,
) -> (Vec<Tensor>, usize, ContractionPlan) {
    if open_output_elements(&diag_net) < diag_greedy_peak
        && split_rank4_with_mode(&mut diag_net, allow_non_diag_rank2)
    {
        let split_greedy = greedy_plan(&diag_net);
        if !needs_refinement(&split_greedy) {
            let split_plan = refine_plan(&diag_net, split_greedy);
            let fused_plan = refine_plan(&fused_net, fused_greedy);
            if (split_plan.peak, split_plan.total) < (fused_plan.peak, fused_plan.total) {
                return (diag_net, diag_boundary_start, split_plan);
            }
            return (fused_net, fused_boundary_start, fused_plan);
        }
    }
    let fused_plan = refine_plan(&fused_net, fused_greedy);
    (fused_net, fused_boundary_start, fused_plan)
}

/// Compact a ket cone with Stage A (`preserve_diagonal = true`), double it
/// against `bra_legs`, append optional boundary tensors, and plan the network.
///
/// When Stage B (`preserve_diagonal = false`) can compact further:
/// - If Stage A's greedy plan triggers refinement, Stage B competes against
///   low-rank splitting on Stage A, taking a fast path if Stage B stays under
///   the refinement thresholds and beats any unrefined split.
/// - Otherwise, if `unrefined_stage_b_min_total` is met, Stage B runs and is
///   chosen whenever its plan has lower or equal `(peak, total)`.
///
/// Returns `(network, boundary_start, plan)`.
pub(super) fn plan_compacted_doubled(
    mut diag_ket: Vec<Tensor>,
    bra_legs: &[LegId],
    append_boundary: impl Fn(&mut Vec<Tensor>),
    unrefined_stage_b_min_total: Option<usize>,
) -> (Vec<Tensor>, usize, ContractionPlan) {
    let stage_a = compact_tensors(&mut diag_ket, true);
    let allow_non_diag_rank2 = has_branching_2q_topology(&diag_ket);
    let mut diag_net = double_ket_owned(diag_ket, bra_legs);
    let diag_boundary_start = diag_net.len();
    append_boundary(&mut diag_net);

    if !stage_a.has_stage_b_work {
        let plan = plan_network_with_mode(&mut diag_net, allow_non_diag_rank2);
        return (diag_net, diag_boundary_start, plan);
    }

    let greedy = greedy_plan(&diag_net);

    if !needs_refinement(&greedy) {
        if unrefined_stage_b_min_total.is_none_or(|min| greedy.total < min) {
            let plan = refine_plan(&diag_net, greedy);
            return (diag_net, diag_boundary_start, plan);
        }
        let mut fused_ket: Vec<Tensor> = diag_net[..diag_boundary_start]
            .iter()
            .step_by(2)
            .cloned()
            .collect();
        compact_tensors(&mut fused_ket, false);
        let mut fused_net = double_ket_owned(fused_ket, bra_legs);
        let fused_boundary_start = fused_net.len();
        append_boundary(&mut fused_net);
        let fused_greedy = greedy_plan(&fused_net);
        if !needs_refinement(&fused_greedy) {
            let fused_plan = refine_plan(&fused_net, fused_greedy);
            let diag_plan = refine_plan(&diag_net, greedy);
            if (fused_plan.peak, fused_plan.total) <= (diag_plan.peak, diag_plan.total) {
                return (fused_net, fused_boundary_start, fused_plan);
            }
            return (diag_net, diag_boundary_start, diag_plan);
        }
        let diag_plan = refine_plan(&diag_net, greedy);
        return (diag_net, diag_boundary_start, diag_plan);
    }

    let mut fused_ket: Vec<Tensor> = diag_net[..diag_boundary_start]
        .iter()
        .step_by(2)
        .cloned()
        .collect();
    compact_tensors(&mut fused_ket, false);
    let mut fused_net = double_ket_owned(fused_ket, bra_legs);
    let fused_boundary_start = fused_net.len();
    append_boundary(&mut fused_net);
    let fused_greedy = greedy_plan(&fused_net);

    if (fused_greedy.peak, fused_greedy.total) < (greedy.peak, greedy.total)
        && !needs_refinement(&fused_greedy)
    {
        return resolve_stage_b_fast_path(
            diag_net,
            diag_boundary_start,
            greedy.peak,
            allow_non_diag_rank2,
            fused_net,
            fused_boundary_start,
            fused_greedy,
        );
    }

    #[cfg(feature = "parallel")]
    let (diag_plan, fused_plan) = if !crate::backend::serial_kernels() {
        rayon::join(
            || refine_network_with_mode(&mut diag_net, greedy, allow_non_diag_rank2),
            || refine_plan(&fused_net, fused_greedy),
        )
    } else {
        (
            refine_network_with_mode(&mut diag_net, greedy, allow_non_diag_rank2),
            refine_plan(&fused_net, fused_greedy),
        )
    };
    #[cfg(not(feature = "parallel"))]
    let (diag_plan, fused_plan) = (
        refine_network_with_mode(&mut diag_net, greedy, allow_non_diag_rank2),
        refine_plan(&fused_net, fused_greedy),
    );

    if !is_better_refined_plan(&diag_net, &diag_plan, &fused_net, &fused_plan) {
        (fused_net, fused_boundary_start, fused_plan)
    } else {
        (diag_net, diag_boundary_start, diag_plan)
    }
}

/// Compact a full statevector network with Stage A (`preserve_diagonal = true`),
/// advancing to Stage B when Stage A stays under the refinement thresholds or
/// competing Stage A (with low-rank splitting) against Stage B when refinement
/// triggers.
pub(super) fn plan_compacted_statevector(mut diag: Vec<Tensor>) -> (Vec<Tensor>, ContractionPlan) {
    let stage_a = compact_tensors(&mut diag, true);
    if !stage_a.has_stage_b_work {
        let plan = plan_network(&mut diag);
        return (diag, plan);
    }

    let greedy = greedy_plan(&diag);
    if !needs_refinement(&greedy) {
        compact_tensors(&mut diag, false);
        let plan = plan_network(&mut diag);
        return (diag, plan);
    }

    let mut fused = diag.clone();
    compact_tensors(&mut fused, false);
    let fused_greedy = greedy_plan(&fused);

    if (fused_greedy.peak, fused_greedy.total) < (greedy.peak, greedy.total)
        && !needs_refinement(&fused_greedy)
    {
        let allow_non_diag_rank2 = has_branching_2q_topology(&diag);
        let (net, _, plan) = resolve_stage_b_fast_path(
            diag,
            0,
            greedy.peak,
            allow_non_diag_rank2,
            fused,
            0,
            fused_greedy,
        );
        return (net, plan);
    }

    #[cfg(feature = "parallel")]
    let (diag_plan, fused_plan) = if !crate::backend::serial_kernels() {
        rayon::join(
            || refine_network(&mut diag, greedy),
            || refine_plan(&fused, fused_greedy),
        )
    } else {
        (
            refine_network(&mut diag, greedy),
            refine_plan(&fused, fused_greedy),
        )
    };
    #[cfg(not(feature = "parallel"))]
    let (diag_plan, fused_plan) = (
        refine_network(&mut diag, greedy),
        refine_plan(&fused, fused_greedy),
    );

    if !is_better_refined_plan(&diag, &diag_plan, &fused, &fused_plan) {
        (fused, fused_plan)
    } else {
        (diag, diag_plan)
    }
}
