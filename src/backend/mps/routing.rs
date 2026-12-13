//! Meet-in-the-middle SWAP routing and SWAP-network scheduling for non-adjacent
//! two-qubit gates, `BatchRzz`, and `Multi2q` on the MPS chain.

use num_complex::Complex64;
use smallvec::{SmallVec, smallvec};

use super::linalg::swap_gate_qubits;
use super::{MpsBackend, ZERO};
use crate::error::Result;
use crate::gates::Gate;

#[inline(always)]
fn svd_flops(rows: usize, cols: usize) -> u128 {
    let r = rows as u128;
    let c = cols as u128;
    r.saturating_mul(c).saturating_mul(r.min(c))
}

#[inline(always)]
fn center_entry(center: usize, left_site: usize) -> usize {
    if center <= left_site {
        left_site - center
    } else {
        center - left_site - 1
    }
}

/// Matrix for `SWAP * Rzz(theta)`, fusing a virtual SWAP with an `Rzz` edge
/// into one two-site operation.
#[inline]
fn rzz_swap_matrix(theta: f64) -> [[Complex64; 4]; 4] {
    let ps = Complex64::from_polar(1.0, -0.5 * theta);
    let pd = Complex64::from_polar(1.0, 0.5 * theta);
    let z = ZERO;
    [[ps, z, z, z], [z, z, pd, z], [z, pd, z, z], [z, z, z, ps]]
}

/// Matrix for `SWAP * G`, where `G` is already oriented for `(left_site, left_site + 1)`.
#[inline]
fn swap_after_gate(g: &[[Complex64; 4]; 4]) -> [[Complex64; 4]; 4] {
    [g[0], g[2], g[1], g[3]]
}

impl MpsBackend {
    /// Choose `(meet_bond, run_left_first)` for routing a two-qubit gate between
    /// sites `k` and `m` (`k + 1 < m`).
    ///
    /// Evaluates every candidate meeting bond `meet` in `k..m` by simulating the
    /// left leg (`k..meet`) and right leg (`(meet+1..m).rev()`) bond dimensions,
    /// picking the candidate with the lowest estimated SVD cost, breaking ties by
    /// lower bond growth and then fewer canonical center steps.
    pub(super) fn choose_swap_meeting(&self, k: usize, m: usize) -> (usize, bool) {
        let span = m - k;
        debug_assert!(span >= 2);
        let cap = self.max_bond_dim;

        let mut bonds: SmallVec<[usize; 64]> = SmallVec::with_capacity(span + 2);
        bonds.push(self.sites[k].bond_left);
        for s in k..=m {
            bonds.push(self.sites[s].bond_right);
        }

        let left_factor = if bonds[0] == 1 && bonds[1] == 1 {
            1usize
        } else {
            2usize
        };
        let right_factor = if bonds[span] == 1 && bonds[span + 1] == 1 {
            1usize
        } else {
            2usize
        };

        let mut left_cost: SmallVec<[u128; 64]> = smallvec![0u128; span];
        let mut left_end_bl: SmallVec<[usize; 64]> = smallvec![0usize; span];
        let mut left_growth: SmallVec<[u128; 64]> = smallvec![0u128; span];
        left_end_bl[0] = bonds[0];
        for step in 0..span - 1 {
            let bl = left_end_bl[step];
            let br = bonds[step + 2];
            let svd_r = bl.saturating_mul(2);
            let svd_c = br.saturating_mul(2);
            let cost = svd_flops(svd_r, svd_c);
            let next_bl = left_factor.saturating_mul(br).min(svd_r).min(cap);
            let growth = next_bl.saturating_sub(bonds[step + 1]) as u128;
            left_cost[step + 1] = left_cost[step].saturating_add(cost);
            left_end_bl[step + 1] = next_bl;
            left_growth[step + 1] = left_growth[step].saturating_add(growth);
        }

        let mut right_cost: SmallVec<[u128; 64]> = smallvec![0u128; span];
        let mut right_end_br: SmallVec<[usize; 64]> = smallvec![0usize; span];
        let mut right_growth: SmallVec<[u128; 64]> = smallvec![0u128; span];
        right_end_br[span - 1] = bonds[span + 1];
        for step in (0..span - 1).rev() {
            let bl = bonds[step + 1];
            let br = right_end_br[step + 1];
            let svd_r = bl.saturating_mul(2);
            let svd_c = br.saturating_mul(2);
            let cost = svd_flops(svd_r, svd_c);
            let next_br = right_factor.saturating_mul(bl).min(svd_c).min(cap);
            let growth = next_br.saturating_sub(bonds[step + 2]) as u128;
            right_cost[step] = right_cost[step + 1].saturating_add(cost);
            right_end_br[step] = next_br;
            right_growth[step] = right_growth[step + 1].saturating_add(growth);
        }

        let mut best_key = (u128::MAX, u128::MAX, usize::MAX);
        let mut best_meet = k;
        let mut best_left_first = false;

        for t in 0..span {
            let meet = k + t;
            let gate_cost = svd_flops(
                left_end_bl[t].saturating_mul(2),
                right_end_br[t].saturating_mul(2),
            );
            let total_cost = left_cost[t]
                .saturating_add(right_cost[t])
                .saturating_add(gate_cost);
            let total_growth = left_growth[t].saturating_add(right_growth[t]);

            let (walk_steps, left_first) = match self.center {
                None => (0usize, t > 0),
                Some(c) if t == 0 => {
                    let steps = center_entry(c, m - 1) + usize::from(c < m);
                    (steps, false)
                }
                Some(c) if t == span - 1 => {
                    let steps = center_entry(c, k) + usize::from(c > k);
                    (steps, true)
                }
                Some(c) => {
                    let steps_lr = center_entry(c, k) + usize::from(c > k) + (m - meet);
                    let steps_rl = center_entry(c, m - 1) + usize::from(c < m) + (meet - k + 1);
                    if steps_lr <= steps_rl {
                        (steps_lr, true)
                    } else {
                        (steps_rl, false)
                    }
                }
            };

            let key = (total_cost, total_growth, walk_steps);
            if key < best_key {
                best_key = key;
                best_meet = meet;
                best_left_first = left_first;
            }
        }

        (best_meet, best_left_first)
    }

    /// Estimate the total SVD cost of routing `(k, m)` through `choose_swap_meeting`.
    fn estimate_pair_routing_cost(&self, k: usize, m: usize) -> u128 {
        if m - k <= 1 {
            let bl = self.sites[k].bond_left;
            let br = self.sites[k + 1].bond_right;
            return svd_flops(bl.saturating_mul(2), br.saturating_mul(2));
        }
        let (meet, _) = self.choose_swap_meeting(k, m);
        let mut cost = 0u128;
        for s in k..meet {
            cost = cost.saturating_add(svd_flops(
                self.sites[s].bond_left.saturating_mul(2),
                self.sites[s + 1].bond_right.saturating_mul(2),
            ));
        }
        for s in meet + 1..m {
            cost = cost.saturating_add(svd_flops(
                self.sites[s].bond_left.saturating_mul(2),
                self.sites[s + 1].bond_right.saturating_mul(2),
            ));
        }
        cost.saturating_add(svd_flops(
            self.sites[meet].bond_left.saturating_mul(2),
            self.sites[meet + 1].bond_right.saturating_mul(2),
        ))
    }

    /// Route a non-adjacent two-qubit gate to its chosen meeting bond and apply it.
    pub(super) fn apply_routed_two_qubit_gate(
        &mut self,
        gate: &[[Complex64; 4]; 4],
        k: usize,
        m: usize,
        left_is_first: bool,
    ) -> Result<()> {
        let (meet, run_left_first) = self.choose_swap_meeting(k, m);
        let swap_mat = Gate::Swap.matrix_4x4();
        if run_left_first {
            for s in k..meet {
                self.apply_virtual_swap(s, &swap_mat)?;
            }
            for s in (meet + 1..m).rev() {
                self.apply_virtual_swap(s, &swap_mat)?;
            }
        } else {
            for s in (meet + 1..m).rev() {
                self.apply_virtual_swap(s, &swap_mat)?;
            }
            for s in k..meet {
                self.apply_virtual_swap(s, &swap_mat)?;
            }
        }
        self.apply_adjacent_two_qubit(gate, meet, left_is_first)
    }

    /// Whether a `BatchRzz` list contains at least two entries with at least one
    /// non-adjacent pair in the current site layout.
    pub(super) fn batch_rzz_needs_routing(&self, edges: &[(usize, usize, f64)]) -> bool {
        edges.len() >= 2
            && edges.iter().any(|&(q0, q1, _)| {
                self.site_for_logical(q0)
                    .abs_diff(self.site_for_logical(q1))
                    > 1
            })
    }

    /// Whether a `Multi2q` list contains at least two entries with at least one
    /// non-adjacent pair in the current site layout.
    pub(super) fn multi2q_needs_routing(
        &self,
        gates: &[(usize, usize, [[Complex64; 4]; 4])],
    ) -> bool {
        gates.len() >= 2
            && gates.iter().any(|&(q0, q1, _)| {
                self.site_for_logical(q0)
                    .abs_diff(self.site_for_logical(q1))
                    > 1
            })
    }

    /// Execute a `BatchRzz` containing non-adjacent edges using either an odd-even
    /// SWAP network (fusing `Rzz * SWAP`) or greedy shortest-distance routing with
    /// opportunistic `Rzz * SWAP` fusion, picking whichever performs fewer two-site
    /// operations on the current layout.
    pub(super) fn apply_batch_rzz_scheduled(
        &mut self,
        edges: &[(usize, usize, f64)],
    ) -> Result<()> {
        // Combine duplicate unordered pairs by summing angles (all Rzz gates commute).
        let mut combined: Vec<(usize, usize, f64)> = Vec::with_capacity(edges.len());
        for &(q0, q1, theta) in edges {
            if q0 == q1 {
                continue;
            }
            let (a, b) = if q0 < q1 { (q0, q1) } else { (q1, q0) };
            if let Some(existing) = combined.iter_mut().find(|e| e.0 == a && e.1 == b) {
                existing.2 += theta;
            } else {
                combined.push((a, b, theta));
            }
        }
        if combined.is_empty() {
            return Ok(());
        }

        let (oddeven_ops, oddeven_start_parity) = self.simulate_batch_rzz_oddeven(&combined);
        let greedy_ops = self.estimate_batch_rzz_greedy_ops(&combined);

        if oddeven_ops <= greedy_ops {
            self.execute_batch_rzz_oddeven(&combined, oddeven_start_parity)
        } else {
            self.execute_batch_rzz_greedy(&combined)
        }
    }

    /// Dry-run odd-even SWAP network on a copy of the layout, returning
    /// `(total_2q_ops, best_start_parity)`.
    fn simulate_batch_rzz_oddeven(&self, edges: &[(usize, usize, f64)]) -> (usize, usize) {
        let mut best = (usize::MAX, 0usize);
        for start_parity in [0usize, 1usize] {
            let mut s2l = self.site_to_logical.clone();
            let mut l2s = self.logical_to_site.clone();
            let mut pending: Vec<(usize, usize)> = edges.iter().map(|&(a, b, _)| (a, b)).collect();
            let mut ops = 0usize;

            let max_layers = s2l.len().saturating_add(1);
            for step in 0..max_layers {
                if pending.is_empty() {
                    break;
                }
                let (mut lo, mut hi) = (usize::MAX, 0usize);
                for &(a, b) in &pending {
                    let pa = l2s[a];
                    let pb = l2s[b];
                    lo = lo.min(pa).min(pb);
                    hi = hi.max(pa).max(pb);
                }
                let parity = (step + start_parity) & 1;
                let first_bond = if lo & 1 == parity { lo } else { lo + 1 };
                if first_bond >= hi {
                    continue;
                }

                // Count edges covered by this layer before deciding whether to swap.
                let mut layer_hits = 0usize;
                let mut s = first_bond;
                while s < hi {
                    let la = s2l[s];
                    let lb = s2l[s + 1];
                    let key = if la < lb { (la, lb) } else { (lb, la) };
                    if pending.contains(&key) {
                        layer_hits += 1;
                    }
                    s += 2;
                }

                let final_layer = layer_hits == pending.len();
                let mut s = first_bond;
                while s < hi {
                    let la = s2l[s];
                    let lb = s2l[s + 1];
                    let key = if la < lb { (la, lb) } else { (lb, la) };
                    if let Some(pos) = pending.iter().position(|&e| e == key) {
                        pending.swap_remove(pos);
                        ops += 1;
                        if !final_layer {
                            s2l.swap(s, s + 1);
                            l2s[la] = s + 1;
                            l2s[lb] = s;
                        }
                    } else if !final_layer {
                        ops += 1;
                        s2l.swap(s, s + 1);
                        l2s[la] = s + 1;
                        l2s[lb] = s;
                    }
                    s += 2;
                }
            }

            if pending.is_empty() && ops < best.0 {
                best = (ops, start_parity);
            }
        }
        best
    }

    fn estimate_batch_rzz_greedy_ops(&self, edges: &[(usize, usize, f64)]) -> usize {
        let mut s2l = self.site_to_logical.clone();
        let mut l2s = self.logical_to_site.clone();
        let mut pending: Vec<(usize, usize)> = edges.iter().map(|&(a, b, _)| (a, b)).collect();
        let mut ops = 0usize;

        while !pending.is_empty() {
            // Flush all currently adjacent edges.
            let mut i = 0;
            while i < pending.len() {
                let (a, b) = pending[i];
                if l2s[a].abs_diff(l2s[b]) == 1 {
                    pending.swap_remove(i);
                    ops += 1;
                } else {
                    i += 1;
                }
            }
            if pending.is_empty() {
                break;
            }
            // Pick shortest-distance remaining edge and bubble it toward the midpoint.
            let best_idx = (0..pending.len())
                .min_by_key(|&idx| {
                    let (a, b) = pending[idx];
                    l2s[a].abs_diff(l2s[b])
                })
                .unwrap();
            let (a, b) = pending.swap_remove(best_idx);
            let k = l2s[a].min(l2s[b]);
            let m = l2s[a].max(l2s[b]);
            let meet = (k + m) / 2;
            let do_swap = |s: usize,
                           s2l: &mut [usize],
                           l2s: &mut [usize],
                           pending: &mut Vec<(usize, usize)>| {
                let la = s2l[s];
                let lb = s2l[s + 1];
                let key = if la < lb { (la, lb) } else { (lb, la) };
                if let Some(pos) = pending.iter().position(|&e| e == key) {
                    pending.swap_remove(pos);
                }
                s2l.swap(s, s + 1);
                l2s[la] = s + 1;
                l2s[lb] = s;
            };
            for s in k..meet {
                do_swap(s, &mut s2l, &mut l2s, &mut pending);
                ops += 1;
            }
            for s in (meet + 1..m).rev() {
                do_swap(s, &mut s2l, &mut l2s, &mut pending);
                ops += 1;
            }
            ops += 1;
        }
        ops
    }

    fn execute_batch_rzz_oddeven(
        &mut self,
        edges: &[(usize, usize, f64)],
        start_parity: usize,
    ) -> Result<()> {
        let mut pending: Vec<(usize, usize, f64)> = edges.to_vec();
        let swap_mat = Gate::Swap.matrix_4x4();
        let max_layers = self.num_qubits.saturating_add(1);

        for step in 0..max_layers {
            if pending.is_empty() {
                break;
            }
            let (mut lo, mut hi) = (usize::MAX, 0usize);
            for &(a, b, _) in &pending {
                let pa = self.site_for_logical(a);
                let pb = self.site_for_logical(b);
                lo = lo.min(pa).min(pb);
                hi = hi.max(pa).max(pb);
            }
            let parity = (step + start_parity) & 1;
            let first_bond = if lo & 1 == parity { lo } else { lo + 1 };
            if first_bond >= hi {
                continue;
            }

            let mut layer_ops: Vec<(usize, Option<f64>)> = Vec::new();
            let mut hit_count = 0usize;
            let mut s = first_bond;
            while s < hi {
                let la = self.site_to_logical[s];
                let lb = self.site_to_logical[s + 1];
                let (a, b) = if la < lb { (la, lb) } else { (lb, la) };
                if let Some(pos) = pending.iter().position(|e| e.0 == a && e.1 == b) {
                    let (_, _, theta) = pending.swap_remove(pos);
                    layer_ops.push((s, Some(theta)));
                    hit_count += 1;
                } else {
                    layer_ops.push((s, None));
                }
                s += 2;
            }

            let final_layer = pending.is_empty();
            if final_layer {
                layer_ops.retain(|&(_, theta)| theta.is_some());
            } else if hit_count == 0 && layer_ops.is_empty() {
                continue;
            }
            if layer_ops.is_empty() {
                continue;
            }

            // Sweep layer from whichever end the orthogonality center is closer to.
            if layer_ops.len() > 1
                && self.entry_steps(layer_ops[layer_ops.len() - 1].0)
                    < self.entry_steps(layer_ops[0].0)
            {
                layer_ops.reverse();
            }

            for (s, theta_opt) in layer_ops {
                match (theta_opt, final_layer) {
                    (Some(theta), true) => {
                        let mat = Gate::Rzz(theta).matrix_4x4();
                        self.apply_adjacent_two_qubit(&mat, s, true)?;
                    }
                    (Some(theta), false) => {
                        let mat = rzz_swap_matrix(theta);
                        self.apply_adjacent_two_qubit(&mat, s, true)?;
                        self.swap_layout_labels(s);
                    }
                    (None, false) => {
                        self.apply_virtual_swap(s, &swap_mat)?;
                    }
                    (None, true) => {}
                }
            }
        }

        // Safety fallback if any edge survived (should never trigger for valid spans).
        for (a, b, theta) in pending {
            let mat = Gate::Rzz(theta).matrix_4x4();
            self.apply_two_qubit_gate(&mat, a, b)?;
        }
        Ok(())
    }

    fn execute_batch_rzz_greedy(&mut self, edges: &[(usize, usize, f64)]) -> Result<()> {
        let mut pending: Vec<(usize, usize, f64)> = edges.to_vec();
        let swap_mat = Gate::Swap.matrix_4x4();

        while !pending.is_empty() {
            // Flush all currently adjacent edges in center-nearest order.
            let mut adj: Vec<(usize, f64)> = Vec::new();
            let mut i = 0;
            while i < pending.len() {
                let (a, b, theta) = pending[i];
                let pa = self.site_for_logical(a);
                let pb = self.site_for_logical(b);
                if pa.abs_diff(pb) == 1 {
                    pending.swap_remove(i);
                    adj.push((pa.min(pb), theta));
                } else {
                    i += 1;
                }
            }
            if !adj.is_empty() {
                adj.sort_unstable_by_key(|&(s, _)| s);
                if adj.len() > 1
                    && self.entry_steps(adj[adj.len() - 1].0) < self.entry_steps(adj[0].0)
                {
                    adj.reverse();
                }
                for (s, theta) in adj {
                    let mat = Gate::Rzz(theta).matrix_4x4();
                    self.apply_adjacent_two_qubit(&mat, s, true)?;
                }
                continue;
            }

            let best_idx = (0..pending.len())
                .min_by_key(|&idx| {
                    let (a, b, _) = pending[idx];
                    let pa = self.site_for_logical(a);
                    let pb = self.site_for_logical(b);
                    let k = pa.min(pb);
                    let m = pa.max(pb);
                    (m - k, self.estimate_pair_routing_cost(k, m), idx)
                })
                .unwrap();
            let (a, b, theta) = pending.swap_remove(best_idx);
            let pa = self.site_for_logical(a);
            let pb = self.site_for_logical(b);
            let k = pa.min(pb);
            let m = pa.max(pb);
            let (meet, run_left_first) = self.choose_swap_meeting(k, m);

            let swap_or_fuse =
                |mps: &mut Self, s: usize, pending: &mut Vec<(usize, usize, f64)>| -> Result<()> {
                    let la = mps.site_to_logical[s];
                    let lb = mps.site_to_logical[s + 1];
                    let (u, v) = if la < lb { (la, lb) } else { (lb, la) };
                    if let Some(pos) = pending.iter().position(|e| e.0 == u && e.1 == v) {
                        let (_, _, edge_theta) = pending.swap_remove(pos);
                        let fused = rzz_swap_matrix(edge_theta);
                        mps.apply_adjacent_two_qubit(&fused, s, true)?;
                        mps.swap_layout_labels(s);
                    } else {
                        mps.apply_virtual_swap(s, &swap_mat)?;
                    }
                    Ok(())
                };

            if run_left_first {
                for s in k..meet {
                    swap_or_fuse(self, s, &mut pending)?;
                }
                for s in (meet + 1..m).rev() {
                    swap_or_fuse(self, s, &mut pending)?;
                }
            } else {
                for s in (meet + 1..m).rev() {
                    swap_or_fuse(self, s, &mut pending)?;
                }
                for s in k..meet {
                    swap_or_fuse(self, s, &mut pending)?;
                }
            }
            let mat = Gate::Rzz(theta).matrix_4x4();
            self.apply_adjacent_two_qubit(&mat, meet, true)?;
        }
        Ok(())
    }

    /// Execute a `Multi2q` containing non-adjacent pairs while preserving exact
    /// dependency order on shared qubits: flushes ready adjacent pairs first, routes
    /// the shortest-distance ready pair via meet-in-the-middle SWAPs, and fuses any
    /// ready disjoint gate encountered during a passing SWAP.
    pub(super) fn apply_multi2q_scheduled(
        &mut self,
        gates: &[(usize, usize, [[Complex64; 4]; 4])],
    ) -> Result<()> {
        let count = gates.len();
        let mut done = vec![false; count];
        let mut remaining = count;
        let swap_mat = Gate::Swap.matrix_4x4();

        let is_ready = |idx: usize, done: &[bool]| -> bool {
            if done[idx] {
                return false;
            }
            let (q0, q1, _) = gates[idx];
            for j in 0..idx {
                if !done[j] {
                    let (p0, p1, _) = gates[j];
                    if p0 == q0 || p0 == q1 || p1 == q0 || p1 == q1 {
                        return false;
                    }
                }
            }
            true
        };

        while remaining > 0 {
            let mut ready_adj: Vec<(usize, usize, bool)> = Vec::new();
            for (idx, &(q0, q1, _)) in gates.iter().enumerate() {
                if !is_ready(idx, &done) {
                    continue;
                }
                let p0 = self.site_for_logical(q0);
                let p1 = self.site_for_logical(q1);
                if p0.abs_diff(p1) == 1 {
                    ready_adj.push((p0.min(p1), idx, p0 < p1));
                }
            }
            if !ready_adj.is_empty() {
                ready_adj.sort_unstable_by_key(|&(left, _, _)| left);
                if ready_adj.len() > 1
                    && self.entry_steps(ready_adj[ready_adj.len() - 1].0)
                        < self.entry_steps(ready_adj[0].0)
                {
                    ready_adj.reverse();
                }
                for (left_site, idx, left_is_first) in ready_adj {
                    self.apply_adjacent_two_qubit(&gates[idx].2, left_site, left_is_first)?;
                    done[idx] = true;
                    remaining -= 1;
                }
                continue;
            }

            let best_idx = (0..count)
                .filter(|&idx| is_ready(idx, &done))
                .min_by_key(|&idx| {
                    let (q0, q1, _) = gates[idx];
                    let p0 = self.site_for_logical(q0);
                    let p1 = self.site_for_logical(q1);
                    let k = p0.min(p1);
                    let m = p0.max(p1);
                    (m - k, self.estimate_pair_routing_cost(k, m), idx)
                })
                .expect("at least one unapplied gate is ready");

            let (q0, q1, ref mat) = gates[best_idx];
            let p0 = self.site_for_logical(q0);
            let p1 = self.site_for_logical(q1);
            let k = p0.min(p1);
            let m = p0.max(p1);
            let left_is_first = p0 < p1;
            let (meet, run_left_first) = self.choose_swap_meeting(k, m);

            let swap_or_fuse = |mps: &mut Self,
                                s: usize,
                                done: &mut [bool],
                                remaining: &mut usize|
             -> Result<()> {
                let la = mps.site_to_logical[s];
                let lb = mps.site_to_logical[s + 1];
                let match_idx = (0..count).find(|&idx| {
                    if !is_ready(idx, done) {
                        return false;
                    }
                    let (a, b, _) = gates[idx];
                    (a == la && b == lb) || (a == lb && b == la)
                });
                if let Some(r_idx) = match_idx {
                    let (a, _, ref r_mat) = gates[r_idx];
                    let oriented = if a == la {
                        *r_mat
                    } else {
                        swap_gate_qubits(r_mat)
                    };
                    let fused = swap_after_gate(&oriented);
                    mps.apply_adjacent_two_qubit(&fused, s, true)?;
                    mps.swap_layout_labels(s);
                    done[r_idx] = true;
                    *remaining -= 1;
                } else {
                    mps.apply_virtual_swap(s, &swap_mat)?;
                }
                Ok(())
            };

            if run_left_first {
                for s in k..meet {
                    swap_or_fuse(self, s, &mut done, &mut remaining)?;
                }
                for s in (meet + 1..m).rev() {
                    swap_or_fuse(self, s, &mut done, &mut remaining)?;
                }
            } else {
                for s in (meet + 1..m).rev() {
                    swap_or_fuse(self, s, &mut done, &mut remaining)?;
                }
                for s in k..meet {
                    swap_or_fuse(self, s, &mut done, &mut remaining)?;
                }
            }
            self.apply_adjacent_two_qubit(mat, meet, left_is_first)?;
            done[best_idx] = true;
            remaining -= 1;
        }
        Ok(())
    }
}
