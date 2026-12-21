//! Center-ordered layer sweeping, meet-in-the-middle SWAP routing, and single-site
//! marginals for [`MpoBackend`].

use std::f64::consts::SQRT_2;

use smallvec::{SmallVec, smallvec};

use super::ptm::{
    IDENTITY_PTM_1Q, RESET_PTM_1Q, compose_1q_ptm, fold_1q_channel_into_1q_ptm, ptm_1q_from_unitary,
};
use super::{MpoBackend, NORM_CLAMP_MIN};
use crate::circuit::Instruction;
use crate::circuit::noise::NoiseEvent;
use crate::error::Result;
use crate::gates::Gate;

type Pending1q = ([[f64; 4]; 4], bool);

impl MpoBackend {
    fn flush_pending_1q_qubit(&mut self, pending_1q: &mut [Option<Pending1q>], qubit: usize) {
        if let Some((ptm, dirty)) = pending_1q[qubit].take() {
            let site = self.site_for_logical(qubit);
            if dirty {
                self.mark_site_dirty(site);
            }
            self.apply_1q_ptm(site, &ptm);
        }
    }

    fn flush_all_pending_1q(&mut self, pending_1q: &mut [Option<Pending1q>]) {
        for qubit in 0..pending_1q.len() {
            self.flush_pending_1q_qubit(pending_1q, qubit);
        }
    }

    fn accumulate_pending_1q(
        pending_1q: &mut [Option<Pending1q>],
        qubit: usize,
        ptm: [[f64; 4]; 4],
        dirty: bool,
    ) {
        pending_1q[qubit] = Some(match pending_1q[qubit] {
            None => (ptm, dirty),
            Some((prev, prev_dirty)) => (compose_1q_ptm(&ptm, &prev), prev_dirty || dirty),
        });
    }

    fn try_absorb_local_1q(
        inst: &Instruction,
        events: &[NoiseEvent],
        pending_1q: &mut [Option<Pending1q>],
    ) -> Result<bool> {
        match inst {
            Instruction::Gate { gate, targets } => match gate {
                Gate::Id => {
                    if events.is_empty() {
                        return Ok(true);
                    }
                    if let Some(&q0) = targets.first()
                        && events
                            .iter()
                            .all(|ev| ev.qubits.len() == 1 && ev.qubits[0] == q0)
                    {
                        let mut ptm = IDENTITY_PTM_1Q;
                        for ev in events {
                            fold_1q_channel_into_1q_ptm(&mut ptm, &ev.channel)?;
                        }
                        Self::accumulate_pending_1q(pending_1q, q0, ptm, true);
                        return Ok(true);
                    }
                    Ok(false)
                }
                Gate::X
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
                | Gate::Fused(_) => {
                    let q0 = targets[0];
                    if events
                        .iter()
                        .all(|ev| ev.qubits.len() == 1 && ev.qubits[0] == q0)
                    {
                        let mut ptm = ptm_1q_from_unitary(&gate.matrix_2x2());
                        let mut dirty = false;
                        for ev in events {
                            fold_1q_channel_into_1q_ptm(&mut ptm, &ev.channel)?;
                            dirty = true;
                        }
                        Self::accumulate_pending_1q(pending_1q, q0, ptm, dirty);
                        return Ok(true);
                    }
                    Ok(false)
                }
                Gate::Mcu(data) if targets.len() == 1 => {
                    let q0 = targets[0];
                    if events
                        .iter()
                        .all(|ev| ev.qubits.len() == 1 && ev.qubits[0] == q0)
                    {
                        let mut ptm = ptm_1q_from_unitary(&data.mat);
                        let mut dirty = false;
                        for ev in events {
                            fold_1q_channel_into_1q_ptm(&mut ptm, &ev.channel)?;
                            dirty = true;
                        }
                        Self::accumulate_pending_1q(pending_1q, q0, ptm, dirty);
                        return Ok(true);
                    }
                    Ok(false)
                }
                Gate::MultiFused(data) if events.is_empty() => {
                    for &(q, ref mat) in &data.gates {
                        let ptm = ptm_1q_from_unitary(mat);
                        Self::accumulate_pending_1q(pending_1q, q, ptm, false);
                    }
                    Ok(true)
                }
                _ => Ok(false),
            },
            Instruction::Reset { qubit } => {
                let q0 = *qubit;
                if events
                    .iter()
                    .all(|ev| ev.qubits.len() == 1 && ev.qubits[0] == q0)
                {
                    let mut ptm = RESET_PTM_1Q;
                    for ev in events {
                        fold_1q_channel_into_1q_ptm(&mut ptm, &ev.channel)?;
                    }
                    Self::accumulate_pending_1q(pending_1q, q0, ptm, true);
                    return Ok(true);
                }
                Ok(false)
            }
            _ => Ok(false),
        }
    }

    fn local_2q_qubits(inst: &Instruction, events: &[NoiseEvent]) -> Option<(usize, usize)> {
        let Instruction::Gate { gate, targets } = inst else {
            return None;
        };
        let is_2q = match gate {
            Gate::Swap | Gate::Cx | Gate::Cz | Gate::Rzz(_) | Gate::Cu(_) | Gate::Fused2q(_) => {
                true
            }
            Gate::Mcu(_) => targets.len() == 2,
            _ => false,
        };
        if !is_2q {
            return None;
        }
        let (q0, q1) = (targets[0], targets[1]);
        let local_events = events
            .iter()
            .all(|ev| ev.qubits.iter().all(|&q| q == q0 || q == q1));
        local_events.then_some((q0, q1))
    }

    /// Execute `instructions` with optional `noise_slices`, buffering commuting 1q PTMs
    /// and sweeping runs of disjoint adjacent 2q gates from whichever end is closer to
    /// the current orthogonality center.
    pub(super) fn evolve_instructions_center_ordered(
        &mut self,
        instructions: &[Instruction],
        noise_slices: Option<&[Vec<NoiseEvent>]>,
    ) -> Result<()> {
        let mut pending_1q: Vec<Option<([[f64; 4]; 4], bool)>> = vec![None; self.num_qubits];
        let mut i = 0usize;

        while i < instructions.len() {
            let events_i: &[NoiseEvent] = noise_slices.map_or(&[], |all| all[i].as_slice());

            if Self::try_absorb_local_1q(&instructions[i], events_i, &mut pending_1q)? {
                i += 1;
                continue;
            }

            // Scan a maximal run of mutually disjoint adjacent 2q gates with local noise
            // in strictly increasing or strictly decreasing chain order.
            if let Some((q0, q1)) = Self::local_2q_qubits(&instructions[i], events_i) {
                let p0 = self.site_for_logical(q0);
                let p1 = self.site_for_logical(q1);
                if p0.abs_diff(p1) == 1 {
                    let first_left = p0.min(p1);
                    let mut last_left = first_left;
                    let mut dir = 0i8; // 0 = unknown, 1 = ascending, -1 = descending
                    let mut run_end = i + 1;
                    while run_end < instructions.len() {
                        let evs: &[NoiseEvent] =
                            noise_slices.map_or(&[], |all| all[run_end].as_slice());
                        let Some((rq0, rq1)) = Self::local_2q_qubits(&instructions[run_end], evs)
                        else {
                            break;
                        };
                        let rp0 = self.site_for_logical(rq0);
                        let rp1 = self.site_for_logical(rq1);
                        if rp0.abs_diff(rp1) != 1 {
                            break;
                        }
                        let left = rp0.min(rp1);
                        if dir >= 0 && left >= last_left + 2 {
                            dir = 1;
                            last_left = left;
                            run_end += 1;
                        } else if dir <= 0 && last_left >= left + 2 {
                            dir = -1;
                            last_left = left;
                            run_end += 1;
                        } else {
                            break;
                        }
                    }

                    let run_len = run_end - i;
                    let reverse = if run_len >= 2 {
                        let center_pos = match self.center_range {
                            Some((lo, hi)) => (lo + hi) / 2,
                            None => 0,
                        };
                        center_pos.abs_diff(last_left) < center_pos.abs_diff(first_left)
                    } else {
                        false
                    };

                    if reverse {
                        for idx in (i..run_end).rev() {
                            let evs: &[NoiseEvent] =
                                noise_slices.map_or(&[], |all| all[idx].as_slice());
                            let (gq0, gq1) =
                                Self::local_2q_qubits(&instructions[idx], evs).unwrap();
                            self.flush_pending_1q_qubit(&mut pending_1q, gq0);
                            self.flush_pending_1q_qubit(&mut pending_1q, gq1);
                            self.apply_circuit_instruction_with_noise(&instructions[idx], evs)?;
                        }
                    } else {
                        for idx in i..run_end {
                            let evs: &[NoiseEvent] =
                                noise_slices.map_or(&[], |all| all[idx].as_slice());
                            let (gq0, gq1) =
                                Self::local_2q_qubits(&instructions[idx], evs).unwrap();
                            self.flush_pending_1q_qubit(&mut pending_1q, gq0);
                            self.flush_pending_1q_qubit(&mut pending_1q, gq1);
                            self.apply_circuit_instruction_with_noise(&instructions[idx], evs)?;
                        }
                    }
                    i = run_end;
                    continue;
                }

                // Non-adjacent 2q gate with local noise: flush only its two qubits before routing.
                self.flush_pending_1q_qubit(&mut pending_1q, q0);
                self.flush_pending_1q_qubit(&mut pending_1q, q1);
                self.apply_circuit_instruction_with_noise(&instructions[i], events_i)?;
                i += 1;
                continue;
            }

            // General instruction (multi-qubit, barrier, measure, or crosstalk noise).
            self.flush_all_pending_1q(&mut pending_1q);
            self.apply_circuit_instruction_with_noise(&instructions[i], events_i)?;
            i += 1;
        }

        self.flush_all_pending_1q(&mut pending_1q);
        Ok(())
    }

    /// Compute `(P(0), P(1))` for a single chain site in one pass without computing
    /// marginals for all `n` qubits.
    pub(super) fn single_site_marginal(&self, site_idx: usize) -> (f64, f64) {
        let n = self.sites.len();
        let mut left = vec![1.0f64];
        let mut next = Vec::new();
        for site in &self.sites[..site_idx] {
            let bl = site.bond_left;
            let br = site.bond_right;
            next.clear();
            next.resize(br, 0.0);
            for (alpha, &va) in left.iter().enumerate().take(bl) {
                let row = &site.data[alpha * (4 * br)..alpha * (4 * br) + br];
                let scaled = va * SQRT_2;
                for (dst, &w) in next.iter_mut().zip(row) {
                    *dst += scaled * w;
                }
            }
            std::mem::swap(&mut left, &mut next);
        }

        let mut right = vec![1.0f64];
        let mut prev = Vec::new();
        for site in self.sites[site_idx + 1..n].iter().rev() {
            let bl = site.bond_left;
            let br = site.bond_right;
            prev.clear();
            prev.resize(bl, 0.0);
            for (alpha, dst) in prev.iter_mut().enumerate().take(bl) {
                let row = &site.data[alpha * (4 * br)..alpha * (4 * br) + br];
                let sum: f64 = row.iter().zip(&right).map(|(&w, &r)| w * r).sum();
                *dst = sum * SQRT_2;
            }
            std::mem::swap(&mut right, &mut prev);
        }

        let site = &self.sites[site_idx];
        let bl = site.bond_left;
        let br = site.bond_right;
        let mut tr_val = 0.0;
        let mut z_val = 0.0;
        for (alpha, &lv) in left.iter().enumerate().take(bl) {
            let base = alpha * (4 * br);
            let r0 = &site.data[base..base + br];
            let r3 = &site.data[base + 3 * br..base + 4 * br];
            let mut dot0 = 0.0;
            let mut dot3 = 0.0;
            for ((&w0, &w3), &rv) in r0.iter().zip(r3).zip(&right) {
                dot0 += w0 * rv;
                dot3 += w3 * rv;
            }
            tr_val += lv * dot0;
            z_val += lv * dot3;
        }
        let tr = tr_val * SQRT_2;
        let ez = if tr.abs() > NORM_CLAMP_MIN {
            (z_val * SQRT_2 / tr).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let p0 = (0.5 * (1.0 + ez)).clamp(0.0, 1.0);
        let p1 = (1.0 - p0).clamp(0.0, 1.0);
        (p0, p1)
    }

    /// Choose `(meet_bond, run_left_first)` for routing a non-adjacent two-qubit PTM
    /// between sites `k` and `m` (`k + 1 < m`), minimizing estimated MPO SVD cost,
    /// then bond growth, then canonical center travel.
    pub(super) fn choose_swap_meeting(&self, k: usize, m: usize) -> (usize, bool) {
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
            4usize
        };
        let right_factor = if bonds[span] == 1 && bonds[span + 1] == 1 {
            1usize
        } else {
            4usize
        };

        let mut left_cost: SmallVec<[u128; 64]> = smallvec![0u128; span];
        let mut left_end_bl: SmallVec<[usize; 64]> = smallvec![0usize; span];
        let mut left_growth: SmallVec<[u128; 64]> = smallvec![0u128; span];
        left_end_bl[0] = bonds[0];
        for step in 0..span - 1 {
            let bl = left_end_bl[step];
            let br = bonds[step + 2];
            let svd_r = bl.saturating_mul(4);
            let svd_c = br.saturating_mul(4);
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
            let svd_r = bl.saturating_mul(4);
            let svd_c = br.saturating_mul(4);
            let cost = svd_flops(svd_r, svd_c);
            let next_br = right_factor.saturating_mul(bl).min(svd_c).min(cap);
            let growth = next_br.saturating_sub(bonds[step + 2]) as u128;
            right_cost[step] = right_cost[step + 1].saturating_add(cost);
            right_end_br[step] = next_br;
            right_growth[step] = right_growth[step + 1].saturating_add(growth);
        }

        let center_pos = self.center_range.map(|(lo, hi)| (lo + hi) / 2);
        let mut best_key = (u128::MAX, u128::MAX, usize::MAX);
        let mut best_meet = k;
        let mut best_left_first = false;

        for t in 0..span {
            let meet = k + t;
            let gate_cost = svd_flops(
                left_end_bl[t].saturating_mul(4),
                right_end_br[t].saturating_mul(4),
            );
            let total_cost = left_cost[t]
                .saturating_add(right_cost[t])
                .saturating_add(gate_cost);
            let total_growth = left_growth[t].saturating_add(right_growth[t]);

            let (walk_steps, left_first) = match center_pos {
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
}
