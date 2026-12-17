//! Partition management, tableau operations, and export for [`FactoredStabilizerBackend`].

use super::remap::{
    consecutive_runs, copy_rows_uniform_shift, copy_rows_zero_shift, or_bit_run, position_runs,
    remap_row,
};

use smallvec::SmallVec;

use crate::backend::stabilizer::diagnostics;
use crate::backend::stabilizer::kernels::{self, rowops};
use crate::circuit::Instruction;
use crate::error::Result;
use crate::gates::Gate;

use super::*;

pub(super) struct BatchSub<'a> {
    pub(super) sub: &'a mut SubTableau,
    pub(super) lazy: bool,
}

impl kernels::BatchTarget for BatchSub<'_> {
    fn num_words(&self) -> usize {
        self.sub.num_words
    }

    fn batch_rows(&mut self) -> kernels::GateRows<'_> {
        let row_start = self.sub.prepare_gate_rows(self.lazy);
        kernels::GateRows {
            n: self.sub.n,
            num_words: self.sub.num_words,
            row_start,
            xz: &mut self.sub.xz,
            phase: &mut self.sub.phase,
        }
    }

    fn apply_one(&mut self, gate: &Gate, targets: &[usize]) -> Result<()> {
        self.sub.dispatch_gate(gate, targets, self.lazy)
    }
}

impl FactoredStabilizerBackend {
    /// Start from a tableau in the layout
    /// [`StabilizerBackend::init_from_tableau`](crate::backend::stabilizer::StabilizerBackend::init_from_tableau)
    /// documents and split it into its minimal entanglement components. Each
    /// resulting component is held to the merged-cluster qubit cap.
    pub fn init_from_tableau(
        &mut self,
        num_qubits: usize,
        mut words: Vec<u64>,
        mut phases: Vec<bool>,
        num_classical_bits: usize,
    ) -> Result<()> {
        let n = num_qubits;
        rowops::check_imported_rows(n, &words, &phases)?;
        let num_words = n.div_ceil(64);
        words[2 * n * 2 * num_words..].fill(0);
        phases[2 * n] = false;

        if n > 1 {
            let mut reduced = SubTableau {
                n,
                num_words,
                xz: words.clone(),
                phase: phases.clone(),
                qubits: (0..n).collect(),
                destabs: Destabs::Live,
            };
            reduced.reduce();
            let comp_sizes = Self::component_sizes(&reduced);
            let max_comp = comp_sizes.iter().copied().max().unwrap_or(n);
            if max_comp > self.limits.stabilizer_cluster_qubits.value {
                return Err(crate::backend::stabilizer_cluster_error(
                    max_comp,
                    self.limits.stabilizer_cluster_qubits,
                ));
            }
            self.num_qubits = n;
            self.qubit_to_sub = vec![0; n];
            self.subs.clear();
            if comp_sizes.len() > 1 {
                self.subs.push(Some(reduced));
                self.try_split(0);
            } else {
                self.subs.push(Some(SubTableau {
                    n,
                    num_words,
                    xz: words,
                    phase: phases,
                    qubits: (0..n).collect(),
                    destabs: Destabs::Live,
                }));
            }
            crate::backend::init_classical_bits(&mut self.classical_bits, num_classical_bits);
            return Ok(());
        }

        if n > self.limits.stabilizer_cluster_qubits.value {
            return Err(crate::backend::stabilizer_cluster_error(
                n,
                self.limits.stabilizer_cluster_qubits,
            ));
        }
        self.num_qubits = n;
        self.qubit_to_sub = vec![0; n];
        self.subs.clear();
        self.subs.push(Some(SubTableau {
            n,
            num_words,
            xz: words,
            phase: phases,
            qubits: (0..n).collect(),
            destabs: Destabs::Live,
        }));
        crate::backend::init_classical_bits(&mut self.classical_bits, num_classical_bits);
        Ok(())
    }

    pub(super) fn component_sizes(sub: &SubTableau) -> Vec<usize> {
        let k = sub.n;
        let nw = sub.num_words;
        let stride = sub.stride();
        let mut seen = vec![0u64; nw];
        let mut stack: Vec<usize> = Vec::new();
        let mut sizes = Vec::new();
        let last_mask = if !k.is_multiple_of(64) {
            (1u64 << (k % 64)) - 1
        } else {
            u64::MAX
        };
        for start in 0..k {
            if seen[start / 64] >> (start % 64) & 1 != 0 {
                continue;
            }
            seen[start / 64] |= 1u64 << (start % 64);
            stack.push(start);
            let mut size = 0;
            while let Some(c) = stack.pop() {
                size += 1;
                let (row_x, row_z) = sub.xz[(k + c) * stride..(k + c + 1) * stride].split_at(nw);
                for (w, seen_w) in seen.iter_mut().enumerate() {
                    let valid = if w + 1 == nw { last_mask } else { u64::MAX };
                    let mut fresh = (row_x[w] | row_z[w]) & valid & !*seen_w;
                    *seen_w |= fresh;
                    while fresh != 0 {
                        stack.push(w * 64 + fresh.trailing_zeros() as usize);
                        fresh &= fresh - 1;
                    }
                }
            }
            sizes.push(size);
        }
        sizes
    }

    /// Scatter the stabilizer rows of `sub_ids` into an `m`-qubit tableau's
    /// stabilizer half (`m..2m`) using `global_to_local` for column positions.
    pub(super) fn pack_component_stabilizers(
        &self,
        sub_ids: &[usize],
        m: usize,
        global_to_local: &[usize],
    ) -> (Vec<u64>, Vec<bool>) {
        let nw = m.div_ceil(64);
        let stride = 2 * nw;
        let mut xz = vec![0u64; (2 * m + 1) * stride];
        let mut phase = vec![false; 2 * m + 1];
        let mut row_off = 0usize;
        for &id in sub_ids {
            let sub = self.subs[id].as_ref().unwrap();
            let k = sub.n;
            let sub_stride = sub.stride();
            let local_cols: SmallVec<[usize; 8]> =
                sub.qubits.iter().map(|&g| global_to_local[g]).collect();
            for r in 0..k {
                let src = &sub.xz[(k + r) * sub_stride..(k + r + 1) * sub_stride];
                let dst = &mut xz[(m + row_off + r) * stride..(m + row_off + r + 1) * stride];
                phase[m + row_off + r] = sub.phase[k + r];
                for (lq, &cq) in local_cols.iter().enumerate() {
                    let bit = 1u64 << (lq % 64);
                    if src[lq / 64] & bit != 0 {
                        dst[cq / 64] |= 1u64 << (cq % 64);
                    }
                    if src[sub.num_words + lq / 64] & bit != 0 {
                        dst[nw + cq / 64] |= 1u64 << (cq % 64);
                    }
                }
            }
            row_off += k;
        }
        (xz, phase)
    }

    pub(super) fn overlap_sq_factored(&self, rhs: &FactoredStabilizerBackend) -> f64 {
        let n = self.num_qubits;
        if n == 0 {
            return 1.0;
        }
        let mut seen_q = vec![false; n];
        let mut seen_a = vec![false; self.subs.len()];
        let mut seen_b = vec![false; rhs.subs.len()];
        let mut queue = Vec::new();
        let mut global_to_local = vec![0usize; n];
        let mut product = 1.0f64;

        for start in 0..n {
            if seen_q[start] {
                continue;
            }
            seen_q[start] = true;
            queue.clear();
            queue.push(start);
            let mut comp: Vec<usize> = Vec::new();
            let mut a_ids: SmallVec<[usize; 8]> = SmallVec::new();
            let mut b_ids: SmallVec<[usize; 8]> = SmallVec::new();

            while let Some(q) = queue.pop() {
                comp.push(q);
                let sa = self.qubit_to_sub[q];
                if !seen_a[sa] {
                    seen_a[sa] = true;
                    a_ids.push(sa);
                    for &nq in &self.subs[sa].as_ref().unwrap().qubits {
                        if !seen_q[nq] {
                            seen_q[nq] = true;
                            queue.push(nq);
                        }
                    }
                }
                let sb = rhs.qubit_to_sub[q];
                if !seen_b[sb] {
                    seen_b[sb] = true;
                    b_ids.push(sb);
                    for &nq in &rhs.subs[sb].as_ref().unwrap().qubits {
                        if !seen_q[nq] {
                            seen_q[nq] = true;
                            queue.push(nq);
                        }
                    }
                }
            }

            comp.sort_unstable();
            let m = comp.len();
            for (pos, &q) in comp.iter().enumerate() {
                global_to_local[q] = pos;
            }
            let (xz1, phase1) = self.pack_component_stabilizers(&a_ids, m, &global_to_local);
            let (xz2, phase2) = rhs.pack_component_stabilizers(&b_ids, m, &global_to_local);
            let factor = crate::backend::stabilizer::overlap::stabilizer_overlap_sq_rows(
                &xz1, &phase1, &xz2, &phase2, m,
            );
            if factor == 0.0 {
                return 0.0;
            }
            product *= factor;
        }
        product
    }

    /// The state as one joint tableau in the layout
    /// [`StabilizerBackend::init_from_tableau`](crate::backend::stabilizer::StabilizerBackend::init_from_tableau)
    /// accepts: each cluster's rows, destabilizers materialized, scattered to
    /// their global qubit columns, with the clusters' generator pairs laid out
    /// one cluster after another.
    pub fn export_tableau(&self) -> (Vec<u64>, Vec<bool>) {
        let n = self.num_qubits;
        let nw = n.div_ceil(64);
        let stride = 2 * nw;
        let mut xz = vec![0u64; (2 * n + 1) * stride];
        let mut phase = vec![false; 2 * n + 1];
        let mut offset = 0;
        for sub in self.subs.iter().flatten() {
            let (sub_xz, sub_phase) = sub.rows_with_destabilizers();
            let k = sub.n;
            let sub_stride = sub.stride();
            for r in 0..2 * k {
                let dst = if r < k {
                    offset + r
                } else {
                    n + offset + r - k
                };
                phase[dst] = sub_phase[r];
                let src = &sub_xz[r * sub_stride..(r + 1) * sub_stride];
                let row = &mut xz[dst * stride..(dst + 1) * stride];
                for (local, &global) in sub.qubits.iter().enumerate() {
                    let bit = 1u64 << (local % 64);
                    if src[local / 64] & bit != 0 {
                        row[global / 64] |= 1u64 << (global % 64);
                    }
                    if src[sub.num_words + local / 64] & bit != 0 {
                        row[nw + global / 64] |= 1u64 << (global % 64);
                    }
                }
            }
            offset += k;
        }
        (xz, phase)
    }

    pub(super) fn ensure_same_sub(&mut self, targets: &[usize], lazy: bool) -> Result<usize> {
        let first = self.qubit_to_sub[targets[0]];
        let mut need_merge: SmallVec<[usize; 4]> = SmallVec::new();
        for &q in &targets[1..] {
            let s = self.qubit_to_sub[q];
            if s != first && !need_merge.contains(&s) {
                need_merge.push(s);
            }
        }
        for other in need_merge {
            self.merge_subs(first, other, lazy)?;
        }
        Ok(first)
    }

    pub(super) fn merge_subs(&mut self, dst_idx: usize, src_idx: usize, lazy: bool) -> Result<()> {
        let total_n =
            self.subs[dst_idx].as_ref().unwrap().n + self.subs[src_idx].as_ref().unwrap().n;
        if total_n > self.limits.stabilizer_cluster_qubits.value {
            return Err(crate::backend::stabilizer_cluster_error(
                total_n,
                self.limits.stabilizer_cluster_qubits,
            ));
        }

        let src = self.subs[src_idx].take().unwrap();
        let d = self.subs[dst_idx].as_mut().unwrap();

        let a = d.n;
        let b = src.n;
        let d_nw = d.num_words;
        let d_stride = d.stride();
        let src_nw = src.num_words;
        let src_stride = src.stride();
        let new_nw = total_n.div_ceil(64);
        let new_stride = 2 * new_nw;
        let total_rows = 2 * total_n + 1;

        let keep_destabs = !lazy && d.destabs != Destabs::Stale && src.destabs != Destabs::Stale;

        let mut new_xz = vec![0u64; total_rows * new_stride];
        let mut new_phase = vec![false; total_rows];

        if d.qubits[a - 1] < src.qubits[0] {
            if keep_destabs {
                copy_rows_zero_shift(
                    &d.xz,
                    d_stride,
                    d_nw,
                    0,
                    a,
                    &mut new_xz,
                    new_stride,
                    new_nw,
                    0,
                );
                new_phase[..a].copy_from_slice(&d.phase[..a]);
                copy_rows_uniform_shift(
                    &src.xz,
                    src_stride,
                    src_nw,
                    0,
                    b,
                    a,
                    &mut new_xz,
                    new_stride,
                    new_nw,
                    a,
                );
                new_phase[a..a + b].copy_from_slice(&src.phase[..b]);
            }
            copy_rows_zero_shift(
                &d.xz,
                d_stride,
                d_nw,
                a,
                a,
                &mut new_xz,
                new_stride,
                new_nw,
                total_n,
            );
            new_phase[total_n..total_n + a].copy_from_slice(&d.phase[a..2 * a]);
            copy_rows_uniform_shift(
                &src.xz,
                src_stride,
                src_nw,
                b,
                b,
                a,
                &mut new_xz,
                new_stride,
                new_nw,
                total_n + a,
            );
            new_phase[total_n + a..total_n + a + b].copy_from_slice(&src.phase[b..2 * b]);
            d.qubits.extend_from_slice(&src.qubits);
        } else if src.qubits[b - 1] < d.qubits[0] {
            if keep_destabs {
                copy_rows_uniform_shift(
                    &d.xz,
                    d_stride,
                    d_nw,
                    0,
                    a,
                    b,
                    &mut new_xz,
                    new_stride,
                    new_nw,
                    0,
                );
                new_phase[..a].copy_from_slice(&d.phase[..a]);
                copy_rows_zero_shift(
                    &src.xz,
                    src_stride,
                    src_nw,
                    0,
                    b,
                    &mut new_xz,
                    new_stride,
                    new_nw,
                    a,
                );
                new_phase[a..a + b].copy_from_slice(&src.phase[..b]);
            }
            copy_rows_uniform_shift(
                &d.xz,
                d_stride,
                d_nw,
                a,
                a,
                b,
                &mut new_xz,
                new_stride,
                new_nw,
                total_n,
            );
            new_phase[total_n..total_n + a].copy_from_slice(&d.phase[a..2 * a]);
            copy_rows_zero_shift(
                &src.xz,
                src_stride,
                src_nw,
                b,
                b,
                &mut new_xz,
                new_stride,
                new_nw,
                total_n + a,
            );
            new_phase[total_n + a..total_n + a + b].copy_from_slice(&src.phase[b..2 * b]);
            let mut merged_qubits: SmallVec<[usize; 8]> = SmallVec::with_capacity(total_n);
            merged_qubits.extend_from_slice(&src.qubits);
            merged_qubits.extend_from_slice(&d.qubits);
            d.qubits = merged_qubits;
        } else {
            let mut merged_qubits: SmallVec<[usize; 8]> = SmallVec::with_capacity(total_n);
            let mut dst_positions: SmallVec<[usize; 8]> = SmallVec::with_capacity(a);
            let mut src_positions: SmallVec<[usize; 8]> = SmallVec::with_capacity(b);

            let (mut di, mut si) = (0, 0);
            while di < a || si < b {
                if di < a && (si >= b || d.qubits[di] < src.qubits[si]) {
                    dst_positions.push(merged_qubits.len());
                    merged_qubits.push(d.qubits[di]);
                    di += 1;
                } else {
                    src_positions.push(merged_qubits.len());
                    merged_qubits.push(src.qubits[si]);
                    si += 1;
                }
            }
            let dst_runs = position_runs(&dst_positions);
            let src_runs = position_runs(&src_positions);

            if keep_destabs {
                for r in 0..a {
                    remap_row(
                        &d.xz,
                        d_stride,
                        r,
                        &dst_runs,
                        d_nw,
                        &mut new_xz,
                        new_stride,
                        r,
                        new_nw,
                    );
                }
                new_phase[..a].copy_from_slice(&d.phase[..a]);
            }
            for r in 0..a {
                remap_row(
                    &d.xz,
                    d_stride,
                    a + r,
                    &dst_runs,
                    d_nw,
                    &mut new_xz,
                    new_stride,
                    total_n + r,
                    new_nw,
                );
            }
            new_phase[total_n..total_n + a].copy_from_slice(&d.phase[a..2 * a]);
            if keep_destabs {
                for r in 0..b {
                    remap_row(
                        &src.xz,
                        src_stride,
                        r,
                        &src_runs,
                        src_nw,
                        &mut new_xz,
                        new_stride,
                        a + r,
                        new_nw,
                    );
                }
                new_phase[a..a + b].copy_from_slice(&src.phase[..b]);
            }
            for r in 0..b {
                remap_row(
                    &src.xz,
                    src_stride,
                    b + r,
                    &src_runs,
                    src_nw,
                    &mut new_xz,
                    new_stride,
                    total_n + a + r,
                    new_nw,
                );
            }
            new_phase[total_n + a..total_n + a + b].copy_from_slice(&src.phase[b..2 * b]);
            d.qubits = merged_qubits;
        }

        d.xz = new_xz;
        d.phase = new_phase;
        d.n = total_n;
        d.num_words = new_nw;
        d.destabs = if keep_destabs {
            Destabs::Live
        } else {
            Destabs::Stale
        };

        for &q in &src.qubits {
            self.qubit_to_sub[q] = dst_idx;
        }
        Ok(())
    }

    /// Split a live cluster whose stabilizers are all pure Z directly into `k`
    /// single-qubit basis clusters in O(k * words) without Gaussian elimination.
    pub(super) fn split_all_diagonal(&mut self, sub_idx: usize) {
        let sub = self.subs[sub_idx].take().unwrap();
        let k = sub.n;
        let nw = sub.num_words;
        let stride = sub.stride();
        let mut outcomes = vec![false; k];
        for i in 0..k {
            if !sub.phase[k + i] {
                continue;
            }
            let base = i * stride;
            for w in 0..nw {
                let mut bits = sub.xz[base + w];
                while bits != 0 {
                    let q = w * 64 + bits.trailing_zeros() as usize;
                    if q < k {
                        outcomes[q] ^= true;
                    }
                    bits &= bits - 1;
                }
            }
        }
        for (q, &gq) in sub.qubits.iter().enumerate() {
            let mut single = SubTableau::new_single(gq);
            single.phase[1] = outcomes[q];
            let slot = self.find_free_slot();
            self.qubit_to_sub[gq] = slot;
            self.subs[slot] = Some(single);
        }
    }

    /// Factor a cluster into its entanglement components.
    ///
    /// A live cluster whose stabilizers have collapsed to pure Z splits into
    /// singletons in O(k * words) without reducing. Otherwise a non-reduced
    /// cluster reduces once, then a bitset search over reduced row supports
    /// finds every component in O(k * words).
    pub(super) fn try_split(&mut self, sub_idx: usize) -> bool {
        let (k, destabs, all_diag) = {
            let sub = self.subs[sub_idx].as_ref().unwrap();
            let diag = sub.n > 1 && sub.destabs == Destabs::Live && sub.is_all_diagonal();
            (sub.n, sub.destabs, diag)
        };
        if k <= 1 {
            return false;
        }
        if all_diag {
            self.split_all_diagonal(sub_idx);
            return true;
        }
        if destabs != Destabs::Reduced {
            self.subs[sub_idx].as_mut().unwrap().reduce();
        }
        let sub = self.subs[sub_idx].as_ref().unwrap();
        debug_assert_eq!(sub.destabs, Destabs::Reduced);
        let nw = sub.num_words;
        let stride = sub.stride();

        let mut seen = vec![0u64; nw];
        let mut qubit_component = vec![0usize; k];
        let mut stack: Vec<usize> = Vec::new();
        let mut num_components = 0usize;
        let last_mask = if !k.is_multiple_of(64) {
            (1u64 << (k % 64)) - 1
        } else {
            u64::MAX
        };
        for start in 0..k {
            if seen[start / 64] >> (start % 64) & 1 != 0 {
                continue;
            }
            seen[start / 64] |= 1u64 << (start % 64);
            stack.push(start);
            let mut size = 0;
            while let Some(c) = stack.pop() {
                qubit_component[c] = num_components;
                size += 1;
                let (row_x, row_z) = sub.xz[(k + c) * stride..(k + c + 1) * stride].split_at(nw);
                for (w, seen_w) in seen.iter_mut().enumerate() {
                    let valid = if w + 1 == nw { last_mask } else { u64::MAX };
                    let mut fresh = (row_x[w] | row_z[w]) & valid & !*seen_w;
                    *seen_w |= fresh;
                    while fresh != 0 {
                        stack.push(w * 64 + fresh.trailing_zeros() as usize);
                        fresh &= fresh - 1;
                    }
                }
            }
            if size == k {
                return false;
            }
            num_components += 1;
        }

        let sub = self.subs[sub_idx].take().unwrap();
        let mut comp_qubits: Vec<SmallVec<[usize; 8]>> = vec![SmallVec::new(); num_components];
        for (q, &c) in qubit_component.iter().enumerate() {
            comp_qubits[c].push(q);
        }

        for local_qs in &comp_qubits {
            let cn = local_qs.len();
            let cnw = cn.div_ceil(64);
            let cstride = 2 * cnw;
            let mut cxz = vec![0u64; (2 * cn + 1) * cstride];
            let mut cphase = vec![false; 2 * cn + 1];
            let runs = consecutive_runs(local_qs);

            // Destabilizer row lq and stabilizer row k + lq both belong to
            // qubit lq, so the pair lands at local rows ci and cn + ci.
            for (ci, &lq) in local_qs.iter().enumerate() {
                for (src_row, dst_row) in [(lq, ci), (k + lq, cn + ci)] {
                    let src = &sub.xz[src_row * stride..(src_row + 1) * stride];
                    let dst = &mut cxz[dst_row * cstride..(dst_row + 1) * cstride];
                    let (dst_x, dst_z) = dst.split_at_mut(cnw);
                    for &(start, len, to) in &runs {
                        or_bit_run(&src[..nw], start, len, dst_x, to);
                        or_bit_run(&src[nw..], start, len, dst_z, to);
                    }
                    cphase[dst_row] = sub.phase[src_row];
                }
            }

            let new_sub = SubTableau {
                n: cn,
                num_words: cnw,
                xz: cxz,
                phase: cphase,
                qubits: local_qs.iter().map(|&lq| sub.qubits[lq]).collect(),
                destabs: Destabs::Reduced,
            };

            let slot = self.find_free_slot();
            for &gq in &new_sub.qubits {
                self.qubit_to_sub[gq] = slot;
            }
            self.subs[slot] = Some(new_sub);
        }

        true
    }

    /// Ebits across the cut at `subsystem`, summed over the clusters it
    /// crosses. A cluster lying wholly on one side of the cut carries none.
    pub(super) fn cut_rank(&self, subsystem: &[usize]) -> usize {
        let mut local: Vec<Vec<usize>> = vec![Vec::new(); self.subs.len()];
        for &q in subsystem {
            let index = self.qubit_to_sub[q];
            local[index].push(self.subs[index].as_ref().unwrap().local_qubit(q));
        }
        let mut total = 0;
        for (sub, local) in self.subs.iter().zip(&local) {
            let Some(sub) = sub else { continue };
            if local.is_empty() || local.len() == sub.n {
                continue;
            }
            total += diagnostics::subsystem_rank(&sub.xz, sub.n, sub.num_words, local);
        }
        total
    }

    pub(super) fn find_free_slot(&mut self) -> usize {
        for (i, s) in self.subs.iter().enumerate() {
            if s.is_none() {
                return i;
            }
        }
        self.subs.push(None);
        self.subs.len() - 1
    }

    pub(super) fn buffer_or_apply_gate(
        &mut self,
        gate: &Gate,
        targets: &[usize],
        lazy: bool,
        buffers: &mut Vec<Vec<Instruction>>,
        dirty_gates: &mut Vec<usize>,
        in_dirty: &mut Vec<bool>,
    ) -> Result<()> {
        if !is_clifford_gate(gate) {
            return Err(non_clifford_error(gate));
        }
        if targets.is_empty() {
            return Ok(());
        }
        let first = self.qubit_to_sub[targets[0]];
        let single_cluster = targets[1..].iter().all(|&q| self.qubit_to_sub[q] == first);
        let cluster = if single_cluster {
            first
        } else {
            if !dirty_gates.is_empty() {
                for &q in targets {
                    let c = self.qubit_to_sub[q];
                    if c < buffers.len() && !buffers[c].is_empty() {
                        self.subs[c]
                            .as_mut()
                            .unwrap()
                            .apply_gate_run(&buffers[c], lazy)?;
                        buffers[c].clear();
                    }
                }
            }
            self.ensure_same_sub(targets, lazy)?
        };

        let sub = self.subs[cluster].as_ref().unwrap();
        let local: SmallVec<[usize; 4]> = targets.iter().map(|&t| sub.local_qubit(t)).collect();
        if sub.num_words < kernels::MIN_WORDS_FOR_BATCH {
            self.subs[cluster]
                .as_mut()
                .unwrap()
                .dispatch_gate(gate, &local, lazy)?;
        } else {
            if cluster >= buffers.len() {
                buffers.resize_with(cluster + 1, Vec::new);
                in_dirty.resize(cluster + 1, false);
            }
            if !in_dirty[cluster] {
                in_dirty[cluster] = true;
                dirty_gates.push(cluster);
            }
            buffers[cluster].push(Instruction::Gate {
                gate: gate.clone(),
                targets: local,
            });
        }
        Ok(())
    }
}
