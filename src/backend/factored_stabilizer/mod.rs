//! Factored stabilizer simulation backend.
//!
//! Keeps one sub-tableau per disentangled qubit group, merging two groups when
//! a gate bridges them (O((a+b)²/64) per merge) and splitting when measurement
//! reveals product structure.
//!
//! # Memory layout
//!
//! - One Aaronson-Gottesman sub-tableau per group: 2n+1 rows of bit-packed
//!   X words then Z words plus a phase bit per row, for an n-qubit group.
//! - Each group lists its global qubits; merging tensors two tableaux, and
//!   measurement or reset triggers a split check that factors disentangled
//!   qubits back out.
//!
//! # Gate support
//!
//! Clifford gates only: H, S, Sdg, SX, SXdg, X, Y, Z, Id, CX, CZ, SWAP.
//! Non-Clifford gates return `BackendUnsupported`, and fusion is skipped
//! (`supports_fused_gates` is false). Pauli expectations are answered per
//! cluster and multiplied, so marginals and observables run at any width.
//!
//! # When to prefer this backend
//!
//! - Large Clifford circuits with sparse entanglement, where per-group
//!   tableaux beat one O(n²) tableau. Auto dispatch routes such circuits here.
//!
//! # When NOT to use this backend
//!
//! - Densely entangling Clifford circuits; merges converge to one joint
//!   tableau and the dense stabilizer backend does the same work without
//!   merge and split overhead.
//! - Any circuit containing a non-Clifford gate.

mod remap;

#[cfg(test)]
use self::remap::or_shifted_bits;
use self::remap::{
    consecutive_runs, copy_rows_uniform_shift, copy_rows_zero_shift, or_bit_run, position_runs,
    remap_row,
};

use num_complex::Complex64;
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use smallvec::SmallVec;

use crate::backend::stabilizer::kernels::{self, rowops};
use crate::backend::stabilizer::{dense, diagnostics};
use crate::backend::{
    Backend, dense_probability_len, dense_statevector_len, overlap, reduced_density,
    reserve_dense_output, schmidt,
};
use crate::circuit::Instruction;
use crate::error::{PrismError, Result};
use crate::gates::Gate;
use crate::limits::ResolvedLimits;
use crate::pauli::{PauliAxis, PauliTerm};
use std::borrow::Cow;

#[cfg(test)]
mod tests;

/// How far a sub-tableau's rows can be trusted beyond the stabilizer group.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Destabs {
    /// Gates sweep only the stabilizer half, so destabilizer rows are stale.
    Stale,
    /// Destabilizer `i` anticommutes with stabilizer `i` and commutes with the
    /// other stabilizers.
    Live,
    /// Live, with stabilizer row `n + q` the only stabilizer set at one of
    /// qubit `q`'s two bits (its pivot) and destabilizer `q` the unit Pauli on
    /// the other axis. Every generator then lies inside one entanglement
    /// component.
    Reduced,
}

struct SubTableau {
    n: usize,
    num_words: usize,
    xz: Vec<u64>,
    phase: Vec<bool>,
    qubits: SmallVec<[usize; 8]>,
    destabs: Destabs,
}

impl SubTableau {
    fn new_single(global_qubit: usize) -> Self {
        let n = 1;
        let num_words = 1;
        let stride = 2;
        let total_rows = 3;
        let mut xz = vec![0u64; total_rows * stride];
        let phase = vec![false; total_rows];
        xz[0] = 1;
        xz[stride + num_words] = 1;
        SubTableau {
            n,
            num_words,
            xz,
            phase,
            qubits: SmallVec::from_elem(global_qubit, 1),
            destabs: Destabs::Reduced,
        }
    }

    #[inline(always)]
    fn stride(&self) -> usize {
        2 * self.num_words
    }

    /// Position of `global` in the cluster's qubit list, which every merge
    /// and split keeps sorted.
    #[inline(always)]
    fn local_qubit(&self, global: usize) -> usize {
        let first = self.qubits[0];
        if global >= first && self.qubits[self.n - 1] - first == self.n - 1 {
            let idx = global - first;
            debug_assert_eq!(self.qubits[idx], global);
            return idx;
        }
        self.qubits.binary_search(&global).unwrap()
    }

    #[inline(always)]
    fn bit(&self, row: usize, axis: usize, q: usize) -> bool {
        self.xz[row * self.stride() + axis + q / 64] >> (q % 64) & 1 != 0
    }

    /// Word offset of the axis holding qubit `q`'s pivot in a reduced
    /// tableau: 0 for X, `num_words` for Z.
    #[inline(always)]
    fn pivot_axis(&self, q: usize) -> usize {
        if self.bit(q, self.num_words, q) {
            0
        } else {
            self.num_words
        }
    }

    /// Row index where gate sweeps begin: `n` when destabilizers are deferred
    /// or already stale, `0` when destabilizers stay live.
    #[inline(always)]
    fn prepare_gate_rows(&mut self, lazy: bool) -> usize {
        if lazy || self.destabs == Destabs::Stale {
            self.destabs = Destabs::Stale;
            self.n
        } else {
            self.destabs = Destabs::Live;
            0
        }
    }

    /// Row window for gate kernels: rows `n..2n+1` in lazy mode (marking
    /// destabilizers stale), or all `2n+1` rows when destabilizers stay live.
    #[inline(always)]
    fn gate_rows(&mut self, lazy: bool) -> (&mut [u64], &mut [bool]) {
        let row_start = self.prepare_gate_rows(lazy);
        let start = row_start * self.stride();
        (&mut self.xz[start..], &mut self.phase[row_start..])
    }

    /// Batched gate application over this cluster's rows, reusing the dense
    /// backend's word grouping. Worth the buffering only once a row spans
    /// enough words that one pass per gate is the cost; below that the cluster
    /// sits in cache and the per-gate path is already free.
    fn apply_gate_run(&mut self, instructions: &[Instruction], lazy: bool) -> Result<()> {
        if self.num_words < kernels::MIN_WORDS_FOR_BATCH || instructions.len() <= 2 {
            for instruction in instructions {
                let Instruction::Gate { gate, targets } = instruction else {
                    unreachable!("a gate run holds gates only")
                };
                self.dispatch_gate(gate, targets, lazy)?;
            }
            return Ok(());
        }
        let mut target = BatchSub { sub: self, lazy };
        kernels::apply_gates_word_batch(&mut target, instructions)
    }

    fn dispatch_gate(&mut self, gate: &Gate, local_targets: &[usize], lazy: bool) -> Result<()> {
        let row_count = if lazy || self.destabs == Destabs::Stale {
            self.n
        } else {
            2 * self.n
        };
        let par = kernels::par_rows(self.n) && row_count >= 4096;
        let nw = self.num_words;
        if rowops::apply_clifford_all(gate, local_targets, nw, par, || self.gate_rows(lazy)) {
            return Ok(());
        }
        Err(non_clifford_error(gate))
    }

    fn rowmul(&mut self, h: usize, i: usize) {
        rowops::rowmul(&mut self.xz, &mut self.phase, self.num_words, h, i);
    }

    fn zero_row(&mut self, r: usize) {
        rowops::zero_row(&mut self.xz, &mut self.phase, self.num_words, r);
    }

    fn set_unit_row(&mut self, row: usize, axis: usize, q: usize) {
        self.zero_row(row);
        let at = row * self.stride() + axis + q / 64;
        self.xz[at] |= 1u64 << (q % 64);
    }

    fn swap_rows(&mut self, a: usize, b: usize) {
        let stride = self.stride();
        let (lo, hi) = (a.min(b), a.max(b));
        let (head, tail) = self.xz.split_at_mut(hi * stride);
        head[lo * stride..(lo + 1) * stride].swap_with_slice(&mut tail[..stride]);
        self.phase.swap(a, b);
    }

    /// Multiply stabilizer row `pivot` into every other stabilizer row set at
    /// bit (`axis`, `q`), leaving `pivot` the only one.
    fn eliminate(&mut self, axis: usize, q: usize, pivot: usize) {
        let at = axis + q / 64;
        let mask = 1u64 << (q % 64);
        for r in self.n..2 * self.n {
            if r != pivot && self.xz[r * self.stride() + at] & mask != 0 {
                self.rowmul(r, pivot);
            }
        }
    }

    fn reduce(&mut self) {
        rowops::materialize_destabilizers(&mut self.xz, &mut self.phase, self.n, self.num_words);
        self.destabs = Destabs::Reduced;
    }

    /// Measure Z on `local_q`.
    ///
    /// A reduced tableau stays reduced in O(k * words). A live tableau runs
    /// standard Aaronson-Gottesman measurement in O(k * words) without
    /// rebuilding destabilizers. A stale tableau reduces once first.
    fn measure(&mut self, local_q: usize, rng: &mut ChaCha8Rng) -> bool {
        match self.destabs {
            Destabs::Reduced => self.measure_reduced(local_q, rng),
            Destabs::Live => self.measure_live(local_q, rng),
            Destabs::Stale => {
                self.reduce();
                self.measure_reduced(local_q, rng)
            }
        }
    }

    fn measure_live(&mut self, local_q: usize, rng: &mut ChaCha8Rng) -> bool {
        let n = self.n;
        let nw = self.num_words;
        let stride = self.stride();
        let word = local_q / 64;
        let bit_mask = 1u64 << (local_q % 64);

        let p = (n..2 * n).find(|&r| self.xz[r * stride + word] & bit_mask != 0);
        let outcome = if let Some(p_row) = p {
            for r in 0..2 * n {
                if r != p_row && self.xz[r * stride + word] & bit_mask != 0 {
                    self.rowmul(r, p_row);
                }
            }
            rowops::copy_row(&mut self.xz, &mut self.phase, nw, p_row - n, p_row);
            self.set_unit_row(p_row, nw, local_q);
            let bit: bool = rng.random();
            self.phase[p_row] = bit;
            bit
        } else {
            let scratch = 2 * n;
            self.zero_row(scratch);
            for i in 0..n {
                if self.xz[i * stride + word] & bit_mask != 0 {
                    self.rowmul(scratch, n + i);
                }
            }
            self.phase[scratch]
        };

        if n == 1 {
            self.set_unit_row(0, 0, 0);
            self.set_unit_row(1, nw, 0);
            self.phase[1] = outcome;
            self.destabs = Destabs::Reduced;
        }
        outcome
    }

    fn measure_reduced(&mut self, local_q: usize, rng: &mut ChaCha8Rng) -> bool {
        let n = self.n;
        let nw = self.num_words;
        let stride = self.stride();
        let word = local_q / 64;
        let bit_mask = 1u64 << (local_q % 64);
        let row_q = n + local_q;

        let first = if self.pivot_axis(local_q) == 0 {
            debug_assert!(self.bit(row_q, 0, local_q));
            row_q
        } else if self.is_unit_row(row_q, nw, local_q) {
            return self.phase[row_q];
        } else {
            let Some(first) = (n..2 * n).find(|&r| self.xz[r * stride + word] & bit_mask != 0)
            else {
                debug_assert!(self.is_unit_row(row_q, nw, local_q));
                return self.phase[row_q];
            };
            first
        };

        if self.pivot_axis(local_q) == 0 {
            debug_assert_eq!(first, row_q);
        } else if self.bit(row_q, 0, local_q) {
            self.eliminate(0, local_q, row_q);
        } else {
            // Commuting reduced rows have a symmetric off-pivot pattern: row
            // `first` set at X on `local_q` means row `row_q` is set at the
            // off-pivot bit of qubit `d`. That bit becomes d's pivot, held by
            // `row_q`, and X on `local_q` passes to row `first`.
            let d = first - n;
            let old_axis = self.pivot_axis(d);
            let new_axis = nw - old_axis;
            debug_assert!(self.bit(row_q, new_axis, d));
            self.eliminate(0, local_q, first);
            self.eliminate(new_axis, d, row_q);
            self.swap_rows(first, row_q);
            self.set_unit_row(d, old_axis, d);
        }

        let outcome: bool = rng.random();
        let z_word = nw + word;
        for r in n..2 * n {
            let at = r * stride + z_word;
            if r != row_q && self.xz[at] & bit_mask != 0 {
                self.xz[at] &= !bit_mask;
                self.phase[r] ^= outcome;
            }
        }
        self.set_unit_row(row_q, nw, local_q);
        self.phase[row_q] = outcome;
        self.set_unit_row(local_q, 0, local_q);
        outcome
    }

    fn is_all_diagonal(&self) -> bool {
        let stride = self.stride();
        for r in self.n..2 * self.n {
            let base = r * stride;
            if self.xz[base..base + self.num_words].iter().any(|&w| w != 0) {
                return false;
            }
        }
        true
    }

    fn is_unit_row(&self, row: usize, axis: usize, q: usize) -> bool {
        let base = row * self.stride();
        (0..self.stride()).all(|w| {
            let expected = if w == axis + q / 64 {
                1u64 << (q % 64)
            } else {
                0
            };
            self.xz[base + w] == expected
        })
    }

    fn reset_qubit(&mut self, local_q: usize, rng: &mut ChaCha8Rng) {
        let outcome = self.measure(local_q, rng);
        if outcome {
            if self.destabs == Destabs::Reduced {
                self.phase[self.n + local_q] = false;
            } else {
                let stride = self.stride();
                let z_at = self.num_words + local_q / 64;
                let mask = 1u64 << (local_q % 64);
                for r in 0..2 * self.n {
                    if self.xz[r * stride + z_at] & mask != 0 {
                        self.phase[r] ^= true;
                    }
                }
            }
        }
    }

    /// Rows with current destabilizers for a read-only query: borrowed when
    /// they are live, a materialized copy when gates have left them stale.
    fn rows_with_destabilizers(&self) -> rowops::TableauRows<'_> {
        if self.destabs != Destabs::Stale {
            return (Cow::Borrowed(&self.xz), Cow::Borrowed(&self.phase));
        }
        let mut xz = self.xz.clone();
        let mut phase = self.phase.clone();
        rowops::materialize_destabilizers(&mut xz, &mut phase, self.n, self.num_words);
        (Cow::Owned(xz), Cow::Owned(phase))
    }

    fn compute_probabilities(&self, limits: &ResolvedLimits) -> Result<Vec<f64>> {
        dense::dense_probabilities(
            &self.xz,
            &self.phase,
            self.n,
            self.num_words,
            self.stride(),
            "factored-stabilizer",
            limits,
        )
    }

    fn compute_statevector(&self, limits: &ResolvedLimits) -> Result<Vec<Complex64>> {
        dense::dense_statevector(
            &self.xz,
            &self.phase,
            self.n,
            self.num_words,
            self.stride(),
            "factored-stabilizer",
            "statevector",
            limits,
        )
    }
}

/// Factored stabilizer simulation: dynamic sub-tableau partitioning.
pub struct FactoredStabilizerBackend {
    num_qubits: usize,
    qubit_to_sub: Vec<usize>,
    subs: Vec<Option<SubTableau>>,
    classical_bits: Vec<bool>,
    rng: ChaCha8Rng,
    lazy_destab: bool,
    /// Merged-cluster qubit cap is `limits.stabilizer_cluster_qubits`, fixed at
    /// construction so the per-merge check is a field compare.
    limits: ResolvedLimits,
}

struct BatchSub<'a> {
    sub: &'a mut SubTableau,
    lazy: bool,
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
    /// Backend under the process default [`Limits`](crate::Limits).
    pub fn new(seed: u64) -> Self {
        Self::with_limits(seed, &ResolvedLimits::process_default())
    }

    pub(crate) fn with_limits(seed: u64, limits: &ResolvedLimits) -> Self {
        Self {
            num_qubits: 0,
            limits: *limits,
            qubit_to_sub: Vec::new(),
            subs: Vec::new(),
            classical_bits: Vec::new(),
            rng: ChaCha8Rng::seed_from_u64(seed),
            lazy_destab: false,
        }
    }

    #[cfg(test)]
    pub(crate) fn with_lazy_destab(mut self) -> Self {
        self.lazy_destab = true;
        self
    }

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

    fn component_sizes(sub: &SubTableau) -> Vec<usize> {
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
    fn pack_component_stabilizers(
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

    fn overlap_sq_factored(&self, rhs: &FactoredStabilizerBackend) -> f64 {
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

    fn ensure_same_sub(&mut self, targets: &[usize], lazy: bool) -> Result<usize> {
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

    fn merge_subs(&mut self, dst_idx: usize, src_idx: usize, lazy: bool) -> Result<()> {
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
    fn split_all_diagonal(&mut self, sub_idx: usize) {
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
    fn try_split(&mut self, sub_idx: usize) -> bool {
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
    fn cut_rank(&self, subsystem: &[usize]) -> usize {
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

    fn find_free_slot(&mut self) -> usize {
        for (i, s) in self.subs.iter().enumerate() {
            if s.is_none() {
                return i;
            }
        }
        self.subs.push(None);
        self.subs.len() - 1
    }

    fn buffer_or_apply_gate(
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

impl crate::backend::sealed::Sealed for FactoredStabilizerBackend {
    fn limits(&self) -> crate::limits::ResolvedLimits {
        self.limits
    }

    fn capabilities(&self) -> crate::backend::BackendCapabilities {
        crate::backend::BackendCapabilities {
            fused_gates: false,
            pauli_expectation: true,
            ..crate::backend::BackendCapabilities::DEFAULT
        }
    }

    fn backend_ref(&self) -> crate::backend::BackendRef<'_> {
        crate::backend::BackendRef::FactoredStabilizer(self)
    }
}

impl Backend for FactoredStabilizerBackend {
    fn name(&self) -> &'static str {
        "factored-stabilizer"
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn resolved(&self) -> crate::metadata::ResolvedBackend {
        crate::metadata::ResolvedBackend::FactoredStabilizer
    }

    fn init(&mut self, num_qubits: usize, num_classical_bits: usize) -> Result<()> {
        self.num_qubits = num_qubits;
        self.qubit_to_sub.clear();
        self.subs.clear();
        for q in 0..num_qubits {
            self.qubit_to_sub.push(q);
            self.subs.push(Some(SubTableau::new_single(q)));
        }
        crate::backend::init_classical_bits(&mut self.classical_bits, num_classical_bits);
        Ok(())
    }

    /// Buffer commuting single-cluster gates per cluster, run lazy
    /// destabilizers on measurement-free and terminal-measurement streams, and
    /// batch consecutive measurements and resets before splitting.
    fn apply_instructions(&mut self, instructions: &[Instruction]) -> Result<()> {
        let has_meas_or_reset = instructions.iter().any(instruction_has_measure_or_reset);
        if has_meas_or_reset {
            self.lazy_destab = false;
        }
        let lazy = !has_mid_circuit_meas_or_reset(instructions);

        let mut buffers: Vec<Vec<Instruction>> = Vec::new();
        let mut dirty_gates: Vec<usize> = Vec::new();
        let mut in_dirty: Vec<bool> = Vec::new();
        let mut pending_splits: Vec<usize> = Vec::new();

        let flush_cluster = |subs: &mut [Option<SubTableau>],
                             buffers: &mut [Vec<Instruction>],
                             cluster: usize|
         -> Result<()> {
            if cluster < buffers.len() && !buffers[cluster].is_empty() {
                subs[cluster]
                    .as_mut()
                    .unwrap()
                    .apply_gate_run(&buffers[cluster], lazy)?;
                buffers[cluster].clear();
            }
            Ok(())
        };

        let flush_all_gates = |subs: &mut [Option<SubTableau>],
                               buffers: &mut [Vec<Instruction>],
                               dirty_gates: &mut Vec<usize>,
                               in_dirty: &mut [bool]|
         -> Result<()> {
            for cluster in dirty_gates.drain(..) {
                in_dirty[cluster] = false;
                if !buffers[cluster].is_empty() {
                    subs[cluster]
                        .as_mut()
                        .unwrap()
                        .apply_gate_run(&buffers[cluster], lazy)?;
                    buffers[cluster].clear();
                }
            }
            Ok(())
        };

        for inst in instructions {
            match inst {
                Instruction::Measure {
                    qubit,
                    classical_bit,
                } => {
                    let ss = self.qubit_to_sub[*qubit];
                    flush_cluster(&mut self.subs, &mut buffers, ss)?;
                    let sub = self.subs[ss].as_mut().unwrap();
                    let local_q = sub.local_qubit(*qubit);
                    let outcome = sub.measure(local_q, &mut self.rng);
                    self.classical_bits[*classical_bit] = outcome;
                    if !pending_splits.contains(&ss) {
                        pending_splits.push(ss);
                    }
                }
                Instruction::Reset { qubit } => {
                    let ss = self.qubit_to_sub[*qubit];
                    flush_cluster(&mut self.subs, &mut buffers, ss)?;
                    let sub = self.subs[ss].as_mut().unwrap();
                    let local_q = sub.local_qubit(*qubit);
                    sub.reset_qubit(local_q, &mut self.rng);
                    if !pending_splits.contains(&ss) {
                        pending_splits.push(ss);
                    }
                }
                Instruction::Gate { gate, targets } => {
                    for ss in pending_splits.drain(..) {
                        self.try_split(ss);
                    }
                    self.buffer_or_apply_gate(
                        gate,
                        targets,
                        lazy,
                        &mut buffers,
                        &mut dirty_gates,
                        &mut in_dirty,
                    )?;
                }
                Instruction::Conditional {
                    condition,
                    gate,
                    targets,
                } => {
                    for ss in pending_splits.drain(..) {
                        self.try_split(ss);
                    }
                    if condition.evaluate(&self.classical_bits) {
                        self.buffer_or_apply_gate(
                            gate,
                            targets,
                            lazy,
                            &mut buffers,
                            &mut dirty_gates,
                            &mut in_dirty,
                        )?;
                    }
                }
                Instruction::Barrier { .. } => {
                    for ss in pending_splits.drain(..) {
                        self.try_split(ss);
                    }
                    flush_all_gates(
                        &mut self.subs,
                        &mut buffers,
                        &mut dirty_gates,
                        &mut in_dirty,
                    )?;
                }
                Instruction::Save { label, .. } => {
                    return Err(crate::backend::save_not_applied(
                        "FactoredStabilizer",
                        label,
                    ));
                }
                Instruction::Region(region) => {
                    for ss in pending_splits.drain(..) {
                        self.try_split(ss);
                    }
                    flush_all_gates(
                        &mut self.subs,
                        &mut buffers,
                        &mut dirty_gates,
                        &mut in_dirty,
                    )?;
                    self.apply_region(region)?;
                }
            }
        }

        flush_all_gates(
            &mut self.subs,
            &mut buffers,
            &mut dirty_gates,
            &mut in_dirty,
        )?;
        for ss in pending_splits.drain(..) {
            self.try_split(ss);
        }
        Ok(())
    }

    fn apply(&mut self, instruction: &Instruction) -> Result<()> {
        match instruction {
            Instruction::Gate { gate, targets } => {
                let lazy = self.lazy_destab;
                let ss = self.ensure_same_sub(targets, lazy)?;
                let sub = self.subs[ss].as_mut().unwrap();
                let mut local = SmallVec::<[usize; 4]>::new();
                for &t in targets.iter() {
                    local.push(sub.local_qubit(t));
                }
                sub.dispatch_gate(gate, &local, lazy)?;
            }
            Instruction::Measure {
                qubit,
                classical_bit,
            } => {
                self.lazy_destab = false;
                let ss = self.qubit_to_sub[*qubit];
                let sub = self.subs[ss].as_mut().unwrap();
                let local_q = sub.local_qubit(*qubit);
                let outcome = sub.measure(local_q, &mut self.rng);
                self.classical_bits[*classical_bit] = outcome;
                self.try_split(ss);
            }
            Instruction::Reset { qubit } => {
                self.lazy_destab = false;
                let ss = self.qubit_to_sub[*qubit];
                let sub = self.subs[ss].as_mut().unwrap();
                let local_q = sub.local_qubit(*qubit);
                sub.reset_qubit(local_q, &mut self.rng);
                self.try_split(ss);
            }
            Instruction::Barrier { .. } => {}
            Instruction::Save { label, .. } => {
                return Err(crate::backend::save_not_applied(
                    "FactoredStabilizer",
                    label,
                ));
            }
            Instruction::Conditional {
                condition,
                gate,
                targets,
            } => {
                if condition.evaluate(&self.classical_bits) {
                    let lazy = self.lazy_destab;
                    let ss = self.ensure_same_sub(targets, lazy)?;
                    let sub = self.subs[ss].as_mut().unwrap();
                    let mut local = SmallVec::<[usize; 4]>::new();
                    for &t in targets.iter() {
                        local.push(sub.local_qubit(t));
                    }
                    sub.dispatch_gate(gate, &local, lazy)?;
                }
            }
            Instruction::Region(region) => self.apply_region(region)?,
        }
        Ok(())
    }

    fn classical_results(&self) -> &[bool] {
        &self.classical_bits
    }

    fn set_classical_bit(&mut self, bit: usize, value: bool) -> Result<()> {
        self.classical_bits[bit] = value;
        Ok(())
    }

    fn probabilities(&self) -> Result<Vec<f64>> {
        dense_probability_len(self.name(), self.num_qubits, &self.limits)?;
        let active: Vec<&SubTableau> = self.subs.iter().filter_map(|s| s.as_ref()).collect();

        if active.len() == 1 && active[0].n == self.num_qubits {
            return active[0].compute_probabilities(&self.limits);
        }

        let blocks: Vec<(Vec<f64>, Vec<usize>)> = active
            .iter()
            .map(|sub| {
                let probs = sub.compute_probabilities(&self.limits)?;
                let qubits: Vec<usize> = sub.qubits.to_vec();
                Ok((probs, qubits))
            })
            .collect::<Result<Vec<_>>>()?;

        Ok(crate::backend::probability::merge_probabilities(
            &blocks,
            self.num_qubits,
        ))
    }

    fn block_probabilities(&self) -> Option<crate::backend::probability::Probabilities> {
        // `FactoredBlock::mask` is a u64 and `Probabilities::len` is
        // `1 << total_qubits`, so a wider register has no representable lazy
        // form either; the dense terminal declines it.
        if self.num_qubits >= usize::BITS as usize {
            return None;
        }

        let active: Vec<&SubTableau> = self.subs.iter().filter_map(|s| s.as_ref()).collect();
        if active.len() < 2 {
            return None;
        }

        let mut blocks = Vec::with_capacity(active.len());
        for sub in active {
            let probs = sub.compute_probabilities(&self.limits).ok()?;
            let mask = sub.qubits.iter().fold(0u64, |m, &q| m | 1 << q);
            blocks.push(crate::backend::probability::FactoredBlock { probs, mask });
        }

        Some(crate::backend::probability::Probabilities::Factored {
            blocks,
            total_qubits: self.num_qubits,
        })
    }

    fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// Stabilizer-group overlap over union connected components against another
    /// `FactoredStabilizerBackend`, or over the joint stabilizer rows against a
    /// `StabilizerBackend`, at any width.
    fn overlap_sq(&self, other: &dyn Backend) -> Result<f64> {
        if let crate::backend::BackendRef::FactoredStabilizer(rhs) = other.backend_ref()
            && rhs.num_qubits == self.num_qubits
        {
            return Ok(self.overlap_sq_factored(rhs));
        }
        if let crate::backend::BackendRef::Stabilizer(tableau) = other.backend_ref()
            && tableau.num_qubits() == self.num_qubits
        {
            let active: Vec<usize> = self
                .subs
                .iter()
                .enumerate()
                .filter_map(|(i, s)| s.as_ref().map(|_| i))
                .collect();
            let identity: Vec<usize> = (0..self.num_qubits).collect();
            let (xz1, phase1) =
                self.pack_component_stabilizers(&active, self.num_qubits, &identity);
            let (xz2, phase2) = tableau.stabilizer_rows()?;
            return Ok(
                crate::backend::stabilizer::overlap::stabilizer_overlap_sq_rows(
                    &xz1,
                    &phase1,
                    &xz2,
                    &phase2,
                    self.num_qubits,
                ),
            );
        }
        overlap::export_overlap_sq(
            self.name(),
            self.num_qubits(),
            || self.export_statevector(),
            other,
            &self.limits,
        )
    }

    /// Clusters are mutually unentangled, so a joint string factors into one
    /// string per cluster it touches and the value is the product of the
    /// cluster expectations. Every cluster's packed string lives in one scratch
    /// buffer, so a request packs its factors in a single pass and allocates
    /// nothing per string. A cluster with stale destabilizers is rebuilt once,
    /// on the first string that reaches it.
    fn pauli_expectations(&self, observables: &[Vec<PauliTerm>]) -> Result<Vec<f64>> {
        for observable in observables {
            crate::observable::validate_observable(observable, self.num_qubits)?;
        }

        let mut rows: Vec<Option<rowops::TableauRows<'_>>> = Vec::with_capacity(self.subs.len());
        let mut offsets = Vec::with_capacity(self.subs.len());
        let mut total = 0;
        let mut max_nw = 0;
        for sub in &self.subs {
            offsets.push(total);
            rows.push(None);
            if let Some(sub) = sub {
                total += 2 * sub.num_words;
                max_nw = max_nw.max(sub.num_words);
            }
        }
        let mut scratch = vec![0u64; total + 2 * max_nw];
        let (terms, acc) = scratch.split_at_mut(total);
        let mut marked = vec![false; self.subs.len()];
        let mut touched: SmallVec<[usize; 8]> = SmallVec::new();

        observables
            .iter()
            .map(|observable| {
                for term in observable {
                    let s = self.qubit_to_sub[term.qubit];
                    let sub = self.subs[s].as_ref().unwrap();
                    let nw = sub.num_words;
                    let region = &mut terms[offsets[s]..offsets[s] + 2 * nw];
                    if !marked[s] {
                        marked[s] = true;
                        touched.push(s);
                        region.fill(0);
                    }
                    let q = rowops::QubitBit::of(sub.local_qubit(term.qubit));
                    match term.axis {
                        PauliAxis::X => region[q.word] |= q.mask,
                        PauliAxis::Z => region[nw + q.word] |= q.mask,
                        PauliAxis::Y => {
                            region[q.word] |= q.mask;
                            region[nw + q.word] |= q.mask;
                        }
                    }
                }

                let mut product = 1.0f64;
                for &s in &touched {
                    marked[s] = false;
                    if product == 0.0 {
                        continue;
                    }
                    let sub = self.subs[s].as_ref().unwrap();
                    let (xz, phase) = rows[s].get_or_insert_with(|| sub.rows_with_destabilizers());
                    let nw = sub.num_words;
                    product *= rowops::pauli_expectation(
                        xz,
                        phase,
                        sub.n,
                        nw,
                        &terms[offsets[s]..offsets[s] + 2 * nw],
                        &mut acc[..2 * nw],
                    );
                }
                touched.clear();
                Ok(product)
            })
            .collect()
    }

    /// `2^r` copies of `2^(-r/2)` for the rank `r` of the cut, as the
    /// stabilizer backend, priced against the dense export cap.
    fn schmidt_values(&mut self, subsystem: &[usize]) -> Result<Vec<f64>> {
        schmidt::validate_subsystem(subsystem, self.num_qubits)?;
        diagnostics::flat_spectrum(self.name(), self.cut_rank(subsystem), &self.limits)
    }

    /// The cut's rank times `ln 2`, at any width. Clusters are unentangled, so
    /// a cut that crosses several of them adds up and one lying wholly on
    /// either side contributes nothing.
    fn entanglement_entropy(&mut self, subsystem: &[usize]) -> Result<f64> {
        schmidt::validate_subsystem(subsystem, self.num_qubits)?;
        Ok(self.cut_rank(subsystem) as f64 * std::f64::consts::LN_2)
    }

    /// Kronecker product of the per-cluster marginals, each the projector
    /// its sub-tableau's generators inside the subsystem define.
    fn reduced_density_matrix(&mut self, subsystem: &[usize]) -> Result<Vec<Complex64>> {
        schmidt::validate_qubit_set(subsystem, self.num_qubits)?;
        let dim =
            reduced_density::reduced_density_side(self.name(), subsystem.len(), &self.limits)?;
        let mut rho = vec![Complex64::new(1.0, 0.0); dim * dim];
        for (index, sub) in self.subs.iter().enumerate() {
            let Some(sub) = sub else { continue };
            let positions: Vec<usize> = (0..subsystem.len())
                .filter(|&i| self.qubit_to_sub[subsystem[i]] == index)
                .collect();
            if positions.is_empty() {
                continue;
            }
            let local: Vec<usize> = positions
                .iter()
                .map(|&i| sub.local_qubit(subsystem[i]))
                .collect();
            let side = 1usize << local.len();
            let factor = diagnostics::subsystem_density(
                &sub.xz,
                &sub.phase,
                sub.n,
                sub.num_words,
                &local,
                side,
            );
            reduced_density::multiply_block_factor(&mut rho, dim, &positions, &factor, side);
        }
        Ok(rho)
    }

    fn reset(&mut self, qubit: usize) -> Result<()> {
        self.lazy_destab = false;
        let ss = self.qubit_to_sub[qubit];
        let sub = self.subs[ss].as_mut().unwrap();
        let local_q = sub.local_qubit(qubit);
        sub.reset_qubit(local_q, &mut self.rng);
        self.try_split(ss);
        Ok(())
    }

    /// Tensor the live sub-tableaux back into a joint amplitude vector.
    ///
    /// Clusters are mutually unentangled, so the joint amplitude at a global
    /// index is the product of each cluster's amplitude at the index restricted
    /// to that cluster's qubits. `init` gives every qubit a cluster and the
    /// merge and split passes preserve the partition, so the product covers the
    /// whole register.
    fn export_statevector(&self) -> Result<Vec<Complex64>> {
        let dim = dense_statevector_len(self.name(), "statevector", self.num_qubits, &self.limits)?;
        let active: Vec<&SubTableau> = self.subs.iter().filter_map(|s| s.as_ref()).collect();

        if active.len() == 1 && active[0].n == self.num_qubits {
            return active[0].compute_statevector(&self.limits);
        }

        let blocks: Vec<(Vec<Complex64>, &[usize])> = active
            .iter()
            .map(|sub| {
                Ok((
                    sub.compute_statevector(&self.limits)?,
                    sub.qubits.as_slice(),
                ))
            })
            .collect::<Result<Vec<_>>>()?;

        let mut joint = Vec::new();
        reserve_dense_output(&mut joint, dim, self.name(), "statevector")?;
        joint.resize(dim, Complex64::new(0.0, 0.0));
        for (index, amp) in joint.iter_mut().enumerate() {
            let mut product = Complex64::new(1.0, 0.0);
            for (state, qubits) in &blocks {
                let mut local = 0usize;
                for (bit, &q) in qubits.iter().enumerate() {
                    local |= ((index >> q) & 1) << bit;
                }
                product *= state[local];
            }
            *amp = product;
        }
        Ok(joint)
    }
}

fn non_clifford_error(gate: &Gate) -> PrismError {
    PrismError::BackendUnsupported {
        backend: "factored-stabilizer".to_string(),
        operation: format!(
            "non-Clifford gate `{}` (factored stabilizer supports Clifford gates only)",
            gate.name()
        ),
    }
}

fn is_clifford_gate(gate: &Gate) -> bool {
    match gate {
        Gate::Id
        | Gate::X
        | Gate::Y
        | Gate::Z
        | Gate::H
        | Gate::S
        | Gate::Sdg
        | Gate::SX
        | Gate::SXdg
        | Gate::Cx
        | Gate::Cz
        | Gate::Swap => true,
        Gate::T
        | Gate::Tdg
        | Gate::Rx(_)
        | Gate::Ry(_)
        | Gate::Rz(_)
        | Gate::P(_)
        | Gate::Rzz(_)
        | Gate::Cu(_)
        | Gate::Mcu(_)
        | Gate::Fused(_)
        | Gate::BatchPhase(_)
        | Gate::BatchRzz(_)
        | Gate::DiagonalBatch(_)
        | Gate::MultiFused(_)
        | Gate::Fused2q(_)
        | Gate::Multi2q(_)
        | Gate::QftBlock { .. }
        | Gate::PauliRot(_)
        | Gate::MultiPauliRot(_)
        | Gate::Unitary(_) => false,
    }
}

fn instruction_has_measure_or_reset(inst: &Instruction) -> bool {
    match inst {
        Instruction::Measure { .. } | Instruction::Reset { .. } => true,
        Instruction::Region(region) => region.body().iter().any(instruction_has_measure_or_reset),
        Instruction::Gate { .. }
        | Instruction::Barrier { .. }
        | Instruction::Save { .. }
        | Instruction::Conditional { .. } => false,
    }
}

fn has_mid_circuit_meas_or_reset(instructions: &[Instruction]) -> bool {
    let mut seen_meas_or_reset = false;
    for inst in instructions {
        match inst {
            Instruction::Measure { .. } | Instruction::Reset { .. } => {
                seen_meas_or_reset = true;
            }
            Instruction::Gate { .. } | Instruction::Conditional { .. } => {
                if seen_meas_or_reset {
                    return true;
                }
            }
            Instruction::Region(region) => {
                if seen_meas_or_reset || region.body().iter().any(instruction_has_measure_or_reset)
                {
                    return true;
                }
            }
            Instruction::Barrier { .. } | Instruction::Save { .. } => {}
        }
    }
    false
}
