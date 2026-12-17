//! Per-component Clifford tableau (`SubTableau`) and destabilizer storage.

use num_complex::Complex64;
use rand::RngExt;
use rand_chacha::ChaCha8Rng;
use smallvec::SmallVec;

use crate::backend::stabilizer::dense;
use crate::backend::stabilizer::kernels::{self, rowops};
use crate::circuit::Instruction;
use crate::error::Result;
use crate::gates::Gate;
use crate::limits::ResolvedLimits;
use std::borrow::Cow;

use super::*;

/// How far a sub-tableau's rows can be trusted beyond the stabilizer group.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Destabs {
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

pub(super) struct SubTableau {
    pub(super) n: usize,
    pub(super) num_words: usize,
    pub(super) xz: Vec<u64>,
    pub(super) phase: Vec<bool>,
    pub(super) qubits: SmallVec<[usize; 8]>,
    pub(super) destabs: Destabs,
}

impl SubTableau {
    pub(super) fn new_single(global_qubit: usize) -> Self {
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
    pub(super) fn stride(&self) -> usize {
        2 * self.num_words
    }

    /// Position of `global` in the cluster's qubit list, which every merge
    /// and split keeps sorted.
    #[inline(always)]
    pub(super) fn local_qubit(&self, global: usize) -> usize {
        let first = self.qubits[0];
        if global >= first && self.qubits[self.n - 1] - first == self.n - 1 {
            let idx = global - first;
            debug_assert_eq!(self.qubits[idx], global);
            return idx;
        }
        self.qubits.binary_search(&global).unwrap()
    }

    #[inline(always)]
    pub(super) fn bit(&self, row: usize, axis: usize, q: usize) -> bool {
        self.xz[row * self.stride() + axis + q / 64] >> (q % 64) & 1 != 0
    }

    /// Word offset of the axis holding qubit `q`'s pivot in a reduced
    /// tableau: 0 for X, `num_words` for Z.
    #[inline(always)]
    pub(super) fn pivot_axis(&self, q: usize) -> usize {
        if self.bit(q, self.num_words, q) {
            0
        } else {
            self.num_words
        }
    }

    /// Row index where gate sweeps begin: `n` when destabilizers are deferred
    /// or already stale, `0` when destabilizers stay live.
    #[inline(always)]
    pub(super) fn prepare_gate_rows(&mut self, lazy: bool) -> usize {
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
    pub(super) fn gate_rows(&mut self, lazy: bool) -> (&mut [u64], &mut [bool]) {
        let row_start = self.prepare_gate_rows(lazy);
        let start = row_start * self.stride();
        (&mut self.xz[start..], &mut self.phase[row_start..])
    }

    /// Batched gate application over this cluster's rows, reusing the dense
    /// backend's word grouping. Worth the buffering only once a row spans
    /// enough words that one pass per gate is the cost; below that the cluster
    /// sits in cache and the per-gate path is already free.
    pub(super) fn apply_gate_run(
        &mut self,
        instructions: &[Instruction],
        lazy: bool,
    ) -> Result<()> {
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

    pub(super) fn dispatch_gate(
        &mut self,
        gate: &Gate,
        local_targets: &[usize],
        lazy: bool,
    ) -> Result<()> {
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

    pub(super) fn rowmul(&mut self, h: usize, i: usize) {
        rowops::rowmul(&mut self.xz, &mut self.phase, self.num_words, h, i);
    }

    pub(super) fn zero_row(&mut self, r: usize) {
        rowops::zero_row(&mut self.xz, &mut self.phase, self.num_words, r);
    }

    pub(super) fn set_unit_row(&mut self, row: usize, axis: usize, q: usize) {
        self.zero_row(row);
        let at = row * self.stride() + axis + q / 64;
        self.xz[at] |= 1u64 << (q % 64);
    }

    pub(super) fn swap_rows(&mut self, a: usize, b: usize) {
        let stride = self.stride();
        let (lo, hi) = (a.min(b), a.max(b));
        let (head, tail) = self.xz.split_at_mut(hi * stride);
        head[lo * stride..(lo + 1) * stride].swap_with_slice(&mut tail[..stride]);
        self.phase.swap(a, b);
    }

    /// Multiply stabilizer row `pivot` into every other stabilizer row set at
    /// bit (`axis`, `q`), leaving `pivot` the only one.
    pub(super) fn eliminate(&mut self, axis: usize, q: usize, pivot: usize) {
        let at = axis + q / 64;
        let mask = 1u64 << (q % 64);
        for r in self.n..2 * self.n {
            if r != pivot && self.xz[r * self.stride() + at] & mask != 0 {
                self.rowmul(r, pivot);
            }
        }
    }

    pub(super) fn reduce(&mut self) {
        rowops::materialize_destabilizers(&mut self.xz, &mut self.phase, self.n, self.num_words);
        self.destabs = Destabs::Reduced;
    }

    /// Measure Z on `local_q`.
    ///
    /// A reduced tableau stays reduced in O(k * words). A live tableau runs
    /// standard Aaronson-Gottesman measurement in O(k * words) without
    /// rebuilding destabilizers. A stale tableau reduces once first.
    pub(super) fn measure(&mut self, local_q: usize, rng: &mut ChaCha8Rng) -> bool {
        match self.destabs {
            Destabs::Reduced => self.measure_reduced(local_q, rng),
            Destabs::Live => self.measure_live(local_q, rng),
            Destabs::Stale => {
                self.reduce();
                self.measure_reduced(local_q, rng)
            }
        }
    }

    pub(super) fn measure_live(&mut self, local_q: usize, rng: &mut ChaCha8Rng) -> bool {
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

    pub(super) fn measure_reduced(&mut self, local_q: usize, rng: &mut ChaCha8Rng) -> bool {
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

    pub(super) fn is_all_diagonal(&self) -> bool {
        let stride = self.stride();
        for r in self.n..2 * self.n {
            let base = r * stride;
            if self.xz[base..base + self.num_words].iter().any(|&w| w != 0) {
                return false;
            }
        }
        true
    }

    pub(super) fn is_unit_row(&self, row: usize, axis: usize, q: usize) -> bool {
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

    pub(super) fn reset_qubit(&mut self, local_q: usize, rng: &mut ChaCha8Rng) {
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
    pub(super) fn rows_with_destabilizers(&self) -> rowops::TableauRows<'_> {
        if self.destabs != Destabs::Stale {
            return (Cow::Borrowed(&self.xz), Cow::Borrowed(&self.phase));
        }
        let mut xz = self.xz.clone();
        let mut phase = self.phase.clone();
        rowops::materialize_destabilizers(&mut xz, &mut phase, self.n, self.num_words);
        (Cow::Owned(xz), Cow::Owned(phase))
    }

    pub(super) fn compute_probabilities(&self, limits: &ResolvedLimits) -> Result<Vec<f64>> {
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

    pub(super) fn compute_statevector(&self, limits: &ResolvedLimits) -> Result<Vec<Complex64>> {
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
