//! Distributed gate application, measurement, sampling, collapse, and reset kernels.

use num_complex::Complex64;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::DistributedStatevectorBackend;
#[cfg(feature = "parallel")]
use super::shard::PAR_SHARD_LEN;
use super::shard::{
    add_shard, apply_batch_phase_local, apply_batch_rzz_local, apply_diagonal_batch_local,
    apply_multi_fused_local, butterfly_shard, combine_shard, for_each_pair_tile, gather_indexed,
    half_norm_sqr, required_local_qubits, scale_shard, scale_shard_masked, scatter_indexed,
    zero_shard,
};
use crate::backend::simd;
use crate::backend::statevector::kernels::apply_parity2q;
use crate::backend::{Backend, measurement_inv_norm};
#[cfg(feature = "parallel")]
use crate::backend::{MIN_PAR_ELEMS, chunk_min_len};
use crate::circuit::{Instruction, SmallVec, smallvec};
use crate::error::Result;
use crate::gates::{Gate, is_diagonal_2x2};

impl DistributedStatevectorBackend {
    pub(super) fn apply_global_1q(&mut self, target: usize, mat: [[Complex64; 2]; 2]) {
        #[cfg(feature = "gpu")]
        if self.is_on_gpu() {
            self.gpu_apply_global_1q(target, mat)
                .expect("gpu global 1q gate failed");
            return;
        }
        let partner = self.context.rank() ^ (1usize << self.global_bit(target));
        let (c_self, c_remote) = if self.rank_bit_set(target) {
            (mat[1][1], mat[1][0])
        } else {
            (mat[0][0], mat[0][1])
        };
        let len = self.inner.state.len();
        let chunk = self.exchange_chunk.min(len).max(1);
        self.ensure_recv(chunk);
        let mut off = 0;
        while off < len {
            let end = (off + chunk).min(len);
            self.count_exchange(end - off);
            let recv = &mut self.recv[..end - off];
            self.context
                .comm()
                .sendrecv_c64(partner, &self.inner.state[off..end], recv);
            combine_shard(&mut self.inner.state[off..end], recv, c_self, c_remote);
            off = end;
        }
    }

    /// Apply a diagonal one qubit gate whose target is stored in the rank id,
    /// which scales the whole slice by `d0` or `d1`.
    pub(super) fn apply_global_diagonal_1q(&mut self, target: usize, d0: Complex64, d1: Complex64) {
        let factor = if self.rank_bit_set(target) { d1 } else { d0 };
        #[cfg(feature = "gpu")]
        if self.is_on_gpu() {
            self.inner
                .gpu_scale_global(factor)
                .expect("gpu global diagonal scale failed");
            return;
        }
        scale_shard(&mut self.inner.state, factor);
    }

    /// Apply a 2x2 matrix to a local target under local controls, through the
    /// inner backend's controlled kernels.
    pub(super) fn apply_local_controlled_1q(
        &mut self,
        local_controls: &[usize],
        target: usize,
        mat: [[Complex64; 2]; 2],
    ) {
        let gate = match local_controls.len() {
            0 => {
                self.inner
                    .apply_1q_matrix(target, &mat)
                    .expect("local 1q matrix");
                return;
            }
            1 => Gate::cu(mat),
            n => Gate::mcu(mat, n as u8),
        };
        let mut targets: SmallVec<[usize; 4]> = local_controls.iter().copied().collect();
        targets.push(target);
        self.inner
            .apply(&Instruction::Gate { gate, targets })
            .expect("local controlled 1q");
    }

    /// Apply a 2x2 matrix to a global target qubit, gated by local control
    /// qubits (all must be 1). Only the control-selected sublattice is
    /// consumed, so with `k` controls each rank packs and exchanges `len / 2^k`
    /// amplitudes instead of the full slice. Both ranks enumerate the same
    /// sublattice in ascending index order, so the exchange stays aligned.
    /// Tiled by `exchange_chunk` like the direct global exchange.
    pub(super) fn apply_global_controlled_1q(
        &mut self,
        local_controls: &[usize],
        target: usize,
        mat: [[Complex64; 2]; 2],
    ) {
        if local_controls.is_empty() {
            self.apply_global_1q(target, mat);
            return;
        }
        #[cfg(feature = "gpu")]
        if self.is_on_gpu() {
            self.with_gpu_shard_on_host(|this| {
                this.apply_global_controlled_1q(local_controls, target, mat);
                Ok(())
            })
            .expect("gpu global controlled 1q fallback failed");
            return;
        }
        let partner = self.context.rank() ^ (1usize << self.global_bit(target));
        let (c_self, c_remote) = if self.rank_bit_set(target) {
            (mat[1][1], mat[1][0])
        } else {
            (mat[0][0], mat[0][1])
        };

        let mut ctrl_pos: SmallVec<[usize; 4]> = local_controls.iter().copied().collect();
        ctrl_pos.sort_unstable();
        let index_of = |flat: usize| {
            let mut i = flat;
            for &p in &ctrl_pos {
                let low = i & ((1usize << p) - 1);
                i = ((i >> p) << (p + 1)) | (1usize << p) | low;
            }
            i
        };
        let moving = self.inner.state.len() >> ctrl_pos.len();
        let chunk = self.exchange_chunk.min(moving).max(1);
        self.ensure_pack(chunk);
        self.ensure_recv(chunk);
        let mut off = 0;
        while off < moving {
            let count = (off + chunk).min(moving) - off;
            gather_indexed(&mut self.pack[..count], &self.inner.state, |k| {
                index_of(off + k)
            });
            self.count_exchange(count);
            self.context
                .comm()
                .sendrecv_c64(partner, &self.pack[..count], &mut self.recv[..count]);
            scatter_indexed(
                &mut self.inner.state,
                &self.recv[..count],
                |k| index_of(off + k),
                |own, remote| c_self * own + c_remote * remote,
            );
            off += count;
        }
    }

    /// Apply a controlled gate (one target, zero or more controls) whose qubit
    /// set may span local and global qubits. Covers Cx, Cu, and Mcu uniformly.
    /// A diagonal target matrix needs no communication regardless of the split.
    pub(super) fn apply_controlled_dist(
        &mut self,
        controls: &[usize],
        target: usize,
        mat: [[Complex64; 2]; 2],
    ) {
        let local = self.local_qubits();
        let mut local_controls: SmallVec<[usize; 4]> = SmallVec::new();
        for &c in controls {
            if c < local {
                local_controls.push(c);
            } else if !self.rank_bit_set(c) {
                // A zero global control disables the gate on this rank.
                return;
            }
        }

        if target < local {
            self.apply_local_controlled_1q(&local_controls, target, mat);
        } else if is_diagonal_2x2(&mat) {
            // A global diagonal target contributes its rank bit: scale the
            // control-selected sublattice by the selected diagonal entry.
            let d = if self.rank_bit_set(target) {
                mat[1][1]
            } else {
                mat[0][0]
            };
            #[cfg(feature = "gpu")]
            if self.is_on_gpu() {
                self.apply_local_corner_phase(&local_controls, d);
                return;
            }
            if local_controls.is_empty() {
                scale_shard(&mut self.inner.state, d);
                return;
            }
            let ctrl_mask: usize = local_controls.iter().map(|&c| 1usize << c).sum();
            scale_shard_masked(&mut self.inner.state, ctrl_mask, d);
        } else {
            self.apply_global_controlled_1q(&local_controls, target, mat);
        }
    }

    /// Apply a controlled diagonal gate `diag(1, phase)` on the all ones corner
    /// of its qubit set. Covers Cz, controlled phase, and diagonal Mcu with no
    /// communication: a global qubit contributes a constant rank bit, and
    /// local qubits restrict which slice indices receive the phase.
    ///
    /// The residual on local qubits is another controlled phase gate, so it uses
    /// the inner backend kernels.
    pub(super) fn apply_controlled_phase_dist(&mut self, qubits: &[usize], phase: Complex64) {
        let local = self.local_qubits();
        let mut local_qubits: SmallVec<[usize; 8]> = SmallVec::new();
        for &q in qubits {
            if q < local {
                local_qubits.push(q);
            } else if !self.rank_bit_set(q) {
                // A zero global corner bit makes the gate inactive on this rank.
                return;
            }
        }
        self.apply_local_corner_phase(&local_qubits, phase);
    }

    /// Apply `phase` on the all ones corner through the inner backend.
    pub(super) fn apply_local_corner_phase(&mut self, local_qubits: &[usize], phase: Complex64) {
        let z = Complex64::new(0.0, 0.0);
        let one = Complex64::new(1.0, 0.0);
        match local_qubits.len() {
            0 => {
                #[cfg(feature = "gpu")]
                if self.is_on_gpu() {
                    self.inner
                        .gpu_scale_global(phase)
                        .expect("gpu corner phase scale failed");
                    return;
                }
                scale_shard(&mut self.inner.state, phase);
            }
            1 => self
                .inner
                .apply_1q_matrix(local_qubits[0], &[[one, z], [z, phase]])
                .expect("local diagonal phase"),
            n => {
                let mat = [[one, z], [z, phase]];
                let gate = if n == 2 {
                    Gate::cu(mat)
                } else {
                    Gate::mcu(mat, (n - 1) as u8)
                };
                self.inner
                    .apply(&Instruction::Gate {
                        gate,
                        targets: local_qubits.iter().copied().collect(),
                    })
                    .expect("local controlled phase");
            }
        }
    }

    /// Apply `Rzz(theta)` across any local or global split. Rzz is diagonal,
    /// `phase = exp(-i theta/2)` when the two qubit bits agree and
    /// `exp(i theta/2)` when they differ, so no communication is needed: a
    /// global qubit contributes a constant rank bit to the parity.
    pub(super) fn apply_rzz_dist(&mut self, q0: usize, q1: usize, theta: f64) {
        let phase_same = Complex64::from_polar(1.0, -theta / 2.0);
        let phase_diff = Complex64::from_polar(1.0, theta / 2.0);
        self.apply_rzz_phases_dist(q0, q1, phase_same, phase_diff);
    }

    /// Apply a parity diagonal two qubit phase. Shared by `Rzz` and
    /// `Parity2q`; it needs no communication.
    pub(super) fn apply_rzz_phases_dist(
        &mut self,
        q0: usize,
        q1: usize,
        phase_same: Complex64,
        phase_diff: Complex64,
    ) {
        let local = self.local_qubits();

        match (q0 < local, q1 < local) {
            (true, true) => {
                #[cfg(feature = "gpu")]
                if self.is_on_gpu() {
                    let data = crate::gates::DiagonalBatchData::new(vec![
                        crate::gates::DiagEntry::Parity2q {
                            q0,
                            q1,
                            same: phase_same,
                            diff: phase_diff,
                        },
                    ]);
                    self.inner
                        .apply_gate_ref(&Gate::DiagonalBatch(Box::new(data)), &[])
                        .expect("gpu local parity2q failed");
                    return;
                }
                apply_parity2q(
                    &mut self.inner.state,
                    self.inner.num_qubits,
                    q0,
                    q1,
                    phase_same,
                    phase_diff,
                );
            }
            (false, false) => {
                let parity =
                    ((self.rank_bit_set(q0) as usize) ^ (self.rank_bit_set(q1) as usize)) & 1;
                let factor = [phase_same, phase_diff][parity];
                #[cfg(feature = "gpu")]
                if self.is_on_gpu() {
                    self.inner
                        .gpu_scale_global(factor)
                        .expect("gpu global parity2q scale failed");
                    return;
                }
                scale_shard(&mut self.inner.state, factor);
            }
            (true, false) | (false, true) => {
                // One global qubit is fixed on this rank. The residual is a
                // diagonal one qubit gate.
                let (local_q, global_q) = if q0 < local { (q0, q1) } else { (q1, q0) };
                let gbit = self.rank_bit_set(global_q) as usize;
                // Local bit 0 uses parity gbit. Local bit 1 uses gbit ^ 1.
                let d0 = [phase_same, phase_diff][gbit];
                let d1 = [phase_same, phase_diff][gbit ^ 1];
                let z = Complex64::new(0.0, 0.0);
                self.inner
                    .apply_1q_matrix(local_q, &[[d0, z], [z, d1]])
                    .expect("local parity residual");
            }
        }
    }

    /// Apply `SWAP(a, b)` across any local or global split.
    ///
    /// Local pairs delegate to the inner kernel. With a global qubit, only the
    /// `|01>` and `|10>` amplitudes move.
    pub(super) fn apply_swap_dist(&mut self, a: usize, b: usize) {
        let local = self.local_qubits();
        match (a < local, b < local) {
            (true, true) => {
                self.inner
                    .apply(&Instruction::Gate {
                        gate: Gate::Swap,
                        targets: smallvec![a, b],
                    })
                    .expect("local swap");
            }
            (false, false) => self.swap_global_slices(a, b),
            (true, false) | (false, true) => {
                let (local_q, global_q) = if a < local { (a, b) } else { (b, a) };
                self.half_slice_swap(local_q, global_q);
            }
        }
    }

    /// Exchange whole slices between the rank pairs whose bits at global
    /// positions `a` and `b` differ; a rank with equal bits holds fixed points
    /// of the SWAP and skips. The copy is elementwise, so the exchange streams
    /// in `exchange_chunk` tiles.
    pub(super) fn swap_global_slices(&mut self, a: usize, b: usize) {
        #[cfg(feature = "gpu")]
        if self.is_on_gpu() {
            self.gpu_swap_global_slices(a, b)
                .expect("gpu global swap failed");
            return;
        }
        if self.rank_bit_set(a) == self.rank_bit_set(b) {
            return;
        }
        let partner =
            self.context.rank() ^ (1usize << self.global_bit(a)) ^ (1usize << self.global_bit(b));
        let len = self.inner.state.len();
        let chunk = self.exchange_chunk.min(len).max(1);
        self.ensure_recv(chunk);
        let mut off = 0;
        while off < len {
            let end = (off + chunk).min(len);
            self.count_exchange(end - off);
            let recv = &mut self.recv[..end - off];
            self.context
                .comm()
                .sendrecv_c64(partner, &self.inner.state[off..end], recv);
            self.inner.state[off..end].copy_from_slice(recv);
            off = end;
        }
    }

    /// Apply a general 4x4 two qubit unitary across any local or global split.
    ///
    /// `mat` uses basis index `2*b0 + b1`, with `q0` as the high bit. Local
    /// pairs delegate to the inner kernel. One global qubit needs one exchange;
    /// two global qubits gather the rank group that shares both rank bits.
    pub(super) fn apply_2q_dist(&mut self, q0: usize, q1: usize, mat: &[[Complex64; 4]; 4]) {
        let local = self.local_qubits();
        match (q0 < local, q1 < local) {
            (true, true) => self.apply_local_fused_2q(q0, q1, mat),
            (true, false) | (false, true) => self.apply_2q_one_global(q0, q1, mat),
            (false, false) => self.apply_2q_two_global(q0, q1, mat),
        }
    }

    /// Apply a fully local 4x4 gate through the inner backend's tiled kernel.
    pub(super) fn apply_local_fused_2q(&mut self, q0: usize, q1: usize, mat: &[[Complex64; 4]; 4]) {
        #[cfg(feature = "gpu")]
        if self.is_on_gpu() {
            self.inner
                .apply_gate_ref(&Gate::Fused2q(Box::new(*mat)), &[q0, q1])
                .expect("gpu local fused 2q failed");
            return;
        }
        self.inner.apply_fused_2q(q0, q1, mat);
    }

    /// One qubit is local and one is global. Exchange with the partner rank,
    /// then recompute each amplitude from the four inputs of the 2x2 block.
    /// Each pair block of `2^(local_q + 1)` amplitudes is self-contained, so the
    /// exchange streams in tiles of whole blocks.
    pub(super) fn apply_2q_one_global(&mut self, q0: usize, q1: usize, mat: &[[Complex64; 4]; 4]) {
        #[cfg(feature = "gpu")]
        if self.is_on_gpu() {
            self.with_gpu_shard_on_host(|this| {
                this.apply_2q_one_global(q0, q1, mat);
                Ok(())
            })
            .expect("gpu 2q one-global fallback failed");
            return;
        }
        let local = self.local_qubits();
        let (local_q, global_q, global_is_q0) = if q0 < local {
            (q0, q1, false)
        } else {
            (q1, q0, true)
        };
        let partner = self.context.rank() ^ (1usize << self.global_bit(global_q));
        let len = self.inner.state.len();
        let chunk = self.block_chunk(local_q + 1, len);
        self.ensure_recv(chunk);

        let g = self.rank_bit_set(global_q) as usize;
        // Basis index in `mat` is `2*b_q0 + b_q1`.
        let basis = |gbit: usize, lbit: usize| -> usize {
            if global_is_q0 {
                (gbit << 1) | lbit
            } else {
                (lbit << 1) | gbit
            }
        };
        // Columns in input order: own lo, own hi, partner lo, partner hi.
        let cols = [basis(g, 0), basis(g, 1), basis(1 - g, 0), basis(1 - g, 1)];
        let coeffs = |row: usize| cols.map(|c| mat[row][c]);
        let (m_lo, m_hi) = (coeffs(basis(g, 0)), coeffs(basis(g, 1)));
        let mut off = 0;
        while off < len {
            let end = (off + chunk).min(len);
            self.count_exchange(end - off);
            let recv = &mut self.recv[..end - off];
            self.context
                .comm()
                .sendrecv_c64(partner, &self.inner.state[off..end], recv);
            // Both outputs of a pair read both inputs, so each pair is finished
            // before either slot is written.
            for_each_pair_tile(
                &mut self.inner.state[off..end],
                recv,
                local_q,
                |lo, hi, rlo, rhi| {
                    for (((s0, s1), &r0), &r1) in
                        lo.iter_mut().zip(hi).zip(rlo.iter()).zip(rhi.iter())
                    {
                        let (own0, own1) = (*s0, *s1);
                        *s0 = m_lo[0] * own0 + m_lo[1] * own1 + m_lo[2] * r0 + m_lo[3] * r1;
                        *s1 = m_hi[0] * own0 + m_hi[1] * own1 + m_hi[2] * r0 + m_hi[3] * r1;
                    }
                },
            );
            off = end;
        }
    }

    /// Apply a run of two qubit gates that all pair a local qubit with the same
    /// global qubit. One exchange serves the whole run: after it this rank holds
    /// both halves of the pair subspace, so each entry updates the local slice
    /// and the mirrored partner copy together, exactly as the partner does with
    /// the roles flipped. Sums run in canonical basis order so both ranks
    /// produce bit-identical copies and stay in lockstep without further
    /// communication. Every entry's pair block fits inside a tile of whole
    /// blocks of the widest entry, so the exchange streams in such tiles and
    /// the run is applied tile by tile.
    pub(super) fn apply_2q_run_one_global(
        &mut self,
        global_q: usize,
        entries: &[(usize, usize, [[Complex64; 4]; 4])],
    ) {
        #[cfg(feature = "gpu")]
        if self.is_on_gpu() {
            self.with_gpu_shard_on_host(|this| {
                this.apply_2q_run_one_global(global_q, entries);
                Ok(())
            })
            .expect("gpu 2q run one-global fallback failed");
            return;
        }
        let partner = self.context.rank() ^ (1usize << self.global_bit(global_q));
        let local_of = |q0: usize, q1: usize| if q0 == global_q { q1 } else { q0 };
        let widest = entries
            .iter()
            .map(|&(q0, q1, _)| local_of(q0, q1))
            .max()
            .expect("a run has at least one entry");
        let len = self.inner.state.len();
        let chunk = self.block_chunk(widest + 1, len);
        self.ensure_recv(chunk);

        let g = self.rank_bit_set(global_q) as usize;
        let zero = Complex64::new(0.0, 0.0);
        let mut off = 0;
        while off < len {
            let end = (off + chunk).min(len);
            self.count_exchange(end - off);
            let recv = &mut self.recv[..end - off];
            self.context
                .comm()
                .sendrecv_c64(partner, &self.inner.state[off..end], recv);
            for &(q0, q1, ref mat) in entries {
                let (local_q, global_is_q0) = (local_of(q0, q1), q0 == global_q);
                let basis = |gbit: usize, lbit: usize| -> usize {
                    if global_is_q0 {
                        (gbit << 1) | lbit
                    } else {
                        (lbit << 1) | gbit
                    }
                };
                // Slot order: state lo, state hi, recv lo, recv hi.
                let slots = [basis(g, 0), basis(g, 1), basis(1 - g, 0), basis(1 - g, 1)];
                for_each_pair_tile(
                    &mut self.inner.state[off..end],
                    recv,
                    local_q,
                    |lo, hi, rlo, rhi| {
                        for (((s0, s1), r0), r1) in lo.iter_mut().zip(hi).zip(rlo).zip(rhi) {
                            let mut by_col = [zero; 4];
                            by_col[slots[0]] = *s0;
                            by_col[slots[1]] = *s1;
                            by_col[slots[2]] = *r0;
                            by_col[slots[3]] = *r1;
                            let mut outs = [zero; 4];
                            for (out, &row) in outs.iter_mut().zip(slots.iter()) {
                                for (c, &amp) in by_col.iter().enumerate() {
                                    *out += mat[row][c] * amp;
                                }
                            }
                            *s0 = outs[0];
                            *s1 = outs[1];
                            *r0 = outs[2];
                            *r1 = outs[3];
                        }
                    },
                );
            }
            off = end;
        }
    }

    /// Both qubits global. The four `(q0, q1)` slices live on four ranks that
    /// share every other rank bit. Two pairwise exchanges of one slice each
    /// replace a gather of the other three. Write `a(c0, c1)` for the slice on
    /// the rank whose bits are `(c0, c1)`, `b(c0, c1) = 2 c0 + c1` for the basis
    /// index, `m = mat[b(g0, g1)]` for this rank's row, and `m' = mat[b(g0, 1 - g1)]`
    /// for the row of the partner across `q1`:
    ///
    /// 1. Exchange with `rank ^ bit(q0)`: send `a(g0, g1)`, receive `a(1 - g0, g1)`.
    ///    Form in place `p = m[b(g0, g1)] a(g0, g1) + m[b(1 - g0, g1)] a(1 - g0, g1)`
    ///    and, into the pack buffer, the partial the `q1` partner needs,
    ///    `u = m'[b(g0, g1)] a(g0, g1) + m'[b(1 - g0, g1)] a(1 - g0, g1)`.
    /// 2. Exchange with `rank ^ bit(q1)`: send `u`, receive the mirrored partial
    ///    `t = m[b(g0, 1 - g1)] a(g0, 1 - g1) + m[b(1 - g0, 1 - g1)] a(1 - g0, 1 - g1)`.
    ///    The output row is `p + t`.
    ///
    /// Both steps are elementwise, so each `exchange_chunk` tile runs through
    /// both exchanges before the next tile starts; the transient buffers are
    /// two tiles rather than three slices. Volume is `2 len` amplitudes per rank
    /// against `3 len` for the gather. The association `(own + q0 partner) +
    /// (q1 partner + diagonal partner)` differs from the gather's left to right
    /// sum by rounding only.
    pub(super) fn apply_2q_two_global(&mut self, q0: usize, q1: usize, mat: &[[Complex64; 4]; 4]) {
        #[cfg(feature = "gpu")]
        if self.is_on_gpu() {
            self.with_gpu_shard_on_host(|this| {
                this.apply_2q_two_global(q0, q1, mat);
                Ok(())
            })
            .expect("gpu 2q two-global fallback failed");
            return;
        }
        let rank = self.context.rank();
        let bit0 = 1usize << self.global_bit(q0);
        let bit1 = 1usize << self.global_bit(q1);
        let g0 = (rank & bit0 != 0) as usize;
        let g1 = (rank & bit1 != 0) as usize;
        let basis = |c0: usize, c1: usize| (c0 << 1) | c1;
        let (row, forward_row) = (basis(g0, g1), basis(g0, 1 - g1));
        let (own, across) = (basis(g0, g1), basis(1 - g0, g1));
        let keep = [mat[row][own], mat[row][across]];
        let forward = [mat[forward_row][own], mat[forward_row][across]];

        let len = self.inner.state.len();
        let chunk = self.exchange_chunk.min(len).max(1);
        self.ensure_recv(chunk);
        self.ensure_pack(chunk);
        let mut off = 0;
        while off < len {
            let end = (off + chunk).min(len);
            let count = end - off;
            self.count_exchange(count);
            self.context.comm().sendrecv_c64(
                rank ^ bit0,
                &self.inner.state[off..end],
                &mut self.recv[..count],
            );
            butterfly_shard(
                &mut self.inner.state[off..end],
                &self.recv[..count],
                &mut self.pack[..count],
                keep,
                forward,
            );
            self.count_exchange(count);
            self.context.comm().sendrecv_c64(
                rank ^ bit1,
                &self.pack[..count],
                &mut self.recv[..count],
            );
            add_shard(&mut self.inner.state[off..end], &self.recv[..count]);
            off = end;
        }
    }

    /// Dispatch a gate that spans at least one global qubit.
    pub(super) fn apply_global_multi_qubit(
        &mut self,
        gate: &Gate,
        targets: &[usize],
    ) -> Result<()> {
        match gate {
            Gate::Cx => {
                self.apply_controlled_dist(&targets[..1], targets[1], Gate::X.matrix_2x2());
                Ok(())
            }
            Gate::Cz => {
                self.apply_controlled_phase_dist(
                    &[targets[0], targets[1]],
                    -Complex64::new(1.0, 0.0),
                );
                Ok(())
            }
            Gate::Swap => {
                self.apply_swap_dist(targets[0], targets[1]);
                Ok(())
            }
            Gate::Rzz(theta) => {
                self.apply_rzz_dist(targets[0], targets[1], *theta);
                Ok(())
            }
            Gate::Cu(mat) => {
                if let Some(phase) = gate.controlled_phase() {
                    self.apply_controlled_phase_dist(&[targets[0], targets[1]], phase);
                } else {
                    self.apply_controlled_dist(&targets[..1], targets[1], **mat);
                }
                Ok(())
            }
            Gate::Mcu(data) => {
                let num_ctrl = data.num_controls as usize;
                let controls = &targets[..num_ctrl];
                let target = targets[num_ctrl];
                if let Some(phase) = gate.controlled_phase() {
                    let mut corner: Vec<usize> = controls.to_vec();
                    corner.push(target);
                    self.apply_controlled_phase_dist(&corner, phase);
                } else {
                    self.apply_controlled_dist(controls, target, data.mat);
                }
                Ok(())
            }
            Gate::Fused2q(mat) => {
                self.apply_2q_dist(targets[0], targets[1], mat);
                Ok(())
            }
            Gate::Multi2q(data) => {
                // Consecutive entries sharing one global qubit have the same
                // partner (a CNOT star onto one qubit); one exchange serves
                // the whole run.
                let local = self.local_qubits();
                let one_global_on = |entry: &(usize, usize, [[Complex64; 4]; 4])| {
                    let (q0, q1, _) = *entry;
                    match (q0 < local, q1 < local) {
                        (true, false) => Some(q1),
                        (false, true) => Some(q0),
                        _ => None,
                    }
                };
                let mut i = 0;
                while i < data.gates.len() {
                    let Some(g) = one_global_on(&data.gates[i]) else {
                        let (q0, q1, ref mat) = data.gates[i];
                        self.apply_2q_dist(q0, q1, mat);
                        i += 1;
                        continue;
                    };
                    let mut end = i + 1;
                    while end < data.gates.len() && one_global_on(&data.gates[end]) == Some(g) {
                        end += 1;
                    }
                    if end - i == 1 {
                        let (q0, q1, ref mat) = data.gates[i];
                        self.apply_2q_one_global(q0, q1, mat);
                    } else {
                        self.apply_2q_run_one_global(g, &data.gates[i..end]);
                    }
                    i = end;
                }
                Ok(())
            }
            Gate::MultiFused(data) => {
                let local = self.local_qubits();
                let rank = self.context.rank();
                let global_nondiag = apply_multi_fused_local(&mut self.inner, data, local, rank);
                for (q, mat) in global_nondiag {
                    self.apply_global_1q(q, mat);
                }
                Ok(())
            }
            Gate::BatchPhase(data) => {
                let local = self.local_qubits();
                let rank = self.context.rank();
                apply_batch_phase_local(&mut self.inner, targets[0], &data.phases, local, rank);
                Ok(())
            }
            Gate::BatchRzz(data) => {
                let local = self.local_qubits();
                let rank = self.context.rank();
                apply_batch_rzz_local(&mut self.inner, &data.edges, local, rank);
                Ok(())
            }
            Gate::DiagonalBatch(data) => {
                let local = self.local_qubits();
                let rank = self.context.rank();
                apply_diagonal_batch_local(&mut self.inner, &data.entries, local, rank);
                Ok(())
            }
            Gate::Unitary(_) => Err(self.unsupported(&format!(
                "dense multi-qubit gate `{}` on more qubits than one rank holds locally",
                gate.name()
            ))),
            _ => Err(self.unsupported("gate spanning a global qubit")),
        }
    }

    /// Total scaled weight of the `qubit == outcome` subspace across ranks, summed in
    /// rank order so every rank compares its draws against the same bits; an MPI
    /// reduction need not return identical bits on every rank.
    pub(super) fn prob_outcome_global(&self, qubit: usize, outcome: bool) -> f64 {
        #[cfg(feature = "gpu")]
        if self.is_on_gpu() {
            let local_prob = if qubit < self.local_qubits() {
                self.inner
                    .gpu_prob_outcome(qubit, outcome)
                    .expect("gpu prob outcome failed")
            } else if self.rank_bit_set(qubit) == outcome {
                self.inner.gpu_norm_sqr().expect("gpu norm sqr failed")
            } else {
                0.0
            };
            let parts = self.context.comm().allgather_f64(&[local_prob]);
            return parts.iter().sum::<f64>();
        }
        let norm_sq = self.inner.pending_norm * self.inner.pending_norm;
        let local_prob = if qubit < self.local_qubits() {
            half_norm_sqr(&self.inner.state, qubit, outcome)
        } else if self.rank_bit_set(qubit) == outcome {
            crate::backend::state_norm_sqr(&self.inner.state)
        } else {
            0.0
        };
        let parts = self.context.comm().allgather_f64(&[local_prob]);
        parts.iter().sum::<f64>() * norm_sq
    }

    fn scale_pending_norm(&mut self, factor: f64) {
        #[cfg(feature = "gpu")]
        if self.is_on_gpu() {
            self.inner
                .gpu_scale_pending_norm(factor)
                .expect("gpu scale pending_norm failed");
            return;
        }
        self.inner.pending_norm *= factor;
    }

    /// Total weight of the `qubit == 1` subspace across all ranks. Used by
    /// measurement and as `P(qubit = 1)`.
    pub(super) fn prob_one_global(&self, qubit: usize) -> f64 {
        self.prob_outcome_global(qubit, true)
    }

    /// Measure `qubit`, collapse the state, and record the bit. Deterministic
    /// across ranks: the outcome is drawn from the lockstep `meas_rng` against a
    /// probability summed in rank order, so every rank collapses to the same branch.
    pub(super) fn measure_dist(&mut self, qubit: usize, classical_bit: usize) {
        let qubit = self.physical_qubit(qubit);
        let prob_one = self.prob_one_global(qubit);
        let outcome = self.meas_rng.random::<f64>() < prob_one;
        self.inner.classical_bits[classical_bit] = outcome;
        self.collapse(qubit, outcome);
        self.scale_pending_norm(measurement_inv_norm(outcome, prob_one));
    }

    /// Sample `num_shots` computational basis indices in circuit qubit order
    /// without gathering the dense state or probability vector on any rank.
    ///
    /// Relabeled qubits are first restored to their circuit positions with
    /// bounded exchanges, so each rank owns a contiguous slice in circuit
    /// order. Each rank then builds a cumulative distribution for its local
    /// slice. One gather shares a single mass value from each rank. Every rank
    /// assigns each shot to an owning rank from the same seeded draw stream, so
    /// every rank knows the owner sequence. Each owner samples its local
    /// distribution for its shots, one variable-count gather concatenates the
    /// owned indices in rank order, and each rank scatters them back into shot
    /// order. Buffers scale with the rank count and shot count, not the global
    /// state size.
    ///
    /// Collective: every rank must call this with identical `num_shots` and
    /// `seed`. The result is identical on every rank and reproduces the dense
    /// sampling path draw for draw, independent of the rank count, except
    /// when accumulated rounding differences move a draw across an interval
    /// edge in the cumulative distribution.
    pub(super) fn sample_state_indices_impl(
        &mut self,
        num_shots: usize,
        seed: u64,
    ) -> Result<Vec<u64>> {
        if num_shots == 0 {
            return Ok(Vec::new());
        }
        self.restore_identity_map();
        debug_assert!(self.map_identity);

        // The rank-local CDF is a working buffer half the size of the slice
        // this rank already holds, so the dense output cap does not gate it.
        #[cfg(feature = "gpu")]
        let mut local_cdf = if let Some(gpu) = self.inner.gpu_state() {
            gpu.probabilities()?
        } else {
            self.inner.host_probability_vector()
        };
        #[cfg(not(feature = "gpu"))]
        let mut local_cdf = self.inner.host_probability_vector();
        let mut acc = 0.0f64;
        for p in &mut local_cdf {
            acc += *p;
            *p = acc;
        }

        let masses = self.context.comm().allgather_f64(&[acc]);
        let mut rank_cdf = Vec::with_capacity(masses.len());
        let mut total = 0.0f64;
        for &m in &masses {
            total += m;
            rank_cdf.push(total);
        }
        if let Some(last) = rank_cdf.last_mut() {
            *last = 1.0;
        }

        let rank = self.context.rank();
        let size = self.context.size();
        let local_qubits = self.local_qubits();
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut owners = Vec::with_capacity(num_shots);
        let mut counts = vec![0usize; size];
        let mut owned = Vec::new();
        for _ in 0..num_shots {
            let r: f64 = rng.random();
            // First rank whose cumulative mass reaches r. The strict
            // comparison matches the dense binary search at exact boundary
            // hits and never selects an empty interval.
            let owner = rank_cdf.partition_point(|&c| c < r);
            owners.push(owner);
            counts[owner] += 1;
            if owner != rank {
                continue;
            }
            let residual = if owner == 0 {
                r
            } else {
                r - rank_cdf[owner - 1]
            };
            let local_idx = crate::backend::sampling::sample_from_cdf(&local_cdf, residual);
            owned.push(((rank as u64) << local_qubits) | local_idx as u64);
        }

        let gathered = self.context.comm().allgatherv_u64(&owned, &counts);
        let mut next = vec![0usize; size];
        for r in 1..size {
            next[r] = next[r - 1] + counts[r - 1];
        }
        let indices = owners
            .iter()
            .map(|&owner| {
                let i = next[owner];
                next[owner] += 1;
                gathered[i]
            })
            .collect();
        Ok(indices)
    }

    /// Zero the amplitudes inconsistent with `qubit == outcome`.
    pub(super) fn collapse(&mut self, qubit: usize, outcome: bool) {
        #[cfg(feature = "gpu")]
        if self.is_on_gpu() {
            if qubit < self.local_qubits() {
                self.inner
                    .gpu_collapse_local(qubit, outcome)
                    .expect("gpu collapse failed");
            } else if self.rank_bit_set(qubit) != outcome {
                self.inner.gpu_zero_state().expect("gpu zero state failed");
            }
            return;
        }
        if qubit < self.local_qubits() {
            fn dropped(block: &mut [Complex64], half: usize, outcome: bool) -> &mut [Complex64] {
                let (lo, hi) = block.split_at_mut(half);
                if outcome { lo } else { hi }
            }
            let half = 1usize << qubit;
            let block_size = half << 1;
            #[cfg(feature = "parallel")]
            if self.inner.state.len() >= PAR_SHARD_LEN {
                if self.inner.state.len() / block_size >= 4 {
                    self.inner
                        .state
                        .par_chunks_mut(block_size)
                        .with_min_len(chunk_min_len(block_size))
                        .for_each(|block| simd::zero_slice(dropped(block, half, outcome)));
                } else {
                    for block in self.inner.state.chunks_mut(block_size) {
                        dropped(block, half, outcome)
                            .par_chunks_mut(MIN_PAR_ELEMS)
                            .for_each(simd::zero_slice);
                    }
                }
                return;
            }
            for block in self.inner.state.chunks_mut(block_size) {
                simd::zero_slice(dropped(block, half, outcome));
            }
        } else if self.rank_bit_set(qubit) != outcome {
            // This rank holds the eliminated branch entirely.
            zero_shard(&mut self.inner.state);
        }
    }

    /// Reset `qubit` to `|0>` as one trajectory of the reset channel: sample
    /// the outcome, collapse onto it, then apply X when it is 1. The draw
    /// comes from the rank-replicated measurement stream, so every rank
    /// selects the same branch.
    pub(super) fn reset_dist(&mut self, qubit: usize) -> Result<()> {
        let physical = self.physical_qubit(qubit);
        let prob_one = self.prob_one_global(physical);
        let outcome = self.meas_rng.random::<f64>() < prob_one;
        self.collapse(physical, outcome);
        self.scale_pending_norm(measurement_inv_norm(outcome, prob_one));
        if outcome {
            self.apply_gate(&Gate::X, &[qubit])?;
        }
        Ok(())
    }

    /// Route a gate to the local fast path or the distributed paths.
    ///
    /// With relabeling on, SWAP becomes a map update, and qubits that need
    /// non-diagonal application are moved into local positions first, so the
    /// per-gate exchange paths below only fire when no eviction victim exists
    /// or relabeling is disabled.
    pub(super) fn apply_gate(&mut self, gate: &Gate, targets: &[usize]) -> Result<()> {
        if self.global_qubits == 0 {
            return self.inner.apply_gate_ref(gate, targets);
        }
        if matches!(gate, Gate::MultiPauliRot(_)) {
            return Err(self.unsupported("Pauli rotation batch over a sharded state"));
        }
        if self.relabel {
            self.touch_instruction(gate, targets);
            if matches!(gate, Gate::Swap) {
                self.swap_circuit_qubits(targets[0], targets[1]);
                return Ok(());
            }
            let req = required_local_qubits(gate, targets);
            if !req.is_empty() {
                self.make_local(&req);
            }
        }
        if matches!(gate, Gate::QftBlock { .. }) && !self.map_identity {
            return Err(self.unsupported("QftBlock with a permuted qubit map"));
        }
        let (pgate, ptargets) = self.to_physical(gate, targets);
        if self.instruction_qubits_local(&pgate, &ptargets) {
            return self.inner.apply_gate_ref(pgate.as_ref(), &ptargets);
        }
        self.apply_global_translated(pgate.as_ref(), &ptargets)
    }

    /// Apply a physical-qubit gate that spans at least one global qubit.
    pub(super) fn apply_global_translated(
        &mut self,
        pgate: &Gate,
        ptargets: &[usize],
    ) -> Result<()> {
        if matches!(
            pgate,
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
        ) || matches!(pgate, Gate::PauliRot(data) if data.axes.len() == 1)
        {
            let target = ptargets[0];
            let mat = pgate.matrix_2x2();
            if pgate.is_diagonal_1q() {
                self.apply_global_diagonal_1q(target, mat[0][0], mat[1][1]);
            } else {
                self.apply_global_1q(target, mat);
            }
            return Ok(());
        }
        self.apply_global_multi_qubit(pgate, ptargets)
    }
}
