//! Kraus channel sweeps, superoperator application, Pauli expectations, and GPU tiled dispatch.

use num_complex::Complex64;

use super::DensityMatrixBackend;
#[cfg(feature = "gpu")]
use super::helpers::conjugate_2x2;
use super::helpers::{block_base, conjugate_gate, diag_slot};
#[cfg(feature = "gpu")]
use super::helpers::{conjugate_4x4, launched, matrix_1q};
use super::superop::{block_superoperator, kraus_2q_superoperator};
use crate::backend::Backend;
#[cfg(feature = "parallel")]
use crate::backend::reduced_density;
#[cfg(target_arch = "x86_64")]
use crate::backend::simd;
use crate::circuit::Instruction;
use crate::error::Result;
#[cfg(feature = "gpu")]
use crate::gates::DiagEntry;
use crate::gates::Gate;
#[cfg(feature = "gpu")]
use crate::gpu::kernels::density as dk;
use crate::observable::i_pow;

impl DensityMatrixBackend {
    pub(super) fn apply_1q_kraus_impl(&mut self, qubit: usize, kraus: &[[[Complex64; 2]; 2]]) {
        let s = block_superoperator(kraus);
        self.apply_block_superoperator_infallible(qubit, &s);
    }

    /// [`DensityMatrixBackend::apply_block_superoperator`] for the entry points
    /// that carry no error channel: the host path cannot fail and a device
    /// launch failure stops the run.
    pub(super) fn apply_block_superoperator_infallible(
        &mut self,
        qubit: usize,
        s: &[[Complex64; 4]; 4],
    ) {
        let result = self.apply_block_superoperator(qubit, s);
        #[cfg(feature = "gpu")]
        launched(result);
        #[cfg(not(feature = "gpu"))]
        result.expect("host block superoperator is infallible");
    }

    /// Apply symmetric two-qubit depolarizing on `(q0, q1)`:
    /// `rho -> (1-p) rho + (p/15) sum_{P != I(x)I} P rho P`, summed over the 15
    /// non-identity two-qubit Paulis.
    ///
    /// The Pauli twirl `sum_P P B P = 4 Tr(B) I4` over all 16 two-qubit Paulis
    /// holds for any 4x4 `B`, so on each `(q0, q1)` block the map collapses to
    /// `B -> alpha B + beta Tr(B) I4` with `alpha = 1 - 16p/15` and
    /// `beta = 4p/15`. That is one real scale per amplitude against the 16
    /// complex multiply-accumulates the equivalent 16x16 superoperator pays in
    /// [`DensityMatrixBackend::apply_2q_kraus`].
    ///
    /// # Panics
    ///
    /// If `q0` and `q1` are equal or outside the register, as
    /// [`DensityMatrixBackend::apply_2q_kraus`] does.
    pub(super) fn apply_2q_depolarizing_impl(&mut self, q0: usize, q1: usize, p: f64) {
        let alpha = 1.0 - 16.0 * p / 15.0;
        let beta = 4.0 * p / 15.0;
        let (positions, flats, num_groups) = self.block_layout(q0, q1);

        #[cfg(feature = "gpu")]
        {
            let n = self.num_qubits;
            if let Some((ctx, gpu)) = self.device() {
                launched(dk::depolarizing_2q(&ctx, gpu, n, q0, q1, alpha, beta));
                return;
            }
        }

        #[cfg(feature = "parallel")]
        if 2 * self.num_qubits >= crate::platform::PARALLEL_THRESHOLD_QUBITS {
            use crate::backend::MIN_PAR_ITERS;
            use crate::backend::SendPtr;
            use rayon::prelude::*;

            let ptr = SendPtr(self.sv.state.as_mut_ptr());
            (0..num_groups)
                .into_par_iter()
                .with_min_len(MIN_PAR_ITERS)
                .for_each(move |m| {
                    let base = block_base(m, &positions);
                    // SAFETY: inserting a zero bit at each of the four block
                    // positions is a bijection from `m` onto the block bases, so
                    // the 16 offsets one iteration touches are disjoint from
                    // every other iteration's. The safe alternative needs the
                    // 16 entries as disjoint sub-slices, which they are not:
                    // they are strided across four independent bit positions.
                    unsafe {
                        let mut trace = Complex64::new(0.0, 0.0);
                        for t in 0..4 {
                            trace += ptr.load(base | flats[5 * t]);
                        }
                        let shift = trace * beta;
                        for (i, &off) in flats.iter().enumerate() {
                            let mut out = ptr.load(base | off) * alpha;
                            if i % 5 == 0 {
                                out += shift;
                            }
                            ptr.store(base | off, out);
                        }
                    }
                });
            return;
        }

        for m in 0..num_groups {
            let base = block_base(m, &positions);
            let mut trace = Complex64::new(0.0, 0.0);
            for t in 0..4 {
                trace += self.sv.state[base | flats[5 * t]];
            }
            let shift = trace * beta;
            for (i, &off) in flats.iter().enumerate() {
                let mut out = self.sv.state[base | off] * alpha;
                if i % 5 == 0 {
                    out += shift;
                }
                self.sv.state[base | off] = out;
            }
        }
    }

    /// Block traversal for a two-qubit map on `(q0, q1)`: the four buffer bit
    /// positions the block spans in ascending order, the 16 offsets from a
    /// block base indexed `4 * tr + tc`, and the number of blocks. Block index
    /// `5 * t` is the diagonal entry `tr == tc == t`.
    ///
    /// The four positions must be distinct and inside the register, or the
    /// zero-bit insertion in [`block_base`] stops being a bijection onto the
    /// block bases and the sweep reads and writes the wrong entries. Both channel
    /// entry points are public and route through here, so this is their choke
    /// point. It is not the sweep's:
    /// [`DensityMatrixBackend::apply_rzz_sandwich`] builds its table and calls
    /// the sweep directly, where equal targets yield the identity table that the
    /// two register passes it replaced also produced.
    pub(super) fn block_layout(&self, q0: usize, q1: usize) -> ([usize; 4], [usize; 16], usize) {
        let n = self.num_qubits;
        assert!(
            q0 != q1 && q0 < n && q1 < n,
            "two-qubit channel on ({q0}, {q1}) needs distinct targets inside the {n}-qubit register"
        );
        let mut positions = [q0, q1, q0 + n, q1 + n];
        positions.sort_unstable();

        let mut flats = [0usize; 16];
        for tr in 0..4 {
            for tc in 0..4 {
                flats[4 * tr + tc] = (if tr & 2 != 0 { 1usize << (q0 + n) } else { 0 })
                    | (if tr & 1 != 0 { 1usize << (q1 + n) } else { 0 })
                    | (if tc & 2 != 0 { 1usize << q0 } else { 0 })
                    | (if tc & 1 != 0 { 1usize << q1 } else { 0 });
            }
        }

        let d = self.dim();
        (positions, flats, (d * d) >> 4)
    }

    /// Apply a general two-qubit channel `rho -> sum_k K_k rho K_k^dagger` on
    /// `(q0, q1)`. Each operator is indexed `K[t][t']` with
    /// `t = 2 * bit(q0) + bit(q1)`, matching [`Gate::matrix_4x4`].
    ///
    /// The Kraus set is compiled once into a 16x16 block superoperator over the
    /// four-bit `(q0-row, q1-row, q0-col, q1-col)` block, so the buffer is swept
    /// once. Block index `4*tr + tc` orders the two-qubit row value `tr` against
    /// the column value `tc`. An all-diagonal set compiles to a diagonal
    /// superoperator and is applied as one complex multiply per amplitude in a
    /// contiguous pass instead of the dense sweep. On hosts with detected AVX2
    /// and FMA the dense sweep issues each row inner product two complex terms
    /// per FMA through `simd::PreparedKraus2q`.
    ///
    /// # Panics
    ///
    /// If `q0` and `q1` are equal or outside the register. A model built through
    /// [`NoiseModel`](crate::NoiseModel) is rejected before it reaches here.
    pub(super) fn apply_2q_kraus_impl(
        &mut self,
        q0: usize,
        q1: usize,
        kraus: &[[[Complex64; 4]; 4]],
    ) {
        self.apply_2q_superoperator(q0, q1, &kraus_2q_superoperator(kraus));
    }

    /// Sweep a compiled 16x16 block superoperator over `(q0, q1)`, indexed as
    /// [`DensityMatrixBackend::apply_2q_kraus`] compiles it.
    pub(crate) fn apply_2q_superoperator(
        &mut self,
        q0: usize,
        q1: usize,
        s: &[[Complex64; 16]; 16],
    ) {
        let (positions, flats, num_groups) = self.block_layout(q0, q1);

        // Off-diagonal entries of an all-diagonal set only ever accumulate
        // `kr * conj(0.0)`, so exact zero is the test.
        let zero = Complex64::new(0.0, 0.0);
        let diagonal = s
            .iter()
            .enumerate()
            .all(|(r, row)| row.iter().enumerate().all(|(c, &e)| r == c || e == zero));
        if diagonal {
            let diag = std::array::from_fn(|i| s[i][i]);
            let result = self.kraus_2q_diagonal_sweep(&diag, q0, q1);
            #[cfg(feature = "gpu")]
            launched(result);
            #[cfg(not(feature = "gpu"))]
            result.expect("host diagonal sweep is infallible");
            return;
        }

        #[cfg(feature = "gpu")]
        {
            let n = self.num_qubits;
            if let Some((ctx, gpu)) = self.device() {
                launched(dk::kraus_2q_dense(&ctx, gpu, n, q0, q1, s));
                return;
            }
        }

        #[cfg(target_arch = "x86_64")]
        match simd::simd_tier() {
            simd::SimdTier::Avx512 if simd::kraus_2q_wide_enabled() => {
                // SAFETY: AVX-512F detected, which implies the AVX the constructor
                // requires.
                let prepared = unsafe { simd::PreparedKraus2q::new(s) };
                self.kraus_2q_sweep_wide::<true>(&prepared, &positions, &flats, num_groups);
                return;
            }
            simd::SimdTier::Avx2Fma if simd::kraus_2q_wide_enabled() => {
                // SAFETY: AVX2 and FMA checked above; AVX2 implies the AVX the
                // constructor requires.
                let prepared = unsafe { simd::PreparedKraus2q::new(s) };
                self.kraus_2q_sweep_wide::<false>(&prepared, &positions, &flats, num_groups);
                return;
            }
            _ => {}
        }

        match positions[0] {
            0 | 1 => self.kraus_2q_sweep::<1>(s, &positions, &flats, num_groups),
            _ => self.kraus_2q_sweep::<4>(s, &positions, &flats, num_groups),
        }
    }

    /// [`DensityMatrixBackend::kraus_2q_sweep`] with the row inner products
    /// issued through [`simd::PreparedKraus2q`]. Uses contiguous 4-block or
    /// 2-block SIMD streams when `min(q0, q1) >= 2` or `== 1`, falling back to
    /// the single-block gather kernel when `min(q0, q1) == 0`. `WIDE` selects
    /// the AVX-512 path.
    #[cfg(target_arch = "x86_64")]
    pub(super) fn kraus_2q_sweep_wide<const WIDE: bool>(
        &mut self,
        prepared: &simd::PreparedKraus2q,
        positions: &[usize; 4],
        flats: &[usize; 16],
        num_groups: usize,
    ) {
        if prepared.is_real() {
            self.kraus_2q_sweep_wide_kind::<WIDE, true>(prepared, positions, flats, num_groups);
        } else {
            self.kraus_2q_sweep_wide_kind::<WIDE, false>(prepared, positions, flats, num_groups);
        }
    }

    #[cfg(target_arch = "x86_64")]
    fn kraus_2q_sweep_wide_kind<const WIDE: bool, const REAL: bool>(
        &mut self,
        prepared: &simd::PreparedKraus2q,
        positions: &[usize; 4],
        flats: &[usize; 16],
        num_groups: usize,
    ) {
        match positions[0] {
            0 => {
                self.kraus_2q_sweep_wide_w::<WIDE, 1, REAL>(prepared, positions, flats, num_groups)
            }
            1 => {
                self.kraus_2q_sweep_wide_w::<WIDE, 2, REAL>(prepared, positions, flats, num_groups)
            }
            _ => {
                self.kraus_2q_sweep_wide_w::<WIDE, 4, REAL>(prepared, positions, flats, num_groups)
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    fn kraus_2q_sweep_wide_w<const WIDE: bool, const W: usize, const REAL: bool>(
        &mut self,
        prepared: &simd::PreparedKraus2q,
        positions: &[usize; 4],
        flats: &[usize; 16],
        num_groups: usize,
    ) {
        let steps = num_groups / W;

        #[cfg(feature = "parallel")]
        if 2 * self.num_qubits >= crate::platform::PARALLEL_THRESHOLD_QUBITS {
            use crate::backend::MIN_PAR_ITERS;
            use crate::backend::SendPtr;
            use rayon::prelude::*;

            let ptr = SendPtr(self.sv.state.as_mut_ptr());
            let positions = *positions;
            let flats = *flats;
            let min_len = (MIN_PAR_ITERS / 4).div_ceil(W).max(1);
            (0..steps)
                .into_par_iter()
                .with_min_len(min_len)
                .for_each(move |step| {
                    let base = block_base(step * W, &positions);
                    // SAFETY: AVX2 and FMA detected, and AVX-512F when `WIDE`.
                    // Inserting a zero bit at each of the four block positions is
                    // a bijection from `step * W..step * W + W` onto consecutive
                    // block bases because `W <= 2^positions[0]`, so every touched
                    // slot stays under `4^n` and iterations are disjoint.
                    unsafe {
                        match W {
                            4 if WIDE => prepared.apply_block_quad_ptr_avx512::<REAL>(
                                ptr.as_f64_ptr(),
                                base,
                                &flats,
                            ),
                            4 => prepared.apply_block_quad_ptr::<REAL>(
                                ptr.as_f64_ptr(),
                                base,
                                &flats,
                            ),
                            2 => prepared.apply_block_pair_ptr::<REAL>(
                                ptr.as_f64_ptr(),
                                base,
                                &flats,
                            ),
                            _ if WIDE => prepared.apply_block_ptr_avx512::<REAL>(
                                ptr.as_f64_ptr(),
                                base,
                                &flats,
                            ),
                            _ => prepared.apply_block_ptr::<REAL>(ptr.as_f64_ptr(), base, &flats),
                        }
                    }
                });
            return;
        }

        let ptr = self.sv.state.as_mut_ptr() as *mut f64;
        for step in 0..steps {
            let base = block_base(step * W, positions);
            // SAFETY: AVX2 and FMA detected, and AVX-512F when `WIDE`. The block
            // bases are disjoint and in bounds as in the parallel arm, on one thread.
            unsafe {
                match W {
                    4 if WIDE => prepared.apply_block_quad_ptr_avx512::<REAL>(ptr, base, flats),
                    4 => prepared.apply_block_quad_ptr::<REAL>(ptr, base, flats),
                    2 => prepared.apply_block_pair_ptr::<REAL>(ptr, base, flats),
                    _ if WIDE => prepared.apply_block_ptr_avx512::<REAL>(ptr, base, flats),
                    _ => prepared.apply_block_ptr::<REAL>(ptr, base, flats),
                }
            }
        }
    }

    /// Apply a diagonal block superoperator in one contiguous pass: the
    /// amplitude at `idx` is scaled by `diag[diag_slot(idx, q0, q1, n)]`, one
    /// complex multiply against the dense sweep's 16 multiply-accumulates.
    pub(super) fn kraus_2q_diagonal_sweep(
        &mut self,
        diag: &[Complex64; 16],
        q0: usize,
        q1: usize,
    ) -> Result<()> {
        let n = self.num_qubits;

        #[cfg(feature = "gpu")]
        if let Some((ctx, gpu)) = self.device() {
            return dk::kraus_2q_diagonal(&ctx, gpu, n, q0, q1, diag);
        }

        #[cfg(feature = "parallel")]
        if 2 * n >= crate::platform::PARALLEL_THRESHOLD_QUBITS {
            use crate::backend::MIN_PAR_ELEMS;
            use rayon::prelude::*;

            let diag = *diag;
            self.sv
                .state
                .par_iter_mut()
                .enumerate()
                .with_min_len(MIN_PAR_ELEMS)
                .for_each(move |(idx, amp)| {
                    *amp *= diag[diag_slot(idx, q0, q1, n)];
                });
            return Ok(());
        }

        for (idx, amp) in self.sv.state.iter_mut().enumerate() {
            *amp *= diag[diag_slot(idx, q0, q1, n)];
        }
        Ok(())
    }

    /// [`DensityMatrixBackend::kraus_2q_diagonal_sweep`] on the host, run by
    /// run, skipping every run whose factor is exactly 1.
    ///
    /// No block position sits below `min(q0, q1)`, so the slot is constant over
    /// each aligned run of `2^min(q0, q1)` amplitudes. A skipped run is never
    /// read, which saves the whole cache lines it covers and nothing below a
    /// 64-byte run. Every other amplitude takes the full sweep's multiply, so
    /// the buffer ends equal to the full sweep's.
    pub(super) fn kraus_2q_diagonal_runs(&mut self, diag: &[Complex64; 16], q0: usize, q1: usize) {
        let n = self.num_qubits;
        let shift = q0.min(q1);
        let one = Complex64::new(1.0, 0.0);
        let active = (0..16)
            .filter(|&slot| diag[slot] != one)
            .fold(0u16, |mask, slot| mask | (1 << slot));

        #[cfg(feature = "parallel")]
        if 2 * n >= crate::platform::PARALLEL_THRESHOLD_QUBITS {
            use crate::backend::MIN_PAR_ELEMS;
            use rayon::prelude::*;

            let diag = *diag;
            self.sv
                .state
                .par_chunks_exact_mut(1 << shift)
                .enumerate()
                .with_min_len((MIN_PAR_ELEMS >> shift).max(1))
                .for_each(move |(run, amps)| {
                    let slot = diag_slot(run << shift, q0, q1, n);
                    if active & (1 << slot) != 0 {
                        let factor = diag[slot];
                        for amp in amps {
                            *amp *= factor;
                        }
                    }
                });
            return;
        }

        for (run, amps) in self.sv.state.chunks_exact_mut(1 << shift).enumerate() {
            let slot = diag_slot(run << shift, q0, q1, n);
            if active & (1 << slot) != 0 {
                let factor = diag[slot];
                for amp in amps {
                    *amp *= factor;
                }
            }
        }
    }

    /// Sweep the buffer applying the compiled 16x16 block superoperator `s`,
    /// `W` blocks per iteration.
    ///
    /// `W` must divide `2^positions[0]`. Blocks whose compacted indices form an
    /// aligned run of that length have consecutive bases, because
    /// [`insert_zero_bit`] preserves every bit below its position and no `flats`
    /// entry has a bit below `positions[0]`. Each of the 16 slots is then a
    /// contiguous run of `W` amplitudes, which amortizes the base and offset
    /// arithmetic over `W` blocks and gives the accumulator chains room to
    /// overlap. The arithmetic itself stays scalar: the crate builds at the
    /// x86-64 baseline and every wide kernel here takes its width from
    /// `#[target_feature]` dispatch in [`crate::backend::simd`], which this does
    /// not use.
    ///
    /// Only `W = 1` and `W = 4` are instantiated. `W = 1` is forced when
    /// `min(q0, q1) == 0`, where one block bit is bit 0 and no run exists, and
    /// it also serves `min(q0, q1) == 1`: a two-block step measured +0.2% and
    /// +1.9% against one, so it earned no arm of its own. Hosts with detected
    /// AVX2 and FMA route past this sweep to
    /// [`DensityMatrixBackend::kraus_2q_sweep_wide`] unless
    /// `PRISM_NO_AVX2_KRAUS` is set.
    pub(super) fn kraus_2q_sweep<const W: usize>(
        &mut self,
        s: &[[Complex64; 16]; 16],
        positions: &[usize; 4],
        flats: &[usize; 16],
        num_groups: usize,
    ) {
        let zero = Complex64::new(0.0, 0.0);
        let steps = num_groups / W;

        #[cfg(feature = "parallel")]
        if 2 * self.num_qubits >= crate::platform::PARALLEL_THRESHOLD_QUBITS {
            use crate::backend::MIN_PAR_ITERS;
            use crate::backend::SendPtr;
            use rayon::prelude::*;

            let ptr = SendPtr(self.sv.state.as_mut_ptr());
            let s = *s;
            let positions = *positions;
            let flats = *flats;
            (0..steps)
                .into_par_iter()
                .with_min_len(MIN_PAR_ITERS.div_ceil(W))
                .for_each(move |step| {
                    let base = block_base(step * W, &positions);
                    let mut v = [[zero; W]; 16];
                    // SAFETY: inserting a zero bit at each of the four block
                    // positions is a bijection from the compacted index onto the
                    // block bases, so the `16 * W` offsets one iteration touches
                    // are disjoint from every other iteration's. The safe
                    // alternative needs them as disjoint sub-slices, which they
                    // are not: the 16 slots are strided across four independent
                    // bit positions.
                    unsafe {
                        for (slot, &off) in v.iter_mut().zip(flats.iter()) {
                            for (j, lane) in slot.iter_mut().enumerate() {
                                *lane = ptr.load((base | off) + j);
                            }
                        }
                        for (row, &off) in s.iter().zip(flats.iter()) {
                            let mut acc = [zero; W];
                            for (&coeff, slot) in row.iter().zip(v.iter()) {
                                for (a, &lane) in acc.iter_mut().zip(slot.iter()) {
                                    *a += coeff * lane;
                                }
                            }
                            for (j, &a) in acc.iter().enumerate() {
                                ptr.store((base | off) + j, a);
                            }
                        }
                    }
                });
            return;
        }

        for step in 0..steps {
            let base = block_base(step * W, positions);
            let mut v = [[zero; W]; 16];
            for (k, &off) in flats.iter().enumerate() {
                v[k].copy_from_slice(&self.sv.state[(base | off)..(base | off) + W]);
            }
            for (row, &off) in s.iter().zip(flats.iter()) {
                let mut acc = [zero; W];
                for (&coeff, slot) in row.iter().zip(v.iter()) {
                    for (a, &lane) in acc.iter_mut().zip(slot.iter()) {
                        *a += coeff * lane;
                    }
                }
                self.sv.state[(base | off)..(base | off) + W].copy_from_slice(&acc);
            }
        }
    }

    /// Exact `Tr(rho P)` for every joint Pauli reduced to `(xmask, zmask, num_y)`,
    /// where `P|j> = i^{num_y} * (-1)^{popcount(j & zmask)} * |j ^ xmask>`. The
    /// trace collapses to a diagonal-offset sum:
    /// `Tr(rho P) = i^{num_y} sum_j (-1)^{popcount(j & zmask)} rho[j][j ^ xmask]`.
    ///
    /// Each row of the `4^n` buffer is visited once and contributes one entry per
    /// observable, so the strided sweep is paid once instead of once per observable.
    /// From `2^16` row-observable pairs under `parallel`, the rows fold across Rayon
    /// jobs into per-job sums, so the result moves by ulps with the split.
    pub(super) fn expectations_pauli_impl(&self, masks: &[(usize, usize, u32)]) -> Vec<f64> {
        let d = self.dim();
        #[cfg(feature = "gpu")]
        if let Some(gpu) = self.sv.gpu_state() {
            let pairs: Vec<(u64, u64)> = masks
                .iter()
                .map(|&(x, z, _)| (x as u64, z as u64))
                .collect();
            let sums = launched(dk::pauli_sums(gpu.context(), gpu, self.num_qubits, &pairs));
            return sums
                .iter()
                .zip(masks)
                .map(|(value, &(_, _, num_y))| (value * i_pow(num_y)).re)
                .collect();
        }
        let state = self.sv.state.as_slice();
        let fresh = || vec![Complex64::new(0.0, 0.0); masks.len()];
        let accumulate = |mut acc: Vec<Complex64>, j: usize| {
            let row = &state[j * d..(j + 1) * d];
            for (slot, &(xmask, zmask, _)) in acc.iter_mut().zip(masks) {
                let sign = if (j & zmask).count_ones() & 1 == 1 {
                    -1.0
                } else {
                    1.0
                };
                *slot += row[j ^ xmask] * sign;
            }
            acc
        };
        #[cfg(feature = "parallel")]
        let acc = if d * masks.len() >= crate::backend::MIN_PAR_REDUCE_ELEMS {
            use rayon::prelude::*;
            let add = |mut a: Vec<Complex64>, b: Vec<Complex64>| {
                for (x, y) in a.iter_mut().zip(&b) {
                    *x += y;
                }
                a
            };
            (0..d)
                .into_par_iter()
                .with_min_len(reduced_density::fold_min_len(d, masks.len()))
                .fold(fresh, accumulate)
                .reduce(fresh, add)
        } else {
            (0..d).fold(fresh(), accumulate)
        };
        #[cfg(not(feature = "parallel"))]
        let acc = (0..d).fold(fresh(), accumulate);
        acc.iter()
            .zip(masks)
            .map(|(value, &(_, _, num_y))| (value * i_pow(num_y)).re)
            .collect()
    }

    /// Execute a lowered `2n`-qubit instruction span (1q block superoperators
    /// and ket/bra unitary pairs) through the tiled GPU or CPU subcube scheduler.
    pub(crate) fn apply_tiled_2n(&mut self, ops: &[Instruction]) -> Result<()> {
        if ops.is_empty() {
            return Ok(());
        }
        #[cfg(feature = "gpu")]
        if self.sv.is_gpu_resident() && crate::gpu::tiles::enabled(2 * self.num_qubits) {
            return self.sv.apply_tiled_gpu(ops);
        }
        if !self.sv.is_gpu_resident()
            && crate::backend::statevector::schedule::enabled(2 * self.num_qubits)
        {
            return self.sv.apply_scheduled(ops);
        }
        for inst in ops {
            self.sv.apply(inst)?;
        }
        Ok(())
    }

    /// Whether a two-qubit gate lowers cleanly into a `2n`-qubit tiled span
    /// (both ket and bra ops handled by the GPU and CPU tile schedulers).
    pub(crate) fn can_tile_2q_unitary(&self, gate: &Gate, targets: &[usize]) -> bool {
        let n = self.num_qubits;
        if targets.len() != 2 || targets[0] == targets[1] || targets[0] >= n || targets[1] >= n {
            return false;
        }
        match gate {
            Gate::Cx | Gate::Cz | Gate::Swap | Gate::Rzz(_) | Gate::Fused2q(_) => true,
            Gate::Cu(mat) => {
                gate.controlled_phase().is_some() || crate::gates::is_diagonal_2x2(mat)
            }
            Gate::PauliRot(_) => targets.iter().all(|&q| q + n < 64),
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
            | Gate::Mcu(_)
            | Gate::Fused(_)
            | Gate::BatchPhase(_)
            | Gate::BatchRzz(_)
            | Gate::DiagonalBatch(_)
            | Gate::MultiFused(_)
            | Gate::Multi2q(_)
            | Gate::QftBlock { .. }
            | Gate::MultiPauliRot(_)
            | Gate::Unitary(_) => false,
        }
    }

    /// Append the bra (`conj(gate)` on `targets`) and ket (`gate` on `targets + n`)
    /// instructions of a tileable two-qubit gate to `out`.
    pub(crate) fn push_tiled_2q_unitary(
        &self,
        gate: &Gate,
        targets: &[usize],
        out: &mut Vec<Instruction>,
    ) {
        let n = self.num_qubits;
        let bra_gate = conjugate_gate(gate).expect("tileable 2q gate has native conjugate");
        out.push(Instruction::Gate {
            gate: bra_gate,
            targets: targets.iter().copied().collect(),
        });
        out.push(Instruction::Gate {
            gate: gate.clone(),
            targets: targets.iter().map(|&t| t + n).collect(),
        });
    }

    #[cfg(feature = "gpu")]
    pub(super) fn apply_instructions_gpu_tiled(
        &mut self,
        instructions: &[Instruction],
    ) -> Result<()> {
        let n = self.num_qubits;
        let doubled_n = 2 * n;
        let mut bra = Vec::new();
        let mut ket = Vec::new();
        let mut span_start = 0usize;

        let flush_span = |this: &mut Self,
                          bra: &mut Vec<Instruction>,
                          ket: &mut Vec<Instruction>,
                          span: &[Instruction]|
         -> Result<()> {
            if span.is_empty() {
                bra.clear();
                ket.clear();
                return Ok(());
            }
            if bra.len() < 3
                || !crate::gpu::tiles::enabled_for_stream(doubled_n, bra)
                    && !crate::gpu::tiles::enabled_for_stream(doubled_n, ket)
            {
                bra.clear();
                ket.clear();
                for inst in span {
                    this.apply(inst)?;
                }
                return Ok(());
            }
            bra.append(ket);
            let res = this.sv.apply_tiled_gpu(bra);
            bra.clear();
            res
        };

        for (i, inst) in instructions.iter().enumerate() {
            match inst {
                Instruction::Barrier { .. } => {}
                Instruction::Gate { gate, targets }
                    if push_dm_unitary_pair(gate, targets, n, &mut bra, &mut ket) => {}
                _ => {
                    flush_span(self, &mut bra, &mut ket, &instructions[span_start..i])?;
                    self.apply(inst)?;
                    span_start = i + 1;
                }
            }
        }
        flush_span(self, &mut bra, &mut ket, &instructions[span_start..])
    }
}

#[cfg(feature = "gpu")]
fn push_dm_unitary_pair(
    gate: &Gate,
    targets: &[usize],
    n: usize,
    bra: &mut Vec<Instruction>,
    ket: &mut Vec<Instruction>,
) -> bool {
    const ZERO: Complex64 = Complex64::new(0.0, 0.0);
    const ONE: Complex64 = Complex64::new(1.0, 0.0);

    if matches!(gate, Gate::Id) {
        return true;
    }
    if let Some(mat) = matrix_1q(gate) {
        let q = targets[0];
        bra.push(Instruction::Gate {
            gate: Gate::Fused(Box::new(conjugate_2x2(&mat))),
            targets: smallvec::smallvec![q],
        });
        ket.push(Instruction::Gate {
            gate: Gate::Fused(Box::new(mat)),
            targets: smallvec::smallvec![q + n],
        });
        return true;
    }
    match gate {
        Gate::MultiFused(data) => {
            for &(q, mat) in &data.gates {
                bra.push(Instruction::Gate {
                    gate: Gate::Fused(Box::new(conjugate_2x2(&mat))),
                    targets: smallvec::smallvec![q],
                });
                ket.push(Instruction::Gate {
                    gate: Gate::Fused(Box::new(mat)),
                    targets: smallvec::smallvec![q + n],
                });
            }
            true
        }
        Gate::Multi2q(data) => {
            for &(q0, q1, ref mat) in data.gates.iter() {
                bra.push(Instruction::Gate {
                    gate: Gate::Fused2q(Box::new(conjugate_4x4(mat))),
                    targets: smallvec::smallvec![q0, q1],
                });
                ket.push(Instruction::Gate {
                    gate: Gate::Fused2q(Box::new(*mat)),
                    targets: smallvec::smallvec![q0 + n, q1 + n],
                });
            }
            true
        }
        Gate::Cx | Gate::Cz | Gate::Swap | Gate::Rzz(_) | Gate::Fused2q(_) => {
            let conj = conjugate_gate(gate).expect("handled 2q gate has conjugate");
            bra.push(Instruction::Gate {
                gate: conj,
                targets: targets.iter().copied().collect(),
            });
            ket.push(Instruction::Gate {
                gate: gate.clone(),
                targets: targets.iter().map(|&t| t + n).collect(),
            });
            true
        }
        Gate::Cu(mat)
            if gate.controlled_phase().is_some() || crate::gates::is_diagonal_2x2(mat) =>
        {
            bra.push(Instruction::Gate {
                gate: Gate::Cu(Box::new(conjugate_2x2(mat))),
                targets: targets.iter().copied().collect(),
            });
            ket.push(Instruction::Gate {
                gate: gate.clone(),
                targets: targets.iter().map(|&t| t + n).collect(),
            });
            true
        }
        Gate::BatchRzz(data) => {
            for &(a, b, theta) in &data.edges {
                bra.push(Instruction::Gate {
                    gate: Gate::Rzz(-theta),
                    targets: smallvec::smallvec![a, b],
                });
                ket.push(Instruction::Gate {
                    gate: Gate::Rzz(theta),
                    targets: smallvec::smallvec![a + n, b + n],
                });
            }
            true
        }
        Gate::BatchPhase(data) => {
            let ctrl = targets[0];
            for &(target, phase) in &data.phases {
                bra.push(Instruction::Gate {
                    gate: Gate::Cu(Box::new([[ONE, ZERO], [ZERO, phase.conj()]])),
                    targets: smallvec::smallvec![ctrl, target],
                });
                ket.push(Instruction::Gate {
                    gate: Gate::Cu(Box::new([[ONE, ZERO], [ZERO, phase]])),
                    targets: smallvec::smallvec![ctrl + n, target + n],
                });
            }
            true
        }
        Gate::DiagonalBatch(data) => {
            for entry in &data.entries {
                match *entry {
                    DiagEntry::Phase1q { qubit, d0, d1 } => {
                        bra.push(Instruction::Gate {
                            gate: Gate::Fused(Box::new([[d0.conj(), ZERO], [ZERO, d1.conj()]])),
                            targets: smallvec::smallvec![qubit],
                        });
                        ket.push(Instruction::Gate {
                            gate: Gate::Fused(Box::new([[d0, ZERO], [ZERO, d1]])),
                            targets: smallvec::smallvec![qubit + n],
                        });
                    }
                    DiagEntry::Phase2q { q0, q1, phase } => {
                        bra.push(Instruction::Gate {
                            gate: Gate::Cu(Box::new([[ONE, ZERO], [ZERO, phase.conj()]])),
                            targets: smallvec::smallvec![q0, q1],
                        });
                        ket.push(Instruction::Gate {
                            gate: Gate::Cu(Box::new([[ONE, ZERO], [ZERO, phase]])),
                            targets: smallvec::smallvec![q0 + n, q1 + n],
                        });
                    }
                    DiagEntry::Parity2q { q0, q1, same, diff } => {
                        let mut bmat = [[ZERO; 4]; 4];
                        bmat[0][0] = same.conj();
                        bmat[1][1] = diff.conj();
                        bmat[2][2] = diff.conj();
                        bmat[3][3] = same.conj();
                        let mut kmat = [[ZERO; 4]; 4];
                        kmat[0][0] = same;
                        kmat[1][1] = diff;
                        kmat[2][2] = diff;
                        kmat[3][3] = same;
                        bra.push(Instruction::Gate {
                            gate: Gate::Fused2q(Box::new(bmat)),
                            targets: smallvec::smallvec![q0, q1],
                        });
                        ket.push(Instruction::Gate {
                            gate: Gate::Fused2q(Box::new(kmat)),
                            targets: smallvec::smallvec![q0 + n, q1 + n],
                        });
                    }
                }
            }
            true
        }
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
        | Gate::Cu(_)
        | Gate::Mcu(_)
        | Gate::QftBlock { .. }
        | Gate::PauliRot(_)
        | Gate::MultiPauliRot(_)
        | Gate::Unitary(_) => false,
    }
}
