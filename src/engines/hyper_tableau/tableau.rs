//! 64-shot qubit-major stabilizer tableau state and gate operations.

use rand::RngExt;
use rand_chacha::ChaCha8Rng;

use crate::gates::Gate;

#[cfg(target_arch = "x86_64")]
use super::avx2;

#[inline]
pub(in crate::engines) fn two_slices_mut(
    buf: &mut [u64],
    s: usize,
    a: usize,
    b: usize,
) -> (&mut [u64], &mut [u64]) {
    assert_ne!(a, b);
    if a < b {
        let (left, right) = buf.split_at_mut(b * s);
        (&mut left[a * s..(a + 1) * s], &mut right[..s])
    } else {
        let (left, right) = buf.split_at_mut(a * s);
        (&mut right[..s], &mut left[b * s..(b + 1) * s])
    }
}

/// 64-shot qubit-major stabilizer tableau with reusable measurement scratch buffers.
pub(super) struct HyperTableau64 {
    n: usize,
    row_stride: usize,
    x: Vec<u64>,
    z: Vec<u64>,
    phase: Vec<u64>,
    scratch_x: Vec<u64>,
    scratch_z: Vec<u64>,
    row_mask: Vec<u64>,
    acc_lo: Vec<u64>,
    acc_hi: Vec<u64>,
    pivots: Vec<(usize, u64)>,
    #[cfg(target_arch = "x86_64")]
    pub(super) use_avx2: bool,
}

impl HyperTableau64 {
    pub(super) fn empty() -> Self {
        Self {
            n: 0,
            row_stride: 0,
            x: Vec::new(),
            z: Vec::new(),
            phase: Vec::new(),
            scratch_x: Vec::new(),
            scratch_z: Vec::new(),
            row_mask: Vec::new(),
            acc_lo: Vec::new(),
            acc_hi: Vec::new(),
            pivots: Vec::new(),
            #[cfg(target_arch = "x86_64")]
            use_avx2: is_x86_feature_detected!("avx2"),
        }
    }

    pub(super) fn resize_and_reset(&mut self, n: usize) {
        let stride = (2 * n).next_multiple_of(4);
        self.n = n;
        self.row_stride = stride;
        let xz_len = n * stride;
        self.x.resize(xz_len, 0);
        self.z.resize(xz_len, 0);
        self.phase.resize(stride, 0);
        self.scratch_x.resize(n, 0);
        self.scratch_z.resize(n, 0);
        self.row_mask.resize(stride, 0);
        self.acc_lo.resize(stride, 0);
        self.acc_hi.resize(stride, 0);
        self.x.fill(0);
        self.z.fill(0);
        self.phase.fill(0);
        for q in 0..n {
            self.x[q * stride + q] = u64::MAX;
            self.z[q * stride + n + q] = u64::MAX;
        }
    }

    #[inline(always)]
    pub(super) fn apply_gate(&mut self, gate: &Gate, targets: &[usize], mask: u64) {
        if mask == 0 {
            return;
        }
        match gate {
            Gate::Id => {}
            Gate::X => self.apply_x(targets[0], mask),
            Gate::Y => self.apply_y(targets[0], mask),
            Gate::Z => self.apply_z(targets[0], mask),
            Gate::H => self.apply_h(targets[0], mask),
            Gate::S => self.apply_s(targets[0], mask),
            Gate::Sdg => self.apply_sdg(targets[0], mask),
            Gate::SX => self.apply_sx(targets[0], mask),
            Gate::SXdg => self.apply_sxdg(targets[0], mask),
            Gate::Cx => self.apply_cx(targets[0], targets[1], mask),
            Gate::Cz => self.apply_cz(targets[0], targets[1], mask),
            Gate::Swap => self.apply_swap(targets[0], targets[1], mask),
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
            | Gate::Unitary(_) => unreachable!("non-Clifford gate filtered out by eligibility"),
        }
    }

    #[inline(always)]
    pub(super) fn apply_x(&mut self, q: usize, mask: u64) {
        let s = self.row_stride;
        let z = &self.z[q * s..(q + 1) * s];
        let phase = &mut self.phase[..s];
        #[cfg(target_arch = "x86_64")]
        if self.use_avx2 {
            // SAFETY: AVX2 detected.
            unsafe { avx2::apply_x(z, phase, mask) };
            return;
        }
        for r in 0..2 * self.n {
            phase[r] ^= z[r] & mask;
        }
    }

    #[inline(always)]
    fn apply_z(&mut self, q: usize, mask: u64) {
        let s = self.row_stride;
        let x = &self.x[q * s..(q + 1) * s];
        let phase = &mut self.phase[..s];
        #[cfg(target_arch = "x86_64")]
        if self.use_avx2 {
            // SAFETY: AVX2 detected.
            unsafe { avx2::apply_z(x, phase, mask) };
            return;
        }
        for r in 0..2 * self.n {
            phase[r] ^= x[r] & mask;
        }
    }

    #[inline(always)]
    fn apply_y(&mut self, q: usize, mask: u64) {
        let s = self.row_stride;
        let x = &self.x[q * s..(q + 1) * s];
        let z = &self.z[q * s..(q + 1) * s];
        let phase = &mut self.phase[..s];
        #[cfg(target_arch = "x86_64")]
        if self.use_avx2 {
            // SAFETY: AVX2 detected.
            unsafe { avx2::apply_y(x, z, phase, mask) };
            return;
        }
        for r in 0..2 * self.n {
            phase[r] ^= (x[r] ^ z[r]) & mask;
        }
    }

    #[inline(always)]
    fn apply_h(&mut self, q: usize, mask: u64) {
        let s = self.row_stride;
        let x = &mut self.x[q * s..(q + 1) * s];
        let z = &mut self.z[q * s..(q + 1) * s];
        let phase = &mut self.phase[..s];
        #[cfg(target_arch = "x86_64")]
        if self.use_avx2 {
            // SAFETY: AVX2 detected.
            unsafe { avx2::apply_h(x, z, phase, mask) };
            return;
        }
        for r in 0..2 * self.n {
            let xr = x[r];
            let zr = z[r];
            phase[r] ^= (xr & zr) & mask;
            let diff = (xr ^ zr) & mask;
            x[r] = xr ^ diff;
            z[r] = zr ^ diff;
        }
    }

    #[inline(always)]
    fn apply_s(&mut self, q: usize, mask: u64) {
        let s = self.row_stride;
        let x = &self.x[q * s..(q + 1) * s];
        let z = &mut self.z[q * s..(q + 1) * s];
        let phase = &mut self.phase[..s];
        #[cfg(target_arch = "x86_64")]
        if self.use_avx2 {
            // SAFETY: AVX2 detected.
            unsafe { avx2::apply_s(x, z, phase, mask) };
            return;
        }
        for r in 0..2 * self.n {
            let xm = x[r] & mask;
            phase[r] ^= xm & z[r];
            z[r] ^= xm;
        }
    }

    #[inline(always)]
    fn apply_sdg(&mut self, q: usize, mask: u64) {
        let s = self.row_stride;
        let x = &self.x[q * s..(q + 1) * s];
        let z = &mut self.z[q * s..(q + 1) * s];
        let phase = &mut self.phase[..s];
        #[cfg(target_arch = "x86_64")]
        if self.use_avx2 {
            // SAFETY: AVX2 detected.
            unsafe { avx2::apply_sdg(x, z, phase, mask) };
            return;
        }
        for r in 0..2 * self.n {
            let xm = x[r] & mask;
            phase[r] ^= xm & !z[r];
            z[r] ^= xm;
        }
    }

    #[inline(always)]
    fn apply_sx(&mut self, q: usize, mask: u64) {
        let s = self.row_stride;
        let x = &mut self.x[q * s..(q + 1) * s];
        let z = &self.z[q * s..(q + 1) * s];
        let phase = &mut self.phase[..s];
        #[cfg(target_arch = "x86_64")]
        if self.use_avx2 {
            // SAFETY: AVX2 detected.
            unsafe { avx2::apply_sx(x, z, phase, mask) };
            return;
        }
        for r in 0..2 * self.n {
            let zm = z[r] & mask;
            phase[r] ^= !x[r] & zm;
            x[r] ^= zm;
        }
    }

    #[inline(always)]
    fn apply_sxdg(&mut self, q: usize, mask: u64) {
        let s = self.row_stride;
        let x = &mut self.x[q * s..(q + 1) * s];
        let z = &self.z[q * s..(q + 1) * s];
        let phase = &mut self.phase[..s];
        #[cfg(target_arch = "x86_64")]
        if self.use_avx2 {
            // SAFETY: AVX2 detected.
            unsafe { avx2::apply_sxdg(x, z, phase, mask) };
            return;
        }
        for r in 0..2 * self.n {
            let zm = z[r] & mask;
            phase[r] ^= x[r] & zm;
            x[r] ^= zm;
        }
    }

    #[inline(always)]
    fn apply_cx(&mut self, ctrl: usize, tgt: usize, mask: u64) {
        let s = self.row_stride;
        let (xc, xt) = two_slices_mut(&mut self.x, s, ctrl, tgt);
        let (zc, zt) = two_slices_mut(&mut self.z, s, ctrl, tgt);
        let phase = &mut self.phase[..s];
        #[cfg(target_arch = "x86_64")]
        if self.use_avx2 {
            // SAFETY: AVX2 detected.
            unsafe { avx2::apply_cx(xc, xt, zc, zt, phase, mask) };
            return;
        }
        for r in 0..2 * self.n {
            let xcm = xc[r] & mask;
            let ztm = zt[r] & mask;
            phase[r] ^= xcm & zt[r] & !(xt[r] ^ zc[r]);
            xt[r] ^= xcm;
            zc[r] ^= ztm;
        }
    }

    #[inline(always)]
    fn apply_cz(&mut self, a: usize, b: usize, mask: u64) {
        let s = self.row_stride;
        let (xa, xb) = two_slices_mut(&mut self.x, s, a, b);
        let (za, zb) = two_slices_mut(&mut self.z, s, a, b);
        let phase = &mut self.phase[..s];
        #[cfg(target_arch = "x86_64")]
        if self.use_avx2 {
            // SAFETY: AVX2 detected.
            unsafe { avx2::apply_cz(xa, xb, za, zb, phase, mask) };
            return;
        }
        for r in 0..2 * self.n {
            let xam = xa[r] & mask;
            let xbm = xb[r] & mask;
            phase[r] ^= xam & xb[r] & (za[r] ^ zb[r]);
            za[r] ^= xbm;
            zb[r] ^= xam;
        }
    }

    #[inline(always)]
    fn apply_swap(&mut self, a: usize, b: usize, mask: u64) {
        let s = self.row_stride;
        let (xa, xb) = two_slices_mut(&mut self.x, s, a, b);
        let (za, zb) = two_slices_mut(&mut self.z, s, a, b);
        #[cfg(target_arch = "x86_64")]
        if self.use_avx2 {
            // SAFETY: AVX2 detected.
            unsafe { avx2::apply_swap(xa, xb, za, zb, mask) };
            return;
        }
        for r in 0..2 * self.n {
            let dx = (xa[r] ^ xb[r]) & mask;
            let dz = (za[r] ^ zb[r]) & mask;
            xa[r] ^= dx;
            xb[r] ^= dx;
            za[r] ^= dz;
            zb[r] ^= dz;
        }
    }

    pub(super) fn pred_measure(
        &mut self,
        q: usize,
        active_mask: u64,
        rngs: &mut [ChaCha8Rng],
    ) -> u64 {
        if active_mask == 0 {
            return 0;
        }
        let n = self.n;
        let stride = self.row_stride;
        let qx_base = q * stride;

        self.pivots.clear();
        let mut unassigned = active_mask;
        let mut any_random = 0u64;
        for p in n..2 * n {
            let hit = self.x[qx_base + p] & unassigned;
            if hit != 0 {
                self.pivots.push((p, hit));
                unassigned &= !hit;
                any_random |= hit;
                if unassigned == 0 {
                    break;
                }
            }
        }
        let det_mask = active_mask & !any_random;
        let mut outcomes = 0u64;

        if any_random != 0 {
            let mut scratch_phase = 0u64;
            if self.pivots.len() == 1 {
                let (p, pm) = self.pivots[0];
                scratch_phase = self.phase[p] & pm;
                for k in 0..n {
                    self.scratch_x[k] = self.x[k * stride + p] & pm;
                    self.scratch_z[k] = self.z[k * stride + p] & pm;
                }
            } else {
                self.scratch_x[..n].fill(0);
                self.scratch_z[..n].fill(0);
                for &(p, pm) in &self.pivots {
                    scratch_phase |= self.phase[p] & pm;
                    for k in 0..n {
                        self.scratch_x[k] |= self.x[k * stride + p] & pm;
                        self.scratch_z[k] |= self.z[k * stride + p] & pm;
                    }
                }
            }

            let mut any_row_mask = 0u64;
            for r in 0..2 * n {
                let rm = self.x[qx_base + r] & any_random;
                self.row_mask[r] = rm;
                any_row_mask |= rm;
            }
            for r in 2 * n..stride {
                self.row_mask[r] = 0;
            }
            for &(p, pm) in &self.pivots {
                self.row_mask[p] &= !pm;
            }

            if any_row_mask != 0 {
                self.acc_lo[..stride].fill(0);
                self.acc_hi[..stride].fill(0);
                for k in 0..n {
                    let sx = self.scratch_x[k];
                    let sz = self.scratch_z[k];
                    if (sx | sz) == 0 {
                        continue;
                    }
                    let dx = &mut self.x[k * stride..(k + 1) * stride];
                    let dz = &mut self.z[k * stride..(k + 1) * stride];
                    #[cfg(target_arch = "x86_64")]
                    if self.use_avx2 {
                        // SAFETY: AVX2 detected.
                        unsafe {
                            avx2::rowmul_qubit_sweep(
                                sx,
                                sz,
                                &self.row_mask[..stride],
                                dx,
                                dz,
                                &mut self.acc_lo[..stride],
                                &mut self.acc_hi[..stride],
                            );
                        }
                        continue;
                    }
                    for r in 0..2 * n {
                        let rm = self.row_mask[r];
                        if rm == 0 {
                            continue;
                        }
                        let x1 = sx & rm;
                        let z1 = sz & rm;
                        let x2 = dx[r];
                        let z2 = dz[r];
                        let x3 = x1 ^ x2;
                        let z3 = z1 ^ z2;
                        dx[r] = x3;
                        dz[r] = z3;
                        let y1 = x1 & z1;
                        let y2 = x2 & z2;
                        let y3 = x3 & z3;
                        let lo_q = y1 ^ y2 ^ y3;
                        let hi_q = ((y1 & y2) | (!(y1 | y2) & y3)) ^ (z1 & x2);
                        let carry = self.acc_lo[r] & lo_q;
                        self.acc_lo[r] ^= lo_q;
                        self.acc_hi[r] ^= hi_q ^ carry;
                    }
                }
                for r in 0..2 * n {
                    let rm = self.row_mask[r];
                    self.phase[r] ^= (scratch_phase & rm) ^ self.acc_hi[r];
                }
            }

            let mut rand_outcomes = 0u64;
            let mut rem = any_random;
            while rem != 0 {
                let lane = rem.trailing_zeros() as usize;
                if rngs[lane].random::<bool>() {
                    rand_outcomes |= 1u64 << lane;
                }
                rem &= rem - 1;
            }

            for &(p, pm) in &self.pivots {
                let dest = p - n;
                let keep = !pm;
                for k in 0..n {
                    let base = k * stride;
                    self.x[base + dest] = (self.x[base + dest] & keep) | (self.scratch_x[k] & pm);
                    self.z[base + dest] = (self.z[base + dest] & keep) | (self.scratch_z[k] & pm);
                    self.x[base + p] &= keep;
                    self.z[base + p] &= keep;
                }
                self.phase[dest] = (self.phase[dest] & keep) | (scratch_phase & pm);
                self.z[qx_base + p] |= pm;
                self.phase[p] = (self.phase[p] & keep) | (rand_outcomes & pm);
            }
            outcomes |= rand_outcomes;
        }

        if det_mask != 0 {
            self.scratch_x[..n].fill(0);
            self.scratch_z[..n].fill(0);
            let mut acc_phase = 0u64;
            for i in 0..n {
                let rm = self.x[qx_base + i] & det_mask;
                if rm == 0 {
                    continue;
                }
                let r = i + n;
                let mut acc_lo = 0u64;
                let mut acc_hi = 0u64;
                for k in 0..n {
                    let x1 = self.x[k * stride + r] & rm;
                    let z1 = self.z[k * stride + r] & rm;
                    let x2 = self.scratch_x[k];
                    let z2 = self.scratch_z[k];
                    let x3 = x1 ^ x2;
                    let z3 = z1 ^ z2;
                    self.scratch_x[k] = x3;
                    self.scratch_z[k] = z3;
                    let y1 = x1 & z1;
                    let y2 = x2 & z2;
                    let y3 = x3 & z3;
                    let lo_q = y1 ^ y2 ^ y3;
                    let hi_q = ((y1 & y2) | (!(y1 | y2) & y3)) ^ (z1 & x2);
                    let carry = acc_lo & lo_q;
                    acc_lo ^= lo_q;
                    acc_hi ^= hi_q ^ carry;
                }
                acc_phase ^= (self.phase[r] & rm) ^ acc_hi;
            }
            outcomes |= acc_phase & det_mask;
        }

        outcomes
    }
}
