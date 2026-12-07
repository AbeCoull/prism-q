//! Exact cyclic, dihedral, and 2D torus orbit-space quotient simulator.

use std::collections::HashMap;

use num_complex::Complex64;
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::symmetry::LayerOp;
use crate::error::{PrismError, ResourceKind, ResourceLimit, Result};
use crate::limits::LimitSource;

#[cfg(feature = "parallel")]
const PAR_MIN_LEN: usize = 4096;

/// Compute Bessel functions `J_0(z) ..= J_max_k(z)` via Miller's backward recurrence.
fn bessel_j_table(z: f64, max_k: usize) -> Vec<f64> {
    if z.abs() < 1e-15 {
        let mut out = vec![0.0; max_k + 1];
        out[0] = 1.0;
        return out;
    }
    let sign = if z < 0.0 { -1.0 } else { 1.0 };
    let az = z.abs();
    let m_top = max_k + 48 + (az as usize);
    let mut j = vec![0.0f64; m_top + 2];
    j[m_top] = 1e-30;
    for k in (1..=m_top).rev() {
        j[k - 1] = (2.0 * k as f64 / az) * j[k] - j[k + 1];
        if j[k - 1].abs() > 1e100 {
            for val in &mut j[k - 1..=m_top] {
                *val *= 1e-100;
            }
        }
    }
    let mut norm = j[0];
    for k in (2..=m_top).step_by(2) {
        norm += 2.0 * j[k];
    }
    let mut out = Vec::with_capacity(max_k + 1);
    let mut s = 1.0;
    for val in j.iter().take(max_k + 1) {
        out.push(s * *val / norm);
        s *= sign;
    }
    out
}

#[derive(Clone, Copy, Debug)]
pub(super) enum GroupAction {
    Ring { n: usize, z2_flip: bool },
    Torus { lx: usize, ly: usize, z2_flip: bool },
}

impl GroupAction {
    #[inline]
    pub(super) fn num_qubits(self) -> usize {
        match self {
            GroupAction::Ring { n, .. } => n,
            GroupAction::Torus { lx, ly, .. } => lx * ly,
        }
    }

    #[inline]
    fn has_z2(self) -> bool {
        match self {
            GroupAction::Ring { z2_flip, .. } | GroupAction::Torus { z2_flip, .. } => z2_flip,
        }
    }

    #[inline]
    fn canonical(self, x: u32) -> (u32, u16) {
        match self {
            GroupAction::Ring { n, z2_flip } => {
                let mask = (1u32 << n) - 1;
                let x = x & mask;
                let rev = x.reverse_bits() >> (32 - n);
                let mut best = u32::MAX;
                let mut count_eq = 0u32;
                let mut total_g = 0u32;
                let bases = if z2_flip {
                    [x, rev, (!x) & mask, (!rev) & mask]
                } else {
                    [x, rev, x, rev]
                };
                let limit = if z2_flip { 4 } else { 2 };
                for &base in &bases[..limit] {
                    let mut cur = base;
                    for _ in 0..n {
                        total_g += 1;
                        if cur < best {
                            best = cur;
                            count_eq = 1;
                        } else if cur == best {
                            count_eq += 1;
                        }
                        cur = ((cur << 1) | (cur >> (n - 1))) & mask;
                    }
                }
                (best, (total_g / count_eq) as u16)
            }
            GroupAction::Torus { lx, ly, z2_flip } => {
                let n = lx * ly;
                let mask = (1u32 << n) - 1;
                let x = x & mask;
                let mut best = u32::MAX;
                let mut count_eq = 0u32;
                let mut total_g = 0u32;
                let row_mask = (1u32 << lx) - 1;
                let flips = if z2_flip {
                    &[false, true][..]
                } else {
                    &[false][..]
                };
                for &flip in flips {
                    let xf = if flip { (!x) & mask } else { x };
                    for rx in [false, true] {
                        for ry in [false, true] {
                            let mut refl = 0u32;
                            for r in 0..ly {
                                let rr = if ry { ly - 1 - r } else { r };
                                let row = (xf >> (r * lx)) & row_mask;
                                let rrow = if rx {
                                    row.reverse_bits() >> (32 - lx)
                                } else {
                                    row
                                };
                                refl |= rrow << (rr * lx);
                            }
                            for dy in 0..ly {
                                let shifted_y =
                                    ((refl << (dy * lx)) | (refl >> ((ly - dy) * lx))) & mask;
                                for dx in 0..lx {
                                    let mut cur = 0u32;
                                    for r in 0..ly {
                                        let row = (shifted_y >> (r * lx)) & row_mask;
                                        let srow = if dx == 0 {
                                            row
                                        } else {
                                            ((row << dx) | (row >> (lx - dx))) & row_mask
                                        };
                                        cur |= srow << (r * lx);
                                    }
                                    total_g += 1;
                                    if cur < best {
                                        best = cur;
                                        count_eq = 1;
                                    } else if cur == best {
                                        count_eq += 1;
                                    }
                                }
                            }
                        }
                    }
                }
                (best, (total_g / count_eq) as u16)
            }
        }
    }

    /// Apply a uniformly random group element `g in G` to a canonical bitstring `x`.
    fn apply_random(self, x: u32, rng: &mut ChaCha8Rng) -> u32 {
        match self {
            GroupAction::Ring { n, z2_flip } => {
                let mask = (1u32 << n) - 1;
                let mut cur = x & mask;
                if z2_flip && rng.random_bool(0.5) {
                    cur = (!cur) & mask;
                }
                if rng.random_bool(0.5) {
                    cur = cur.reverse_bits() >> (32 - n);
                }
                let shift = rng.random_range(0..n);
                if shift > 0 {
                    cur = ((cur << shift) | (cur >> (n - shift))) & mask;
                }
                cur
            }
            GroupAction::Torus { lx, ly, z2_flip } => {
                let n = lx * ly;
                let mask = (1u32 << n) - 1;
                let row_mask = (1u32 << lx) - 1;
                let mut xf = x & mask;
                if z2_flip && rng.random_bool(0.5) {
                    xf = (!xf) & mask;
                }
                let rx = rng.random_bool(0.5);
                let ry = rng.random_bool(0.5);
                let mut refl = 0u32;
                for r in 0..ly {
                    let rr = if ry { ly - 1 - r } else { r };
                    let row = (xf >> (r * lx)) & row_mask;
                    let rrow = if rx {
                        row.reverse_bits() >> (32 - lx)
                    } else {
                        row
                    };
                    refl |= rrow << (rr * lx);
                }
                let dy = rng.random_range(0..ly);
                let shifted_y = if dy == 0 {
                    refl
                } else {
                    ((refl << (dy * lx)) | (refl >> ((ly - dy) * lx))) & mask
                };
                let dx = rng.random_range(0..lx);
                let mut cur = 0u32;
                for r in 0..ly {
                    let row = (shifted_y >> (r * lx)) & row_mask;
                    let srow = if dx == 0 {
                        row
                    } else {
                        ((row << dx) | (row >> (lx - dx))) & row_mask
                    };
                    cur |= srow << (r * lx);
                }
                cur
            }
        }
    }

    fn all_elements_on_bits(self, x: u32) -> Vec<u32> {
        match self {
            GroupAction::Ring { n, z2_flip } => {
                let mask = (1u32 << n) - 1;
                let x = x & mask;
                let rev = x.reverse_bits() >> (32 - n);
                let bases = if z2_flip {
                    &[x, rev, (!x) & mask, (!rev) & mask][..]
                } else {
                    &[x, rev][..]
                };
                let mut out = Vec::with_capacity(bases.len() * n);
                for &base in bases {
                    let mut cur = base;
                    for _ in 0..n {
                        out.push(cur);
                        cur = ((cur << 1) | (cur >> (n - 1))) & mask;
                    }
                }
                out
            }
            GroupAction::Torus { lx, ly, z2_flip } => {
                let n = lx * ly;
                let mask = (1u32 << n) - 1;
                let row_mask = (1u32 << lx) - 1;
                let flips = if z2_flip {
                    &[false, true][..]
                } else {
                    &[false][..]
                };
                let mut out = Vec::with_capacity(flips.len() * 4 * lx * ly);
                for &flip in flips {
                    let xf = if flip { (!x) & mask } else { x & mask };
                    for rx in [false, true] {
                        for ry in [false, true] {
                            let mut refl = 0u32;
                            for r in 0..ly {
                                let rr = if ry { ly - 1 - r } else { r };
                                let row = (xf >> (r * lx)) & row_mask;
                                let rrow = if rx {
                                    row.reverse_bits() >> (32 - lx)
                                } else {
                                    row
                                };
                                refl |= rrow << (rr * lx);
                            }
                            for dy in 0..ly {
                                let shifted_y =
                                    ((refl << (dy * lx)) | (refl >> ((ly - dy) * lx))) & mask;
                                for dx in 0..lx {
                                    let mut cur = 0u32;
                                    for r in 0..ly {
                                        let row = (shifted_y >> (r * lx)) & row_mask;
                                        let srow = if dx == 0 {
                                            row
                                        } else {
                                            ((row << dx) | (row >> (lx - dx))) & row_mask
                                        };
                                        cur |= srow << (r * lx);
                                    }
                                    out.push(cur);
                                }
                            }
                        }
                    }
                }
                out
            }
        }
    }
}

/// Prefix-bucketed lookup into sorted `reps` to narrow binary search to tiny slices.
#[derive(Clone, Debug)]
struct PrefixIndex {
    shift: u32,
    buckets: Vec<u32>,
}

impl PrefixIndex {
    fn build(reps: &[u32], n: usize) -> Self {
        let key_bits = 14usize.min(n);
        let shift = (n - key_bits) as u32;
        let num_buckets = 1usize << key_bits;
        let mut buckets = vec![0u32; num_buckets + 1];
        for &r in reps {
            let b = (r >> shift) as usize;
            buckets[b + 1] += 1;
        }
        for i in 1..=num_buckets {
            buckets[i] += buckets[i - 1];
        }
        Self { shift, buckets }
    }

    #[inline]
    fn find(&self, reps: &[u32], rep: u32) -> usize {
        let b = (rep >> self.shift) as usize;
        let lo = self.buckets[b] as usize;
        let hi = self.buckets[b + 1] as usize;
        lo + reps[lo..hi].binary_search(&rep).unwrap()
    }
}

#[derive(Clone, Debug)]
pub(super) struct QuotientEngine {
    action: GroupAction,
    /// `order[pos]` is the circuit qubit at canonical position `pos`.
    order: Vec<usize>,
    /// `pos_of[q]` is the canonical position of circuit qubit `q`.
    pos_of: Vec<usize>,
    reps: Vec<u32>,
    sizes: Vec<u16>,
    prefix_index: PrefixIndex,
    amps: Vec<Complex64>,
    cached_csr: bool,
}

impl QuotientEngine {
    pub(super) fn run(
        action: GroupAction,
        order: Vec<usize>,
        pos_of: Vec<usize>,
        layers: &[LayerOp],
        max_dimension: usize,
        max_csr_bytes: usize,
    ) -> Result<Self> {
        let n = action.num_qubits();
        let dim = 1u64 << n;
        let scan_end = if action.has_z2() { dim / 2 } else { dim };
        let chunk_bits = 15usize.min(n.saturating_sub(1));
        let chunk_size = 1u64 << chunk_bits;
        let num_chunks = scan_end.div_ceil(chunk_size) as usize;

        let scan_chunk = |c: usize| -> Vec<(u32, u16)> {
            let start = c as u64 * chunk_size;
            let end = (start + chunk_size).min(scan_end);
            let mut v = Vec::new();
            for x in start..end {
                let xu = x as u32;
                let (canon, sz) = action.canonical(xu);
                if canon == xu {
                    v.push((xu, sz));
                }
            }
            v
        };

        #[cfg(feature = "parallel")]
        let local_vecs: Vec<Vec<(u32, u16)>> =
            (0..num_chunks).into_par_iter().map(scan_chunk).collect();
        #[cfg(not(feature = "parallel"))]
        let local_vecs: Vec<Vec<(u32, u16)>> = (0..num_chunks).map(scan_chunk).collect();

        let total_orbits: usize = local_vecs.iter().map(Vec::len).sum();
        if total_orbits > max_dimension {
            return Err(PrismError::ResourceLimit(Box::new(ResourceLimit {
                backend: "OrbitQuotient".into(),
                operation: "orbit space allocation".into(),
                resource: ResourceKind::Amplitudes,
                required: total_orbits as u128,
                limit: max_dimension as u128,
                env_var: None,
                knob: None,
                limit_source: LimitSource::Request,
            })));
        }

        let mut reps = Vec::with_capacity(total_orbits);
        let mut sizes = Vec::with_capacity(total_orbits);
        for v in local_vecs {
            for (r, s) in v {
                reps.push(r);
                sizes.push(s);
            }
        }
        let prefix_index = PrefixIndex::build(&reps, n);

        // Initialize in |+^n> (leading uniform H layer consumed below).
        let inv_sqrt_dim = 1.0 / (dim as f64).sqrt();
        let amps: Vec<Complex64> = sizes
            .iter()
            .map(|&s| Complex64::new((s as f64).sqrt() * inv_sqrt_dim, 0.0))
            .collect();

        // Build cached neighbor index table when it fits within `max_csr_bytes`.
        let csr_bytes = total_orbits.saturating_mul(n).saturating_mul(4);
        let has_rx = layers.iter().any(|l| {
            matches!(
                l,
                LayerOp::SingleQubit {
                    uniform_rx: Some(_),
                    ..
                }
            )
        });
        let csr: Option<Vec<u32>> = if has_rx && csr_bytes <= max_csr_bytes {
            let build_row = |i: usize| -> Vec<u32> {
                let r = reps[i];
                let mut row = Vec::with_capacity(n);
                for q in 0..n {
                    let (c, _) = action.canonical(r ^ (1u32 << q));
                    row.push(prefix_index.find(&reps, c) as u32);
                }
                row
            };
            #[cfg(feature = "parallel")]
            let rows: Vec<Vec<u32>> = if total_orbits >= PAR_MIN_LEN {
                (0..total_orbits).into_par_iter().map(build_row).collect()
            } else {
                (0..total_orbits).map(build_row).collect()
            };
            #[cfg(not(feature = "parallel"))]
            let rows: Vec<Vec<u32>> = (0..total_orbits).map(build_row).collect();
            let mut flat = Vec::with_capacity(total_orbits * n);
            for row in rows {
                flat.extend_from_slice(&row);
            }
            Some(flat)
        } else {
            None
        };

        let cached_csr = csr.is_some();
        let mut engine = Self {
            action,
            order,
            pos_of,
            reps,
            sizes,
            prefix_index,
            amps,
            cached_csr,
        };

        let mut consumed_leading_h = false;
        for layer in layers {
            match layer {
                LayerOp::SingleQubit {
                    uniform_h: true, ..
                } if !consumed_leading_h => {
                    consumed_leading_h = true;
                }
                LayerOp::SingleQubit {
                    uniform_rx: Some(beta),
                    ..
                } => {
                    engine.apply_uniform_rx(*beta, csr.as_deref());
                }
                LayerOp::Diagonal { rz, rzz, cphase } => {
                    if consumed_leading_h {
                        engine.apply_diagonal_layer(rz, rzz, cphase);
                    }
                }
                _ => {
                    return Err(PrismError::IncompatibleBackend {
                        backend: "OrbitQuotient".into(),
                        reason: "unsupported layer in orbit quotient execution".into(),
                    });
                }
            }
        }
        Ok(engine)
    }

    pub(super) fn dim(&self) -> usize {
        self.amps.len()
    }

    pub(super) fn cached_csr(&self) -> bool {
        self.cached_csr
    }

    pub(super) fn norm_sqr(&self) -> f64 {
        self.amps.iter().map(Complex64::norm_sqr).sum()
    }

    fn apply_diagonal_layer(
        &mut self,
        rz: &[f64],
        rzz: &[(usize, usize, f64)],
        cphase: &[(usize, usize, f64)],
    ) {
        let n = self.action.num_qubits();
        let rz_val = rz[0];
        let mapped_rzz: Vec<(usize, usize, f64)> = rzz
            .iter()
            .map(|&(u, v, a)| (self.pos_of[u], self.pos_of[v], a))
            .collect();
        let mapped_cp: Vec<(usize, usize, f64)> = cphase
            .iter()
            .map(|&(u, v, a)| (self.pos_of[u], self.pos_of[v], a))
            .collect();
        let reps = &self.reps;
        let update = |(i, amp): (usize, &mut Complex64)| {
            let x = reps[i];
            let mut phase = 0.0f64;
            if rz_val != 0.0 {
                let k = x.count_ones() as f64;
                phase += 0.5 * rz_val * (2.0 * k - n as f64);
            }
            for &(u, v, a) in &mapped_rzz {
                let bu = (x >> u) & 1;
                let bv = (x >> v) & 1;
                let sign = if bu == bv { -1.0 } else { 1.0 };
                phase += 0.5 * a * sign;
            }
            for &(u, v, a) in &mapped_cp {
                if ((x >> u) & 1) == 1 && ((x >> v) & 1) == 1 {
                    phase += a;
                }
            }
            let (s, c) = phase.sin_cos();
            *amp *= Complex64::new(c, s);
        };

        #[cfg(feature = "parallel")]
        if self.amps.len() >= PAR_MIN_LEN {
            self.amps.par_iter_mut().enumerate().for_each(update);
            return;
        }
        self.amps.iter_mut().enumerate().for_each(update);
    }

    fn apply_hx_scaled(&self, src: &[Complex64], dst: &mut [Complex64], csr: Option<&[u32]>) {
        let n = self.action.num_qubits();
        let inv_n = 1.0 / n as f64;
        let sizes = &self.sizes;

        if let Some(table) = csr {
            let row_op = |(i, out): (usize, &mut Complex64)| {
                let sr = sizes[i] as f64;
                let row = &table[i * n..(i + 1) * n];
                let mut acc = Complex64::new(0.0, 0.0);
                for &j_u32 in row {
                    let j = j_u32 as usize;
                    let factor = (sr / sizes[j] as f64).sqrt();
                    acc += src[j] * factor;
                }
                *out = acc * inv_n;
            };
            #[cfg(feature = "parallel")]
            if dst.len() >= PAR_MIN_LEN {
                dst.par_iter_mut().enumerate().for_each(row_op);
                return;
            }
            dst.iter_mut().enumerate().for_each(row_op);
        } else {
            let action = self.action;
            let reps = &self.reps;
            let p_idx = &self.prefix_index;
            let row_op = |(i, out): (usize, &mut Complex64)| {
                let r = reps[i];
                let sr = sizes[i] as f64;
                let mut acc = Complex64::new(0.0, 0.0);
                for q in 0..n {
                    let (c, sc) = action.canonical(r ^ (1u32 << q));
                    let j = p_idx.find(reps, c);
                    let factor = (sr / sc as f64).sqrt();
                    acc += src[j] * factor;
                }
                *out = acc * inv_n;
            };
            #[cfg(feature = "parallel")]
            if dst.len() >= PAR_MIN_LEN {
                dst.par_iter_mut().enumerate().for_each(row_op);
                return;
            }
            dst.iter_mut().enumerate().for_each(row_op);
        }
    }

    fn apply_uniform_rx(&mut self, beta: f64, csr: Option<&[u32]>) {
        let n = self.action.num_qubits();
        let tau = std::f64::consts::TAU;
        let beta_over_tau = beta / tau;
        let (beta_wrapped, global_sign) = if beta_over_tau.is_finite() && beta_over_tau.abs() < 1e15
        {
            let wraps = beta_over_tau.round();
            let sign = if n % 2 == 1 && (wraps as i64).rem_euclid(2) == 1 {
                -1.0
            } else {
                1.0
            };
            (beta - wraps * tau, sign)
        } else {
            (beta.rem_euclid(tau), 1.0)
        };
        let z = 0.5 * beta_wrapped * n as f64;
        let max_k = (z.abs() * 1.4 + 26.0) as usize;
        let j_tab = bessel_j_table(z, max_k);
        let m = self.amps.len();

        let mut t_prev = self.amps.clone();
        let mut t_cur = vec![Complex64::new(0.0, 0.0); m];
        let mut t_next = vec![Complex64::new(0.0, 0.0); m];
        self.apply_hx_scaled(&t_prev, &mut t_cur, csr);

        let c0 = Complex64::new(j_tab[0], 0.0);
        let c1 = Complex64::new(0.0, -2.0 * j_tab[1]);
        let mut out: Vec<Complex64> = t_prev
            .iter()
            .zip(t_cur.iter())
            .map(|(&v0, &v1)| v0 * c0 + v1 * c1)
            .collect();

        for (k, &jk) in j_tab.iter().enumerate().skip(2) {
            if jk.abs() < 1e-16 && k > z.abs() as usize + 4 {
                break;
            }
            self.apply_hx_scaled(&t_cur, &mut t_next, csr);
            let coeff = match k % 4 {
                0 => Complex64::new(2.0 * jk, 0.0),
                1 => Complex64::new(0.0, -2.0 * jk),
                2 => Complex64::new(-2.0 * jk, 0.0),
                3 => Complex64::new(0.0, 2.0 * jk),
                _ => unreachable!(),
            };
            #[cfg(feature = "parallel")]
            if m >= PAR_MIN_LEN {
                t_next
                    .par_iter_mut()
                    .zip(t_prev.par_iter())
                    .zip(out.par_iter_mut())
                    .for_each(|((tn, &tp), o)| {
                        *tn = *tn * 2.0 - tp;
                        *o += *tn * coeff;
                    });
                std::mem::swap(&mut t_prev, &mut t_cur);
                std::mem::swap(&mut t_cur, &mut t_next);
                continue;
            }
            for ((tn, &tp), o) in t_next.iter_mut().zip(t_prev.iter()).zip(out.iter_mut()) {
                *tn = *tn * 2.0 - tp;
                *o += *tn * coeff;
            }
            std::mem::swap(&mut t_prev, &mut t_cur);
            std::mem::swap(&mut t_cur, &mut t_next);
        }
        if global_sign < 0.0 {
            for a in &mut out {
                *a = -*a;
            }
        }
        self.amps = out;
    }

    pub(super) fn expect_z(&self, _q: usize) -> f64 {
        if self.action.has_z2() {
            return 0.0;
        }
        let n = self.action.num_qubits() as f64;
        self.amps
            .iter()
            .enumerate()
            .map(|(i, a)| {
                let k = self.reps[i].count_ones() as f64;
                a.norm_sqr() * (n - 2.0 * k) / n
            })
            .sum()
    }

    pub(super) fn expect_zz(&self, u: usize, v: usize) -> f64 {
        if u == v {
            return 1.0;
        }
        let pu = self.pos_of[u];
        let pv = self.pos_of[v];
        let action = self.action;
        let reps = &self.reps;
        let orbit_zz = |(i, a): (usize, &Complex64)| -> f64 {
            let p = a.norm_sqr();
            if p == 0.0 {
                return 0.0;
            }
            let elems = action.all_elements_on_bits(reps[i]);
            let mut sum = 0.0f64;
            for &x in &elems {
                let bu = (x >> pu) & 1;
                let bv = (x >> pv) & 1;
                sum += if bu == bv { 1.0 } else { -1.0 };
            }
            p * (sum / elems.len() as f64)
        };
        #[cfg(feature = "parallel")]
        if self.amps.len() >= PAR_MIN_LEN {
            return self.amps.par_iter().enumerate().map(orbit_zz).sum();
        }
        self.amps.iter().enumerate().map(orbit_zz).sum()
    }

    pub(super) fn sample_basis_states(
        &self,
        shots: usize,
        seed: u64,
    ) -> crate::backend::BasisSamples {
        let n = self.action.num_qubits();
        let mut samples = crate::backend::BasisSamples::new(shots, n);
        if shots == 0 {
            return samples;
        }
        let mut cdf = Vec::with_capacity(self.amps.len());
        let mut acc = 0.0f64;
        let mut last_nonzero = 0usize;
        for (i, a) in self.amps.iter().enumerate() {
            let p = a.norm_sqr();
            if p > 0.0 {
                last_nonzero = i;
            }
            acc += p;
            cdf.push(acc);
        }
        let norm = acc.max(1e-30);
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        for shot in 0..shots {
            let u: f64 = rng.random::<f64>() * norm;
            let idx = cdf.partition_point(|&c| c <= u).min(last_nonzero);
            let sym_bits = self.action.apply_random(self.reps[idx], &mut rng);
            for pos in 0..n {
                if ((sym_bits >> pos) & 1) == 1 {
                    samples.set(shot, self.order[pos]);
                }
            }
        }
        samples
    }

    pub(super) fn sample_counts(&self, shots: usize, seed: u64) -> HashMap<Vec<u64>, u64> {
        let mut counts: HashMap<Vec<u64>, u64> = HashMap::new();
        if shots == 0 {
            return counts;
        }
        let mut cdf = Vec::with_capacity(self.amps.len());
        let mut acc = 0.0f64;
        let mut last_nonzero = 0usize;
        for (i, a) in self.amps.iter().enumerate() {
            let p = a.norm_sqr();
            if p > 0.0 {
                last_nonzero = i;
            }
            acc += p;
            cdf.push(acc);
        }
        let norm = acc.max(1e-30);
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let n = self.action.num_qubits();
        let m_words = n.div_ceil(64).max(1);

        for _ in 0..shots {
            let u: f64 = rng.random::<f64>() * norm;
            let idx = cdf.partition_point(|&c| c <= u).min(last_nonzero);
            let sym_bits = self.action.apply_random(self.reps[idx], &mut rng);
            let mut key = vec![0u64; m_words];
            for pos in 0..n {
                if ((sym_bits >> pos) & 1) == 1 {
                    let q = self.order[pos];
                    key[q / 64] |= 1u64 << (q % 64);
                }
            }
            *counts.entry(key).or_insert(0) += 1;
        }
        counts
    }
}
