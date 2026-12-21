use num_complex::Complex64;

use crate::observable::{OperatorTable, i_pow};

use super::{
    ExpectHiBucket, ExpectTerm, ExpectXLo, FactorKind, HiBucket, HiTermC64, TILE_LEN, TILE_MASK,
    WeightStrategy, XLoSubgroup, ZLoGroup, choose_strategy, clear_c64_pruned, clear_f64_pruned,
    fwht_c64_256, fwht_c64_pruned, fwht_f64_256, fwht_f64_pruned, parity_sign,
};

#[derive(Clone)]
pub(crate) struct TiledComplexPlan {
    buckets: Vec<HiBucket>,
    subgroups: Vec<XLoSubgroup>,
    zlos: Vec<ZLoGroup>,
    terms: Vec<HiTermC64>,
}

impl TiledComplexPlan {
    pub(crate) fn from_masked(masked: &[(f64, usize, usize, u32)]) -> Self {
        let mut flat: Vec<(usize, usize, u8, usize, Complex64)> = Vec::with_capacity(masked.len());
        for &(coeff, xmask, zmask, num_y) in masked {
            let x_hi = xmask & !TILE_MASK;
            let x_lo = xmask & TILE_MASK;
            let factor = Complex64::new(coeff, 0.0) * i_pow(num_y);
            flat.push((
                x_hi,
                x_lo,
                (zmask & TILE_MASK) as u8,
                zmask & !TILE_MASK,
                factor,
            ));
        }
        Self::build(flat)
    }

    fn from_operator_table(table: &OperatorTable) -> Self {
        let mut flat: Vec<(usize, usize, u8, usize, Complex64)> =
            Vec::with_capacity(table.zs.len());
        for (g, &xmask) in table.xs.iter().enumerate() {
            let x_hi = xmask & !TILE_MASK;
            let x_lo = xmask & TILE_MASK;
            for t in table.offsets[g]..table.offsets[g + 1] {
                let zmask = table.zs[t];
                flat.push((
                    x_hi,
                    x_lo,
                    (zmask & TILE_MASK) as u8,
                    zmask & !TILE_MASK,
                    table.coefficients[t],
                ));
            }
        }
        Self::build(flat)
    }

    fn build(mut flat: Vec<(usize, usize, u8, usize, Complex64)>) -> Self {
        flat.sort_unstable_by_key(|&(x_hi, x_lo, z_lo, z_hi, _)| (x_hi, x_lo, z_lo, z_hi));

        let mut buckets = Vec::new();
        let mut subgroups = Vec::new();
        let mut zlos = Vec::new();
        let mut terms = Vec::with_capacity(flat.len());

        let mut i = 0;
        while i < flat.len() {
            let x_hi = flat[i].0;
            let sub_start = subgroups.len() as u32;
            while i < flat.len() && flat[i].0 == x_hi {
                let x_lo = flat[i].1;
                let zlo_start = zlos.len() as u32;
                let mut any_re = false;
                let mut any_im = false;
                while i < flat.len() && flat[i].0 == x_hi && flat[i].1 == x_lo {
                    let z_lo = flat[i].2;
                    let term_start = terms.len() as u32;
                    while i < flat.len()
                        && flat[i].0 == x_hi
                        && flat[i].1 == x_lo
                        && flat[i].2 == z_lo
                    {
                        let z_hi = flat[i].3;
                        let mut acc = flat[i].4;
                        i += 1;
                        while i < flat.len()
                            && flat[i].0 == x_hi
                            && flat[i].1 == x_lo
                            && flat[i].2 == z_lo
                            && flat[i].3 == z_hi
                        {
                            acc += flat[i].4;
                            i += 1;
                        }
                        if acc.re != 0.0 || acc.im != 0.0 {
                            any_re |= acc.re != 0.0;
                            any_im |= acc.im != 0.0;
                            terms.push(HiTermC64 { z_hi, factor: acc });
                        }
                    }
                    let term_end = terms.len() as u32;
                    if term_end > term_start {
                        zlos.push(ZLoGroup {
                            z_lo,
                            term_start,
                            term_end,
                        });
                    }
                }
                let zlo_end = zlos.len() as u32;
                if zlo_end > zlo_start {
                    let strategy = choose_strategy(&zlos[zlo_start as usize..zlo_end as usize]);
                    let kind = match (any_re, any_im) {
                        (_, false) => FactorKind::Real,
                        (false, true) => FactorKind::Imag,
                        (true, true) => FactorKind::Complex,
                    };
                    subgroups.push(XLoSubgroup {
                        x_lo,
                        zlo_start,
                        zlo_end,
                        strategy,
                        kind,
                    });
                }
            }
            let sub_end = subgroups.len() as u32;
            if sub_end > sub_start {
                buckets.push(HiBucket {
                    x_hi,
                    sub_start,
                    sub_end,
                });
            }
        }

        Self {
            buckets,
            subgroups,
            zlos,
            terms,
        }
    }

    #[inline(always)]
    #[allow(clippy::needless_range_loop)]
    fn eval_tile(
        &self,
        phi: &[Complex64],
        i_hi: usize,
        acc: &mut [Complex64; TILE_LEN],
        w_real: &mut [f64; TILE_LEN],
        w_cpx: &mut [Complex64; TILE_LEN],
    ) {
        acc.fill(Complex64::new(0.0, 0.0));
        for bucket in &self.buckets {
            let src_hi = i_hi ^ bucket.x_hi;
            let src = &phi[src_hi..src_hi + TILE_LEN];
            for sub in &self.subgroups[bucket.sub_start as usize..bucket.sub_end as usize] {
                let x_lo = sub.x_lo;
                let zlo_slice = &self.zlos[sub.zlo_start as usize..sub.zlo_end as usize];
                match sub.strategy {
                    WeightStrategy::Single { z_lo } => {
                        let g = zlo_slice[0];
                        let mut w = Complex64::new(0.0, 0.0);
                        for t in &self.terms[g.term_start as usize..g.term_end as usize] {
                            let sgn = parity_sign(src_hi & t.z_hi);
                            w.re += sgn * t.factor.re;
                            w.im += sgn * t.factor.im;
                        }
                        if z_lo == 0 {
                            match sub.kind {
                                FactorKind::Real => {
                                    let wr = w.re;
                                    for i_lo in 0..TILE_LEN {
                                        let amp = src[i_lo ^ x_lo];
                                        acc[i_lo].re += wr * amp.re;
                                        acc[i_lo].im += wr * amp.im;
                                    }
                                }
                                FactorKind::Imag => {
                                    let wi = w.im;
                                    for i_lo in 0..TILE_LEN {
                                        let amp = src[i_lo ^ x_lo];
                                        acc[i_lo].re -= wi * amp.im;
                                        acc[i_lo].im += wi * amp.re;
                                    }
                                }
                                FactorKind::Complex => {
                                    for i_lo in 0..TILE_LEN {
                                        let amp = src[i_lo ^ x_lo];
                                        acc[i_lo].re += w.re * amp.re - w.im * amp.im;
                                        acc[i_lo].im += w.re * amp.im + w.im * amp.re;
                                    }
                                }
                            }
                        } else {
                            let zm = z_lo as usize;
                            match sub.kind {
                                FactorKind::Real => {
                                    let wr = w.re;
                                    for i_lo in 0..TILE_LEN {
                                        let s = i_lo ^ x_lo;
                                        let amp = src[s];
                                        let ws = if (s & zm).count_ones() & 1 == 1 {
                                            -wr
                                        } else {
                                            wr
                                        };
                                        acc[i_lo].re += ws * amp.re;
                                        acc[i_lo].im += ws * amp.im;
                                    }
                                }
                                FactorKind::Imag => {
                                    let wi = w.im;
                                    for i_lo in 0..TILE_LEN {
                                        let s = i_lo ^ x_lo;
                                        let amp = src[s];
                                        let ws = if (s & zm).count_ones() & 1 == 1 {
                                            -wi
                                        } else {
                                            wi
                                        };
                                        acc[i_lo].re -= ws * amp.im;
                                        acc[i_lo].im += ws * amp.re;
                                    }
                                }
                                FactorKind::Complex => {
                                    for i_lo in 0..TILE_LEN {
                                        let s = i_lo ^ x_lo;
                                        let amp = src[s];
                                        let sgn = parity_sign(s & zm);
                                        let wr = w.re * sgn;
                                        let wi = w.im * sgn;
                                        acc[i_lo].re += wr * amp.re - wi * amp.im;
                                        acc[i_lo].im += wr * amp.im + wi * amp.re;
                                    }
                                }
                            }
                        }
                    }
                    WeightStrategy::Direct => {
                        let count = zlo_slice.len();
                        let mut zms = [0usize; 4];
                        let mut ws = [Complex64::new(0.0, 0.0); 4];
                        for (idx, g) in zlo_slice.iter().enumerate() {
                            zms[idx] = g.z_lo as usize;
                            let mut w = Complex64::new(0.0, 0.0);
                            for t in &self.terms[g.term_start as usize..g.term_end as usize] {
                                let sgn = parity_sign(src_hi & t.z_hi);
                                w.re += sgn * t.factor.re;
                                w.im += sgn * t.factor.im;
                            }
                            ws[idx] = w;
                        }
                        match sub.kind {
                            FactorKind::Real => {
                                for i_lo in 0..TILE_LEN {
                                    let s = i_lo ^ x_lo;
                                    let mut wr = 0.0;
                                    for k in 0..count {
                                        wr += if (s & zms[k]).count_ones() & 1 == 1 {
                                            -ws[k].re
                                        } else {
                                            ws[k].re
                                        };
                                    }
                                    let amp = src[s];
                                    acc[i_lo].re += wr * amp.re;
                                    acc[i_lo].im += wr * amp.im;
                                }
                            }
                            FactorKind::Imag => {
                                for i_lo in 0..TILE_LEN {
                                    let s = i_lo ^ x_lo;
                                    let mut wi = 0.0;
                                    for k in 0..count {
                                        wi += if (s & zms[k]).count_ones() & 1 == 1 {
                                            -ws[k].im
                                        } else {
                                            ws[k].im
                                        };
                                    }
                                    let amp = src[s];
                                    acc[i_lo].re -= wi * amp.im;
                                    acc[i_lo].im += wi * amp.re;
                                }
                            }
                            FactorKind::Complex => {
                                for i_lo in 0..TILE_LEN {
                                    let s = i_lo ^ x_lo;
                                    let mut wr = 0.0;
                                    let mut wi = 0.0;
                                    for k in 0..count {
                                        let sgn = parity_sign(s & zms[k]);
                                        wr += sgn * ws[k].re;
                                        wi += sgn * ws[k].im;
                                    }
                                    let amp = src[s];
                                    acc[i_lo].re += wr * amp.re - wi * amp.im;
                                    acc[i_lo].im += wr * amp.im + wi * amp.re;
                                }
                            }
                        }
                    }
                    WeightStrategy::PrunedWht { active_mask } => {
                        let mask_u = active_mask as usize;
                        match sub.kind {
                            FactorKind::Real => {
                                for g in zlo_slice {
                                    let mut wr = 0.0;
                                    for t in &self.terms[g.term_start as usize..g.term_end as usize]
                                    {
                                        wr += parity_sign(src_hi & t.z_hi) * t.factor.re;
                                    }
                                    w_real[g.z_lo as usize] = wr;
                                }
                                fwht_f64_pruned(w_real, active_mask);
                                for i_lo in 0..TILE_LEN {
                                    let s = i_lo ^ x_lo;
                                    let wr = w_real[s & mask_u];
                                    let amp = src[s];
                                    acc[i_lo].re += wr * amp.re;
                                    acc[i_lo].im += wr * amp.im;
                                }
                                clear_f64_pruned(w_real, active_mask);
                            }
                            FactorKind::Imag => {
                                for g in zlo_slice {
                                    let mut wi = 0.0;
                                    for t in &self.terms[g.term_start as usize..g.term_end as usize]
                                    {
                                        wi += parity_sign(src_hi & t.z_hi) * t.factor.im;
                                    }
                                    w_real[g.z_lo as usize] = wi;
                                }
                                fwht_f64_pruned(w_real, active_mask);
                                for i_lo in 0..TILE_LEN {
                                    let s = i_lo ^ x_lo;
                                    let wi = w_real[s & mask_u];
                                    let amp = src[s];
                                    acc[i_lo].re -= wi * amp.im;
                                    acc[i_lo].im += wi * amp.re;
                                }
                                clear_f64_pruned(w_real, active_mask);
                            }
                            FactorKind::Complex => {
                                for g in zlo_slice {
                                    let mut w = Complex64::new(0.0, 0.0);
                                    for t in &self.terms[g.term_start as usize..g.term_end as usize]
                                    {
                                        let sgn = parity_sign(src_hi & t.z_hi);
                                        w.re += sgn * t.factor.re;
                                        w.im += sgn * t.factor.im;
                                    }
                                    w_cpx[g.z_lo as usize] = w;
                                }
                                fwht_c64_pruned(w_cpx, active_mask);
                                for i_lo in 0..TILE_LEN {
                                    let s = i_lo ^ x_lo;
                                    let w = w_cpx[s & mask_u];
                                    let amp = src[s];
                                    acc[i_lo].re += w.re * amp.re - w.im * amp.im;
                                    acc[i_lo].im += w.re * amp.im + w.im * amp.re;
                                }
                                clear_c64_pruned(w_cpx, active_mask);
                            }
                        }
                    }
                    WeightStrategy::FullWht => match sub.kind {
                        FactorKind::Real => {
                            for g in zlo_slice {
                                let mut wr = 0.0;
                                for t in &self.terms[g.term_start as usize..g.term_end as usize] {
                                    wr += parity_sign(src_hi & t.z_hi) * t.factor.re;
                                }
                                w_real[g.z_lo as usize] = wr;
                            }
                            fwht_f64_256(w_real);
                            for i_lo in 0..TILE_LEN {
                                let s = i_lo ^ x_lo;
                                let wr = w_real[s];
                                let amp = src[s];
                                acc[i_lo].re += wr * amp.re;
                                acc[i_lo].im += wr * amp.im;
                            }
                            w_real.fill(0.0);
                        }
                        FactorKind::Imag => {
                            for g in zlo_slice {
                                let mut wi = 0.0;
                                for t in &self.terms[g.term_start as usize..g.term_end as usize] {
                                    wi += parity_sign(src_hi & t.z_hi) * t.factor.im;
                                }
                                w_real[g.z_lo as usize] = wi;
                            }
                            fwht_f64_256(w_real);
                            for i_lo in 0..TILE_LEN {
                                let s = i_lo ^ x_lo;
                                let wi = w_real[s];
                                let amp = src[s];
                                acc[i_lo].re -= wi * amp.im;
                                acc[i_lo].im += wi * amp.re;
                            }
                            w_real.fill(0.0);
                        }
                        FactorKind::Complex => {
                            for g in zlo_slice {
                                let mut w = Complex64::new(0.0, 0.0);
                                for t in &self.terms[g.term_start as usize..g.term_end as usize] {
                                    let sgn = parity_sign(src_hi & t.z_hi);
                                    w.re += sgn * t.factor.re;
                                    w.im += sgn * t.factor.im;
                                }
                                w_cpx[g.z_lo as usize] = w;
                            }
                            fwht_c64_256(w_cpx);
                            for i_lo in 0..TILE_LEN {
                                let s = i_lo ^ x_lo;
                                let w = w_cpx[s];
                                let amp = src[s];
                                acc[i_lo].re += w.re * amp.re - w.im * amp.im;
                                acc[i_lo].im += w.re * amp.im + w.im * amp.re;
                            }
                            w_cpx.fill(Complex64::new(0.0, 0.0));
                        }
                    },
                }
            }
        }
    }

    fn eval_lambda_range(&self, phi: &[Complex64], base: usize, out: &mut [Complex64]) -> f64 {
        let mut acc = [Complex64::new(0.0, 0.0); TILE_LEN];
        let mut w_real = [0.0f64; TILE_LEN];
        let mut w_cpx = [Complex64::new(0.0, 0.0); TILE_LEN];
        let mut val = 0.0;
        let mut off = 0;
        while off < out.len() {
            let i_hi = base + off;
            self.eval_tile(phi, i_hi, &mut acc, &mut w_real, &mut w_cpx);
            let phi_tile = &phi[i_hi..i_hi + TILE_LEN];
            let dst_tile = &mut out[off..off + TILE_LEN];
            for k in 0..TILE_LEN {
                let p = phi_tile[k];
                let a = acc[k];
                val += p.re * a.re + p.im * a.im;
                dst_tile[k] = a;
            }
            off += TILE_LEN;
        }
        val
    }

    fn eval_moments_range(&self, phi: &[Complex64], base: usize, len: usize) -> (f64, f64, f64) {
        let mut acc = [Complex64::new(0.0, 0.0); TILE_LEN];
        let mut w_real = [0.0f64; TILE_LEN];
        let mut w_cpx = [Complex64::new(0.0, 0.0); TILE_LEN];
        let mut s0 = 0.0;
        let mut s1 = 0.0;
        let mut s2 = 0.0;
        let mut off = 0;
        while off < len {
            let i_hi = base + off;
            self.eval_tile(phi, i_hi, &mut acc, &mut w_real, &mut w_cpx);
            let phi_tile = &phi[i_hi..i_hi + TILE_LEN];
            for k in 0..TILE_LEN {
                let p = phi_tile[k];
                let h = acc[k];
                s0 += p.re * p.re + p.im * p.im;
                s1 += p.re * h.re + p.im * h.im;
                s2 += h.re * h.re + h.im * h.im;
            }
            off += TILE_LEN;
        }
        (s0, s1, s2)
    }
}

impl TiledComplexPlan {
    pub(crate) fn apply_lambda_into(&self, phi: &[Complex64], lambda: &mut [Complex64]) -> f64 {
        #[cfg(feature = "parallel")]
        if phi.len() >= (1 << crate::backend::PARALLEL_THRESHOLD_QUBITS) {
            use rayon::prelude::*;
            let chunk = crate::platform::MIN_PAR_ELEMS.max(TILE_LEN);
            return lambda
                .par_chunks_mut(chunk)
                .enumerate()
                .map(|(c, out)| self.eval_lambda_range(phi, c * chunk, out))
                .sum();
        }
        self.eval_lambda_range(phi, 0, lambda)
    }
}

/// Evaluate `|lambda> = H|phi>` into `lambda` and return `Re <phi|lambda>` using
/// high-bit-tiled Walsh-Hadamard sweeps.
///
/// Precondition: `phi.len() == lambda.len()`, `phi.len() >= TILE_LEN` is a power of two,
/// and every `xmask < phi.len()`.
pub(crate) fn build_lambda_and_value_tiled(
    phi: &[Complex64],
    masked: &[(f64, usize, usize, u32)],
    lambda: &mut [Complex64],
) -> f64 {
    TiledComplexPlan::from_masked(masked).apply_lambda_into(phi, lambda)
}

/// Unnormalized `(sum |psi|^2, Re <psi|H psi>, sum |H psi|^2)` via tiled sweeps
/// without allocating a full `H|psi>` buffer.
pub(crate) fn operator_moment_partials_tiled(
    state: &[Complex64],
    table: &OperatorTable,
) -> (f64, f64, f64) {
    let plan = TiledComplexPlan::from_operator_table(table);
    let dim = state.len();
    #[cfg(feature = "parallel")]
    if dim >= crate::platform::MIN_PAR_REDUCE_ELEMS {
        use rayon::prelude::*;
        let chunk = crate::platform::MIN_PAR_ELEMS.max(TILE_LEN);
        return state
            .par_chunks(chunk)
            .enumerate()
            .map(|(c, block)| plan.eval_moments_range(state, c * chunk, block.len()))
            .reduce(|| (0.0, 0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));
    }
    plan.eval_moments_range(state, 0, dim)
}

/// High-bit-tiled expectation sums matching `pauli_eval::expectation_sums`.
#[allow(clippy::needless_range_loop)]
pub(crate) fn expectation_sums_tiled(
    state: &[Complex64],
    z_only: &[usize],
    general: &[(usize, usize)],
) -> (Vec<f64>, Vec<Complex64>, f64) {
    let dim = state.len();
    let z_terms: Vec<(usize, u8)> = z_only
        .iter()
        .map(|&z| (z & !TILE_MASK, (z & TILE_MASK) as u8))
        .collect();
    let use_z_wht = z_terms.len() >= 16;

    let mut flat: Vec<(usize, usize, u32, usize, u8)> = Vec::with_capacity(general.len());
    for (idx, &(xmask, zmask)) in general.iter().enumerate() {
        flat.push((
            xmask & !TILE_MASK,
            xmask & TILE_MASK,
            idx as u32,
            zmask & !TILE_MASK,
            (zmask & TILE_MASK) as u8,
        ));
    }
    flat.sort_unstable_by_key(|&(x_hi, x_lo, _, _, _)| (x_hi, x_lo));

    let mut buckets = Vec::new();
    let mut subgroups = Vec::new();
    let mut g_terms = Vec::with_capacity(flat.len());
    let mut i = 0;
    while i < flat.len() {
        let x_hi = flat[i].0;
        let sub_start = subgroups.len() as u32;
        while i < flat.len() && flat[i].0 == x_hi {
            let x_lo = flat[i].1;
            let term_start = g_terms.len() as u32;
            while i < flat.len() && flat[i].0 == x_hi && flat[i].1 == x_lo {
                g_terms.push(ExpectTerm {
                    orig_idx: flat[i].2,
                    z_hi: flat[i].3,
                    z_lo: flat[i].4,
                });
                i += 1;
            }
            let term_end = g_terms.len() as u32;
            subgroups.push(ExpectXLo {
                x_lo,
                term_start,
                term_end,
                use_wht: (term_end - term_start) >= 8,
            });
        }
        let sub_end = subgroups.len() as u32;
        buckets.push(ExpectHiBucket {
            x_hi,
            sub_start,
            sub_end,
        });
    }

    let accumulate =
        |z_acc: &mut [f64], g_acc: &mut [Complex64], norm: &mut f64, base: usize, len: usize| {
            let mut probs = [0.0f64; TILE_LEN];
            let mut qbuf = [Complex64::new(0.0, 0.0); TILE_LEN];
            let mut off = 0;
            while off < len {
                let j_hi = base + off;
                let cur = &state[j_hi..j_hi + TILE_LEN];
                let mut tile_norm = 0.0;
                for k in 0..TILE_LEN {
                    let n2 = cur[k].norm_sqr();
                    probs[k] = n2;
                    tile_norm += n2;
                }
                *norm += tile_norm;

                if use_z_wht {
                    fwht_f64_256(&mut probs);
                    for (slot, &(z_hi, z_lo)) in z_acc.iter_mut().zip(z_terms.iter()) {
                        *slot += parity_sign(j_hi & z_hi) * probs[z_lo as usize];
                    }
                } else if !z_terms.is_empty() {
                    for (slot, &(z_hi, z_lo)) in z_acc.iter_mut().zip(z_terms.iter()) {
                        let zm = z_lo as usize;
                        let mut s = 0.0;
                        for k in 0..TILE_LEN {
                            s += if (k & zm).count_ones() & 1 == 1 {
                                -probs[k]
                            } else {
                                probs[k]
                            };
                        }
                        *slot += parity_sign(j_hi & z_hi) * s;
                    }
                }

                for bucket in &buckets {
                    let src_hi = j_hi ^ bucket.x_hi;
                    let src = &state[src_hi..src_hi + TILE_LEN];
                    for sub in &subgroups[bucket.sub_start as usize..bucket.sub_end as usize] {
                        let x_lo = sub.x_lo;
                        let slice = &g_terms[sub.term_start as usize..sub.term_end as usize];
                        if sub.use_wht {
                            for k in 0..TILE_LEN {
                                qbuf[k] = src[k ^ x_lo].conj() * cur[k];
                            }
                            fwht_c64_256(&mut qbuf);
                            for t in slice {
                                let sgn = parity_sign(j_hi & t.z_hi);
                                let v = qbuf[t.z_lo as usize];
                                let slot = &mut g_acc[t.orig_idx as usize];
                                slot.re += sgn * v.re;
                                slot.im += sgn * v.im;
                            }
                        } else if slice.len() == 1 {
                            let t = slice[0];
                            let zm = t.z_lo as usize;
                            let mut sr = 0.0;
                            let mut si = 0.0;
                            for k in 0..TILE_LEN {
                                let p = src[k ^ x_lo];
                                let a = cur[k];
                                let re = p.re * a.re + p.im * a.im;
                                let im = p.re * a.im - p.im * a.re;
                                if (k & zm).count_ones() & 1 == 1 {
                                    sr -= re;
                                    si -= im;
                                } else {
                                    sr += re;
                                    si += im;
                                }
                            }
                            let sgn = parity_sign(j_hi & t.z_hi);
                            let slot = &mut g_acc[t.orig_idx as usize];
                            slot.re += sgn * sr;
                            slot.im += sgn * si;
                        } else {
                            for k in 0..TILE_LEN {
                                let p = src[k ^ x_lo];
                                let a = cur[k];
                                qbuf[k] = Complex64::new(
                                    p.re * a.re + p.im * a.im,
                                    p.re * a.im - p.im * a.re,
                                );
                            }
                            for t in slice {
                                let zm = t.z_lo as usize;
                                let mut sr = 0.0;
                                let mut si = 0.0;
                                for k in 0..TILE_LEN {
                                    if (k & zm).count_ones() & 1 == 1 {
                                        sr -= qbuf[k].re;
                                        si -= qbuf[k].im;
                                    } else {
                                        sr += qbuf[k].re;
                                        si += qbuf[k].im;
                                    }
                                }
                                let sgn = parity_sign(j_hi & t.z_hi);
                                let slot = &mut g_acc[t.orig_idx as usize];
                                slot.re += sgn * sr;
                                slot.im += sgn * si;
                            }
                        }
                    }
                }
                off += TILE_LEN;
            }
        };

    let zeros = || {
        (
            vec![0.0f64; z_only.len()],
            vec![Complex64::new(0.0, 0.0); general.len()],
            0.0f64,
        )
    };

    #[cfg(feature = "parallel")]
    if dim >= crate::platform::MIN_PAR_REDUCE_ELEMS {
        use rayon::prelude::*;
        let chunk = crate::platform::MIN_PAR_ELEMS.max(TILE_LEN);
        return state
            .par_chunks(chunk)
            .enumerate()
            .fold(zeros, |mut acc, (c, block)| {
                accumulate(&mut acc.0, &mut acc.1, &mut acc.2, c * chunk, block.len());
                acc
            })
            .reduce(zeros, |mut a, b| {
                for (slot, v) in a.0.iter_mut().zip(b.0) {
                    *slot += v;
                }
                for (slot, v) in a.1.iter_mut().zip(b.1) {
                    *slot += v;
                }
                a.2 += b.2;
                a
            });
    }

    let mut sums = zeros();
    accumulate(&mut sums.0, &mut sums.1, &mut sums.2, 0, dim);
    sums
}
