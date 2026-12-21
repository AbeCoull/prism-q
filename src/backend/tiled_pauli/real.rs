use super::{
    ExpectHiBucket, ExpectTerm, ExpectXLo, FactorKind, HiBucket, HiTermF64, TILE_LEN, TILE_MASK,
    WeightStrategy, XLoSubgroup, ZLoGroup, choose_strategy, clear_f64_pruned, fwht_f64_256,
    fwht_f64_pruned, parity_sign,
};

#[derive(Clone)]
pub(crate) struct TiledRealPlan {
    buckets: Vec<HiBucket>,
    subgroups: Vec<XLoSubgroup>,
    zlos: Vec<ZLoGroup>,
    terms: Vec<HiTermF64>,
}

impl TiledRealPlan {
    pub(crate) fn from_masked(masked: &[(f64, usize, usize, u32)]) -> Self {
        let mut signed = Vec::with_capacity(masked.len());
        for &(coeff, xmask, zmask, num_y) in masked {
            if coeff == 0.0 {
                continue;
            }
            debug_assert!(num_y.is_multiple_of(2));
            let sign = if (num_y & 3) == 2 { -1.0 } else { 1.0 };
            signed.push((coeff * sign, xmask, zmask));
        }
        Self::from_signed_terms(&signed)
    }

    pub(crate) fn from_signed_terms(terms: &[(f64, usize, usize)]) -> Self {
        let mut flat: Vec<(usize, usize, u8, usize, f64)> = Vec::with_capacity(terms.len());
        for &(factor, xmask, zmask) in terms {
            if factor == 0.0 {
                continue;
            }
            let x_hi = xmask & !TILE_MASK;
            let x_lo = xmask & TILE_MASK;
            flat.push((
                x_hi,
                x_lo,
                (zmask & TILE_MASK) as u8,
                zmask & !TILE_MASK,
                factor,
            ));
        }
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
                        if acc != 0.0 {
                            terms.push(HiTermF64 { z_hi, factor: acc });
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
                    subgroups.push(XLoSubgroup {
                        x_lo,
                        zlo_start,
                        zlo_end,
                        strategy,
                        kind: FactorKind::Real,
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
        phi: &[f64],
        i_hi: usize,
        acc: &mut [f64; TILE_LEN],
        w_real: &mut [f64; TILE_LEN],
    ) {
        acc.fill(0.0);
        for bucket in &self.buckets {
            let src_hi = i_hi ^ bucket.x_hi;
            let src = &phi[src_hi..src_hi + TILE_LEN];
            for sub in &self.subgroups[bucket.sub_start as usize..bucket.sub_end as usize] {
                let x_lo = sub.x_lo;
                let zlo_slice = &self.zlos[sub.zlo_start as usize..sub.zlo_end as usize];
                match sub.strategy {
                    WeightStrategy::Single { z_lo } => {
                        let g = zlo_slice[0];
                        let mut wr = 0.0;
                        for t in &self.terms[g.term_start as usize..g.term_end as usize] {
                            wr += parity_sign(src_hi & t.z_hi) * t.factor;
                        }
                        if z_lo == 0 {
                            for i_lo in 0..TILE_LEN {
                                acc[i_lo] += wr * src[i_lo ^ x_lo];
                            }
                        } else {
                            let zm = z_lo as usize;
                            for i_lo in 0..TILE_LEN {
                                let s = i_lo ^ x_lo;
                                let ws = if (s & zm).count_ones() & 1 == 1 {
                                    -wr
                                } else {
                                    wr
                                };
                                acc[i_lo] += ws * src[s];
                            }
                        }
                    }
                    WeightStrategy::Direct => {
                        let count = zlo_slice.len();
                        let mut zms = [0usize; 4];
                        let mut ws = [0.0f64; 4];
                        for (idx, g) in zlo_slice.iter().enumerate() {
                            zms[idx] = g.z_lo as usize;
                            let mut wr = 0.0;
                            for t in &self.terms[g.term_start as usize..g.term_end as usize] {
                                wr += parity_sign(src_hi & t.z_hi) * t.factor;
                            }
                            ws[idx] = wr;
                        }
                        for i_lo in 0..TILE_LEN {
                            let s = i_lo ^ x_lo;
                            let mut wr = 0.0;
                            for k in 0..count {
                                wr += if (s & zms[k]).count_ones() & 1 == 1 {
                                    -ws[k]
                                } else {
                                    ws[k]
                                };
                            }
                            acc[i_lo] += wr * src[s];
                        }
                    }
                    WeightStrategy::PrunedWht { active_mask } => {
                        let mask_u = active_mask as usize;
                        for g in zlo_slice {
                            let mut wr = 0.0;
                            for t in &self.terms[g.term_start as usize..g.term_end as usize] {
                                wr += parity_sign(src_hi & t.z_hi) * t.factor;
                            }
                            w_real[g.z_lo as usize] = wr;
                        }
                        fwht_f64_pruned(w_real, active_mask);
                        for i_lo in 0..TILE_LEN {
                            let s = i_lo ^ x_lo;
                            acc[i_lo] += w_real[s & mask_u] * src[s];
                        }
                        clear_f64_pruned(w_real, active_mask);
                    }
                    WeightStrategy::FullWht => {
                        for g in zlo_slice {
                            let mut wr = 0.0;
                            for t in &self.terms[g.term_start as usize..g.term_end as usize] {
                                wr += parity_sign(src_hi & t.z_hi) * t.factor;
                            }
                            w_real[g.z_lo as usize] = wr;
                        }
                        fwht_f64_256(w_real);
                        for i_lo in 0..TILE_LEN {
                            let s = i_lo ^ x_lo;
                            acc[i_lo] += w_real[s] * src[s];
                        }
                        w_real.fill(0.0);
                    }
                }
            }
        }
    }

    fn eval_lambda_range(&self, phi: &[f64], base: usize, out: &mut [f64]) -> f64 {
        let mut acc = [0.0f64; TILE_LEN];
        let mut w_real = [0.0f64; TILE_LEN];
        let mut val = 0.0;
        let mut off = 0;
        while off < out.len() {
            let i_hi = base + off;
            self.eval_tile(phi, i_hi, &mut acc, &mut w_real);
            let phi_tile = &phi[i_hi..i_hi + TILE_LEN];
            let dst_tile = &mut out[off..off + TILE_LEN];
            for k in 0..TILE_LEN {
                val += phi_tile[k] * acc[k];
                dst_tile[k] = acc[k];
            }
            off += TILE_LEN;
        }
        val
    }

    fn eval_moments_range(&self, phi: &[f64], base: usize, len: usize) -> (f64, f64, f64) {
        let mut acc = [0.0f64; TILE_LEN];
        let mut w_real = [0.0f64; TILE_LEN];
        let mut s0 = 0.0;
        let mut s1 = 0.0;
        let mut s2 = 0.0;
        let mut off = 0;
        while off < len {
            let i_hi = base + off;
            self.eval_tile(phi, i_hi, &mut acc, &mut w_real);
            let phi_tile = &phi[i_hi..i_hi + TILE_LEN];
            for k in 0..TILE_LEN {
                let p = phi_tile[k];
                let h = acc[k];
                s0 += p * p;
                s1 += p * h;
                s2 += h * h;
            }
            off += TILE_LEN;
        }
        (s0, s1, s2)
    }
}

impl TiledRealPlan {
    pub(crate) fn apply_lambda_into(&self, phi: &[f64], lambda: &mut [f64]) -> f64 {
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

/// Real statevector counterpart of [`build_lambda_and_value_tiled`].
pub(crate) fn build_real_lambda_and_value_tiled(
    phi: &[f64],
    masked: &[(f64, usize, usize, u32)],
    lambda: &mut [f64],
) -> f64 {
    TiledRealPlan::from_masked(masked).apply_lambda_into(phi, lambda)
}

/// Unnormalized `(sum psi^2, <psi|H psi>, sum (H psi)^2)` on a real statevector via
/// tiled sweeps without allocating a full `H|psi>` buffer.
pub(crate) fn operator_moment_partials_real_tiled(
    state: &[f64],
    signed_terms: &[(f64, usize, usize)],
) -> (f64, f64, f64) {
    let plan = TiledRealPlan::from_signed_terms(signed_terms);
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

/// High-bit-tiled real expectation sums over diagonal `z_only` and off-diagonal `general`
/// masks, returning `(z_sums, general_sums, norm_sq)`.
#[allow(clippy::needless_range_loop)]
pub(crate) fn expectation_sums_real_tiled(
    state: &[f64],
    z_only: &[usize],
    general: &[(usize, usize)],
) -> (Vec<f64>, Vec<f64>, f64) {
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
        |z_acc: &mut [f64], g_acc: &mut [f64], norm: &mut f64, base: usize, len: usize| {
            let mut probs = [0.0f64; TILE_LEN];
            let mut qbuf = [0.0f64; TILE_LEN];
            let mut off = 0;
            while off < len {
                let j_hi = base + off;
                let cur = &state[j_hi..j_hi + TILE_LEN];
                let mut tile_norm = 0.0;
                for k in 0..TILE_LEN {
                    let n2 = cur[k] * cur[k];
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
                                qbuf[k] = src[k ^ x_lo] * cur[k];
                            }
                            fwht_f64_256(&mut qbuf);
                            for t in slice {
                                g_acc[t.orig_idx as usize] +=
                                    parity_sign(j_hi & t.z_hi) * qbuf[t.z_lo as usize];
                            }
                        } else if slice.len() == 1 {
                            let t = slice[0];
                            let zm = t.z_lo as usize;
                            let mut s = 0.0;
                            for k in 0..TILE_LEN {
                                let prod = src[k ^ x_lo] * cur[k];
                                s += if (k & zm).count_ones() & 1 == 1 {
                                    -prod
                                } else {
                                    prod
                                };
                            }
                            g_acc[t.orig_idx as usize] += parity_sign(j_hi & t.z_hi) * s;
                        } else {
                            for k in 0..TILE_LEN {
                                qbuf[k] = src[k ^ x_lo] * cur[k];
                            }
                            for t in slice {
                                let zm = t.z_lo as usize;
                                let mut s = 0.0;
                                for k in 0..TILE_LEN {
                                    s += if (k & zm).count_ones() & 1 == 1 {
                                        -qbuf[k]
                                    } else {
                                        qbuf[k]
                                    };
                                }
                                g_acc[t.orig_idx as usize] += parity_sign(j_hi & t.z_hi) * s;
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
            vec![0.0f64; general.len()],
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
