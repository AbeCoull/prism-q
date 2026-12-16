//! Dense statevector Pauli-observable evaluation: QWC group rotations, Walsh-Hadamard
//! moments, Pauli sandwiches, and fused operator-moment passes.

use num_complex::Complex64;

use crate::observable::{OperatorTable, finish_expectations, i_pow};

/// First two moments `(sum_j p_j h(j), sum_j p_j h(j)^2)` of one group
/// operator `h(j) = sum_i c_i (-1)^popcount(j & z_i)`, normalized by `norm`.
///
/// `h` is built a block of [`MOMENT_BLOCK`] indices at a time. Within a block
/// the high index bits are fixed, so each term reduces to a signed
/// coefficient on its low-bit pattern, and a Walsh-Hadamard transform over
/// those patterns yields `h` at every index of the block. That costs one
/// scalar step per term per block plus `log2(MOMENT_BLOCK)` butterflies per
/// index, where a per-index sum over terms costs a parity and an add per term
/// per index.
pub(crate) fn weighted_group_moments(
    state: &[Complex64],
    zmasks: &[usize],
    coefficients: &[f64],
    norm: f64,
) -> (f64, f64) {
    if norm == 0.0 {
        return (0.0, 0.0);
    }

    let accumulate = |acc: &mut (f64, f64), base: usize, chunk: &[Complex64]| {
        for (b, block) in chunk.chunks(MOMENT_BLOCK).enumerate() {
            let block_base = base + b * MOMENT_BLOCK;
            let mut h = [0.0f64; MOMENT_BLOCK];
            for (&zmask, &c) in zmasks.iter().zip(coefficients) {
                let flip = u64::from((block_base & zmask).count_ones() & 1) << 63;
                h[zmask & (MOMENT_BLOCK - 1)] += f64::from_bits(c.to_bits() ^ flip);
            }
            let mut half = 1;
            while half < MOMENT_BLOCK {
                for pair in h.chunks_exact_mut(2 * half) {
                    let (lo, hi) = pair.split_at_mut(half);
                    for (a, b) in lo.iter_mut().zip(hi) {
                        (*a, *b) = (*a + *b, *a - *b);
                    }
                }
                half *= 2;
            }
            for (amp, &hj) in block.iter().zip(&h) {
                let weighted = amp.norm_sqr() * hj;
                acc.0 += weighted;
                acc.1 += weighted * hj;
            }
        }
    };

    #[cfg(feature = "parallel")]
    if state.len() >= crate::platform::MIN_PAR_REDUCE_ELEMS {
        use rayon::prelude::*;
        let chunk = crate::platform::MIN_PAR_ELEMS.max(MOMENT_BLOCK);
        let (m1, m2) = state
            .par_chunks(chunk)
            .enumerate()
            .fold(
                || (0.0, 0.0),
                |mut acc, (c, block)| {
                    accumulate(&mut acc, c * chunk, block);
                    acc
                },
            )
            .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
        return (m1 / norm, m2 / norm);
    }

    let mut acc = (0.0, 0.0);
    accumulate(&mut acc, 0, state);
    (acc.0 / norm, acc.1 / norm)
}

/// Indices per Walsh-Hadamard block in [`weighted_group_moments`]. A state
/// shorter than a block reads only the leading entries, which are exact
/// because every mask then fits below the state length.
const MOMENT_BLOCK: usize = 64;

/// Copy `state` into `out` rotated so each qubit in `x_bits` reads in the X
/// basis and each in `y_bits` in the Y basis, as `H` and `H Sâ€ ` do. The
/// butterflies drop the `1/sqrt(2)`, so the squared norm of `out` is that of
/// `state` times `2^popcount(x_bits | y_bits)`, an exact power of two for the
/// caller to fold into the moments' `norm`.
///
/// Qubits below `log2(`[`ROTATION_BLOCK`]`)` rotate a block at a time while
/// the block is copied in and still in L1. The rest take one sweep per pair of
/// qubits, each pair a radix-4 butterfly that loads and stores an amplitude
/// once for two levels.
pub(crate) fn rotate_to_z_basis(
    state: &[Complex64],
    out: &mut Vec<Complex64>,
    x_bits: usize,
    y_bits: usize,
) {
    out.resize(state.len(), Complex64::ZERO);
    let block = ROTATION_BLOCK.min(state.len());
    let levels = |range: std::ops::Range<usize>| {
        range
            .filter(|&q| (x_bits | y_bits) >> q & 1 == 1)
            .map(|q| (q, y_bits >> q & 1 == 1))
            .collect::<Vec<_>>()
    };
    let low = levels(0..block.trailing_zeros() as usize);
    let high = levels(block.trailing_zeros() as usize..state.len().trailing_zeros() as usize);

    let fill = |(dst, src): (&mut [Complex64], &[Complex64])| {
        dst.copy_from_slice(src);
        rotate_levels(dst, &low);
    };

    #[cfg(feature = "parallel")]
    if state.len() >= 1 << crate::platform::PARALLEL_THRESHOLD_QUBITS {
        use rayon::prelude::*;
        out.par_chunks_mut(block)
            .zip(state.par_chunks(block))
            .for_each(fill);
        for pair in high.chunks(2) {
            rotate_pair_par(out, pair);
        }
        return;
    }

    out.chunks_mut(block)
        .zip(state.chunks(block))
        .for_each(fill);
    rotate_levels(out, &high);
}

/// Amplitudes per block in [`rotate_to_z_basis`], 16 KiB.
const ROTATION_BLOCK: usize = 1 << 10;

/// `-i b` for a Y level, `b` for an X level: the second column of the
/// unnormalized `H` or `H Sâ€ `.
#[inline(always)]
fn twiddle<const Y: bool>(b: Complex64) -> Complex64 {
    if Y { Complex64::new(b.im, -b.re) } else { b }
}

#[inline(always)]
fn butterfly2<const Y: bool>(lo: &mut [Complex64], hi: &mut [Complex64]) {
    for (a, b) in lo.iter_mut().zip(hi) {
        let t = twiddle::<Y>(*b);
        (*a, *b) = (*a + t, *a - t);
    }
}

/// Levels `q1 < q2` on one amplitude from each quarter, the quarters indexed
/// by the two target bits as `00 01 10 11`.
#[inline(always)]
fn quad<const Y1: bool, const Y2: bool>(
    a: &mut Complex64,
    b: &mut Complex64,
    c: &mut Complex64,
    d: &mut Complex64,
) {
    let (tb, td) = (twiddle::<Y1>(*b), twiddle::<Y1>(*d));
    let (a1, b1, c1, d1) = (*a + tb, *a - tb, *c + td, *c - td);
    let (tc, td) = (twiddle::<Y2>(c1), twiddle::<Y2>(d1));
    (*a, *b, *c, *d) = (a1 + tc, b1 + td, a1 - tc, b1 - td);
}

#[inline(always)]
fn butterfly4<const Y1: bool, const Y2: bool>(
    a: &mut [Complex64],
    b: &mut [Complex64],
    c: &mut [Complex64],
    d: &mut [Complex64],
) {
    let n = a.len();
    let (b, c, d) = (&mut b[..n], &mut c[..n], &mut d[..n]);
    for i in 0..n {
        quad::<Y1, Y2>(&mut a[i], &mut b[i], &mut c[i], &mut d[i]);
    }
}

/// Apply ascending `(qubit, is_y)` levels to `amps`, pairing levels into
/// radix-4 sweeps from [`MIN_RADIX4_QUBIT`] up.
fn rotate_levels(amps: &mut [Complex64], levels: &[(usize, bool)]) {
    let mut rest = levels;
    while let Some((&(q1, y1), tail)) = rest.split_first() {
        match tail.first() {
            Some(&(q2, y2)) if q1 >= MIN_RADIX4_QUBIT || (q1, q2) == (0, 1) => {
                match (y1, y2) {
                    (false, false) => rotate4::<false, false>(amps, q1, q2),
                    (false, true) => rotate4::<false, true>(amps, q1, q2),
                    (true, false) => rotate4::<true, false>(amps, q1, q2),
                    (true, true) => rotate4::<true, true>(amps, q1, q2),
                }
                rest = &tail[1..];
            }
            _ => {
                if y1 {
                    rotate2::<true>(amps, q1);
                } else {
                    rotate2::<false>(amps, q1);
                }
                rest = tail;
            }
        }
    }
}

/// Lowest qubit a radix-4 sweep starts from, apart from qubits 0 and 1, which
/// pair as fixed groups of four. Starting at qubit 1 or 2 leaves quarters of 2
/// or 4 amplitudes, and those sweeps measured slower than two radix-2 sweeps.
const MIN_RADIX4_QUBIT: usize = 3;

fn rotate2<const Y: bool>(amps: &mut [Complex64], q: usize) {
    for pair in amps.chunks_exact_mut(2 << q) {
        let (lo, hi) = pair.split_at_mut(1 << q);
        butterfly2::<Y>(lo, hi);
    }
}

fn rotate4<const Y1: bool, const Y2: bool>(amps: &mut [Complex64], q1: usize, q2: usize) {
    if (q1, q2) == (0, 1) {
        for [a, b, c, d] in amps.as_chunks_mut::<4>().0 {
            quad::<Y1, Y2>(a, b, c, d);
        }
        return;
    }
    for quad in amps.chunks_exact_mut(2 << q2) {
        let (lo, hi) = quad.split_at_mut(1 << q2);
        for (l, h) in lo
            .chunks_exact_mut(2 << q1)
            .zip(hi.chunks_exact_mut(2 << q1))
        {
            let (a, b) = l.split_at_mut(1 << q1);
            let (c, d) = h.split_at_mut(1 << q1);
            butterfly4::<Y1, Y2>(a, b, c, d);
        }
    }
}

/// [`rotate_levels`] on one or two levels at or above `log2(`[`ROTATION_BLOCK`]`)`,
/// split into runs of [`MIN_PAR_ELEMS`](crate::platform::MIN_PAR_ELEMS) across
/// the pool.
#[cfg(feature = "parallel")]
fn rotate_pair_par(amps: &mut [Complex64], levels: &[(usize, bool)]) {
    use rayon::prelude::*;
    let run = crate::platform::MIN_PAR_ELEMS;
    match *levels {
        [(q, y)] => amps.par_chunks_mut(2 << q).for_each(|pair| {
            let (lo, hi) = pair.split_at_mut(1 << q);
            lo.par_chunks_mut(run)
                .zip(hi.par_chunks_mut(run))
                .for_each(|(lo, hi)| {
                    if y {
                        butterfly2::<true>(lo, hi)
                    } else {
                        butterfly2::<false>(lo, hi)
                    }
                });
        }),
        [(q1, y1), (q2, y2)] => amps.par_chunks_mut(2 << q2).for_each(|quad| {
            let (lo, hi) = quad.split_at_mut(1 << q2);
            lo.par_chunks_mut(2 << q1)
                .zip(hi.par_chunks_mut(2 << q1))
                .for_each(|(l, h)| {
                    let (a, b) = l.split_at_mut(1 << q1);
                    let (c, d) = h.split_at_mut(1 << q1);
                    a.par_chunks_mut(run)
                        .zip(b.par_chunks_mut(run))
                        .zip(c.par_chunks_mut(run))
                        .zip(d.par_chunks_mut(run))
                        .for_each(|(((a, b), c), d)| match (y1, y2) {
                            (false, false) => butterfly4::<false, false>(a, b, c, d),
                            (false, true) => butterfly4::<false, true>(a, b, c, d),
                            (true, false) => butterfly4::<true, false>(a, b, c, d),
                            (true, true) => butterfly4::<true, true>(a, b, c, d),
                        });
                });
        }),
        _ => unreachable!(),
    }
}

/// Rayon fan-out threshold for the sandwich reductions. Higher than the gate
/// kernels': a sandwich is a single lightweight O(N) reduction, so fan-out only
/// pays off past 2^16 elements. Below that (and for a multi-term Hamiltonian's
/// many small reductions) the sequential path is faster.
#[cfg(all(feature = "parallel", not(prism_lowered_thresholds)))]
const SANDWICH_MIN_PAR_QUBITS: usize = 16;
#[cfg(all(feature = "parallel", prism_lowered_thresholds))]
const SANDWICH_MIN_PAR_QUBITS: usize = 8;

/// Complex Pauli sandwich `âŸ¨Î»|P|Ï†âŸ©`, where `P` acts as
/// `P|jâŸ© = i^{#Y}Â·(-1)^{popcount(j & Zmask)}Â·|j âŠ• XmaskâŸ©`. Returns the raw
/// (unnormalized) complex value. The adjoint gradient engine uses this with
/// distinct `Î»` and `Ï†`; `pauli_expectation_from_masks` is the `Î» = Ï†` case.
///
/// Inlined explicitly: the single-mask fallback of
/// [`pauli_sandwiches_from_masks`], [`pauli_expectation_from_masks`] and the
/// distributed backend all reduce through this, and leaving the decision to LTO
/// ties it to how many callers the function happens to have.
#[inline]
pub(crate) fn pauli_sandwich(
    lambda: &[Complex64],
    phi: &[Complex64],
    xmask: usize,
    zmask: usize,
    num_y: u32,
) -> Complex64 {
    let term = |j: usize, amp: Complex64| {
        let partner = lambda[j ^ xmask];
        let sign = if (j & zmask).count_ones() & 1 == 1 {
            -1.0
        } else {
            1.0
        };
        partner.conj() * amp * sign
    };

    #[cfg(feature = "parallel")]
    let acc: Complex64 = if phi.len() >= (1 << SANDWICH_MIN_PAR_QUBITS) {
        use rayon::prelude::*;
        phi.par_iter()
            .enumerate()
            .map(|(j, &amp)| term(j, amp))
            .sum()
    } else {
        phi.iter().enumerate().map(|(j, &amp)| term(j, amp)).sum()
    };
    #[cfg(not(feature = "parallel"))]
    let acc: Complex64 = phi.iter().enumerate().map(|(j, &amp)| term(j, amp)).sum();

    acc * i_pow(num_y)
}

/// Complex Pauli sandwiches `âŸ¨Î»|P_i|Ï†âŸ©` for every mask triple in one traversal
/// of the pair.
///
/// Same value as [`pauli_sandwich`] per entry, to within the association of the
/// sum. A mask with `xmask == 0` reads `Î»` at the loop index rather than at a
/// partner index, so the two families are accumulated separately as in
/// [`pauli_expectations_from_masks`].
pub(crate) fn pauli_sandwiches_from_masks(
    lambda: &[Complex64],
    phi: &[Complex64],
    masks: &[(usize, usize, u32)],
) -> Vec<Complex64> {
    if masks.len() < 2 {
        return masks
            .iter()
            .map(|&(xmask, zmask, num_y)| pauli_sandwich(lambda, phi, xmask, zmask, num_y))
            .collect();
    }

    let z_only: Vec<usize> = masks
        .iter()
        .filter(|&&(xmask, _, _)| xmask == 0)
        .map(|&(_, zmask, _)| zmask)
        .collect();
    let general: Vec<(usize, usize)> = masks
        .iter()
        .filter(|&&(xmask, _, _)| xmask != 0)
        .map(|&(xmask, zmask, _)| (xmask, zmask))
        .collect();

    let accumulate = |z_acc: &mut [Complex64], g_acc: &mut [Complex64], base: usize, len: usize| {
        for j in base..base + len {
            let amp = phi[j];
            let aligned = lambda[j].conj() * amp;
            for (slot, &zmask) in z_acc.iter_mut().zip(z_only.iter()) {
                *slot += if (j & zmask).count_ones() & 1 == 1 {
                    -aligned
                } else {
                    aligned
                };
            }
            for (slot, &(xmask, zmask)) in g_acc.iter_mut().zip(general.iter()) {
                let partner = lambda[j ^ xmask];
                let sign = if (j & zmask).count_ones() & 1 == 1 {
                    -1.0
                } else {
                    1.0
                };
                *slot += partner.conj() * amp * sign;
            }
        }
    };

    let zeros = || {
        (
            vec![Complex64::new(0.0, 0.0); z_only.len()],
            vec![Complex64::new(0.0, 0.0); general.len()],
        )
    };
    let (mut z_sum, mut g_sum) = zeros();

    #[cfg(feature = "parallel")]
    if phi.len() >= (1 << SANDWICH_MIN_PAR_QUBITS) {
        use rayon::prelude::*;
        let chunk = crate::platform::MIN_PAR_ELEMS;
        let (z, g) = phi
            .par_chunks(chunk)
            .enumerate()
            .fold(zeros, |mut acc, (c, block)| {
                accumulate(&mut acc.0, &mut acc.1, c * chunk, block.len());
                acc
            })
            .reduce(zeros, |mut a, b| {
                for (slot, v) in a.0.iter_mut().zip(b.0) {
                    *slot += v;
                }
                for (slot, v) in a.1.iter_mut().zip(b.1) {
                    *slot += v;
                }
                a
            });
        return finish_sandwiches(masks, &z, &g);
    }

    accumulate(&mut z_sum, &mut g_sum, 0, phi.len());
    finish_sandwiches(masks, &z_sum, &g_sum)
}

/// Interleave the two sandwich accumulator families back into mask order, the
/// [`finish_expectations`] split applied to the unnormalized complex values.
fn finish_sandwiches(
    masks: &[(usize, usize, u32)],
    z_sum: &[Complex64],
    g_sum: &[Complex64],
) -> Vec<Complex64> {
    let (mut zi, mut gi) = (0, 0);
    masks
        .iter()
        .map(|&(xmask, _, num_y)| {
            let raw = if xmask == 0 {
                zi += 1;
                z_sum[zi - 1]
            } else {
                gi += 1;
                g_sum[gi - 1]
            };
            raw * i_pow(num_y)
        })
        .collect()
}

/// Exact `âŸ¨Ïˆ|P|ÏˆâŸ©` from the reduced observable masks. Normalization
/// independent, so raw backend amplitudes are fine.
pub(crate) fn pauli_expectation_from_masks(
    state: &[Complex64],
    xmask: usize,
    zmask: usize,
    num_y: u32,
    norm: f64,
) -> f64 {
    if norm == 0.0 {
        return 0.0;
    }
    pauli_sandwich(state, state, xmask, zmask, num_y).re / norm
}

/// Exact `âŸ¨Ïˆ|P_i|ÏˆâŸ©` for every mask triple in one traversal of `state`, and the
/// norm `Î£|amp|^2` the values were divided by, read in that same traversal.
///
/// Same value as [`pauli_expectation_from_masks`] per entry, to within the
/// association of the sum. A Z-only observable has `xmask == 0` and therefore
/// no Y factor, so its contribution is `Â±|amp|^2` and needs neither the partner
/// load nor complex arithmetic; the two families are accumulated separately for
/// that reason.
pub(crate) fn pauli_expectations_from_masks(
    state: &[Complex64],
    masks: &[(usize, usize, u32)],
) -> (Vec<f64>, f64) {
    if masks.is_empty() {
        return (Vec::new(), crate::backend::state_norm_sqr(state));
    }
    let (z_sum, g_sum, norm) = expectation_sums(state, masks);
    if norm == 0.0 {
        return (vec![0.0; masks.len()], norm);
    }
    (finish_expectations(masks, &z_sum, &g_sum, norm), norm)
}

/// Unnormalized `⟨ψ|P_i|ψ⟩` for every mask triple in one traversal of `state`,
/// and the local norm `Σ|amp|^2` read in that same traversal.
#[cfg(feature = "distributed")]
pub(crate) fn pauli_expectation_partials(
    state: &[Complex64],
    masks: &[(usize, usize, u32)],
) -> (Vec<f64>, f64) {
    if masks.is_empty() {
        return (Vec::new(), crate::backend::state_norm_sqr(state));
    }
    let (z_sum, g_sum, norm) = expectation_sums(state, masks);
    (finish_expectations(masks, &z_sum, &g_sum, 1.0), norm)
}

/// Unnormalized `(Σ|ψ|^2, Re⟨ψ|Hψ⟩, Σ|Hψ|^2)` for the operator in `table` over `state`.
pub(crate) fn operator_moment_partials(
    state: &[Complex64],
    table: &OperatorTable,
) -> (f64, f64, f64) {
    if state.len() >= crate::backend::tiled_pauli::TILE_LEN
        && state.len().is_power_of_two()
        && table.zs.len() >= crate::backend::tiled_pauli::MIN_TILED_TERMS
        && table.xs.iter().all(|&x| x < state.len())
    {
        return crate::backend::tiled_pauli::operator_moment_partials_tiled(state, table);
    }

    let accumulate = |acc: &mut (f64, f64, f64), base: usize, len: usize| {
        for k in base..base + len {
            let amp = state[k];
            let mut h = Complex64::new(0.0, 0.0);
            for (g, &xmask) in table.xs.iter().enumerate() {
                let source = k ^ xmask;
                let mut d = Complex64::new(0.0, 0.0);
                for t in table.offsets[g]..table.offsets[g + 1] {
                    if (source & table.zs[t]).count_ones() & 1 == 1 {
                        d -= table.coefficients[t];
                    } else {
                        d += table.coefficients[t];
                    }
                }
                h += d * state[source];
            }
            acc.0 += amp.norm_sqr();
            acc.1 += (amp.conj() * h).re;
            acc.2 += h.norm_sqr();
        }
    };

    #[cfg(feature = "parallel")]
    if state.len() >= crate::platform::MIN_PAR_REDUCE_ELEMS {
        use rayon::prelude::*;
        let chunk = crate::platform::MIN_PAR_ELEMS;
        return state
            .par_chunks(chunk)
            .enumerate()
            .fold(
                || (0.0, 0.0, 0.0),
                |mut acc, (c, block)| {
                    accumulate(&mut acc, c * chunk, block.len());
                    acc
                },
            )
            .reduce(|| (0.0, 0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));
    }

    let mut acc = (0.0, 0.0, 0.0);
    accumulate(&mut acc, 0, state.len());
    acc
}

/// Accumulate `H_table |src>` into `dst` across all local indices.
#[cfg(feature = "distributed")]
pub(crate) fn accumulate_operator_into(
    src: &[Complex64],
    dst: &mut [Complex64],
    table: &OperatorTable,
) {
    let accumulate = |block: &mut [Complex64], base: usize| {
        for (off, slot) in block.iter_mut().enumerate() {
            let k = base + off;
            let mut h = Complex64::new(0.0, 0.0);
            for (g, &xmask) in table.xs.iter().enumerate() {
                let source = k ^ xmask;
                let mut d = Complex64::new(0.0, 0.0);
                for t in table.offsets[g]..table.offsets[g + 1] {
                    if (source & table.zs[t]).count_ones() & 1 == 1 {
                        d -= table.coefficients[t];
                    } else {
                        d += table.coefficients[t];
                    }
                }
                h += d * src[source];
            }
            *slot += h;
        }
    };

    #[cfg(feature = "parallel")]
    if dst.len() >= crate::platform::MIN_PAR_REDUCE_ELEMS {
        use rayon::prelude::*;
        let chunk = crate::platform::MIN_PAR_ELEMS;
        dst.par_chunks_mut(chunk)
            .enumerate()
            .for_each(|(c, block)| accumulate(block, c * chunk));
        return;
    }

    accumulate(dst, 0);
}

/// Unnormalized `(Σ|ψ|^2, Re⟨ψ|applied⟩, Σ|applied|^2)` from a state and its applied vector.
#[cfg(feature = "distributed")]
pub(crate) fn moment_partials_with_applied(
    state: &[Complex64],
    applied: &[Complex64],
) -> (f64, f64, f64) {
    let accumulate = |s: &[Complex64], a: &[Complex64]| {
        let mut acc = (0.0, 0.0, 0.0);
        for (&amp, &h) in s.iter().zip(a.iter()) {
            acc.0 += amp.norm_sqr();
            acc.1 += (amp.conj() * h).re;
            acc.2 += h.norm_sqr();
        }
        acc
    };

    #[cfg(feature = "parallel")]
    if state.len() >= crate::platform::MIN_PAR_REDUCE_ELEMS {
        use rayon::prelude::*;
        let chunk = crate::platform::MIN_PAR_ELEMS;
        return state
            .par_chunks(chunk)
            .zip(applied.par_chunks(chunk))
            .map(|(s, a)| accumulate(s, a))
            .reduce(|| (0.0, 0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));
    }

    accumulate(state, applied)
}

/// `(<H>, <H^2>)` of the operator in `table` over `state`, normalized by the state's
/// norm, from one pass: `(H psi)[k]` sums every term's `psi[k ^ x]` with its sign and
/// phase, then `<H> = Re <psi|H psi>` and `<H^2> = |H psi|^2`. `(0, 0)` for a zero state.
pub(crate) fn operator_moments(state: &[Complex64], table: &OperatorTable) -> (f64, f64) {
    let (s0, s1, s2) = operator_moment_partials(state, table);
    if s0 == 0.0 {
        (0.0, 0.0)
    } else {
        (s1 / s0, s2 / s0)
    }
}

/// Unnormalized sums of the two families [`finish_expectations`] interleaves,
/// and `Î£|amp|^2`.
fn expectation_sums(
    state: &[Complex64],
    masks: &[(usize, usize, u32)],
) -> (Vec<f64>, Vec<Complex64>, f64) {
    let z_only: Vec<usize> = masks
        .iter()
        .filter(|&&(xmask, _, _)| xmask == 0)
        .map(|&(_, zmask, _)| zmask)
        .collect();
    let general: Vec<(usize, usize)> = masks
        .iter()
        .filter(|&&(xmask, _, _)| xmask != 0)
        .map(|&(xmask, zmask, _)| (xmask, zmask))
        .collect();

    if state.len() >= crate::backend::tiled_pauli::TILE_LEN
        && state.len().is_power_of_two()
        && (z_only.len() >= crate::backend::tiled_pauli::MIN_TILED_TERMS
            || general.len() >= crate::backend::tiled_pauli::MIN_TILED_TERMS)
        && general.iter().all(|&(xmask, _)| xmask < state.len())
    {
        return crate::backend::tiled_pauli::expectation_sums_tiled(state, &z_only, &general);
    }

    let accumulate =
        |z_acc: &mut [f64], g_acc: &mut [Complex64], norm: &mut f64, base: usize, len: usize| {
            for j in base..base + len {
                let amp = state[j];
                let n2 = amp.norm_sqr();
                *norm += n2;
                for (slot, &zmask) in z_acc.iter_mut().zip(z_only.iter()) {
                    *slot += if (j & zmask).count_ones() & 1 == 1 {
                        -n2
                    } else {
                        n2
                    };
                }
                for (slot, &(xmask, zmask)) in g_acc.iter_mut().zip(general.iter()) {
                    let partner = state[j ^ xmask];
                    let sign = if (j & zmask).count_ones() & 1 == 1 {
                        -1.0
                    } else {
                        1.0
                    };
                    *slot += partner.conj() * amp * sign;
                }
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
    if state.len() >= crate::platform::MIN_PAR_REDUCE_ELEMS {
        use rayon::prelude::*;
        let chunk = crate::platform::MIN_PAR_ELEMS;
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
    accumulate(&mut sums.0, &mut sums.1, &mut sums.2, 0, state.len());
    sums
}

/// Tile size for L1/L2 blocked real Pauli sandwich evaluation (`4096 * 8 B = 32 KiB` per state).
const REAL_SANDWICH_TILE: usize = 1 << 12;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f64_avx2(a: &[f64], b: &[f64]) -> f64 {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    let mut s0 = _mm256_setzero_pd();
    let mut s1 = _mm256_setzero_pd();
    let mut s2 = _mm256_setzero_pd();
    let mut s3 = _mm256_setzero_pd();
    let mut i = 0usize;
    while i + 16 <= n {
        // SAFETY: `i + 16 <= n <= a.len()` and `b.len()`.
        unsafe {
            s0 = _mm256_fmadd_pd(_mm256_loadu_pd(pa.add(i)), _mm256_loadu_pd(pb.add(i)), s0);
            s1 = _mm256_fmadd_pd(
                _mm256_loadu_pd(pa.add(i + 4)),
                _mm256_loadu_pd(pb.add(i + 4)),
                s1,
            );
            s2 = _mm256_fmadd_pd(
                _mm256_loadu_pd(pa.add(i + 8)),
                _mm256_loadu_pd(pb.add(i + 8)),
                s2,
            );
            s3 = _mm256_fmadd_pd(
                _mm256_loadu_pd(pa.add(i + 12)),
                _mm256_loadu_pd(pb.add(i + 12)),
                s3,
            );
        }
        i += 16;
    }
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n`.
        unsafe {
            s0 = _mm256_fmadd_pd(_mm256_loadu_pd(pa.add(i)), _mm256_loadu_pd(pb.add(i)), s0);
        }
        i += 4;
    }
    let s01 = _mm256_add_pd(s0, s1);
    let s23 = _mm256_add_pd(s2, s3);
    let sum = _mm256_add_pd(s01, s23);
    let mut lanes = [0.0f64; 4];
    // SAFETY: `lanes` holds 4 `f64` values.
    unsafe { _mm256_storeu_pd(lanes.as_mut_ptr(), sum) };
    let mut total = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    while i < n {
        total += a[i] * b[i];
        i += 1;
    }
    total
}

#[inline(always)]
fn dot_f64_slice(a: &[f64], b: &[f64]) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // SAFETY: AVX2 and FMA detected above.
        return unsafe { dot_f64_avx2(a, b) };
    }
    let mut acc = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += x * y;
    }
    acc
}

/// `sum_{pairs (i0, i1)} (phi[i0] * lam[i1] - phi[i1] * lam[i0])` over a local tile
/// with stride `1 << q < tile.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn ry_tile_sandwich_avx2(lam: &[f64], phi: &[f64], q: usize) -> f64 {
    use std::arch::x86_64::*;
    let len = phi.len();
    let step = 1usize << q;
    let pl = lam.as_ptr();
    let pp = phi.as_ptr();
    let mut acc = _mm256_setzero_pd();
    if q >= 2 {
        let mut base = 0usize;
        while base < len {
            let mut k = 0usize;
            while k < step {
                // SAFETY: `base + step + k + 4 <= len` because `len` and `step` are powers of two >= 4.
                unsafe {
                    let p0 = _mm256_loadu_pd(pp.add(base + k));
                    let p1 = _mm256_loadu_pd(pp.add(base + k + step));
                    let l0 = _mm256_loadu_pd(pl.add(base + k));
                    let l1 = _mm256_loadu_pd(pl.add(base + k + step));
                    acc = _mm256_fmadd_pd(p0, l1, acc);
                    acc = _mm256_fnmadd_pd(p1, l0, acc);
                }
                k += 4;
            }
            base += step * 2;
        }
    } else if q == 1 {
        let mut base = 0usize;
        while base + 4 <= len {
            // SAFETY: `base + 4 <= len`.
            unsafe {
                let p = _mm256_loadu_pd(pp.add(base));
                let l = _mm256_loadu_pd(pl.add(base));
                // Swap 128-bit halves of `l` so lanes [0,1] pair with [2,3] and vice versa.
                let l_swap = _mm256_permute2f128_pd::<0x01>(l, l);
                let prod = _mm256_mul_pd(p, l_swap);
                let sign = _mm256_set_pd(-1.0, -1.0, 1.0, 1.0);
                acc = _mm256_fmadd_pd(prod, sign, acc);
            }
            base += 4;
        }
    } else {
        // q == 0: adjacent pairs (2k, 2k+1).
        let mut base = 0usize;
        while base + 4 <= len {
            // SAFETY: `base + 4 <= len`.
            unsafe {
                let p = _mm256_loadu_pd(pp.add(base));
                let l = _mm256_loadu_pd(pl.add(base));
                // Swap within each 128-bit lane: [l1, l0, l3, l2].
                let l_swap = _mm256_permute_pd::<0b0101>(l);
                let prod = _mm256_mul_pd(p, l_swap);
                let sign = _mm256_set_pd(-1.0, 1.0, -1.0, 1.0);
                acc = _mm256_fmadd_pd(prod, sign, acc);
            }
            base += 4;
        }
    }
    let mut lanes = [0.0f64; 4];
    // SAFETY: `lanes` holds 4 `f64` values.
    unsafe { _mm256_storeu_pd(lanes.as_mut_ptr(), acc) };
    (lanes[0] + lanes[1]) + (lanes[2] + lanes[3])
}

#[inline(always)]
pub(crate) fn ry_tile_sandwich(lam: &[f64], phi: &[f64], q: usize) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if phi.len() >= 4
        && std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("fma")
    {
        // SAFETY: AVX2 and FMA detected above, `phi.len()` is a power of two >= 4, `1 << q < phi.len()`.
        return unsafe { ry_tile_sandwich_avx2(lam, phi, q) };
    }
    let step = 1usize << q;
    let mut sum = 0.0;
    let mut base = 0usize;
    while base < phi.len() {
        for k in 0..step {
            let i0 = base + k;
            let i1 = i0 + step;
            sum += phi[i0] * lam[i1] - phi[i1] * lam[i0];
        }
        base += step * 2;
    }
    sum
}

/// Exact `Im <lambda | P_m | phi>` for every mask triple when both states are real.
///
/// Even-`Y` Pauli strings have purely real sandwiches between real states so their
/// imaginary part is identically zero. Odd-`Y` strings carry `i^{num_y} = +/- i`; single
/// qubit `Ry` generators (`xmask == zmask == 1 << q`, `num_y == 1`) run through an
/// L1/L2-tiled AVX2+FMA pass, and general odd-`Y` strings accumulate in the same traversal.
pub(crate) fn pauli_sandwiches_real_im(
    lambda: &[f64],
    phi: &[f64],
    masks: &[(usize, usize, u32)],
) -> Vec<f64> {
    if masks.is_empty() {
        return Vec::new();
    }
    let dim = phi.len();
    let tile = REAL_SANDWICH_TILE.min(dim);
    let tile_bits = tile.trailing_zeros() as usize;

    let mut ry_low: Vec<(usize, usize)> = Vec::new();
    let mut ry_high: Vec<(usize, usize)> = Vec::new();
    let mut general_odd: Vec<(usize, usize, usize, f64)> = Vec::new();

    for (idx, &(xmask, zmask, num_y)) in masks.iter().enumerate() {
        if num_y.is_multiple_of(2) {
            continue;
        }
        if xmask == zmask && xmask.is_power_of_two() && num_y == 1 {
            let q = xmask.trailing_zeros() as usize;
            if q < tile_bits {
                ry_low.push((idx, q));
            } else {
                ry_high.push((idx, q));
            }
        } else {
            let y_sign = if num_y % 4 == 1 { 1.0 } else { -1.0 };
            general_odd.push((idx, xmask, zmask, y_sign));
        }
    }

    if ry_low.is_empty() && ry_high.is_empty() && general_odd.is_empty() {
        return vec![0.0; masks.len()];
    }

    let accum_tile = |out: &mut [f64], base: usize| {
        let phi_blk = &phi[base..base + tile];
        let lam_blk = &lambda[base..base + tile];
        for &(idx, q) in &ry_low {
            out[idx] += ry_tile_sandwich(lam_blk, phi_blk, q);
        }
        for &(idx, q) in &ry_high {
            let partner_base = base ^ (1usize << q);
            let lam_partner = &lambda[partner_base..partner_base + tile];
            let dot = dot_f64_slice(phi_blk, lam_partner);
            if ((base >> q) & 1) == 0 {
                out[idx] += dot;
            } else {
                out[idx] -= dot;
            }
        }
        for &(idx, xmask, zmask, y_sign) in &general_odd {
            let mut s = 0.0;
            for (offset, &phi_val) in phi_blk.iter().enumerate() {
                let j = base + offset;
                let sign = if (j & zmask).count_ones() & 1 == 1 {
                    -1.0
                } else {
                    1.0
                };
                s += lambda[j ^ xmask] * phi_val * sign;
            }
            out[idx] += y_sign * s;
        }
    };

    let num_tiles = dim / tile;
    #[cfg(feature = "parallel")]
    if dim >= (1 << SANDWICH_MIN_PAR_QUBITS) && num_tiles >= 4 {
        use rayon::prelude::*;
        let m = masks.len();
        return (0..num_tiles)
            .into_par_iter()
            .fold(
                || vec![0.0f64; m],
                |mut acc, t| {
                    accum_tile(&mut acc, t * tile);
                    acc
                },
            )
            .reduce(
                || vec![0.0f64; m],
                |mut a, b| {
                    for (slot, v) in a.iter_mut().zip(b) {
                        *slot += v;
                    }
                    a
                },
            );
    }

    let mut out = vec![0.0f64; masks.len()];
    for t in 0..num_tiles {
        accum_tile(&mut out, t * tile);
    }
    out
}
