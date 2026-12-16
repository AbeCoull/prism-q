//! Exact squared inner product between two Aaronson-Gottesman stabilizer
//! tableaus via Gaussian elimination over paired Pauli rows.

/// Reusable scratch buffers for repeated stabilizer overlap evaluations without
/// per-call heap allocations.
#[derive(Debug, Default, Clone)]
pub(crate) struct StabilizerOverlapScratch {
    left: Vec<u64>,
    right: Vec<u64>,
    left_sign: Vec<bool>,
    right_sign: Vec<bool>,
}

impl StabilizerOverlapScratch {
    fn prepare(&mut self, total_rows: usize, stride: usize) {
        let words = total_rows * stride;
        self.left.resize(words, 0);
        self.left.fill(0);
        self.right.resize(words, 0);
        self.right.fill(0);
        self.left_sign.resize(total_rows, false);
        self.left_sign.fill(false);
        self.right_sign.resize(total_rows, false);
        self.right_sign.fill(false);
    }
}

/// Squared overlap `|<phi_1|phi_2>|^2` directly over two bit-packed stabilizer
/// row sets (rows `n..2n` in each `(2n + 1) x 2*ceil(n/64)` tableau buffer).
pub(crate) fn stabilizer_overlap_sq_rows(
    xz1: &[u64],
    phase1: &[bool],
    xz2: &[u64],
    phase2: &[bool],
    n: usize,
) -> f64 {
    let mut scratch = StabilizerOverlapScratch::default();
    stabilizer_overlap_sq_rows_with_scratch(&mut scratch, xz1, phase1, xz2, phase2, n)
}

/// Zero-allocation variant of [`stabilizer_overlap_sq_rows`] reusing caller-owned
/// scratch buffers across repeated evaluations.
pub(crate) fn stabilizer_overlap_sq_rows_with_scratch(
    scratch: &mut StabilizerOverlapScratch,
    xz1: &[u64],
    phase1: &[bool],
    xz2: &[u64],
    phase2: &[bool],
    n: usize,
) -> f64 {
    let nw = n.div_ceil(64);
    let stride = 2 * nw;
    let total_rows = 2 * n;

    scratch.prepare(total_rows, stride);
    let left = &mut scratch.left;
    let right = &mut scratch.right;
    let left_sign = &mut scratch.left_sign;
    let right_sign = &mut scratch.right_sign;

    for i in 0..n {
        let src = (i + n) * stride;
        left[i * stride..(i + 1) * stride].copy_from_slice(&xz1[src..src + stride]);
        left_sign[i] = phase1[i + n];
        let dst = (i + n) * stride;
        right[dst..dst + stride].copy_from_slice(&xz2[src..src + stride]);
        right_sign[i + n] = phase2[i + n];
    }

    paired_group_overlap(left, right, left_sign, right_sign, n, n, n, nw, stride)
}

/// Subsystem inner product `Tr(rho_{1,A} rho_{2,A})` for two stabilizer states
/// restricted to `subsystem` (`|A| = subsystem.len()`), computed via interior
/// stabilizer subgroup elimination without exporting a `2^|A|` density matrix.
pub(crate) fn stabilizer_subsystem_overlap_with_scratch(
    scratch: &mut StabilizerOverlapScratch,
    xz1: &[u64],
    phase1: &[bool],
    xz2: &[u64],
    phase2: &[bool],
    n: usize,
    subsystem: &[usize],
) -> f64 {
    let nw = n.div_ceil(64);
    let stride = 2 * nw;
    let (g1_xz, g1_phase) =
        super::diagnostics::interior_generator_rows(xz1, phase1, n, nw, subsystem);
    let (g2_xz, g2_phase) =
        super::diagnostics::interior_generator_rows(xz2, phase2, n, nw, subsystem);
    let k1 = g1_phase.len();
    let k2 = g2_phase.len();
    let total_rows = k1 + k2;
    let k_sub = subsystem.len();

    if total_rows == 0 {
        return 2.0_f64.powi(-(k_sub as i32));
    }

    scratch.prepare(total_rows, stride);
    let left = &mut scratch.left;
    let right = &mut scratch.right;
    let left_sign = &mut scratch.left_sign;
    let right_sign = &mut scratch.right_sign;

    for i in 0..k1 {
        left[i * stride..(i + 1) * stride].copy_from_slice(&g1_xz[i * stride..(i + 1) * stride]);
        left_sign[i] = g1_phase[i];
    }
    for i in 0..k2 {
        let dst = k1 + i;
        right[dst * stride..(dst + 1) * stride]
            .copy_from_slice(&g2_xz[i * stride..(i + 1) * stride]);
        right_sign[dst] = g2_phase[i];
    }

    // For interior stabilizer subgroups G1 (size 2^k1) and G2 (size 2^k2) on
    // |A| = k_sub qubits:
    //   rho_1 = 2^{-k_sub} sum_{P in G1} P,  rho_2 = 2^{-k_sub} sum_{Q in G2} Q
    //   Tr(rho_1 rho_2) = 2^{-k_sub} * |G1 cap G2| (or 0 on sign conflict)
    //                   = 2^{-k_sub + k1 + k2 - rank}.
    paired_group_overlap(
        left, right, left_sign, right_sign, k_sub, k1, k2, nw, stride,
    )
}

#[allow(clippy::too_many_arguments)]
fn paired_group_overlap(
    left: &mut [u64],
    right: &mut [u64],
    left_sign: &mut [bool],
    right_sign: &mut [bool],
    k_sub: usize,
    k1: usize,
    k2: usize,
    nw: usize,
    stride: usize,
) -> f64 {
    let total_rows = k1 + k2;
    let n = nw * 64;

    let has_bit = |left: &[u64], right: &[u64], row: usize, word: usize, mask: u64| {
        (left[row * stride + word] ^ right[row * stride + word]) & mask != 0
    };

    let mut rank = 0usize;
    for half in [0usize, nw] {
        for word_off in 0..nw {
            let word = half + word_off;
            // Quick skip if no remaining row has any bit set in this word.
            let mut union = 0u64;
            for r in rank..total_rows {
                union |= left[r * stride + word] ^ right[r * stride + word];
            }
            while union != 0 {
                let bit = union.trailing_zeros() as usize;
                let mask = 1u64 << bit;
                union &= union - 1;
                if word_off * 64 + bit >= n {
                    break;
                }
                let Some(pivot) = (rank..total_rows).find(|&r| has_bit(left, right, r, word, mask))
                else {
                    continue;
                };
                if pivot != rank {
                    for w in 0..stride {
                        left.swap(rank * stride + w, pivot * stride + w);
                        right.swap(rank * stride + w, pivot * stride + w);
                    }
                    left_sign.swap(rank, pivot);
                    right_sign.swap(rank, pivot);
                }
                for row in rank + 1..total_rows {
                    if !has_bit(left, right, row, word, mask) {
                        continue;
                    }
                    multiply_within_group(left, left_sign, rank, row, nw, stride);
                    multiply_within_group(right, right_sign, rank, row, nw, stride);
                }
                rank += 1;
            }
        }
    }

    for row in rank..total_rows {
        debug_assert!(
            (0..stride).all(|w| left[row * stride + w] == right[row * stride + w]),
            "a row past the rank eliminated to the identity string"
        );
        if left_sign[row] != right_sign[row] {
            return 0.0;
        }
    }

    2.0_f64.powi((k1 + k2) as i32 - k_sub as i32 - rank as i32)
}

/// `rows[dst] <- rows[dst] * rows[src]` in Aaronson-Gottesman normal form,
/// both factors drawn from one stabilizer group. `dst` is past `src`, as the
/// forward elimination above leaves it.
fn multiply_within_group(
    rows: &mut [u64],
    signs: &mut [bool],
    src: usize,
    dst: usize,
    nw: usize,
    stride: usize,
) {
    debug_assert!(src < dst);
    let initial = 2 * u64::from(signs[src]) + 2 * u64::from(signs[dst]);
    let (head, tail) = rows.split_at_mut(dst * stride);
    let (src_x, src_z) = head[src * stride..src * stride + stride].split_at(nw);
    let (dst_x, dst_z) = tail[..stride].split_at_mut(nw);
    let sum = super::kernels::rowmul_words(dst_x, dst_z, src_x, src_z, initial);
    debug_assert_eq!(sum & 1, 0, "elements of one stabilizer group commute");
    signs[dst] = (sum & 3) == 2;
}
