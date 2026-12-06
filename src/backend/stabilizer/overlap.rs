//! Exact squared inner product between two Aaronson-Gottesman stabilizer
//! tableaus via Gaussian elimination over paired Pauli rows.

/// Squared overlap `|<phi_1|phi_2>|^2` directly over two bit-packed stabilizer
/// row sets (rows `n..2n` in each `(2n + 1) x 2*ceil(n/64)` tableau buffer).
pub(crate) fn stabilizer_overlap_sq_rows(
    xz1: &[u64],
    phase1: &[bool],
    xz2: &[u64],
    phase2: &[bool],
    n: usize,
) -> f64 {
    let nw = n.div_ceil(64);
    let stride = 2 * nw;
    let total_rows = 2 * n;

    let mut left = vec![0u64; total_rows * stride];
    let mut right = vec![0u64; total_rows * stride];
    let mut left_sign = vec![false; total_rows];
    let mut right_sign = vec![false; total_rows];

    for i in 0..n {
        let src = (i + n) * stride;
        left[i * stride..(i + 1) * stride].copy_from_slice(&xz1[src..src + stride]);
        left_sign[i] = phase1[i + n];
        let dst = (i + n) * stride;
        right[dst..dst + stride].copy_from_slice(&xz2[src..src + stride]);
        right_sign[i + n] = phase2[i + n];
    }

    // The row's Pauli string, which the elimination pivots on, is the product
    // of its two factors, and their strings multiply as the XOR.
    let has_bit = |left: &[u64], right: &[u64], row: usize, word: usize, mask: u64| {
        (left[row * stride + word] ^ right[row * stride + word]) & mask != 0
    };

    let mut rank = 0usize;
    for col in 0..2 * n {
        let qubit = col % n;
        let half = if col < n { 0 } else { nw };
        let word = half + qubit / 64;
        let mask = 1u64 << (qubit % 64);

        let Some(pivot) = (rank..total_rows).find(|&r| has_bit(&left, &right, r, word, mask))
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
            if !has_bit(&left, &right, row, word, mask) {
                continue;
            }
            multiply_within_group(&mut left, &mut left_sign, rank, row, nw, stride);
            multiply_within_group(&mut right, &mut right_sign, rank, row, nw, stride);
        }
        rank += 1;
    }

    // Every row past the rank has the identity string, so its two factors are
    // the same Pauli drawn from the two groups. Opposite signs put P in one
    // group and -P in the other, and the overlap is 0.
    for row in rank..total_rows {
        debug_assert!(
            (0..stride).all(|w| left[row * stride + w] == right[row * stride + w]),
            "a row past the rank eliminated to the identity string"
        );
        if left_sign[row] != right_sign[row] {
            return 0.0;
        }
    }

    // |⟨φ₁|φ₂⟩|² = 2^{n-r} where r is the combined rank of the stabilizer groups.
    // r ≥ n always (each group alone has n independent generators).
    // r = n → identical states (overlap = 1). r = 2n → minimum nonzero overlap (2^{-n}).
    2.0_f64.powi(n as i32 - rank as i32)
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
