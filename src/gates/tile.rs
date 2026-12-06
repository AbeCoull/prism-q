//! Tile geometry and budget for the `Multi2q` and `MultiPauliRot` batches.

use num_complex::Complex64;

/// A `Multi2q` batch runs inside one tile of `2^tile_bits` amplitudes: the
/// lowest bits of the index plus up to `tile_bits - MULTI_2Q_LOW_BITS` gathered
/// high qubits, so a batch is tileable when its gates touch at most that many
/// distinct qubits at or above [`multi_2q_low_bits`]. The tile size is per
/// platform, see [`multi_2q_tile_bits`]; [`MULTI_2Q_HIGH_BUDGET`] is the
/// widest budget any platform reaches and sizes the inline qubit lists.
pub(crate) const MULTI_2Q_MAX_TILE_BITS: usize = 18;
/// Smallest tile the knob accepts, 128 KB: half the derived floor, so a sweep can
/// try it.
pub(crate) const MULTI_2Q_MIN_TILE_BITS: usize = 13;
/// Fewest low bits a tile keeps contiguous: 64-amplitude runs, 1 KB each.
pub(crate) const MULTI_2Q_MIN_LOW_BITS: usize = 6;
/// Most distinct high qubits one `Multi2q` batch may span on any platform.
pub(crate) const MULTI_2Q_HIGH_BUDGET: usize = MULTI_2Q_MAX_TILE_BITS - MULTI_2Q_MIN_LOW_BITS;

/// Qubits from this index up count against a batch's high-qubit budget: the
/// tile keeps `2^low_bits` amplitudes contiguous per run and gathers the rest.
/// Default 6, the shortest run, since every bit taken from the run is one
/// more high qubit a pass over the state can serve: at 24 qubits a quantum
/// volume circuit went from 88 passes to 54 and ran 10% faster against 10.
/// `PRISM_MULTI_2Q_LOW_BITS` overrides it, clamped to
/// `MULTI_2Q_MIN_LOW_BITS..MULTI_2Q_MIN_TILE_BITS`.
pub(crate) fn multi_2q_low_bits() -> usize {
    static CACHED: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| {
        crate::env_knobs::usize_override("PRISM_MULTI_2Q_LOW_BITS", 1)
            .unwrap_or(6)
            .clamp(MULTI_2Q_MIN_LOW_BITS, MULTI_2Q_MIN_TILE_BITS - 1)
    })
}

/// Log2 of the `Multi2q` tile in amplitudes: the tile budget from the cache topology
/// (2^14, 256 KB, on the x86 cores measured), or `PRISM_MULTI_2Q_TILE_BITS` clamped
/// to `MULTI_2Q_MIN_TILE_BITS..=MULTI_2Q_MAX_TILE_BITS`.
///
/// The tile has to sit in the core's private cache: on an i7-6700K (256 KB
/// of L2 per core, 8 MB of L3 shared by four) a 1 MB tile ran quantum volume
/// at 22 and 24 qubits 2x slower and a 2 MB tile 3x, while 512 KB read flat.
/// A wider tile takes more of a random-pair layer per pass over the state,
/// so on a core with a larger private cache the knob is worth a sweep.
pub(crate) fn multi_2q_tile_bits() -> usize {
    static CACHED: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CACHED.get_or_init(|| {
        crate::env_knobs::usize_override("PRISM_MULTI_2Q_TILE_BITS", 1)
            .unwrap_or_else(|| {
                (crate::platform::cache::tile_budget_bytes() / size_of::<Complex64>()).ilog2()
                    as usize
            })
            .clamp(MULTI_2Q_MIN_TILE_BITS, MULTI_2Q_MAX_TILE_BITS)
    })
}

/// Pure tile-width calculation for [`multi_2q_tile_bits_for`], parameterized so
/// geometry tests can sweep every valid platform configuration.
#[cfg_attr(not(any(feature = "parallel", test, kani)), allow(dead_code))]
#[inline]
pub(crate) fn multi_2q_tile_bits_for_with(
    num_qubits: usize,
    base_tile_bits: usize,
    min_parallel_tiles: usize,
    parallel_threshold: usize,
) -> usize {
    if num_qubits >= parallel_threshold {
        let pool_bits = num_qubits.saturating_sub(min_parallel_tiles.ilog2() as usize);
        return base_tile_bits.min(pool_bits).max(MULTI_2Q_MIN_TILE_BITS);
    }
    base_tile_bits
}

/// [`multi_2q_tile_bits`] for a `num_qubits` statevector: cut, down to
/// [`MULTI_2Q_MIN_TILE_BITS`], so a parallel pass gathers at least
/// `cache::min_parallel_tiles` subcubes instead of leaving workers idle at the widths
/// just past the parallel threshold.
#[cfg_attr(not(feature = "parallel"), allow(unused_variables))]
pub(crate) fn multi_2q_tile_bits_for(num_qubits: usize) -> usize {
    let bits = multi_2q_tile_bits();
    #[cfg(feature = "parallel")]
    {
        multi_2q_tile_bits_for_with(
            num_qubits,
            bits,
            crate::platform::cache::min_parallel_tiles(),
            crate::platform::PARALLEL_THRESHOLD_QUBITS,
        )
    }
    #[cfg(not(feature = "parallel"))]
    bits
}

/// Most distinct high qubits one `Multi2q` batch may span on a `num_qubits` state.
pub(crate) fn multi_2q_high_budget_for(num_qubits: usize) -> usize {
    multi_2q_tile_bits_for(num_qubits) - multi_2q_low_bits()
}

/// The high qubits `high` grows to if the pair joins a batch on a `num_qubits`
/// state, or `None` when the pair would take it past [`multi_2q_high_budget_for`].
#[inline]
pub(crate) fn multi_2q_join(
    high: &[usize],
    q0: usize,
    q1: usize,
    num_qubits: usize,
) -> Option<smallvec::SmallVec<[usize; MULTI_2Q_HIGH_BUDGET]>> {
    pauli_rot_join(high, [q0, q1], num_qubits)
}

/// Parameterized [`multi_2q_join`] with explicit `low_bits` and `budget`.
#[cfg(test)]
#[inline]
pub(crate) fn multi_2q_join_with(
    high: &[usize],
    q0: usize,
    q1: usize,
    low_bits: usize,
    budget: usize,
) -> Option<smallvec::SmallVec<[usize; MULTI_2Q_HIGH_BUDGET]>> {
    pauli_rot_join_with(high, [q0, q1], low_bits, budget)
}

/// [`multi_2q_join`] for the X and Y qubits of a Pauli string, which a
/// `MultiPauliRot` batch needs inside its tile.
pub(crate) fn pauli_rot_join(
    high: &[usize],
    qubits: impl IntoIterator<Item = usize>,
    num_qubits: usize,
) -> Option<smallvec::SmallVec<[usize; MULTI_2Q_HIGH_BUDGET]>> {
    pauli_rot_join_with(
        high,
        qubits,
        multi_2q_low_bits(),
        multi_2q_high_budget_for(num_qubits),
    )
}

#[inline]
fn contains_qubit(slice: &[usize], q: usize) -> bool {
    let mut i = 0;
    while i < slice.len() {
        if slice[i] == q {
            return true;
        }
        i += 1;
    }
    false
}

/// Stack buffer core of [`pauli_rot_join_with`] without `SmallVec` spill or drop paths.
fn pauli_rot_join_buf(
    high: &[usize],
    qubits: impl IntoIterator<Item = usize>,
    low_bits: usize,
    budget: usize,
) -> Option<([usize; MULTI_2Q_HIGH_BUDGET], usize)> {
    assert!(budget <= MULTI_2Q_HIGH_BUDGET);
    assert!(high.len() <= budget);
    let mut buf = [0usize; MULTI_2Q_HIGH_BUDGET];
    let mut len = high.len();
    let mut i = 0;
    while i < len {
        buf[i] = high[i];
        i += 1;
    }
    for q in qubits {
        if q >= low_bits && !contains_qubit(&buf[..len], q) {
            if len == budget {
                return None;
            }
            buf[len] = q;
            len += 1;
        }
    }
    Some((buf, len))
}

/// Parameterized [`pauli_rot_join`] with explicit `low_bits` and `budget`.
pub(crate) fn pauli_rot_join_with(
    high: &[usize],
    qubits: impl IntoIterator<Item = usize>,
    low_bits: usize,
    budget: usize,
) -> Option<smallvec::SmallVec<[usize; MULTI_2Q_HIGH_BUDGET]>> {
    let (buf, len) = pauli_rot_join_buf(high, qubits, low_bits, budget)?;
    Some(smallvec::SmallVec::from_buf_and_len(buf, len))
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    // Join logic compares qubit indices only with `>= low_bits` and `==`, so
    // bounding indices to 0..=11 with `low_bits <= 4` and `MAX_HIGH = 3` covers
    // every equality and threshold equivalence class for up to 3 + 3 = 6 qubits.
    const MAX_HIGH: usize = 3;
    const MAX_LOW_BITS: usize = 4;
    const MAX_QUBIT: usize = 11;

    #[kani::proof]
    fn multi_2q_tile_bits_for_with_stays_in_bounds() {
        let num_qubits: usize = kani::any();
        let base_tile_bits: usize = kani::any();
        kani::assume((MULTI_2Q_MIN_TILE_BITS..=MULTI_2Q_MAX_TILE_BITS).contains(&base_tile_bits));
        let min_parallel_tiles: usize = kani::any();
        kani::assume(min_parallel_tiles.is_power_of_two());
        let parallel_threshold: usize = kani::any();
        let low_bits: usize = kani::any();
        kani::assume((MULTI_2Q_MIN_LOW_BITS..MULTI_2Q_MIN_TILE_BITS).contains(&low_bits));

        let bits = multi_2q_tile_bits_for_with(
            num_qubits,
            base_tile_bits,
            min_parallel_tiles,
            parallel_threshold,
        );

        assert!((MULTI_2Q_MIN_TILE_BITS..=MULTI_2Q_MAX_TILE_BITS).contains(&bits));
        assert!(bits <= base_tile_bits);
        assert!(bits > MULTI_2Q_MIN_LOW_BITS);
        assert!(bits > low_bits);
        let high_budget = bits - low_bits;
        assert!((1..=MULTI_2Q_HIGH_BUDGET).contains(&high_budget));
    }

    fn assert_join_spec<const K: usize>(
        high: &[usize],
        qubits: [usize; K],
        low_bits: usize,
        budget: usize,
        res: Option<([usize; MULTI_2Q_HIGH_BUDGET], usize)>,
    ) {
        let mut expected = high.len();
        for i in 0..K {
            let q = qubits[i];
            if q >= low_bits && !contains_qubit(high, q) {
                let mut seen_earlier = false;
                for j in 0..i {
                    if qubits[j] == q {
                        seen_earlier = true;
                    }
                }
                if !seen_earlier {
                    expected += 1;
                }
            }
        }

        assert_eq!(res.is_none(), expected > budget);
        if let Some((buf, len)) = res {
            let joined = &buf[..len];
            assert_eq!(len, expected);
            assert!(len <= budget);
            assert!(len <= MULTI_2Q_HIGH_BUDGET);
            let mut i = 0;
            while i < len {
                let x = joined[i];
                assert!(x >= low_bits);
                assert!(contains_qubit(high, x) || contains_qubit(&qubits, x));
                let mut j = i + 1;
                while j < len {
                    assert_ne!(x, joined[j]);
                    j += 1;
                }
                i += 1;
            }
            let mut i = 0;
            while i < high.len() {
                assert!(contains_qubit(joined, high[i]));
                i += 1;
            }
            for i in 0..K {
                let q = qubits[i];
                if q >= low_bits {
                    assert!(contains_qubit(joined, q));
                }
            }
        }
    }

    fn symbolic_high(low_bits: usize, budget: usize) -> ([usize; MAX_HIGH], usize) {
        let high_len: usize = kani::any();
        kani::assume(high_len <= budget);
        let mut buf = [0usize; MAX_HIGH];
        for i in 0..high_len {
            let q: usize = kani::any();
            kani::assume(q >= low_bits && q <= MAX_QUBIT);
            for j in 0..i {
                kani::assume(buf[j] != q);
            }
            buf[i] = q;
        }
        (buf, high_len)
    }

    #[kani::proof]
    #[kani::unwind(5)]
    fn multi_2q_join_with_preserves_budget_and_distinctness() {
        let low_bits: usize = kani::any();
        kani::assume(low_bits <= MAX_LOW_BITS);
        let budget: usize = kani::any();
        kani::assume(budget <= MAX_HIGH);
        let (buf, high_len) = symbolic_high(low_bits, budget);
        let q0: usize = kani::any();
        let q1: usize = kani::any();
        kani::assume(q0 <= MAX_QUBIT && q1 <= MAX_QUBIT);

        let res = pauli_rot_join_buf(&buf[..high_len], [q0, q1], low_bits, budget);
        assert_join_spec(&buf[..high_len], [q0, q1], low_bits, budget, res);
    }

    #[kani::proof]
    #[kani::unwind(5)]
    fn pauli_rot_join_with_preserves_budget_and_distinctness() {
        let low_bits: usize = kani::any();
        kani::assume(low_bits <= MAX_LOW_BITS);
        let budget: usize = kani::any();
        kani::assume(budget <= MAX_HIGH);
        let (buf, high_len) = symbolic_high(low_bits, budget);
        let qubits: [usize; 3] = [kani::any(), kani::any(), kani::any()];
        kani::assume(qubits[0] <= MAX_QUBIT && qubits[1] <= MAX_QUBIT && qubits[2] <= MAX_QUBIT);

        let res = pauli_rot_join_buf(&buf[..high_len], qubits, low_bits, budget);
        assert_join_spec(&buf[..high_len], qubits, low_bits, budget, res);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_2q_tile_bits_for_with_bounds_sweep() {
        for base in MULTI_2Q_MIN_TILE_BITS..=MULTI_2Q_MAX_TILE_BITS {
            for min_tiles_pow in 0..=8 {
                let min_tiles = 1usize << min_tiles_pow;
                for threshold in [0, 12, 16, 20, 26] {
                    for num_qubits in 0..=30 {
                        let bits =
                            multi_2q_tile_bits_for_with(num_qubits, base, min_tiles, threshold);
                        assert!((MULTI_2Q_MIN_TILE_BITS..=MULTI_2Q_MAX_TILE_BITS).contains(&bits));
                        assert!(bits <= base);
                        assert!(bits > MULTI_2Q_MIN_LOW_BITS);
                        for low in MULTI_2Q_MIN_LOW_BITS..MULTI_2Q_MIN_TILE_BITS {
                            assert!((1..=MULTI_2Q_HIGH_BUDGET).contains(&(bits - low)));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn join_with_enforces_budget_and_distinctness() {
        let low_bits = 6;
        let budget = 2;
        assert_eq!(
            multi_2q_join_with(&[7], 3, 7, low_bits, budget).as_deref(),
            Some(&[7][..])
        );
        assert_eq!(
            multi_2q_join_with(&[7], 8, 8, low_bits, budget).as_deref(),
            Some(&[7, 8][..])
        );
        assert!(multi_2q_join_with(&[7], 8, 9, low_bits, budget).is_none());
        assert_eq!(
            pauli_rot_join_with(&[7], [2, 8, 7], low_bits, budget).as_deref(),
            Some(&[7, 8][..])
        );
        assert!(pauli_rot_join_with(&[7], [8, 9, 2], low_bits, budget).is_none());
        assert_eq!(
            pauli_rot_join_with(&[], [2, 3], low_bits, 0).as_deref(),
            Some(&[][..])
        );
        assert!(pauli_rot_join_with(&[], [6], low_bits, 0).is_none());

        let full_seed: [usize; MULTI_2Q_HIGH_BUDGET - 1] = core::array::from_fn(|i| low_bits + i);
        let full = pauli_rot_join_with(
            &full_seed,
            [low_bits + MULTI_2Q_HIGH_BUDGET - 1],
            low_bits,
            MULTI_2Q_HIGH_BUDGET,
        )
        .expect("full inline budget fits");
        assert_eq!(full.len(), MULTI_2Q_HIGH_BUDGET);
        assert!(!full.spilled());
        assert!(
            pauli_rot_join_with(
                &full,
                [low_bits + MULTI_2Q_HIGH_BUDGET],
                low_bits,
                MULTI_2Q_HIGH_BUDGET,
            )
            .is_none()
        );
    }
}
