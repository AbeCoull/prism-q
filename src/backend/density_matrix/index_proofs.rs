//! Kani proofs and unit tests for density matrix two-qubit block indexing and wide sweeps.

use super::{block_base, block_layout_for, diag_slot};

fn check_block_layout_bijection(
    n: usize,
    q0: usize,
    q1: usize,
    m1: usize,
    s1: usize,
    m2: usize,
    s2: usize,
) {
    let (positions, flats, num_groups) = block_layout_for(n, q0, q1);
    assert!(positions[0] < positions[1]);
    assert!(positions[1] < positions[2]);
    assert!(positions[2] < positions[3]);
    assert!(positions[3] < 2 * n);

    let total = 1usize << (2 * n);
    assert_eq!(num_groups * 16, total);

    let idx1 = block_base(m1, &positions) | flats[s1];
    let idx2 = block_base(m2, &positions) | flats[s2];
    assert!(idx1 < total);
    assert!(idx2 < total);
    assert_eq!(idx1 == idx2, (m1, s1) == (m2, s2));
    assert_eq!(diag_slot(idx1, q0, q1, n), s1);
    assert_eq!(diag_slot(idx2, q0, q1, n), s2);
}

fn check_wide_sweep_contiguous(
    n: usize,
    q0: usize,
    q1: usize,
    w: usize,
    step: usize,
    j: usize,
    s: usize,
) {
    let (positions, flats, num_groups) = block_layout_for(n, q0, q1);
    let low_run = 1usize << positions[0];
    assert!(w.is_power_of_two() && w <= low_run);
    assert!(step < num_groups / w);
    assert!(j < w);

    let base_idx = block_base(step * w, &positions) | flats[s];
    let elem_idx = block_base(step * w + j, &positions) | flats[s];
    assert_eq!(base_idx + j, elem_idx);
}

#[cfg(kani)]
mod proofs {
    use super::*;

    #[kani::proof]
    #[kani::unwind(17)]
    fn dm_block_layout_is_in_bounds_and_bijective() {
        let n: usize = kani::any();
        let q0: usize = kani::any();
        let q1: usize = kani::any();
        kani::assume((2..=12).contains(&n));
        kani::assume(q0 < n && q1 < n && q0 != q1);
        let num_groups = 1usize << (2 * n - 4);

        let m1: usize = kani::any();
        let m2: usize = kani::any();
        let s1: usize = kani::any();
        let s2: usize = kani::any();
        kani::assume(m1 < num_groups && m2 < num_groups);
        kani::assume(s1 < 16 && s2 < 16);

        check_block_layout_bijection(n, q0, q1, m1, s1, m2, s2);
    }

    #[kani::proof]
    #[kani::unwind(17)]
    fn dm_wide_sweep_contiguous_within_low_run() {
        let n: usize = kani::any();
        let q0: usize = kani::any();
        let q1: usize = kani::any();
        kani::assume((3..=10).contains(&n));
        kani::assume(q0 < n && q1 < n && q0 != q1);
        let low_q = q0.min(q1);
        kani::assume(low_q >= 1);

        let w_shift: usize = kani::any();
        kani::assume(w_shift <= low_q.min(2));
        let w = 1usize << w_shift;
        let num_groups = 1usize << (2 * n - 4);
        let step: usize = kani::any();
        let j: usize = kani::any();
        let s: usize = kani::any();
        kani::assume(step < num_groups / w);
        kani::assume(j < w);
        kani::assume(s < 16);

        check_wide_sweep_contiguous(n, q0, q1, w, step, j, s);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::Backend;
    use crate::backend::density_matrix::DensityMatrixBackend;

    #[test]
    fn dm_block_layout_and_wide_sweep_exhaustive_small() {
        for n in 2usize..=4 {
            let mut dm = DensityMatrixBackend::new(42);
            dm.init(n, 0).unwrap();
            for q0 in 0..n {
                for q1 in 0..n {
                    if q0 == q1 {
                        continue;
                    }
                    let (positions, flats, num_groups) = dm.block_layout(q0, q1);
                    assert_eq!((positions, flats, num_groups), block_layout_for(n, q0, q1));
                    check_block_layout_bijection(n, q0, q1, 0, 0, num_groups - 1, 15);
                    let mut seen = vec![false; 1 << (2 * n)];
                    for m in 0..num_groups {
                        for (s, &flat) in flats.iter().enumerate() {
                            let idx = block_base(m, &positions) | flat;
                            assert!(!seen[idx]);
                            seen[idx] = true;
                            assert_eq!(diag_slot(idx, q0, q1, n), s);
                        }
                    }
                    assert!(seen.into_iter().all(|v| v));
                    let low_run = 1usize << positions[0];
                    for w in [1usize, 2, 4] {
                        if w <= low_run && num_groups >= w {
                            for step in 0..(num_groups / w) {
                                for j in 0..w {
                                    check_wide_sweep_contiguous(
                                        n,
                                        q0,
                                        q1,
                                        w,
                                        step,
                                        j,
                                        (step + j) % 16,
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
