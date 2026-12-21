//! Direct block-sparse batched GEMM sampling for `U(1)` and `MultiSym` MPS chains.

use num_complex::Complex64;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::detect;
use super::tebd::{ChargeBlock, ChargeStep, SiteBlocks, U1ChargeStep, U1Mps};
use super::tebd_multi::{
    ChargeKey, right_canonicalize_u1_multi_blocks, right_canonicalize_z2_blocks,
    sample_u1_multi_blocks_batched, sample_z2_blocks_batched,
};
use crate::backend::gemm::{gemm_nh_seq, gemm_nn_seq};
use crate::backend::mps::svd::{ThinQr, scratch_slice};
use crate::backend::mps::{MpsBackend, ONE, SiteTensor, ZERO, require_weight};
use crate::error::Result;

impl MpsBackend {
    pub(super) fn execute_u1_plan(
        &mut self,
        plan: &detect::U1Plan,
    ) -> Result<(Vec<SiteTensor>, usize, bool, SymRightChain)> {
        let mut mps = U1Mps::from_basis_bits(&plan.init_bits);
        let mut workspaces = Self::alloc_symmetry_workspaces();

        let exact_right_canon = self.run_symmetry_layers(
            &mut mps,
            &plan.layers,
            &mut workspaces,
            U1Mps::apply_layer,
            U1Mps::recanonicalize_exact,
        )?;

        for &(site, diag) in &plan.post_diag {
            mps.apply_diag_1q(site, diag);
        }

        let sites = mps.to_dense_sites(plan.global_phase, self.workspace_cap, &self.limits)?;
        Ok((
            sites,
            plan.consumed,
            exact_right_canon,
            SymRightChain::u1(mps.right, !exact_right_canon),
        ))
    }
}

/// Cached block-sparse right-canonical tensors from a `U(1)`/`MultiSym` TEBD prefix,
/// enabling direct block-sparse batched GEMM sampling when no subsequent dense mutations
/// occurred.
pub(in crate::backend::mps) struct SymRightChain(SymRightChainInner);

enum SymRightChainInner {
    U1 {
        right: Vec<SiteBlocks<u16>>,
        needs_right_canon: bool,
    },
    U1Multi {
        right: Vec<SiteBlocks<ChargeKey>>,
        site_comp: Vec<u8>,
        needs_right_canon: bool,
    },
    Z2 {
        right: Vec<SiteBlocks<ChargeKey>>,
        needs_right_canon: bool,
    },
}

impl SymRightChain {
    pub(super) fn u1(right: Vec<SiteBlocks<u16>>, needs_right_canon: bool) -> Self {
        Self(SymRightChainInner::U1 {
            right,
            needs_right_canon,
        })
    }

    pub(super) fn u1_multi(
        right: Vec<SiteBlocks<ChargeKey>>,
        site_comp: Vec<u8>,
        needs_right_canon: bool,
    ) -> Self {
        Self(SymRightChainInner::U1Multi {
            right,
            site_comp,
            needs_right_canon,
        })
    }

    pub(super) fn z2(right: Vec<SiteBlocks<ChargeKey>>, needs_right_canon: bool) -> Self {
        Self(SymRightChainInner::Z2 {
            right,
            needs_right_canon,
        })
    }

    pub(in crate::backend::mps) fn sample_basis_states(
        &mut self,
        samples: &mut crate::backend::BasisSamples,
        site_to_logical: &[usize],
        seed: u64,
    ) -> Result<()> {
        match &mut self.0 {
            SymRightChainInner::U1 {
                right,
                needs_right_canon,
            } => {
                if *needs_right_canon {
                    right_canonicalize_u1_blocks(right);
                    *needs_right_canon = false;
                }
                sample_u1_blocks_batched(right, site_to_logical, samples, seed)
            }
            SymRightChainInner::U1Multi {
                right,
                site_comp,
                needs_right_canon,
            } => {
                if *needs_right_canon {
                    right_canonicalize_u1_multi_blocks(right, site_comp);
                    *needs_right_canon = false;
                }
                sample_u1_multi_blocks_batched(right, site_comp, site_to_logical, samples, seed)
            }
            SymRightChainInner::Z2 {
                right,
                needs_right_canon,
            } => {
                if *needs_right_canon {
                    right_canonicalize_z2_blocks(right);
                    *needs_right_canon = false;
                }
                sample_z2_blocks_batched(right, site_to_logical, samples, seed)
            }
        }
    }
}

/// One right-to-left block-sparse QR sweep (`n - 1` down to `1`) placing `right` into
/// exact block-wise right-canonical form with center at site 0.
pub(super) fn right_canonicalize_blocks_generic<Q, S>(right: &mut [SiteBlocks<Q>], step: &S)
where
    Q: Copy + Ord + Default + Send + Sync,
    S: ChargeStep<Q>,
{
    let n = right.len();
    if n <= 1 {
        return;
    }
    let mut qr = ThinQr::default();
    let mut mat_buf: Vec<Complex64> = Vec::new();
    let mut left_qs: Vec<Q> = Vec::new();

    for k in (1..n).rev() {
        left_qs.clear();
        for blk in &right[k].blocks {
            left_qs.push(blk.q_left);
        }
        left_qs.sort_unstable();
        left_qs.dedup();

        let mut new_site = SiteBlocks::default();
        let mut r_map: Vec<(Q, usize, usize, Vec<Complex64>)> = Vec::with_capacity(left_qs.len());

        for &q_l in &left_qs {
            let b0 = right[k].get(q_l, 0);
            let b1 = right[k].get(q_l, 1);
            let d_l = b0
                .map(|b| b.rows)
                .or_else(|| b1.map(|b| b.rows))
                .unwrap_or(0);
            let d_r0 = b0.map_or(0, |b| b.cols);
            let d_r1 = b1.map_or(0, |b| b.cols);
            let cols = d_r0 + d_r1;
            if d_l == 0 || cols == 0 {
                continue;
            }

            // Build A^H (column-major cols x d_l): entry (c, r) = A[r, c].conj().
            let mat = scratch_slice(&mut mat_buf, cols * d_l);
            for r in 0..d_l {
                let col_base = r * cols;
                if let Some(b) = b0 {
                    let src = &b.data[r * d_r0..(r + 1) * d_r0];
                    for (j, &v) in src.iter().enumerate() {
                        mat[col_base + j] = v.conj();
                    }
                }
                if let Some(b) = b1 {
                    let src = &b.data[r * d_r1..(r + 1) * d_r1];
                    for (j, &v) in src.iter().enumerate() {
                        mat[col_base + d_r0 + j] = v.conj();
                    }
                }
            }

            qr.factorize_seq(&mat_buf[..cols * d_l], cols, d_l);
            let rank = qr.rank;
            if rank == 0 {
                continue;
            }

            if d_r0 > 0 {
                let mut data = vec![ZERO; rank * d_r0];
                for c in 0..rank {
                    let src = &qr.q[c * cols..c * cols + d_r0];
                    let dst = &mut data[c * d_r0..(c + 1) * d_r0];
                    for (d, &v) in dst.iter_mut().zip(src) {
                        *d = v.conj();
                    }
                }
                new_site.blocks.push(ChargeBlock {
                    q_left: q_l,
                    phys: 0,
                    rows: rank,
                    cols: d_r0,
                    data,
                });
            }
            if d_r1 > 0 {
                let mut data = vec![ZERO; rank * d_r1];
                for c in 0..rank {
                    let src = &qr.q[c * cols + d_r0..c * cols + cols];
                    let dst = &mut data[c * d_r1..(c + 1) * d_r1];
                    for (d, &v) in dst.iter_mut().zip(src) {
                        *d = v.conj();
                    }
                }
                new_site.blocks.push(ChargeBlock {
                    q_left: q_l,
                    phys: 1,
                    rows: rank,
                    cols: d_r1,
                    data,
                });
            }
            r_map.push((q_l, rank, d_l, qr.r[..rank * d_l].to_vec()));
        }

        new_site.sort();
        r_map.sort_unstable_by_key(|&(q, _, _, _)| q);
        right[k] = new_site;

        // Absorb R^H into right[k - 1] blocks whose q_right matches q_l.
        let mut prev_blocks = Vec::with_capacity(right[k - 1].blocks.len());
        for blk in &right[k - 1].blocks {
            let q_r = step.q_right(k - 1, blk.q_left, blk.phys);
            if let Ok(pos) = r_map.binary_search_by_key(&q_r, |&(q, _, _, _)| q) {
                let (_, rank, d_l, ref r_mat) = r_map[pos];
                debug_assert_eq!(blk.cols, d_l);
                let mut data = vec![ZERO; blk.rows * rank];
                gemm_nh_seq(&mut data, &blk.data, r_mat, blk.rows, d_l, rank);
                prev_blocks.push(ChargeBlock {
                    q_left: blk.q_left,
                    phys: blk.phys,
                    rows: blk.rows,
                    cols: rank,
                    data,
                });
            }
        }
        right[k - 1] = SiteBlocks {
            blocks: prev_blocks,
        };
        right[k - 1].sort();
    }
}

/// Site-outer, shot-batch inner BLAS-3 conditional Born sampler directly over
/// right-canonical block-sparse symmetry tensors `right`, grouping shots by active
/// charge sector at each site and preserving per-shot `(seed, shot + 2)` determinism.
pub(super) fn sample_blocks_batched_generic<Q, S>(
    right: &[SiteBlocks<Q>],
    step: &S,
    site_to_logical: &[usize],
    samples: &mut crate::backend::BasisSamples,
    seed: u64,
) -> Result<()>
where
    Q: Copy + Ord + Default + Send + Sync,
    S: ChargeStep<Q>,
{
    use rand::{RngExt, SeedableRng};
    use rand_chacha::ChaCha8Rng;

    let n = right.len();
    let num_shots = samples.num_shots();
    if n == 0 || num_shots == 0 {
        return Ok(());
    }

    // Validate site 0 total Born weight before launching parallel batches.
    let w0: f64 = right[0]
        .get(Q::default(), 0)
        .map_or(0.0, |b| b.data.iter().map(Complex64::norm_sqr).sum());
    let w1: f64 = right[0]
        .get(Q::default(), 1)
        .map_or(0.0, |b| b.data.iter().map(Complex64::norm_sqr).sum());
    require_weight([w0, w1])?;

    let max_sector_bond = right
        .iter()
        .flat_map(|s| s.blocks.iter())
        .map(|b| b.rows.max(b.cols))
        .max()
        .unwrap_or(1)
        .max(1);
    let batch_size = crate::backend::mps::sampling_batch_size(num_shots, max_sector_bond);
    let words_per_shot = samples.words_per_shot();
    let batch_words_len = batch_size * words_per_shot;

    struct BatchScratch<Q> {
        left_vecs: Vec<Complex64>,
        next_left_vecs: Vec<Complex64>,
        group_left: Vec<Complex64>,
        w0: Vec<Complex64>,
        w1: Vec<Complex64>,
        charges: Vec<Q>,
        order: Vec<usize>,
        rngs: Vec<ChaCha8Rng>,
    }

    let make_scratch = || BatchScratch {
        left_vecs: Vec::with_capacity(batch_size * max_sector_bond),
        next_left_vecs: Vec::with_capacity(batch_size * max_sector_bond),
        group_left: Vec::with_capacity(batch_size * max_sector_bond),
        w0: Vec::with_capacity(batch_size * max_sector_bond),
        w1: Vec::with_capacity(batch_size * max_sector_bond),
        charges: Vec::with_capacity(batch_size),
        order: Vec::with_capacity(batch_size),
        rngs: Vec::with_capacity(batch_size),
    };

    let sample_batch = |batch_idx: usize, batch_words: &mut [u64], sc: &mut BatchScratch<Q>| {
        let b_len = batch_words.len() / words_per_shot;
        let batch_start = batch_idx * batch_size;
        let stride = max_sector_bond;

        sc.rngs.clear();
        for r in 0..b_len {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            rng.set_stream((batch_start + r) as u64 + 2);
            sc.rngs.push(rng);
        }
        sc.charges.clear();
        sc.charges.resize(b_len, Q::default());
        sc.order.clear();
        sc.order.extend(0..b_len);
        sc.left_vecs.resize(b_len * stride, ZERO);
        sc.next_left_vecs.resize(b_len * stride, ZERO);
        for r in 0..b_len {
            sc.left_vecs[r * stride] = ONE;
        }

        for (site_idx, site_blocks) in right.iter().enumerate() {
            sc.order.sort_unstable_by_key(|&r| sc.charges[r]);
            let qubit = site_to_logical[site_idx];
            let q_word = qubit / 64;
            let q_mask = 1u64 << (qubit % 64);

            let mut run_start = 0usize;
            while run_start < b_len {
                let q = sc.charges[sc.order[run_start]];
                let mut run_end = run_start + 1;
                while run_end < b_len && sc.charges[sc.order[run_end]] == q {
                    run_end += 1;
                }
                let g_len = run_end - run_start;
                let group_shots = &sc.order[run_start..run_end];

                let b0 = site_blocks.get(q, 0);
                let b1 = site_blocks.get(q, 1);
                let d_l = b0
                    .map(|b| b.rows)
                    .or_else(|| b1.map(|b| b.rows))
                    .unwrap_or(0);
                if d_l == 0 {
                    run_start = run_end;
                    continue;
                }

                sc.group_left.resize(g_len * d_l, ZERO);
                for (idx, &r) in group_shots.iter().enumerate() {
                    sc.group_left[idx * d_l..(idx + 1) * d_l]
                        .copy_from_slice(&sc.left_vecs[r * stride..r * stride + d_l]);
                }

                if let Some(blk0) = b0 {
                    sc.w0.resize(g_len * blk0.cols, ZERO);
                    gemm_nn_seq(
                        &mut sc.w0[..g_len * blk0.cols],
                        &sc.group_left[..g_len * d_l],
                        &blk0.data,
                        g_len,
                        d_l,
                        blk0.cols,
                    );
                }
                if let Some(blk1) = b1 {
                    sc.w1.resize(g_len * blk1.cols, ZERO);
                    gemm_nn_seq(
                        &mut sc.w1[..g_len * blk1.cols],
                        &sc.group_left[..g_len * d_l],
                        &blk1.data,
                        g_len,
                        d_l,
                        blk1.cols,
                    );
                }

                for (idx, &r) in group_shots.iter().enumerate() {
                    let p0 = b0.map_or(0.0, |blk0| {
                        sc.w0[idx * blk0.cols..(idx + 1) * blk0.cols]
                            .iter()
                            .map(Complex64::norm_sqr)
                            .sum()
                    });
                    let p1 = b1.map_or(0.0, |blk1| {
                        sc.w1[idx * blk1.cols..(idx + 1) * blk1.cols]
                            .iter()
                            .map(Complex64::norm_sqr)
                            .sum()
                    });
                    let total = p0 + p1;
                    let prob_one = if total > 0.0 {
                        (p1 / total).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let outcome = usize::from(sc.rngs[r].random::<f64>() < prob_one);
                    if outcome == 1 {
                        batch_words[r * words_per_shot + q_word] |= q_mask;
                    }
                    sc.charges[r] = step.q_right(site_idx, q, outcome as u8);
                    let chosen_p = if outcome == 0 { p0 } else { p1 };
                    let scale = 1.0 / chosen_p.max(crate::backend::NORM_CLAMP_MIN).sqrt();
                    let chosen_blk = if outcome == 0 { b0 } else { b1 };
                    if let Some(blk) = chosen_blk {
                        let br = blk.cols;
                        let src = if outcome == 0 {
                            &sc.w0[idx * br..(idx + 1) * br]
                        } else {
                            &sc.w1[idx * br..(idx + 1) * br]
                        };
                        let dst = &mut sc.next_left_vecs[r * stride..r * stride + br];
                        for (d, &val) in dst.iter_mut().zip(src) {
                            *d = val * scale;
                        }
                    }
                }
                run_start = run_end;
            }
            std::mem::swap(&mut sc.left_vecs, &mut sc.next_left_vecs);
        }
    };

    #[cfg(feature = "parallel")]
    if num_shots >= crate::backend::mps::MIN_SHOTS_FOR_PAR && num_shots > batch_size {
        samples
            .words_mut()
            .par_chunks_mut(batch_words_len)
            .enumerate()
            .for_each_init(make_scratch, |sc, (batch_idx, batch_words)| {
                sample_batch(batch_idx, batch_words, sc);
            });
        return Ok(());
    }

    let mut sc = make_scratch();
    for (batch_idx, batch_words) in samples.words_mut().chunks_mut(batch_words_len).enumerate() {
        sample_batch(batch_idx, batch_words, &mut sc);
    }
    Ok(())
}

pub(super) fn right_canonicalize_u1_blocks(right: &mut [SiteBlocks<u16>]) {
    right_canonicalize_blocks_generic(right, &U1ChargeStep);
}

pub(super) fn sample_u1_blocks_batched(
    right: &[SiteBlocks<u16>],
    site_to_logical: &[usize],
    samples: &mut crate::backend::BasisSamples,
    seed: u64,
) -> Result<()> {
    sample_blocks_batched_generic(right, &U1ChargeStep, site_to_logical, samples, seed)
}
