//! Block-sparse exact recanonicalization and dense site export for symmetry TEBD.

use num_complex::Complex64;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::RECANON_NORM_FLOOR;
use super::tebd::{
    BondLambda, ChargeBlock, ChargeStep, LayerReport, SiteBlocks, U1WorkerScratch,
    dispatch_dynamic, svd_small_or_ws,
};
use crate::backend::gemm::{gemm_col_adj_row_seq, gemm_nn_seq};
#[cfg(feature = "parallel")]
use crate::backend::mps::svd::absorb_upper_right_seq;
use crate::backend::mps::svd::scratch_slice;
use crate::backend::mps::{MpsBackend, ONE, SiteTensor, ZERO, require_weight};
use crate::error::Result;
use crate::limits::ResolvedLimits;

impl MpsBackend {
    pub(super) fn run_symmetry_layers<M, L, FApply, FRecanon>(
        &mut self,
        mps: &mut M,
        layers: &[L],
        workspaces: &mut [U1WorkerScratch],
        mut apply_layer: FApply,
        mut recanon: FRecanon,
    ) -> Result<bool>
    where
        FApply: FnMut(
            &mut M,
            &L,
            usize,
            f64,
            u128,
            &ResolvedLimits,
            &mut [U1WorkerScratch],
        ) -> Result<LayerReport>,
        FRecanon: FnMut(&mut M, &mut [U1WorkerScratch]) -> Result<()>,
    {
        let num_layers = layers.len();
        let mut base_angle = self.truncation_angle;
        let mut cum_delta = 0.0f64;
        let mut gram_evd_since_recanon = false;

        for (layer_idx, layer) in layers.iter().enumerate() {
            let report = apply_layer(
                mps,
                layer,
                self.max_bond_dim,
                self.svd_epsilon,
                self.workspace_cap,
                &self.limits,
                workspaces,
            )?;
            self.bond_high_water = self.bond_high_water.max(report.peak_bond);
            gram_evd_since_recanon |= report.used_gram_evd;
            if report.sum_rel_d > 0.0 || report.sum_abs_delta > 0.0 {
                self.truncation_discarded += report.sum_rel_d;
                cum_delta += report.sum_abs_delta;
                self.truncation_angle = base_angle + cum_delta.clamp(0.0, 1.0).asin();
                self.check_min_fidelity()?;
            }
            if report.min_bond_norm < RECANON_NORM_FLOOR && layer_idx + 1 < num_layers {
                recanon(mps, workspaces)?;
                base_angle = self.truncation_angle;
                cum_delta = 0.0;
                gram_evd_since_recanon = false;
            }
        }
        Ok(cum_delta == 0.0 && !gram_evd_since_recanon)
    }
}

/// Restore exact left and right isometries, `Lambda[k] B[k] = A[k] Lambda[k+1]`
/// coupling, and unit norm without `Lambda` inversion.
pub(super) fn recanonicalize_exact_generic<Q, S>(
    n: usize,
    left: &mut Vec<SiteBlocks<Q>>,
    right: &mut Vec<SiteBlocks<Q>>,
    lambda: &mut [BondLambda<Q>],
    step: &S,
    workspaces: &mut [U1WorkerScratch],
) -> Result<()>
where
    Q: Copy + Ord + Default + Send + Sync,
    S: ChargeStep<Q>,
{
    if n <= 1 {
        return Ok(());
    }

    // Pass 1: left to right block-sparse thin QR on `left[0..n - 1]`.
    let mut cur_left = std::mem::take(left);
    let mut q_sites: Vec<SiteBlocks<Q>> = Vec::with_capacity(n - 1);

    for k in 0..n - 1 {
        let site_k = &cur_left[k];
        let mut right_qs: Vec<Q> = site_k
            .blocks
            .iter()
            .map(|b| step.q_right(k, b.q_left, b.phys))
            .collect();
        right_qs.sort_unstable();
        right_qs.dedup();

        struct QrSectorOut<Q> {
            q_r: Q,
            q_blocks: Vec<ChargeBlock<Q>>,
            r_mat: Vec<Complex64>,
            rank: usize,
            cols: usize,
            r_is_chol_lower: bool,
        }

        impl<Q: Default> Default for QrSectorOut<Q> {
            fn default() -> Self {
                Self {
                    q_r: Q::default(),
                    q_blocks: Vec::new(),
                    r_mat: Vec::new(),
                    rank: 0,
                    cols: 0,
                    r_is_chol_lower: false,
                }
            }
        }

        let qr_slots: Vec<std::sync::Mutex<Option<QrSectorOut<Q>>>> = right_qs
            .iter()
            .map(|_| std::sync::Mutex::new(None))
            .collect();

        dispatch_dynamic(right_qs.len(), workspaces, |idx, ws| {
            let q_r = right_qs[idx];
            let q_l1_opt = step.q_left_for_one(k, q_r);
            let b0 = site_k.get(q_r, 0);
            let b1 = q_l1_opt.and_then(|ql| site_k.get(ql, 1));
            let d_l0 = b0.map_or(0, |b| b.rows);
            let d_l1 = b1.map_or(0, |b| b.rows);
            let cols = b0
                .map(|b| b.cols)
                .or_else(|| b1.map(|b| b.cols))
                .unwrap_or(0);
            let rows = d_l0 + d_l1;
            if rows == 0 || cols == 0 {
                *qr_slots[idx].lock().unwrap() = Some(QrSectorOut::default());
                return;
            }

            #[cfg(feature = "parallel")]
            let used_chol = if rows >= cols && rows * cols >= 4096 {
                let row_mat = scratch_slice(&mut ws.x_row, rows * cols);
                if let Some(b) = b0 {
                    row_mat[..d_l0 * cols].copy_from_slice(&b.data[..d_l0 * cols]);
                }
                if let Some(b) = b1 {
                    row_mat[d_l0 * cols..rows * cols].copy_from_slice(&b.data[..d_l1 * cols]);
                }
                ws.qr
                    .try_cholesky_qr_right_seq(&ws.x_row[..rows * cols], rows, cols)
            } else {
                false
            };
            #[cfg(not(feature = "parallel"))]
            let used_chol = false;

            if used_chol {
                let mut q_blocks = Vec::with_capacity(2);
                if d_l0 > 0 {
                    q_blocks.push(ChargeBlock {
                        q_left: q_r,
                        phys: 0,
                        rows: d_l0,
                        cols,
                        data: ws.qr.q[..d_l0 * cols].to_vec(),
                    });
                }
                if d_l1 > 0 {
                    let q_l1 = q_l1_opt.expect("q_l1 present when d_l1 > 0");
                    q_blocks.push(ChargeBlock {
                        q_left: q_l1,
                        phys: 1,
                        rows: d_l1,
                        cols,
                        data: ws.qr.q[d_l0 * cols..rows * cols].to_vec(),
                    });
                }
                let r_mat = ws.qr.r[..cols * cols].to_vec();
                *qr_slots[idx].lock().unwrap() = Some(QrSectorOut {
                    q_r,
                    q_blocks,
                    r_mat,
                    rank: cols,
                    cols,
                    r_is_chol_lower: true,
                });
                return;
            }

            let mat = scratch_slice(&mut ws.theta_col, rows * cols);
            for c in 0..cols {
                let base = c * rows;
                if let Some(b) = b0 {
                    for r0 in 0..d_l0 {
                        mat[base + r0] = b.data[r0 * cols + c];
                    }
                }
                if let Some(b) = b1 {
                    for r1 in 0..d_l1 {
                        mat[base + d_l0 + r1] = b.data[r1 * cols + c];
                    }
                }
            }
            ws.qr
                .factorize_seq(&ws.theta_col[..rows * cols], rows, cols);
            let rank = ws.qr.rank;
            if rank == 0 {
                *qr_slots[idx].lock().unwrap() = Some(QrSectorOut::default());
                return;
            }
            let mut q_blocks = Vec::with_capacity(2);
            if d_l0 > 0 {
                let mut data = vec![ZERO; d_l0 * rank];
                for r0 in 0..d_l0 {
                    for c in 0..rank {
                        data[r0 * rank + c] = ws.qr.q[c * rows + r0];
                    }
                }
                q_blocks.push(ChargeBlock {
                    q_left: q_r,
                    phys: 0,
                    rows: d_l0,
                    cols: rank,
                    data,
                });
            }
            if d_l1 > 0 {
                let q_l1 = q_l1_opt.expect("q_l1 present when d_l1 > 0");
                let mut data = vec![ZERO; d_l1 * rank];
                for r1 in 0..d_l1 {
                    for c in 0..rank {
                        data[r1 * rank + c] = ws.qr.q[c * rows + d_l0 + r1];
                    }
                }
                q_blocks.push(ChargeBlock {
                    q_left: q_l1,
                    phys: 1,
                    rows: d_l1,
                    cols: rank,
                    data,
                });
            }
            let r_mat = ws.qr.r[..rank * cols].to_vec();
            *qr_slots[idx].lock().unwrap() = Some(QrSectorOut {
                q_r,
                q_blocks,
                r_mat,
                rank,
                cols,
                r_is_chol_lower: false,
            });
        });

        let mut q_site = SiteBlocks::default();
        let mut r_map: Vec<(Q, usize, usize, Vec<Complex64>, bool)> = Vec::new();
        for slot in qr_slots {
            let out = slot.into_inner().unwrap().unwrap();
            if out.rank == 0 {
                continue;
            }
            q_site.blocks.extend(out.q_blocks);
            r_map.push((out.q_r, out.rank, out.cols, out.r_mat, out.r_is_chol_lower));
        }
        q_site.sort();
        r_map.sort_unstable_by_key(|&(q, _, _, _, _)| q);
        q_sites.push(q_site);

        // Absorb R into cur_left[k + 1].
        let mut next_blocks = Vec::with_capacity(cur_left[k + 1].blocks.len());
        for blk in &cur_left[k + 1].blocks {
            if let Ok(pos) = r_map.binary_search_by_key(&blk.q_left, |&(q, _, _, _, _)| q) {
                let (_, rank, r_cols, ref r_mat, r_is_chol_lower) = r_map[pos];
                debug_assert_eq!(r_cols, blk.rows);
                let mut data = vec![ZERO; rank * blk.cols];
                #[cfg(feature = "parallel")]
                if r_is_chol_lower {
                    absorb_upper_right_seq(&mut data, r_mat, &blk.data, rank, blk.cols);
                } else {
                    gemm_nn_seq(&mut data, r_mat, &blk.data, rank, r_cols, blk.cols);
                }
                #[cfg(not(feature = "parallel"))]
                {
                    let _ = r_is_chol_lower;
                    gemm_nn_seq(&mut data, r_mat, &blk.data, rank, r_cols, blk.cols);
                }
                next_blocks.push(ChargeBlock {
                    q_left: blk.q_left,
                    phys: blk.phys,
                    rows: rank,
                    cols: blk.cols,
                    data,
                });
            }
        }
        cur_left[k + 1] = SiteBlocks {
            blocks: next_blocks,
        };
        cur_left[k + 1].sort();
    }

    // Normalize center at site `n - 1`.
    let mut center_k = std::mem::take(&mut cur_left[n - 1]);
    let norm_sq: f64 = center_k
        .blocks
        .iter()
        .flat_map(|b| b.data.iter())
        .map(Complex64::norm_sqr)
        .sum();
    require_weight([norm_sq, 0.0])?;
    let inv_norm = 1.0 / norm_sq.sqrt();
    for blk in &mut center_k.blocks {
        for z in &mut blk.data {
            *z *= inv_norm;
        }
    }

    // Pass 2: right to left exact block-sparse SVD (`k = n - 1` down to `1`).
    let mut new_left: Vec<SiteBlocks<Q>> = (0..n).map(|_| SiteBlocks::default()).collect();
    let mut new_right: Vec<SiteBlocks<Q>> = (0..n).map(|_| SiteBlocks::default()).collect();
    let mut u_map: Vec<(Q, usize, usize, Vec<Complex64>)> = Vec::new();

    for k in (1..n).rev() {
        let m_k_opt = if k < n - 1 {
            let mut m_blocks = Vec::with_capacity(q_sites[k].blocks.len());
            let mut c_blocks = Vec::with_capacity(q_sites[k].blocks.len());
            for blk in &q_sites[k].blocks {
                let q_r = step.q_right(k, blk.q_left, blk.phys);
                let Ok(pos) = u_map.binary_search_by_key(&q_r, |&(q, _, _, _)| q) else {
                    continue;
                };
                let (_, u_rows, u_cols, ref u_col) = u_map[pos];
                debug_assert_eq!(blk.cols, u_rows);
                let mut m_data = vec![ZERO; blk.rows * u_cols];
                let u_row = scratch_slice(&mut workspaces[0].x_row, u_rows * u_cols);
                for r in 0..u_rows {
                    for c in 0..u_cols {
                        u_row[r * u_cols + c] = u_col[c * u_rows + r];
                    }
                }
                gemm_nn_seq(&mut m_data, &blk.data, u_row, blk.rows, u_rows, u_cols);
                let lam_r = lambda[k + 1]
                    .get(q_r)
                    .expect("lambda sector present for active u_map sector");
                let mut c_data = m_data.clone();
                for row in c_data.chunks_exact_mut(u_cols) {
                    for (val, &s) in row.iter_mut().zip(lam_r) {
                        *val *= s;
                    }
                }
                m_blocks.push(ChargeBlock {
                    q_left: blk.q_left,
                    phys: blk.phys,
                    rows: blk.rows,
                    cols: u_cols,
                    data: m_data,
                });
                c_blocks.push(ChargeBlock {
                    q_left: blk.q_left,
                    phys: blk.phys,
                    rows: blk.rows,
                    cols: u_cols,
                    data: c_data,
                });
            }
            let mut m_site = SiteBlocks { blocks: m_blocks };
            m_site.sort();
            center_k = SiteBlocks { blocks: c_blocks };
            center_k.sort();
            Some(m_site)
        } else {
            None
        };

        let mut left_qs: Vec<Q> = center_k.blocks.iter().map(|b| b.q_left).collect();
        left_qs.sort_unstable();
        left_qs.dedup();

        #[derive(Default)]
        struct SvdSiteOut<Q> {
            q_l: Q,
            d_l: usize,
            d_r0: usize,
            d_r1: usize,
            u_col: Vec<Complex64>,
            s: Vec<f64>,
            vt: Vec<Complex64>,
        }

        let svd_slots: Vec<std::sync::Mutex<Option<SvdSiteOut<Q>>>> = left_qs
            .iter()
            .map(|_| std::sync::Mutex::new(None))
            .collect();

        dispatch_dynamic(left_qs.len(), workspaces, |idx, ws| {
            let q_l = left_qs[idx];
            let c0 = center_k.get(q_l, 0);
            let c1 = center_k.get(q_l, 1);
            let d_l = c0
                .map(|b| b.rows)
                .or_else(|| c1.map(|b| b.rows))
                .unwrap_or(0);
            let d_r0 = c0.map_or(0, |b| b.cols);
            let d_r1 = c1.map_or(0, |b| b.cols);
            let cols = d_r0 + d_r1;
            if d_l == 0 || cols == 0 {
                *svd_slots[idx].lock().unwrap() = Some(SvdSiteOut::default());
                return;
            }
            let mat = scratch_slice(&mut ws.theta_col, d_l * cols);
            if let Some(b) = c0 {
                for c in 0..d_r0 {
                    let base = c * d_l;
                    for r in 0..d_l {
                        mat[base + r] = b.data[r * d_r0 + c];
                    }
                }
            }
            if let Some(b) = c1 {
                for c in 0..d_r1 {
                    let base = (d_r0 + c) * d_l;
                    for r in 0..d_l {
                        mat[base + r] = b.data[r * d_r1 + c];
                    }
                }
            }
            let (u_col, s, vt, _) = svd_small_or_ws(d_l, cols, 0.0, d_l.min(cols), ws);
            *svd_slots[idx].lock().unwrap() = Some(SvdSiteOut {
                q_l,
                d_l,
                d_r0,
                d_r1,
                u_col,
                s,
                vt,
            });
        });

        let outs: Vec<SvdSiteOut<Q>> = svd_slots
            .into_iter()
            .map(|m| m.into_inner().unwrap().unwrap())
            .collect();

        let mut kept_counts = vec![0usize; outs.len()];
        let mut total_kept = 0usize;
        let mut best_global = (0usize, -1.0f64);
        for (i, o) in outs.iter().enumerate() {
            if let Some(&first_s) = o.s.first()
                && first_s > best_global.1
            {
                best_global = (i, first_s);
            }
            let r = o.s.iter().take_while(|&&sv| sv > 0.0).count();
            kept_counts[i] = r;
            total_kept += r;
        }
        if total_kept == 0 && !outs.is_empty() && !outs[best_global.0].s.is_empty() {
            kept_counts[best_global.0] = 1;
        }

        let mut lam_sectors = Vec::new();
        let mut next_u_map = Vec::new();
        let mut r_site = SiteBlocks::default();
        let mut l_site = SiteBlocks::default();

        for (i, o) in outs.into_iter().enumerate() {
            let r = kept_counts[i];
            if r == 0 {
                continue;
            }
            let cols = o.d_r0 + o.d_r1;
            lam_sectors.push((o.q_l, o.s[..r].to_vec()));

            if o.d_r0 > 0 {
                let mut data = vec![ZERO; r * o.d_r0];
                for c in 0..r {
                    data[c * o.d_r0..(c + 1) * o.d_r0]
                        .copy_from_slice(&o.vt[c * cols..c * cols + o.d_r0]);
                }
                r_site.blocks.push(ChargeBlock {
                    q_left: o.q_l,
                    phys: 0,
                    rows: r,
                    cols: o.d_r0,
                    data,
                });
            }
            if o.d_r1 > 0 {
                let mut data = vec![ZERO; r * o.d_r1];
                for c in 0..r {
                    data[c * o.d_r1..(c + 1) * o.d_r1]
                        .copy_from_slice(&o.vt[c * cols + o.d_r0..c * cols + cols]);
                }
                r_site.blocks.push(ChargeBlock {
                    q_left: o.q_l,
                    phys: 1,
                    rows: r,
                    cols: o.d_r1,
                    data,
                });
            }

            if let Some(ref m_site) = m_k_opt {
                for phys in 0..=1u8 {
                    if let Some(mb) = m_site.get(o.q_l, phys) {
                        let mut data = vec![ZERO; r * mb.cols];
                        gemm_col_adj_row_seq(
                            &mut data,
                            &o.u_col[..o.d_l * r],
                            &mb.data,
                            o.d_l,
                            r,
                            mb.cols,
                        );
                        l_site.blocks.push(ChargeBlock {
                            q_left: o.q_l,
                            phys,
                            rows: r,
                            cols: mb.cols,
                            data,
                        });
                    }
                }
            } else {
                // k == n - 1: left[n - 1] = S * Vt.
                if o.d_r0 > 0 {
                    let mut data = vec![ZERO; r * o.d_r0];
                    for c in 0..r {
                        let sc = o.s[c];
                        for j in 0..o.d_r0 {
                            data[c * o.d_r0 + j] = o.vt[c * cols + j] * sc;
                        }
                    }
                    l_site.blocks.push(ChargeBlock {
                        q_left: o.q_l,
                        phys: 0,
                        rows: r,
                        cols: o.d_r0,
                        data,
                    });
                }
                if o.d_r1 > 0 {
                    let mut data = vec![ZERO; r * o.d_r1];
                    for c in 0..r {
                        let sc = o.s[c];
                        for j in 0..o.d_r1 {
                            data[c * o.d_r1 + j] = o.vt[c * cols + o.d_r0 + j] * sc;
                        }
                    }
                    l_site.blocks.push(ChargeBlock {
                        q_left: o.q_l,
                        phys: 1,
                        rows: r,
                        cols: o.d_r1,
                        data,
                    });
                }
            }

            next_u_map.push((o.q_l, o.d_l, r, o.u_col[..o.d_l * r].to_vec()));
        }

        lam_sectors.sort_unstable_by_key(|&(q, _)| q);
        next_u_map.sort_unstable_by_key(|&(q, _, _, _)| q);
        r_site.sort();
        l_site.sort();

        lambda[k] = BondLambda {
            sectors: lam_sectors,
        };
        new_right[k] = r_site;
        new_left[k] = l_site;
        u_map = next_u_map;
    }

    // Site 0: left[0] = Q_0 * u_map, right[0] = left[0] * lambda[1].
    let mut l0 = SiteBlocks::default();
    let mut r0 = SiteBlocks::default();
    let m_buf = &mut workspaces[0].x_row;
    for blk in &q_sites[0].blocks {
        let q_r = step.q_right(0, blk.q_left, blk.phys);
        let Ok(pos) = u_map.binary_search_by_key(&q_r, |&(q, _, _, _)| q) else {
            continue;
        };
        let (_, u_rows, u_cols, ref u_col) = u_map[pos];
        debug_assert_eq!(blk.cols, u_rows);
        let u_row = scratch_slice(m_buf, u_rows * u_cols);
        for r in 0..u_rows {
            for c in 0..u_cols {
                u_row[r * u_cols + c] = u_col[c * u_rows + r];
            }
        }
        let mut l_data = vec![ZERO; blk.rows * u_cols];
        gemm_nn_seq(&mut l_data, &blk.data, u_row, blk.rows, u_rows, u_cols);
        let lam_r = lambda[1]
            .get(q_r)
            .expect("lambda[1] sector present for active u_map sector");
        let mut r_data = l_data.clone();
        for row in r_data.chunks_exact_mut(u_cols) {
            for (val, &s) in row.iter_mut().zip(lam_r) {
                *val *= s;
            }
        }
        l0.blocks.push(ChargeBlock {
            q_left: blk.q_left,
            phys: blk.phys,
            rows: blk.rows,
            cols: u_cols,
            data: l_data,
        });
        r0.blocks.push(ChargeBlock {
            q_left: blk.q_left,
            phys: blk.phys,
            rows: blk.rows,
            cols: u_cols,
            data: r_data,
        });
    }
    l0.sort();
    r0.sort();
    new_left[0] = l0;
    new_right[0] = r0;

    *left = new_left;
    *right = new_right;
    Ok(())
}

/// Materialize a block-sparse MPS into dense `SiteTensor`s, folding `global_phase` into
/// site 0 and applying any per-site trailing 1q unitary.
#[allow(clippy::too_many_arguments)]
pub(super) fn to_dense_sites_generic<Q, S>(
    n: usize,
    left: &[SiteBlocks<Q>],
    lambda: &[BondLambda<Q>],
    two_sector_right: bool,
    step: &S,
    global_phase: Complex64,
    post_1q: Option<&[Option<[[Complex64; 2]; 2]>]>,
    workspace_cap: u128,
    limits: &ResolvedLimits,
    context: &str,
) -> Result<Vec<SiteTensor>>
where
    Q: Copy + Ord + Send + Sync,
    S: ChargeStep<Q>,
{
    let mut offsets: Vec<Vec<(Q, usize)>> = Vec::with_capacity(n + 1);
    let mut bond_dims: Vec<usize> = Vec::with_capacity(n + 1);
    for (bond_idx, bond) in lambda.iter().enumerate() {
        if bond_idx == n && two_sector_right {
            let mut map = Vec::with_capacity(bond.sectors.len());
            for &(q, _) in &bond.sectors {
                map.push((q, 0));
            }
            offsets.push(map);
            bond_dims.push(usize::from(!bond.sectors.is_empty()));
        } else {
            let mut off = 0usize;
            let mut map = Vec::with_capacity(bond.sectors.len());
            for &(q, ref s) in &bond.sectors {
                map.push((q, off));
                off += s.len();
            }
            offsets.push(map);
            bond_dims.push(off);
        }
    }

    if bond_dims.contains(&0) {
        require_weight([0.0, 0.0])?;
    }

    let mut total_elems = 0u128;
    for k in 0..n {
        total_elems =
            total_elems.saturating_add(2u128 * bond_dims[k] as u128 * bond_dims[k + 1] as u128);
    }
    if total_elems > workspace_cap {
        return Err(crate::backend::workspace_allocation_error(
            "mps",
            context,
            total_elems,
            limits,
        ));
    }

    let build_site = |k: usize| -> SiteTensor {
        let bl = bond_dims[k];
        let br = bond_dims[k + 1];
        let mut data = vec![ZERO; bl * 2 * br];
        let off_l = &offsets[k];
        let off_r = &offsets[k + 1];
        let phase = if k == 0 { global_phase } else { ONE };
        for blk in &left[k].blocks {
            let q_r = step.q_right(k, blk.q_left, blk.phys);
            let Ok(pl) = off_l.binary_search_by_key(&blk.q_left, |&(q, _)| q) else {
                continue;
            };
            let Ok(pr) = off_r.binary_search_by_key(&q_r, |&(q, _)| q) else {
                continue;
            };
            let base_l = off_l[pl].1;
            let base_r = off_r[pr].1;
            let phys = usize::from(blk.phys);
            for a in 0..blk.rows {
                let dst_off = (base_l + a) * (2 * br) + phys * br + base_r;
                let src_off = a * blk.cols;
                if phase == ONE {
                    data[dst_off..dst_off + blk.cols]
                        .copy_from_slice(&blk.data[src_off..src_off + blk.cols]);
                } else {
                    for b in 0..blk.cols {
                        data[dst_off + b] = blk.data[src_off + b] * phase;
                    }
                }
            }
        }
        if let Some(u) = post_1q.and_then(|slice| slice[k]) {
            let u00 = u[0][0];
            let u01 = u[0][1];
            let u10 = u[1][0];
            let u11 = u[1][1];
            for alpha in 0..bl {
                let base = alpha * (2 * br);
                for beta in 0..br {
                    let v0 = data[base + beta];
                    let v1 = data[base + br + beta];
                    data[base + beta] = u00 * v0 + u01 * v1;
                    data[base + br + beta] = u10 * v0 + u11 * v1;
                }
            }
        }
        SiteTensor {
            bond_left: bl,
            bond_right: br,
            data,
        }
    };

    #[cfg(feature = "parallel")]
    let sites: Vec<SiteTensor> = if n >= 16 && total_elems >= 1 << 16 {
        (0..n).into_par_iter().map(build_site).collect()
    } else {
        (0..n).map(build_site).collect()
    };
    #[cfg(not(feature = "parallel"))]
    let sites: Vec<SiteTensor> = (0..n).map(build_site).collect();

    Ok(sites)
}
