//! Complex boundary-MPS contraction engine with log-norm tracking.

use num_complex::Complex64;

use crate::backend::mps::{SvdWorkspace, ThinQr, svd_with_workspace};

pub(super) const ZERO: Complex64 = Complex64::new(0.0, 0.0);
pub(super) const ONE: Complex64 = Complex64::new(1.0, 0.0);

#[derive(Default)]
pub(super) struct BmpsWorkspace {
    svd: SvdWorkspace,
    qr: ThinQr,
    mat: Vec<Complex64>,
}

#[derive(Clone)]
struct BmpsSite {
    bl: usize,
    phys: usize,
    br: usize,
    data: Vec<Complex64>,
}

pub(super) struct Bmps {
    sites: Vec<BmpsSite>,
    log_norm: f64,
}

impl Bmps {
    pub(super) fn uniform(phys_dims: &[usize]) -> Self {
        let sites = phys_dims
            .iter()
            .map(|&p| BmpsSite {
                bl: 1,
                phys: p,
                br: 1,
                data: vec![ONE; p],
            })
            .collect();
        Self {
            sites,
            log_norm: 0.0,
        }
    }

    pub(super) fn expand_site(&mut self, i: usize, new_phys: usize) {
        if new_phys == 1 {
            return;
        }
        let s = &self.sites[i];
        let old_p = s.phys;
        let comb_p = old_p * new_phys;
        let mut out = vec![ZERO; s.bl * comb_p * s.br];
        for a in 0..s.bl {
            for os in 0..old_p {
                let src_off = (a * old_p + os) * s.br;
                for ns in 0..new_phys {
                    let dst_off = (a * comb_p + os * new_phys + ns) * s.br;
                    out[dst_off..(dst_off + s.br)]
                        .copy_from_slice(&s.data[src_off..(src_off + s.br)]);
                }
            }
        }
        self.sites[i] = BmpsSite {
            bl: s.bl,
            phys: comb_p,
            br: s.br,
            data: out,
        };
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn apply_diag_2site_and_trace(
        &mut self,
        r: usize,
        old_p_r: usize,
        new_p_r: usize,
        old_p_r1: usize,
        new_p_r1: usize,
        trace_r1: bool,
        diag_w: &[Complex64],
        chi_max: usize,
        svd_cutoff: f64,
        ws: &mut BmpsWorkspace,
    ) {
        let bl = self.sites[r].bl;
        let bm = self.sites[r].br;
        let br = self.sites[r + 1].br;
        let p_r = self.sites[r].phys;
        let p_r1 = self.sites[r + 1].phys;
        debug_assert_eq!(p_r, old_p_r * new_p_r);
        debug_assert_eq!(p_r1, old_p_r1 * new_p_r1);

        let out_p_r = new_p_r;
        let out_p_r1 = if trace_r1 { new_p_r1 } else { p_r1 };
        let rows = bl * out_p_r;
        let cols = out_p_r1 * br;

        ws.mat.clear();
        ws.mat.resize(rows * cols, ZERO);
        let mat = &mut ws.mat;
        for a in 0..bl {
            for os_r in 0..old_p_r {
                for ns_r in 0..new_p_r {
                    let sr = os_r * new_p_r + ns_r;
                    let row = a * out_p_r + ns_r;
                    let l_off = (a * p_r + sr) * bm;
                    for m in 0..bm {
                        let lv = self.sites[r].data[l_off + m];
                        if lv == ZERO {
                            continue;
                        }
                        for os_1 in 0..old_p_r1 {
                            for ns_1 in 0..new_p_r1 {
                                let sr1 = os_1 * new_p_r1 + ns_1;
                                let w = diag_w[sr * p_r1 + sr1];
                                if w == ZERO {
                                    continue;
                                }
                                let lvw = lv * w;
                                let out_s1 = if trace_r1 { ns_1 } else { sr1 };
                                let r_off = (m * p_r1 + sr1) * br;
                                let col_base = out_s1 * br;
                                for b in 0..br {
                                    let col = col_base + b;
                                    mat[col * rows + row] +=
                                        lvw * self.sites[r + 1].data[r_off + b];
                                }
                            }
                        }
                    }
                }
            }
        }

        svd_with_workspace(&mut ws.svd, mat, rows, cols);
        let res = &ws.svd.result;
        let full_k = res.s.len();
        let norm = res.s.iter().map(|&sv| sv * sv).sum::<f64>().sqrt();
        if norm == 0.0 || !norm.is_finite() {
            self.sites[r] = BmpsSite {
                bl,
                phys: out_p_r,
                br: 1,
                data: vec![ZERO; bl * out_p_r],
            };
            self.sites[r + 1] = BmpsSite {
                bl: 1,
                phys: out_p_r1,
                br,
                data: vec![ZERO; out_p_r1 * br],
            };
            self.log_norm = f64::NEG_INFINITY;
            return;
        }
        self.log_norm += norm.ln();
        let inv_n = 1.0 / norm;

        let mut keep = full_k.min(chi_max);
        let mut disc = 0.0;
        while keep > 1 {
            let sv = res.s[keep - 1] * inv_n;
            if disc + sv * sv <= svd_cutoff {
                disc += sv * sv;
                keep -= 1;
            } else {
                break;
            }
        }
        keep = keep.max(1);

        let mut u_data = vec![ZERO; rows * keep];
        for rr in 0..rows {
            for kk in 0..keep {
                u_data[rr * keep + kk] = res.u[kk * rows + rr];
            }
        }
        let mut svh_data = vec![ZERO; keep * cols];
        for kk in 0..keep {
            let sv = res.s[kk] * inv_n;
            let src = kk * cols;
            let dst = kk * cols;
            for cc in 0..cols {
                svh_data[dst + cc] = res.vt[src + cc] * sv;
            }
        }

        self.sites[r] = BmpsSite {
            bl,
            phys: out_p_r,
            br: keep,
            data: u_data,
        };
        self.sites[r + 1] = BmpsSite {
            bl: keep,
            phys: out_p_r1,
            br,
            data: svh_data,
        };
    }

    pub(super) fn right_canonicalize(&mut self, ws: &mut BmpsWorkspace) {
        if !self.log_norm.is_finite() {
            return;
        }
        for i in (1..self.sites.len()).rev() {
            let s = &self.sites[i];
            let bl = s.bl;
            let cols = s.phys * s.br;
            ws.mat.clear();
            ws.mat.resize(cols * bl, ZERO);
            for r in 0..bl {
                for c in 0..cols {
                    ws.mat[r * cols + c] = s.data[r * cols + c].conj();
                }
            }
            ws.qr.factorize(&ws.mat, cols, bl);
            let k = ws.qr.rank;
            if k == 0 {
                self.log_norm = f64::NEG_INFINITY;
                return;
            }
            let mut qh_data = vec![ZERO; k * cols];
            for a in 0..k {
                for c in 0..cols {
                    qh_data[a * cols + c] = ws.qr.q[a * cols + c].conj();
                }
            }
            self.sites[i] = BmpsSite {
                bl: k,
                phys: s.phys,
                br: s.br,
                data: qh_data,
            };
            let prev = &self.sites[i - 1];
            let p_rows = prev.bl * prev.phys;
            let mut new_prev = vec![ZERO; p_rows * k];
            for rr in 0..p_rows {
                for m in 0..bl {
                    let pv = prev.data[rr * bl + m];
                    if pv == ZERO {
                        continue;
                    }
                    for a in 0..k {
                        new_prev[rr * k + a] += pv * ws.qr.r[a * bl + m].conj();
                    }
                }
            }
            self.sites[i - 1] = BmpsSite {
                bl: prev.bl,
                phys: prev.phys,
                br: k,
                data: new_prev,
            };
        }
    }

    pub(super) fn contract_all_ones(&self) -> Complex64 {
        if !self.log_norm.is_finite() {
            return ZERO;
        }
        let mut vec_l = vec![ONE];
        for s in &self.sites {
            let mut next = vec![ZERO; s.br];
            for (a, &va) in vec_l.iter().enumerate() {
                for p in 0..s.phys {
                    let off = (a * s.phys + p) * s.br;
                    for (dst, &sv) in next.iter_mut().zip(&s.data[off..off + s.br]) {
                        *dst += va * sv;
                    }
                }
            }
            vec_l = next;
        }
        vec_l[0] * self.log_norm.exp()
    }
}
