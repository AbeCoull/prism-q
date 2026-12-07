//! Exact Dicke-tensor simulator for twin-block wreath-product symmetries.

use std::collections::HashMap;

use num_complex::Complex64;
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::symmetry::{LayerOp, TwinBlockDecomposition};
use crate::error::{PrismError, ResourceKind, ResourceLimit, Result};
use crate::limits::LimitSource;

#[cfg(feature = "parallel")]
const PAR_MIN_LEN: usize = 4096;

/// Exact `(m+1) x (m+1)` matrix of `U^{\otimes m}` in the normalized Dicke basis `|k; m>`.
fn dicke_unitary_matrix(m: usize, u: [[Complex64; 2]; 2]) -> Vec<Complex64> {
    let mut prev = vec![Complex64::new(1.0, 0.0)];
    for cur_m in 1..=m {
        let dim = cur_m + 1;
        let prev_dim = cur_m;
        let mut cur = vec![Complex64::new(0.0, 0.0); dim * dim];
        let inv_m = 1.0 / cur_m as f64;
        for kp in 0..=cur_m {
            for k in 0..=cur_m {
                let mut sum = Complex64::new(0.0, 0.0);
                for sp in 0..=1usize {
                    if sp > kp || kp - sp > cur_m - 1 {
                        continue;
                    }
                    let cp = if sp == 0 { cur_m - kp } else { kp };
                    for s in 0..=1usize {
                        if s > k || k - s > cur_m - 1 {
                            continue;
                        }
                        let c = if s == 0 { cur_m - k } else { k };
                        let weight = ((cp * c) as f64).sqrt() * inv_m;
                        let prev_val = prev[(kp - sp) * prev_dim + (k - s)];
                        sum += u[sp][s] * prev_val * weight;
                    }
                }
                cur[kp * dim + k] = sum;
            }
        }
        prev = cur;
    }
    prev
}

#[derive(Clone, Debug)]
pub(super) struct DickeEngine {
    num_qubits: usize,
    dims: Vec<usize>,
    strides: Vec<usize>,
    blocks: Vec<Vec<usize>>,
    block_of: Vec<usize>,
    amps: Vec<Complex64>,
}

impl DickeEngine {
    pub(super) fn run(
        num_qubits: usize,
        decomp: TwinBlockDecomposition,
        layers: &[LayerOp],
        max_dimension: usize,
    ) -> Result<Self> {
        let b_cnt = decomp.blocks.len();
        let dims: Vec<usize> = decomp.blocks.iter().map(|b| b.len() + 1).collect();
        let mut total = 1usize;
        for &d in &dims {
            total = total.checked_mul(d).ok_or_else(|| {
                PrismError::ResourceLimit(Box::new(ResourceLimit {
                    backend: "OrbitQuotient".into(),
                    operation: "Dicke tensor allocation".into(),
                    resource: ResourceKind::Amplitudes,
                    required: usize::MAX as u128,
                    limit: max_dimension as u128,
                    env_var: None,
                    knob: None,
                    limit_source: LimitSource::Request,
                }))
            })?;
            if total > max_dimension {
                return Err(PrismError::ResourceLimit(Box::new(ResourceLimit {
                    backend: "OrbitQuotient".into(),
                    operation: "Dicke tensor allocation".into(),
                    resource: ResourceKind::Amplitudes,
                    required: total as u128,
                    limit: max_dimension as u128,
                    env_var: None,
                    knob: None,
                    limit_source: LimitSource::Request,
                })));
            }
        }

        let mut strides = vec![1usize; b_cnt];
        for i in (0..b_cnt.saturating_sub(1)).rev() {
            strides[i] = strides[i + 1] * dims[i + 1];
        }
        let mut amps = vec![Complex64::new(0.0, 0.0); total];
        amps[0] = Complex64::new(1.0, 0.0);

        let mut engine = Self {
            num_qubits,
            dims,
            strides,
            blocks: decomp.blocks,
            block_of: decomp.block_of,
            amps,
        };
        engine.apply_layers(layers);
        Ok(engine)
    }

    pub(super) fn dim(&self) -> usize {
        self.amps.len()
    }

    pub(super) fn norm_sqr(&self) -> f64 {
        self.amps.iter().map(Complex64::norm_sqr).sum()
    }

    fn apply_layers(&mut self, layers: &[LayerOp]) {
        let b_cnt = self.blocks.len();
        let total = self.amps.len();
        let mut scratch = vec![Complex64::new(0.0, 0.0); total];

        for layer in layers {
            match layer {
                LayerOp::Diagonal { rz, rzz, cphase } => {
                    let mut b_rz = vec![0.0f64; b_cnt];
                    for bi in 0..b_cnt {
                        b_rz[bi] = rz[self.blocks[bi][0]];
                    }
                    let mut intra_rzz = vec![0.0f64; b_cnt];
                    let mut inter_rzz = vec![vec![0.0f64; b_cnt]; b_cnt];
                    for &(u, v, a) in rzz {
                        let bu = self.block_of[u];
                        let bv = self.block_of[v];
                        if bu == bv {
                            intra_rzz[bu] = a;
                        } else {
                            inter_rzz[bu.min(bv)][bu.max(bv)] = a;
                        }
                    }
                    let mut intra_cp = vec![0.0f64; b_cnt];
                    let mut inter_cp = vec![vec![0.0f64; b_cnt]; b_cnt];
                    for &(u, v, a) in cphase {
                        let bu = self.block_of[u];
                        let bv = self.block_of[v];
                        if bu == bv {
                            intra_cp[bu] = a;
                        } else {
                            inter_cp[bu.min(bv)][bu.max(bv)] = a;
                        }
                    }

                    let dims = &self.dims;
                    let strides = &self.strides;
                    let phase_for = |idx: usize| -> Complex64 {
                        let mut rem = idx;
                        let mut phase = 0.0f64;
                        let mut ks_stack = [0usize; 64];
                        let mut ks_heap = Vec::new();
                        let ks: &mut [usize] = if b_cnt <= 64 {
                            &mut ks_stack[..b_cnt]
                        } else {
                            ks_heap.resize(b_cnt, 0);
                            &mut ks_heap
                        };
                        for (bi, &stride) in strides.iter().enumerate() {
                            ks[bi] = rem / stride;
                            rem %= stride;
                        }
                        for bi in 0..b_cnt {
                            let nb = (dims[bi] - 1) as f64;
                            let kb = ks[bi] as f64;
                            let z_sum = nb - 2.0 * kb;
                            if b_rz[bi] != 0.0 {
                                phase += 0.5 * b_rz[bi] * (2.0 * kb - nb);
                            }
                            if intra_rzz[bi] != 0.0 {
                                phase -= 0.25 * intra_rzz[bi] * (z_sum * z_sum - nb);
                            }
                            if intra_cp[bi] != 0.0 {
                                phase += intra_cp[bi] * 0.5 * kb * (kb - 1.0);
                            }
                            for bj in (bi + 1)..b_cnt {
                                let rzz_ij = inter_rzz[bi][bj];
                                if rzz_ij != 0.0 {
                                    let nj = (dims[bj] - 1) as f64;
                                    let kj = ks[bj] as f64;
                                    phase -= 0.5 * rzz_ij * z_sum * (nj - 2.0 * kj);
                                }
                                let cp_ij = inter_cp[bi][bj];
                                if cp_ij != 0.0 {
                                    phase += cp_ij * kb * (ks[bj] as f64);
                                }
                            }
                        }
                        let (s, c) = phase.sin_cos();
                        Complex64::new(c, s)
                    };

                    #[cfg(feature = "parallel")]
                    if total >= PAR_MIN_LEN {
                        self.amps.par_iter_mut().enumerate().for_each(|(idx, amp)| {
                            *amp *= phase_for(idx);
                        });
                        continue;
                    }
                    for (idx, amp) in self.amps.iter_mut().enumerate() {
                        *amp *= phase_for(idx);
                    }
                }
                LayerOp::SingleQubit { tags, mats, .. } => {
                    for bi in 0..b_cnt {
                        let rep_q = self.blocks[bi][0];
                        if tags[rep_q].0 == 0 {
                            continue;
                        }
                        let m = self.blocks[bi].len();
                        let mat = dicke_unitary_matrix(m, mats[rep_q]);
                        let dim = self.dims[bi];
                        let stride = self.strides[bi];
                        let outer_stride = stride * dim;
                        let amps_ref = &self.amps;

                        let apply_chunk = |(outer, dst_chunk): (usize, &mut [Complex64])| {
                            let src_chunk =
                                &amps_ref[outer * outer_stride..(outer + 1) * outer_stride];
                            for inner in 0..stride {
                                for kp in 0..dim {
                                    let mut acc = Complex64::new(0.0, 0.0);
                                    let row = &mat[kp * dim..(kp + 1) * dim];
                                    for k in 0..dim {
                                        acc += row[k] * src_chunk[k * stride + inner];
                                    }
                                    dst_chunk[kp * stride + inner] = acc;
                                }
                            }
                        };

                        #[cfg(feature = "parallel")]
                        if total >= PAR_MIN_LEN {
                            scratch
                                .par_chunks_mut(outer_stride)
                                .enumerate()
                                .for_each(apply_chunk);
                        } else {
                            scratch
                                .chunks_mut(outer_stride)
                                .enumerate()
                                .for_each(apply_chunk);
                        }
                        #[cfg(not(feature = "parallel"))]
                        scratch
                            .chunks_mut(outer_stride)
                            .enumerate()
                            .for_each(apply_chunk);

                        std::mem::swap(&mut self.amps, &mut scratch);
                    }
                }
            }
        }
    }

    pub(super) fn expect_z(&self, q: usize) -> f64 {
        let bi = self.block_of[q];
        let nb = self.blocks[bi].len() as f64;
        let stride = self.strides[bi];
        let dim = self.dims[bi];
        self.amps
            .iter()
            .enumerate()
            .map(|(idx, a)| {
                let k = (idx / stride) % dim;
                a.norm_sqr() * (nb - 2.0 * k as f64) / nb
            })
            .sum()
    }

    pub(super) fn expect_zz(&self, u: usize, v: usize) -> f64 {
        if u == v {
            return 1.0;
        }
        let bu = self.block_of[u];
        let bv = self.block_of[v];
        let nu = self.blocks[bu].len() as f64;
        let su = self.strides[bu];
        let du = self.dims[bu];
        if bu == bv {
            self.amps
                .iter()
                .enumerate()
                .map(|(idx, a)| {
                    let k = ((idx / su) % du) as f64;
                    let z = nu - 2.0 * k;
                    a.norm_sqr() * (z * z - nu) / (nu * (nu - 1.0))
                })
                .sum()
        } else {
            let nv = self.blocks[bv].len() as f64;
            let sv = self.strides[bv];
            let dv = self.dims[bv];
            self.amps
                .iter()
                .enumerate()
                .map(|(idx, a)| {
                    let ku = ((idx / su) % du) as f64;
                    let kv = ((idx / sv) % dv) as f64;
                    a.norm_sqr() * ((nu - 2.0 * ku) * (nv - 2.0 * kv)) / (nu * nv)
                })
                .sum()
        }
    }

    pub(super) fn sample_basis_states(
        &self,
        shots: usize,
        seed: u64,
    ) -> crate::backend::BasisSamples {
        let mut samples = crate::backend::BasisSamples::new(shots, self.num_qubits);
        if shots == 0 {
            return samples;
        }
        let mut cdf = Vec::with_capacity(self.amps.len());
        let mut acc = 0.0f64;
        let mut last_nonzero = 0usize;
        for (i, a) in self.amps.iter().enumerate() {
            let p = a.norm_sqr();
            if p > 0.0 {
                last_nonzero = i;
            }
            acc += p;
            cdf.push(acc);
        }
        let norm = acc.max(1e-30);
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut work_blocks: Vec<Vec<usize>> = self.blocks.clone();
        for shot in 0..shots {
            let u: f64 = rng.random::<f64>() * norm;
            let idx = cdf.partition_point(|&c| c <= u).min(last_nonzero);
            let mut rem = idx;
            for (bi, blk) in work_blocks.iter_mut().enumerate() {
                let k = rem / self.strides[bi];
                rem %= self.strides[bi];
                let len = blk.len();
                for j in 0..k {
                    let swap_idx = rng.random_range(j..len);
                    blk.swap(j, swap_idx);
                    samples.set(shot, blk[j]);
                }
            }
        }
        samples
    }

    pub(super) fn sample_counts(&self, shots: usize, seed: u64) -> HashMap<Vec<u64>, u64> {
        let mut counts: HashMap<Vec<u64>, u64> = HashMap::new();
        if shots == 0 {
            return counts;
        }
        let mut cdf = Vec::with_capacity(self.amps.len());
        let mut acc = 0.0f64;
        let mut last_nonzero = 0usize;
        for (i, a) in self.amps.iter().enumerate() {
            let p = a.norm_sqr();
            if p > 0.0 {
                last_nonzero = i;
            }
            acc += p;
            cdf.push(acc);
        }
        let norm = acc.max(1e-30);
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let m_words = self.num_qubits.div_ceil(64).max(1);
        let mut work_blocks: Vec<Vec<usize>> = self.blocks.clone();

        for _ in 0..shots {
            let u: f64 = rng.random::<f64>() * norm;
            let idx = cdf.partition_point(|&c| c <= u).min(last_nonzero);
            let mut key = vec![0u64; m_words];
            let mut rem = idx;
            for (bi, blk) in work_blocks.iter_mut().enumerate() {
                let k = rem / self.strides[bi];
                rem %= self.strides[bi];
                let len = blk.len();
                for j in 0..k {
                    let swap_idx = rng.random_range(j..len);
                    blk.swap(j, swap_idx);
                    let q = blk[j];
                    key[q / 64] |= 1u64 << (q % 64);
                }
            }
            *counts.entry(key).or_insert(0) += 1;
        }
        counts
    }
}
