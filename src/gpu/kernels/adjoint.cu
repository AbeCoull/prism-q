// CUDA kernels for GPU complex and real adjoint expectation-value gradients.

#define ADJ_SANDWICH_BATCH 8
#define RADJ_TILE_Q        11
#define RADJ_TILE_LEN      (1 << RADJ_TILE_Q)
#define RADJ_BLOCK         256
#define RADJ_MAX_OPS       128
#define RADJ_MAX_COEFS     256

#define RADJ_MAT1          0
#define RADJ_RY_GRAD       1
#define RADJ_CX            2
#define RADJ_CZ            3
#define RADJ_SWAP          4
#define RADJ_DENSE2Q       5
#define RADJ_RY_GRAD_ONLY  6

struct AdjMaskBatch {
    unsigned long long xmasks[ADJ_SANDWICH_BATCH];
    unsigned long long zmasks[ADJ_SANDWICH_BATCH];
    unsigned int num_y[ADJ_SANDWICH_BATCH];
    unsigned int count;
    unsigned int pad;
};

struct RealAdjTileOps {
    double c[RADJ_MAX_COEFS];
    unsigned int op[RADJ_MAX_OPS];
    unsigned char q[16];
    int num_ops;
    int low_contig;
};

// ============================================================================
// Build |lambda> = H|phi> and <H> = Re <phi|lambda> in one pass
// ============================================================================

extern "C" __launch_bounds__(256) __global__ void adjoint_complex_build_lambda_and_value(
    const double2 * __restrict__ phi,
    double2 * __restrict__ lambda,
    unsigned long long dim,
    const unsigned long long * __restrict__ group_xmasks,
    const unsigned int * __restrict__ group_offsets,
    const unsigned long long * __restrict__ term_zmasks,
    const double * __restrict__ term_re,
    const double * __restrict__ term_im,
    unsigned int num_groups,
    double * __restrict__ out_val_partials)
{
    __shared__ double warp_sums[8];
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    double local_val = 0.0;

    for (unsigned long long i = tid; i < dim; i += stride) {
        double acc_re = 0.0;
        double acc_im = 0.0;
        for (unsigned int g = 0; g < num_groups; ++g) {
            unsigned long long j = i ^ group_xmasks[g];
            unsigned int start = group_offsets[g];
            unsigned int end = group_offsets[g + 1];
            double w_re = 0.0;
            double w_im = 0.0;
            for (unsigned int t = start; t < end; ++t) {
                double sgn = (__popcll(j & term_zmasks[t]) & 1) ? -1.0 : 1.0;
                w_re = fma(sgn, term_re[t], w_re);
                w_im = fma(sgn, term_im[t], w_im);
            }
            double2 pj = phi[j];
            acc_re = fma(w_re, pj.x, fma(-w_im, pj.y, acc_re));
            acc_im = fma(w_re, pj.y, fma(w_im, pj.x, acc_im));
        }
        lambda[i] = make_double2(acc_re, acc_im);
        double2 pi = phi[i];
        local_val = fma(pi.x, acc_re, fma(pi.y, acc_im, local_val));
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        local_val += __shfl_down_sync(0xffffffffu, local_val, offset);
    }
    unsigned int lane = threadIdx.x & 31;
    unsigned int warp = threadIdx.x >> 5;
    if (lane == 0) warp_sums[warp] = local_val;
    __syncthreads();
    if (warp == 0) {
        double v = (lane < 8) ? warp_sums[lane] : 0.0;
        for (int offset = 4; offset > 0; offset >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, offset);
        }
        if (lane == 0) out_val_partials[blockIdx.x] = v;
    }
}

extern "C" __launch_bounds__(256) __global__ void adjoint_real_build_lambda_and_value(
    const double * __restrict__ phi,
    double * __restrict__ lambda,
    unsigned long long dim,
    const unsigned long long * __restrict__ group_xmasks,
    const unsigned int * __restrict__ group_offsets,
    const unsigned long long * __restrict__ term_zmasks,
    const double * __restrict__ term_re,
    unsigned int num_groups,
    double * __restrict__ out_val_partials)
{
    __shared__ double warp_sums[8];
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    double local_val = 0.0;

    for (unsigned long long i = tid; i < dim; i += stride) {
        double acc = 0.0;
        for (unsigned int g = 0; g < num_groups; ++g) {
            unsigned long long j = i ^ group_xmasks[g];
            unsigned int start = group_offsets[g];
            unsigned int end = group_offsets[g + 1];
            double w = 0.0;
            for (unsigned int t = start; t < end; ++t) {
                double sgn = (__popcll(j & term_zmasks[t]) & 1) ? -1.0 : 1.0;
                w = fma(sgn, term_re[t], w);
            }
            acc = fma(w, phi[j], acc);
        }
        lambda[i] = acc;
        local_val = fma(phi[i], acc, local_val);
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        local_val += __shfl_down_sync(0xffffffffu, local_val, offset);
    }
    unsigned int lane = threadIdx.x & 31;
    unsigned int warp = threadIdx.x >> 5;
    if (lane == 0) warp_sums[warp] = local_val;
    __syncthreads();
    if (warp == 0) {
        double v = (lane < 8) ? warp_sums[lane] : 0.0;
        for (int offset = 4; offset > 0; offset >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, offset);
        }
        if (lane == 0) out_val_partials[blockIdx.x] = v;
    }
}

// ============================================================================
// Batched Im <lambda | P_m | phi> evaluation (up to 8 masks per launch)
// ============================================================================

extern "C" __launch_bounds__(256) __global__ void adjoint_complex_pauli_sandwiches_im(
    const double2 * __restrict__ lambda,
    const double2 * __restrict__ phi,
    unsigned long long dim,
    AdjMaskBatch batch,
    double * __restrict__ out_partials)
{
    __shared__ double warp_sums[ADJ_SANDWICH_BATCH][8];
    double acc[ADJ_SANDWICH_BATCH];
    #pragma unroll
    for (int m = 0; m < ADJ_SANDWICH_BATCH; ++m) {
        acc[m] = 0.0;
    }

    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    unsigned int count = batch.count;

    for (unsigned long long j = tid; j < dim; j += stride) {
        double2 pj = phi[j];
        #pragma unroll
        for (int m = 0; m < ADJ_SANDWICH_BATCH; ++m) {
            if ((unsigned int)m < count) {
                double2 l = lambda[j ^ batch.xmasks[m]];
                double sgn = (__popcll(j & batch.zmasks[m]) & 1) ? -1.0 : 1.0;
                unsigned int ny4 = batch.num_y[m] & 3u;
                double contrib;
                if (ny4 == 0u) {
                    contrib = fma(l.x, pj.y, -l.y * pj.x);
                } else if (ny4 == 1u) {
                    contrib = fma(l.x, pj.x, l.y * pj.y);
                } else if (ny4 == 2u) {
                    contrib = fma(l.y, pj.x, -l.x * pj.y);
                } else {
                    contrib = -fma(l.x, pj.x, l.y * pj.y);
                }
                acc[m] = fma(sgn, contrib, acc[m]);
            }
        }
    }

    unsigned int lane = threadIdx.x & 31;
    unsigned int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int m = 0; m < ADJ_SANDWICH_BATCH; ++m) {
        if ((unsigned int)m < count) {
            double v = acc[m];
            for (int offset = 16; offset > 0; offset >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, offset);
            }
            if (lane == 0) warp_sums[m][warp] = v;
        }
    }
    __syncthreads();
    if (warp == 0) {
        for (unsigned int m = 0; m < count; ++m) {
            double v = (lane < 8) ? warp_sums[m][lane] : 0.0;
            for (int offset = 4; offset > 0; offset >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, offset);
            }
            if (lane == 0) out_partials[(unsigned long long)blockIdx.x * count + m] = v;
        }
    }
}

extern "C" __launch_bounds__(256) __global__ void adjoint_real_pauli_sandwiches_im(
    const double * __restrict__ lambda,
    const double * __restrict__ phi,
    unsigned long long dim,
    AdjMaskBatch batch,
    double * __restrict__ out_partials)
{
    __shared__ double warp_sums[ADJ_SANDWICH_BATCH][8];
    double acc[ADJ_SANDWICH_BATCH];
    #pragma unroll
    for (int m = 0; m < ADJ_SANDWICH_BATCH; ++m) {
        acc[m] = 0.0;
    }

    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    unsigned int count = batch.count;

    for (unsigned long long j = tid; j < dim; j += stride) {
        double pj = phi[j];
        #pragma unroll
        for (int m = 0; m < ADJ_SANDWICH_BATCH; ++m) {
            if ((unsigned int)m < count) {
                unsigned int ny = batch.num_y[m];
                if ((ny & 1u) != 0u) {
                    double l = lambda[j ^ batch.xmasks[m]];
                    double sgn = (__popcll(j & batch.zmasks[m]) & 1) ? -1.0 : 1.0;
                    if ((ny & 3u) == 3u) sgn = -sgn;
                    acc[m] = fma(sgn, l * pj, acc[m]);
                }
            }
        }
    }

    unsigned int lane = threadIdx.x & 31;
    unsigned int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int m = 0; m < ADJ_SANDWICH_BATCH; ++m) {
        if ((unsigned int)m < count) {
            double v = acc[m];
            for (int offset = 16; offset > 0; offset >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, offset);
            }
            if (lane == 0) warp_sums[m][warp] = v;
        }
    }
    __syncthreads();
    if (warp == 0) {
        for (unsigned int m = 0; m < count; ++m) {
            double v = (lane < 8) ? warp_sums[m][lane] : 0.0;
            for (int offset = 4; offset > 0; offset >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, offset);
            }
            if (lane == 0) out_partials[(unsigned long long)blockIdx.x * count + m] = v;
        }
    }
}

// ============================================================================
// 11q Zero-Atomic Persistent Real Co-Tile Reverse Kernel (32,768 B SMEM, 3 CTAs/SM)
// ============================================================================

__device__ __forceinline__ unsigned long long radj_insert_zero_bits(
    unsigned long long idx, const unsigned char *sorted, int count)
{
    for (int i = 0; i < count; ++i) {
        int bit = (int)sorted[i];
        unsigned long long mask_lo = (1ULL << bit) - 1ULL;
        idx = ((idx >> bit) << (bit + 1)) | (idx & mask_lo);
    }
    return idx;
}

__device__ __forceinline__ void radj_apply2x2(
    double *s, unsigned int i0, unsigned int i1,
    double m00, double m01, double m10, double m11)
{
    double a = s[i0];
    double b = s[i1];
    s[i0] = fma(m00, a, m01 * b);
    s[i1] = fma(m10, a, m11 * b);
}

__device__ __forceinline__ void radj_apply4x4(
    double *s, unsigned int idx0, unsigned int idx1, unsigned int idx2, unsigned int idx3,
    const double *m)
{
    double a0 = s[idx0];
    double a1 = s[idx1];
    double a2 = s[idx2];
    double a3 = s[idx3];
    s[idx0] = fma(m[0], a0, fma(m[1], a1, fma(m[2], a2, m[3] * a3)));
    s[idx1] = fma(m[4], a0, fma(m[5], a1, fma(m[6], a2, m[7] * a3)));
    s[idx2] = fma(m[8], a0, fma(m[9], a1, fma(m[10], a2, m[11] * a3)));
    s[idx3] = fma(m[12], a0, fma(m[13], a1, fma(m[14], a2, m[15] * a3)));
}

extern "C" __launch_bounds__(RADJ_BLOCK, 3) __global__ void real_adjoint_reverse_tile(
    double * __restrict__ phi,
    double * __restrict__ lam,
    unsigned long long num_tiles,
    unsigned int tile_q,
    unsigned int tile_grads,
    RealAdjTileOps ops,
    double * __restrict__ d_grad_partials)
{
    __shared__ double s_phi[RADJ_TILE_LEN];
    __shared__ double s_lam[RADJ_TILE_LEN];

    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5u;
    unsigned long long global_warp = (unsigned long long)blockIdx.x * 8ULL + warp;
    double *warp_partials = d_grad_partials + global_warp * tile_grads;

    if (lane == 0u) {
        for (unsigned int g = 0u; g < tile_grads; ++g) {
            warp_partials[g] = 0.0;
        }
    }

    unsigned int tile_len = 1u << tile_q;
    unsigned int half_len = tile_len >> 1u;
    unsigned int quad_len = tile_len >> 2u;

    for (unsigned long long tile_idx = blockIdx.x; tile_idx < num_tiles; tile_idx += gridDim.x) {
        if (ops.low_contig) {
            unsigned long long base = tile_idx << tile_q;
            for (unsigned int e = tid; e < tile_len; e += RADJ_BLOCK) {
                s_phi[e] = phi[base | e];
                s_lam[e] = lam[base | e];
            }
        } else if (tile_q == RADJ_TILE_Q) {
            unsigned long long own = radj_insert_zero_bits(tile_idx, ops.q, RADJ_TILE_Q);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                own |= (unsigned long long)((tid >> k) & 1u) << (int)ops.q[k];
            }
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                unsigned long long h = own;
                if (m & 1) h |= 1ULL << (int)ops.q[8];
                if (m & 2) h |= 1ULL << (int)ops.q[9];
                if (m & 4) h |= 1ULL << (int)ops.q[10];
                unsigned int e = tid + (unsigned int)(m * RADJ_BLOCK);
                s_phi[e] = phi[h];
                s_lam[e] = lam[h];
            }
        } else {
            unsigned long long base = radj_insert_zero_bits(tile_idx, ops.q, (int)tile_q);
            for (unsigned int e = tid; e < tile_len; e += RADJ_BLOCK) {
                unsigned long long gidx = base;
                for (unsigned int b = 0u; b < tile_q; ++b) {
                    if ((e >> b) & 1u) gidx |= (1ULL << ops.q[b]);
                }
                s_phi[e] = phi[gidx];
                s_lam[e] = lam[gidx];
            }
        }
        __syncthreads();

        for (int oi = 0; oi < ops.num_ops; ++oi) {
            unsigned int w = ops.op[oi];
            unsigned int kind = w & 0xFu;

            if (kind == RADJ_RY_GRAD || kind == RADJ_RY_GRAD_ONLY) {
                unsigned int tq = (w >> 4u) & 0xFu;
                unsigned int g_slot = (w >> 8u) & 0xFFu;
                unsigned int mask = (1u << tq) - 1u;
                unsigned int bit = 1u << tq;
                double acc = 0.0;
                for (unsigned int k = tid; k < half_len; k += RADJ_BLOCK) {
                    unsigned int i0 = ((k & ~mask) << 1u) | (k & mask);
                    unsigned int i1 = i0 | bit;
                    double p0 = s_phi[i0];
                    double p1 = s_phi[i1];
                    double l0 = s_lam[i0];
                    double l1 = s_lam[i1];
                    acc = fma(p0, l1, fma(-p1, l0, acc));
                }
                for (int offset = 16; offset > 0; offset >>= 1) {
                    acc += __shfl_down_sync(0xffffffffu, acc, offset);
                }
                if (lane == 0u) {
                    warp_partials[g_slot] += acc;
                }
                if (kind == RADJ_RY_GRAD) {
                    unsigned int ci = (w >> 16u) & 0xFFFFu;
                    double cs = ops.c[ci];
                    double sn = ops.c[ci + 1u];
                    for (unsigned int k = tid; k < half_len; k += RADJ_BLOCK) {
                        unsigned int i0 = ((k & ~mask) << 1u) | (k & mask);
                        unsigned int i1 = i0 | bit;
                        radj_apply2x2(s_phi, i0, i1, cs, -sn, sn, cs);
                        radj_apply2x2(s_lam, i0, i1, cs, -sn, sn, cs);
                    }
                    __syncthreads();
                }
            } else if (kind == RADJ_MAT1) {
                unsigned int tq = (w >> 4u) & 0xFu;
                unsigned int ci = (w >> 16u) & 0xFFFFu;
                double m00 = ops.c[ci + 0u];
                double m01 = ops.c[ci + 1u];
                double m10 = ops.c[ci + 2u];
                double m11 = ops.c[ci + 3u];
                unsigned int mask = (1u << tq) - 1u;
                unsigned int bit = 1u << tq;
                for (unsigned int k = tid; k < half_len; k += RADJ_BLOCK) {
                    unsigned int i0 = ((k & ~mask) << 1u) | (k & mask);
                    unsigned int i1 = i0 | bit;
                    radj_apply2x2(s_phi, i0, i1, m00, m01, m10, m11);
                    radj_apply2x2(s_lam, i0, i1, m00, m01, m10, m11);
                }
                __syncthreads();
            } else if (kind == RADJ_CX) {
                unsigned int c = (w >> 4u) & 0xFu;
                unsigned int t = (w >> 8u) & 0xFu;
                unsigned int lo = (c < t) ? c : t;
                unsigned int hi = (c < t) ? t : c;
                unsigned int lo_mask = (1u << lo) - 1u;
                unsigned int hi_mask = (1u << hi) - 1u;
                unsigned int c_bit = 1u << c;
                unsigned int t_bit = 1u << t;
                for (unsigned int k = tid; k < quad_len; k += RADJ_BLOCK) {
                    unsigned int x = ((k & ~lo_mask) << 1u) | (k & lo_mask);
                    unsigned int idx = ((x & ~hi_mask) << 1u) | (x & hi_mask);
                    unsigned int i0 = idx | c_bit;
                    unsigned int i1 = i0 | t_bit;
                    double tp = s_phi[i0]; s_phi[i0] = s_phi[i1]; s_phi[i1] = tp;
                    double tl = s_lam[i0]; s_lam[i0] = s_lam[i1]; s_lam[i1] = tl;
                }
                __syncthreads();
            } else if (kind == RADJ_CZ) {
                unsigned int q0 = (w >> 4u) & 0xFu;
                unsigned int q1 = (w >> 8u) & 0xFu;
                unsigned int lo = (q0 < q1) ? q0 : q1;
                unsigned int hi = (q0 < q1) ? q1 : q0;
                unsigned int lo_mask = (1u << lo) - 1u;
                unsigned int hi_mask = (1u << hi) - 1u;
                unsigned int both = (1u << q0) | (1u << q1);
                for (unsigned int k = tid; k < quad_len; k += RADJ_BLOCK) {
                    unsigned int x = ((k & ~lo_mask) << 1u) | (k & lo_mask);
                    unsigned int idx = ((x & ~hi_mask) << 1u) | (x & hi_mask);
                    unsigned int i = idx | both;
                    s_phi[i] = -s_phi[i];
                    s_lam[i] = -s_lam[i];
                }
                __syncthreads();
            } else if (kind == RADJ_SWAP) {
                unsigned int q0 = (w >> 4u) & 0xFu;
                unsigned int q1 = (w >> 8u) & 0xFu;
                unsigned int lo = (q0 < q1) ? q0 : q1;
                unsigned int hi = (q0 < q1) ? q1 : q0;
                unsigned int lo_mask = (1u << lo) - 1u;
                unsigned int hi_mask = (1u << hi) - 1u;
                unsigned int b0 = 1u << q0;
                unsigned int b1 = 1u << q1;
                for (unsigned int k = tid; k < quad_len; k += RADJ_BLOCK) {
                    unsigned int x = ((k & ~lo_mask) << 1u) | (k & lo_mask);
                    unsigned int idx = ((x & ~hi_mask) << 1u) | (x & hi_mask);
                    unsigned int i01 = idx | b0;
                    unsigned int i10 = idx | b1;
                    double tp = s_phi[i01]; s_phi[i01] = s_phi[i10]; s_phi[i10] = tp;
                    double tl = s_lam[i01]; s_lam[i01] = s_lam[i10]; s_lam[i10] = tl;
                }
                __syncthreads();
            } else if (kind == RADJ_DENSE2Q) {
                unsigned int q0 = (w >> 4u) & 0xFu;
                unsigned int q1 = (w >> 8u) & 0xFu;
                unsigned int ci = (w >> 16u) & 0xFFFFu;
                const double *m = ops.c + ci;
                unsigned int lo = (q0 < q1) ? q0 : q1;
                unsigned int hi = (q0 < q1) ? q1 : q0;
                unsigned int lo_mask = (1u << lo) - 1u;
                unsigned int hi_mask = (1u << hi) - 1u;
                unsigned int b0 = 1u << q0;
                unsigned int b1 = 1u << q1;
                for (unsigned int k = tid; k < quad_len; k += RADJ_BLOCK) {
                    unsigned int x = ((k & ~lo_mask) << 1u) | (k & lo_mask);
                    unsigned int idx = ((x & ~hi_mask) << 1u) | (x & hi_mask);
                    radj_apply4x4(s_phi, idx, idx | b1, idx | b0, idx | b0 | b1, m);
                    radj_apply4x4(s_lam, idx, idx | b1, idx | b0, idx | b0 | b1, m);
                }
                __syncthreads();
            }
        }

        if (ops.low_contig) {
            unsigned long long base = tile_idx << tile_q;
            for (unsigned int e = tid; e < tile_len; e += RADJ_BLOCK) {
                phi[base | e] = s_phi[e];
                lam[base | e] = s_lam[e];
            }
        } else if (tile_q == RADJ_TILE_Q) {
            unsigned long long own = radj_insert_zero_bits(tile_idx, ops.q, RADJ_TILE_Q);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                own |= (unsigned long long)((tid >> k) & 1u) << (int)ops.q[k];
            }
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                unsigned long long h = own;
                if (m & 1) h |= 1ULL << (int)ops.q[8];
                if (m & 2) h |= 1ULL << (int)ops.q[9];
                if (m & 4) h |= 1ULL << (int)ops.q[10];
                unsigned int e = tid + (unsigned int)(m * RADJ_BLOCK);
                phi[h] = s_phi[e];
                lam[h] = s_lam[e];
            }
        } else {
            unsigned long long base = radj_insert_zero_bits(tile_idx, ops.q, (int)tile_q);
            for (unsigned int e = tid; e < tile_len; e += RADJ_BLOCK) {
                unsigned long long gidx = base;
                for (unsigned int b = 0u; b < tile_q; ++b) {
                    if ((e >> b) & 1u) gidx |= (1ULL << ops.q[b]);
                }
                phi[gidx] = s_phi[e];
                lam[gidx] = s_lam[e];
            }
        }
        __syncthreads();
    }
}

extern "C" __launch_bounds__(256) __global__ void adjoint_reduce_partials_to_slots(
    const double * __restrict__ d_partials,
    unsigned int num_warps,
    unsigned int tile_grads,
    const unsigned int * __restrict__ d_op_indices,
    double * __restrict__ d_grad_out)
{
    __shared__ double warp_sums[8];
    unsigned int g = blockIdx.x;
    if (g >= tile_grads) return;

    double acc = 0.0;
    for (unsigned int w = threadIdx.x; w < num_warps; w += blockDim.x) {
        acc += d_partials[(unsigned long long)w * tile_grads + g];
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    }
    unsigned int lane = threadIdx.x & 31u;
    unsigned int warp = threadIdx.x >> 5u;
    if (lane == 0u) warp_sums[warp] = acc;
    __syncthreads();
    if (warp == 0u) {
        double v = (lane < 8u) ? warp_sums[lane] : 0.0;
        for (int offset = 4; offset > 0; offset >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, offset);
        }
        if (lane == 0u) {
            d_grad_out[d_op_indices[g]] = v;
        }
    }
}
