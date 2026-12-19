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

extern "C" __launch_bounds__(256) __global__ void adjoint_complex_tiled_operator(
    const double2 * __restrict__ phi,
    double2 * __restrict__ lambda,
    unsigned long long dim,
    const unsigned long long * __restrict__ bucket_xhi,
    const unsigned int * __restrict__ bucket_sub_offsets,
    unsigned int num_buckets,
    const unsigned int * __restrict__ sub_xlo,
    const unsigned int * __restrict__ sub_mode,
    const unsigned int * __restrict__ sub_zlo_offsets,
    const unsigned int * __restrict__ zlo_vals,
    const unsigned int * __restrict__ zlo_term_offsets,
    const unsigned long long * __restrict__ term_zhi,
    const double * __restrict__ term_re,
    const double * __restrict__ term_im,
    int write_lambda,
    double * __restrict__ out_partials)
{
    __shared__ double2 smem_src[1024];
    __shared__ double2 smem_w[1024];
    __shared__ unsigned int smem_zlo[16];
    __shared__ double warp_s0[8];
    __shared__ double warp_s1[8];
    __shared__ double warp_s2[8];

    unsigned int t = threadIdx.x;
    unsigned long long num_tiles = dim >> 10;
    double local_s0 = 0.0;
    double local_s1 = 0.0;
    double local_s2 = 0.0;

    for (unsigned long long tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
        unsigned long long i_hi = tile << 10;
        double2 acc0 = make_double2(0.0, 0.0);
        double2 acc1 = make_double2(0.0, 0.0);
        double2 acc2 = make_double2(0.0, 0.0);
        double2 acc3 = make_double2(0.0, 0.0);

        for (unsigned int b = 0; b < num_buckets; ++b) {
            unsigned long long src_hi = i_hi ^ bucket_xhi[b];
            smem_src[t]       = phi[src_hi + t];
            smem_src[t + 256] = phi[src_hi + t + 256];
            smem_src[t + 512] = phi[src_hi + t + 512];
            smem_src[t + 768] = phi[src_hi + t + 768];
            __syncthreads();

            unsigned int s_start = bucket_sub_offsets[b];
            unsigned int s_end = bucket_sub_offsets[b + 1];
            for (unsigned int s_idx = s_start; s_idx < s_end; ++s_idx) {
                unsigned int x_lo = sub_xlo[s_idx];
                unsigned int z_start = sub_zlo_offsets[s_idx];
                unsigned int z_end = sub_zlo_offsets[s_idx + 1];
                unsigned int n_zlo = z_end - z_start;

                if (sub_mode[s_idx] == 0u) {
                    if (t < n_zlo) {
                        unsigned int z_idx = z_start + t;
                        unsigned int t_start = zlo_term_offsets[z_idx];
                        unsigned int t_end = zlo_term_offsets[z_idx + 1];
                        double wr = 0.0;
                        double wi = 0.0;
                        for (unsigned int k = t_start; k < t_end; ++k) {
                            double sgn = (__popcll(src_hi & term_zhi[k]) & 1) ? -1.0 : 1.0;
                            wr = fma(sgn, term_re[k], wr);
                            wi = fma(sgn, term_im[k], wi);
                        }
                        smem_w[t] = make_double2(wr, wi);
                        smem_zlo[t] = zlo_vals[z_idx];
                    }
                    __syncthreads();

                    unsigned int s0 = t ^ x_lo;
                    unsigned int s1 = (t + 256u) ^ x_lo;
                    unsigned int s2 = (t + 512u) ^ x_lo;
                    unsigned int s3 = (t + 768u) ^ x_lo;
                    double w0r = 0.0, w0i = 0.0;
                    double w1r = 0.0, w1i = 0.0;
                    double w2r = 0.0, w2i = 0.0;
                    double w3r = 0.0, w3i = 0.0;
                    for (unsigned int m = 0; m < n_zlo; ++m) {
                        unsigned int zm = smem_zlo[m];
                        double2 wm = smem_w[m];
                        double g0 = (__popc(s0 & zm) & 1) ? -1.0 : 1.0;
                        double g1 = (__popc(s1 & zm) & 1) ? -1.0 : 1.0;
                        double g2 = (__popc(s2 & zm) & 1) ? -1.0 : 1.0;
                        double g3 = (__popc(s3 & zm) & 1) ? -1.0 : 1.0;
                        w0r = fma(g0, wm.x, w0r); w0i = fma(g0, wm.y, w0i);
                        w1r = fma(g1, wm.x, w1r); w1i = fma(g1, wm.y, w1i);
                        w2r = fma(g2, wm.x, w2r); w2i = fma(g2, wm.y, w2i);
                        w3r = fma(g3, wm.x, w3r); w3i = fma(g3, wm.y, w3i);
                    }
                    double2 p0 = smem_src[s0];
                    double2 p1 = smem_src[s1];
                    double2 p2 = smem_src[s2];
                    double2 p3 = smem_src[s3];
                    acc0.x = fma(w0r, p0.x, fma(-w0i, p0.y, acc0.x));
                    acc0.y = fma(w0r, p0.y, fma(w0i, p0.x, acc0.y));
                    acc1.x = fma(w1r, p1.x, fma(-w1i, p1.y, acc1.x));
                    acc1.y = fma(w1r, p1.y, fma(w1i, p1.x, acc1.y));
                    acc2.x = fma(w2r, p2.x, fma(-w2i, p2.y, acc2.x));
                    acc2.y = fma(w2r, p2.y, fma(w2i, p2.x, acc2.y));
                    acc3.x = fma(w3r, p3.x, fma(-w3i, p3.y, acc3.x));
                    acc3.y = fma(w3r, p3.y, fma(w3i, p3.x, acc3.y));
                    __syncthreads();
                } else {
                    smem_w[t]       = make_double2(0.0, 0.0);
                    smem_w[t + 256] = make_double2(0.0, 0.0);
                    smem_w[t + 512] = make_double2(0.0, 0.0);
                    smem_w[t + 768] = make_double2(0.0, 0.0);
                    __syncthreads();

                    for (unsigned int m = t; m < n_zlo; m += 256u) {
                        unsigned int z_idx = z_start + m;
                        unsigned int t_start = zlo_term_offsets[z_idx];
                        unsigned int t_end = zlo_term_offsets[z_idx + 1];
                        double wr = 0.0;
                        double wi = 0.0;
                        for (unsigned int k = t_start; k < t_end; ++k) {
                            double sgn = (__popcll(src_hi & term_zhi[k]) & 1) ? -1.0 : 1.0;
                            wr = fma(sgn, term_re[k], wr);
                            wi = fma(sgn, term_im[k], wi);
                        }
                        smem_w[zlo_vals[z_idx]] = make_double2(wr, wi);
                    }
                    __syncthreads();

                    for (int stage = 0; stage < 10; ++stage) {
                        int step = 1 << stage;
                        int mask = step - 1;
                        #pragma unroll
                        for (int bfly = 0; bfly < 2; ++bfly) {
                            int pair = (int)t + bfly * 256;
                            int lo = pair & mask;
                            int hi = pair >> stage;
                            int idx0 = (hi << (stage + 1)) | lo;
                            int idx1 = idx0 | step;
                            double2 a = smem_w[idx0];
                            double2 b_val = smem_w[idx1];
                            smem_w[idx0] = make_double2(a.x + b_val.x, a.y + b_val.y);
                            smem_w[idx1] = make_double2(a.x - b_val.x, a.y - b_val.y);
                        }
                        __syncthreads();
                    }

                    unsigned int s0 = t ^ x_lo;
                    unsigned int s1 = (t + 256u) ^ x_lo;
                    unsigned int s2 = (t + 512u) ^ x_lo;
                    unsigned int s3 = (t + 768u) ^ x_lo;
                    double2 w0 = smem_w[s0], p0 = smem_src[s0];
                    double2 w1 = smem_w[s1], p1 = smem_src[s1];
                    double2 w2 = smem_w[s2], p2 = smem_src[s2];
                    double2 w3 = smem_w[s3], p3 = smem_src[s3];
                    acc0.x = fma(w0.x, p0.x, fma(-w0.y, p0.y, acc0.x));
                    acc0.y = fma(w0.x, p0.y, fma(w0.y, p0.x, acc0.y));
                    acc1.x = fma(w1.x, p1.x, fma(-w1.y, p1.y, acc1.x));
                    acc1.y = fma(w1.x, p1.y, fma(w1.y, p1.x, acc1.y));
                    acc2.x = fma(w2.x, p2.x, fma(-w2.y, p2.y, acc2.x));
                    acc2.y = fma(w2.x, p2.y, fma(w2.y, p2.x, acc2.y));
                    acc3.x = fma(w3.x, p3.x, fma(-w3.y, p3.y, acc3.x));
                    acc3.y = fma(w3.x, p3.y, fma(w3.y, p3.x, acc3.y));
                    __syncthreads();
                }
            }
        }

        unsigned long long idx0 = i_hi + t;
        unsigned long long idx1 = idx0 + 256ULL;
        unsigned long long idx2 = idx0 + 512ULL;
        unsigned long long idx3 = idx0 + 768ULL;
        if (write_lambda) {
            lambda[idx0] = acc0;
            lambda[idx1] = acc1;
            lambda[idx2] = acc2;
            lambda[idx3] = acc3;
        }
        double2 q0 = phi[idx0];
        double2 q1 = phi[idx1];
        double2 q2 = phi[idx2];
        double2 q3 = phi[idx3];
        local_s0 = fma(q0.x, q0.x, fma(q0.y, q0.y, local_s0));
        local_s0 = fma(q1.x, q1.x, fma(q1.y, q1.y, local_s0));
        local_s0 = fma(q2.x, q2.x, fma(q2.y, q2.y, local_s0));
        local_s0 = fma(q3.x, q3.x, fma(q3.y, q3.y, local_s0));
        local_s1 = fma(q0.x, acc0.x, fma(q0.y, acc0.y, local_s1));
        local_s1 = fma(q1.x, acc1.x, fma(q1.y, acc1.y, local_s1));
        local_s1 = fma(q2.x, acc2.x, fma(q2.y, acc2.y, local_s1));
        local_s1 = fma(q3.x, acc3.x, fma(q3.y, acc3.y, local_s1));
        local_s2 = fma(acc0.x, acc0.x, fma(acc0.y, acc0.y, local_s2));
        local_s2 = fma(acc1.x, acc1.x, fma(acc1.y, acc1.y, local_s2));
        local_s2 = fma(acc2.x, acc2.x, fma(acc2.y, acc2.y, local_s2));
        local_s2 = fma(acc3.x, acc3.x, fma(acc3.y, acc3.y, local_s2));
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        local_s0 += __shfl_down_sync(0xffffffffu, local_s0, offset);
        local_s1 += __shfl_down_sync(0xffffffffu, local_s1, offset);
        local_s2 += __shfl_down_sync(0xffffffffu, local_s2, offset);
    }
    unsigned int lane = t & 31u;
    unsigned int warp = t >> 5;
    if (lane == 0u) {
        warp_s0[warp] = local_s0;
        warp_s1[warp] = local_s1;
        warp_s2[warp] = local_s2;
    }
    __syncthreads();
    if (warp == 0u) {
        double v0 = (lane < 8u) ? warp_s0[lane] : 0.0;
        double v1 = (lane < 8u) ? warp_s1[lane] : 0.0;
        double v2 = (lane < 8u) ? warp_s2[lane] : 0.0;
        for (int offset = 4; offset > 0; offset >>= 1) {
            v0 += __shfl_down_sync(0xffffffffu, v0, offset);
            v1 += __shfl_down_sync(0xffffffffu, v1, offset);
            v2 += __shfl_down_sync(0xffffffffu, v2, offset);
        }
        if (lane == 0u) {
            unsigned long long out_base = (unsigned long long)blockIdx.x * 3ULL;
            out_partials[out_base]     = v0;
            out_partials[out_base + 1] = v1;
            out_partials[out_base + 2] = v2;
        }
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
// High-bit-tiled Walsh-Hadamard real operator kernel (L = 11, 2048 amps/tile,
// 32 KiB SMEM: smem_src[2048] + smem_w[2048]). Computes lambda = H|phi>
// (optional) and unnormalized (sum |phi|^2, <phi|H phi>, sum |H phi|^2).
// ============================================================================

extern "C" __launch_bounds__(256) __global__ void adjoint_real_tiled_operator(
    const double * __restrict__ phi,
    double * __restrict__ lambda,
    unsigned long long dim,
    const unsigned long long * __restrict__ bucket_xhi,
    const unsigned int * __restrict__ bucket_sub_offsets,
    unsigned int num_buckets,
    const unsigned int * __restrict__ sub_xlo,
    const unsigned int * __restrict__ sub_mode,
    const unsigned int * __restrict__ sub_zlo_offsets,
    const unsigned int * __restrict__ zlo_vals,
    const unsigned int * __restrict__ zlo_term_offsets,
    const unsigned long long * __restrict__ term_zhi,
    const double * __restrict__ term_re,
    int write_lambda,
    double * __restrict__ out_partials)
{
    __shared__ double smem_src[2048];
    __shared__ double smem_w[2048];
    __shared__ unsigned int smem_zlo[16];
    __shared__ double warp_s0[8];
    __shared__ double warp_s1[8];
    __shared__ double warp_s2[8];

    unsigned int t = threadIdx.x;
    unsigned long long num_tiles = dim >> 11;
    double local_s0 = 0.0;
    double local_s1 = 0.0;
    double local_s2 = 0.0;

    for (unsigned long long tile = blockIdx.x; tile < num_tiles; tile += gridDim.x) {
        unsigned long long i_hi = tile << 11;
        double acc0 = 0.0, acc1 = 0.0, acc2 = 0.0, acc3 = 0.0;
        double acc4 = 0.0, acc5 = 0.0, acc6 = 0.0, acc7 = 0.0;

        for (unsigned int b = 0; b < num_buckets; ++b) {
            unsigned long long src_hi = i_hi ^ bucket_xhi[b];
            smem_src[t]        = phi[src_hi + t];
            smem_src[t + 256]  = phi[src_hi + t + 256];
            smem_src[t + 512]  = phi[src_hi + t + 512];
            smem_src[t + 768]  = phi[src_hi + t + 768];
            smem_src[t + 1024] = phi[src_hi + t + 1024];
            smem_src[t + 1280] = phi[src_hi + t + 1280];
            smem_src[t + 1536] = phi[src_hi + t + 1536];
            smem_src[t + 1792] = phi[src_hi + t + 1792];
            __syncthreads();

            unsigned int s_start = bucket_sub_offsets[b];
            unsigned int s_end = bucket_sub_offsets[b + 1];
            for (unsigned int s_idx = s_start; s_idx < s_end; ++s_idx) {
                unsigned int x_lo = sub_xlo[s_idx];
                unsigned int z_start = sub_zlo_offsets[s_idx];
                unsigned int z_end = sub_zlo_offsets[s_idx + 1];
                unsigned int n_zlo = z_end - z_start;

                if (sub_mode[s_idx] == 0u) {
                    if (t < n_zlo) {
                        unsigned int z_idx = z_start + t;
                        unsigned int t_start = zlo_term_offsets[z_idx];
                        unsigned int t_end = zlo_term_offsets[z_idx + 1];
                        double wr = 0.0;
                        for (unsigned int k = t_start; k < t_end; ++k) {
                            double sgn = (__popcll(src_hi & term_zhi[k]) & 1) ? -1.0 : 1.0;
                            wr = fma(sgn, term_re[k], wr);
                        }
                        smem_w[t] = wr;
                        smem_zlo[t] = zlo_vals[z_idx];
                    }
                    __syncthreads();

                    unsigned int s0 = t ^ x_lo;
                    unsigned int s1 = (t + 256u) ^ x_lo;
                    unsigned int s2 = (t + 512u) ^ x_lo;
                    unsigned int s3 = (t + 768u) ^ x_lo;
                    unsigned int s4 = (t + 1024u) ^ x_lo;
                    unsigned int s5 = (t + 1280u) ^ x_lo;
                    unsigned int s6 = (t + 1536u) ^ x_lo;
                    unsigned int s7 = (t + 1792u) ^ x_lo;
                    double w0 = 0.0, w1 = 0.0, w2 = 0.0, w3 = 0.0;
                    double w4 = 0.0, w5 = 0.0, w6 = 0.0, w7 = 0.0;
                    for (unsigned int m = 0; m < n_zlo; ++m) {
                        unsigned int zm = smem_zlo[m];
                        double wm = smem_w[m];
                        w0 = fma((__popc(s0 & zm) & 1) ? -1.0 : 1.0, wm, w0);
                        w1 = fma((__popc(s1 & zm) & 1) ? -1.0 : 1.0, wm, w1);
                        w2 = fma((__popc(s2 & zm) & 1) ? -1.0 : 1.0, wm, w2);
                        w3 = fma((__popc(s3 & zm) & 1) ? -1.0 : 1.0, wm, w3);
                        w4 = fma((__popc(s4 & zm) & 1) ? -1.0 : 1.0, wm, w4);
                        w5 = fma((__popc(s5 & zm) & 1) ? -1.0 : 1.0, wm, w5);
                        w6 = fma((__popc(s6 & zm) & 1) ? -1.0 : 1.0, wm, w6);
                        w7 = fma((__popc(s7 & zm) & 1) ? -1.0 : 1.0, wm, w7);
                    }
                    acc0 = fma(w0, smem_src[s0], acc0);
                    acc1 = fma(w1, smem_src[s1], acc1);
                    acc2 = fma(w2, smem_src[s2], acc2);
                    acc3 = fma(w3, smem_src[s3], acc3);
                    acc4 = fma(w4, smem_src[s4], acc4);
                    acc5 = fma(w5, smem_src[s5], acc5);
                    acc6 = fma(w6, smem_src[s6], acc6);
                    acc7 = fma(w7, smem_src[s7], acc7);
                    __syncthreads();
                } else {
                    smem_w[t]        = 0.0;
                    smem_w[t + 256]  = 0.0;
                    smem_w[t + 512]  = 0.0;
                    smem_w[t + 768]  = 0.0;
                    smem_w[t + 1024] = 0.0;
                    smem_w[t + 1280] = 0.0;
                    smem_w[t + 1536] = 0.0;
                    smem_w[t + 1792] = 0.0;
                    __syncthreads();

                    for (unsigned int m = t; m < n_zlo; m += 256u) {
                        unsigned int z_idx = z_start + m;
                        unsigned int t_start = zlo_term_offsets[z_idx];
                        unsigned int t_end = zlo_term_offsets[z_idx + 1];
                        double wr = 0.0;
                        for (unsigned int k = t_start; k < t_end; ++k) {
                            double sgn = (__popcll(src_hi & term_zhi[k]) & 1) ? -1.0 : 1.0;
                            wr = fma(sgn, term_re[k], wr);
                        }
                        smem_w[zlo_vals[z_idx]] = wr;
                    }
                    __syncthreads();

                    for (int stage = 0; stage < 11; ++stage) {
                        int step = 1 << stage;
                        int mask = step - 1;
                        #pragma unroll
                        for (int bfly = 0; bfly < 4; ++bfly) {
                            int pair = (int)t + bfly * 256;
                            int lo = pair & mask;
                            int hi = pair >> stage;
                            int idx0 = (hi << (stage + 1)) | lo;
                            int idx1 = idx0 | step;
                            double a = smem_w[idx0];
                            double b_val = smem_w[idx1];
                            smem_w[idx0] = a + b_val;
                            smem_w[idx1] = a - b_val;
                        }
                        __syncthreads();
                    }

                    unsigned int s0 = t ^ x_lo;
                    unsigned int s1 = (t + 256u) ^ x_lo;
                    unsigned int s2 = (t + 512u) ^ x_lo;
                    unsigned int s3 = (t + 768u) ^ x_lo;
                    unsigned int s4 = (t + 1024u) ^ x_lo;
                    unsigned int s5 = (t + 1280u) ^ x_lo;
                    unsigned int s6 = (t + 1536u) ^ x_lo;
                    unsigned int s7 = (t + 1792u) ^ x_lo;
                    acc0 = fma(smem_w[s0], smem_src[s0], acc0);
                    acc1 = fma(smem_w[s1], smem_src[s1], acc1);
                    acc2 = fma(smem_w[s2], smem_src[s2], acc2);
                    acc3 = fma(smem_w[s3], smem_src[s3], acc3);
                    acc4 = fma(smem_w[s4], smem_src[s4], acc4);
                    acc5 = fma(smem_w[s5], smem_src[s5], acc5);
                    acc6 = fma(smem_w[s6], smem_src[s6], acc6);
                    acc7 = fma(smem_w[s7], smem_src[s7], acc7);
                    __syncthreads();
                }
            }
        }

        unsigned long long idx0 = i_hi + t;
        unsigned long long idx1 = idx0 + 256ULL;
        unsigned long long idx2 = idx0 + 512ULL;
        unsigned long long idx3 = idx0 + 768ULL;
        unsigned long long idx4 = idx0 + 1024ULL;
        unsigned long long idx5 = idx0 + 1280ULL;
        unsigned long long idx6 = idx0 + 1536ULL;
        unsigned long long idx7 = idx0 + 1792ULL;
        if (write_lambda) {
            lambda[idx0] = acc0;
            lambda[idx1] = acc1;
            lambda[idx2] = acc2;
            lambda[idx3] = acc3;
            lambda[idx4] = acc4;
            lambda[idx5] = acc5;
            lambda[idx6] = acc6;
            lambda[idx7] = acc7;
        }
        double q0 = phi[idx0];
        double q1 = phi[idx1];
        double q2 = phi[idx2];
        double q3 = phi[idx3];
        double q4 = phi[idx4];
        double q5 = phi[idx5];
        double q6 = phi[idx6];
        double q7 = phi[idx7];
        local_s0 = fma(q0, q0, local_s0);
        local_s0 = fma(q1, q1, local_s0);
        local_s0 = fma(q2, q2, local_s0);
        local_s0 = fma(q3, q3, local_s0);
        local_s0 = fma(q4, q4, local_s0);
        local_s0 = fma(q5, q5, local_s0);
        local_s0 = fma(q6, q6, local_s0);
        local_s0 = fma(q7, q7, local_s0);
        local_s1 = fma(q0, acc0, local_s1);
        local_s1 = fma(q1, acc1, local_s1);
        local_s1 = fma(q2, acc2, local_s1);
        local_s1 = fma(q3, acc3, local_s1);
        local_s1 = fma(q4, acc4, local_s1);
        local_s1 = fma(q5, acc5, local_s1);
        local_s1 = fma(q6, acc6, local_s1);
        local_s1 = fma(q7, acc7, local_s1);
        local_s2 = fma(acc0, acc0, local_s2);
        local_s2 = fma(acc1, acc1, local_s2);
        local_s2 = fma(acc2, acc2, local_s2);
        local_s2 = fma(acc3, acc3, local_s2);
        local_s2 = fma(acc4, acc4, local_s2);
        local_s2 = fma(acc5, acc5, local_s2);
        local_s2 = fma(acc6, acc6, local_s2);
        local_s2 = fma(acc7, acc7, local_s2);
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        local_s0 += __shfl_down_sync(0xffffffffu, local_s0, offset);
        local_s1 += __shfl_down_sync(0xffffffffu, local_s1, offset);
        local_s2 += __shfl_down_sync(0xffffffffu, local_s2, offset);
    }
    unsigned int lane = t & 31u;
    unsigned int warp = t >> 5;
    if (lane == 0u) {
        warp_s0[warp] = local_s0;
        warp_s1[warp] = local_s1;
        warp_s2[warp] = local_s2;
    }
    __syncthreads();
    if (warp == 0u) {
        double v0 = (lane < 8u) ? warp_s0[lane] : 0.0;
        double v1 = (lane < 8u) ? warp_s1[lane] : 0.0;
        double v2 = (lane < 8u) ? warp_s2[lane] : 0.0;
        for (int offset = 4; offset > 0; offset >>= 1) {
            v0 += __shfl_down_sync(0xffffffffu, v0, offset);
            v1 += __shfl_down_sync(0xffffffffu, v1, offset);
            v2 += __shfl_down_sync(0xffffffffu, v2, offset);
        }
        if (lane == 0u) {
            unsigned long long out_base = (unsigned long long)blockIdx.x * 3ULL;
            out_partials[out_base]     = v0;
            out_partials[out_base + 1] = v1;
            out_partials[out_base + 2] = v2;
        }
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

__device__ __forceinline__ unsigned int radj_insert_1bit(
    unsigned int k, unsigned int mask)
{
    return ((k & ~mask) << 1u) | (k & mask);
}

__device__ __forceinline__ void radj_2q_masks(
    unsigned int q0, unsigned int q1, unsigned int &lo_mask, unsigned int &hi_mask)
{
    unsigned int lo = (q0 < q1) ? q0 : q1;
    unsigned int hi = (q0 < q1) ? q1 : q0;
    lo_mask = (1u << lo) - 1u;
    hi_mask = (1u << hi) - 1u;
}

__device__ __forceinline__ unsigned int radj_insert_2bits(
    unsigned int k, unsigned int lo_mask, unsigned int hi_mask)
{
    unsigned int x = ((k & ~lo_mask) << 1u) | (k & lo_mask);
    return ((x & ~hi_mask) << 1u) | (x & hi_mask);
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
                    unsigned int i0 = radj_insert_1bit(k, mask);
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
                        unsigned int i0 = radj_insert_1bit(k, mask);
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
                    unsigned int i0 = radj_insert_1bit(k, mask);
                    unsigned int i1 = i0 | bit;
                    radj_apply2x2(s_phi, i0, i1, m00, m01, m10, m11);
                    radj_apply2x2(s_lam, i0, i1, m00, m01, m10, m11);
                }
                __syncthreads();
            } else if (kind == RADJ_CX) {
                unsigned int c = (w >> 4u) & 0xFu;
                unsigned int t = (w >> 8u) & 0xFu;
                unsigned int lo_mask, hi_mask;
                radj_2q_masks(c, t, lo_mask, hi_mask);
                unsigned int c_bit = 1u << c;
                unsigned int t_bit = 1u << t;
                for (unsigned int k = tid; k < quad_len; k += RADJ_BLOCK) {
                    unsigned int idx = radj_insert_2bits(k, lo_mask, hi_mask);
                    unsigned int i0 = idx | c_bit;
                    unsigned int i1 = i0 | t_bit;
                    double tp = s_phi[i0]; s_phi[i0] = s_phi[i1]; s_phi[i1] = tp;
                    double tl = s_lam[i0]; s_lam[i0] = s_lam[i1]; s_lam[i1] = tl;
                }
                __syncthreads();
            } else if (kind == RADJ_CZ) {
                unsigned int q0 = (w >> 4u) & 0xFu;
                unsigned int q1 = (w >> 8u) & 0xFu;
                unsigned int lo_mask, hi_mask;
                radj_2q_masks(q0, q1, lo_mask, hi_mask);
                unsigned int both = (1u << q0) | (1u << q1);
                for (unsigned int k = tid; k < quad_len; k += RADJ_BLOCK) {
                    unsigned int i = radj_insert_2bits(k, lo_mask, hi_mask) | both;
                    s_phi[i] = -s_phi[i];
                    s_lam[i] = -s_lam[i];
                }
                __syncthreads();
            } else if (kind == RADJ_SWAP) {
                unsigned int q0 = (w >> 4u) & 0xFu;
                unsigned int q1 = (w >> 8u) & 0xFu;
                unsigned int lo_mask, hi_mask;
                radj_2q_masks(q0, q1, lo_mask, hi_mask);
                unsigned int b0 = 1u << q0;
                unsigned int b1 = 1u << q1;
                for (unsigned int k = tid; k < quad_len; k += RADJ_BLOCK) {
                    unsigned int idx = radj_insert_2bits(k, lo_mask, hi_mask);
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
                unsigned int lo_mask, hi_mask;
                radj_2q_masks(q0, q1, lo_mask, hi_mask);
                unsigned int b0 = 1u << q0;
                unsigned int b1 = 1u << q1;
                for (unsigned int k = tid; k < quad_len; k += RADJ_BLOCK) {
                    unsigned int idx = radj_insert_2bits(k, lo_mask, hi_mask);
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
