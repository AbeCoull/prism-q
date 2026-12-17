// ============================================================================
// Real Pauli-transfer matrix (PTM) density-matrix kernels.
//
// The `4^n` real `double` buffer stores orthonormal Pauli coordinates
// `c_P = Tr(P rho) / sqrt(2^n)` with DM qubit `q` at bits `(2*q, 2*q + 1)`
// (`0 = I, 1 = X, 2 = Y, 3 = Z`). A 32 KiB shared-memory tile holds 4,096
// doubles = 6 full DM qubits, absorbing 1q/2q unitaries and 1q/2q noise
// channels together in one VRAM pass.
// ============================================================================

#define PTM_OP_DIAG1  0u
#define PTM_OP_MAT1   1u
#define PTM_OP_CX     2u
#define PTM_OP_CZ     3u
#define PTM_OP_SWAP   4u
#define PTM_OP_DEPOL2 5u
#define PTM_OP_RZZ    6u
#define PTM_OP_MAT2   7u

struct PtmTileMeta {
    unsigned char tile_q[8];
    unsigned char outer_q[24];
    int k;
    int num_outer;
    int num_ops;
    unsigned int ops[64];
};

__device__ __forceinline__ unsigned long long ptm_iz_index(unsigned long long z, int n)
{
    unsigned long long out = 0ULL;
    for (int q = 0; q < n; ++q) {
        if ((z >> q) & 1ULL) out |= 3ULL << (2 * q);
    }
    return out;
}

// Fill the `2^n` `{I, Z}^n` entries of a zeroed `4^n` buffer with `val = 2^{-n/2}`.
extern "C" __global__ void ptm_init_zero(double * __restrict__ state, int n, double val)
{
    const unsigned long long z = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long dim = 1ULL << n;
    if (z >= dim) return;
    state[ptm_iz_index(z, n)] = val;
}

// Per-block partial sums of `c_P^2` for purity `Tr(rho^2)`. Finalize with
// `measure_prob_one_finalize`.
extern "C" __global__ void ptm_norm_sqr(
    const double * __restrict__ state, unsigned long long len, double * __restrict__ out_partials)
{
    extern __shared__ double sdata[];
    const unsigned int tid = threadIdx.x;
    const unsigned long long i = (unsigned long long)blockIdx.x * (blockDim.x * 2ULL) + tid;
    double s = 0.0;
    if (i < len) { double a = state[i]; s += a * a; }
    const unsigned long long i2 = i + blockDim.x;
    if (i2 < len) { double a = state[i2]; s += a * a; }
    sdata[tid] = s;
    __syncthreads();
    for (unsigned int stride = blockDim.x >> 1; stride > 0u; stride >>= 1) {
        if (tid < stride) sdata[tid] += sdata[tid + stride];
        __syncthreads();
    }
    if (tid == 0u) out_partials[blockIdx.x] = sdata[0];
}

// Extract the `2^n` `{I, Z}^n` coordinates for host FWHT probability readout.
extern "C" __global__ void ptm_extract_iz(
    const double * __restrict__ state, int n, double * __restrict__ out)
{
    const unsigned long long z = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long dim = 1ULL << n;
    if (z >= dim) return;
    out[z] = state[ptm_iz_index(z, n)];
}

// O(1)-per-observable Pauli expectation gather: `out[k] = state[indices[k]]`.
extern "C" __global__ void ptm_gather_indices(
    const double * __restrict__ state,
    const unsigned long long * __restrict__ indices,
    unsigned int count,
    double * __restrict__ out)
{
    const unsigned long long k = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= (unsigned long long)count) return;
    out[k] = state[indices[k]];
}

__device__ __forceinline__ unsigned long long ptm_tile_global_off(
    int local_idx, const unsigned char *tile_q, int k)
{
    unsigned long long off = 0ULL;
    for (int j = 0; j < k; ++j) {
        unsigned long long digit = (unsigned long long)((local_idx >> (2 * j)) & 3);
        off |= digit << (2 * (int)tile_q[j]);
    }
    return off;
}

__device__ __forceinline__ int ptm_insert_two_pairs(int g, int qa, int qb)
{
    int lo_s = 2 * (qa < qb ? qa : qb);
    int hi_s = 2 * (qa < qb ? qb : qa);
    int lo_mask = (1 << lo_s) - 1;
    int b1 = ((g >> lo_s) << (lo_s + 2)) | (g & lo_mask);
    int hi_mask = (1 << hi_s) - 1;
    return ((b1 >> hi_s) << (hi_s + 2)) | (b1 & hi_mask);
}

// Execute up to 64 PTM ops on up to 6 DM qubits (`tile_len <= 4096` f64s = 32 KiB SMEM)
// in a single global memory pass per tile.
extern "C" __global__ void ptm_apply_tile_6q(
    double * __restrict__ state,
    PtmTileMeta meta,
    const double * __restrict__ coefs)
{
    __shared__ double smem[4096];

    const int tid = (int)threadIdx.x;
    const int k = meta.k;
    const int tile_len = 1 << (2 * k);

    const unsigned long long outer = (unsigned long long)blockIdx.x;
    unsigned long long base = 0ULL;
    for (int j = 0; j < meta.num_outer; ++j) {
        unsigned long long digit = (outer >> (2 * j)) & 3ULL;
        base |= digit << (2 * (int)meta.outer_q[j]);
    }

    int any_nz = 0;
    for (int i = tid; i < tile_len; i += 256) {
        double v = state[base | ptm_tile_global_off(i, meta.tile_q, k)];
        smem[i] = v;
        if (v != 0.0) any_nz = 1;
    }
    if (!__syncthreads_or(any_nz)) return;

    bool need_sync_before_mix = false;
    for (int op_idx = 0; op_idx < meta.num_ops; ++op_idx) {
        const unsigned int word = meta.ops[op_idx];
        const unsigned int kind = word & 15u;
        const int qa = (int)((word >> 4) & 15u);
        const int qb = (int)((word >> 8) & 15u);
        const int coff = (int)(word >> 12);

        if (kind == PTM_OP_DIAG1) {
            const double d0 = __ldg(&coefs[coff]);
            const double d1 = __ldg(&coefs[coff + 1]);
            const double d2 = __ldg(&coefs[coff + 2]);
            const double d3 = __ldg(&coefs[coff + 3]);
            const int shift = 2 * qa;
            for (int i = tid; i < tile_len; i += 256) {
                int p = (i >> shift) & 3;
                double s = (p == 0) ? d0 : ((p == 1) ? d1 : ((p == 2) ? d2 : d3));
                if (s != 1.0) smem[i] *= s;
            }
            need_sync_before_mix = true;
            continue;
        }
        if (kind == PTM_OP_DEPOL2) {
            const double alpha = __ldg(&coefs[coff]);
            const int sa = 2 * qa;
            const int sb = 2 * qb;
            for (int i = tid; i < tile_len; i += 256) {
                int pa = (i >> sa) & 3;
                int pb = (i >> sb) & 3;
                if ((pa | pb) != 0) smem[i] *= alpha;
            }
            need_sync_before_mix = true;
            continue;
        }

        if (need_sync_before_mix) {
            __syncthreads();
            need_sync_before_mix = false;
        }

        if (kind == PTM_OP_MAT1) {
            const double *m = coefs + coff;
            double m00 = __ldg(&m[0]),  m01 = __ldg(&m[1]),  m02 = __ldg(&m[2]),  m03 = __ldg(&m[3]);
            double m10 = __ldg(&m[4]),  m11 = __ldg(&m[5]),  m12 = __ldg(&m[6]),  m13 = __ldg(&m[7]);
            double m20 = __ldg(&m[8]),  m21 = __ldg(&m[9]),  m22 = __ldg(&m[10]), m23 = __ldg(&m[11]);
            double m30 = __ldg(&m[12]), m31 = __ldg(&m[13]), m32 = __ldg(&m[14]), m33 = __ldg(&m[15]);
            const int shift = 2 * qa;
            const int mask = (1 << shift) - 1;
            const int stride = 1 << shift;
            const int groups4 = tile_len >> 2;
            for (int g = tid; g < groups4; g += 256) {
                int idx0 = ((g >> shift) << (shift + 2)) | (g & mask);
                double v0 = smem[idx0];
                double v1 = smem[idx0 + stride];
                double v2 = smem[idx0 + 2 * stride];
                double v3 = smem[idx0 + 3 * stride];
                smem[idx0]              = fma(m03, v3, fma(m02, v2, fma(m01, v1, m00 * v0)));
                smem[idx0 + stride]     = fma(m13, v3, fma(m12, v2, fma(m11, v1, m10 * v0)));
                smem[idx0 + 2 * stride] = fma(m23, v3, fma(m22, v2, fma(m21, v1, m20 * v0)));
                smem[idx0 + 3 * stride] = fma(m33, v3, fma(m32, v2, fma(m31, v1, m30 * v0)));
            }
        } else {
            const int sa = 1 << (2 * qa);
            const int sb = 1 << (2 * qb);
            const int groups16 = tile_len >> 4;
            if (kind == PTM_OP_CX) {
                for (int g = tid; g < groups16; g += 256) {
                    int b = ptm_insert_two_pairs(g, qa, qb);
                    double t;
                    // IY(2) <-> ZY(14)
                    t = smem[b | (2 * sb)]; smem[b | (2 * sb)] = smem[b | (3 * sa + 2 * sb)]; smem[b | (3 * sa + 2 * sb)] = t;
                    // IZ(3) <-> ZZ(15)
                    t = smem[b | (3 * sb)]; smem[b | (3 * sb)] = smem[b | (3 * sa + 3 * sb)]; smem[b | (3 * sa + 3 * sb)] = t;
                    // XI(4) <-> XX(5)
                    t = smem[b | sa]; smem[b | sa] = smem[b | (sa + sb)]; smem[b | (sa + sb)] = t;
                    // YI(8) <-> YX(9)
                    t = smem[b | (2 * sa)]; smem[b | (2 * sa)] = smem[b | (2 * sa + sb)]; smem[b | (2 * sa + sb)] = t;
                    // XY(6) <-> YZ(11)
                    t = smem[b | (sa + 2 * sb)]; smem[b | (sa + 2 * sb)] = smem[b | (2 * sa + 3 * sb)]; smem[b | (2 * sa + 3 * sb)] = t;
                    // XZ(7) <-> -YY(10)
                    double xz = smem[b | (sa + 3 * sb)];
                    double yy = smem[b | (2 * sa + 2 * sb)];
                    smem[b | (sa + 3 * sb)] = -yy;
                    smem[b | (2 * sa + 2 * sb)] = -xz;
                }
            } else if (kind == PTM_OP_CZ) {
                for (int g = tid; g < groups16; g += 256) {
                    int b = ptm_insert_two_pairs(g, qa, qb);
                    double t;
                    // IX(1) <-> ZX(13)
                    t = smem[b | sb]; smem[b | sb] = smem[b | (3 * sa + sb)]; smem[b | (3 * sa + sb)] = t;
                    // IY(2) <-> ZY(14)
                    t = smem[b | (2 * sb)]; smem[b | (2 * sb)] = smem[b | (3 * sa + 2 * sb)]; smem[b | (3 * sa + 2 * sb)] = t;
                    // XI(4) <-> XZ(7)
                    t = smem[b | sa]; smem[b | sa] = smem[b | (sa + 3 * sb)]; smem[b | (sa + 3 * sb)] = t;
                    // YI(8) <-> YZ(11)
                    t = smem[b | (2 * sa)]; smem[b | (2 * sa)] = smem[b | (2 * sa + 3 * sb)]; smem[b | (2 * sa + 3 * sb)] = t;
                    // XX(5) <-> YY(10)
                    t = smem[b | (sa + sb)]; smem[b | (sa + sb)] = smem[b | (2 * sa + 2 * sb)]; smem[b | (2 * sa + 2 * sb)] = t;
                    // XY(6) <-> -YX(9)
                    double xy = smem[b | (sa + 2 * sb)];
                    double yx = smem[b | (2 * sa + sb)];
                    smem[b | (sa + 2 * sb)] = -yx;
                    smem[b | (2 * sa + sb)] = -xy;
                }
            } else if (kind == PTM_OP_SWAP) {
                for (int g = tid; g < groups16; g += 256) {
                    int b = ptm_insert_two_pairs(g, qa, qb);
                    double t;
                    t = smem[b | sb]; smem[b | sb] = smem[b | sa]; smem[b | sa] = t;
                    t = smem[b | (2 * sb)]; smem[b | (2 * sb)] = smem[b | (2 * sa)]; smem[b | (2 * sa)] = t;
                    t = smem[b | (3 * sb)]; smem[b | (3 * sb)] = smem[b | (3 * sa)]; smem[b | (3 * sa)] = t;
                    t = smem[b | (sa + 2 * sb)]; smem[b | (sa + 2 * sb)] = smem[b | (2 * sa + sb)]; smem[b | (2 * sa + sb)] = t;
                    t = smem[b | (sa + 3 * sb)]; smem[b | (sa + 3 * sb)] = smem[b | (3 * sa + sb)]; smem[b | (3 * sa + sb)] = t;
                    t = smem[b | (2 * sa + 3 * sb)]; smem[b | (2 * sa + 3 * sb)] = smem[b | (3 * sa + 2 * sb)]; smem[b | (3 * sa + 2 * sb)] = t;
                }
            } else if (kind == PTM_OP_RZZ) {
                const double cs = __ldg(&coefs[coff]);
                const double sn = __ldg(&coefs[coff + 1]);
                for (int g = tid; g < groups16; g += 256) {
                    int b = ptm_insert_two_pairs(g, qa, qb);
                    double a0, b0;
                    // (IX, ZY)
                    a0 = smem[b | sb]; b0 = smem[b | (3 * sa + 2 * sb)];
                    smem[b | sb] = fma(-sn, b0, cs * a0);
                    smem[b | (3 * sa + 2 * sb)] = fma(sn, a0, cs * b0);
                    // (IY, ZX)
                    a0 = smem[b | (2 * sb)]; b0 = smem[b | (3 * sa + sb)];
                    smem[b | (2 * sb)] = fma(sn, b0, cs * a0);
                    smem[b | (3 * sa + sb)] = fma(-sn, a0, cs * b0);
                    // (XI, YZ)
                    a0 = smem[b | sa]; b0 = smem[b | (2 * sa + 3 * sb)];
                    smem[b | sa] = fma(-sn, b0, cs * a0);
                    smem[b | (2 * sa + 3 * sb)] = fma(sn, a0, cs * b0);
                    // (YI, XZ)
                    a0 = smem[b | (2 * sa)]; b0 = smem[b | (sa + 3 * sb)];
                    smem[b | (2 * sa)] = fma(sn, b0, cs * a0);
                    smem[b | (sa + 3 * sb)] = fma(-sn, a0, cs * b0);
                }
            } else if (kind == PTM_OP_MAT2) {
                const double *m = coefs + coff;
                for (int g = tid; g < groups16; g += 256) {
                    int b = ptm_insert_two_pairs(g, qa, qb);
                    double v[16];
                    #pragma unroll
                    for (int pa = 0; pa < 4; ++pa) {
                        #pragma unroll
                        for (int pb = 0; pb < 4; ++pb) {
                            v[4 * pa + pb] = smem[b | (pa * sa + pb * sb)];
                        }
                    }
                    #pragma unroll
                    for (int pa = 0; pa < 4; ++pa) {
                        #pragma unroll
                        for (int pb = 0; pb < 4; ++pb) {
                            int r = 4 * pa + pb;
                            double acc = 0.0;
                            #pragma unroll
                            for (int c = 0; c < 16; ++c) {
                                acc = fma(__ldg(&m[r * 16 + c]), v[c], acc);
                            }
                            smem[b | (pa * sa + pb * sb)] = acc;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    if (need_sync_before_mix) {
        __syncthreads();
    }

    for (int i = tid; i < tile_len; i += 256) {
        state[base | ptm_tile_global_off(i, meta.tile_q, k)] = smem[i];
    }
}
