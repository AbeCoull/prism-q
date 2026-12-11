// L2-resident Hermitian-real f64 Pauli propagation kernels for n <= 128 qubits.
//
// Each term stores Hermitian P(x, z) = i^{popcount(x & z)} X^x Z^z with a single real f64
// coefficient in SoA layout (24 B/term for n <= 64, 40 B/term for 64 < n <= 128).

struct PpCliffordOp {
    unsigned int kind;
    unsigned int q0;
    unsigned int q1;
    unsigned int pad;
    double p0;
    double p1;
    double p2;
};

__device__ __forceinline__ unsigned long long pp_splitmix64(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

template <bool WIDE>
__device__ __forceinline__ unsigned long long pp_hash_key(
    unsigned long long x0,
    unsigned long long x1,
    unsigned long long z0,
    unsigned long long z1)
{
    unsigned long long h = pp_splitmix64(x0 ^ 0x243F6A8885A308D3ULL);
    h ^= pp_splitmix64(z0 + 0x13198A2E03707344ULL);
    if (WIDE) {
        h = pp_splitmix64(h ^ x1);
        h ^= pp_splitmix64(z1 + 0xA4093822299F31D0ULL);
    }
    return h;
}

template <bool WIDE>
__device__ __forceinline__ unsigned int pp_get_bit(
    unsigned long long w0, unsigned long long w1, unsigned int q)
{
    if (!WIDE || q < 64u) {
        return (unsigned int)((w0 >> q) & 1ULL);
    }
    return (unsigned int)((w1 >> (q - 64u)) & 1ULL);
}

template <bool WIDE>
__device__ __forceinline__ void pp_xor_bit(
    unsigned long long &w0, unsigned long long &w1, unsigned int q, unsigned int v)
{
    if (!v) return;
    if (!WIDE || q < 64u) {
        w0 ^= (1ULL << q);
    } else {
        w1 ^= (1ULL << (q - 64u));
    }
}

template <bool WIDE>
__device__ __forceinline__ int pp_rot_anticommutes(
    unsigned int rot_kind, unsigned int q0, unsigned int q1,
    unsigned long long gx0, unsigned long long gx1,
    unsigned long long gz0, unsigned long long gz1,
    unsigned long long x0, unsigned long long x1,
    unsigned long long z0, unsigned long long z1)
{
    if (rot_kind == 0u) {
        return (int)pp_get_bit<WIDE>(x0, x1, q0);
    } else if (rot_kind == 1u) {
        return (int)pp_get_bit<WIDE>(z0, z1, q0);
    } else if (rot_kind == 2u) {
        return (int)(pp_get_bit<WIDE>(x0, x1, q0) ^ pp_get_bit<WIDE>(z0, z1, q0));
    } else if (rot_kind == 3u) {
        return (int)(pp_get_bit<WIDE>(x0, x1, q0) ^ pp_get_bit<WIDE>(x0, x1, q1));
    }
    unsigned long long p = (x0 & gz0) ^ (z0 & gx0);
    int par = __popcll(p);
    if (WIDE) {
        par += __popcll((x1 & gz1) ^ (z1 & gx1));
    }
    return par & 1;
}

// Compute flipped Hermitian key and sign s_i in {-1, +1} for backward U^dag P U.
template <bool WIDE>
__device__ __forceinline__ double pp_rot_flip_and_sign(
    unsigned int rot_kind, unsigned int q0, unsigned int q1,
    unsigned long long gx0, unsigned long long gx1,
    unsigned long long gz0, unsigned long long gz1,
    unsigned int g_num_y,
    unsigned long long x0, unsigned long long x1,
    unsigned long long z0, unsigned long long z1,
    unsigned long long &fx0, unsigned long long &fx1,
    unsigned long long &fz0, unsigned long long &fz1)
{
    fx0 = x0;
    fx1 = x1;
    fz0 = z0;
    fz1 = z1;
    if (rot_kind == 0u) {
        unsigned int zq = pp_get_bit<WIDE>(z0, z1, q0);
        pp_xor_bit<WIDE>(fz0, fz1, q0, 1u);
        return zq ? 1.0 : -1.0;
    } else if (rot_kind == 1u) {
        unsigned int xq = pp_get_bit<WIDE>(x0, x1, q0);
        pp_xor_bit<WIDE>(fx0, fx1, q0, 1u);
        return xq ? -1.0 : 1.0;
    } else if (rot_kind == 2u) {
        unsigned int zq = pp_get_bit<WIDE>(z0, z1, q0);
        pp_xor_bit<WIDE>(fx0, fx1, q0, 1u);
        pp_xor_bit<WIDE>(fz0, fz1, q0, 1u);
        return zq ? -1.0 : 1.0;
    } else if (rot_kind == 3u) {
        unsigned int xa = pp_get_bit<WIDE>(x0, x1, q0);
        unsigned int za = pp_get_bit<WIDE>(z0, z1, q0);
        unsigned int xb = pp_get_bit<WIDE>(x0, x1, q1);
        unsigned int zb = pp_get_bit<WIDE>(z0, z1, q1);
        pp_xor_bit<WIDE>(fz0, fz1, q0, 1u);
        pp_xor_bit<WIDE>(fz0, fz1, q1, 1u);
        unsigned int has_y = (xa & za) | (xb & zb);
        return has_y ? 1.0 : -1.0;
    }
    fx0 = x0 ^ gx0;
    fz0 = z0 ^ gz0;
    if (WIDE) {
        fx1 = x1 ^ gx1;
        fz1 = z1 ^ gz1;
    }
    int py = __popcll(x0 & z0) + (WIDE ? __popcll(x1 & z1) : 0);
    int ppy = __popcll(fx0 & fz0) + (WIDE ? __popcll(fx1 & fz1) : 0);
    int cross = __popcll(gz0 & x0) + (WIDE ? __popcll(gz1 & x1) : 0);
    int k = (1 + (int)g_num_y + py - ppy + 2 * cross) & 3;
    return (k & 2) ? -1.0 : 1.0;
}

extern "C" __global__ void pp_fill_i32_neg1(int * __restrict__ buf, unsigned int n) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int stride = gridDim.x * blockDim.x;
    unsigned int n4 = n >> 2;
    int4 *buf4 = reinterpret_cast<int4 *>(buf);
    int4 val = make_int4(-1, -1, -1, -1);
    for (unsigned int i = idx; i < n4; i += stride) {
        buf4[i] = val;
    }
    unsigned int tail = (n4 << 2) + idx;
    if (tail < n) {
        buf[tail] = -1;
    }
}

template <bool WIDE>
__device__ void pp_clifford_noise_impl(
    unsigned long long * __restrict__ x0_arr,
    unsigned long long * __restrict__ x1_arr,
    unsigned long long * __restrict__ z0_arr,
    unsigned long long * __restrict__ z1_arr,
    double * __restrict__ c_arr,
    unsigned int n,
    const PpCliffordOp * __restrict__ ops,
    unsigned int num_ops)
{
    __shared__ PpCliffordOp s_ops[256];
    for (unsigned int k = threadIdx.x; k < num_ops; k += blockDim.x) {
        s_ops[k] = ops[k];
    }
    __syncthreads();

    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    unsigned long long x0 = x0_arr[idx];
    unsigned long long z0 = z0_arr[idx];
    unsigned long long x1 = WIDE ? x1_arr[idx] : 0ULL;
    unsigned long long z1 = WIDE ? z1_arr[idx] : 0ULL;
    double c = c_arr[idx];

    for (unsigned int k = 0u; k < num_ops; ++k) {
        unsigned int kind = s_ops[k].kind;
        unsigned int q0 = s_ops[k].q0;
        unsigned int q1 = s_ops[k].q1;

        if (kind == 0u) {
            unsigned int xq = pp_get_bit<WIDE>(x0, x1, q0);
            unsigned int zq = pp_get_bit<WIDE>(z0, z1, q0);
            if (xq & zq) c = -c;
            if (xq ^ zq) {
                pp_xor_bit<WIDE>(x0, x1, q0, 1u);
                pp_xor_bit<WIDE>(z0, z1, q0, 1u);
            }
        } else if (kind == 1u) {
            unsigned int xq = pp_get_bit<WIDE>(x0, x1, q0);
            unsigned int zq = pp_get_bit<WIDE>(z0, z1, q0);
            if (xq & (zq ^ 1u)) c = -c;
            pp_xor_bit<WIDE>(z0, z1, q0, xq);
        } else if (kind == 2u) {
            unsigned int xq = pp_get_bit<WIDE>(x0, x1, q0);
            unsigned int zq = pp_get_bit<WIDE>(z0, z1, q0);
            if (xq & zq) c = -c;
            pp_xor_bit<WIDE>(z0, z1, q0, xq);
        } else if (kind == 3u) {
            unsigned int xq = pp_get_bit<WIDE>(x0, x1, q0);
            unsigned int zq = pp_get_bit<WIDE>(z0, z1, q0);
            if (xq & zq) c = -c;
            pp_xor_bit<WIDE>(x0, x1, q0, zq);
        } else if (kind == 4u) {
            unsigned int xq = pp_get_bit<WIDE>(x0, x1, q0);
            unsigned int zq = pp_get_bit<WIDE>(z0, z1, q0);
            if ((xq ^ 1u) & zq) c = -c;
            pp_xor_bit<WIDE>(x0, x1, q0, zq);
        } else if (kind == 5u) {
            if (pp_get_bit<WIDE>(z0, z1, q0)) c = -c;
        } else if (kind == 6u) {
            if (pp_get_bit<WIDE>(x0, x1, q0) ^ pp_get_bit<WIDE>(z0, z1, q0)) c = -c;
        } else if (kind == 7u) {
            if (pp_get_bit<WIDE>(x0, x1, q0)) c = -c;
        } else if (kind == 8u) {
            unsigned int xc = pp_get_bit<WIDE>(x0, x1, q0);
            unsigned int zc = pp_get_bit<WIDE>(z0, z1, q0);
            unsigned int xt = pp_get_bit<WIDE>(x0, x1, q1);
            unsigned int zt = pp_get_bit<WIDE>(z0, z1, q1);
            if (xc & zt & ((zc ^ xt) ^ 1u)) c = -c;
            pp_xor_bit<WIDE>(x0, x1, q1, xc);
            pp_xor_bit<WIDE>(z0, z1, q0, zt);
        } else if (kind == 9u) {
            unsigned int xa = pp_get_bit<WIDE>(x0, x1, q0);
            unsigned int za = pp_get_bit<WIDE>(z0, z1, q0);
            unsigned int xb = pp_get_bit<WIDE>(x0, x1, q1);
            unsigned int zb = pp_get_bit<WIDE>(z0, z1, q1);
            if (xa & xb & (za ^ zb)) c = -c;
            pp_xor_bit<WIDE>(z0, z1, q0, xb);
            pp_xor_bit<WIDE>(z0, z1, q1, xa);
        } else if (kind == 10u) {
            unsigned int xa = pp_get_bit<WIDE>(x0, x1, q0);
            unsigned int xb = pp_get_bit<WIDE>(x0, x1, q1);
            if (xa ^ xb) {
                pp_xor_bit<WIDE>(x0, x1, q0, 1u);
                pp_xor_bit<WIDE>(x0, x1, q1, 1u);
            }
            unsigned int za = pp_get_bit<WIDE>(z0, z1, q0);
            unsigned int zb = pp_get_bit<WIDE>(z0, z1, q1);
            if (za ^ zb) {
                pp_xor_bit<WIDE>(z0, z1, q0, 1u);
                pp_xor_bit<WIDE>(z0, z1, q1, 1u);
            }
        } else if (kind == 11u) {
            if (pp_get_bit<WIDE>(x0, x1, q0) | pp_get_bit<WIDE>(z0, z1, q0)) {
                c *= s_ops[k].p0;
            }
        } else if (kind == 12u) {
            unsigned int any = pp_get_bit<WIDE>(x0, x1, q0) | pp_get_bit<WIDE>(z0, z1, q0)
                             | pp_get_bit<WIDE>(x0, x1, q1) | pp_get_bit<WIDE>(z0, z1, q1);
            if (any) c *= s_ops[k].p0;
        } else if (kind == 13u) {
            unsigned int xq = pp_get_bit<WIDE>(x0, x1, q0);
            unsigned int zq = pp_get_bit<WIDE>(z0, z1, q0);
            if (xq | zq) {
                double lam = (xq && !zq) ? s_ops[k].p0 : ((xq && zq) ? s_ops[k].p1 : s_ops[k].p2);
                c *= lam;
            }
        } else if (kind == 14u) {
            if (pp_get_bit<WIDE>(x0, x1, q0)) c *= s_ops[k].p0;
        } else if (kind == 15u) {
            unsigned int xq = pp_get_bit<WIDE>(x0, x1, q0);
            unsigned int zq = pp_get_bit<WIDE>(z0, z1, q0);
            if (xq ^ zq) {
                pp_xor_bit<WIDE>(x0, x1, q0, 1u);
                pp_xor_bit<WIDE>(z0, z1, q0, 1u);
                c *= (zq ? -s_ops[k].p0 : s_ops[k].p0);
            }
        } else if (kind == 16u) {
            unsigned int xa = pp_get_bit<WIDE>(x0, x1, q0);
            unsigned int xb = pp_get_bit<WIDE>(x0, x1, q1);
            if (xa ^ xb) {
                unsigned int za = pp_get_bit<WIDE>(z0, z1, q0);
                unsigned int zb = pp_get_bit<WIDE>(z0, z1, q1);
                unsigned int has_y = (xa & za) | (xb & zb);
                pp_xor_bit<WIDE>(z0, z1, q0, 1u);
                pp_xor_bit<WIDE>(z0, z1, q1, 1u);
                c *= (has_y ? s_ops[k].p0 : -s_ops[k].p0);
            }
        }
    }

    x0_arr[idx] = x0;
    z0_arr[idx] = z0;
    if (WIDE) {
        x1_arr[idx] = x1;
        z1_arr[idx] = z1;
    }
    c_arr[idx] = c;
}

extern "C" __global__ void pp_clifford_noise_n64(
    unsigned long long *x0, unsigned long long *x1,
    unsigned long long *z0, unsigned long long *z1,
    double *c, unsigned int n, const PpCliffordOp *ops, unsigned int num_ops)
{
    pp_clifford_noise_impl<false>(x0, x1, z0, z1, c, n, ops, num_ops);
}

extern "C" __global__ void pp_clifford_noise_n128(
    unsigned long long *x0, unsigned long long *x1,
    unsigned long long *z0, unsigned long long *z1,
    double *c, unsigned int n, const PpCliffordOp *ops, unsigned int num_ops)
{
    pp_clifford_noise_impl<true>(x0, x1, z0, z1, c, n, ops, num_ops);
}

template <bool WIDE>
__device__ void pp_hash_insert_impl(
    const unsigned long long * __restrict__ x0_arr,
    const unsigned long long * __restrict__ x1_arr,
    const unsigned long long * __restrict__ z0_arr,
    const unsigned long long * __restrict__ z1_arr,
    unsigned int n,
    unsigned int rot_kind, unsigned int q0, unsigned int q1,
    unsigned long long gx0, unsigned long long gx1,
    unsigned long long gz0, unsigned long long gz1,
    int * __restrict__ ht_idx,
    unsigned int ht_mask)
{
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    unsigned long long x0 = x0_arr[idx];
    unsigned long long z0 = z0_arr[idx];
    unsigned long long x1 = WIDE ? x1_arr[idx] : 0ULL;
    unsigned long long z1 = WIDE ? z1_arr[idx] : 0ULL;

    if (!pp_rot_anticommutes<WIDE>(rot_kind, q0, q1, gx0, gx1, gz0, gz1, x0, x1, z0, z1)) {
        return;
    }

    unsigned int slot = (unsigned int)pp_hash_key<WIDE>(x0, x1, z0, z1) & ht_mask;
    while (true) {
        if (atomicCAS(&ht_idx[slot], -1, (int)idx) == -1) {
            return;
        }
        slot = (slot + 1u) & ht_mask;
    }
}

extern "C" __global__ void pp_hash_insert_n64(
    const unsigned long long *x0, const unsigned long long *x1,
    const unsigned long long *z0, const unsigned long long *z1,
    unsigned int n, unsigned int rot_kind, unsigned int q0, unsigned int q1,
    unsigned long long gx0, unsigned long long gx1,
    unsigned long long gz0, unsigned long long gz1,
    int *ht_idx, unsigned int ht_mask)
{
    pp_hash_insert_impl<false>(
        x0, x1, z0, z1, n, rot_kind, q0, q1, gx0, gx1, gz0, gz1, ht_idx, ht_mask);
}

extern "C" __global__ void pp_hash_insert_n128(
    const unsigned long long *x0, const unsigned long long *x1,
    const unsigned long long *z0, const unsigned long long *z1,
    unsigned int n, unsigned int rot_kind, unsigned int q0, unsigned int q1,
    unsigned long long gx0, unsigned long long gx1,
    unsigned long long gz0, unsigned long long gz1,
    int *ht_idx, unsigned int ht_mask)
{
    pp_hash_insert_impl<true>(
        x0, x1, z0, z1, n, rot_kind, q0, q1, gx0, gx1, gz0, gz1, ht_idx, ht_mask);
}

template <bool WIDE>
__device__ void pp_rot_probe_emit_impl(
    unsigned long long * __restrict__ x0_arr,
    unsigned long long * __restrict__ x1_arr,
    unsigned long long * __restrict__ z0_arr,
    unsigned long long * __restrict__ z1_arr,
    const double * __restrict__ in_c,
    double * __restrict__ out_c,
    unsigned int n,
    unsigned int rot_kind, unsigned int q0, unsigned int q1,
    unsigned long long gx0, unsigned long long gx1,
    unsigned long long gz0, unsigned long long gz1,
    unsigned int g_num_y,
    double sin_t, double cos_t,
    const int * __restrict__ ht_idx,
    unsigned int ht_mask,
    unsigned int * __restrict__ d_count)
{
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int lane = threadIdx.x & 31u;

    int emit = 0;
    unsigned long long fx0 = 0ULL, fx1 = 0ULL, fz0 = 0ULL, fz1 = 0ULL;
    double fc = 0.0;

    if (idx < n) {
        unsigned long long x0 = x0_arr[idx];
        unsigned long long z0 = z0_arr[idx];
        unsigned long long x1 = WIDE ? x1_arr[idx] : 0ULL;
        unsigned long long z1 = WIDE ? z1_arr[idx] : 0ULL;
        double ci = in_c[idx];

        if (!pp_rot_anticommutes<WIDE>(rot_kind, q0, q1, gx0, gx1, gz0, gz1, x0, x1, z0, z1)) {
            out_c[idx] = ci;
        } else {
            double s_i = pp_rot_flip_and_sign<WIDE>(
                rot_kind, q0, q1, gx0, gx1, gz0, gz1, g_num_y,
                x0, x1, z0, z1, fx0, fx1, fz0, fz1);
            unsigned int slot = (unsigned int)pp_hash_key<WIDE>(fx0, fx1, fz0, fz1) & ht_mask;
            int found = -1;
            while (true) {
                int cand = ht_idx[slot];
                if (cand == -1) break;
                if (x0_arr[cand] == fx0 && z0_arr[cand] == fz0
                    && (!WIDE || (x1_arr[cand] == fx1 && z1_arr[cand] == fz1))) {
                    found = cand;
                    break;
                }
                slot = (slot + 1u) & ht_mask;
            }
            if (found >= 0) {
                // Since P -> P^G is an involution, partner j satisfies s_j = -s_i.
                out_c[idx] = fma(ci, cos_t, (-s_i * sin_t) * in_c[found]);
            } else {
                out_c[idx] = ci * cos_t;
                fc = s_i * ci * sin_t;
                emit = 1;
            }
        }
    }

    unsigned int mask = __ballot_sync(0xFFFFFFFFU, emit);
    unsigned int cnt = __popc(mask);
    unsigned int rank = __popc(mask & ((1u << lane) - 1u));
    unsigned int base = 0u;
    if (lane == 0u && cnt > 0u) base = atomicAdd(d_count, cnt);
    base = __shfl_sync(0xFFFFFFFFU, base, 0);
    if (emit) {
        unsigned int dst = base + rank;
        x0_arr[dst] = fx0;
        z0_arr[dst] = fz0;
        if (WIDE) {
            x1_arr[dst] = fx1;
            z1_arr[dst] = fz1;
        }
        out_c[dst] = fc;
    }
}

extern "C" __global__ void pp_rot_probe_emit_n64(
    unsigned long long *x0, unsigned long long *x1,
    unsigned long long *z0, unsigned long long *z1,
    const double *in_c, double *out_c, unsigned int n,
    unsigned int rot_kind, unsigned int q0, unsigned int q1,
    unsigned long long gx0, unsigned long long gx1,
    unsigned long long gz0, unsigned long long gz1,
    unsigned int g_num_y, double sin_t, double cos_t,
    const int *ht_idx, unsigned int ht_mask, unsigned int *d_count)
{
    pp_rot_probe_emit_impl<false>(
        x0, x1, z0, z1, in_c, out_c, n, rot_kind, q0, q1,
        gx0, gx1, gz0, gz1, g_num_y, sin_t, cos_t, ht_idx, ht_mask, d_count);
}

extern "C" __global__ void pp_rot_probe_emit_n128(
    unsigned long long *x0, unsigned long long *x1,
    unsigned long long *z0, unsigned long long *z1,
    const double *in_c, double *out_c, unsigned int n,
    unsigned int rot_kind, unsigned int q0, unsigned int q1,
    unsigned long long gx0, unsigned long long gx1,
    unsigned long long gz0, unsigned long long gz1,
    unsigned int g_num_y, double sin_t, double cos_t,
    const int *ht_idx, unsigned int ht_mask, unsigned int *d_count)
{
    pp_rot_probe_emit_impl<true>(
        x0, x1, z0, z1, in_c, out_c, n, rot_kind, q0, q1,
        gx0, gx1, gz0, gz1, g_num_y, sin_t, cos_t, ht_idx, ht_mask, d_count);
}

// Unified non-unital 1q damping/thermal channel:
// X -> lx * X, Y -> ly * Y, Z -> lz * Z + z_shift * I.
template <bool WIDE>
__device__ void pp_nonunital_p1_impl(
    const unsigned long long * __restrict__ x0_arr,
    const unsigned long long * __restrict__ x1_arr,
    const unsigned long long * __restrict__ z0_arr,
    const unsigned long long * __restrict__ z1_arr,
    const double * __restrict__ in_c,
    double * __restrict__ out_c,
    unsigned int n,
    unsigned int q,
    double lx, double ly, double lz,
    int * __restrict__ ht_idx,
    unsigned int ht_mask)
{
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    unsigned long long x0 = x0_arr[idx];
    unsigned long long z0 = z0_arr[idx];
    unsigned long long x1 = WIDE ? x1_arr[idx] : 0ULL;
    unsigned long long z1 = WIDE ? z1_arr[idx] : 0ULL;
    double ci = in_c[idx];

    unsigned int xq = pp_get_bit<WIDE>(x0, x1, q);
    unsigned int zq = pp_get_bit<WIDE>(z0, z1, q);
    if (!xq && !zq) {
        out_c[idx] = ci;
        unsigned int slot = (unsigned int)pp_hash_key<WIDE>(x0, x1, z0, z1) & ht_mask;
        while (true) {
            if (atomicCAS(&ht_idx[slot], -1, (int)idx) == -1) return;
            slot = (slot + 1u) & ht_mask;
        }
    } else if (xq && !zq) {
        out_c[idx] = ci * lx;
    } else if (xq && zq) {
        out_c[idx] = ci * ly;
    } else {
        out_c[idx] = ci * lz;
    }
}

extern "C" __global__ void pp_nonunital_p1_n64(
    const unsigned long long *x0, const unsigned long long *x1,
    const unsigned long long *z0, const unsigned long long *z1,
    const double *in_c, double *out_c, unsigned int n, unsigned int q,
    double lx, double ly, double lz, int *ht_idx, unsigned int ht_mask)
{
    pp_nonunital_p1_impl<false>(x0, x1, z0, z1, in_c, out_c, n, q, lx, ly, lz, ht_idx, ht_mask);
}

extern "C" __global__ void pp_nonunital_p1_n128(
    const unsigned long long *x0, const unsigned long long *x1,
    const unsigned long long *z0, const unsigned long long *z1,
    const double *in_c, double *out_c, unsigned int n, unsigned int q,
    double lx, double ly, double lz, int *ht_idx, unsigned int ht_mask)
{
    pp_nonunital_p1_impl<true>(x0, x1, z0, z1, in_c, out_c, n, q, lx, ly, lz, ht_idx, ht_mask);
}

template <bool WIDE>
__device__ void pp_nonunital_p2_impl(
    unsigned long long * __restrict__ x0_arr,
    unsigned long long * __restrict__ x1_arr,
    unsigned long long * __restrict__ z0_arr,
    unsigned long long * __restrict__ z1_arr,
    const double * __restrict__ in_c,
    double * __restrict__ out_c,
    unsigned int n,
    unsigned int q,
    double z_shift,
    const int * __restrict__ ht_idx,
    unsigned int ht_mask,
    unsigned int * __restrict__ d_count)
{
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int lane = threadIdx.x & 31u;

    int emit = 0;
    unsigned long long tx0 = 0ULL, tx1 = 0ULL, tz0 = 0ULL, tz1 = 0ULL;
    double shift_val = 0.0;

    if (idx < n) {
        unsigned long long x0 = x0_arr[idx];
        unsigned long long z0 = z0_arr[idx];
        unsigned long long x1 = WIDE ? x1_arr[idx] : 0ULL;
        unsigned long long z1 = WIDE ? z1_arr[idx] : 0ULL;
        unsigned int xq = pp_get_bit<WIDE>(x0, x1, q);
        unsigned int zq = pp_get_bit<WIDE>(z0, z1, q);
        if (!xq && zq) {
            tx0 = x0;
            tx1 = x1;
            tz0 = z0;
            tz1 = z1;
            pp_xor_bit<WIDE>(tz0, tz1, q, 1u);
            shift_val = z_shift * in_c[idx];
            unsigned int slot = (unsigned int)pp_hash_key<WIDE>(tx0, tx1, tz0, tz1) & ht_mask;
            int found = -1;
            while (true) {
                int cand = ht_idx[slot];
                if (cand == -1) break;
                if (x0_arr[cand] == tx0 && z0_arr[cand] == tz0
                    && (!WIDE || (x1_arr[cand] == tx1 && z1_arr[cand] == tz1))) {
                    found = cand;
                    break;
                }
                slot = (slot + 1u) & ht_mask;
            }
            if (found >= 0) {
                out_c[found] += shift_val;
            } else {
                emit = 1;
            }
        }
    }

    unsigned int mask = __ballot_sync(0xFFFFFFFFU, emit);
    unsigned int cnt = __popc(mask);
    unsigned int rank = __popc(mask & ((1u << lane) - 1u));
    unsigned int base = 0u;
    if (lane == 0u && cnt > 0u) base = atomicAdd(d_count, cnt);
    base = __shfl_sync(0xFFFFFFFFU, base, 0);
    if (emit) {
        unsigned int dst = base + rank;
        x0_arr[dst] = tx0;
        z0_arr[dst] = tz0;
        if (WIDE) {
            x1_arr[dst] = tx1;
            z1_arr[dst] = tz1;
        }
        out_c[dst] = shift_val;
    }
}

extern "C" __global__ void pp_nonunital_p2_n64(
    unsigned long long *x0, unsigned long long *x1,
    unsigned long long *z0, unsigned long long *z1,
    const double *in_c, double *out_c, unsigned int n, unsigned int q,
    double z_shift, const int *ht_idx, unsigned int ht_mask, unsigned int *d_count)
{
    pp_nonunital_p2_impl<false>(
        x0, x1, z0, z1, in_c, out_c, n, q, z_shift, ht_idx, ht_mask, d_count);
}

extern "C" __global__ void pp_nonunital_p2_n128(
    unsigned long long *x0, unsigned long long *x1,
    unsigned long long *z0, unsigned long long *z1,
    const double *in_c, double *out_c, unsigned int n, unsigned int q,
    double z_shift, const int *ht_idx, unsigned int ht_mask, unsigned int *d_count)
{
    pp_nonunital_p2_impl<true>(
        x0, x1, z0, z1, in_c, out_c, n, q, z_shift, ht_idx, ht_mask, d_count);
}

// Exact A* forward-reachability and flip-budget compaction (drops provably zero branches).
template <bool WIDE>
__device__ void pp_astar_filter_impl(
    const unsigned long long * __restrict__ in_x0,
    const unsigned long long * __restrict__ in_x1,
    const unsigned long long * __restrict__ in_z0,
    const unsigned long long * __restrict__ in_z1,
    const double * __restrict__ in_c,
    unsigned long long * __restrict__ out_x0,
    unsigned long long * __restrict__ out_x1,
    unsigned long long * __restrict__ out_z0,
    unsigned long long * __restrict__ out_z1,
    double * __restrict__ out_c,
    unsigned int n,
    unsigned long long fz0, unsigned long long fz1,
    unsigned long long fx0, unsigned long long fx1,
    unsigned long long fy0, unsigned long long fy1,
    unsigned long long bz0, unsigned long long bz1,
    unsigned long long bx0, unsigned long long bx1,
    unsigned long long by0, unsigned long long by1,
    unsigned int bad_budget,
    unsigned int flags,
    unsigned int * __restrict__ d_out_count)
{
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int lane = threadIdx.x & 31u;
    int keep = 0;
    unsigned long long x0 = 0ULL, x1 = 0ULL, z0 = 0ULL, z1 = 0ULL;
    double c = 0.0;

    if (idx < n) {
        x0 = in_x0[idx];
        z0 = in_z0[idx];
        if (WIDE) {
            x1 = in_x1[idx];
            z1 = in_z1[idx];
        }
        int alive = 1;
        if (flags & 1u) {
            unsigned long long hit = ((~x0 & z0) & fz0) | ((x0 & ~z0) & fx0) | ((x0 & z0) & fy0);
            if (WIDE) {
                hit |= ((~x1 & z1) & fz1) | ((x1 & ~z1) & fx1) | ((x1 & z1) & fy1);
            }
            if (hit != 0ULL) alive = 0;
        }
        if (alive && (flags & 2u)) {
            unsigned long long bad0 = (x0 & bz0) | (z0 & bx0) | ((x0 ^ z0) & by0);
            unsigned int bc = (unsigned int)__popcll(bad0);
            if (WIDE) {
                unsigned long long bad1 = (x1 & bz1) | (z1 & bx1) | ((x1 ^ z1) & by1);
                bc += (unsigned int)__popcll(bad1);
            }
            if (bc > bad_budget) alive = 0;
        }
        if (alive) {
            keep = 1;
            c = in_c[idx];
        }
    }

    unsigned int mask = __ballot_sync(0xFFFFFFFFU, keep);
    unsigned int cnt = __popc(mask);
    unsigned int rank = __popc(mask & ((1u << lane) - 1u));
    unsigned int base = 0u;
    if (lane == 0u && cnt > 0u) base = atomicAdd(d_out_count, cnt);
    base = __shfl_sync(0xFFFFFFFFU, base, 0);
    if (keep) {
        unsigned int dst = base + rank;
        out_x0[dst] = x0;
        out_z0[dst] = z0;
        if (WIDE) {
            out_x1[dst] = x1;
            out_z1[dst] = z1;
        }
        out_c[dst] = c;
    }
}

extern "C" __global__ void pp_astar_filter_n64(
    const unsigned long long *in_x0, const unsigned long long *in_x1,
    const unsigned long long *in_z0, const unsigned long long *in_z1,
    const double *in_c,
    unsigned long long *out_x0, unsigned long long *out_x1,
    unsigned long long *out_z0, unsigned long long *out_z1,
    double *out_c, unsigned int n,
    unsigned long long fz0, unsigned long long fz1,
    unsigned long long fx0, unsigned long long fx1,
    unsigned long long fy0, unsigned long long fy1,
    unsigned long long bz0, unsigned long long bz1,
    unsigned long long bx0, unsigned long long bx1,
    unsigned long long by0, unsigned long long by1,
    unsigned int bad_budget, unsigned int flags, unsigned int *d_out_count)
{
    pp_astar_filter_impl<false>(
        in_x0, in_x1, in_z0, in_z1, in_c, out_x0, out_x1, out_z0, out_z1, out_c, n,
        fz0, fz1, fx0, fx1, fy0, fy1, bz0, bz1, bx0, bx1, by0, by1,
        bad_budget, flags, d_out_count);
}

extern "C" __global__ void pp_astar_filter_n128(
    const unsigned long long *in_x0, const unsigned long long *in_x1,
    const unsigned long long *in_z0, const unsigned long long *in_z1,
    const double *in_c,
    unsigned long long *out_x0, unsigned long long *out_x1,
    unsigned long long *out_z0, unsigned long long *out_z1,
    double *out_c, unsigned int n,
    unsigned long long fz0, unsigned long long fz1,
    unsigned long long fx0, unsigned long long fx1,
    unsigned long long fy0, unsigned long long fy1,
    unsigned long long bz0, unsigned long long bz1,
    unsigned long long bx0, unsigned long long bx1,
    unsigned long long by0, unsigned long long by1,
    unsigned int bad_budget, unsigned int flags, unsigned int *d_out_count)
{
    pp_astar_filter_impl<true>(
        in_x0, in_x1, in_z0, in_z1, in_c, out_x0, out_x1, out_z0, out_z1, out_c, n,
        fz0, fz1, fx0, fx1, fy0, fy1, bz0, bz1, bx0, bx1, by0, by1,
        bad_budget, flags, d_out_count);
}

// 4 KiB SMEM 2-stage IEEE-754 magnitude histogram top-B truncator and epsilon pruner.
__device__ __forceinline__ unsigned int pp_hist_bin1(unsigned long long bits) {
    unsigned int exp = (unsigned int)((bits >> 52) & 0x7FFULL);
    if (exp < 960u) return 0u;
    if (exp >= 1024u) return 1023u;
    unsigned int top4 = (unsigned int)((bits >> 48) & 0xFULL);
    return ((exp - 960u) << 4) | top4;
}

__device__ __forceinline__ unsigned int pp_hist_bin2(
    unsigned long long bits, unsigned int b1_cut)
{
    if (b1_cut == 0u) {
        unsigned int exp = (unsigned int)((bits >> 52) & 0x7FFULL);
        return (exp < 960u) ? exp : 960u;
    }
    return (unsigned int)((bits >> 38) & 0x3FFULL);
}

extern "C" __global__ void pp_hist_s1(
    const double * __restrict__ c_arr, unsigned int n, unsigned int * __restrict__ d_hist1)
{
    __shared__ unsigned int s_hist[1024];
    unsigned int tid = threadIdx.x;
    for (unsigned int k = tid; k < 1024u; k += blockDim.x) s_hist[k] = 0u;
    __syncthreads();

    unsigned int idx = blockIdx.x * blockDim.x + tid;
    unsigned int stride = gridDim.x * blockDim.x;
    for (unsigned int i = idx; i < n; i += stride) {
        unsigned long long bits = (unsigned long long)__double_as_longlong(fabs(c_arr[i]));
        atomicAdd(&s_hist[pp_hist_bin1(bits)], 1u);
    }
    __syncthreads();

    for (unsigned int k = tid; k < 1024u; k += blockDim.x) {
        unsigned int v = s_hist[k];
        if (v) atomicAdd(&d_hist1[k], v);
    }
}

extern "C" __global__ void pp_find_cut_s1(
    const unsigned int * __restrict__ d_hist1,
    unsigned int quota,
    unsigned int * __restrict__ d_b1_cut,
    unsigned int * __restrict__ d_rem1,
    unsigned int * __restrict__ d_hist2)
{
    for (unsigned int k = threadIdx.x; k < 1024u; k += blockDim.x) {
        d_hist2[k] = 0u;
    }
    if (threadIdx.x == 0u) {
        unsigned int acc = 0u;
        unsigned int cut = 0u;
        unsigned int rem = quota;
        for (int b = 1023; b >= 0; --b) {
            unsigned int cnt = d_hist1[b];
            if (acc + cnt >= quota) {
                cut = (unsigned int)b;
                rem = quota - acc;
                break;
            }
            acc += cnt;
        }
        *d_b1_cut = cut;
        *d_rem1 = rem;
    }
}

extern "C" __global__ void pp_hist_s2(
    const double * __restrict__ c_arr,
    unsigned int n,
    const unsigned int * __restrict__ d_b1_cut,
    unsigned int * __restrict__ d_hist2)
{
    __shared__ unsigned int s_hist[1024];
    unsigned int tid = threadIdx.x;
    unsigned int b1_cut = *d_b1_cut;
    for (unsigned int k = tid; k < 1024u; k += blockDim.x) s_hist[k] = 0u;
    __syncthreads();

    unsigned int idx = blockIdx.x * blockDim.x + tid;
    unsigned int stride = gridDim.x * blockDim.x;
    for (unsigned int i = idx; i < n; i += stride) {
        unsigned long long bits = (unsigned long long)__double_as_longlong(fabs(c_arr[i]));
        if (pp_hist_bin1(bits) == b1_cut) {
            atomicAdd(&s_hist[pp_hist_bin2(bits, b1_cut)], 1u);
        }
    }
    __syncthreads();

    for (unsigned int k = tid; k < 1024u; k += blockDim.x) {
        unsigned int v = s_hist[k];
        if (v) atomicAdd(&d_hist2[k], v);
    }
}

extern "C" __global__ void pp_find_cut_s2(
    const unsigned int * __restrict__ d_hist2,
    const unsigned int * __restrict__ d_rem1,
    unsigned int * __restrict__ d_b2_cut,
    int * __restrict__ d_rem2,
    unsigned int * __restrict__ d_out_count)
{
    if (threadIdx.x == 0u) {
        unsigned int quota = *d_rem1;
        unsigned int acc = 0u;
        unsigned int cut = 0u;
        unsigned int rem = quota;
        for (int b = 1023; b >= 0; --b) {
            unsigned int cnt = d_hist2[b];
            if (acc + cnt >= quota) {
                cut = (unsigned int)b;
                rem = quota - acc;
                break;
            }
            acc += cnt;
        }
        *d_b2_cut = cut;
        *d_rem2 = (int)rem;
        *d_out_count = 0u;
    }
}

template <bool WIDE>
__device__ void pp_prune_top_b_impl(
    const unsigned long long * __restrict__ in_x0,
    const unsigned long long * __restrict__ in_x1,
    const unsigned long long * __restrict__ in_z0,
    const unsigned long long * __restrict__ in_z1,
    const double * __restrict__ in_c,
    unsigned long long * __restrict__ out_x0,
    unsigned long long * __restrict__ out_x1,
    unsigned long long * __restrict__ out_z0,
    unsigned long long * __restrict__ out_z1,
    double * __restrict__ out_c,
    unsigned int n,
    const unsigned int * __restrict__ d_b1_cut,
    const unsigned int * __restrict__ d_b2_cut,
    int * __restrict__ d_rem2,
    unsigned int * __restrict__ d_out_count,
    double * __restrict__ d_l1_disc,
    double * __restrict__ d_l2_disc)
{
    __shared__ double s_l1[256];
    __shared__ double s_l2[256];

    unsigned int tid = threadIdx.x;
    unsigned int idx = blockIdx.x * blockDim.x + tid;
    unsigned int lane = tid & 31u;
    unsigned int b1_cut = *d_b1_cut;
    unsigned int b2_cut = *d_b2_cut;

    int keep = 0;
    int is_tie = 0;
    double local_l1 = 0.0;
    double local_l2 = 0.0;
    unsigned long long x0 = 0ULL, x1 = 0ULL, z0 = 0ULL, z1 = 0ULL;
    double c = 0.0;
    double ac = 0.0;

    if (idx < n) {
        c = in_c[idx];
        ac = fabs(c);
        unsigned long long bits = (unsigned long long)__double_as_longlong(ac);
        unsigned int b1 = pp_hist_bin1(bits);
        if (b1 > b1_cut) {
            keep = 1;
        } else if (b1 == b1_cut) {
            unsigned int b2 = pp_hist_bin2(bits, b1_cut);
            if (b2 > b2_cut) {
                keep = 1;
            } else if (b2 == b2_cut) {
                is_tie = 1;
            }
        }
    }

    // Aggregate boundary-bin tie decrements per warp to avoid L2 atomic serialization
    // on uniform-angle circuits where many terms share identical magnitudes.
    unsigned int tie_mask = __ballot_sync(0xFFFFFFFFU, is_tie);
    if (tie_mask != 0u) {
        int rem_peek = __ldcg(d_rem2);
        if (rem_peek > 0) {
            unsigned int tie_cnt = __popc(tie_mask);
            unsigned int tie_rank = __popc(tie_mask & ((1u << lane) - 1u));
            int prev_base = 0;
            if (lane == 0u) prev_base = atomicSub(d_rem2, (int)tie_cnt);
            prev_base = __shfl_sync(0xFFFFFFFFU, prev_base, 0);
            if (is_tie && (prev_base - (int)tie_rank > 0)) {
                keep = 1;
            }
        }
    }

    if (idx < n) {
        if (keep) {
            x0 = in_x0[idx];
            z0 = in_z0[idx];
            if (WIDE) {
                x1 = in_x1[idx];
                z1 = in_z1[idx];
            }
        } else {
            local_l1 = ac;
            local_l2 = ac * ac;
        }
    }

    unsigned int mask = __ballot_sync(0xFFFFFFFFU, keep);
    unsigned int cnt = __popc(mask);
    unsigned int rank = __popc(mask & ((1u << lane) - 1u));
    unsigned int base = 0u;
    if (lane == 0u && cnt > 0u) base = atomicAdd(d_out_count, cnt);
    base = __shfl_sync(0xFFFFFFFFU, base, 0);
    if (keep) {
        unsigned int dst = base + rank;
        out_x0[dst] = x0;
        out_z0[dst] = z0;
        if (WIDE) {
            out_x1[dst] = x1;
            out_z1[dst] = z1;
        }
        out_c[dst] = c;
    }

    s_l1[tid] = local_l1;
    s_l2[tid] = local_l2;
    __syncthreads();
    for (unsigned int s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            s_l1[tid] += s_l1[tid + s];
            s_l2[tid] += s_l2[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        if (s_l1[0] != 0.0) atomicAdd(d_l1_disc, s_l1[0]);
        if (s_l2[0] != 0.0) atomicAdd(d_l2_disc, s_l2[0]);
    }
}

extern "C" __global__ void pp_prune_top_b_n64(
    const unsigned long long *in_x0, const unsigned long long *in_x1,
    const unsigned long long *in_z0, const unsigned long long *in_z1,
    const double *in_c,
    unsigned long long *out_x0, unsigned long long *out_x1,
    unsigned long long *out_z0, unsigned long long *out_z1,
    double *out_c, unsigned int n,
    const unsigned int *d_b1_cut, const unsigned int *d_b2_cut, int *d_rem2,
    unsigned int *d_out_count, double *d_l1_disc, double *d_l2_disc)
{
    pp_prune_top_b_impl<false>(
        in_x0, in_x1, in_z0, in_z1, in_c, out_x0, out_x1, out_z0, out_z1, out_c, n,
        d_b1_cut, d_b2_cut, d_rem2, d_out_count, d_l1_disc, d_l2_disc);
}

extern "C" __global__ void pp_prune_top_b_n128(
    const unsigned long long *in_x0, const unsigned long long *in_x1,
    const unsigned long long *in_z0, const unsigned long long *in_z1,
    const double *in_c,
    unsigned long long *out_x0, unsigned long long *out_x1,
    unsigned long long *out_z0, unsigned long long *out_z1,
    double *out_c, unsigned int n,
    const unsigned int *d_b1_cut, const unsigned int *d_b2_cut, int *d_rem2,
    unsigned int *d_out_count, double *d_l1_disc, double *d_l2_disc)
{
    pp_prune_top_b_impl<true>(
        in_x0, in_x1, in_z0, in_z1, in_c, out_x0, out_x1, out_z0, out_z1, out_c, n,
        d_b1_cut, d_b2_cut, d_rem2, d_out_count, d_l1_disc, d_l2_disc);
}

template <bool WIDE>
__device__ void pp_prune_eps_impl(
    const unsigned long long * __restrict__ in_x0,
    const unsigned long long * __restrict__ in_x1,
    const unsigned long long * __restrict__ in_z0,
    const unsigned long long * __restrict__ in_z1,
    const double * __restrict__ in_c,
    unsigned long long * __restrict__ out_x0,
    unsigned long long * __restrict__ out_x1,
    unsigned long long * __restrict__ out_z0,
    unsigned long long * __restrict__ out_z1,
    double * __restrict__ out_c,
    unsigned int n,
    double eps_sq,
    unsigned int * __restrict__ d_out_count,
    double * __restrict__ d_l1_disc,
    double * __restrict__ d_l2_disc)
{
    __shared__ double s_l1[256];
    __shared__ double s_l2[256];

    unsigned int tid = threadIdx.x;
    unsigned int idx = blockIdx.x * blockDim.x + tid;
    unsigned int lane = tid & 31u;
    int keep = 0;
    double local_l1 = 0.0;
    double local_l2 = 0.0;
    unsigned long long x0 = 0ULL, x1 = 0ULL, z0 = 0ULL, z1 = 0ULL;
    double c = 0.0;

    if (idx < n) {
        c = in_c[idx];
        double c2 = c * c;
        if (c2 >= eps_sq) {
            keep = 1;
            x0 = in_x0[idx];
            z0 = in_z0[idx];
            if (WIDE) {
                x1 = in_x1[idx];
                z1 = in_z1[idx];
            }
        } else {
            local_l1 = fabs(c);
            local_l2 = c2;
        }
    }

    unsigned int mask = __ballot_sync(0xFFFFFFFFU, keep);
    unsigned int cnt = __popc(mask);
    unsigned int rank = __popc(mask & ((1u << lane) - 1u));
    unsigned int base = 0u;
    if (lane == 0u && cnt > 0u) base = atomicAdd(d_out_count, cnt);
    base = __shfl_sync(0xFFFFFFFFU, base, 0);
    if (keep) {
        unsigned int dst = base + rank;
        out_x0[dst] = x0;
        out_z0[dst] = z0;
        if (WIDE) {
            out_x1[dst] = x1;
            out_z1[dst] = z1;
        }
        out_c[dst] = c;
    }

    s_l1[tid] = local_l1;
    s_l2[tid] = local_l2;
    __syncthreads();
    for (unsigned int s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            s_l1[tid] += s_l1[tid + s];
            s_l2[tid] += s_l2[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        if (s_l1[0] != 0.0) atomicAdd(d_l1_disc, s_l1[0]);
        if (s_l2[0] != 0.0) atomicAdd(d_l2_disc, s_l2[0]);
    }
}

extern "C" __global__ void pp_prune_eps_n64(
    const unsigned long long *in_x0, const unsigned long long *in_x1,
    const unsigned long long *in_z0, const unsigned long long *in_z1,
    const double *in_c,
    unsigned long long *out_x0, unsigned long long *out_x1,
    unsigned long long *out_z0, unsigned long long *out_z1,
    double *out_c, unsigned int n, double eps_sq,
    unsigned int *d_out_count, double *d_l1_disc, double *d_l2_disc)
{
    pp_prune_eps_impl<false>(
        in_x0, in_x1, in_z0, in_z1, in_c, out_x0, out_x1, out_z0, out_z1, out_c,
        n, eps_sq, d_out_count, d_l1_disc, d_l2_disc);
}

extern "C" __global__ void pp_prune_eps_n128(
    const unsigned long long *in_x0, const unsigned long long *in_x1,
    const unsigned long long *in_z0, const unsigned long long *in_z1,
    const double *in_c,
    unsigned long long *out_x0, unsigned long long *out_x1,
    unsigned long long *out_z0, unsigned long long *out_z1,
    double *out_c, unsigned int n, double eps_sq,
    unsigned int *d_out_count, double *d_l1_disc, double *d_l2_disc)
{
    pp_prune_eps_impl<true>(
        in_x0, in_x1, in_z0, in_z1, in_c, out_x0, out_x1, out_z0, out_z1, out_c,
        n, eps_sq, d_out_count, d_l1_disc, d_l2_disc);
}

template <bool WIDE>
__device__ void pp_expect_z_impl(
    const unsigned long long * __restrict__ x0_arr,
    const unsigned long long * __restrict__ x1_arr,
    const double * __restrict__ c_arr,
    unsigned int n,
    double * __restrict__ d_out)
{
    __shared__ double s_sum[256];
    unsigned int tid = threadIdx.x;
    unsigned int idx = blockIdx.x * blockDim.x + tid;
    unsigned int stride = gridDim.x * blockDim.x;
    double acc = 0.0;
    for (unsigned int i = idx; i < n; i += stride) {
        if (x0_arr[i] == 0ULL && (!WIDE || x1_arr[i] == 0ULL)) {
            acc += c_arr[i];
        }
    }
    s_sum[tid] = acc;
    __syncthreads();
    for (unsigned int s = 128u; s > 0u; s >>= 1) {
        if (tid < s) s_sum[tid] += s_sum[tid + s];
        __syncthreads();
    }
    if (tid == 0u && s_sum[0] != 0.0) {
        atomicAdd(d_out, s_sum[0]);
    }
}

extern "C" __global__ void pp_expect_z_n64(
    const unsigned long long *x0, const unsigned long long *x1,
    const double *c, unsigned int n, double *d_out)
{
    pp_expect_z_impl<false>(x0, x1, c, n, d_out);
}

extern "C" __global__ void pp_expect_z_n128(
    const unsigned long long *x0, const unsigned long long *x1,
    const double *c, unsigned int n, double *d_out)
{
    pp_expect_z_impl<true>(x0, x1, c, n, d_out);
}
