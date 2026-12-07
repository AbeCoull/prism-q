// Real IEEE-754 f64 dense statevector kernels (`double *state` of length 2^n).
// Shares `expand_2q`, `insert_zero_bits`, `insert_zero_bit`, `insert_zero_bit_u64`,
// `QubitList`, `UnitaryMeta`, `PAULI_GROUP_MASKS`, `measure_prob_one_finalize`, and
// `measure_decide` from `dense.cu` in the concatenated NVRTC translation unit.

#define RMIX_TILE_Q    {{RMIX_TILE_Q}}
#define RMIX_BLOCK_LOG {{RMIX_BLOCK_LOG}}
#define RMIX_MAX_OPS   {{RMIX_MAX_OPS}}
#define RMIX_MAX_COEFS {{RMIX_MAX_COEFS}}

#define RMIX_TILE       (1 << RMIX_TILE_Q)
#define RMIX_BLOCK      (1 << RMIX_BLOCK_LOG)
#define RMIX_PER_THREAD (RMIX_TILE / RMIX_BLOCK)

#define RMIX_MAT1    0
#define RMIX_DIAG1   1
#define RMIX_ANTI1   2
#define RMIX_CX      3
#define RMIX_SWAP    4
#define RMIX_DIAG2   5
#define RMIX_DENSE2Q 6

struct RealFusedMat { double v[16]; };
struct RealMixedOps {
    double c[RMIX_MAX_COEFS];
    unsigned int op[RMIX_MAX_OPS];
    unsigned char q[16];
    int num_ops;
};

__device__ __forceinline__ void real_apply2x2(
    double *state, unsigned long long i0, unsigned long long i1,
    double m00, double m01, double m10, double m11)
{
    double a = state[i0];
    double b = state[i1];
    state[i0] = fma(m00, a, m01 * b);
    state[i1] = fma(m10, a, m11 * b);
}

// ============================================================================
// Initialisation and scaling
// ============================================================================

extern "C" __global__ void real_set_initial_state(double *state) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        state[0] = 1.0;
    }
}

extern "C" __global__ void real_scale_state(
    double *state, unsigned long long dim, double scale)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) {
        state[i] *= scale;
    }
}

// ============================================================================
// Direct real gate kernels
// ============================================================================

extern "C" __global__ void real_apply_gate_1q(
    double *state, unsigned long long pair_count, int target,
    double m00, double m01, double m10, double m11)
{
    unsigned long long k = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= pair_count) return;
    unsigned long long mask = (1ULL << target) - 1ULL;
    unsigned long long i0 = ((k & ~mask) << 1) | (k & mask);
    unsigned long long i1 = i0 | (1ULL << target);
    real_apply2x2(state, i0, i1, m00, m01, m10, m11);
}

extern "C" __global__ void real_apply_diagonal_1q(
    double *state, unsigned long long pair_count, int target,
    double d0, double d1)
{
    unsigned long long k = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= pair_count) return;
    unsigned long long mask = (1ULL << target) - 1ULL;
    unsigned long long i0 = ((k & ~mask) << 1) | (k & mask);
    unsigned long long i1 = i0 | (1ULL << target);
    state[i0] *= d0;
    state[i1] *= d1;
}

extern "C" __global__ void real_apply_cx(
    double *state, unsigned long long pair_count, int control, int target)
{
    unsigned long long k = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= pair_count) return;
    unsigned long long idx = expand_2q(k, control, target);
    unsigned long long i0 = idx | (1ULL << control);
    unsigned long long i1 = i0 | (1ULL << target);
    double tmp = state[i0];
    state[i0] = state[i1];
    state[i1] = tmp;
}

extern "C" __global__ void real_apply_cz(
    double *state, unsigned long long pair_count, int q0, int q1)
{
    unsigned long long k = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= pair_count) return;
    unsigned long long idx = expand_2q(k, q0, q1);
    unsigned long long i = idx | (1ULL << q0) | (1ULL << q1);
    state[i] = -state[i];
}

extern "C" __global__ void real_apply_swap(
    double *state, unsigned long long pair_count, int q0, int q1)
{
    unsigned long long k = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= pair_count) return;
    unsigned long long idx = expand_2q(k, q0, q1);
    unsigned long long i01 = idx | (1ULL << q0);
    unsigned long long i10 = idx | (1ULL << q1);
    double tmp = state[i01];
    state[i01] = state[i10];
    state[i10] = tmp;
}

extern "C" __global__ void real_apply_fused_2q(
    double *state, unsigned long long pair_count, int q0, int q1,
    RealFusedMat mat)
{
    unsigned long long k = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= pair_count) return;
    unsigned long long idx = expand_2q(k, q0, q1);
    unsigned long long indices[4] = {
        idx,
        idx | (1ULL << q1),
        idx | (1ULL << q0),
        idx | (1ULL << q0) | (1ULL << q1),
    };
    double in[4];
    #pragma unroll
    for (int col = 0; col < 4; ++col) {
        in[col] = state[indices[col]];
    }
    #pragma unroll
    for (int row = 0; row < 4; ++row) {
        const double *r = mat.v + 4 * row;
        double acc = r[0] * in[0];
        acc = fma(r[1], in[1], acc);
        acc = fma(r[2], in[2], acc);
        acc = fma(r[3], in[3], acc);
        state[indices[row]] = acc;
    }
}

extern "C" __global__ void real_apply_mcu(
    double *state, unsigned long long iter_count,
    QubitList sorted, int num_sorted,
    unsigned long long ctrl_mask, unsigned long long tgt_mask,
    double m00, double m01, double m10, double m11)
{
    unsigned long long k = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= iter_count) return;
    unsigned long long idx = insert_zero_bits(k, sorted.q, num_sorted);
    unsigned long long i0 = idx | ctrl_mask;
    unsigned long long i1 = i0 | tgt_mask;
    real_apply2x2(state, i0, i1, m00, m01, m10, m11);
}

extern "C" __global__ void real_apply_mcu_phase(
    double *state, unsigned long long iter_count,
    QubitList sorted, int num_sorted,
    unsigned long long all_mask,
    double phase)
{
    unsigned long long k = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= iter_count) return;
    unsigned long long idx = insert_zero_bits(k, sorted.q, num_sorted);
    state[idx | all_mask] *= phase;
}

extern "C" __global__ void real_apply_unitary_nq(
    double *state, unsigned long long iter_count,
    UnitaryMeta meta, const double * __restrict__ mat)
{
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= iter_count) return;
    int k = meta.k;
    int dim = 1 << k;
    unsigned long long base = insert_zero_bits(tid, meta.sorted, k);
    double in[16];
    for (int c = 0; c < dim; ++c) {
        in[c] = state[base | meta.offsets[c]];
    }
    for (int r = 0; r < dim; ++r) {
        double acc = 0.0;
        const double *row = mat + r * dim;
        for (int c = 0; c < dim; ++c) {
            acc = fma(row[c], in[c], acc);
        }
        state[base | meta.offsets[r]] = acc;
    }
}

// Odd-Y real Pauli rotation: exp(-i * theta/2 * P) with popcount(xmask & zmask) odd.
// Because `i0 < i1` is not guaranteed when `pivot_bit` is the lowest set bit of `xmask`,
// the parity sign `s_ij` uses `i1 & zmask` (partner of `i0`) so the pair update
// `state[i0] = cos * a + (coeff * s_ij) * b`, `state[i1] = cos * b - (coeff * s_ij) * a`
// is exact regardless of index order.
extern "C" __global__ void real_apply_pauli_rot(
    double *state, unsigned long long pair_count,
    unsigned long long xmask, unsigned long long zmask, int pivot_bit,
    double cos_h, double coeff)
{
    unsigned long long k = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= pair_count) return;
    unsigned long long i0 = insert_zero_bit_u64(k, pivot_bit);
    unsigned long long i1 = i0 ^ xmask;
    double s_ij = (__popcll(i1 & zmask) & 1) ? -1.0 : 1.0;
    double kv = coeff * s_ij;
    double a = state[i0];
    double b = state[i1];
    state[i0] = fma(cos_h, a, kv * b);
    state[i1] = fma(cos_h, b, -kv * a);
}

// ============================================================================
// Mixed shared-memory tile (RMIX_TILE_Q = 12, 32 KiB SMEM, 3 blocks/SM)
// ============================================================================

__device__ __forceinline__ void real_swap_tile(double *tile, int i, int j) {
    double t = tile[i];
    tile[i] = tile[j];
    tile[j] = t;
}

extern "C" __launch_bounds__(RMIX_BLOCK, 3) __global__ void real_apply_mixed_tile(
    double *state, RealMixedOps ops)
{
    __shared__ double tile[RMIX_TILE];
    const int tid = (int)threadIdx.x;

    unsigned long long own = (unsigned long long)blockIdx.x;
    #pragma unroll
    for (int k = 0; k < RMIX_TILE_Q; ++k) {
        int q = (int)ops.q[k];
        own = ((own >> q) << (q + 1)) | (own & ((1ULL << q) - 1ULL));
    }
    #pragma unroll
    for (int k = 0; k < RMIX_BLOCK_LOG; ++k) {
        own |= (unsigned long long)((tid >> k) & 1) << (int)ops.q[k];
    }
    #pragma unroll
    for (int m = 0; m < RMIX_PER_THREAD; ++m) {
        unsigned long long h = own;
        #pragma unroll
        for (int k = RMIX_BLOCK_LOG; k < RMIX_TILE_Q; ++k) {
            h |= (unsigned long long)((m >> (k - RMIX_BLOCK_LOG)) & 1) << (int)ops.q[k];
        }
        tile[tid + m * RMIX_BLOCK] = state[h];
    }

    bool elementwise = true;
    const int num_ops = ops.num_ops;
    for (int i = 0; i < num_ops; ++i) {
        const unsigned int w = ops.op[i];
        const int kind = (int)(w & 7u);
        const int a = (int)((w >> 3) & 15u);
        const int b = (int)((w >> 7) & 15u);
        const bool flag = ((w >> 11) & 1u) != 0u;
        const double *c = ops.c + (w >> 12);

        const bool is_diag = (kind == RMIX_DIAG1) || (kind == RMIX_DIAG2);
        const bool diag_run = is_diag && i + 1 < num_ops
            && (((ops.op[i + 1] & 7u) == RMIX_DIAG1) || ((ops.op[i + 1] & 7u) == RMIX_DIAG2));
        const bool elem_op = diag_run || (is_diag && !flag);
        if (!(elem_op && elementwise)) __syncthreads();
        elementwise = elem_op;

        if (diag_run) {
            int end = i + 2;
            while (end < num_ops
                && (((ops.op[end] & 7u) == RMIX_DIAG1) || ((ops.op[end] & 7u) == RMIX_DIAG2))) {
                ++end;
            }
            #pragma unroll
            for (int m = 0; m < RMIX_PER_THREAD; ++m) {
                const int e = tid + m * RMIX_BLOCK;
                double value = tile[e];
                for (int j = i; j < end; ++j) {
                    const unsigned int dw = ops.op[j];
                    const int dk = (int)(dw & 7u);
                    const int da = (int)((dw >> 3) & 15u);
                    const int db = (int)((dw >> 7) & 15u);
                    const bool df = ((dw >> 11) & 1u) != 0u;
                    const double *dc = ops.c + (dw >> 12);
                    if (dk == RMIX_DIAG1) {
                        if (df) {
                            if ((e >> da) & 1) value = -value;
                        } else {
                            value *= ((e >> da) & 1) ? dc[1] : dc[0];
                        }
                    } else {
                        if (df) {
                            if ((e >> da) & (e >> db) & 1) value = -value;
                        } else {
                            int s = (((e >> da) & 1) << 1) | ((e >> db) & 1);
                            double d = s == 0 ? dc[0] : (s == 1 ? dc[1] : (s == 2 ? dc[2] : dc[3]));
                            value *= d;
                        }
                    }
                }
                tile[e] = value;
            }
            i = end - 1;
            continue;
        }

        if (kind == RMIX_MAT1) {
            const double m00 = c[0], m01 = c[1], m10 = c[2], m11 = c[3];
            #pragma unroll
            for (int m = 0; m < RMIX_PER_THREAD / 2; ++m) {
                int i0 = insert_zero_bit(tid + m * RMIX_BLOCK, a);
                int i1 = i0 | (1 << a);
                double x = tile[i0];
                double y = tile[i1];
                tile[i0] = fma(m00, x, m01 * y);
                tile[i1] = fma(m10, x, m11 * y);
            }
        } else if (kind == RMIX_DIAG1) {
            if (flag) {
                // Pure Z sign flip on bit a == 1 (0 coefs).
                #pragma unroll
                for (int m = 0; m < RMIX_PER_THREAD / 2; ++m) {
                    int e = insert_zero_bit(tid + m * RMIX_BLOCK, a) | (1 << a);
                    tile[e] = -tile[e];
                }
            } else {
                const double d0 = c[0], d1 = c[1];
                #pragma unroll
                for (int m = 0; m < RMIX_PER_THREAD; ++m) {
                    int e = tid + m * RMIX_BLOCK;
                    tile[e] *= ((e >> a) & 1) ? d1 : d0;
                }
            }
        } else if (kind == RMIX_ANTI1) {
            if (flag) {
                // Pure X swap (0 coefs).
                #pragma unroll
                for (int m = 0; m < RMIX_PER_THREAD / 2; ++m) {
                    int i0 = insert_zero_bit(tid + m * RMIX_BLOCK, a);
                    real_swap_tile(tile, i0, i0 | (1 << a));
                }
            } else {
                const double d0 = c[0], d1 = c[1];
                #pragma unroll
                for (int m = 0; m < RMIX_PER_THREAD / 2; ++m) {
                    int i0 = insert_zero_bit(tid + m * RMIX_BLOCK, a);
                    int i1 = i0 | (1 << a);
                    double x = tile[i0];
                    tile[i0] = d0 * tile[i1];
                    tile[i1] = d1 * x;
                }
            }
        } else if (kind == RMIX_CX || kind == RMIX_SWAP) {
            const int lo = a < b ? a : b;
            const int hi = a < b ? b : a;
            #pragma unroll
            for (int m = 0; m < RMIX_PER_THREAD / 4; ++m) {
                int x = insert_zero_bit(insert_zero_bit(tid + m * RMIX_BLOCK, lo), hi);
                if (kind == RMIX_CX) {
                    real_swap_tile(tile, x | (1 << a), x | (1 << a) | (1 << b));
                } else {
                    real_swap_tile(tile, x | (1 << a), x | (1 << b));
                }
            }
        } else if (kind == RMIX_DIAG2) {
            if (flag) {
                // Pure CZ sign flip (0 coefs).
                const int lo = a < b ? a : b;
                const int hi = a < b ? b : a;
                #pragma unroll
                for (int m = 0; m < RMIX_PER_THREAD / 4; ++m) {
                    int e = insert_zero_bit(insert_zero_bit(tid + m * RMIX_BLOCK, lo), hi)
                        | (1 << a) | (1 << b);
                    tile[e] = -tile[e];
                }
            } else {
                const double d0 = c[0], d1 = c[1], d2 = c[2], d3 = c[3];
                #pragma unroll
                for (int m = 0; m < RMIX_PER_THREAD; ++m) {
                    int e = tid + m * RMIX_BLOCK;
                    int s = (((e >> a) & 1) << 1) | ((e >> b) & 1);
                    double d = s == 0 ? d0 : (s == 1 ? d1 : (s == 2 ? d2 : d3));
                    tile[e] *= d;
                }
            }
        } else {
            // RMIX_DENSE2Q: 16 real FMAs per 4-tuple.
            const int lo = a < b ? a : b;
            const int hi = a < b ? b : a;
            #pragma unroll 1
            for (int m = 0; m < RMIX_PER_THREAD / 4; ++m) {
                int x = insert_zero_bit(insert_zero_bit(tid + m * RMIX_BLOCK, lo), hi);
                int idx[4] = { x, x | (1 << b), x | (1 << a), x | (1 << a) | (1 << b) };
                double in[4];
                #pragma unroll
                for (int col = 0; col < 4; ++col) {
                    in[col] = tile[idx[col]];
                }
                #pragma unroll
                for (int row = 0; row < 4; ++row) {
                    const double *r = c + 4 * row;
                    double acc = r[0] * in[0];
                    acc = fma(r[1], in[1], acc);
                    acc = fma(r[2], in[2], acc);
                    acc = fma(r[3], in[3], acc);
                    tile[idx[row]] = acc;
                }
            }
        }
    }
    if (!elementwise) __syncthreads();

    #pragma unroll
    for (int m = 0; m < RMIX_PER_THREAD; ++m) {
        unsigned long long h = own;
        #pragma unroll
        for (int k = RMIX_BLOCK_LOG; k < RMIX_TILE_Q; ++k) {
            h |= (unsigned long long)((m >> (k - RMIX_BLOCK_LOG)) & 1) << (int)ops.q[k];
        }
        state[h] = tile[tid + m * RMIX_BLOCK];
    }
}

// ============================================================================
// Measurement, probabilities, RDM, and Pauli expectations
// ============================================================================

extern "C" __global__ void real_compute_probabilities(
    const double *state, unsigned long long start, unsigned long long count,
    double norm_sq, double *out)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    double a = state[start + i];
    out[i] = (a * a) * norm_sq;
}

extern "C" __global__ void real_measure_prob_one(
    const double *state, unsigned long long dim, int qubit, double *out_partials)
{
    extern __shared__ double sdata[];
    unsigned long long tid = threadIdx.x;
    unsigned long long i = (unsigned long long)blockIdx.x * (blockDim.x * 2) + tid;
    double s = 0.0;
    if (i < dim && ((i >> qubit) & 1ULL)) {
        double a = state[i];
        s += a * a;
    }
    unsigned long long i2 = i + blockDim.x;
    if (i2 < dim && ((i2 >> qubit) & 1ULL)) {
        double a = state[i2];
        s += a * a;
    }
    sdata[tid] = s;
    __syncthreads();
    for (unsigned long long stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) sdata[tid] += sdata[tid + stride];
        __syncthreads();
    }
    if (tid == 0) out_partials[blockIdx.x] = sdata[0];
}

extern "C" __global__ void real_measure_collapse(
    double *state, unsigned long long dim, int qubit, int outcome)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    if ((int)((i >> qubit) & 1ULL) != outcome) {
        state[i] = 0.0;
    }
}

extern "C" __global__ void real_measure_collapse_logged(
    double *state, unsigned long long dim, int qubit, const double *log, int slot)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    int outcome = log[1 + slot] > 0.5 ? 1 : 0;
    if ((int)((i >> qubit) & 1ULL) != outcome) {
        state[i] = 0.0;
    } else if (log[0] > 1e32) {
        state[i] *= log[0];
    }
}

extern "C" __global__ void real_reset_fold_logged(
    double *state, unsigned long long pair_count, int qubit, const double *log, int slot)
{
    unsigned long long k = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= pair_count) return;
    unsigned long long mask = (1ULL << qubit) - 1ULL;
    unsigned long long i0 = ((k & ~mask) << 1) | (k & mask);
    unsigned long long i1 = i0 | (1ULL << qubit);
    double v = (log[1 + slot] > 0.5) ? state[i1] : state[i0];
    if (log[0] > 1e32) {
        v *= log[0];
    }
    state[i0] = v;
    state[i1] = 0.0;
}

extern "C" __global__ void real_reset_log_norm(double *log)
{
    if (threadIdx.x == 0 && blockIdx.x == 0 && log[0] > 1e32) {
        log[0] = 1.0;
    }
}

extern "C" __global__ void real_rdm_qubit(
    const double *state, unsigned long long pairs, int qubit, double *out_partials)
{
    extern __shared__ double sdata[];
    double *s0 = sdata;
    double *s1 = sdata + blockDim.x;
    double *sr = sdata + 2 * blockDim.x;
    unsigned long long tid = threadIdx.x;
    unsigned long long low_mask = (1ULL << qubit) - 1ULL;
    double p0 = 0.0, p1 = 0.0, rr = 0.0;
    unsigned long long p = (unsigned long long)blockIdx.x * (blockDim.x * 2) + tid;
    for (int rep = 0; rep < 2; ++rep) {
        if (p < pairs) {
            unsigned long long i0 = ((p & ~low_mask) << 1) | (p & low_mask);
            double a0 = state[i0];
            double a1 = state[i0 | (1ULL << qubit)];
            p0 += a0 * a0;
            p1 += a1 * a1;
            rr += a1 * a0;
        }
        p += blockDim.x;
    }
    s0[tid] = p0;
    s1[tid] = p1;
    sr[tid] = rr;
    __syncthreads();
    for (unsigned long long stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s0[tid] += s0[tid + stride];
            s1[tid] += s1[tid + stride];
            sr[tid] += sr[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_partials[3 * blockIdx.x + 0] = s0[0];
        out_partials[3 * blockIdx.x + 1] = s1[0];
        out_partials[3 * blockIdx.x + 2] = sr[0];
    }
}

extern "C" __global__ void real_rdm_qubit_finalize(
    const double *partials, unsigned int count, double norm_sq, double *out)
{
    extern __shared__ double sdata[];
    double *s0 = sdata;
    double *s1 = sdata + blockDim.x;
    double *sr = sdata + 2 * blockDim.x;
    unsigned int tid = threadIdx.x;
    double p0 = 0.0, p1 = 0.0, rr = 0.0;
    for (unsigned int i = tid; i < count; i += blockDim.x) {
        p0 += __ldcg(partials + 3 * i + 0);
        p1 += __ldcg(partials + 3 * i + 1);
        rr += __ldcg(partials + 3 * i + 2);
    }
    s0[tid] = p0;
    s1[tid] = p1;
    sr[tid] = rr;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s0[tid] += s0[tid + stride];
            s1[tid] += s1[tid + stride];
            sr[tid] += sr[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out[0] = s0[0] * norm_sq;
        out[1] = s1[0] * norm_sq;
        out[2] = sr[0] * norm_sq;
        out[3] = 0.0;
    }
}

extern "C" __global__ void real_pauli_expect(
    const double *state, unsigned long long dim,
    const unsigned long long *groups, unsigned int num_groups, unsigned int group_base,
    const unsigned long long *members, unsigned int num_masks, double *out_partials)
{
    __shared__ double warp_sums[PAULI_GROUP_MASKS][32];
    unsigned int g = group_base + blockIdx.y;
    unsigned long long x = groups[g];
    unsigned int start = (unsigned int)groups[num_groups + g];
    unsigned int count = (unsigned int)groups[num_groups + g + 1] - start;
    unsigned long long z[PAULI_GROUP_MASKS];
    double acc[PAULI_GROUP_MASKS];
    #pragma unroll
    for (int m = 0; m < PAULI_GROUP_MASKS; ++m) {
        z[m] = (unsigned int)m < count ? members[start + m] : 0ULL;
        acc[m] = 0.0;
    }
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    if (x == 0ULL) {
        for (unsigned long long j = tid; j < dim; j += stride) {
            double a = state[j];
            double p = a * a;
            #pragma unroll
            for (int m = 0; m < PAULI_GROUP_MASKS; ++m) {
                if ((unsigned int)m < count) {
                    double sign = (__popcll(j & z[m]) & 1) ? -1.0 : 1.0;
                    acc[m] += sign * p;
                }
            }
        }
    } else {
        int tz = __ffsll((long long)x) - 1;
        unsigned long long pairs = dim >> 1;
        for (unsigned long long k = tid; k < pairs; k += stride) {
            unsigned long long i0 = insert_zero_bit_u64(k, tz);
            unsigned long long i1 = i0 ^ x;
            double prod = state[i0] * state[i1];
            #pragma unroll
            for (int m = 0; m < PAULI_GROUP_MASKS; ++m) {
                if ((unsigned int)m < count) {
                    double sign = (__popcll(i0 & z[m]) & 1) ? -1.0 : 1.0;
                    acc[m] += sign * prod;
                }
            }
        }
    }
    unsigned int lane = threadIdx.x & 31;
    unsigned int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int m = 0; m < PAULI_GROUP_MASKS; ++m) {
        if ((unsigned int)m < count) {
            for (int offset = 16; offset > 0; offset >>= 1) {
                acc[m] += __shfl_down_sync(0xffffffffu, acc[m], offset);
            }
            if (lane == 0) warp_sums[m][warp] = acc[m];
        }
    }
    __syncthreads();
    if (warp == 0) {
        unsigned int num_warps = blockDim.x >> 5;
        for (unsigned int m = 0; m < count; ++m) {
            double v = lane < num_warps ? warp_sums[m][lane] : 0.0;
            for (int offset = 16; offset > 0; offset >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, offset);
            }
            if (lane == 0) {
                if (x != 0ULL) v *= 2.0;
                unsigned long long slot = members[num_masks + start + m] * gridDim.x + blockIdx.x;
                out_partials[slot] = v;
            }
        }
    }
}

extern "C" __global__ void real_pauli_expect_finalize(
    const double *partials, unsigned int blocks_per_mask, double norm_sq, double *out)
{
    extern __shared__ double sdata[];
    unsigned int mask = blockIdx.x;
    unsigned int tid = threadIdx.x;
    const double *row = partials + (unsigned long long)mask * blocks_per_mask;
    double acc = 0.0;
    for (unsigned int i = tid; i < blocks_per_mask; i += blockDim.x) {
        acc += __ldcg(row + i);
    }
    sdata[tid] = acc;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) sdata[tid] += sdata[tid + stride];
        __syncthreads();
    }
    if (tid == 0) {
        out[mask] = sdata[0] * norm_sq;
    }
}

__device__ __forceinline__ void real_sample_scan_block(
    const double *state, unsigned long long dim, unsigned long long start,
    double *incl, double *warp_base)
{
    int t = (int)threadIdx.x;
    for (int k = 0; k < SAMPLE_RUN; ++k) {
        int i = k * SAMPLE_THREADS + t;
        unsigned long long g = start + (unsigned long long)i;
        double w = 0.0;
        if (g < dim) {
            double a = state[g];
            w = __dmul_rn(a, a);
        }
        incl[SAMPLE_PAD(i)] = w;
    }
    __syncthreads();

    int first = t * SAMPLE_RUN;
    double run = 0.0;
    for (int j = 0; j < SAMPLE_RUN; ++j) {
        run += incl[SAMPLE_PAD(first + j)];
        incl[SAMPLE_PAD(first + j)] = run;
    }

    int lane = t & 31;
    int warp = t >> 5;
    double prefix = run;
    for (int off = 1; off < 32; off <<= 1) {
        double up = __shfl_up_sync(0xffffffffu, prefix, off);
        if (lane >= off) prefix += up;
    }
    double before = __shfl_up_sync(0xffffffffu, prefix, 1);
    if (lane == 0) before = 0.0;
    if (lane == 31) warp_base[warp] = prefix;
    __syncthreads();
    if (t == 0) {
        double acc = 0.0;
        for (int w = 0; w < SAMPLE_WARPS; ++w) {
            double total = warp_base[w];
            warp_base[w] = acc;
            acc += total;
        }
    }
    __syncthreads();

    double offset = warp_base[warp] + before;
    for (int j = 0; j < SAMPLE_RUN; ++j) {
        incl[SAMPLE_PAD(first + j)] += offset;
    }
    __syncthreads();
}

extern "C" __global__ void real_sample_block_sums(
    const double *state, unsigned long long dim, double *block_sums)
{
    __shared__ double incl[SAMPLE_PAD(SAMPLE_BLOCK)];
    __shared__ double warp_base[SAMPLE_WARPS];
    unsigned long long start = (unsigned long long)blockIdx.x << SAMPLE_BLOCK_LOG;
    real_sample_scan_block(state, dim, start, incl, warp_base);
    if (threadIdx.x == 0) block_sums[blockIdx.x] = incl[SAMPLE_PAD(SAMPLE_BLOCK - 1)];
}

extern "C" __global__ void real_sample_walk(
    const double *state, unsigned long long dim, const unsigned int *jobs,
    const double *r, unsigned int *out)
{
    __shared__ double incl[SAMPLE_PAD(SAMPLE_BLOCK)];
    __shared__ double warp_base[SAMPLE_WARPS];
    unsigned int block = jobs[3 * blockIdx.x];
    unsigned int lo = jobs[3 * blockIdx.x + 1];
    unsigned int hi = jobs[3 * blockIdx.x + 2];
    unsigned long long start = (unsigned long long)block << SAMPLE_BLOCK_LOG;
    real_sample_scan_block(state, dim, start, incl, warp_base);

    double total = incl[SAMPLE_PAD(SAMPLE_BLOCK - 1)];
    for (unsigned int j = lo + threadIdx.x; j < hi; j += blockDim.x) {
        double v = r[j];
        bool inside = v < total;
        int a = 0;
        int b = SAMPLE_BLOCK - 1;
        while (a < b) {
            int m = (a + b) >> 1;
            double c = incl[SAMPLE_PAD(m)];
            if (inside ? c > v : c >= total) {
                b = m;
            } else {
                a = m + 1;
            }
        }
        while (a > 0) {
            unsigned long long g = start + (unsigned long long)a;
            if (g < dim) {
                double x = state[g];
                if (__dmul_rn(x, x) != 0.0) break;
            }
            --a;
        }
        out[j] = (unsigned int)(start + (unsigned long long)a);
    }
}
