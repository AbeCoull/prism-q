// ============================================================================
// Mixed shared-memory tile
// ============================================================================
//
// One block gathers the 2^MIX_TILE_Q amplitudes spanned by the tile qubits ops.q
// (ascending, every other bit fixed per block) and applies the op list to them. Op word:
// kind in bits 0..3, tile positions a and b in bits 3..7 and 7..11, a flag in bit 11,
// and the offset of its doubles in ops.c (or table index in diag_tables for
// MIX_DIAG_TABLE) from bit 12. For MIX_MAT1, b selects one of eight real/imaginary entry
// forms (4 packed doubles, half of a general multiply). For MIX_DIAG1 and MIX_ANTI1, a
// nonzero b (or flag on MIX_ANTI1) packs cardinal Clifford phase codes {+1,-1,+i,-i}
// applied without FP64 arithmetic. Thread t owns tile entries t + m * MIX_BLOCK for the
// gather, scatter, elementwise diagonal ops, and folded phase tables, so consecutive
// elementwise ops skip barriers.

#define MIX_TILE        (1 << MIX_TILE_Q)
#define MIX_BLOCK       (1 << MIX_BLOCK_LOG)
#define MIX_PER_THREAD  (MIX_TILE / MIX_BLOCK)
#define MIX_MAT1  0
#define MIX_DIAG1 1
#define MIX_ANTI1 2
#define MIX_CX    3
#define MIX_SWAP  4
#define MIX_DIAG2      5
#define MIX_DENSE2Q    6
#define MIX_DIAG_TABLE 7
#define MIX_FORM_REAL      1
#define MIX_FORM_RX        2
#define MIX_FORM_COL_IMAG  3
#define MIX_FORM_ROW_IMAG  4
#define MIX_FORM_ROW0_IMAG 5
#define MIX_FORM_COL0_IMAG 6
#define MIX_FORM_IMAG      7
#define MIX_FORM_ANTI_RX   8

__device__ __forceinline__ int insert_zero_bit(int k, int bit)
{
    return ((k >> bit) << (bit + 1)) | (k & ((1 << bit) - 1));
}

template <bool I00, bool I01, bool I10, bool I11>
__device__ __forceinline__ void apply_mat1_form(
    double2 *tile, int tid, int a, double a0, double a1, double a2, double a3)
{
    #pragma unroll
    for (int m = 0; m < MIX_PER_THREAD / 2; ++m) {
        int i0 = insert_zero_bit(tid + m * MIX_BLOCK, a);
        int i1 = i0 | (1 << a);
        double2 x = tile[i0], y = tile[i1];
        double r0 = (I00 ? -a0 * x.y : a0 * x.x) + (I01 ? -a1 * y.y : a1 * y.x);
        double i0v = (I00 ? a0 * x.x : a0 * x.y) + (I01 ? a1 * y.x : a1 * y.y);
        double r1 = (I10 ? -a2 * x.y : a2 * x.x) + (I11 ? -a3 * y.y : a3 * y.x);
        double i1v = (I10 ? a2 * x.x : a2 * x.y) + (I11 ? a3 * y.x : a3 * y.y);
        tile[i0] = make_double2(r0, i0v);
        tile[i1] = make_double2(r1, i1v);
    }
}

__device__ __forceinline__ void swap_entries(double2 *tile, int i, int j)
{
    double2 t = tile[i];
    tile[i] = tile[j];
    tile[j] = t;
}

__device__ __forceinline__ void apply_block2q_pair_gauss(
    double2 *tile, int i0, int i1, const double *c)
{
    double2 v0 = tile[i0];
    double2 v1 = tile[i1];
    double s0 = v0.x + v0.y;
    double s1 = v1.x + v1.y;
    double k1 = fma(c[3], s1, c[0] * s0);
    double k2 = fma(c[4], v1.x, c[1] * v0.x);
    double k3 = fma(c[5], v1.y, c[2] * v0.y);
    tile[i0] = make_double2(k1 - k3, k1 + k2);
    k1 = fma(c[9], s1, c[6] * s0);
    k2 = fma(c[10], v1.x, c[7] * v0.x);
    k3 = fma(c[11], v1.y, c[8] * v0.y);
    tile[i1] = make_double2(k1 - k3, k1 + k2);
}

template <bool AUX>
__device__ __forceinline__ void apply_mixed_tile_body(
    double2 *state, MixedOps ops, const double2 * __restrict__ diag_tables,
    unsigned long long outer_pinned_mask, unsigned long long outer_pinned_val,
    unsigned long long state_stride_and_flags)
{
    __shared__ double2 tile[MIX_TILE];
    const int tid = (int)threadIdx.x;
    const unsigned long long state_stride = AUX ? (state_stride_and_flags & ~(1ULL << 63)) : 0ULL;
    const bool zero_skip = AUX && ((state_stride_and_flags >> 63) != 0ULL);
    double2 *batch_state = AUX ? (state + (unsigned long long)blockIdx.y * state_stride) : state;

    unsigned long long own = blockIdx.x;
    if (!AUX || outer_pinned_mask == 0ULL) {
        #pragma unroll
        for (int k = 0; k < MIX_TILE_Q; ++k) {
            int q = ops.q[k];
            own = ((own >> q) << (q + 1)) | (own & ((1ULL << q) - 1ULL));
        }
    } else {
        unsigned long long fixed = outer_pinned_mask;
        #pragma unroll
        for (int k = 0; k < MIX_TILE_Q; ++k) {
            fixed |= (1ULL << ops.q[k]);
        }
        while (fixed != 0ULL) {
            int q = __ffsll((long long)fixed) - 1;
            own = ((own >> q) << (q + 1)) | (own & ((1ULL << q) - 1ULL));
            fixed &= fixed - 1ULL;
        }
        own |= outer_pinned_val;
    }
    #pragma unroll
    for (int k = 0; k < MIX_BLOCK_LOG; ++k) {
        own |= (unsigned long long)((tid >> k) & 1) << ops.q[k];
    }
    bool synced_after_gather = false;
    if (zero_skip) {
        unsigned long long nz_bits = 0ULL;
        #pragma unroll
        for (int m = 0; m < MIX_PER_THREAD; ++m) {
            unsigned long long h = own;
            #pragma unroll
            for (int k = MIX_BLOCK_LOG; k < MIX_TILE_Q; ++k) {
                h |= (unsigned long long)((m >> (k - MIX_BLOCK_LOG)) & 1) << ops.q[k];
            }
            double2 v = batch_state[h];
            tile[tid + m * MIX_BLOCK] = v;
            nz_bits |= ((unsigned long long)__double_as_longlong(v.x) & 0x7FFFFFFFFFFFFFFFULL)
                     | ((unsigned long long)__double_as_longlong(v.y) & 0x7FFFFFFFFFFFFFFFULL);
        }
        if (!__syncthreads_or(nz_bits != 0ULL)) return;
        synced_after_gather = true;
    } else {
        #pragma unroll
        for (int m = 0; m < MIX_PER_THREAD; ++m) {
            unsigned long long h = own;
            #pragma unroll
            for (int k = MIX_BLOCK_LOG; k < MIX_TILE_Q; ++k) {
                h |= (unsigned long long)((m >> (k - MIX_BLOCK_LOG)) & 1) << ops.q[k];
            }
            tile[tid + m * MIX_BLOCK] = batch_state[h];
        }
    }

    bool elementwise = true;
    const int num_ops = ops.num_ops;
    for (int i = 0; i < num_ops; ++i) {
        const unsigned int w = ops.op[i];
        const int kind = w & 7;
        const int a = (w >> 3) & 15;
        const int b = (w >> 7) & 15;
        const bool flag = (w >> 11) & 1;
        const double *c = ops.c + (w >> 12);
        const bool is_diag = kind == MIX_DIAG1 || kind == MIX_DIAG2;
        const bool is_pauli_rot = (kind == MIX_DIAG_TABLE) && flag;
        const bool diag_run = is_diag && i + 1 < num_ops
            && ((ops.op[i + 1] & 7) == MIX_DIAG1 || (ops.op[i + 1] & 7) == MIX_DIAG2);
        const bool elem_op = diag_run || (kind == MIX_DIAG_TABLE && !flag)
            || (is_pauli_rot && a == 15) || (is_diag && !flag);
        if ((i > 0 || !synced_after_gather) && !(elem_op && elementwise)) __syncthreads();
        elementwise = elem_op;

        if (diag_run) {
            int end = i + 2;
            while (end < num_ops && ((ops.op[end] & 7) == MIX_DIAG1 || (ops.op[end] & 7) == MIX_DIAG2)) ++end;
            for (int m = 0; m < MIX_PER_THREAD; ++m) {
                const int e = tid + m * MIX_BLOCK;
                double2 value = tile[e];
                for (int j = i; j < end; ++j) {
                    const unsigned int dw = ops.op[j];
                    const int dk = dw & 7;
                    const int da = (dw >> 3) & 15;
                    const int db = (dw >> 7) & 15;
                    const bool df = (dw >> 11) & 1;
                    const double *dc = ops.c + (dw >> 12);
                    if (dk == MIX_DIAG1) {
                        if (db != 0) {
                            if (df) {
                                if ((e >> da) & 1) value = mul_unit_axis(value, db);
                            } else {
                                int code = ((e >> da) & 1) ? (db >> 2) : (db & 3);
                                value = mul_unit_axis(value, code);
                            }
                        } else {
                            const double2 d1 = make_double2(dc[2], dc[3]);
                            if (df) {
                                if ((e >> da) & 1) value = cmul(value, d1);
                            } else {
                                const double2 d0 = make_double2(dc[0], dc[1]);
                                value = cmul(value, ((e >> da) & 1) ? d1 : d0);
                            }
                        }
                    } else {
                        const double2 d3 = make_double2(dc[6], dc[7]);
                        if (df) {
                            if ((e >> da) & (e >> db) & 1) value = cmul(value, d3);
                        } else {
                            const double2 d0 = make_double2(dc[0], dc[1]);
                            const double2 d1 = make_double2(dc[2], dc[3]);
                            const double2 d2 = make_double2(dc[4], dc[5]);
                            int s = (((e >> da) & 1) << 1) | ((e >> db) & 1);
                            double2 d = s == 0 ? d0 : s == 1 ? d1 : s == 2 ? d2 : d3;
                            value = cmul(value, d);
                        }
                    }
                }
                tile[e] = value;
            }
            i = end - 1;
            continue;
        }

        if (kind == MIX_MAT1) {
            if (b != 0) {
                const double a0 = c[0], a1 = c[1], a2 = c[2], a3 = c[3];
                switch (b) {
                case MIX_FORM_REAL:
                    apply_mat1_form<false, false, false, false>(tile, tid, a, a0, a1, a2, a3);
                    break;
                case MIX_FORM_RX:
                    apply_mat1_form<false, true, true, false>(tile, tid, a, a0, a1, a2, a3);
                    break;
                case MIX_FORM_COL_IMAG:
                    apply_mat1_form<false, true, false, true>(tile, tid, a, a0, a1, a2, a3);
                    break;
                case MIX_FORM_ROW_IMAG:
                    apply_mat1_form<false, false, true, true>(tile, tid, a, a0, a1, a2, a3);
                    break;
                case MIX_FORM_ROW0_IMAG:
                    apply_mat1_form<true, true, false, false>(tile, tid, a, a0, a1, a2, a3);
                    break;
                case MIX_FORM_COL0_IMAG:
                    apply_mat1_form<true, false, true, false>(tile, tid, a, a0, a1, a2, a3);
                    break;
                case MIX_FORM_IMAG:
                    apply_mat1_form<true, true, true, true>(tile, tid, a, a0, a1, a2, a3);
                    break;
                default:
                    apply_mat1_form<true, false, false, true>(tile, tid, a, a0, a1, a2, a3);
                    break;
                }
            } else {
                const double m00r = c[0], m00i = c[1], m01r = c[2], m01i = c[3];
                const double m10r = c[4], m10i = c[5], m11r = c[6], m11i = c[7];
                #pragma unroll
                for (int m = 0; m < MIX_PER_THREAD / 2; ++m) {
                    int i0 = insert_zero_bit(tid + m * MIX_BLOCK, a);
                    int i1 = i0 | (1 << a);
                    double2 x = tile[i0];
                    double2 y = tile[i1];
                    tile[i0] = make_double2(
                        m00r * x.x - m00i * x.y + m01r * y.x - m01i * y.y,
                        m00r * x.y + m00i * x.x + m01r * y.y + m01i * y.x);
                    tile[i1] = make_double2(
                        m10r * x.x - m10i * x.y + m11r * y.x - m11i * y.y,
                        m10r * x.y + m10i * x.x + m11r * y.y + m11i * y.x);
                }
            }
        } else if (kind == MIX_DIAG1) {
            if (b != 0) {
                if (flag) {
                    #pragma unroll
                    for (int m = 0; m < MIX_PER_THREAD / 2; ++m) {
                        int e = insert_zero_bit(tid + m * MIX_BLOCK, a) | (1 << a);
                        tile[e] = mul_unit_axis(tile[e], b);
                    }
                } else {
                    const int c0 = b & 3, c1 = b >> 2;
                    #pragma unroll
                    for (int m = 0; m < MIX_PER_THREAD; ++m) {
                        int e = tid + m * MIX_BLOCK;
                        tile[e] = mul_unit_axis(tile[e], ((e >> a) & 1) ? c1 : c0);
                    }
                }
            } else {
                const double2 d1 = make_double2(c[2], c[3]);
                if (flag) {
                    #pragma unroll
                    for (int m = 0; m < MIX_PER_THREAD / 2; ++m) {
                        int e = insert_zero_bit(tid + m * MIX_BLOCK, a) | (1 << a);
                        tile[e] = cmul(tile[e], d1);
                    }
                } else {
                    const double2 d0 = make_double2(c[0], c[1]);
                    #pragma unroll
                    for (int m = 0; m < MIX_PER_THREAD; ++m) {
                        int e = tid + m * MIX_BLOCK;
                        double2 d = ((e >> a) & 1) ? d1 : d0;
                        tile[e] = cmul(tile[e], d);
                    }
                }
            }
        } else if (kind == MIX_ANTI1) {
            if (flag) {
                if (b == 0) {
                    #pragma unroll
                    for (int m = 0; m < MIX_PER_THREAD / 2; ++m) {
                        int i0 = insert_zero_bit(tid + m * MIX_BLOCK, a);
                        swap_entries(tile, i0, i0 | (1 << a));
                    }
                } else {
                    const int c0 = b & 3, c1 = b >> 2;
                    #pragma unroll
                    for (int m = 0; m < MIX_PER_THREAD / 2; ++m) {
                        int i0 = insert_zero_bit(tid + m * MIX_BLOCK, a);
                        int i1 = i0 | (1 << a);
                        double2 x = tile[i0], y = tile[i1];
                        tile[i0] = mul_unit_axis(y, c0);
                        tile[i1] = mul_unit_axis(x, c1);
                    }
                }
            } else {
                const double2 d0 = make_double2(c[0], c[1]);
                const double2 d1 = make_double2(c[2], c[3]);
                #pragma unroll
                for (int m = 0; m < MIX_PER_THREAD / 2; ++m) {
                    int i0 = insert_zero_bit(tid + m * MIX_BLOCK, a);
                    int i1 = i0 | (1 << a);
                    double2 x = tile[i0];
                    tile[i0] = cmul(d0, tile[i1]);
                    tile[i1] = cmul(d1, x);
                }
            }
        } else if (kind == MIX_CX || kind == MIX_SWAP) {
            const int lo = a < b ? a : b;
            const int hi = a < b ? b : a;
            #pragma unroll
            for (int m = 0; m < MIX_PER_THREAD / 4; ++m) {
                int x = insert_zero_bit(insert_zero_bit(tid + m * MIX_BLOCK, lo), hi);
                if (kind == MIX_CX) {
                    swap_entries(tile, x | (1 << a), x | (1 << a) | (1 << b));
                } else {
                    swap_entries(tile, x | (1 << a), x | (1 << b));
                }
            }
        } else if (kind == MIX_DIAG2) {
            const double2 d3 = make_double2(c[6], c[7]);
            if (flag) {
                const int lo = a < b ? a : b;
                const int hi = a < b ? b : a;
                #pragma unroll
                for (int m = 0; m < MIX_PER_THREAD / 4; ++m) {
                    int e = insert_zero_bit(insert_zero_bit(tid + m * MIX_BLOCK, lo), hi)
                        | (1 << a) | (1 << b);
                    tile[e] = cmul(tile[e], d3);
                }
            } else {
                const double2 d0 = make_double2(c[0], c[1]);
                const double2 d1 = make_double2(c[2], c[3]);
                const double2 d2 = make_double2(c[4], c[5]);
                #pragma unroll
                for (int m = 0; m < MIX_PER_THREAD; ++m) {
                    int e = tid + m * MIX_BLOCK;
                    int s = (((e >> a) & 1) << 1) | ((e >> b) & 1);
                    double2 d = s == 0 ? d0 : s == 1 ? d1 : s == 2 ? d2 : d3;
                    tile[e] = cmul(tile[e], d);
                }
            }
        } else if (kind == MIX_DIAG_TABLE) {
            if (flag) {
                const double cs = c[0];
                const double sn = c[1];
                const unsigned long long packed = __double_as_longlong(c[2]);
                const int xmask = (int)(packed & 0x7FFULL);
                const int zmask = (int)((packed >> 11) & 0x7FFULL);
                if (a == 15) {
                    #pragma unroll
                    for (int m = 0; m < MIX_PER_THREAD; ++m) {
                        int e = tid + m * MIX_BLOCK;
                        double si = (__popc(e & zmask) & 1) ? sn : -sn;
                        double2 v = tile[e];
                        tile[e] = make_double2(fma(cs, v.x, -si * v.y), fma(cs, v.y, si * v.x));
                    }
                } else {
                    #pragma unroll
                    for (int m = 0; m < MIX_PER_THREAD / 2; ++m) {
                        int i0 = insert_zero_bit(tid + m * MIX_BLOCK, a);
                        int j0 = i0 ^ xmask;
                        double2 ai = tile[i0];
                        double2 aj = tile[j0];
                        double si = (__popc(j0 & zmask) & 1) ? -sn : sn;
                        double sj = (__popc(i0 & zmask) & 1) ? -sn : sn;
                        double2 tj = mul_unit_axis(aj, b);
                        double2 ti = mul_unit_axis(ai, b);
                        tile[i0] = make_double2(fma(cs, ai.x, si * tj.x), fma(cs, ai.y, si * tj.y));
                        tile[j0] = make_double2(fma(cs, aj.x, sj * ti.x), fma(cs, aj.y, sj * ti.y));
                    }
                }
            } else {
                const double2 *tbl = diag_tables + ((size_t)(w >> 12) << MIX_TILE_Q);
                #pragma unroll
                for (int m = 0; m < MIX_PER_THREAD; ++m) {
                    int e = tid + m * MIX_BLOCK;
                    tile[e] = cmul(tile[e], __ldg(&tbl[e]));
                }
            }
        } else {
            const int lo = a < b ? a : b;
            const int hi = a < b ? b : a;
            if (AUX && flag) {
                const unsigned long long meta = __double_as_longlong(c[0]);
                const int sub = (int)(meta & 3ULL);
                const double *p = c + 1;
                if (sub == 2) {
                    const int s0 = (int)((meta >> 2) & 3ULL);
                    const int s1 = (int)((meta >> 4) & 3ULL);
                    const int s2 = (int)((meta >> 6) & 3ULL);
                    const int s3 = (int)((meta >> 8) & 3ULL);
                    const double2 f0 = make_double2(p[0], p[1]);
                    const double2 f1 = make_double2(p[2], p[3]);
                    const double2 f2 = make_double2(p[4], p[5]);
                    const double2 f3 = make_double2(p[6], p[7]);
                    #pragma unroll
                    for (int m = 0; m < MIX_PER_THREAD / 4; ++m) {
                        int x = insert_zero_bit(insert_zero_bit(tid + m * MIX_BLOCK, lo), hi);
                        int idx[4] = { x, x | (1 << b), x | (1 << a), x | (1 << a) | (1 << b) };
                        double2 in[4] = { tile[idx[0]], tile[idx[1]], tile[idx[2]], tile[idx[3]] };
                        tile[idx[0]] = cmul(f0, in[s0]);
                        tile[idx[1]] = cmul(f1, in[s1]);
                        tile[idx[2]] = cmul(f2, in[s2]);
                        tile[idx[3]] = cmul(f3, in[s3]);
                    }
                } else if (sub == 1) {
                    #pragma unroll
                    for (int m = 0; m < MIX_PER_THREAD / 4; ++m) {
                        int x = insert_zero_bit(insert_zero_bit(tid + m * MIX_BLOCK, lo), hi);
                        apply_block2q_pair_gauss(tile, x, x | (1 << a) | (1 << b), p);
                        apply_block2q_pair_gauss(tile, x | (1 << b), x | (1 << a), p + 12);
                    }
                } else {
                    #pragma unroll
                    for (int m = 0; m < MIX_PER_THREAD / 4; ++m) {
                        int x = insert_zero_bit(insert_zero_bit(tid + m * MIX_BLOCK, lo), hi);
                        apply_block2q_pair_gauss(tile, x, x | (1 << b), p);
                        apply_block2q_pair_gauss(tile, x | (1 << a), x | (1 << a) | (1 << b), p + 12);
                    }
                }
            } else {
                #pragma unroll 1
                for (int m = 0; m < MIX_PER_THREAD / 4; ++m) {
                    int x = insert_zero_bit(insert_zero_bit(tid + m * MIX_BLOCK, lo), hi);
                    int idx[4] = { x, x | (1 << b), x | (1 << a), x | (1 << a) | (1 << b) };
                    double2 in[4];
                    double sum[4];
                    #pragma unroll
                    for (int col = 0; col < 4; ++col) {
                        in[col] = tile[idx[col]];
                        sum[col] = in[col].x + in[col].y;
                    }
                    #pragma unroll 1
                    for (int row = 0; row < 4; ++row) {
                        double k1 = 0.0, k2 = 0.0, k3 = 0.0;
                        #pragma unroll
                        for (int col = 0; col < 4; ++col) {
                            const double *e = c + 3 * (row * 4 + col);
                            k1 = fma(e[0], sum[col], k1);
                            k2 = fma(e[1], in[col].x, k2);
                            k3 = fma(e[2], in[col].y, k3);
                        }
                        tile[idx[row]] = make_double2(k1 - k3, k1 + k2);
                    }
                }
            }
        }
    }
    if (!elementwise) __syncthreads();

    #pragma unroll
    for (int m = 0; m < MIX_PER_THREAD; ++m) {
        unsigned long long h = own;
        #pragma unroll
        for (int k = MIX_BLOCK_LOG; k < MIX_TILE_Q; ++k) {
            h |= (unsigned long long)((m >> (k - MIX_BLOCK_LOG)) & 1) << ops.q[k];
        }
        batch_state[h] = tile[tid + m * MIX_BLOCK];
    }
}

extern "C" __launch_bounds__(MIX_BLOCK, 3) __global__ void apply_mixed_tile(
    double2 *state, MixedOps ops, const double2 * __restrict__ diag_tables)
{
    apply_mixed_tile_body<false>(state, ops, diag_tables, 0ULL, 0ULL, 0ULL);
}

extern "C" __launch_bounds__(MIX_BLOCK, 3) __global__ void apply_mixed_tile_aux(
    double2 *state, MixedOps ops, const double2 * __restrict__ diag_tables,
    unsigned long long outer_pinned_mask, unsigned long long outer_pinned_val,
    unsigned long long state_stride_and_flags)
{
    apply_mixed_tile_body<true>(
        state, ops, diag_tables, outer_pinned_mask, outer_pinned_val, state_stride_and_flags);
}
