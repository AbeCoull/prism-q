// Finite field cyclotomic (Z[w_16, 1/2] -> F_p) u32 Montgomery kernels.
//
// 4 bytes/amplitude dense statevector with 10-qubit (3lo + 7hi) shared memory
// tiles coalesced by 32-byte L2 sector and 64-bit indexed reductions.

#define CYC_OP_X       0u
#define CYC_OP_Y       1u
#define CYC_OP_Z       2u
#define CYC_OP_H       3u
#define CYC_OP_S       4u
#define CYC_OP_SDG     5u
#define CYC_OP_T       6u
#define CYC_OP_TDG     7u
#define CYC_OP_SX      8u
#define CYC_OP_SXDG    9u
#define CYC_OP_DIAG1Q  10u
#define CYC_OP_MAT1Q   11u
#define CYC_OP_CX      12u
#define CYC_OP_CZ      13u
#define CYC_OP_SWAP    14u
#define CYC_OP_CPHASE  15u

struct CyclotomicField {
    unsigned int p;
    unsigned int p_inv_neg;
    unsigned int w8;
    unsigned int w8_inv;
    unsigned int imag;
    unsigned int neg_imag;
    unsigned int inv_sqrt2;
    unsigned int sx_diag;
    unsigned int sx_off;
};

struct CyclotomicOp {
    unsigned int kind;
    unsigned int q0;
    unsigned int q1;
    unsigned int c0;
    unsigned int c1;
    unsigned int c2;
    unsigned int c3;
    unsigned int pad;
};

struct CyclotomicHiQubits {
    unsigned int q[7];
};

__device__ __forceinline__ unsigned int cyc_add(unsigned int a, unsigned int b, unsigned int p) {
    unsigned int s = a + b;
    return s >= p ? s - p : s;
}

__device__ __forceinline__ unsigned int cyc_sub(unsigned int a, unsigned int b, unsigned int p) {
    return a >= b ? a - b : a + p - b;
}

__device__ __forceinline__ unsigned int cyc_neg(unsigned int a, unsigned int p) {
    return a == 0u ? 0u : p - a;
}

__device__ __forceinline__ unsigned int cyc_mont_mul(
    unsigned int a,
    unsigned int b,
    unsigned int p,
    unsigned int p_inv_neg
) {
    unsigned long long t = (unsigned long long)a * (unsigned long long)b;
    unsigned int m = (unsigned int)t * p_inv_neg;
    unsigned int u = (unsigned int)((t + (unsigned long long)m * (unsigned long long)p) >> 32);
    return u >= p ? u - p : u;
}

__device__ __forceinline__ void cyc_apply_1q_pair(
    unsigned int* smem,
    unsigned int i0,
    unsigned int i1,
    const CyclotomicOp& op,
    const CyclotomicField& f
) {
    unsigned int a = smem[i0];
    unsigned int b = smem[i1];
    unsigned int na = a;
    unsigned int nb = b;
    switch (op.kind) {
        case CYC_OP_X:
            na = b;
            nb = a;
            break;
        case CYC_OP_Y:
            na = cyc_mont_mul(f.neg_imag, b, f.p, f.p_inv_neg);
            nb = cyc_mont_mul(f.imag, a, f.p, f.p_inv_neg);
            break;
        case CYC_OP_H: {
            unsigned int sum = cyc_add(a, b, f.p);
            unsigned int diff = cyc_sub(a, b, f.p);
            na = cyc_mont_mul(f.inv_sqrt2, sum, f.p, f.p_inv_neg);
            nb = cyc_mont_mul(f.inv_sqrt2, diff, f.p, f.p_inv_neg);
            break;
        }
        case CYC_OP_SX:
            na = cyc_add(
                cyc_mont_mul(f.sx_diag, a, f.p, f.p_inv_neg),
                cyc_mont_mul(f.sx_off, b, f.p, f.p_inv_neg),
                f.p
            );
            nb = cyc_add(
                cyc_mont_mul(f.sx_off, a, f.p, f.p_inv_neg),
                cyc_mont_mul(f.sx_diag, b, f.p, f.p_inv_neg),
                f.p
            );
            break;
        case CYC_OP_SXDG:
            na = cyc_add(
                cyc_mont_mul(f.sx_off, a, f.p, f.p_inv_neg),
                cyc_mont_mul(f.sx_diag, b, f.p, f.p_inv_neg),
                f.p
            );
            nb = cyc_add(
                cyc_mont_mul(f.sx_diag, a, f.p, f.p_inv_neg),
                cyc_mont_mul(f.sx_off, b, f.p, f.p_inv_neg),
                f.p
            );
            break;
        case CYC_OP_MAT1Q:
            na = cyc_add(
                cyc_mont_mul(op.c0, a, f.p, f.p_inv_neg),
                cyc_mont_mul(op.c1, b, f.p, f.p_inv_neg),
                f.p
            );
            nb = cyc_add(
                cyc_mont_mul(op.c2, a, f.p, f.p_inv_neg),
                cyc_mont_mul(op.c3, b, f.p, f.p_inv_neg),
                f.p
            );
            break;
        default:
            break;
    }
    smem[i0] = na;
    smem[i1] = nb;
}

__device__ __forceinline__ void cyc_apply_diag_elem(
    unsigned int* smem,
    unsigned int k,
    const CyclotomicOp& op,
    const CyclotomicField& f
) {
    unsigned int v = smem[k];
    switch (op.kind) {
        case CYC_OP_Z:
            if ((k >> op.q0) & 1u) {
                smem[k] = cyc_neg(v, f.p);
            }
            break;
        case CYC_OP_S:
            if ((k >> op.q0) & 1u) {
                smem[k] = cyc_mont_mul(v, f.imag, f.p, f.p_inv_neg);
            }
            break;
        case CYC_OP_SDG:
            if ((k >> op.q0) & 1u) {
                smem[k] = cyc_mont_mul(v, f.neg_imag, f.p, f.p_inv_neg);
            }
            break;
        case CYC_OP_T:
            if ((k >> op.q0) & 1u) {
                smem[k] = cyc_mont_mul(v, f.w8, f.p, f.p_inv_neg);
            }
            break;
        case CYC_OP_TDG:
            if ((k >> op.q0) & 1u) {
                smem[k] = cyc_mont_mul(v, f.w8_inv, f.p, f.p_inv_neg);
            }
            break;
        case CYC_OP_DIAG1Q: {
            unsigned int factor = ((k >> op.q0) & 1u) ? op.c1 : op.c0;
            smem[k] = cyc_mont_mul(v, factor, f.p, f.p_inv_neg);
            break;
        }
        case CYC_OP_CZ:
            if (((k >> op.q0) & 1u) & ((k >> op.q1) & 1u)) {
                smem[k] = cyc_neg(v, f.p);
            }
            break;
        case CYC_OP_CPHASE:
            if (((k >> op.q0) & 1u) & ((k >> op.q1) & 1u)) {
                smem[k] = cyc_mont_mul(v, op.c0, f.p, f.p_inv_neg);
            }
            break;
        default:
            break;
    }
}

__device__ __forceinline__ bool cyc_is_diagonal(unsigned int kind) {
    return kind == CYC_OP_Z || kind == CYC_OP_S || kind == CYC_OP_SDG
        || kind == CYC_OP_T || kind == CYC_OP_TDG || kind == CYC_OP_DIAG1Q
        || kind == CYC_OP_CZ || kind == CYC_OP_CPHASE;
}

extern "C" __global__ void cyclotomic_set_basis_state(
    unsigned int* state,
    unsigned long long basis_idx,
    unsigned int mont_one
) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        state[basis_idx] = mont_one;
    }
}

extern "C" __global__ void cyclotomic_apply_tile_10q(
    unsigned int* __restrict__ state,
    const CyclotomicOp* __restrict__ ops,
    unsigned int op_offset,
    unsigned int op_count,
    CyclotomicHiQubits hi,
    CyclotomicField field
) {
    __shared__ unsigned int smem[1024];

    unsigned int tid = threadIdx.x;
    unsigned long long base = (unsigned long long)blockIdx.x << 3;
    #pragma unroll
    for (int k = 0; k < 7; ++k) {
        unsigned int b = hi.q[k];
        unsigned long long lo_mask = (1ULL << b) - 1ULL;
        base = ((base & ~lo_mask) << 1) | (base & lo_mask);
    }

    unsigned long long gidx[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        unsigned int local_idx = ((unsigned int)s << 8) | tid;
        unsigned int lo3 = local_idx & 7u;
        unsigned int hi7 = local_idx >> 3;
        unsigned long long off = (unsigned long long)lo3;
        #pragma unroll
        for (int k = 0; k < 7; ++k) {
            if ((hi7 >> k) & 1u) {
                off |= (1ULL << hi.q[k]);
            }
        }
        gidx[s] = base | off;
        smem[local_idx] = state[gidx[s]];
    }
    __syncthreads();

    bool need_sync = false;
    for (unsigned int idx = 0; idx < op_count; ++idx) {
        CyclotomicOp op = ops[op_offset + idx];
        if (cyc_is_diagonal(op.kind)) {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                cyc_apply_diag_elem(smem, ((unsigned int)s << 8) | tid, op, field);
            }
            need_sync = true;
        } else {
            if (need_sync) {
                __syncthreads();
                need_sync = false;
            }
            if (op.kind == CYC_OP_CX) {
                unsigned int c = op.q0;
                unsigned int t = op.q1;
                unsigned int lo = c < t ? c : t;
                unsigned int hi_b = c < t ? t : c;
                unsigned int m_lo = (1u << lo) - 1u;
                unsigned int pair = ((tid & ~m_lo) << 1) | (tid & m_lo);
                unsigned int m_hi = (1u << hi_b) - 1u;
                pair = ((pair & ~m_hi) << 1) | (pair & m_hi);
                unsigned int i0 = pair | (1u << c);
                unsigned int i1 = i0 | (1u << t);
                unsigned int tmp = smem[i0];
                smem[i0] = smem[i1];
                smem[i1] = tmp;
            } else if (op.kind == CYC_OP_SWAP) {
                unsigned int q0 = op.q0;
                unsigned int q1 = op.q1;
                unsigned int lo = q0 < q1 ? q0 : q1;
                unsigned int hi_b = q0 < q1 ? q1 : q0;
                unsigned int m_lo = (1u << lo) - 1u;
                unsigned int pair = ((tid & ~m_lo) << 1) | (tid & m_lo);
                unsigned int m_hi = (1u << hi_b) - 1u;
                pair = ((pair & ~m_hi) << 1) | (pair & m_hi);
                unsigned int i0 = pair | (1u << q0);
                unsigned int i1 = pair | (1u << q1);
                unsigned int tmp = smem[i0];
                smem[i0] = smem[i1];
                smem[i1] = tmp;
            } else {
                unsigned int mask = (1u << op.q0) - 1u;
                unsigned int bit = 1u << op.q0;
                #pragma unroll
                for (int s = 0; s < 2; ++s) {
                    unsigned int p = tid | ((unsigned int)s << 8);
                    unsigned int i0 = ((p & ~mask) << 1) | (p & mask);
                    cyc_apply_1q_pair(smem, i0, i0 | bit, op, field);
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        state[gidx[s]] = smem[((unsigned int)s << 8) | tid];
    }
}

extern "C" __global__ void cyclotomic_apply_small(
    unsigned int* __restrict__ state,
    unsigned int num_qubits,
    const CyclotomicOp* __restrict__ ops,
    unsigned int op_count,
    CyclotomicField field
) {
    __shared__ unsigned int smem[512];
    unsigned int tid = threadIdx.x;
    unsigned int len = 1u << num_qubits;

    for (unsigned int i = tid; i < len; i += blockDim.x) {
        smem[i] = state[i];
    }
    __syncthreads();

    for (unsigned int idx = 0; idx < op_count; ++idx) {
        CyclotomicOp op = ops[idx];
        if (cyc_is_diagonal(op.kind)) {
            for (unsigned int i = tid; i < len; i += blockDim.x) {
                cyc_apply_diag_elem(smem, i, op, field);
            }
        } else if (op.kind == CYC_OP_CX) {
            unsigned int n_pairs = len >> 2;
            if (tid < n_pairs) {
                unsigned int c = op.q0;
                unsigned int t = op.q1;
                unsigned int lo = c < t ? c : t;
                unsigned int hi_b = c < t ? t : c;
                unsigned int m_lo = (1u << lo) - 1u;
                unsigned int pair = ((tid & ~m_lo) << 1) | (tid & m_lo);
                unsigned int m_hi = (1u << hi_b) - 1u;
                pair = ((pair & ~m_hi) << 1) | (pair & m_hi);
                unsigned int i0 = pair | (1u << c);
                unsigned int i1 = i0 | (1u << t);
                unsigned int tmp = smem[i0];
                smem[i0] = smem[i1];
                smem[i1] = tmp;
            }
        } else if (op.kind == CYC_OP_SWAP) {
            unsigned int n_pairs = len >> 2;
            if (tid < n_pairs) {
                unsigned int q0 = op.q0;
                unsigned int q1 = op.q1;
                unsigned int lo = q0 < q1 ? q0 : q1;
                unsigned int hi_b = q0 < q1 ? q1 : q0;
                unsigned int m_lo = (1u << lo) - 1u;
                unsigned int pair = ((tid & ~m_lo) << 1) | (tid & m_lo);
                unsigned int m_hi = (1u << hi_b) - 1u;
                pair = ((pair & ~m_hi) << 1) | (pair & m_hi);
                unsigned int i0 = pair | (1u << q0);
                unsigned int i1 = pair | (1u << q1);
                unsigned int tmp = smem[i0];
                smem[i0] = smem[i1];
                smem[i1] = tmp;
            }
        } else {
            unsigned int n_pairs = len >> 1;
            unsigned int mask = (1u << op.q0) - 1u;
            unsigned int bit = 1u << op.q0;
            for (unsigned int p = tid; p < n_pairs; p += blockDim.x) {
                unsigned int i0 = ((p & ~mask) << 1) | (p & mask);
                cyc_apply_1q_pair(smem, i0, i0 | bit, op, field);
            }
        }
        __syncthreads();
    }

    for (unsigned int i = tid; i < len; i += blockDim.x) {
        state[i] = smem[i];
    }
}

extern "C" __global__ void cyclotomic_reduce_equivalence(
    const unsigned int* __restrict__ state,
    unsigned long long len,
    unsigned long long probe_basis,
    unsigned int* __restrict__ out_probe_amp,
    unsigned long long* __restrict__ out_mismatch_count,
    unsigned long long* __restrict__ out_first_mismatch
) {
    __shared__ unsigned long long s_cnt[256];
    __shared__ unsigned long long s_min[256];

    unsigned int tid = threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    unsigned long long local_cnt = 0ULL;
    unsigned long long local_min = 0xFFFFFFFFFFFFFFFFULL;

    for (unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + tid;
         idx < len;
         idx += stride) {
        unsigned int v = state[idx];
        if (idx == probe_basis) {
            *out_probe_amp = v;
        } else if (v != 0u) {
            local_cnt += 1ULL;
            if (idx < local_min) {
                local_min = idx;
            }
        }
    }

    s_cnt[tid] = local_cnt;
    s_min[tid] = local_min;
    __syncthreads();

    for (unsigned int offset = 128u; offset > 0u; offset >>= 1) {
        if (tid < offset) {
            s_cnt[tid] += s_cnt[tid + offset];
            if (s_min[tid + offset] < s_min[tid]) {
                s_min[tid] = s_min[tid + offset];
            }
        }
        __syncthreads();
    }

    if (tid == 0u && s_cnt[0] > 0ULL) {
        atomicAdd(out_mismatch_count, s_cnt[0]);
        atomicMin(out_first_mismatch, s_min[0]);
    }
}

extern "C" __global__ void cyclotomic_reduce_support(
    const unsigned int* __restrict__ state,
    unsigned long long len,
    unsigned int has_forbidden,
    unsigned long long forbid_mask,
    unsigned long long forbid_expected,
    unsigned long long* __restrict__ out_support_count,
    unsigned long long* __restrict__ out_forbid_count,
    unsigned long long* __restrict__ out_first_forbid
) {
    __shared__ unsigned long long s_sup[256];
    __shared__ unsigned long long s_forbid[256];
    __shared__ unsigned long long s_min[256];

    unsigned int tid = threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    unsigned long long local_sup = 0ULL;
    unsigned long long local_forbid = 0ULL;
    unsigned long long local_min = 0xFFFFFFFFFFFFFFFFULL;

    for (unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + tid;
         idx < len;
         idx += stride) {
        if (state[idx] != 0u) {
            local_sup += 1ULL;
            if (has_forbidden != 0u && ((idx & forbid_mask) != forbid_expected)) {
                local_forbid += 1ULL;
                if (idx < local_min) {
                    local_min = idx;
                }
            }
        }
    }

    s_sup[tid] = local_sup;
    s_forbid[tid] = local_forbid;
    s_min[tid] = local_min;
    __syncthreads();

    for (unsigned int offset = 128u; offset > 0u; offset >>= 1) {
        if (tid < offset) {
            s_sup[tid] += s_sup[tid + offset];
            s_forbid[tid] += s_forbid[tid + offset];
            if (s_min[tid + offset] < s_min[tid]) {
                s_min[tid] = s_min[tid + offset];
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
        if (s_sup[0] > 0ULL) {
            atomicAdd(out_support_count, s_sup[0]);
        }
        if (s_forbid[0] > 0ULL) {
            atomicAdd(out_forbid_count, s_forbid[0]);
            atomicMin(out_first_forbid, s_min[0]);
        }
    }
}

extern "C" __global__ void cyclotomic_gather_bases(
    const unsigned int* __restrict__ state,
    const unsigned long long* __restrict__ query_bases,
    unsigned int num_queries,
    unsigned int* __restrict__ out_vals
) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_queries) {
        out_vals[idx] = state[query_bases[idx]];
    }
}
