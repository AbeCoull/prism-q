
// ============================================================================
// Density-matrix sweeps. `n` is the circuit width; the buffer holds 4^n
// amplitudes indexed (ket << n) | bra. Compiled after dense.cu, whose `cmul`
// and `insert_zero_bit_u64` these kernels share.
// ============================================================================

// Base of the (q0, q1) block for compacted index m: a zero bit inserted at
// each of the four block positions in ascending order.
struct DmDiag2q { double d[32]; };
struct DmSubMeta { unsigned char sub[32]; unsigned char sorted[32]; int k; };
struct DmCsr2qReal { double val[128]; unsigned char col[128]; unsigned char row_off[17]; unsigned char _pad[7]; };
struct DmCsr2qComplex { double re[128]; double im[128]; unsigned char col[128]; unsigned char row_off[17]; unsigned char _pad[7]; };

__device__ __forceinline__ unsigned long long dm_insert_zero_bits_u8(
    unsigned long long idx, const unsigned char *sorted, int count)
{
    for (int i = 0; i < count; ++i) {
        int bit = (int)sorted[i];
        unsigned long long mask_lo = (1ULL << bit) - 1ULL;
        unsigned long long lo = idx & mask_lo;
        unsigned long long hi = idx >> bit;
        idx = (hi << (bit + 1)) | lo;
    }
    return idx;
}

__device__ __forceinline__ unsigned long long dm_block_base(
    unsigned long long m, int q0, int q1, int n)
{
    int p[4] = {q0, q1, q0 + n, q1 + n};
    for (int i = 1; i < 4; ++i) {
        int v = p[i];
        int j = i - 1;
        while (j >= 0 && p[j] > v) { p[j + 1] = p[j]; --j; }
        p[j + 1] = v;
    }
    unsigned long long base = m;
    for (int i = 0; i < 4; ++i) base = insert_zero_bit_u64(base, p[i]);
    return base;
}

// Offset of block slot 4 * tr + tc from the block base.
__device__ __forceinline__ unsigned long long dm_block_offset(int slot, int q0, int q1, int n)
{
    int tr = slot >> 2;
    int tc = slot & 3;
    unsigned long long off = 0;
    if (tr & 2) off |= 1ULL << (q0 + n);
    if (tr & 1) off |= 1ULL << (q1 + n);
    if (tc & 2) off |= 1ULL << q0;
    if (tc & 1) off |= 1ULL << q1;
    return off;
}

// out[r] = Re rho[r][r]. Launch over d = 2^n threads.
extern "C" __global__ void dm_diagonal(const double2 *state, unsigned long long d, double *out)
{
    unsigned long long r = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= d) return;
    out[r] = state[r * d + r].x;
}

// Per-block partials of sum |a|^2 over the whole buffer; finalize with
// measure_prob_one_finalize.
extern "C" __global__ void dm_norm_sqr(const double2 *state, unsigned long long len, double *out_partials)
{
    extern __shared__ double sdata[];
    unsigned long long tid = threadIdx.x;
    unsigned long long i = (unsigned long long)blockIdx.x * (blockDim.x * 2) + tid;
    double s = 0.0;
    if (i < len) { double2 a = state[i]; s += a.x * a.x + a.y * a.y; }
    unsigned long long i2 = i + blockDim.x;
    if (i2 < len) { double2 a = state[i2]; s += a.x * a.x + a.y * a.y; }
    sdata[tid] = s;
    __syncthreads();
    for (unsigned long long stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) sdata[tid] += sdata[tid + stride];
        __syncthreads();
    }
    if (tid == 0) out_partials[blockIdx.x] = sdata[0];
}

// Keep the entries whose row and column both agree with `outcome` on the
// measured qubit, scaled by `scale`; zero the rest.
extern "C" __global__ void dm_project(
    double2 *state, unsigned long long len,
    unsigned long long rmask, unsigned long long cmask, int outcome, double scale)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    int row = ((i & rmask) != 0ULL) ? 1 : 0;
    int col = ((i & cmask) != 0ULL) ? 1 : 0;
    double2 a = state[i];
    if (row == outcome && col == outcome) {
        state[i] = make_double2(a.x * scale, a.y * scale);
    } else {
        state[i] = make_double2(0.0, 0.0);
    }
}

// rho -> |0><0| (x) tr_q rho. One thread per (row-clear, col-clear) entry owns
// its three siblings, so no two threads touch the same amplitude.
extern "C" __global__ void dm_reset(
    double2 *state, unsigned long long groups, int qubit, int n)
{
    unsigned long long m = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= groups) return;
    unsigned long long base = insert_zero_bit_u64(insert_zero_bit_u64(m, qubit), qubit + n);
    unsigned long long rmask = 1ULL << (qubit + n);
    unsigned long long cmask = 1ULL << qubit;
    double2 a = state[base];
    double2 b = state[base | rmask | cmask];
    state[base] = make_double2(a.x + b.x, a.y + b.y);
    state[base | rmask] = make_double2(0.0, 0.0);
    state[base | cmask] = make_double2(0.0, 0.0);
    state[base | rmask | cmask] = make_double2(0.0, 0.0);
}

extern "C" __global__ void dm_conjugate(double2 *state, unsigned long long len)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    state[i].y = -state[i].y;
}

// rho[r][c] *= f(r) * conj(f(c)) for the 2^n-entry phase table `table`.
extern "C" __global__ void dm_diagonal_sandwich(
    double2 *state, unsigned long long len, int n, const double2 *table)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    unsigned long long d = 1ULL << n;
    double2 k = table[i >> n];
    double2 b = table[i & (d - 1ULL)];
    b.y = -b.y;
    state[i] = cmul(state[i], cmul(k, b));
}

// Diagonal 16-entry block superoperator passed by value in kernel parameter space:
// one complex multiply per amplitude, slot 4 * tr + tc read from ket/bra bits of (q0, q1).
extern "C" __global__ void dm_kraus_2q_diagonal(
    double2 *state, unsigned long long len, int q0, int q1, int n, DmDiag2q diag)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    int slot = (int)(((i >> (q0 + n)) & 1ULL) << 3)
             | (int)(((i >> (q1 + n)) & 1ULL) << 2)
             | (int)(((i >> q0) & 1ULL) << 1)
             | (int)((i >> q1) & 1ULL);
    double2 d = make_double2(diag.d[2 * slot], diag.d[2 * slot + 1]);
    state[i] = cmul(state[i], d);
}

// Dense 16x16 block superoperator `s` stored as three transposed [col][row] planes
// (Re, Im - Re, Re + Im) read through the read-only cache (`__ldg`) with zero shared
// memory or barrier overhead. Four consecutive warp lanes cooperate on each
// 16-amplitude block via `__shfl_sync` hoisted outside the 4-row accumulator loop,
// cutting register pressure ~3x while keeping Gauss's 3-FMA complex multiply count.
extern "C" __global__ void dm_kraus_2q_dense(
    double2 * __restrict__ state, unsigned long long groups, int q0, int q1, int n,
    const double * __restrict__ s)
{
    const unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long m = gid >> 2;
    if (m >= groups) return;

    const unsigned int active = __activemask();
    const int lane = (int)(threadIdx.x & 31u);
    const int lane4 = lane & 3;
    const int group_base_lane = lane & ~3;
    const unsigned long long base = dm_block_base(m, q0, q1, n);

    unsigned long long my_offs[4];
    double2 v[4];
    double sum[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int k = (j << 2) | lane4;
        my_offs[j] = dm_block_offset(k, q0, q1, n);
        v[j] = state[base | my_offs[j]];
        sum[j] = v[j].x + v[j].y;
    }

    const double *s0 = s;
    const double *s1 = s + 256;
    const double *s2 = s + 512;
    double k1[4] = {0.0, 0.0, 0.0, 0.0};
    double k2[4] = {0.0, 0.0, 0.0, 0.0};
    double k3[4] = {0.0, 0.0, 0.0, 0.0};

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        double vx = v[j].x;
        double vy = v[j].y;
        double vs = sum[j];
        #pragma unroll
        for (int src = 0; src < 4; ++src) {
            int src_lane = group_base_lane | src;
            double cx = __shfl_sync(active, vx, src_lane);
            double cy = __shfl_sync(active, vy, src_lane);
            double cs = __shfl_sync(active, vs, src_lane);
            int col_base = ((j << 2) | src) << 4;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int idx = col_base | (r << 2) | lane4;
                k1[r] = fma(__ldg(&s0[idx]), cs, k1[r]);
                k2[r] = fma(__ldg(&s1[idx]), cx, k2[r]);
                k3[r] = fma(__ldg(&s2[idx]), cy, k3[r]);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        state[base | my_offs[r]] = make_double2(k1[r] - k3[r], k1[r] + k2[r]);
    }
}

// Dense purely real 16x16 block superoperator stored as one transposed [col][row]
// plane. Same four-lane warp cooperation as `dm_kraus_2q_dense` with two shuffles
// and 32 FP64 FMAs per amplitude instead of three shuffles and 48 FMAs.
extern "C" __global__ void dm_kraus_2q_real(
    double2 * __restrict__ state, unsigned long long groups, int q0, int q1, int n,
    const double * __restrict__ s)
{
    const unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long m = gid >> 2;
    if (m >= groups) return;

    const int lane = (int)(threadIdx.x & 31u);
    const int lane4 = lane & 3;
    const int group_base_lane = lane & ~3;
    const unsigned int group_mask = 0xfu << group_base_lane;
    const unsigned long long base = dm_block_base(m, q0, q1, n);

    unsigned long long my_offs[4];
    double2 v[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int k = (j << 2) | lane4;
        my_offs[j] = dm_block_offset(k, q0, q1, n);
        v[j] = state[base | my_offs[j]];
    }

    double ax[4] = {0.0, 0.0, 0.0, 0.0};
    double ay[4] = {0.0, 0.0, 0.0, 0.0};

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        double vx = v[j].x;
        double vy = v[j].y;
        #pragma unroll
        for (int src = 0; src < 4; ++src) {
            int src_lane = group_base_lane | src;
            double cx = __shfl_sync(group_mask, vx, src_lane);
            double cy = __shfl_sync(group_mask, vy, src_lane);
            int col_base = ((j << 2) | src) << 4;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int idx = col_base | (r << 2) | lane4;
                double w = __ldg(&s[idx]);
                ax[r] = fma(w, cx, ax[r]);
                ay[r] = fma(w, cy, ay[r]);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        state[base | my_offs[r]] = make_double2(ax[r], ay[r]);
    }
}

// Sparse real 16x16 block superoperator (total_nnz <= 128) in CSR form passed by
// value in kernel parameter space. One thread owns one 16-amplitude block, staging
// its 16 values in private shared memory (`[16][128]`) so all 32 lanes in a warp
// read and write coalesced blocks and broadcast uniform `csr` entries with zero
// constant cache serialization, zero warp divergence, and zero barriers.
extern "C" __global__ void dm_kraus_2q_csr_real(
    double2 * __restrict__ state, unsigned long long groups, int q0, int q1, int n,
    DmCsr2qReal csr)
{
    __shared__ double s_vx[16][128];
    __shared__ double s_vy[16][128];

    const unsigned int tid = threadIdx.x;
    const unsigned long long m = (unsigned long long)blockIdx.x * 128ULL + (unsigned long long)tid;
    if (m >= groups) return;

    const unsigned long long base = dm_block_base(m, q0, q1, n);
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        const double2 v = state[base | dm_block_offset(k, q0, q1, n)];
        s_vx[k][tid] = v.x;
        s_vy[k][tid] = v.y;
    }

    for (int r = 0; r < 16; ++r) {
        const int beg = (int)csr.row_off[r];
        const int end = (int)csr.row_off[r + 1];
        double ax = 0.0;
        double ay = 0.0;
        for (int k = beg; k < end; ++k) {
            const int c = (int)csr.col[k];
            const double w = csr.val[k];
            ax = fma(w, s_vx[c][tid], ax);
            ay = fma(w, s_vy[c][tid], ay);
        }
        state[base | dm_block_offset(r, q0, q1, n)] = make_double2(ax, ay);
    }
}

// Sparse complex 16x16 block superoperator (total_nnz <= 128) in CSR form passed by
// value in kernel parameter space, matching `dm_kraus_2q_csr_real`'s shared memory
// staging and uniform warp broadcast.
extern "C" __global__ void dm_kraus_2q_csr_complex(
    double2 * __restrict__ state, unsigned long long groups, int q0, int q1, int n,
    DmCsr2qComplex csr)
{
    __shared__ double s_vx[16][128];
    __shared__ double s_vy[16][128];

    const unsigned int tid = threadIdx.x;
    const unsigned long long m = (unsigned long long)blockIdx.x * 128ULL + (unsigned long long)tid;
    if (m >= groups) return;

    const unsigned long long base = dm_block_base(m, q0, q1, n);
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        const double2 v = state[base | dm_block_offset(k, q0, q1, n)];
        s_vx[k][tid] = v.x;
        s_vy[k][tid] = v.y;
    }

    for (int r = 0; r < 16; ++r) {
        const int beg = (int)csr.row_off[r];
        const int end = (int)csr.row_off[r + 1];
        double ax = 0.0;
        double ay = 0.0;
        for (int k = beg; k < end; ++k) {
            const int c = (int)csr.col[k];
            const double wr = csr.re[k];
            const double wi = csr.im[k];
            const double sx = s_vx[c][tid];
            const double sy = s_vy[c][tid];
            ax = fma(wr, sx, ax);
            ax = fma(-wi, sy, ax);
            ay = fma(wr, sy, ay);
            ay = fma(wi, sx, ay);
        }
        state[base | dm_block_offset(r, q0, q1, n)] = make_double2(ax, ay);
    }
}

// Symmetric two-qubit depolarizing on each block: B -> alpha B + beta Tr(B) I.
extern "C" __global__ void dm_depolarizing_2q(
    double2 *state, unsigned long long groups, int q0, int q1, int n, double alpha, double beta)
{
    unsigned long long m = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= groups) return;
    unsigned long long base = dm_block_base(m, q0, q1, n);
    double tr_re = 0.0, tr_im = 0.0;
    for (int t = 0; t < 4; ++t) {
        double2 a = state[base | dm_block_offset(5 * t, q0, q1, n)];
        tr_re += a.x;
        tr_im += a.y;
    }
    double shift_re = tr_re * beta;
    double shift_im = tr_im * beta;
    for (int k = 0; k < 16; ++k) {
        unsigned long long i = base | dm_block_offset(k, q0, q1, n);
        double2 a = state[i];
        double re = a.x * alpha;
        double im = a.y * alpha;
        if ((k % 5) == 0) { re += shift_re; im += shift_im; }
        state[i] = make_double2(re, im);
    }
}

// rho = |psi><psi| from the 2^n amplitudes `amps`. Launch over 4^n threads.
extern "C" __global__ void dm_outer_product(
    double2 *state, unsigned long long len, int n, const double2 *amps)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    unsigned long long d = 1ULL << n;
    double2 k = amps[i >> n];
    double2 b = amps[i & (d - 1ULL)];
    b.y = -b.y;
    state[i] = cmul(k, b);
}

// Per-block complex partials of sum_j (-1)^{popcount(j & z)} rho[j][j ^ x] for
// mask k = mask_base + blockIdx.y; j runs over the 2^n rows, two per thread. Partials
// are laid out [k][block][re, im].
extern "C" __global__ void dm_pauli_expect(
    const double2 *state, unsigned long long d,
    const unsigned long long *xmasks, const unsigned long long *zmasks, unsigned int mask_base,
    double *out_partials)
{
    extern __shared__ double sdata[];
    double *sr = sdata;
    double *si = sdata + blockDim.x;
    unsigned long long tid = threadIdx.x;
    unsigned int k = mask_base + blockIdx.y;
    unsigned long long x = xmasks[k];
    unsigned long long z = zmasks[k];
    double re = 0.0, im = 0.0;
    unsigned long long j = (unsigned long long)blockIdx.x * (blockDim.x * 2) + tid;
    for (int rep = 0; rep < 2; ++rep) {
        if (j < d) {
            double2 e = state[j * d + (j ^ x)];
            double sign = (__popcll(j & z) & 1) ? -1.0 : 1.0;
            re += sign * e.x;
            im += sign * e.y;
        }
        j += blockDim.x;
    }
    sr[tid] = re;
    si[tid] = im;
    __syncthreads();
    for (unsigned long long stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sr[tid] += sr[tid + stride];
            si[tid] += si[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        unsigned long long slot = ((unsigned long long)k * gridDim.x + blockIdx.x) * 2ULL;
        out_partials[slot] = sr[0];
        out_partials[slot + 1] = si[0];
    }
}

// One block per mask: sums that mask's `count` partial pairs into result[2k..].
extern "C" __global__ void dm_pauli_expect_finalize(
    const double *partials, unsigned int count, double *result)
{
    extern __shared__ double sdata[];
    double *sr = sdata;
    double *si = sdata + blockDim.x;
    unsigned int tid = threadIdx.x;
    unsigned int k = blockIdx.x;
    double re = 0.0, im = 0.0;
    for (unsigned int i = tid; i < count; i += blockDim.x) {
        unsigned long long slot = ((unsigned long long)k * count + i) * 2ULL;
        re += partials[slot];
        im += partials[slot + 1];
    }
    sr[tid] = re;
    si[tid] = im;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sr[tid] += sr[tid + stride];
            si[tid] += si[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        result[2 * k] = sr[0];
        result[2 * k + 1] = si[0];
    }
}

// On-device partial trace of the 4^n density matrix onto `meta.sub[0..meta.k]`
// (LSB = sub[0]). Block `entry` reduces all `groups = 2^(n-k)` traced terms for
// output cell `(r, c) = (entry / dim, entry % dim)`. Used when `groups >= 16`.
extern "C" __global__ void dm_partial_trace(
    const double2 * __restrict__ state,
    int n,
    unsigned long long groups,
    DmSubMeta meta,
    unsigned int dim,
    double2 * __restrict__ out)
{
    __shared__ double warp_re[32];
    __shared__ double warp_im[32];
    const unsigned int entry = blockIdx.x;
    const unsigned int r = entry / dim;
    const unsigned int c = entry - r * dim;
    unsigned long long off_r = 0ULL;
    unsigned long long off_c = 0ULL;
    for (int i = 0; i < meta.k; ++i) {
        unsigned long long bit = 1ULL << meta.sub[i];
        if ((r >> i) & 1u) off_r |= bit;
        if ((c >> i) & 1u) off_c |= bit;
    }

    double re = 0.0;
    double im = 0.0;
    for (unsigned long long e = threadIdx.x; e < groups; e += blockDim.x) {
        unsigned long long base = dm_insert_zero_bits_u8(e, meta.sorted, meta.k);
        unsigned long long row_idx = base | off_r;
        unsigned long long col_idx = base | off_c;
        double2 v = state[(row_idx << n) | col_idx];
        re += v.x;
        im += v.y;
    }

    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int warp = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        re += __shfl_down_sync(0xffffffffu, re, off);
        im += __shfl_down_sync(0xffffffffu, im, off);
    }
    if (lane == 0u) {
        warp_re[warp] = re;
        warp_im[warp] = im;
    }
    __syncthreads();
    if (warp == 0u) {
        unsigned int nwarps = (blockDim.x + 31u) >> 5;
        double sre = (lane < nwarps) ? warp_re[lane] : 0.0;
        double sim = (lane < nwarps) ? warp_im[lane] : 0.0;
        for (int off = 16; off > 0; off >>= 1) {
            sre += __shfl_down_sync(0xffffffffu, sre, off);
            sim += __shfl_down_sync(0xffffffffu, sim, off);
        }
        if (lane == 0u) {
            out[entry] = make_double2(sre, sim);
        }
    }
}

// Wide subsystem partial trace (one thread per output entry) when `groups < 16`,
// including full-register permutation (`k == n`, `groups == 1`).
extern "C" __global__ void dm_partial_trace_wide(
    const double2 * __restrict__ state,
    int n,
    unsigned long long groups,
    DmSubMeta meta,
    unsigned int dim,
    double2 * __restrict__ out)
{
    unsigned long long entry = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total = (unsigned long long)dim * (unsigned long long)dim;
    if (entry >= total) return;
    unsigned int r = (unsigned int)(entry / dim);
    unsigned int c = (unsigned int)(entry - (unsigned long long)r * dim);
    unsigned long long off_r = 0ULL;
    unsigned long long off_c = 0ULL;
    for (int i = 0; i < meta.k; ++i) {
        unsigned long long bit = 1ULL << meta.sub[i];
        if ((r >> i) & 1u) off_r |= bit;
        if ((c >> i) & 1u) off_c |= bit;
    }
    double re = 0.0;
    double im = 0.0;
    for (unsigned long long e = 0ULL; e < groups; ++e) {
        unsigned long long base = dm_insert_zero_bits_u8(e, meta.sorted, meta.k);
        unsigned long long row_idx = base | off_r;
        unsigned long long col_idx = base | off_c;
        double2 v = state[(row_idx << n) | col_idx];
        re += v.x;
        im += v.y;
    }
    out[entry] = make_double2(re, im);
}
