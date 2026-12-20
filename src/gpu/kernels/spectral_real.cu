// Batched GPU kernels for real-symmetric low-rank spectral density-matrix evolution,
// 1M Ozaki-II INT8 Tensor Core Gram and recombination, readout, and reverse-mode adjoint.
// Compiled after dense.cu, ozaki.cu, and spectral.cu (reusing `insert_zero_bit_u64`,
// `OZAKI_*` tables, `spectral_is_subnormal`, and `spectral_g16_crt_*`).

struct SpectralRealMat4x4 {
    double v[16];
};

__device__ __forceinline__ unsigned int spectral_real_pack4_1m_f32(
    const OzakiLimbs4 lr[4],
    float mf, float inv_mf, float b14, float b28, float b42, int mi)
{
    unsigned int pr = 0U;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int rr = ozaki_centered_mod_i32(lr[j], mf, inv_mf, b14, b28, b42, mi);
        pr |= ((unsigned int)(unsigned char)(signed char)rr) << (8 * j);
    }
    return pr;
}

__device__ __forceinline__ unsigned int spectral_real_pack4_1m_prescaled_f32(
    const OzakiLimbs4 lr[4],
    float mf, float inv_mf, float b14, float b28, float b42, int mi, int inv_ms)
{
    unsigned int pr = 0U;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int rr = ozaki_prescale_mod_i32(
            ozaki_centered_mod_i32(lr[j], mf, inv_mf, b14, b28, b42, mi), inv_ms, mi);
        pr |= ((unsigned int)(unsigned char)(signed char)rr) << (8 * j);
    }
    return pr;
}

// ---------- Initialization, promotion, and batched real unitary kernels ----------

extern "C" __global__ void spectral_real_set_initial_state(double *kets) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        kets[0] = 1.0;
    }
}

extern "C" __global__ void spectral_real_to_complex(
    const double * __restrict__ src,
    double2 * __restrict__ dst,
    unsigned long long count)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    dst[idx] = make_double2(src[idx], 0.0);
}

extern "C" __global__ void spectral_real_apply_1q(
    double * __restrict__ kets,
    unsigned long long dim,
    unsigned long long half,
    int q,
    double u00, double u01,
    double u10, double u11,
    unsigned int y_off)
{
    unsigned long long m = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= half) return;
    unsigned long long k = (unsigned long long)(blockIdx.y + y_off);
    double *s = kets + k * dim;
    unsigned long long i0 = insert_zero_bit_u64(m, q);
    unsigned long long i1 = i0 | (1ULL << q);
    double a0 = s[i0];
    double a1 = s[i1];
    s[i0] = fma(u00, a0, u01 * a1);
    s[i1] = fma(u10, a0, u11 * a1);
}

extern "C" __global__ void spectral_real_apply_diag_1q(
    double * __restrict__ kets,
    unsigned long long dim,
    unsigned long long half,
    int q,
    double d0, double d1,
    unsigned int y_off)
{
    unsigned long long m = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= half) return;
    unsigned long long k = (unsigned long long)(blockIdx.y + y_off);
    double *s = kets + k * dim;
    unsigned long long i0 = insert_zero_bit_u64(m, q);
    unsigned long long i1 = i0 | (1ULL << q);
    s[i0] *= d0;
    s[i1] *= d1;
}

extern "C" __global__ void spectral_real_apply_cx(
    double * __restrict__ kets,
    unsigned long long dim,
    unsigned long long quarter,
    int ctrl, int tgt,
    unsigned int y_off)
{
    unsigned long long m = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= quarter) return;
    unsigned long long k = (unsigned long long)(blockIdx.y + y_off);
    double *s = kets + k * dim;
    int lo = ctrl < tgt ? ctrl : tgt;
    int hi = ctrl < tgt ? tgt : ctrl;
    unsigned long long base = insert_zero_bit_u64(insert_zero_bit_u64(m, lo), hi);
    unsigned long long i0 = base | (1ULL << ctrl);
    unsigned long long i1 = i0 | (1ULL << tgt);
    double tmp = s[i0];
    s[i0] = s[i1];
    s[i1] = tmp;
}

extern "C" __global__ void spectral_real_apply_cz(
    double * __restrict__ kets,
    unsigned long long dim,
    unsigned long long quarter,
    int lo, int hi,
    unsigned int y_off)
{
    unsigned long long m = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= quarter) return;
    unsigned long long k = (unsigned long long)(blockIdx.y + y_off);
    double *s = kets + k * dim;
    unsigned long long base = insert_zero_bit_u64(insert_zero_bit_u64(m, lo), hi);
    unsigned long long idx = base | (1ULL << lo) | (1ULL << hi);
    s[idx] = -s[idx];
}

extern "C" __global__ void spectral_real_apply_swap(
    double * __restrict__ kets,
    unsigned long long dim,
    unsigned long long quarter,
    int lo, int hi,
    unsigned int y_off)
{
    unsigned long long m = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= quarter) return;
    unsigned long long k = (unsigned long long)(blockIdx.y + y_off);
    double *s = kets + k * dim;
    unsigned long long base = insert_zero_bit_u64(insert_zero_bit_u64(m, lo), hi);
    unsigned long long i01 = base | (1ULL << lo);
    unsigned long long i10 = base | (1ULL << hi);
    double tmp = s[i01];
    s[i01] = s[i10];
    s[i10] = tmp;
}

extern "C" __global__ void spectral_real_apply_2q(
    double * __restrict__ kets,
    unsigned long long dim,
    unsigned long long quarter,
    int q0, int q1,
    SpectralRealMat4x4 mat,
    unsigned int y_off)
{
    unsigned long long m = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= quarter) return;
    unsigned long long k = (unsigned long long)(blockIdx.y + y_off);
    double *s = kets + k * dim;
    int lo = q0 < q1 ? q0 : q1;
    int hi = q0 < q1 ? q1 : q0;
    unsigned long long base = insert_zero_bit_u64(insert_zero_bit_u64(m, lo), hi);
    unsigned long long bit0 = 1ULL << q0;
    unsigned long long bit1 = 1ULL << q1;
    unsigned long long idx[4] = { base, base | bit1, base | bit0, base | bit0 | bit1 };
    double a[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        a[j] = s[idx[j]];
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        double acc = mat.v[r * 4 + 0] * a[0];
        acc = fma(mat.v[r * 4 + 1], a[1], acc);
        acc = fma(mat.v[r * 4 + 2], a[2], acc);
        acc = fma(mat.v[r * 4 + 3], a[3], acc);
        s[idx[r]] = acc;
    }
}

extern "C" __global__ void spectral_real_apply_mcu(
    double * __restrict__ kets,
    unsigned long long dim,
    unsigned long long half,
    int tgt,
    unsigned long long ctrl_mask,
    double u00, double u01,
    double u10, double u11,
    unsigned int y_off)
{
    unsigned long long m = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= half) return;
    unsigned long long i0 = insert_zero_bit_u64(m, tgt);
    if ((i0 & ctrl_mask) != ctrl_mask) return;
    unsigned long long k = (unsigned long long)(blockIdx.y + y_off);
    double *s = kets + k * dim;
    unsigned long long i1 = i0 | (1ULL << tgt);
    double a0 = s[i0];
    double a1 = s[i1];
    s[i0] = fma(u00, a0, u01 * a1);
    s[i1] = fma(u10, a0, u11 * a1);
}

extern "C" __global__ void spectral_real_apply_pauli_rot(
    double * __restrict__ kets,
    unsigned long long dim,
    unsigned long long count,
    int pivot,
    unsigned long long xmask,
    unsigned long long zmask,
    int num_y,
    double c, double sn,
    unsigned int y_off)
{
    unsigned long long m = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= count) return;
    unsigned long long k = (unsigned long long)(blockIdx.y + y_off);
    double *s = kets + k * dim;
    unsigned long long i = insert_zero_bit_u64(m, pivot);
    unsigned long long j = i ^ xmask;
    double ai = s[i];
    double aj = s[j];
    double sn_eff = (num_y & 2) ? -sn : sn;
    double si = (__popcll(j & zmask) & 1) ? -sn_eff : sn_eff;
    double sj = (__popcll(i & zmask) & 1) ? -sn_eff : sn_eff;
    s[i] = fma(c, ai, si * aj);
    s[j] = fma(c, aj, sj * ai);
}

extern "C" __global__ void spectral_real_apply_unitary_nq(
    double * __restrict__ kets,
    unsigned long long dim,
    unsigned long long groups,
    UnitaryMeta meta,
    const double * __restrict__ u_mat,
    unsigned int y_off)
{
    unsigned long long m = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= groups) return;
    unsigned long long k_idx = (unsigned long long)(blockIdx.y + y_off);
    double *s = kets + k_idx * dim;
    unsigned long long base = m;
    for (int i = 0; i < meta.k; ++i) {
        base = insert_zero_bit_u64(base, meta.sorted[i]);
    }
    int size = 1 << meta.k;
    double local[16];
    for (int j = 0; j < size; ++j) {
        local[j] = s[base | meta.offsets[j]];
    }
    for (int r = 0; r < size; ++r) {
        double acc = 0.0;
        const double *row = u_mat + r * size;
        for (int c = 0; c < size; ++c) {
            acc = fma(row[c], local[c], acc);
        }
        s[base | meta.offsets[r]] = acc;
    }
}

// ---------- Real sector pack and unpack kernels ----------

extern "C" __global__ void spectral_real_pack_1q(
    const double * __restrict__ kets,
    double * __restrict__ s_buf,
    unsigned long long dim,
    unsigned long long half,
    int q, int r,
    unsigned int y_off)
{
    unsigned long long m = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= half) return;
    unsigned long long k = (unsigned long long)(blockIdx.y + y_off);
    const double *src = kets + k * dim;
    unsigned long long i0 = insert_zero_bit_u64(m, q);
    unsigned long long i1 = i0 | (1ULL << q);
    s_buf[k * half + m] = src[i0];
    s_buf[(k + (unsigned long long)r) * half + m] = src[i1];
}

extern "C" __global__ void spectral_real_unpack_1q(
    const double * __restrict__ out_buf,
    double * __restrict__ kets,
    unsigned long long dim,
    unsigned long long half,
    int q, int r,
    unsigned int y_off)
{
    unsigned long long m = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= half) return;
    unsigned long long k = (unsigned long long)(blockIdx.y + y_off);
    double *dst = kets + k * dim;
    unsigned long long i0 = insert_zero_bit_u64(m, q);
    unsigned long long i1 = i0 | (1ULL << q);
    dst[i0] = out_buf[k * half + m];
    dst[i1] = out_buf[(k + (unsigned long long)r) * half + m];
}

extern "C" __global__ void spectral_real_pack_2q(
    const double * __restrict__ kets,
    double * __restrict__ s_buf,
    unsigned long long dim,
    unsigned long long quarter,
    int q0, int q1, int r,
    unsigned int y_off)
{
    unsigned long long m = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= quarter) return;
    unsigned long long k = (unsigned long long)(blockIdx.y + y_off);
    const double *src = kets + k * dim;
    int lo = q0 < q1 ? q0 : q1;
    int hi = q0 < q1 ? q1 : q0;
    unsigned long long base = insert_zero_bit_u64(insert_zero_bit_u64(m, lo), hi);
    unsigned long long b0 = 1ULL << q0;
    unsigned long long b1 = 1ULL << q1;
    unsigned long long ur = (unsigned long long)r;
    s_buf[k * quarter + m] = src[base];
    s_buf[(ur + k) * quarter + m] = src[base | b1];
    s_buf[(2ULL * ur + k) * quarter + m] = src[base | b0];
    s_buf[(3ULL * ur + k) * quarter + m] = src[base | b0 | b1];
}

extern "C" __global__ void spectral_real_unpack_2q(
    const double * __restrict__ out_buf,
    double * __restrict__ kets,
    unsigned long long dim,
    unsigned long long quarter,
    int q0, int q1, int r,
    unsigned int y_off)
{
    unsigned long long m = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= quarter) return;
    unsigned long long k = (unsigned long long)(blockIdx.y + y_off);
    double *dst = kets + k * dim;
    int lo = q0 < q1 ? q0 : q1;
    int hi = q0 < q1 ? q1 : q0;
    unsigned long long base = insert_zero_bit_u64(insert_zero_bit_u64(m, lo), hi);
    unsigned long long b0 = 1ULL << q0;
    unsigned long long b1 = 1ULL << q1;
    unsigned long long ur = (unsigned long long)r;
    dst[base] = out_buf[k * quarter + m];
    dst[base | b1] = out_buf[(ur + k) * quarter + m];
    dst[base | b0] = out_buf[(2ULL * ur + k) * quarter + m];
    dst[base | b0 | b1] = out_buf[(3ULL * ur + k) * quarter + m];
}

// ---------- Batched INT8 1M Symmetric Gram (16 moduli) ----------

extern "C" __global__ void spectral_real_g16_col_exps(
    const double * __restrict__ S,
    unsigned long long rows,
    unsigned long long row_offset,
    unsigned long long k_chunk,
    int cols,
    int cols_pad,
    int * __restrict__ col_exps,
    unsigned int * __restrict__ bad_flag)
{
    int col = (int)blockIdx.x;
    if (col >= cols_pad) return;
    if (col >= cols) {
        if (threadIdx.x == 0) col_exps[col] = 0;
        return;
    }
    const double *col_ptr = S + (unsigned long long)col * rows + row_offset;
    int emax = 0;
    int has_sub = 0;
    for (unsigned long long i = (unsigned long long)threadIdx.x; i < k_chunk; i += (unsigned long long)blockDim.x) {
        double v = col_ptr[i];
        int ex = ozaki_extract_exp_biased(v);
        if (ex > emax) emax = ex;
        if (spectral_is_subnormal(v)) has_sub = 1;
    }
    __shared__ int s_max[256];
    __shared__ int s_sub[256];
    s_max[threadIdx.x] = emax;
    s_sub[threadIdx.x] = has_sub;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if ((int)threadIdx.x < stride) {
            if (s_max[threadIdx.x + stride] > s_max[threadIdx.x]) {
                s_max[threadIdx.x] = s_max[threadIdx.x + stride];
            }
            s_sub[threadIdx.x] |= s_sub[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        int e = s_max[0];
        col_exps[col] = e;
        if (e == 2047 || (s_sub[0] != 0 && e <= 53)) {
            atomicOr(bad_flag, 1U);
        }
    }
}

extern "C" __global__ void spectral_real_g16_pack(
    const double * __restrict__ S,
    unsigned long long rows,
    unsigned long long row_offset,
    unsigned long long k_chunk,
    int cols,
    int cols_pad,
    const int * __restrict__ col_exps,
    signed char * __restrict__ S_int8,
    unsigned int y_off)
{
    unsigned long long row = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= k_chunk) return;
    int col = (int)(blockIdx.y + y_off);
    if (col >= cols_pad) return;

    unsigned long long slice_stride = k_chunk * (unsigned long long)cols_pad;
    unsigned long long elem_off = (unsigned long long)col * k_chunk + row;

    if (col >= cols) {
        #pragma unroll
        for (int s = 0; s < SPECTRAL_G16_MOD_COUNT; ++s) {
            S_int8[(unsigned long long)s * slice_stride + elem_off] = 0;
        }
        return;
    }

    int e_col = col_exps[col];
    double v = S[(unsigned long long)col * rows + row_offset + row];
    OzakiLimbs4 lr = ozaki_split_limbs4(ozaki_double_to_block_i64(v, e_col));

    #pragma unroll
    for (int s = 0; s < SPECTRAL_G16_MOD_COUNT; ++s) {
        int mi = (int)OZAKI_MOD[s];
        float mf = OZAKI_MOD_F[s];
        float inv_mf = OZAKI_INV_M_F[s];
        float b14 = OZAKI_B14_F[s];
        float b28 = OZAKI_B28_F[s];
        float b42 = OZAKI_B42_F[s];
        int rr = ozaki_centered_mod_i32(lr, mf, inv_mf, b14, b28, b42, mi);
        S_int8[(unsigned long long)s * slice_stride + elem_off] = (signed char)rr;
    }
}

extern "C" __global__ void spectral_real_g16_crt_sym(
    const int * __restrict__ C_rr,
    int cols,
    int cols_pad,
    const int * __restrict__ col_exps,
    const unsigned int * __restrict__ bad_flag,
    double * __restrict__ A_out,
    int accumulate)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long ucols = (unsigned long long)cols;
    unsigned long long total = ucols * ucols;
    if (idx >= total) return;
    if (idx == 0ULL && *bad_flag != 0U) {
        A_out[0] = __longlong_as_double(0x7ff8000000000000LL);
        return;
    }
    unsigned long long row = idx % ucols;
    unsigned long long col = idx / ucols;

    int er = col_exps[row];
    int ec = col_exps[col];
    if (er == 0 || ec == 0) {
        if (!accumulate) {
            A_out[idx] = 0.0;
        }
        return;
    }

    unsigned long long ucols_pad = (unsigned long long)cols_pad;
    unsigned long long slice_stride = ucols_pad * ucols_pad;
    unsigned long long off_rc = col * ucols_pad + row;

    unsigned long long sr_hi = 0ULL, sr_lo = 0ULL;

    #pragma unroll
    for (int s = 0; s < SPECTRAL_G16_MOD_COUNT; ++s) {
        long long c_re = (long long)C_rr[(unsigned long long)s * slice_stride + off_rc];
        spectral_g16_crt_accum128(sr_hi, sr_lo, c_re, s);
    }

    int scale_exp = (er - 1075) + (ec - 1075);
    double re = spectral_g16_crt128_to_double(sr_hi, sr_lo, scale_exp);
    if (accumulate) {
        A_out[idx] += re;
    } else {
        A_out[idx] = re;
    }
}

// ---------- INT8 1M MMA recomb (15 moduli, S_out = S * C_eff, 16 <= K <= 128) ----------

extern "C" __global__ void spectral_real_oz15_pack_c_1m(
    const double * __restrict__ C_eff,
    int K,
    int N,
    int K_pad,
    int N_pad,
    unsigned int * __restrict__ g_A_1m,
    int * __restrict__ g_exp_C)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int k_blocks = K_pad >> 5;
    int n_tiles = N_pad >> 4;

    for (int n = (int)threadIdx.x; n < N_pad; n += (int)blockDim.x) {
        int er = 0;
        if (n < N) {
            const double *col_c = C_eff + (unsigned long long)n * (unsigned long long)K;
            for (int k = 0; k < K; ++k) {
                int ex = ozaki_extract_exp_biased(col_c[k]);
                if (ex > er) er = ex;
            }
        }
        g_exp_C[n] = er;
    }
    __syncthreads();

    int total = OZAKI_NUM_MOD * n_tiles * k_blocks * 32;
    for (int idx = (int)threadIdx.x; idx < total; idx += (int)blockDim.x) {
        int lane = idx & 31;
        int tmp = idx >> 5;
        int kb = tmp % k_blocks;
        tmp /= k_blocks;
        int nt = tmp % n_tiles;
        int s = tmp / n_tiles;

        int g = lane >> 2;
        int t = lane & 3;
        int n0 = nt * 16 + g;
        int n1 = n0 + 8;
        int k0 = kb * 32 + 4 * t;
        int k1 = kb * 32 + 16 + 4 * t;

        int en0 = g_exp_C[n0];
        int en1 = g_exp_C[n1];

        int mi = (int)OZAKI_MOD[s];
        int inv_ms = OZAKI_INV_MS_I[s];
        float mf = OZAKI_MOD_F[s];
        float inv_mf = OZAKI_INV_M_F[s];
        float b14 = OZAKI_B14_F[s];
        float b28 = OZAKI_B28_F[s];
        float b42 = OZAKI_B42_F[s];

        unsigned int ar[4];
        const int ns[4] = { n0, n1, n0, n1 };
        const int ens[4] = { en0, en1, en0, en1 };
        const int ks[4] = { k0, k0, k1, k1 };

        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            int n_col = ns[q];
            int en = ens[q];
            int k_start = ks[q];
            OzakiLimbs4 lr[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int kk = k_start + j;
                double u = (n_col < N && kk < K)
                    ? C_eff[(unsigned long long)n_col * (unsigned long long)K + (unsigned long long)kk]
                    : 0.0;
                lr[j] = ozaki_split_limbs4(ozaki_double_to_block_i64(u, en));
            }
            ar[q] = spectral_real_pack4_1m_prescaled_f32(
                lr, mf, inv_mf, b14, b28, b42, mi, inv_ms);
        }

        unsigned long long base = ((unsigned long long)((s * n_tiles + nt) * k_blocks + kb)) * (4ULL * 32ULL);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            g_A_1m[base + (unsigned long long)q * 32ULL + (unsigned long long)lane] = ar[q];
        }
    }
#else
    (void)C_eff; (void)K; (void)N; (void)K_pad; (void)N_pad; (void)g_A_1m; (void)g_exp_C;
#endif
}

extern "C" __launch_bounds__(128, 3) __global__ void spectral_real_oz15_recomb_1m(
    const double * __restrict__ S,
    double * __restrict__ S_out,
    unsigned long long M,
    int K,
    int N,
    int K_pad,
    int N_pad,
    const unsigned int * __restrict__ g_A_1m,
    const int * __restrict__ g_exp_C,
    const double * __restrict__ C_eff_fb)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    int k_blocks = K_pad >> 5;
    int n_tiles = N_pad >> 4;
    int lane = (int)(threadIdx.x & 31);
    int g = lane >> 2;
    int t = lane & 3;
    int col0 = 2 * t;
    int col1 = 2 * t + 1;

    unsigned long long total_warps = (M + 7ULL) >> 3;
    unsigned long long grid_warps = ((unsigned long long)gridDim.x * blockDim.x) >> 5;
    unsigned long long start_warp = ((unsigned long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;

    for (unsigned long long warp_id = start_warp; warp_id < total_warps; warp_id += grid_warps) {
        unsigned long long warp_base = warp_id * 8ULL;
        unsigned long long m_in = warp_base + (unsigned long long)g;

        double v0[4][4], v1[4][4];
        int e_row = 0;
        int has_sub = 0;

        if (m_in < M) {
            for (int kb = 0; kb < k_blocks; ++kb) {
                int k_base = kb * 32;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int k0 = k_base + 4 * t + j;
                    int k1 = k_base + 16 + 4 * t + j;
                    v0[kb][j] = (k0 < K) ? S[(unsigned long long)k0 * M + m_in] : 0.0;
                    v1[kb][j] = (k1 < K) ? S[(unsigned long long)k1 * M + m_in] : 0.0;
                    int ex0 = ozaki_extract_exp_biased(v0[kb][j]);
                    int ex1 = ozaki_extract_exp_biased(v1[kb][j]);
                    int mm = ex0 > ex1 ? ex0 : ex1;
                    if (mm > e_row) e_row = mm;
                    if (spectral_is_subnormal(v0[kb][j]) || spectral_is_subnormal(v1[kb][j])) {
                        has_sub = 1;
                    }
                }
            }
        } else {
            for (int kb = 0; kb < k_blocks; ++kb) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    v0[kb][j] = 0.0;
                    v1[kb][j] = 0.0;
                }
            }
        }

        int sh = __shfl_xor_sync(0xFFFFFFFFU, e_row, 1);
        if (sh > e_row) e_row = sh;
        sh = __shfl_xor_sync(0xFFFFFFFFU, e_row, 2);
        if (sh > e_row) e_row = sh;
        has_sub |= __shfl_xor_sync(0xFFFFFFFFU, has_sub, 1);
        has_sub |= __shfl_xor_sync(0xFFFFFFFFU, has_sub, 2);

        bool row_wide = (m_in < M)
            && (e_row == 2047 || (has_sub != 0 && e_row <= 53));
        unsigned int wide_mask = __ballot_sync(0xFFFFFFFFU, row_wide);

        if (wide_mask != 0U) {
            for (int c = 0; c < 8; ++c) {
                if ((wide_mask & (1U << (4 * c))) == 0U) continue;
                unsigned long long mc = warp_base + (unsigned long long)c;
                for (int n = lane; n < N; n += 32) {
                    double acc = 0.0;
                    const double *col_c = C_eff_fb + (unsigned long long)n * (unsigned long long)K;
                    for (int k = 0; k < K; ++k) {
                        acc = fma(S[(unsigned long long)k * M + mc], col_c[k], acc);
                    }
                    S_out[(unsigned long long)n * M + mc] = acc;
                }
            }
            if (wide_mask == 0xFFFFFFFFU) continue;
        }

        OzakiLimbs4 lr0[4][4], lr1[4][4];
        for (int kb = 0; kb < k_blocks; ++kb) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                lr0[kb][j] = ozaki_split_limbs4(ozaki_double_to_block_i64(v0[kb][j], e_row));
                lr1[kb][j] = ozaki_split_limbs4(ozaki_double_to_block_i64(v1[kb][j], e_row));
            }
        }

        int e_c0 = __shfl_sync(0xFFFFFFFFU, e_row, col0 * 4);
        int e_c1 = __shfl_sync(0xFFFFFFFFU, e_row, col1 * 4);
        bool skip0 = (warp_base + (unsigned long long)col0 >= M)
            || ((wide_mask & (1U << (4 * col0))) != 0U);
        bool skip1 = (warp_base + (unsigned long long)col1 >= M)
            || ((wide_mask & (1U << (4 * col1))) != 0U);

        for (int nt = 0; nt < n_tiles; ++nt) {
            int n_lo = nt * 16 + g;
            int n_hi = n_lo + 8;
            int en_lo = g_exp_C[n_lo];
            int en_hi = g_exp_C[n_hi];

            OzakiAcc128 sr[4] = {{0U, 0U, 0U, 0U}, {0U, 0U, 0U, 0U}, {0U, 0U, 0U, 0U}, {0U, 0U, 0U, 0U}};

            #pragma unroll 1
            for (int s = 0; s < OZAKI_NUM_MOD; ++s) {
                int mi = (int)OZAKI_MOD[s];
                float mf = OZAKI_MOD_F[s];
                float inv_mf = OZAKI_INV_M_F[s];
                float b14 = OZAKI_B14_F[s];
                float b28 = OZAKI_B28_F[s];
                float b42 = OZAKI_B42_F[s];
                unsigned int w0 = OZAKI_W0[s];
                unsigned int w1 = OZAKI_W1[s];
                unsigned int w2 = OZAKI_W2[s];
                unsigned int w3 = OZAKI_W3[s];

                int acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;

                for (int kb = 0; kb < k_blocks; ++kb) {
                    unsigned int b0 = spectral_real_pack4_1m_f32(lr0[kb], mf, inv_mf, b14, b28, b42, mi);
                    unsigned int b1 = spectral_real_pack4_1m_f32(lr1[kb], mf, inv_mf, b14, b28, b42, mi);

                    unsigned long long base = ((unsigned long long)((s * n_tiles + nt) * k_blocks + kb)) * (4ULL * 32ULL);
                    int p0, p1, p2, p3;
                    ozaki_mma_m16n8k32_s8(
                        p0, p1, p2, p3,
                        __ldg(&g_A_1m[base + 0 * 32 + lane]), __ldg(&g_A_1m[base + 1 * 32 + lane]),
                        __ldg(&g_A_1m[base + 2 * 32 + lane]), __ldg(&g_A_1m[base + 3 * 32 + lane]),
                        b0, b1);
                    acc0 += p0;
                    acc1 += p1;
                    acc2 += p2;
                    acc3 += p3;
                }

                ozaki_crt_accum128_prescaled(sr[0], acc0, mf, inv_mf, mi, w0, w1, w2, w3);
                ozaki_crt_accum128_prescaled(sr[1], acc1, mf, inv_mf, mi, w0, w1, w2, w3);
                ozaki_crt_accum128_prescaled(sr[2], acc2, mf, inv_mf, mi, w0, w1, w2, w3);
                ozaki_crt_accum128_prescaled(sr[3], acc3, mf, inv_mf, mi, w0, w1, w2, w3);
            }

            if (!skip0) {
                unsigned long long m0 = warp_base + (unsigned long long)col0;
                if (n_lo < N) {
                    int sc = (en_lo - 1075) + (e_c0 - 1075);
                    S_out[(unsigned long long)n_lo * M + m0] =
                        (e_c0 == 0 || en_lo == 0) ? 0.0 : ozaki_acc128_to_double(sr[0], sc);
                }
                if (n_hi < N) {
                    int sc = (en_hi - 1075) + (e_c0 - 1075);
                    S_out[(unsigned long long)n_hi * M + m0] =
                        (e_c0 == 0 || en_hi == 0) ? 0.0 : ozaki_acc128_to_double(sr[2], sc);
                }
            }
            if (!skip1) {
                unsigned long long m1 = warp_base + (unsigned long long)col1;
                if (n_lo < N) {
                    int sc = (en_lo - 1075) + (e_c1 - 1075);
                    S_out[(unsigned long long)n_lo * M + m1] =
                        (e_c1 == 0 || en_lo == 0) ? 0.0 : ozaki_acc128_to_double(sr[1], sc);
                }
                if (n_hi < N) {
                    int sc = (en_hi - 1075) + (e_c1 - 1075);
                    S_out[(unsigned long long)n_hi * M + m1] =
                        (e_c1 == 0 || en_hi == 0) ? 0.0 : ozaki_acc128_to_double(sr[3], sc);
                }
            }
        }
    }
#else
    (void)S; (void)S_out; (void)M; (void)K; (void)N; (void)K_pad; (void)N_pad;
    (void)g_A_1m; (void)g_exp_C; (void)C_eff_fb;
#endif
}

// ---------- Batched INT8 1M tiled transpose recomb (16 moduli, 128 <= K <= 512) ----------

extern "C" __global__ void spectral_real_oz16_pack_c_1m(
    const double * __restrict__ C_eff,
    int K,
    int N,
    int K_pad,
    int N_pad,
    signed char * __restrict__ C_int8,
    int * __restrict__ c_col_exps)
{
    int col = (int)blockIdx.x;
    if (col >= N_pad) return;
    int emax = 0;
    if (col < N) {
        const double *c_ptr = C_eff + (unsigned long long)col * (unsigned long long)K;
        for (int k = (int)threadIdx.x; k < K; k += (int)blockDim.x) {
            int ex = ozaki_extract_exp_biased(c_ptr[k]);
            if (ex > emax) emax = ex;
        }
    }
    __shared__ int s_emax[256];
    s_emax[threadIdx.x] = emax;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if ((int)threadIdx.x < stride && s_emax[threadIdx.x + stride] > s_emax[threadIdx.x]) {
            s_emax[threadIdx.x] = s_emax[threadIdx.x + stride];
        }
        __syncthreads();
    }
    int e_col = s_emax[0];
    if (threadIdx.x == 0) c_col_exps[col] = e_col;

    unsigned long long slice_stride = (unsigned long long)K_pad * (unsigned long long)N_pad;
    for (int k = (int)threadIdx.x; k < K_pad; k += (int)blockDim.x) {
        unsigned long long off = (unsigned long long)col * (unsigned long long)K_pad + (unsigned long long)k;
        if (col >= N || k >= K) {
            #pragma unroll
            for (int s = 0; s < SPECTRAL_G16_MOD_COUNT; ++s) {
                C_int8[(unsigned long long)s * slice_stride + off] = 0;
            }
            continue;
        }
        double u = C_eff[(unsigned long long)col * (unsigned long long)K + (unsigned long long)k];
        OzakiLimbs4 lr = ozaki_split_limbs4(ozaki_double_to_block_i64(u, e_col));
        #pragma unroll
        for (int s = 0; s < SPECTRAL_G16_MOD_COUNT; ++s) {
            int mi = (int)OZAKI_MOD[s];
            float mf = OZAKI_MOD_F[s];
            float inv_mf = OZAKI_INV_M_F[s];
            float b14 = OZAKI_B14_F[s];
            float b28 = OZAKI_B28_F[s];
            float b42 = OZAKI_B42_F[s];
            int rr = ozaki_centered_mod_i32(lr, mf, inv_mf, b14, b28, b42, mi);
            C_int8[(unsigned long long)s * slice_stride + off] = (signed char)rr;
        }
    }
}

extern "C" __global__ void spectral_real_oz16_pack_s_chunk_1m(
    const double * __restrict__ S,
    unsigned long long M,
    unsigned long long m_offset,
    int m_chunk,
    int K,
    int K_pad,
    signed char * __restrict__ S_t_int8,
    int * __restrict__ row_exps)
{
    int tile_m = (int)blockIdx.x * 32;
    int tx = (int)threadIdx.x;
    int ty = (int)threadIdx.y;
    int lm = tile_m + tx;
    bool valid_row = lm < m_chunk;

    int local_emax = 0;
    int local_sub = 0;
    if (valid_row) {
        unsigned long long gm = m_offset + (unsigned long long)lm;
        for (int k = ty; k < K; k += 4) {
            double v = S[(unsigned long long)k * M + gm];
            int ex = ozaki_extract_exp_biased(v);
            if (ex > local_emax) local_emax = ex;
            if (spectral_is_subnormal(v)) local_sub = 1;
        }
    }
    __shared__ int s_emax[4][32];
    __shared__ int s_sub[4][32];
    s_emax[ty][tx] = local_emax;
    s_sub[ty][tx] = local_sub;
    __syncthreads();

    int e_row = s_emax[0][tx];
    int has_sub = s_sub[0][tx];
    #pragma unroll
    for (int w = 1; w < 4; ++w) {
        if (s_emax[w][tx] > e_row) e_row = s_emax[w][tx];
        has_sub |= s_sub[w][tx];
    }
    bool row_bad = (e_row == 2047) || (has_sub != 0 && e_row <= 53);
    if (ty == 0 && valid_row) {
        row_exps[lm] = row_bad ? -1 : e_row;
    }

    __shared__ signed char s_tr[32][33];

    unsigned long long slice_stride = (unsigned long long)K_pad * (unsigned long long)m_chunk;
    int m_limit = m_chunk - tile_m;
    if (m_limit > 32) m_limit = 32;

    for (int k_tile = 0; k_tile < K_pad; k_tile += 32) {
        OzakiLimbs4 lr_buf[8];
        if (valid_row && !row_bad) {
            unsigned long long gm = m_offset + (unsigned long long)lm;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int kk = k_tile + ty + 4 * j;
                if (kk < K) {
                    double v = S[(unsigned long long)kk * M + gm];
                    lr_buf[j] = ozaki_split_limbs4(ozaki_double_to_block_i64(v, e_row));
                } else {
                    lr_buf[j].l0 = lr_buf[j].l1 = lr_buf[j].l2 = lr_buf[j].l3 = 0.0f;
                }
            }
        }
        for (int s = 0; s < SPECTRAL_G16_MOD_COUNT; ++s) {
            int mi = (int)OZAKI_MOD[s];
            float mf = OZAKI_MOD_F[s];
            float inv_mf = OZAKI_INV_M_F[s];
            float b14 = OZAKI_B14_F[s];
            float b28 = OZAKI_B28_F[s];
            float b42 = OZAKI_B42_F[s];

            if (valid_row) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int jj = ty + 4 * j;
                    int kk = k_tile + jj;
                    if (!row_bad && kk < K) {
                        int rr = ozaki_centered_mod_i32(lr_buf[j], mf, inv_mf, b14, b28, b42, mi);
                        s_tr[tx][jj] = (signed char)rr;
                    } else {
                        s_tr[tx][jj] = 0;
                    }
                }
            }
            __syncthreads();

            int k_out = k_tile + tx;
            if (k_out < K_pad) {
                unsigned long long base_r = (unsigned long long)s * slice_stride;
                for (int r_i = ty; r_i < m_limit; r_i += 4) {
                    unsigned long long dst = (unsigned long long)(tile_m + r_i) * (unsigned long long)K_pad + (unsigned long long)k_out;
                    S_t_int8[base_r + dst] = s_tr[r_i][tx];
                }
            }
            __syncthreads();
        }
    }
}

extern "C" __global__ void spectral_real_oz16_crt_recomb_chunk(
    const int * __restrict__ O_s32,
    const double * __restrict__ S,
    const double * __restrict__ C_eff,
    unsigned long long M,
    unsigned long long m_offset,
    int m_chunk,
    int K,
    int N,
    int N_pad,
    const int * __restrict__ row_exps,
    const int * __restrict__ c_col_exps,
    double * __restrict__ S_out)
{
    __shared__ double tile_out[32][33];

    int tile_m = (int)blockIdx.x * 32;
    int tile_n = (int)blockIdx.y * 32;
    int tx = (int)threadIdx.x;
    int ty = (int)threadIdx.y;
    int n_idx = tile_n + tx;

    unsigned long long slice_stride = (unsigned long long)N_pad * (unsigned long long)m_chunk;
    int ec = (n_idx < N) ? c_col_exps[n_idx] : 0;

    int m_limit = m_chunk - tile_m;
    if (m_limit > 32) m_limit = 32;

    for (int r_i = ty; r_i < m_limit; r_i += 4) {
        if (n_idx < N) {
            int lm = tile_m + r_i;
            int er = row_exps[lm];
            if (er < 0) {
                unsigned long long gm = m_offset + (unsigned long long)lm;
                const double *col_c = C_eff + (unsigned long long)n_idx * (unsigned long long)K;
                double acc = 0.0;
                for (int k = 0; k < K; ++k) {
                    acc = fma(S[(unsigned long long)k * M + gm], col_c[k], acc);
                }
                tile_out[r_i][tx] = acc;
            } else if (er == 0 || ec == 0) {
                tile_out[r_i][tx] = 0.0;
            } else {
                unsigned long long off = (unsigned long long)lm * (unsigned long long)N_pad + (unsigned long long)n_idx;
                unsigned long long sr_hi = 0ULL, sr_lo = 0ULL;
                #pragma unroll
                for (int s = 0; s < SPECTRAL_G16_MOD_COUNT; ++s) {
                    long long p1 = (long long)O_s32[(unsigned long long)s * slice_stride + off];
                    spectral_g16_crt_accum128(sr_hi, sr_lo, p1, s);
                }
                int sc = (er - 1075) + (ec - 1075);
                tile_out[r_i][tx] = spectral_g16_crt128_to_double(sr_hi, sr_lo, sc);
            }
        }
    }
    __syncthreads();

    int lm_out = tile_m + tx;
    if (lm_out < m_chunk) {
        unsigned long long gm = m_offset + (unsigned long long)lm_out;
        int n_limit = N - tile_n;
        if (n_limit > 32) n_limit = 32;
        for (int c_i = ty; c_i < n_limit; c_i += 4) {
            S_out[(unsigned long long)(tile_n + c_i) * M + gm] = tile_out[tx][c_i];
        }
    }
}

// ---------- Native real FP64 fallbacks ----------

extern "C" __global__ void spectral_real_gram_fp64(
    const double * __restrict__ S,
    unsigned long long rows,
    int cols,
    double * __restrict__ A_out,
    unsigned int y_off)
{
    unsigned long long row = (unsigned long long)blockIdx.x;
    unsigned long long col = (unsigned long long)(blockIdx.y + y_off);
    unsigned long long ucols = (unsigned long long)cols;
    if (row >= ucols || col >= ucols) return;
    const double *pa = S + row * rows;
    const double *pb = S + col * rows;

    double re = 0.0;
    for (unsigned long long i = (unsigned long long)threadIdx.x; i < rows; i += (unsigned long long)blockDim.x) {
        re = fma(pa[i], pb[i], re);
    }

    __shared__ double s_re[256];
    s_re[threadIdx.x] = re;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if ((int)threadIdx.x < stride) {
            s_re[threadIdx.x] += s_re[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        A_out[col * ucols + row] = s_re[0];
    }
}

extern "C" __global__ void spectral_real_recomb_fp64(
    const double * __restrict__ S,
    const double * __restrict__ C_eff,
    unsigned long long M,
    int K,
    int N,
    double * __restrict__ S_out,
    unsigned int y_off)
{
    unsigned long long m = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    int n = (int)(blockIdx.y + y_off);
    if (n >= N) return;
    const double *col_c = C_eff + (unsigned long long)n * (unsigned long long)K;
    double acc = 0.0;
    for (int k = 0; k < K; ++k) {
        acc = fma(S[(unsigned long long)k * M + m], col_c[k], acc);
    }
    S_out[(unsigned long long)n * M + m] = acc;
}

// ---------- Real readout and adjoint gradient kernels ----------

extern "C" __global__ void spectral_real_trace_partials(
    const double * __restrict__ kets,
    unsigned long long total_amps,
    double * __restrict__ partials)
{
    double acc = 0.0;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < total_amps;
         i += stride)
    {
        double a = kets[i];
        acc = fma(a, a, acc);
    }
    __shared__ double s_acc[256];
    s_acc[threadIdx.x] = acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) s_acc[threadIdx.x] += s_acc[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) partials[blockIdx.x] = s_acc[0];
}

extern "C" __global__ void spectral_real_probabilities(
    const double * __restrict__ kets,
    unsigned long long dim,
    int r,
    double * __restrict__ probs)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dim) return;
    double acc = 0.0;
    for (int k = 0; k < r; ++k) {
        double a = kets[(unsigned long long)k * dim + idx];
        acc = fma(a, a, acc);
    }
    probs[idx] = acc;
}

extern "C" __global__ void spectral_real_pauli_partials(
    const double * __restrict__ kets,
    unsigned long long dim,
    int r,
    const unsigned long long * __restrict__ xmasks,
    const unsigned long long * __restrict__ zmasks,
    const int * __restrict__ num_ys,
    int num_masks,
    unsigned int blocks_per_mask,
    double * __restrict__ partials,
    unsigned int y_off)
{
    int m_idx = (int)(blockIdx.y + y_off);
    if (m_idx >= num_masks) return;
    int ny = num_ys[m_idx];
    if ((ny & 1) != 0) {
        if (threadIdx.x == 0) {
            partials[(unsigned long long)m_idx * blocks_per_mask + blockIdx.x] = 0.0;
        }
        return;
    }
    unsigned long long xm = xmasks[m_idx];
    unsigned long long zm = zmasks[m_idx];
    double y_sign = (ny & 2) ? -1.0 : 1.0;

    double re_acc = 0.0;
    unsigned long long stride = (unsigned long long)blocks_per_mask * blockDim.x;
    for (unsigned long long j = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         j < dim;
         j += stride)
    {
        unsigned long long i = j ^ xm;
        double sign = (__popcll(j & zm) & 1) ? -y_sign : y_sign;
        for (int k = 0; k < r; ++k) {
            const double *ket = kets + (unsigned long long)k * dim;
            re_acc = fma(sign, ket[i] * ket[j], re_acc);
        }
    }

    __shared__ double s_re[256];
    s_re[threadIdx.x] = re_acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) s_re[threadIdx.x] += s_re[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        partials[(unsigned long long)m_idx * blocks_per_mask + blockIdx.x] = s_re[0];
    }
}

extern "C" __global__ void spectral_real_build_lambda_and_value(
    const double * __restrict__ phi,
    double * __restrict__ lambda,
    unsigned long long dim,
    int r,
    const double * __restrict__ coeffs,
    const unsigned long long * __restrict__ xmasks,
    const unsigned long long * __restrict__ zmasks,
    const int * __restrict__ num_ys,
    int num_terms,
    double * __restrict__ val_partials)
{
    double val_acc = 0.0;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < dim;
         i += stride)
    {
        for (int k = 0; k < r; ++k) {
            const double *pk = phi + (unsigned long long)k * dim;
            double *lk = lambda + (unsigned long long)k * dim;
            double re = 0.0;
            for (int t = 0; t < num_terms; ++t) {
                unsigned long long j = i ^ xmasks[t];
                double y_sign = (num_ys[t] & 2) ? -1.0 : 1.0;
                double sign = (__popcll(j & zmasks[t]) & 1) ? -y_sign : y_sign;
                re = fma(coeffs[t] * sign, pk[j], re);
            }
            lk[i] = re;
            val_acc = fma(pk[i], re, val_acc);
        }
    }
    __shared__ double s_val[256];
    s_val[threadIdx.x] = val_acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) s_val[threadIdx.x] += s_val[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) val_partials[blockIdx.x] = s_val[0];
}

extern "C" __global__ void spectral_real_accum_gen_grad(
    const double * __restrict__ phi,
    const double * __restrict__ lambda,
    unsigned long long dim,
    int r,
    unsigned long long xmask,
    unsigned long long zmask,
    int num_y,
    double * __restrict__ partials)
{
    double y_sign = (num_y & 2) ? -1.0 : 1.0;
    double re_acc = 0.0;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long j = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         j < dim;
         j += stride)
    {
        unsigned long long i = j ^ xmask;
        double sign = (__popcll(j & zmask) & 1) ? -y_sign : y_sign;
        for (int k = 0; k < r; ++k) {
            double a = phi[(unsigned long long)k * dim + j];
            double b = lambda[(unsigned long long)k * dim + i];
            re_acc = fma(sign, b * a, re_acc);
        }
    }

    __shared__ double s_im[256];
    s_im[threadIdx.x] = re_acc;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) s_im[threadIdx.x] += s_im[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) partials[blockIdx.x] = s_im[0];
}
