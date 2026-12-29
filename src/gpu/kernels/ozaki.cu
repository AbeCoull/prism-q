// Guarded 3M Ozaki-II (15-modulus 128-bit RNS/CRT) 5-qubit statevector kernels.
// Uses sm_80+ INT8 tensor cores (mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32)
// with per-column dynamic-range fallback to native FP64.

#define OZAKI_NUM_MOD 15
#define OZAKI_MAX_MOD 16

// Shared 16-modulus tables: the 15-modulus 5q statevector kernels index 0..OZAKI_NUM_MOD,
// and the 16-modulus spectral kernels in spectral.cu index 0..OZAKI_MAX_MOD.
__device__ __constant__ unsigned int OZAKI_MOD[OZAKI_MAX_MOD] = {
    256U, 255U, 253U, 251U, 247U, 241U, 239U, 233U,
    229U, 227U, 223U, 211U, 199U, 197U, 193U, 191U
};

__device__ __constant__ float OZAKI_MOD_F[OZAKI_MAX_MOD] = {
    256.0f, 255.0f, 253.0f, 251.0f, 247.0f, 241.0f, 239.0f, 233.0f,
    229.0f, 227.0f, 223.0f, 211.0f, 199.0f, 197.0f, 193.0f, 191.0f
};

__device__ __constant__ float OZAKI_INV_M_F[OZAKI_MAX_MOD] = {
    1.0f / 256.0f, 1.0f / 255.0f, 1.0f / 253.0f, 1.0f / 251.0f,
    1.0f / 247.0f, 1.0f / 241.0f, 1.0f / 239.0f, 1.0f / 233.0f,
    1.0f / 229.0f, 1.0f / 227.0f, 1.0f / 223.0f, 1.0f / 211.0f,
    1.0f / 199.0f, 1.0f / 197.0f, 1.0f / 193.0f, 1.0f / 191.0f
};

__device__ __constant__ int OZAKI_INV_MS_I[OZAKI_NUM_MOD] = {
    249, 158, 64, 184, 149, 121, 15, 32,
    98, 112, 19, 195, 14, 136, 82
};

__device__ __constant__ float OZAKI_B14_F[OZAKI_MAX_MOD] = {
    0.0f, 64.0f, -61.0f, 69.0f, 82.0f, -4.0f, -107.0f, 74.0f,
    -104.0f, 40.0f, 105.0f, -74.0f, 66.0f, 33.0f, -21.0f, -42.0f
};

__device__ __constant__ float OZAKI_B28_F[OZAKI_MAX_MOD] = {
    0.0f, 16.0f, -74.0f, -8.0f, 55.0f, 16.0f, -23.0f, -116.0f,
    53.0f, 11.0f, 98.0f, -10.0f, -22.0f, -93.0f, 55.0f, 45.0f
};

__device__ __constant__ float OZAKI_B42_F[OZAKI_MAX_MOD] = {
    0.0f, 4.0f, -40.0f, -50.0f, 64.0f, -64.0f, 71.0f, 37.0f,
    -16.0f, -14.0f, 32.0f, -104.0f, -59.0f, 83.0f, 3.0f, 20.0f
};

__device__ __constant__ unsigned int OZAKI_W0[OZAKI_MAX_MOD] = {
    0x00000000U, 0x01010101U, 0x8eac040cU, 0xd0105198U,
    0xf3901095U, 0x010fef01U, 0x09a3e202U, 0x328a7012U,
    0xef3b3fb8U, 0xa2657f70U, 0x89c2024cU, 0xad7f64b4U,
    0x20292a74U, 0x3facd51eU, 0x01539095U, 0x02ae3da8U
};

__device__ __constant__ unsigned int OZAKI_W1[OZAKI_MAX_MOD] = {
    0x00000000U, 0x01010101U, 0xeecc652fU, 0x465fdf5cU,
    0x39010953U, 0xef010fefU, 0xa0ab6179U, 0x46514e02U,
    0x313011e2U, 0x75494dd0U, 0x38404978U, 0x53b7342bU,
    0xa21727e1U, 0x4f44df83U, 0x6f6b70bfU, 0x22d92182U
};

__device__ __constant__ unsigned int OZAKI_W2[OZAKI_MAX_MOD] = {
    0x00000000U, 0x01010101U, 0x51f5e1a4U, 0x7d734041U,
    0x9010953fU, 0x0fef010fU, 0x75d30336U, 0x08ca29c0U,
    0xb3fb8744U, 0xc67c0d88U, 0x08092f11U, 0x3de07479U,
    0x3b2d066eU, 0x725af6e7U, 0x8f40feacU, 0xc506b39aU
};

__device__ __constant__ unsigned int OZAKI_W3[OZAKI_MAX_MOD] = {
    0x01000000U, 0x01010101U, 0x0103091bU, 0x0105197fU,
    0x010953f3U, 0x010fef01U, 0x0112358eU, 0x01194538U,
    0x011e2ef3U, 0x0120b470U, 0x0125e227U, 0x013698dfU,
    0x0149539eU, 0x014cab88U, 0x01539094U, 0x01571ed3U
};

// 96-bit CRT weights round(2^96 / m_s) and integer Barrett multipliers floor(2^32 / m_s).
__device__ __constant__ unsigned int OZAKI_V0[OZAKI_NUM_MOD] = {
    0x00000000U, 0x01010101U, 0xeecc6530U, 0x465fdf5dU,
    0x39010954U, 0xef010fefU, 0xa0ab6179U, 0x46514e02U,
    0x313011e3U, 0x75494dd1U, 0x38404979U, 0x53b7342cU,
    0xa21727e1U, 0x4f44df83U, 0x6f6b70bfU
};

__device__ __constant__ unsigned int OZAKI_V1[OZAKI_NUM_MOD] = {
    0x00000000U, 0x01010101U, 0x51f5e1a4U, 0x7d734041U,
    0x9010953fU, 0x0fef010fU, 0x75d30336U, 0x08ca29c0U,
    0xb3fb8744U, 0xc67c0d88U, 0x08092f11U, 0x3de07479U,
    0x3b2d066eU, 0x725af6e7U, 0x8f40feacU
};

__device__ __constant__ unsigned int OZAKI_V2[OZAKI_NUM_MOD] = {
    0x01000000U, 0x01010101U, 0x0103091bU, 0x0105197fU,
    0x010953f3U, 0x010fef01U, 0x0112358eU, 0x01194538U,
    0x011e2ef3U, 0x0120b470U, 0x0125e227U, 0x013698dfU,
    0x0149539eU, 0x014cab88U, 0x01539094U
};

__device__ __constant__ unsigned int OZAKI_BARRETT[OZAKI_NUM_MOD] = {
    0x01000000U, 0x01010101U, 0x0103091bU, 0x0105197fU,
    0x010953f3U, 0x010fef01U, 0x0112358eU, 0x01194538U,
    0x011e2ef3U, 0x0120b470U, 0x0125e227U, 0x013698dfU,
    0x0149539eU, 0x014cab88U, 0x01539094U
};

#define OZAKI_M_MANT 0x1.87d48a7f37eafp-1
#define OZAKI_M_EXP 118

struct OzakiLimbs4 {
    float l0;
    float l1;
    float l2;
    float l3;
};

__device__ __forceinline__ unsigned long long ozaki_5q_base(
    unsigned long long m, int q0, int q1, int q2, int q3, int q4)
{
    unsigned long long v = insert_zero_bit_u64(m, q0);
    v = insert_zero_bit_u64(v, q1);
    v = insert_zero_bit_u64(v, q2);
    v = insert_zero_bit_u64(v, q3);
    v = insert_zero_bit_u64(v, q4);
    return v;
}

__device__ __forceinline__ unsigned long long ozaki_5q_offset(
    int k, int q0, int q1, int q2, int q3, int q4)
{
    unsigned long long off = 0ULL;
    if (k & 1) off |= (1ULL << q0);
    if (k & 2) off |= (1ULL << q1);
    if (k & 4) off |= (1ULL << q2);
    if (k & 8) off |= (1ULL << q3);
    if (k & 16) off |= (1ULL << q4);
    return off;
}

__device__ __forceinline__ unsigned long long ozaki_6q_base(
    unsigned long long m, int q0, int q1, int q2, int q3, int q4, int q5)
{
    unsigned long long v = insert_zero_bit_u64(m, q0);
    v = insert_zero_bit_u64(v, q1);
    v = insert_zero_bit_u64(v, q2);
    v = insert_zero_bit_u64(v, q3);
    v = insert_zero_bit_u64(v, q4);
    v = insert_zero_bit_u64(v, q5);
    return v;
}

__device__ __forceinline__ unsigned long long ozaki_6q_offset(
    int k, int q0, int q1, int q2, int q3, int q4, int q5)
{
    unsigned long long off = 0ULL;
    if (k & 1) off |= (1ULL << q0);
    if (k & 2) off |= (1ULL << q1);
    if (k & 4) off |= (1ULL << q2);
    if (k & 8) off |= (1ULL << q3);
    if (k & 16) off |= (1ULL << q4);
    if (k & 32) off |= (1ULL << q5);
    return off;
}

__device__ __forceinline__ int ozaki_extract_exp_biased(double x) {
    unsigned long long bits = (unsigned long long)__double_as_longlong(x);
    return (int)((bits >> 52) & 0x7FFULL);
}

__device__ __forceinline__ long long ozaki_double_to_block_i64(double x, int e_max) {
    unsigned long long bits = (unsigned long long)__double_as_longlong(x);
    int exp = (int)((bits >> 52) & 0x7FFULL);
    if (exp == 0 || exp == 2047) return 0LL;
    int shift = e_max - exp;
    if (shift >= 54) return 0LL;
    long long m = (long long)((bits & 0x000FFFFFFFFFFFFFULL) | 0x0010000000000000ULL);
    if (shift > 0) {
        long long half = 1LL << (shift - 1);
        m = (m + half) >> shift;
    }
    return (bits >> 63) ? -m : m;
}

__device__ __forceinline__ OzakiLimbs4 ozaki_split_limbs4(long long v) {
    int c0 = (int)(v & 0x3FFFLL);
    if (c0 >= 8192) c0 -= 16384;
    v = (v - c0) >> 14;
    int c1 = (int)(v & 0x3FFFLL);
    if (c1 >= 8192) c1 -= 16384;
    v = (v - c1) >> 14;
    int c2 = (int)(v & 0x3FFFLL);
    if (c2 >= 8192) c2 -= 16384;
    v = (v - c2) >> 14;
    int c3 = (int)v;
    OzakiLimbs4 out;
    out.l0 = (float)c0;
    out.l1 = (float)c1;
    out.l2 = (float)c2;
    out.l3 = (float)c3;
    return out;
}

__device__ __forceinline__ int ozaki_centered_mod_i32(
    const OzakiLimbs4 &L, float mf, float inv_mf, float b14, float b28, float b42, int mi)
{
    float acc = fmaf(L.l3, b42, fmaf(L.l2, b28, fmaf(L.l1, b14, L.l0)));
    float rem = fmaf(-rintf(acc * inv_mf), mf, acc);
    int r = __float2int_rn(rem);
    if (r >= 128) r -= mi;
    if (r < -128) r += mi;
    return r;
}

__device__ __forceinline__ int ozaki_prescale_mod_i32(int r, int inv_ms, int mi)
{
    int half_m = mi >> 1;
    int p = (r * inv_ms) % mi;
    if (p >= half_m) p -= mi;
    if (p < -half_m) p += mi;
    return p;
}

__device__ __forceinline__ void ozaki_pack4_3m_f32(
    const OzakiLimbs4 lr[4], const OzakiLimbs4 li[4],
    float mf, float inv_mf, float b14, float b28, float b42, int mi,
    unsigned int &out_r, unsigned int &out_i, unsigned int &out_s)
{
    unsigned int pr = 0U, pi = 0U, ps = 0U;
    int half_m = mi >> 1;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int rr = ozaki_centered_mod_i32(lr[j], mf, inv_mf, b14, b28, b42, mi);
        int ri = ozaki_centered_mod_i32(li[j], mf, inv_mf, b14, b28, b42, mi);
        int rs = rr + ri;
        if (rs >= half_m) rs -= mi;
        if (rs < -half_m) rs += mi;
        pr |= ((unsigned int)(unsigned char)(signed char)rr) << (8 * j);
        pi |= ((unsigned int)(unsigned char)(signed char)ri) << (8 * j);
        ps |= ((unsigned int)(unsigned char)(signed char)rs) << (8 * j);
    }
    out_r = pr;
    out_i = pi;
    out_s = ps;
}

__device__ __forceinline__ void ozaki_pack4_3m_prescaled_f32(
    const OzakiLimbs4 lr[4], const OzakiLimbs4 li[4],
    float mf, float inv_mf, float b14, float b28, float b42, int mi, int inv_ms,
    unsigned int &out_r, unsigned int &out_i, unsigned int &out_s)
{
    unsigned int pr = 0U, pi = 0U, ps = 0U;
    int half_m = mi >> 1;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int rr = ozaki_prescale_mod_i32(
            ozaki_centered_mod_i32(lr[j], mf, inv_mf, b14, b28, b42, mi), inv_ms, mi);
        int ri = ozaki_prescale_mod_i32(
            ozaki_centered_mod_i32(li[j], mf, inv_mf, b14, b28, b42, mi), inv_ms, mi);
        int rs = rr + ri;
        if (rs >= half_m) rs -= mi;
        if (rs < -half_m) rs += mi;
        pr |= ((unsigned int)(unsigned char)(signed char)rr) << (8 * j);
        pi |= ((unsigned int)(unsigned char)(signed char)ri) << (8 * j);
        ps |= ((unsigned int)(unsigned char)(signed char)rs) << (8 * j);
    }
    out_r = pr;
    out_i = pi;
    out_s = ps;
}

__device__ __forceinline__ void ozaki_pack4_3m_mod256(
    const OzakiLimbs4 lr[4], const OzakiLimbs4 li[4],
    unsigned int &out_r, unsigned int &out_i, unsigned int &out_s)
{
    unsigned int pr = 0U, pi = 0U, ps = 0U;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int rr = __float2int_rn(lr[j].l0);
        int ri = __float2int_rn(li[j].l0);
        int rs = rr + ri;
        pr |= ((unsigned int)(unsigned char)(signed char)rr) << (8 * j);
        pi |= ((unsigned int)(unsigned char)(signed char)ri) << (8 * j);
        ps |= ((unsigned int)(unsigned char)(signed char)rs) << (8 * j);
    }
    out_r = pr;
    out_i = pi;
    out_s = ps;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void ozaki_mma_m16n8k32_s8_acc(
    int &d0, int &d1, int &d2, int &d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    int c0, int c1, int c2, int c3)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}

__device__ __forceinline__ void ozaki_mma_m16n8k32_s8(
    int &d0, int &d1, int &d2, int &d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1)
{
    ozaki_mma_m16n8k32_s8_acc(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);
}
#endif

struct OzakiAcc96 {
    unsigned int s0;
    unsigned int s1;
    unsigned int s2;
};

__device__ __forceinline__ unsigned int ozaki_barrett_mod_pos(
    int c_val, int mi, unsigned int barrett_q)
{
    int q = __mulhi(c_val, (int)barrett_q);
    int r = c_val - q * mi;
    if (r < 0) r += mi;
    if (r >= mi) r -= mi;
    return (unsigned int)r;
}

__device__ __forceinline__ void ozaki_crt_accum96_barrett(
    OzakiAcc96 &acc, int c_val, int mi, unsigned int barrett_q,
    unsigned int v0, unsigned int v1, unsigned int v2)
{
    unsigned int u = ozaki_barrett_mod_pos(c_val, mi, barrett_q);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm(
        "mad.lo.cc.u32  %0, %3, %4, %0;\n\t"
        "madc.lo.cc.u32 %1, %3, %5, %1;\n\t"
        "madc.lo.u32    %2, %3, %6, %2;\n\t"
        "mad.hi.cc.u32  %1, %3, %4, %1;\n\t"
        "madc.hi.u32    %2, %3, %5, %2;\n\t"
        : "+r"(acc.s0), "+r"(acc.s1), "+r"(acc.s2)
        : "r"(u), "r"(v0), "r"(v1), "r"(v2));
#else
    unsigned long long p0 = (unsigned long long)u * v0 + acc.s0;
    unsigned long long p1 = (unsigned long long)u * v1 + acc.s1 + (p0 >> 32);
    unsigned long long p2 = (unsigned long long)u * v2 + acc.s2 + (p1 >> 32);
    acc.s0 = (unsigned int)p0;
    acc.s1 = (unsigned int)p1;
    acc.s2 = (unsigned int)p2;
#endif
}

struct OzakiAcc128 {
    unsigned int s0;
    unsigned int s1;
    unsigned int s2;
    unsigned int s3;
};

__device__ __forceinline__ void ozaki_crt_accum128_prescaled(
    OzakiAcc128 &acc, int c_val,
    float mf, float inv_mf, int mi,
    unsigned int w0, unsigned int w1, unsigned int w2, unsigned int w3)
{
    float xf = __int2float_rn(c_val);
    int ui = __float2int_rn(fmaf(-floorf(xf * inv_mf), mf, xf));
    if (ui < 0) ui += mi;
    if (ui >= mi) ui -= mi;
    unsigned int u = (unsigned int)ui;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm(
        "mad.lo.cc.u32  %0, %4, %5, %0;\n\t"
        "madc.lo.cc.u32 %1, %4, %6, %1;\n\t"
        "madc.lo.cc.u32 %2, %4, %7, %2;\n\t"
        "madc.lo.u32    %3, %4, %8, %3;\n\t"
        "mad.hi.cc.u32  %1, %4, %5, %1;\n\t"
        "madc.hi.cc.u32 %2, %4, %6, %2;\n\t"
        "madc.hi.u32    %3, %4, %7, %3;\n\t"
        : "+r"(acc.s0), "+r"(acc.s1), "+r"(acc.s2), "+r"(acc.s3)
        : "r"(u), "r"(w0), "r"(w1), "r"(w2), "r"(w3));
#else
    unsigned long long sum_lo = ((unsigned long long)acc.s1 << 32) | (unsigned long long)acc.s0;
    unsigned long long sum_hi = ((unsigned long long)acc.s3 << 32) | (unsigned long long)acc.s2;
    unsigned long long p0 = (unsigned long long)u * w0 + (sum_lo & 0xFFFFFFFFULL);
    unsigned long long p1 = (unsigned long long)u * w1 + (sum_lo >> 32) + (p0 >> 32);
    sum_lo = (p1 << 32) | (p0 & 0xFFFFFFFFULL);
    unsigned long long p2 = (unsigned long long)u * w2 + (p1 >> 32);
    sum_hi += (((unsigned long long)u * w3) << 32) + p2;
    acc.s0 = (unsigned int)sum_lo;
    acc.s1 = (unsigned int)(sum_lo >> 32);
    acc.s2 = (unsigned int)sum_hi;
    acc.s3 = (unsigned int)(sum_hi >> 32);
#endif
}

__device__ __forceinline__ double ozaki_crt128_to_double_scaled(
    unsigned long long hi, unsigned long long lo, int total_scale_exp,
    double m_mant, int m_exp)
{
    bool neg = (hi >> 63) != 0ULL;
    if (neg) {
        lo = ~lo + 1ULL;
        hi = ~hi + (lo == 0ULL ? 1ULL : 0ULL);
    }
    if (hi == 0ULL && lo == 0ULL) return 0.0;

    unsigned long long top;
    int shift;
    if (hi != 0ULL) {
        int lz = __clzll((long long)hi);
        top = (lz == 0) ? hi : ((hi << lz) | (lo >> (64 - lz)));
        shift = 64 - lz;
    } else {
        int lz = __clzll((long long)lo);
        top = lo << lz;
        shift = -lz;
    }
    double val = __ull2double_rn(top) * m_mant;
    int exp_adj = m_exp + shift - 128 + total_scale_exp;
    return ldexp(neg ? -val : val, exp_adj);
}

__device__ __forceinline__ double ozaki_crt128_to_double(
    unsigned long long hi, unsigned long long lo, int total_scale_exp)
{
    return ozaki_crt128_to_double_scaled(hi, lo, total_scale_exp, OZAKI_M_MANT, OZAKI_M_EXP);
}

__device__ __forceinline__ double ozaki_acc128_to_double(
    const OzakiAcc128 &acc, int total_scale_exp)
{
    unsigned long long hi = ((unsigned long long)acc.s3 << 32) | (unsigned long long)acc.s2;
    unsigned long long lo = ((unsigned long long)acc.s1 << 32) | (unsigned long long)acc.s0;
    return ozaki_crt128_to_double(hi, lo, total_scale_exp);
}

__device__ __forceinline__ double ozaki_acc96_to_double(
    const OzakiAcc96 &acc, int total_scale_exp)
{
    unsigned long long hi = ((unsigned long long)acc.s2 << 32) | (unsigned long long)acc.s1;
    unsigned long long lo = (unsigned long long)acc.s0 << 32;
    return ozaki_crt128_to_double(hi, lo, total_scale_exp);
}

extern "C" __global__ void ozaki_pack_5q_3m(
    const double2 * __restrict__ U,
    unsigned int * __restrict__ g_A_3m,
    int * __restrict__ g_exp_S)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ int s_exp[32];
    if (threadIdx.x < 32) {
        int r = (int)threadIdx.x;
        int er = 0;
        for (int c = 0; c < 32; ++c) {
            double2 u = U[r * 32 + c];
            int ex = ozaki_extract_exp_biased(u.x);
            int ey = ozaki_extract_exp_biased(u.y);
            int em = ex > ey ? ex : ey;
            if (em > er) er = em;
        }
        s_exp[r] = er;
        g_exp_S[r] = er;
    }
    __syncthreads();

    int total = OZAKI_NUM_MOD * 2 * 32;
    for (int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
         idx < total;
         idx += (int)(gridDim.x * blockDim.x))
    {
        int lane = idx & 31;
        int tmp = idx >> 5;
        int rh = tmp & 1;
        int s = tmp >> 1;

        int g = lane >> 2;
        int t = lane & 3;
        int r0 = rh * 16 + g;
        int r1 = r0 + 8;
        int k0 = 4 * t;
        int k1 = 16 + 4 * t;

        int mi = (int)OZAKI_MOD[s];
        int inv_ms = OZAKI_INV_MS_I[s];
        float mf = OZAKI_MOD_F[s];
        float inv_mf = OZAKI_INV_M_F[s];
        float b14 = OZAKI_B14_F[s];
        float b28 = OZAKI_B28_F[s];
        float b42 = OZAKI_B42_F[s];

        unsigned int ar[4], ai[4], as_[4];
        const int rows[4] = { r0, r1, r0, r1 };
        const int cols[4] = { k0, k0, k1, k1 };
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            int row = rows[q];
            int col_start = cols[q];
            int er = s_exp[row];
            OzakiLimbs4 lr[4], li[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                double2 u = U[row * 32 + col_start + j];
                lr[j] = ozaki_split_limbs4(ozaki_double_to_block_i64(u.x, er));
                li[j] = ozaki_split_limbs4(ozaki_double_to_block_i64(u.y, er));
            }
            ozaki_pack4_3m_prescaled_f32(
                lr, li, mf, inv_mf, b14, b28, b42, mi, inv_ms, ar[q], ai[q], as_[q]);
        }

        int base = (s * 2 + rh) * (3 * 4 * 32);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            g_A_3m[base + (0 * 4 + q) * 32 + lane] = ar[q];
            g_A_3m[base + (1 * 4 + q) * 32 + lane] = ai[q];
            g_A_3m[base + (2 * 4 + q) * 32 + lane] = as_[q];
        }
    }
#else
    (void)U;
    (void)g_A_3m;
    (void)g_exp_S;
#endif
}

extern "C" __global__ void ozaki_apply_5q_3m(
    double2 * __restrict__ state,
    unsigned long long groups,
    int q0, int q1, int q2, int q3, int q4,
    const unsigned int * __restrict__ g_A_3m,
    const int * __restrict__ g_exp_S,
    const double2 * __restrict__ U_fallback)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ double2 s_fb_v[4][32];

    int warp_in_cta = (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31);
    int g = lane >> 2;
    int t = lane & 3;
    int col0 = 2 * t;
    int col1 = 2 * t + 1;

    unsigned long long total_warps = (groups + 7ULL) >> 3;
    unsigned long long grid_warps = ((unsigned long long)gridDim.x * blockDim.x) >> 5;
    unsigned long long start_warp = ((unsigned long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;

    int er0 = g_exp_S[g];
    int er1 = g_exp_S[g + 8];
    int er2 = g_exp_S[g + 16];
    int er3 = g_exp_S[g + 24];

    for (unsigned long long warp_id = start_warp; warp_id < total_warps; warp_id += grid_warps) {
        unsigned long long warp_base = warp_id * 8ULL;
        unsigned long long m_in = warp_base + (unsigned long long)g;

        double2 v0[4], v1[4];
        int e_col = 0;
        int e_min = 4096;
        if (m_in < groups) {
            unsigned long long base_in = ozaki_5q_base(m_in, q0, q1, q2, q3, q4);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                v0[j] = state[base_in | ozaki_5q_offset(4 * t + j, q0, q1, q2, q3, q4)];
                v1[j] = state[base_in | ozaki_5q_offset(16 + 4 * t + j, q0, q1, q2, q3, q4)];
                int ex0 = ozaki_extract_exp_biased(v0[j].x);
                int ey0 = ozaki_extract_exp_biased(v0[j].y);
                int ex1 = ozaki_extract_exp_biased(v1[j].x);
                int ey1 = ozaki_extract_exp_biased(v1[j].y);
                int m0 = ex0 > ey0 ? ex0 : ey0;
                int m1 = ex1 > ey1 ? ex1 : ey1;
                int mm = m0 > m1 ? m0 : m1;
                if (mm > e_col) e_col = mm;
                if (ex0 > 0 && ex0 < e_min) e_min = ex0;
                if (ey0 > 0 && ey0 < e_min) e_min = ey0;
                if (ex1 > 0 && ex1 < e_min) e_min = ex1;
                if (ey1 > 0 && ey1 < e_min) e_min = ey1;
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                v0[j] = make_double2(0.0, 0.0);
                v1[j] = make_double2(0.0, 0.0);
            }
        }
        int sh = __shfl_xor_sync(0xFFFFFFFFU, e_col, 1);
        if (sh > e_col) e_col = sh;
        sh = __shfl_xor_sync(0xFFFFFFFFU, e_col, 2);
        if (sh > e_col) e_col = sh;
        if (__all_sync(0xFFFFFFFFU, e_col == 0)) continue;

        int sm = __shfl_xor_sync(0xFFFFFFFFU, e_min, 1);
        if (sm < e_min) e_min = sm;
        sm = __shfl_xor_sync(0xFFFFFFFFU, e_min, 2);
        if (sm < e_min) e_min = sm;

        bool col_wide = (m_in < groups)
            && (e_col == 2047 || (e_col > 0 && e_min < 4096 && (e_col - e_min) > 24));
        unsigned int wide_mask = __ballot_sync(0xFFFFFFFFU, col_wide);

        if (wide_mask != 0U) {
            for (int c = 0; c < 8; ++c) {
                if ((wide_mask & (1U << (4 * c))) == 0U) continue;
                unsigned long long mc = warp_base + (unsigned long long)c;
                unsigned long long base_c = ozaki_5q_base(mc, q0, q1, q2, q3, q4);
                unsigned long long my_idx = base_c | ozaki_5q_offset(lane, q0, q1, q2, q3, q4);
                s_fb_v[warp_in_cta][lane] = state[my_idx];
                __syncwarp();
                double re = 0.0, im = 0.0;
                const double2 *row_u = &U_fallback[lane * 32];
                #pragma unroll 8
                for (int col = 0; col < 32; ++col) {
                    double2 u = row_u[col];
                    double2 v = s_fb_v[warp_in_cta][col];
                    re = fma(u.x, v.x, fma(-u.y, v.y, re));
                    im = fma(u.x, v.y, fma(u.y, v.x, im));
                }
                state[my_idx] = make_double2(re, im);
                __syncwarp();
            }
            if (wide_mask == 0xFFFFFFFFU) continue;
        }

        OzakiLimbs4 lr0[4], li0[4], lr1[4], li1[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            lr0[j] = ozaki_split_limbs4(ozaki_double_to_block_i64(v0[j].x, e_col));
            li0[j] = ozaki_split_limbs4(ozaki_double_to_block_i64(v0[j].y, e_col));
            lr1[j] = ozaki_split_limbs4(ozaki_double_to_block_i64(v1[j].x, e_col));
            li1[j] = ozaki_split_limbs4(ozaki_double_to_block_i64(v1[j].y, e_col));
        }

        OzakiAcc96 sr0[4], si0[4], sr1[4], si1[4];
        {
            unsigned int b0r, b0i, b0s, b1r, b1i, b1s;
            ozaki_pack4_3m_mod256(lr0, li0, b0r, b0i, b0s);
            ozaki_pack4_3m_mod256(lr1, li1, b1r, b1i, b1s);

            int p1_0, p1_1, p1_2, p1_3;
            int p2_0, p2_1, p2_2, p2_3;
            int p3_0, p3_1, p3_2, p3_3;

            int base0 = 0;
            ozaki_mma_m16n8k32_s8(
                p1_0, p1_1, p1_2, p1_3,
                __ldg(&g_A_3m[base0 + 0 * 32 + lane]), __ldg(&g_A_3m[base0 + 1 * 32 + lane]),
                __ldg(&g_A_3m[base0 + 2 * 32 + lane]), __ldg(&g_A_3m[base0 + 3 * 32 + lane]),
                b0r, b1r);
            ozaki_mma_m16n8k32_s8(
                p2_0, p2_1, p2_2, p2_3,
                __ldg(&g_A_3m[base0 + 4 * 32 + lane]), __ldg(&g_A_3m[base0 + 5 * 32 + lane]),
                __ldg(&g_A_3m[base0 + 6 * 32 + lane]), __ldg(&g_A_3m[base0 + 7 * 32 + lane]),
                b0i, b1i);
            ozaki_mma_m16n8k32_s8(
                p3_0, p3_1, p3_2, p3_3,
                __ldg(&g_A_3m[base0 + 8 * 32 + lane]), __ldg(&g_A_3m[base0 + 9 * 32 + lane]),
                __ldg(&g_A_3m[base0 + 10 * 32 + lane]), __ldg(&g_A_3m[base0 + 11 * 32 + lane]),
                b0s, b1s);
            sr0[0] = {0U, 0U, ((unsigned int)(p1_0 - p2_0) & 255U) << 24};
            sr0[1] = {0U, 0U, ((unsigned int)(p1_1 - p2_1) & 255U) << 24};
            sr0[2] = {0U, 0U, ((unsigned int)(p1_2 - p2_2) & 255U) << 24};
            sr0[3] = {0U, 0U, ((unsigned int)(p1_3 - p2_3) & 255U) << 24};
            si0[0] = {0U, 0U, ((unsigned int)(p3_0 - p1_0 - p2_0) & 255U) << 24};
            si0[1] = {0U, 0U, ((unsigned int)(p3_1 - p1_1 - p2_1) & 255U) << 24};
            si0[2] = {0U, 0U, ((unsigned int)(p3_2 - p1_2 - p2_2) & 255U) << 24};
            si0[3] = {0U, 0U, ((unsigned int)(p3_3 - p1_3 - p2_3) & 255U) << 24};

            int base1 = 3 * 4 * 32;
            ozaki_mma_m16n8k32_s8(
                p1_0, p1_1, p1_2, p1_3,
                __ldg(&g_A_3m[base1 + 0 * 32 + lane]), __ldg(&g_A_3m[base1 + 1 * 32 + lane]),
                __ldg(&g_A_3m[base1 + 2 * 32 + lane]), __ldg(&g_A_3m[base1 + 3 * 32 + lane]),
                b0r, b1r);
            ozaki_mma_m16n8k32_s8(
                p2_0, p2_1, p2_2, p2_3,
                __ldg(&g_A_3m[base1 + 4 * 32 + lane]), __ldg(&g_A_3m[base1 + 5 * 32 + lane]),
                __ldg(&g_A_3m[base1 + 6 * 32 + lane]), __ldg(&g_A_3m[base1 + 7 * 32 + lane]),
                b0i, b1i);
            ozaki_mma_m16n8k32_s8(
                p3_0, p3_1, p3_2, p3_3,
                __ldg(&g_A_3m[base1 + 8 * 32 + lane]), __ldg(&g_A_3m[base1 + 9 * 32 + lane]),
                __ldg(&g_A_3m[base1 + 10 * 32 + lane]), __ldg(&g_A_3m[base1 + 11 * 32 + lane]),
                b0s, b1s);
            sr1[0] = {0U, 0U, ((unsigned int)(p1_0 - p2_0) & 255U) << 24};
            sr1[1] = {0U, 0U, ((unsigned int)(p1_1 - p2_1) & 255U) << 24};
            sr1[2] = {0U, 0U, ((unsigned int)(p1_2 - p2_2) & 255U) << 24};
            sr1[3] = {0U, 0U, ((unsigned int)(p1_3 - p2_3) & 255U) << 24};
            si1[0] = {0U, 0U, ((unsigned int)(p3_0 - p1_0 - p2_0) & 255U) << 24};
            si1[1] = {0U, 0U, ((unsigned int)(p3_1 - p1_1 - p2_1) & 255U) << 24};
            si1[2] = {0U, 0U, ((unsigned int)(p3_2 - p1_2 - p2_2) & 255U) << 24};
            si1[3] = {0U, 0U, ((unsigned int)(p3_3 - p1_3 - p2_3) & 255U) << 24};
        }

        #pragma unroll 1
        for (int s = 1; s < OZAKI_NUM_MOD; ++s) {
            int mi = (int)OZAKI_MOD[s];
            unsigned int bq = OZAKI_BARRETT[s];
            float mf = OZAKI_MOD_F[s];
            float inv_mf = OZAKI_INV_M_F[s];
            float b14 = OZAKI_B14_F[s];
            float b28 = OZAKI_B28_F[s];
            float b42 = OZAKI_B42_F[s];
            unsigned int v0w = OZAKI_V0[s];
            unsigned int v1w = OZAKI_V1[s];
            unsigned int v2w = OZAKI_V2[s];

            unsigned int b0r, b0i, b0s, b1r, b1i, b1s;
            ozaki_pack4_3m_f32(lr0, li0, mf, inv_mf, b14, b28, b42, mi, b0r, b0i, b0s);
            ozaki_pack4_3m_f32(lr1, li1, mf, inv_mf, b14, b28, b42, mi, b1r, b1i, b1s);

            int p1_0, p1_1, p1_2, p1_3;
            int p2_0, p2_1, p2_2, p2_3;
            int p3_0, p3_1, p3_2, p3_3;

            int base0 = (s * 2 + 0) * (3 * 4 * 32);
            ozaki_mma_m16n8k32_s8(
                p1_0, p1_1, p1_2, p1_3,
                __ldg(&g_A_3m[base0 + 0 * 32 + lane]), __ldg(&g_A_3m[base0 + 1 * 32 + lane]),
                __ldg(&g_A_3m[base0 + 2 * 32 + lane]), __ldg(&g_A_3m[base0 + 3 * 32 + lane]),
                b0r, b1r);
            ozaki_mma_m16n8k32_s8(
                p2_0, p2_1, p2_2, p2_3,
                __ldg(&g_A_3m[base0 + 4 * 32 + lane]), __ldg(&g_A_3m[base0 + 5 * 32 + lane]),
                __ldg(&g_A_3m[base0 + 6 * 32 + lane]), __ldg(&g_A_3m[base0 + 7 * 32 + lane]),
                b0i, b1i);
            ozaki_mma_m16n8k32_s8(
                p3_0, p3_1, p3_2, p3_3,
                __ldg(&g_A_3m[base0 + 8 * 32 + lane]), __ldg(&g_A_3m[base0 + 9 * 32 + lane]),
                __ldg(&g_A_3m[base0 + 10 * 32 + lane]), __ldg(&g_A_3m[base0 + 11 * 32 + lane]),
                b0s, b1s);
            ozaki_crt_accum96_barrett(sr0[0], p1_0 - p2_0, mi, bq, v0w, v1w, v2w);
            ozaki_crt_accum96_barrett(sr0[1], p1_1 - p2_1, mi, bq, v0w, v1w, v2w);
            ozaki_crt_accum96_barrett(sr0[2], p1_2 - p2_2, mi, bq, v0w, v1w, v2w);
            ozaki_crt_accum96_barrett(sr0[3], p1_3 - p2_3, mi, bq, v0w, v1w, v2w);
            ozaki_crt_accum96_barrett(si0[0], p3_0 - p1_0 - p2_0, mi, bq, v0w, v1w, v2w);
            ozaki_crt_accum96_barrett(si0[1], p3_1 - p1_1 - p2_1, mi, bq, v0w, v1w, v2w);
            ozaki_crt_accum96_barrett(si0[2], p3_2 - p1_2 - p2_2, mi, bq, v0w, v1w, v2w);
            ozaki_crt_accum96_barrett(si0[3], p3_3 - p1_3 - p2_3, mi, bq, v0w, v1w, v2w);

            int base1 = (s * 2 + 1) * (3 * 4 * 32);
            ozaki_mma_m16n8k32_s8(
                p1_0, p1_1, p1_2, p1_3,
                __ldg(&g_A_3m[base1 + 0 * 32 + lane]), __ldg(&g_A_3m[base1 + 1 * 32 + lane]),
                __ldg(&g_A_3m[base1 + 2 * 32 + lane]), __ldg(&g_A_3m[base1 + 3 * 32 + lane]),
                b0r, b1r);
            ozaki_mma_m16n8k32_s8(
                p2_0, p2_1, p2_2, p2_3,
                __ldg(&g_A_3m[base1 + 4 * 32 + lane]), __ldg(&g_A_3m[base1 + 5 * 32 + lane]),
                __ldg(&g_A_3m[base1 + 6 * 32 + lane]), __ldg(&g_A_3m[base1 + 7 * 32 + lane]),
                b0i, b1i);
            ozaki_mma_m16n8k32_s8(
                p3_0, p3_1, p3_2, p3_3,
                __ldg(&g_A_3m[base1 + 8 * 32 + lane]), __ldg(&g_A_3m[base1 + 9 * 32 + lane]),
                __ldg(&g_A_3m[base1 + 10 * 32 + lane]), __ldg(&g_A_3m[base1 + 11 * 32 + lane]),
                b0s, b1s);
            ozaki_crt_accum96_barrett(sr1[0], p1_0 - p2_0, mi, bq, v0w, v1w, v2w);
            ozaki_crt_accum96_barrett(sr1[1], p1_1 - p2_1, mi, bq, v0w, v1w, v2w);
            ozaki_crt_accum96_barrett(sr1[2], p1_2 - p2_2, mi, bq, v0w, v1w, v2w);
            ozaki_crt_accum96_barrett(sr1[3], p1_3 - p2_3, mi, bq, v0w, v1w, v2w);
            ozaki_crt_accum96_barrett(si1[0], p3_0 - p1_0 - p2_0, mi, bq, v0w, v1w, v2w);
            ozaki_crt_accum96_barrett(si1[1], p3_1 - p1_1 - p2_1, mi, bq, v0w, v1w, v2w);
            ozaki_crt_accum96_barrett(si1[2], p3_2 - p1_2 - p2_2, mi, bq, v0w, v1w, v2w);
            ozaki_crt_accum96_barrett(si1[3], p3_3 - p1_3 - p2_3, mi, bq, v0w, v1w, v2w);
        }

        int e_c0 = __shfl_sync(0xFFFFFFFFU, e_col, col0 * 4);
        int e_c1 = __shfl_sync(0xFFFFFFFFU, e_col, col1 * 4);
        bool skip0 = (warp_base + (unsigned long long)col0 >= groups)
            || ((wide_mask & (1U << (4 * col0))) != 0U);
        bool skip1 = (warp_base + (unsigned long long)col1 >= groups)
            || ((wide_mask & (1U << (4 * col1))) != 0U);
        __syncwarp();

        if (!skip0) {
            unsigned long long base0 = ozaki_5q_base(warp_base + (unsigned long long)col0, q0, q1, q2, q3, q4);
            int sc0 = (er0 - 1075) + (e_c0 - 1075);
            int sc1 = (er1 - 1075) + (e_c0 - 1075);
            int sc2 = (er2 - 1075) + (e_c0 - 1075);
            int sc3 = (er3 - 1075) + (e_c0 - 1075);
            state[base0 | ozaki_5q_offset(g, q0, q1, q2, q3, q4)] = make_double2(
                e_c0 == 0 ? 0.0 : ozaki_acc96_to_double(sr0[0], sc0),
                e_c0 == 0 ? 0.0 : ozaki_acc96_to_double(si0[0], sc0));
            state[base0 | ozaki_5q_offset(g + 8, q0, q1, q2, q3, q4)] = make_double2(
                e_c0 == 0 ? 0.0 : ozaki_acc96_to_double(sr0[2], sc1),
                e_c0 == 0 ? 0.0 : ozaki_acc96_to_double(si0[2], sc1));
            state[base0 | ozaki_5q_offset(g + 16, q0, q1, q2, q3, q4)] = make_double2(
                e_c0 == 0 ? 0.0 : ozaki_acc96_to_double(sr1[0], sc2),
                e_c0 == 0 ? 0.0 : ozaki_acc96_to_double(si1[0], sc2));
            state[base0 | ozaki_5q_offset(g + 24, q0, q1, q2, q3, q4)] = make_double2(
                e_c0 == 0 ? 0.0 : ozaki_acc96_to_double(sr1[2], sc3),
                e_c0 == 0 ? 0.0 : ozaki_acc96_to_double(si1[2], sc3));
        }
        if (!skip1) {
            unsigned long long base1 = ozaki_5q_base(warp_base + (unsigned long long)col1, q0, q1, q2, q3, q4);
            int sc0 = (er0 - 1075) + (e_c1 - 1075);
            int sc1 = (er1 - 1075) + (e_c1 - 1075);
            int sc2 = (er2 - 1075) + (e_c1 - 1075);
            int sc3 = (er3 - 1075) + (e_c1 - 1075);
            state[base1 | ozaki_5q_offset(g, q0, q1, q2, q3, q4)] = make_double2(
                e_c1 == 0 ? 0.0 : ozaki_acc96_to_double(sr0[1], sc0),
                e_c1 == 0 ? 0.0 : ozaki_acc96_to_double(si0[1], sc0));
            state[base1 | ozaki_5q_offset(g + 8, q0, q1, q2, q3, q4)] = make_double2(
                e_c1 == 0 ? 0.0 : ozaki_acc96_to_double(sr0[3], sc1),
                e_c1 == 0 ? 0.0 : ozaki_acc96_to_double(si0[3], sc1));
            state[base1 | ozaki_5q_offset(g + 16, q0, q1, q2, q3, q4)] = make_double2(
                e_c1 == 0 ? 0.0 : ozaki_acc96_to_double(sr1[1], sc2),
                e_c1 == 0 ? 0.0 : ozaki_acc96_to_double(si1[1], sc2));
            state[base1 | ozaki_5q_offset(g + 24, q0, q1, q2, q3, q4)] = make_double2(
                e_c1 == 0 ? 0.0 : ozaki_acc96_to_double(sr1[3], sc3),
                e_c1 == 0 ? 0.0 : ozaki_acc96_to_double(si1[3], sc3));
        }
    }
#else
    (void)state;
    (void)groups;
    (void)q0;
    (void)q1;
    (void)q2;
    (void)q3;
    (void)q4;
    (void)g_A_3m;
    (void)g_exp_S;
    (void)U_fallback;
#endif
}

extern "C" __global__ void ozaki_pack_6q_3m(
    const double2 * __restrict__ U,
    unsigned int * __restrict__ g_A_3m,
    int * __restrict__ g_exp_S)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ int s_exp[64];
    if (threadIdx.x < 64) {
        int r = (int)threadIdx.x;
        int er = 0;
        for (int c = 0; c < 64; ++c) {
            double2 u = U[r * 64 + c];
            int ex = ozaki_extract_exp_biased(u.x);
            int ey = ozaki_extract_exp_biased(u.y);
            int em = ex > ey ? ex : ey;
            if (em > er) er = em;
        }
        s_exp[r] = er;
        g_exp_S[r] = er;
    }
    __syncthreads();

    int total = OZAKI_NUM_MOD * 4 * 2 * 32;
    for (int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
         idx < total;
         idx += (int)(gridDim.x * blockDim.x))
    {
        int lane = idx & 31;
        int tmp = idx >> 5;
        int kc = tmp & 1;
        tmp >>= 1;
        int rh = tmp & 3;
        int s = tmp >> 2;

        int g = lane >> 2;
        int t = lane & 3;
        int r0 = rh * 16 + g;
        int r1 = r0 + 8;
        int k0 = kc * 32 + 4 * t;
        int k1 = kc * 32 + 16 + 4 * t;

        int mi = (int)OZAKI_MOD[s];
        int inv_ms = OZAKI_INV_MS_I[s];
        float mf = OZAKI_MOD_F[s];
        float inv_mf = OZAKI_INV_M_F[s];
        float b14 = OZAKI_B14_F[s];
        float b28 = OZAKI_B28_F[s];
        float b42 = OZAKI_B42_F[s];

        unsigned int ar[4], ai[4], as_[4];
        const int rows[4] = { r0, r1, r0, r1 };
        const int cols[4] = { k0, k0, k1, k1 };
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            int row = rows[q];
            int col_start = cols[q];
            int er = s_exp[row];
            OzakiLimbs4 lr[4], li[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                double2 u = U[row * 64 + col_start + j];
                lr[j] = ozaki_split_limbs4(ozaki_double_to_block_i64(u.x, er));
                li[j] = ozaki_split_limbs4(ozaki_double_to_block_i64(u.y, er));
            }
            ozaki_pack4_3m_prescaled_f32(
                lr, li, mf, inv_mf, b14, b28, b42, mi, inv_ms, ar[q], ai[q], as_[q]);
        }

        int base = ((s * 4 + rh) * 2 + kc) * (3 * 4 * 32);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            g_A_3m[base + (0 * 4 + q) * 32 + lane] = ar[q];
            g_A_3m[base + (1 * 4 + q) * 32 + lane] = ai[q];
            g_A_3m[base + (2 * 4 + q) * 32 + lane] = as_[q];
        }
    }
#else
    (void)U;
    (void)g_A_3m;
    (void)g_exp_S;
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void ozaki_6q_half_3m(
    const unsigned int * __restrict__ g_A_3m,
    int s, int rh, int lane, int mi, unsigned int bq,
    unsigned int v0w, unsigned int v1w, unsigned int v2w,
    unsigned int k0_b0r, unsigned int k0_b1r, unsigned int k0_b0i, unsigned int k0_b1i,
    unsigned int k0_b0s, unsigned int k0_b1s,
    unsigned int k1_b0r, unsigned int k1_b1r, unsigned int k1_b0i, unsigned int k1_b1i,
    unsigned int k1_b0s, unsigned int k1_b1s,
    OzakiAcc96 sr[4], OzakiAcc96 si[4])
{
    int bk0 = ((s * 4 + rh) * 2 + 0) * (3 * 4 * 32);
    int bk1 = ((s * 4 + rh) * 2 + 1) * (3 * 4 * 32);
    int p1_0, p1_1, p1_2, p1_3;
    int p2_0, p2_1, p2_2, p2_3;
    int p3_0, p3_1, p3_2, p3_3;

    ozaki_mma_m16n8k32_s8_acc(
        p1_0, p1_1, p1_2, p1_3,
        __ldg(&g_A_3m[bk0 + 0 * 32 + lane]), __ldg(&g_A_3m[bk0 + 1 * 32 + lane]),
        __ldg(&g_A_3m[bk0 + 2 * 32 + lane]), __ldg(&g_A_3m[bk0 + 3 * 32 + lane]),
        k0_b0r, k0_b1r, 0, 0, 0, 0);
    ozaki_mma_m16n8k32_s8_acc(
        p1_0, p1_1, p1_2, p1_3,
        __ldg(&g_A_3m[bk1 + 0 * 32 + lane]), __ldg(&g_A_3m[bk1 + 1 * 32 + lane]),
        __ldg(&g_A_3m[bk1 + 2 * 32 + lane]), __ldg(&g_A_3m[bk1 + 3 * 32 + lane]),
        k1_b0r, k1_b1r, p1_0, p1_1, p1_2, p1_3);

    ozaki_mma_m16n8k32_s8_acc(
        p2_0, p2_1, p2_2, p2_3,
        __ldg(&g_A_3m[bk0 + 4 * 32 + lane]), __ldg(&g_A_3m[bk0 + 5 * 32 + lane]),
        __ldg(&g_A_3m[bk0 + 6 * 32 + lane]), __ldg(&g_A_3m[bk0 + 7 * 32 + lane]),
        k0_b0i, k0_b1i, 0, 0, 0, 0);
    ozaki_mma_m16n8k32_s8_acc(
        p2_0, p2_1, p2_2, p2_3,
        __ldg(&g_A_3m[bk1 + 4 * 32 + lane]), __ldg(&g_A_3m[bk1 + 5 * 32 + lane]),
        __ldg(&g_A_3m[bk1 + 6 * 32 + lane]), __ldg(&g_A_3m[bk1 + 7 * 32 + lane]),
        k1_b0i, k1_b1i, p2_0, p2_1, p2_2, p2_3);

    ozaki_mma_m16n8k32_s8_acc(
        p3_0, p3_1, p3_2, p3_3,
        __ldg(&g_A_3m[bk0 + 8 * 32 + lane]), __ldg(&g_A_3m[bk0 + 9 * 32 + lane]),
        __ldg(&g_A_3m[bk0 + 10 * 32 + lane]), __ldg(&g_A_3m[bk0 + 11 * 32 + lane]),
        k0_b0s, k0_b1s, 0, 0, 0, 0);
    ozaki_mma_m16n8k32_s8_acc(
        p3_0, p3_1, p3_2, p3_3,
        __ldg(&g_A_3m[bk1 + 8 * 32 + lane]), __ldg(&g_A_3m[bk1 + 9 * 32 + lane]),
        __ldg(&g_A_3m[bk1 + 10 * 32 + lane]), __ldg(&g_A_3m[bk1 + 11 * 32 + lane]),
        k1_b0s, k1_b1s, p3_0, p3_1, p3_2, p3_3);

    if (s == 0) {
        sr[0] = {0U, 0U, ((unsigned int)(p1_0 - p2_0) & 255U) << 24};
        sr[1] = {0U, 0U, ((unsigned int)(p1_1 - p2_1) & 255U) << 24};
        sr[2] = {0U, 0U, ((unsigned int)(p1_2 - p2_2) & 255U) << 24};
        sr[3] = {0U, 0U, ((unsigned int)(p1_3 - p2_3) & 255U) << 24};
        si[0] = {0U, 0U, ((unsigned int)(p3_0 - p1_0 - p2_0) & 255U) << 24};
        si[1] = {0U, 0U, ((unsigned int)(p3_1 - p1_1 - p2_1) & 255U) << 24};
        si[2] = {0U, 0U, ((unsigned int)(p3_2 - p1_2 - p2_2) & 255U) << 24};
        si[3] = {0U, 0U, ((unsigned int)(p3_3 - p1_3 - p2_3) & 255U) << 24};
    } else {
        ozaki_crt_accum96_barrett(sr[0], p1_0 - p2_0, mi, bq, v0w, v1w, v2w);
        ozaki_crt_accum96_barrett(sr[1], p1_1 - p2_1, mi, bq, v0w, v1w, v2w);
        ozaki_crt_accum96_barrett(sr[2], p1_2 - p2_2, mi, bq, v0w, v1w, v2w);
        ozaki_crt_accum96_barrett(sr[3], p1_3 - p2_3, mi, bq, v0w, v1w, v2w);
        ozaki_crt_accum96_barrett(si[0], p3_0 - p1_0 - p2_0, mi, bq, v0w, v1w, v2w);
        ozaki_crt_accum96_barrett(si[1], p3_1 - p1_1 - p2_1, mi, bq, v0w, v1w, v2w);
        ozaki_crt_accum96_barrett(si[2], p3_2 - p1_2 - p2_2, mi, bq, v0w, v1w, v2w);
        ozaki_crt_accum96_barrett(si[3], p3_3 - p1_3 - p2_3, mi, bq, v0w, v1w, v2w);
    }
}
#endif

extern "C" __launch_bounds__(128, 3) __global__ void ozaki_apply_6q_3m(
    double2 * __restrict__ state,
    unsigned long long groups,
    int q0, int q1, int q2, int q3, int q4, int q5,
    const unsigned int * __restrict__ g_A_3m,
    const int * __restrict__ g_exp_S,
    const double2 * __restrict__ U_fallback)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ unsigned int s_B[2][2][2][6][32];
    __shared__ int s_ecol[2][2][8];
    __shared__ int s_emin[2][2][8];
    __shared__ double2 s_fb_v[2][64];

    int warp_in_cta = (int)(threadIdx.x >> 5);
    int pair_id = warp_in_cta >> 1;
    int sub_w = warp_in_cta & 1;
    int lane = (int)(threadIdx.x & 31);
    int g = lane >> 2;
    int t = lane & 3;
    int col0 = 2 * t;
    int col1 = 2 * t + 1;

    unsigned long long total_pairs = (groups + 7ULL) >> 3;
    unsigned long long total_cta_steps = (total_pairs + 1ULL) >> 1;
    int row_base = sub_w * 32;
    int er0 = g_exp_S[row_base + g];
    int er1 = g_exp_S[row_base + g + 8];
    int er2 = g_exp_S[row_base + g + 16];
    int er3 = g_exp_S[row_base + g + 24];

    for (unsigned long long cta_step = (unsigned long long)blockIdx.x;
         cta_step < total_cta_steps;
         cta_step += (unsigned long long)gridDim.x)
    {
        unsigned long long pid = cta_step * 2ULL + (unsigned long long)pair_id;
        unsigned long long warp_base = pid * 8ULL;
        unsigned long long m_in = warp_base + (unsigned long long)g;

        double2 v0[4], v1[4];
        int e_col = 0;
        int e_min = 4096;
        int k_off = sub_w * 32;
        if (m_in < groups) {
            unsigned long long base_in = ozaki_6q_base(m_in, q0, q1, q2, q3, q4, q5);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                v0[j] = state[base_in | ozaki_6q_offset(k_off + 4 * t + j, q0, q1, q2, q3, q4, q5)];
                v1[j] = state[base_in | ozaki_6q_offset(k_off + 16 + 4 * t + j, q0, q1, q2, q3, q4, q5)];
                int ex0 = ozaki_extract_exp_biased(v0[j].x);
                int ey0 = ozaki_extract_exp_biased(v0[j].y);
                int ex1 = ozaki_extract_exp_biased(v1[j].x);
                int ey1 = ozaki_extract_exp_biased(v1[j].y);
                int m0 = ex0 > ey0 ? ex0 : ey0;
                int m1 = ex1 > ey1 ? ex1 : ey1;
                int mm = m0 > m1 ? m0 : m1;
                if (mm > e_col) e_col = mm;
                if (ex0 > 0 && ex0 < e_min) e_min = ex0;
                if (ey0 > 0 && ey0 < e_min) e_min = ey0;
                if (ex1 > 0 && ex1 < e_min) e_min = ex1;
                if (ey1 > 0 && ey1 < e_min) e_min = ey1;
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                v0[j] = make_double2(0.0, 0.0);
                v1[j] = make_double2(0.0, 0.0);
            }
        }
        int sh = __shfl_xor_sync(0xFFFFFFFFU, e_col, 1);
        if (sh > e_col) e_col = sh;
        sh = __shfl_xor_sync(0xFFFFFFFFU, e_col, 2);
        if (sh > e_col) e_col = sh;
        int sm = __shfl_xor_sync(0xFFFFFFFFU, e_min, 1);
        if (sm < e_min) e_min = sm;
        sm = __shfl_xor_sync(0xFFFFFFFFU, e_min, 2);
        if (sm < e_min) e_min = sm;

        if (t == 0) {
            s_ecol[pair_id][sub_w][g] = e_col;
            s_emin[pair_id][sub_w][g] = e_min;
        }
        __syncthreads();

        int ec0 = s_ecol[pair_id][0][g];
        int ec1 = s_ecol[pair_id][1][g];
        e_col = ec0 > ec1 ? ec0 : ec1;
        int em0 = s_emin[pair_id][0][g];
        int em1 = s_emin[pair_id][1][g];
        e_min = em0 < em1 ? em0 : em1;

        int any_nz = !__all_sync(0xFFFFFFFFU, e_col == 0);
        if (!__syncthreads_or(any_nz)) continue;

        bool col_wide = (m_in < groups)
            && (e_col == 2047 || (e_col > 0 && e_min < 4096 && (e_col - e_min) > 24));
        unsigned int wide_mask = __ballot_sync(0xFFFFFFFFU, col_wide);
        if (__syncthreads_or(wide_mask != 0U)) {
            for (int c = 0; c < 8; ++c) {
                bool do_c = (wide_mask & (1U << (4 * c))) != 0U;
                unsigned long long my_idx = 0ULL;
                int my_row = row_base + lane;
                if (do_c) {
                    unsigned long long base_c = ozaki_6q_base(
                        warp_base + (unsigned long long)c, q0, q1, q2, q3, q4, q5);
                    my_idx = base_c | ozaki_6q_offset(my_row, q0, q1, q2, q3, q4, q5);
                    s_fb_v[pair_id][my_row] = state[my_idx];
                }
                __syncthreads();
                if (do_c) {
                    double re = 0.0, im = 0.0;
                    const double2 *ru = &U_fallback[my_row * 64];
                    #pragma unroll 8
                    for (int col = 0; col < 64; ++col) {
                        double2 u = ru[col];
                        double2 v = s_fb_v[pair_id][col];
                        re = fma(u.x, v.x, fma(-u.y, v.y, re));
                        im = fma(u.x, v.y, fma(u.y, v.x, im));
                    }
                    state[my_idx] = make_double2(re, im);
                }
                __syncthreads();
            }
            if (__syncthreads_and(wide_mask == 0xFFFFFFFFU)) continue;
        }

        OzakiLimbs4 lr0[4], li0[4], lr1[4], li1[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            lr0[j] = ozaki_split_limbs4(ozaki_double_to_block_i64(v0[j].x, e_col));
            li0[j] = ozaki_split_limbs4(ozaki_double_to_block_i64(v0[j].y, e_col));
            lr1[j] = ozaki_split_limbs4(ozaki_double_to_block_i64(v1[j].x, e_col));
            li1[j] = ozaki_split_limbs4(ozaki_double_to_block_i64(v1[j].y, e_col));
        }

        OzakiAcc96 sr0[4] = {{0U, 0U, 0U}, {0U, 0U, 0U}, {0U, 0U, 0U}, {0U, 0U, 0U}};
        OzakiAcc96 si0[4] = {{0U, 0U, 0U}, {0U, 0U, 0U}, {0U, 0U, 0U}, {0U, 0U, 0U}};
        OzakiAcc96 sr1[4] = {{0U, 0U, 0U}, {0U, 0U, 0U}, {0U, 0U, 0U}, {0U, 0U, 0U}};
        OzakiAcc96 si1[4] = {{0U, 0U, 0U}, {0U, 0U, 0U}, {0U, 0U, 0U}, {0U, 0U, 0U}};
        int rh0 = sub_w * 2;
        int rh1 = sub_w * 2 + 1;

        #pragma unroll 1
        for (int s = 0; s < OZAKI_NUM_MOD; ++s) {
            int buf = s & 1;
            int mi = (int)OZAKI_MOD[s];
            unsigned int bq = OZAKI_BARRETT[s];
            unsigned int v0w = OZAKI_V0[s];
            unsigned int v1w = OZAKI_V1[s];
            unsigned int v2w = OZAKI_V2[s];

            unsigned int my_b0r, my_b0i, my_b0s, my_b1r, my_b1i, my_b1s;
            if (s == 0) {
                ozaki_pack4_3m_mod256(lr0, li0, my_b0r, my_b0i, my_b0s);
                ozaki_pack4_3m_mod256(lr1, li1, my_b1r, my_b1i, my_b1s);
            } else {
                float mf = OZAKI_MOD_F[s];
                float inv_mf = OZAKI_INV_M_F[s];
                float b14 = OZAKI_B14_F[s];
                float b28 = OZAKI_B28_F[s];
                float b42 = OZAKI_B42_F[s];
                ozaki_pack4_3m_f32(lr0, li0, mf, inv_mf, b14, b28, b42, mi, my_b0r, my_b0i, my_b0s);
                ozaki_pack4_3m_f32(lr1, li1, mf, inv_mf, b14, b28, b42, mi, my_b1r, my_b1i, my_b1s);
            }
            s_B[buf][pair_id][sub_w][0][lane] = my_b0r;
            s_B[buf][pair_id][sub_w][1][lane] = my_b1r;
            s_B[buf][pair_id][sub_w][2][lane] = my_b0i;
            s_B[buf][pair_id][sub_w][3][lane] = my_b1i;
            s_B[buf][pair_id][sub_w][4][lane] = my_b0s;
            s_B[buf][pair_id][sub_w][5][lane] = my_b1s;
            __syncthreads();

            unsigned int k0_b0r = s_B[buf][pair_id][0][0][lane];
            unsigned int k0_b1r = s_B[buf][pair_id][0][1][lane];
            unsigned int k0_b0i = s_B[buf][pair_id][0][2][lane];
            unsigned int k0_b1i = s_B[buf][pair_id][0][3][lane];
            unsigned int k0_b0s = s_B[buf][pair_id][0][4][lane];
            unsigned int k0_b1s = s_B[buf][pair_id][0][5][lane];
            unsigned int k1_b0r = s_B[buf][pair_id][1][0][lane];
            unsigned int k1_b1r = s_B[buf][pair_id][1][1][lane];
            unsigned int k1_b0i = s_B[buf][pair_id][1][2][lane];
            unsigned int k1_b1i = s_B[buf][pair_id][1][3][lane];
            unsigned int k1_b0s = s_B[buf][pair_id][1][4][lane];
            unsigned int k1_b1s = s_B[buf][pair_id][1][5][lane];

            ozaki_6q_half_3m(
                g_A_3m, s, rh0, lane, mi, bq, v0w, v1w, v2w,
                k0_b0r, k0_b1r, k0_b0i, k0_b1i, k0_b0s, k0_b1s,
                k1_b0r, k1_b1r, k1_b0i, k1_b1i, k1_b0s, k1_b1s,
                sr0, si0);
            ozaki_6q_half_3m(
                g_A_3m, s, rh1, lane, mi, bq, v0w, v1w, v2w,
                k0_b0r, k0_b1r, k0_b0i, k0_b1i, k0_b0s, k0_b1s,
                k1_b0r, k1_b1r, k1_b0i, k1_b1i, k1_b0s, k1_b1s,
                sr1, si1);
        }

        int e_c0 = __shfl_sync(0xFFFFFFFFU, e_col, col0 * 4);
        int e_c1 = __shfl_sync(0xFFFFFFFFU, e_col, col1 * 4);
        bool skip0 = (warp_base + (unsigned long long)col0 >= groups)
            || ((wide_mask & (1U << (4 * col0))) != 0U);
        bool skip1 = (warp_base + (unsigned long long)col1 >= groups)
            || ((wide_mask & (1U << (4 * col1))) != 0U);

        if (!skip0) {
            unsigned long long base0 = ozaki_6q_base(
                warp_base + (unsigned long long)col0, q0, q1, q2, q3, q4, q5);
            int sc0 = (er0 - 1075) + (e_c0 - 1075);
            int sc1 = (er1 - 1075) + (e_c0 - 1075);
            int sc2 = (er2 - 1075) + (e_c0 - 1075);
            int sc3 = (er3 - 1075) + (e_c0 - 1075);
            state[base0 | ozaki_6q_offset(row_base + g, q0, q1, q2, q3, q4, q5)] = make_double2(
                e_c0 == 0 ? 0.0 : ozaki_acc96_to_double(sr0[0], sc0),
                e_c0 == 0 ? 0.0 : ozaki_acc96_to_double(si0[0], sc0));
            state[base0 | ozaki_6q_offset(row_base + g + 8, q0, q1, q2, q3, q4, q5)] = make_double2(
                e_c0 == 0 ? 0.0 : ozaki_acc96_to_double(sr0[2], sc1),
                e_c0 == 0 ? 0.0 : ozaki_acc96_to_double(si0[2], sc1));
            state[base0 | ozaki_6q_offset(row_base + g + 16, q0, q1, q2, q3, q4, q5)] = make_double2(
                e_c0 == 0 ? 0.0 : ozaki_acc96_to_double(sr1[0], sc2),
                e_c0 == 0 ? 0.0 : ozaki_acc96_to_double(si1[0], sc2));
            state[base0 | ozaki_6q_offset(row_base + g + 24, q0, q1, q2, q3, q4, q5)] = make_double2(
                e_c0 == 0 ? 0.0 : ozaki_acc96_to_double(sr1[2], sc3),
                e_c0 == 0 ? 0.0 : ozaki_acc96_to_double(si1[2], sc3));
        }
        if (!skip1) {
            unsigned long long base1 = ozaki_6q_base(
                warp_base + (unsigned long long)col1, q0, q1, q2, q3, q4, q5);
            int sc0 = (er0 - 1075) + (e_c1 - 1075);
            int sc1 = (er1 - 1075) + (e_c1 - 1075);
            int sc2 = (er2 - 1075) + (e_c1 - 1075);
            int sc3 = (er3 - 1075) + (e_c1 - 1075);
            state[base1 | ozaki_6q_offset(row_base + g, q0, q1, q2, q3, q4, q5)] = make_double2(
                e_c1 == 0 ? 0.0 : ozaki_acc96_to_double(sr0[1], sc0),
                e_c1 == 0 ? 0.0 : ozaki_acc96_to_double(si0[1], sc0));
            state[base1 | ozaki_6q_offset(row_base + g + 8, q0, q1, q2, q3, q4, q5)] = make_double2(
                e_c1 == 0 ? 0.0 : ozaki_acc96_to_double(sr0[3], sc1),
                e_c1 == 0 ? 0.0 : ozaki_acc96_to_double(si0[3], sc1));
            state[base1 | ozaki_6q_offset(row_base + g + 16, q0, q1, q2, q3, q4, q5)] = make_double2(
                e_c1 == 0 ? 0.0 : ozaki_acc96_to_double(sr1[1], sc2),
                e_c1 == 0 ? 0.0 : ozaki_acc96_to_double(si1[1], sc2));
            state[base1 | ozaki_6q_offset(row_base + g + 24, q0, q1, q2, q3, q4, q5)] = make_double2(
                e_c1 == 0 ? 0.0 : ozaki_acc96_to_double(sr1[3], sc3),
                e_c1 == 0 ? 0.0 : ozaki_acc96_to_double(si1[3], sc3));
        }
    }
#else
    (void)state;
    (void)groups;
    (void)q0;
    (void)q1;
    (void)q2;
    (void)q3;
    (void)q4;
    (void)q5;
    (void)g_A_3m;
    (void)g_exp_S;
    (void)U_fallback;
#endif
}
