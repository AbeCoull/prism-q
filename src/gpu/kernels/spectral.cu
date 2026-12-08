// Batched GPU kernels for low-rank spectral density-matrix evolution, hybrid Ozaki-II
// INT8 Tensor Core Gram and recombination, readout, and reverse-mode noisy adjoint.

#define SPECTRAL_G16_MOD_COUNT 16

__device__ __constant__ unsigned int SPECTRAL_G16_MOD[SPECTRAL_G16_MOD_COUNT] = {
    256U, 255U, 253U, 251U, 247U, 241U, 239U, 233U,
    229U, 227U, 223U, 211U, 199U, 197U, 193U, 191U
};

__device__ __constant__ float SPECTRAL_G16_MOD_F[SPECTRAL_G16_MOD_COUNT] = {
    256.0f, 255.0f, 253.0f, 251.0f, 247.0f, 241.0f, 239.0f, 233.0f,
    229.0f, 227.0f, 223.0f, 211.0f, 199.0f, 197.0f, 193.0f, 191.0f
};

__device__ __constant__ float SPECTRAL_G16_INV_M_F[SPECTRAL_G16_MOD_COUNT] = {
    1.0f / 256.0f, 1.0f / 255.0f, 1.0f / 253.0f, 1.0f / 251.0f,
    1.0f / 247.0f, 1.0f / 241.0f, 1.0f / 239.0f, 1.0f / 233.0f,
    1.0f / 229.0f, 1.0f / 227.0f, 1.0f / 223.0f, 1.0f / 211.0f,
    1.0f / 199.0f, 1.0f / 197.0f, 1.0f / 193.0f, 1.0f / 191.0f
};

__device__ __constant__ unsigned int SPECTRAL_G16_INV_MS[SPECTRAL_G16_MOD_COUNT] = {
    71U, 133U, 203U, 181U, 187U, 147U, 164U, 88U,
    130U, 123U, 90U, 43U, 48U, 43U, 152U, 54U
};

__device__ __constant__ float SPECTRAL_G16_B14_F[SPECTRAL_G16_MOD_COUNT] = {
    0.0f, 64.0f, -61.0f, 69.0f, 82.0f, -4.0f, -107.0f, 74.0f,
    -104.0f, 40.0f, 105.0f, -74.0f, 66.0f, 33.0f, -21.0f, -42.0f
};

__device__ __constant__ float SPECTRAL_G16_B28_F[SPECTRAL_G16_MOD_COUNT] = {
    0.0f, 16.0f, -74.0f, -8.0f, 55.0f, 16.0f, -23.0f, -116.0f,
    53.0f, 11.0f, 98.0f, -10.0f, -22.0f, -93.0f, 55.0f, 45.0f
};

__device__ __constant__ float SPECTRAL_G16_B42_F[SPECTRAL_G16_MOD_COUNT] = {
    0.0f, 4.0f, -40.0f, -50.0f, 64.0f, -64.0f, 71.0f, 37.0f,
    -16.0f, -14.0f, 32.0f, -104.0f, -59.0f, 83.0f, 3.0f, 20.0f
};

__device__ __constant__ unsigned int SPECTRAL_G16_W0[SPECTRAL_G16_MOD_COUNT] = {
    0x00000000U, 0x01010101U, 0x8eac040cU, 0xd0105198U,
    0xf3901095U, 0x010fef01U, 0x09a3e202U, 0x328a7012U,
    0xef3b3fb8U, 0xa2657f70U, 0x89c2024cU, 0xad7f64b4U,
    0x20292a74U, 0x3facd51eU, 0x01539095U, 0x02ae3da8U
};

__device__ __constant__ unsigned int SPECTRAL_G16_W1[SPECTRAL_G16_MOD_COUNT] = {
    0x00000000U, 0x01010101U, 0xeecc652fU, 0x465fdf5cU,
    0x39010953U, 0xef010fefU, 0xa0ab6179U, 0x46514e02U,
    0x313011e2U, 0x75494dd0U, 0x38404978U, 0x53b7342bU,
    0xa21727e1U, 0x4f44df83U, 0x6f6b70bfU, 0x22d92182U
};

__device__ __constant__ unsigned int SPECTRAL_G16_W2[SPECTRAL_G16_MOD_COUNT] = {
    0x00000000U, 0x01010101U, 0x51f5e1a4U, 0x7d734041U,
    0x9010953fU, 0x0fef010fU, 0x75d30336U, 0x08ca29c0U,
    0xb3fb8744U, 0xc67c0d88U, 0x08092f11U, 0x3de07479U,
    0x3b2d066eU, 0x725af6e7U, 0x8f40feacU, 0xc506b39aU
};

__device__ __constant__ unsigned int SPECTRAL_G16_W3[SPECTRAL_G16_MOD_COUNT] = {
    0x01000000U, 0x01010101U, 0x0103091bU, 0x0105197fU,
    0x010953f3U, 0x010fef01U, 0x0112358eU, 0x01194538U,
    0x011e2ef3U, 0x0120b470U, 0x0125e227U, 0x013698dfU,
    0x0149539eU, 0x014cab88U, 0x01539094U, 0x01571ed3U
};

#define SPECTRAL_G16_M_MANT 0x1.24579354eab85p-1
#define SPECTRAL_G16_M_EXP 126

struct SpectralMat4x4 {
    double v[48];
};

struct SpectralUnitaryMeta {
    unsigned long long offsets[16];
    int sorted[4];
    int k;
    int pad;
};

__device__ __forceinline__ unsigned long long spectral_insert_zero_bit(
    unsigned long long v, int pos)
{
    unsigned long long lo = v & ((1ULL << pos) - 1ULL);
    unsigned long long hi = v >> pos;
    return lo | (hi << (pos + 1));
}

__device__ __forceinline__ bool spectral_is_subnormal(double x) {
    unsigned long long bits = (unsigned long long)__double_as_longlong(x);
    unsigned long long exp = (bits >> 52) & 0x7FFULL;
    unsigned long long frac = bits & 0x000FFFFFFFFFFFFFULL;
    return exp == 0ULL && frac != 0ULL;
}

__device__ __forceinline__ double2 spectral_mul_i_pow(double2 z, int k) {
    switch (k & 3) {
        case 0: return z;
        case 1: return make_double2(-z.y, z.x);
        case 2: return make_double2(-z.x, -z.y);
        default: return make_double2(z.y, -z.x);
    }
}

__device__ __constant__ unsigned long long SPECTRAL_G16_BARRETT64[SPECTRAL_G16_MOD_COUNT] = {
    0x0100000000000000ULL, 0x0101010101010101ULL, 0x0103091b51f5e1a4ULL, 0x0105197f7d734041ULL,
    0x010953f39010953fULL, 0x010fef010fef010fULL, 0x0112358e75d30336ULL, 0x0119453808ca29c0ULL,
    0x011e2ef3b3fb8744ULL, 0x0120b470c67c0d88ULL, 0x0125e22708092f11ULL, 0x013698df3de07479ULL,
    0x0149539e3b2d066eULL, 0x014cab88725af6e7ULL, 0x015390948f40feacULL, 0x01571ed3c506b39aULL
};

__device__ __constant__ unsigned int SPECTRAL_G16_BARRETT32[SPECTRAL_G16_MOD_COUNT] = {
    0x01000000U, 0x01010101U, 0x0103091bU, 0x0105197fU,
    0x010953f3U, 0x010fef01U, 0x0112358eU, 0x01194538U,
    0x011e2ef3U, 0x0120b470U, 0x0125e227U, 0x013698dfU,
    0x0149539eU, 0x014cab88U, 0x01539094U, 0x01571ed3U
};

__device__ __forceinline__ void spectral_g16_crt_accum128(
    unsigned long long &sum_hi, unsigned long long &sum_lo,
    long long c_val, int s)
{
    unsigned int mi = SPECTRAL_G16_MOD[s];
    bool neg = c_val < 0LL;
    unsigned long long ac = neg ? (unsigned long long)(-c_val) : (unsigned long long)c_val;
    unsigned long long q = __umul64hi(ac, SPECTRAL_G16_BARRETT64[s]);
    unsigned int r = (unsigned int)(ac - q * (unsigned long long)mi);
    if (r >= mi) r -= mi;
    if (neg && r != 0U) r = mi - r;
    unsigned int prod = r * SPECTRAL_G16_INV_MS[s];
    unsigned int q2 = __umulhi(prod, SPECTRAL_G16_BARRETT32[s]);
    unsigned int u = prod - q2 * mi;
    if (u >= mi) u -= mi;
    unsigned long long p0 = (unsigned long long)u * SPECTRAL_G16_W0[s] + (sum_lo & 0xFFFFFFFFULL);
    unsigned long long p1 = (unsigned long long)u * SPECTRAL_G16_W1[s] + (sum_lo >> 32) + (p0 >> 32);
    sum_lo = (p1 << 32) | (p0 & 0xFFFFFFFFULL);
    unsigned long long p2 = (unsigned long long)u * SPECTRAL_G16_W2[s] + (p1 >> 32);
    sum_hi += (((unsigned long long)u * SPECTRAL_G16_W3[s]) << 32) + p2;
}

__device__ __forceinline__ double spectral_g16_crt128_to_double(
    unsigned long long hi, unsigned long long lo, int total_scale_exp)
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
    double val = __ull2double_rn(top) * SPECTRAL_G16_M_MANT;
    int exp_adj = SPECTRAL_G16_M_EXP + shift - 128 + total_scale_exp;
    return ldexp(neg ? -val : val, exp_adj);
}

// ---------- Initialization and batched unitary gate kernels ----------

extern "C" __global__ void spectral_set_initial_state(double2 *kets) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        kets[0] = make_double2(1.0, 0.0);
    }
}

extern "C" __global__ void spectral_apply_1q(
    double2 * __restrict__ kets,
    unsigned long long dim,
    unsigned long long half,
    int q,
    double u00r, double u00i,
    double u01r, double u01i,
    double u10r, double u10i,
    double u11r, double u11i,
    unsigned int y_off)
{
    unsigned long long m = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= half) return;
    unsigned long long k = (unsigned long long)(blockIdx.y + y_off);
    double2 *s = kets + k * dim;
    unsigned long long i0 = spectral_insert_zero_bit(m, q);
    unsigned long long i1 = i0 | (1ULL << q);
    double2 a0 = s[i0];
    double2 a1 = s[i1];
    double r0 = fma(u00r, a0.x, fma(-u00i, a0.y, fma(u01r, a1.x, -u01i * a1.y)));
    double c0 = fma(u00r, a0.y, fma(u00i, a0.x, fma(u01r, a1.y, u01i * a1.x)));
    double r1 = fma(u10r, a0.x, fma(-u10i, a0.y, fma(u11r, a1.x, -u11i * a1.y)));
    double c1 = fma(u10r, a0.y, fma(u10i, a0.x, fma(u11r, a1.y, u11i * a1.x)));
    s[i0] = make_double2(r0, c0);
    s[i1] = make_double2(r1, c1);
}

extern "C" __global__ void spectral_apply_diag_1q(
    double2 * __restrict__ kets,
    unsigned long long dim,
    unsigned long long half,
    int q,
    double d0r, double d0i,
    double d1r, double d1i,
    unsigned int y_off)
{
    unsigned long long m = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= half) return;
    unsigned long long k = (unsigned long long)(blockIdx.y + y_off);
    double2 *s = kets + k * dim;
    unsigned long long i0 = spectral_insert_zero_bit(m, q);
    unsigned long long i1 = i0 | (1ULL << q);
    double2 a0 = s[i0];
    double2 a1 = s[i1];
    s[i0] = make_double2(fma(d0r, a0.x, -d0i * a0.y), fma(d0r, a0.y, d0i * a0.x));
    s[i1] = make_double2(fma(d1r, a1.x, -d1i * a1.y), fma(d1r, a1.y, d1i * a1.x));
}

extern "C" __global__ void spectral_apply_ry(
    double2 * __restrict__ kets,
    unsigned long long dim,
    unsigned long long half,
    int q,
    double c, double sn,
    unsigned int y_off)
{
    unsigned long long m = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= half) return;
    unsigned long long k = (unsigned long long)(blockIdx.y + y_off);
    double2 *s = kets + k * dim;
    unsigned long long i0 = spectral_insert_zero_bit(m, q);
    unsigned long long i1 = i0 | (1ULL << q);
    double2 a0 = s[i0];
    double2 a1 = s[i1];
    s[i0] = make_double2(fma(c, a0.x, -sn * a1.x), fma(c, a0.y, -sn * a1.y));
    s[i1] = make_double2(fma(sn, a0.x, c * a1.x), fma(sn, a0.y, c * a1.y));
}

extern "C" __global__ void spectral_apply_cx(
    double2 * __restrict__ kets,
    unsigned long long dim,
    unsigned long long quarter,
    int ctrl, int tgt,
    unsigned int y_off)
{
    unsigned long long m = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= quarter) return;
    unsigned long long k = (unsigned long long)(blockIdx.y + y_off);
    double2 *s = kets + k * dim;
    int lo = ctrl < tgt ? ctrl : tgt;
    int hi = ctrl < tgt ? tgt : ctrl;
    unsigned long long base = spectral_insert_zero_bit(spectral_insert_zero_bit(m, lo), hi);
    unsigned long long i0 = base | (1ULL << ctrl);
    unsigned long long i1 = i0 | (1ULL << tgt);
    double2 tmp = s[i0];
    s[i0] = s[i1];
    s[i1] = tmp;
}

extern "C" __global__ void spectral_apply_cz(
    double2 * __restrict__ kets,
    unsigned long long dim,
    unsigned long long quarter,
    int lo, int hi,
    unsigned int y_off)
{
    unsigned long long m = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= quarter) return;
    unsigned long long k = (unsigned long long)(blockIdx.y + y_off);
    double2 *s = kets + k * dim;
    unsigned long long base = spectral_insert_zero_bit(spectral_insert_zero_bit(m, lo), hi);
    unsigned long long idx = base | (1ULL << lo) | (1ULL << hi);
    double2 a = s[idx];
    s[idx] = make_double2(-a.x, -a.y);
}

extern "C" __global__ void spectral_apply_swap(
    double2 * __restrict__ kets,
    unsigned long long dim,
    unsigned long long quarter,
    int lo, int hi,
    unsigned int y_off)
{
    unsigned long long m = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= quarter) return;
    unsigned long long k = (unsigned long long)(blockIdx.y + y_off);
    double2 *s = kets + k * dim;
    unsigned long long base = spectral_insert_zero_bit(spectral_insert_zero_bit(m, lo), hi);
    unsigned long long i01 = base | (1ULL << lo);
    unsigned long long i10 = base | (1ULL << hi);
    double2 tmp = s[i01];
    s[i01] = s[i10];
    s[i10] = tmp;
}

extern "C" __global__ void spectral_apply_rzz(
    double2 * __restrict__ kets,
    unsigned long long dim,
    int q0, int q1,
    double c, double sn,
    unsigned int y_off)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dim) return;
    unsigned long long k = (unsigned long long)(blockIdx.y + y_off);
    double2 *s = kets + k * dim;
    unsigned long long p = ((idx >> q0) ^ (idx >> q1)) & 1ULL;
    double si = p ? sn : -sn;
    double2 a = s[idx];
    s[idx] = make_double2(fma(c, a.x, -si * a.y), fma(c, a.y, si * a.x));
}

extern "C" __global__ void spectral_apply_2q(
    double2 * __restrict__ kets,
    unsigned long long dim,
    unsigned long long quarter,
    int q0, int q1,
    SpectralMat4x4 mat,
    unsigned int y_off)
{
    unsigned long long m = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= quarter) return;
    unsigned long long k = (unsigned long long)(blockIdx.y + y_off);
    double2 *s = kets + k * dim;
    int lo = q0 < q1 ? q0 : q1;
    int hi = q0 < q1 ? q1 : q0;
    unsigned long long base = spectral_insert_zero_bit(spectral_insert_zero_bit(m, lo), hi);
    unsigned long long bit0 = 1ULL << q0;
    unsigned long long bit1 = 1ULL << q1;
    unsigned long long idx[4] = { base, base | bit1, base | bit0, base | bit0 | bit1 };
    double ar[4], ai[4], asum[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        double2 a = s[idx[j]];
        ar[j] = a.x;
        ai[j] = a.y;
        asum[j] = a.x + a.y;
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        double re = 0.0;
        double im = 0.0;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int off = (r * 4 + c) * 3;
            double mr = mat.v[off];
            double md = mat.v[off + 1];
            double ms = mat.v[off + 2];
            double t = mr * asum[c];
            re = fma(-ms, ai[c], re + t);
            im = fma(md, ar[c], im + t);
        }
        s[idx[r]] = make_double2(re, im);
    }
}

extern "C" __global__ void spectral_apply_mcu(
    double2 * __restrict__ kets,
    unsigned long long dim,
    unsigned long long half,
    int tgt,
    unsigned long long ctrl_mask,
    double u00r, double u00i,
    double u01r, double u01i,
    double u10r, double u10i,
    double u11r, double u11i,
    unsigned int y_off)
{
    unsigned long long m = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= half) return;
    unsigned long long i0 = spectral_insert_zero_bit(m, tgt);
    if ((i0 & ctrl_mask) != ctrl_mask) return;
    unsigned long long k = (unsigned long long)(blockIdx.y + y_off);
    double2 *s = kets + k * dim;
    unsigned long long i1 = i0 | (1ULL << tgt);
    double2 a0 = s[i0];
    double2 a1 = s[i1];
    double r0 = fma(u00r, a0.x, fma(-u00i, a0.y, fma(u01r, a1.x, -u01i * a1.y)));
    double c0 = fma(u00r, a0.y, fma(u00i, a0.x, fma(u01r, a1.y, u01i * a1.x)));
    double r1 = fma(u10r, a0.x, fma(-u10i, a0.y, fma(u11r, a1.x, -u11i * a1.y)));
    double c1 = fma(u10r, a0.y, fma(u10i, a0.x, fma(u11r, a1.y, u11i * a1.x)));
    s[i0] = make_double2(r0, c0);
    s[i1] = make_double2(r1, c1);
}

extern "C" __global__ void spectral_apply_pauli_rot(
    double2 * __restrict__ kets,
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
    double2 *s = kets + k * dim;
    if (pivot < 0) {
        double sign = (__popcll(m & zmask) & 1) ? -1.0 : 1.0;
        double si = -sign * sn;
        double2 a = s[m];
        s[m] = make_double2(fma(c, a.x, -si * a.y), fma(c, a.y, si * a.x));
        return;
    }
    unsigned long long i = spectral_insert_zero_bit(m, pivot);
    unsigned long long j = i ^ xmask;
    double2 ai = s[i];
    double2 aj = s[j];
    double si = (__popcll(j & zmask) & 1) ? -sn : sn;
    double sj = (__popcll(i & zmask) & 1) ? -sn : sn;
    int p_pow = (num_y + 3) & 3;
    double2 tj = spectral_mul_i_pow(aj, p_pow);
    double2 ti = spectral_mul_i_pow(ai, p_pow);
    s[i] = make_double2(fma(c, ai.x, si * tj.x), fma(c, ai.y, si * tj.y));
    s[j] = make_double2(fma(c, aj.x, sj * ti.x), fma(c, aj.y, sj * ti.y));
}

extern "C" __global__ void spectral_apply_unitary_nq(
    double2 * __restrict__ kets,
    unsigned long long dim,
    unsigned long long groups,
    SpectralUnitaryMeta meta,
    const double2 * __restrict__ u_mat,
    unsigned int y_off)
{
    unsigned long long m = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= groups) return;
    unsigned long long k_idx = (unsigned long long)(blockIdx.y + y_off);
    double2 *s = kets + k_idx * dim;
    unsigned long long base = m;
    for (int i = 0; i < meta.k; ++i) {
        base = spectral_insert_zero_bit(base, meta.sorted[i]);
    }
    int size = 1 << meta.k;
    double2 local[16];
    for (int j = 0; j < size; ++j) {
        local[j] = s[base | meta.offsets[j]];
    }
    for (int r = 0; r < size; ++r) {
        double re = 0.0;
        double im = 0.0;
        const double2 *row = u_mat + r * size;
        for (int c = 0; c < size; ++c) {
            double2 u = row[c];
            double2 a = local[c];
            re = fma(u.x, a.x, fma(-u.y, a.y, re));
            im = fma(u.x, a.y, fma(u.y, a.x, im));
        }
        s[base | meta.offsets[r]] = make_double2(re, im);
    }
}

// ---------- Sector pack and unpack kernels ----------

extern "C" __global__ void spectral_pack_1q(
    const double2 * __restrict__ kets,
    double2 * __restrict__ s_buf,
    unsigned long long dim,
    unsigned long long half,
    int q, int r,
    unsigned int y_off)
{
    unsigned long long m = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= half) return;
    unsigned long long k = (unsigned long long)(blockIdx.y + y_off);
    const double2 *src = kets + k * dim;
    unsigned long long i0 = spectral_insert_zero_bit(m, q);
    unsigned long long i1 = i0 | (1ULL << q);
    s_buf[k * half + m] = src[i0];
    s_buf[(k + (unsigned long long)r) * half + m] = src[i1];
}

extern "C" __global__ void spectral_unpack_1q(
    const double2 * __restrict__ out_buf,
    double2 * __restrict__ kets,
    unsigned long long dim,
    unsigned long long half,
    int q, int r,
    unsigned int y_off)
{
    unsigned long long m = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= half) return;
    unsigned long long k = (unsigned long long)(blockIdx.y + y_off);
    double2 *dst = kets + k * dim;
    unsigned long long i0 = spectral_insert_zero_bit(m, q);
    unsigned long long i1 = i0 | (1ULL << q);
    dst[i0] = out_buf[k * half + m];
    dst[i1] = out_buf[(k + (unsigned long long)r) * half + m];
}

extern "C" __global__ void spectral_pack_2q(
    const double2 * __restrict__ kets,
    double2 * __restrict__ s_buf,
    unsigned long long dim,
    unsigned long long quarter,
    int q0, int q1, int r,
    unsigned int y_off)
{
    unsigned long long m = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= quarter) return;
    unsigned long long k = (unsigned long long)(blockIdx.y + y_off);
    const double2 *src = kets + k * dim;
    int lo = q0 < q1 ? q0 : q1;
    int hi = q0 < q1 ? q1 : q0;
    unsigned long long base = spectral_insert_zero_bit(spectral_insert_zero_bit(m, lo), hi);
    unsigned long long b0 = 1ULL << q0;
    unsigned long long b1 = 1ULL << q1;
    unsigned long long ur = (unsigned long long)r;
    s_buf[k * quarter + m] = src[base];
    s_buf[(ur + k) * quarter + m] = src[base | b1];
    s_buf[(2ULL * ur + k) * quarter + m] = src[base | b0];
    s_buf[(3ULL * ur + k) * quarter + m] = src[base | b0 | b1];
}

extern "C" __global__ void spectral_unpack_2q(
    const double2 * __restrict__ out_buf,
    double2 * __restrict__ kets,
    unsigned long long dim,
    unsigned long long quarter,
    int q0, int q1, int r,
    unsigned int y_off)
{
    unsigned long long m = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= quarter) return;
    unsigned long long k = (unsigned long long)(blockIdx.y + y_off);
    double2 *dst = kets + k * dim;
    int lo = q0 < q1 ? q0 : q1;
    int hi = q0 < q1 ? q1 : q0;
    unsigned long long base = spectral_insert_zero_bit(spectral_insert_zero_bit(m, lo), hi);
    unsigned long long b0 = 1ULL << q0;
    unsigned long long b1 = 1ULL << q1;
    unsigned long long ur = (unsigned long long)r;
    dst[base] = out_buf[k * quarter + m];
    dst[base | b1] = out_buf[(ur + k) * quarter + m];
    dst[base | b0] = out_buf[(2ULL * ur + k) * quarter + m];
    dst[base | b0 | b1] = out_buf[(3ULL * ur + k) * quarter + m];
}

// ---------- Batched INT8 Hermitian (R, I) Gram (16 moduli) ----------

extern "C" __global__ void spectral_g16_col_exps(
    const double2 * __restrict__ S,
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
    const double2 *col_ptr = S + (unsigned long long)col * rows + row_offset;
    int emax = 0;
    int has_sub = 0;
    for (unsigned long long i = (unsigned long long)threadIdx.x; i < k_chunk; i += (unsigned long long)blockDim.x) {
        double2 v = col_ptr[i];
        int ex = ozaki_extract_exp_biased(v.x);
        int ey = ozaki_extract_exp_biased(v.y);
        int em = ex > ey ? ex : ey;
        if (em > emax) emax = em;
        if (spectral_is_subnormal(v.x) || spectral_is_subnormal(v.y)) has_sub = 1;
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

extern "C" __global__ void spectral_g16_pack_ri(
    const double2 * __restrict__ S,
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
            S_int8[(unsigned long long)(SPECTRAL_G16_MOD_COUNT + s) * slice_stride + elem_off] = 0;
        }
        return;
    }

    int e_col = col_exps[col];
    double2 v = S[(unsigned long long)col * rows + row_offset + row];
    OzakiLimbs4 lr = ozaki_split_limbs4(ozaki_double_to_block_i64(v.x, e_col));
    OzakiLimbs4 li = ozaki_split_limbs4(ozaki_double_to_block_i64(v.y, e_col));

    #pragma unroll
    for (int s = 0; s < SPECTRAL_G16_MOD_COUNT; ++s) {
        int mi = (int)SPECTRAL_G16_MOD[s];
        float mf = SPECTRAL_G16_MOD_F[s];
        float inv_mf = SPECTRAL_G16_INV_M_F[s];
        float b14 = SPECTRAL_G16_B14_F[s];
        float b28 = SPECTRAL_G16_B28_F[s];
        float b42 = SPECTRAL_G16_B42_F[s];
        int rr = ozaki_centered_mod_i32(lr, mf, inv_mf, b14, b28, b42, mi);
        int ri = ozaki_centered_mod_i32(li, mf, inv_mf, b14, b28, b42, mi);
        S_int8[(unsigned long long)s * slice_stride + elem_off] = (signed char)rr;
        S_int8[(unsigned long long)(SPECTRAL_G16_MOD_COUNT + s) * slice_stride + elem_off] = (signed char)ri;
    }
}

extern "C" __global__ void spectral_g16_crt_herm(
    const int * __restrict__ C_rr,
    const int * __restrict__ C_ii,
    const int * __restrict__ C_ri,
    int cols,
    int cols_pad,
    const int * __restrict__ col_exps,
    const unsigned int * __restrict__ bad_flag,
    double2 * __restrict__ A_out,
    int accumulate)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long ucols = (unsigned long long)cols;
    unsigned long long total = ucols * ucols;
    if (idx >= total) return;
    if (idx == 0ULL && *bad_flag != 0U) {
        A_out[0] = make_double2(__longlong_as_double(0x7ff8000000000000LL), 0.0);
        return;
    }
    unsigned long long row = idx % ucols;
    unsigned long long col = idx / ucols;

    int er = col_exps[row];
    int ec = col_exps[col];
    if (er == 0 || ec == 0) {
        if (!accumulate) {
            A_out[idx] = make_double2(0.0, 0.0);
        }
        return;
    }

    unsigned long long ucols_pad = (unsigned long long)cols_pad;
    unsigned long long slice_stride = ucols_pad * ucols_pad;
    unsigned long long off_rc = col * ucols_pad + row;
    unsigned long long off_cr = row * ucols_pad + col;

    unsigned long long sr_hi = 0ULL, sr_lo = 0ULL;
    unsigned long long si_hi = 0ULL, si_lo = 0ULL;

    #pragma unroll
    for (int s = 0; s < SPECTRAL_G16_MOD_COUNT; ++s) {
        unsigned long long base = (unsigned long long)s * slice_stride;
        long long c_re = (long long)C_rr[base + off_rc] + (long long)C_ii[base + off_rc];
        long long c_im = (long long)C_ri[base + off_rc] - (long long)C_ri[base + off_cr];
        spectral_g16_crt_accum128(sr_hi, sr_lo, c_re, s);
        spectral_g16_crt_accum128(si_hi, si_lo, c_im, s);
    }

    int scale_exp = (er - 1075) + (ec - 1075);
    double re = spectral_g16_crt128_to_double(sr_hi, sr_lo, scale_exp);
    double im = (row == col) ? 0.0 : spectral_g16_crt128_to_double(si_hi, si_lo, scale_exp);
    if (accumulate) {
        double2 prev = A_out[idx];
        A_out[idx] = make_double2(prev.x + re, prev.y + im);
    } else {
        A_out[idx] = make_double2(re, im);
    }
}

// ---------- INT8 MMA recomb (15 moduli, S_out = S * C_eff, 16 <= K < 128) ----------

extern "C" __global__ void spectral_oz15_pack_c_3m(
    const double2 * __restrict__ C_eff,
    int K,
    int N,
    int K_pad,
    int N_pad,
    unsigned int * __restrict__ g_A_3m,
    int * __restrict__ g_exp_C)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // Launched with a single CTA so g_exp_C is computed once and shared across all tiles.
    int k_blocks = K_pad >> 5;
    int n_tiles = N_pad >> 4;

    for (int n = (int)threadIdx.x; n < N_pad; n += (int)blockDim.x) {
        int er = 0;
        if (n < N) {
            const double2 *col_c = C_eff + (unsigned long long)n * (unsigned long long)K;
            for (int k = 0; k < K; ++k) {
                double2 u = col_c[k];
                int ex = ozaki_extract_exp_biased(u.x);
                int ey = ozaki_extract_exp_biased(u.y);
                int em = ex > ey ? ex : ey;
                if (em > er) er = em;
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
        float mf = OZAKI_MOD_F[s];
        float inv_mf = OZAKI_INV_M_F[s];
        float b14 = OZAKI_B14_F[s];
        float b28 = OZAKI_B28_F[s];
        float b42 = OZAKI_B42_F[s];

        unsigned int ar[4], ai[4], as_[4];
        const int ns[4] = { n0, n1, n0, n1 };
        const int ens[4] = { en0, en1, en0, en1 };
        const int ks[4] = { k0, k0, k1, k1 };

        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            int n_col = ns[q];
            int en = ens[q];
            int k_start = ks[q];
            OzakiLimbs4 lr[4], li[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int kk = k_start + j;
                double2 u = (n_col < N && kk < K)
                    ? C_eff[(unsigned long long)n_col * (unsigned long long)K + (unsigned long long)kk]
                    : make_double2(0.0, 0.0);
                lr[j] = ozaki_split_limbs4(ozaki_double_to_block_i64(u.x, en));
                li[j] = ozaki_split_limbs4(ozaki_double_to_block_i64(u.y, en));
            }
            ozaki_pack4_3m_f32(lr, li, mf, inv_mf, b14, b28, b42, mi, ar[q], ai[q], as_[q]);
        }

        unsigned long long base = ((unsigned long long)((s * n_tiles + nt) * k_blocks + kb)) * (3ULL * 4ULL * 32ULL);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            g_A_3m[base + (unsigned long long)(0 * 4 + q) * 32ULL + (unsigned long long)lane] = ar[q];
            g_A_3m[base + (unsigned long long)(1 * 4 + q) * 32ULL + (unsigned long long)lane] = ai[q];
            g_A_3m[base + (unsigned long long)(2 * 4 + q) * 32ULL + (unsigned long long)lane] = as_[q];
        }
    }
#else
    (void)C_eff; (void)K; (void)N; (void)K_pad; (void)N_pad; (void)g_A_3m; (void)g_exp_C;
#endif
}

extern "C" __launch_bounds__(128, 2) __global__ void spectral_oz15_recomb_3m(
    const double2 * __restrict__ S,
    double2 * __restrict__ S_out,
    unsigned long long M,
    int K,
    int N,
    int K_pad,
    int N_pad,
    const unsigned int * __restrict__ g_A_3m,
    const int * __restrict__ g_exp_C,
    const double2 * __restrict__ C_eff_fb)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    // K_pad <= 128 => k_blocks <= 4; keep limbs for all 4 K blocks in registers.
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

        double2 v0[4][4], v1[4][4];
        int e_row = 0;
        int has_sub = 0;

        if (m_in < M) {
            for (int kb = 0; kb < k_blocks; ++kb) {
                int k_base = kb * 32;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int k0 = k_base + 4 * t + j;
                    int k1 = k_base + 16 + 4 * t + j;
                    v0[kb][j] = (k0 < K) ? S[(unsigned long long)k0 * M + m_in] : make_double2(0.0, 0.0);
                    v1[kb][j] = (k1 < K) ? S[(unsigned long long)k1 * M + m_in] : make_double2(0.0, 0.0);
                    int ex0 = ozaki_extract_exp_biased(v0[kb][j].x);
                    int ey0 = ozaki_extract_exp_biased(v0[kb][j].y);
                    int ex1 = ozaki_extract_exp_biased(v1[kb][j].x);
                    int ey1 = ozaki_extract_exp_biased(v1[kb][j].y);
                    int m0 = ex0 > ey0 ? ex0 : ey0;
                    int m1 = ex1 > ey1 ? ex1 : ey1;
                    int mm = m0 > m1 ? m0 : m1;
                    if (mm > e_row) e_row = mm;
                    if (spectral_is_subnormal(v0[kb][j].x) || spectral_is_subnormal(v0[kb][j].y)
                        || spectral_is_subnormal(v1[kb][j].x) || spectral_is_subnormal(v1[kb][j].y))
                    {
                        has_sub = 1;
                    }
                }
            }
        } else {
            for (int kb = 0; kb < k_blocks; ++kb) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    v0[kb][j] = make_double2(0.0, 0.0);
                    v1[kb][j] = make_double2(0.0, 0.0);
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
                    double re = 0.0, im = 0.0;
                    const double2 *col_c = C_eff_fb + (unsigned long long)n * (unsigned long long)K;
                    for (int k = 0; k < K; ++k) {
                        double2 sv = S[(unsigned long long)k * M + mc];
                        double2 cv = col_c[k];
                        re = fma(sv.x, cv.x, fma(-sv.y, cv.y, re));
                        im = fma(sv.x, cv.y, fma(sv.y, cv.x, im));
                    }
                    S_out[(unsigned long long)n * M + mc] = make_double2(re, im);
                }
            }
            if (wide_mask == 0xFFFFFFFFU) continue;
        }

        OzakiLimbs4 lr0[4][4], li0[4][4], lr1[4][4], li1[4][4];
        for (int kb = 0; kb < k_blocks; ++kb) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                lr0[kb][j] = ozaki_split_limbs4(ozaki_double_to_block_i64(v0[kb][j].x, e_row));
                li0[kb][j] = ozaki_split_limbs4(ozaki_double_to_block_i64(v0[kb][j].y, e_row));
                lr1[kb][j] = ozaki_split_limbs4(ozaki_double_to_block_i64(v1[kb][j].x, e_row));
                li1[kb][j] = ozaki_split_limbs4(ozaki_double_to_block_i64(v1[kb][j].y, e_row));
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

            unsigned long long sr_hi[4] = {0ULL, 0ULL, 0ULL, 0ULL};
            unsigned long long sr_lo[4] = {0ULL, 0ULL, 0ULL, 0ULL};
            unsigned long long si_hi[4] = {0ULL, 0ULL, 0ULL, 0ULL};
            unsigned long long si_lo[4] = {0ULL, 0ULL, 0ULL, 0ULL};

            #pragma unroll 1
            for (int s = 0; s < OZAKI_NUM_MOD; ++s) {
                int mi = (int)OZAKI_MOD[s];
                float mf = OZAKI_MOD_F[s];
                float inv_mf = OZAKI_INV_M_F[s];
                float inv_ms_f = OZAKI_INV_MS_F[s];
                float b14 = OZAKI_B14_F[s];
                float b28 = OZAKI_B28_F[s];
                float b42 = OZAKI_B42_F[s];
                unsigned int w0 = OZAKI_W0[s];
                unsigned int w1 = OZAKI_W1[s];
                unsigned int w2 = OZAKI_W2[s];
                unsigned int w3 = OZAKI_W3[s];

                int acc1_0 = 0, acc1_1 = 0, acc1_2 = 0, acc1_3 = 0;
                int acc2_0 = 0, acc2_1 = 0, acc2_2 = 0, acc2_3 = 0;
                int acc3_0 = 0, acc3_1 = 0, acc3_2 = 0, acc3_3 = 0;

                for (int kb = 0; kb < k_blocks; ++kb) {
                    unsigned int b0r, b0i, b0s, b1r, b1i, b1s;
                    ozaki_pack4_3m_f32(lr0[kb], li0[kb], mf, inv_mf, b14, b28, b42, mi, b0r, b0i, b0s);
                    ozaki_pack4_3m_f32(lr1[kb], li1[kb], mf, inv_mf, b14, b28, b42, mi, b1r, b1i, b1s);

                    unsigned long long base = ((unsigned long long)((s * n_tiles + nt) * k_blocks + kb)) * (3ULL * 4ULL * 32ULL);
                    int p1_0, p1_1, p1_2, p1_3;
                    int p2_0, p2_1, p2_2, p2_3;
                    int p3_0, p3_1, p3_2, p3_3;

                    ozaki_mma_m16n8k32_s8(
                        p1_0, p1_1, p1_2, p1_3,
                        __ldg(&g_A_3m[base + 0 * 32 + lane]), __ldg(&g_A_3m[base + 1 * 32 + lane]),
                        __ldg(&g_A_3m[base + 2 * 32 + lane]), __ldg(&g_A_3m[base + 3 * 32 + lane]),
                        b0r, b1r);
                    ozaki_mma_m16n8k32_s8(
                        p2_0, p2_1, p2_2, p2_3,
                        __ldg(&g_A_3m[base + 4 * 32 + lane]), __ldg(&g_A_3m[base + 5 * 32 + lane]),
                        __ldg(&g_A_3m[base + 6 * 32 + lane]), __ldg(&g_A_3m[base + 7 * 32 + lane]),
                        b0i, b1i);
                    ozaki_mma_m16n8k32_s8(
                        p3_0, p3_1, p3_2, p3_3,
                        __ldg(&g_A_3m[base + 8 * 32 + lane]), __ldg(&g_A_3m[base + 9 * 32 + lane]),
                        __ldg(&g_A_3m[base + 10 * 32 + lane]), __ldg(&g_A_3m[base + 11 * 32 + lane]),
                        b0s, b1s);

                    acc1_0 += p1_0; acc1_1 += p1_1; acc1_2 += p1_2; acc1_3 += p1_3;
                    acc2_0 += p2_0; acc2_1 += p2_1; acc2_2 += p2_2; acc2_3 += p2_3;
                    acc3_0 += p3_0; acc3_1 += p3_1; acc3_2 += p3_2; acc3_3 += p3_3;
                }

                ozaki_crt_accum128(sr_hi[0], sr_lo[0], acc1_0 - acc2_0, mf, inv_mf, inv_ms_f, mi, w0, w1, w2, w3);
                ozaki_crt_accum128(sr_hi[1], sr_lo[1], acc1_1 - acc2_1, mf, inv_mf, inv_ms_f, mi, w0, w1, w2, w3);
                ozaki_crt_accum128(sr_hi[2], sr_lo[2], acc1_2 - acc2_2, mf, inv_mf, inv_ms_f, mi, w0, w1, w2, w3);
                ozaki_crt_accum128(sr_hi[3], sr_lo[3], acc1_3 - acc2_3, mf, inv_mf, inv_ms_f, mi, w0, w1, w2, w3);
                ozaki_crt_accum128(si_hi[0], si_lo[0], acc3_0 - acc1_0 - acc2_0, mf, inv_mf, inv_ms_f, mi, w0, w1, w2, w3);
                ozaki_crt_accum128(si_hi[1], si_lo[1], acc3_1 - acc1_1 - acc2_1, mf, inv_mf, inv_ms_f, mi, w0, w1, w2, w3);
                ozaki_crt_accum128(si_hi[2], si_lo[2], acc3_2 - acc1_2 - acc2_2, mf, inv_mf, inv_ms_f, mi, w0, w1, w2, w3);
                ozaki_crt_accum128(si_hi[3], si_lo[3], acc3_3 - acc1_3 - acc2_3, mf, inv_mf, inv_ms_f, mi, w0, w1, w2, w3);
            }

            if (!skip0) {
                unsigned long long m0 = warp_base + (unsigned long long)col0;
                if (n_lo < N) {
                    int sc = (en_lo - 1075) + (e_c0 - 1075);
                    S_out[(unsigned long long)n_lo * M + m0] = make_double2(
                        (e_c0 == 0 || en_lo == 0) ? 0.0 : ozaki_crt128_to_double(sr_hi[0], sr_lo[0], sc),
                        (e_c0 == 0 || en_lo == 0) ? 0.0 : ozaki_crt128_to_double(si_hi[0], si_lo[0], sc));
                }
                if (n_hi < N) {
                    int sc = (en_hi - 1075) + (e_c0 - 1075);
                    S_out[(unsigned long long)n_hi * M + m0] = make_double2(
                        (e_c0 == 0 || en_hi == 0) ? 0.0 : ozaki_crt128_to_double(sr_hi[2], sr_lo[2], sc),
                        (e_c0 == 0 || en_hi == 0) ? 0.0 : ozaki_crt128_to_double(si_hi[2], si_lo[2], sc));
                }
            }
            if (!skip1) {
                unsigned long long m1 = warp_base + (unsigned long long)col1;
                if (n_lo < N) {
                    int sc = (en_lo - 1075) + (e_c1 - 1075);
                    S_out[(unsigned long long)n_lo * M + m1] = make_double2(
                        (e_c1 == 0 || en_lo == 0) ? 0.0 : ozaki_crt128_to_double(sr_hi[1], sr_lo[1], sc),
                        (e_c1 == 0 || en_lo == 0) ? 0.0 : ozaki_crt128_to_double(si_hi[1], si_lo[1], sc));
                }
                if (n_hi < N) {
                    int sc = (en_hi - 1075) + (e_c1 - 1075);
                    S_out[(unsigned long long)n_hi * M + m1] = make_double2(
                        (e_c1 == 0 || en_hi == 0) ? 0.0 : ozaki_crt128_to_double(sr_hi[3], sr_lo[3], sc),
                        (e_c1 == 0 || en_hi == 0) ? 0.0 : ozaki_crt128_to_double(si_hi[3], si_lo[3], sc));
                }
            }
        }
    }
#else
    (void)S; (void)S_out; (void)M; (void)K; (void)N; (void)K_pad; (void)N_pad;
    (void)g_A_3m; (void)g_exp_C; (void)C_eff_fb;
#endif
}

// ---------- Batched INT8 tiled transpose recomb (16 moduli, 128 <= K <= 512) ----------

extern "C" __global__ void spectral_oz16_pack_c_3m(
    const double2 * __restrict__ C_eff,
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
        const double2 *c_ptr = C_eff + (unsigned long long)col * (unsigned long long)K;
        for (int k = (int)threadIdx.x; k < K; k += (int)blockDim.x) {
            double2 u = c_ptr[k];
            int ex = ozaki_extract_exp_biased(u.x);
            int ey = ozaki_extract_exp_biased(u.y);
            int em = ex > ey ? ex : ey;
            if (em > emax) emax = em;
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
                C_int8[(unsigned long long)(SPECTRAL_G16_MOD_COUNT + s) * slice_stride + off] = 0;
                C_int8[(unsigned long long)(2 * SPECTRAL_G16_MOD_COUNT + s) * slice_stride + off] = 0;
            }
            continue;
        }
        double2 u = C_eff[(unsigned long long)col * (unsigned long long)K + (unsigned long long)k];
        OzakiLimbs4 lr = ozaki_split_limbs4(ozaki_double_to_block_i64(u.x, e_col));
        OzakiLimbs4 li = ozaki_split_limbs4(ozaki_double_to_block_i64(u.y, e_col));
        #pragma unroll
        for (int s = 0; s < SPECTRAL_G16_MOD_COUNT; ++s) {
            int mi = (int)SPECTRAL_G16_MOD[s];
            int half_m = mi >> 1;
            float mf = SPECTRAL_G16_MOD_F[s];
            float inv_mf = SPECTRAL_G16_INV_M_F[s];
            float b14 = SPECTRAL_G16_B14_F[s];
            float b28 = SPECTRAL_G16_B28_F[s];
            float b42 = SPECTRAL_G16_B42_F[s];
            int rr = ozaki_centered_mod_i32(lr, mf, inv_mf, b14, b28, b42, mi);
            int ri = ozaki_centered_mod_i32(li, mf, inv_mf, b14, b28, b42, mi);
            int rs = rr + ri;
            if (rs >= half_m) rs -= mi;
            if (rs < -half_m) rs += mi;
            if (rs >= 128) rs -= mi;
            if (rs < -128) rs += mi;
            C_int8[(unsigned long long)s * slice_stride + off] = (signed char)rr;
            C_int8[(unsigned long long)(SPECTRAL_G16_MOD_COUNT + s) * slice_stride + off] = (signed char)ri;
            C_int8[(unsigned long long)(2 * SPECTRAL_G16_MOD_COUNT + s) * slice_stride + off] = (signed char)rs;
        }
    }
}

extern "C" __global__ void spectral_oz16_pack_s_chunk_3m(
    const double2 * __restrict__ S,
    unsigned long long M,
    unsigned long long m_offset,
    int m_chunk,
    int K,
    int K_pad,
    signed char * __restrict__ S_t_int8,
    int * __restrict__ row_exps)
{
    // Launched with blockDim = (32, 4, 1); each CTA covers 32 rows of the chunk.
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
            double2 v = S[(unsigned long long)k * M + gm];
            int ex = ozaki_extract_exp_biased(v.x);
            int ey = ozaki_extract_exp_biased(v.y);
            int em = ex > ey ? ex : ey;
            if (em > local_emax) local_emax = em;
            if (spectral_is_subnormal(v.x) || spectral_is_subnormal(v.y)) local_sub = 1;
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

    // Output layout: 48 slices of column-major (K_pad x m_chunk).
    // Only 3.1 KiB of shared memory for the 32x32 byte transpose keeps occupancy high.
    __shared__ signed char s_tr[32][33];
    __shared__ signed char s_ti[32][33];
    __shared__ signed char s_ts[32][33];

    unsigned long long slice_stride = (unsigned long long)K_pad * (unsigned long long)m_chunk;
    int m_limit = m_chunk - tile_m;
    if (m_limit > 32) m_limit = 32;

    for (int k_tile = 0; k_tile < K_pad; k_tile += 32) {
        OzakiLimbs4 lr_buf[8], li_buf[8];
        if (valid_row && !row_bad) {
            unsigned long long gm = m_offset + (unsigned long long)lm;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int kk = k_tile + ty + 4 * j;
                if (kk < K) {
                    double2 v = S[(unsigned long long)kk * M + gm];
                    lr_buf[j] = ozaki_split_limbs4(ozaki_double_to_block_i64(v.x, e_row));
                    li_buf[j] = ozaki_split_limbs4(ozaki_double_to_block_i64(v.y, e_row));
                } else {
                    lr_buf[j].l0 = lr_buf[j].l1 = lr_buf[j].l2 = lr_buf[j].l3 = 0.0f;
                    li_buf[j].l0 = li_buf[j].l1 = li_buf[j].l2 = li_buf[j].l3 = 0.0f;
                }
            }
        }
        for (int s = 0; s < SPECTRAL_G16_MOD_COUNT; ++s) {
            int mi = (int)SPECTRAL_G16_MOD[s];
            int half_m = mi >> 1;
            float mf = SPECTRAL_G16_MOD_F[s];
            float inv_mf = SPECTRAL_G16_INV_M_F[s];
            float b14 = SPECTRAL_G16_B14_F[s];
            float b28 = SPECTRAL_G16_B28_F[s];
            float b42 = SPECTRAL_G16_B42_F[s];

            if (valid_row) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int jj = ty + 4 * j;
                    int kk = k_tile + jj;
                    if (!row_bad && kk < K) {
                        int rr = ozaki_centered_mod_i32(lr_buf[j], mf, inv_mf, b14, b28, b42, mi);
                        int ri = ozaki_centered_mod_i32(li_buf[j], mf, inv_mf, b14, b28, b42, mi);
                        int rs = rr + ri;
                        if (rs >= half_m) rs -= mi;
                        if (rs < -half_m) rs += mi;
                        if (rs >= 128) rs -= mi;
                        if (rs < -128) rs += mi;
                        s_tr[tx][jj] = (signed char)rr;
                        s_ti[tx][jj] = (signed char)ri;
                        s_ts[tx][jj] = (signed char)rs;
                    } else {
                        s_tr[tx][jj] = 0;
                        s_ti[tx][jj] = 0;
                        s_ts[tx][jj] = 0;
                    }
                }
            }
            __syncthreads();

            int k_out = k_tile + tx;
            if (k_out < K_pad) {
                unsigned long long base_r = (unsigned long long)s * slice_stride;
                unsigned long long base_i = (unsigned long long)(SPECTRAL_G16_MOD_COUNT + s) * slice_stride;
                unsigned long long base_s = (unsigned long long)(2 * SPECTRAL_G16_MOD_COUNT + s) * slice_stride;
                for (int r_i = ty; r_i < m_limit; r_i += 4) {
                    unsigned long long dst = (unsigned long long)(tile_m + r_i) * (unsigned long long)K_pad + (unsigned long long)k_out;
                    S_t_int8[base_r + dst] = s_tr[r_i][tx];
                    S_t_int8[base_i + dst] = s_ti[r_i][tx];
                    S_t_int8[base_s + dst] = s_ts[r_i][tx];
                }
            }
            __syncthreads();
        }
    }
}

extern "C" __global__ void spectral_oz16_crt_recomb_chunk(
    const int * __restrict__ O_s32,
    const double2 * __restrict__ S,
    const double2 * __restrict__ C_eff,
    unsigned long long M,
    unsigned long long m_offset,
    int m_chunk,
    int K,
    int N,
    int N_pad,
    const int * __restrict__ row_exps,
    const int * __restrict__ c_col_exps,
    double2 * __restrict__ S_out)
{
    // O_s32 has 48 slices of column-major (N_pad x m_chunk).
    // Each CTA handles a 32 x 32 (m by n) tile with blockDim = (32, 4, 1).
    __shared__ double2 tile_out[32][33];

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
                // Inline FP64 fallback for rows flagged with NaN, Inf, or active subnormals.
                unsigned long long gm = m_offset + (unsigned long long)lm;
                const double2 *col_c = C_eff + (unsigned long long)n_idx * (unsigned long long)K;
                double re = 0.0, im = 0.0;
                for (int k = 0; k < K; ++k) {
                    double2 sv = S[(unsigned long long)k * M + gm];
                    double2 cv = col_c[k];
                    re = fma(sv.x, cv.x, fma(-sv.y, cv.y, re));
                    im = fma(sv.x, cv.y, fma(sv.y, cv.x, im));
                }
                tile_out[r_i][tx] = make_double2(re, im);
            } else if (er == 0 || ec == 0) {
                tile_out[r_i][tx] = make_double2(0.0, 0.0);
            } else {
                unsigned long long off = (unsigned long long)lm * (unsigned long long)N_pad + (unsigned long long)n_idx;
                unsigned long long sr_hi = 0ULL, sr_lo = 0ULL;
                unsigned long long si_hi = 0ULL, si_lo = 0ULL;
                #pragma unroll
                for (int s = 0; s < SPECTRAL_G16_MOD_COUNT; ++s) {
                    long long p1 = (long long)O_s32[(unsigned long long)s * slice_stride + off];
                    long long p2 = (long long)O_s32[(unsigned long long)(SPECTRAL_G16_MOD_COUNT + s) * slice_stride + off];
                    long long p3 = (long long)O_s32[(unsigned long long)(2 * SPECTRAL_G16_MOD_COUNT + s) * slice_stride + off];
                    spectral_g16_crt_accum128(sr_hi, sr_lo, p1 - p2, s);
                    spectral_g16_crt_accum128(si_hi, si_lo, p3 - p1 - p2, s);
                }
                int sc = (er - 1075) + (ec - 1075);
                tile_out[r_i][tx] = make_double2(
                    spectral_g16_crt128_to_double(sr_hi, sr_lo, sc),
                    spectral_g16_crt128_to_double(si_hi, si_lo, sc));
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

// ---------- Native FP64 fallbacks (no cuBLAS or guarded fallback) ----------

extern "C" __global__ void spectral_gram_fp64(
    const double2 * __restrict__ S,
    unsigned long long rows,
    int cols,
    double2 * __restrict__ A_out,
    unsigned int y_off)
{
    unsigned long long row = (unsigned long long)blockIdx.x;
    unsigned long long col = (unsigned long long)(blockIdx.y + y_off);
    unsigned long long ucols = (unsigned long long)cols;
    if (row >= ucols || col >= ucols) return;
    const double2 *pa = S + row * rows;
    const double2 *pb = S + col * rows;

    double re = 0.0;
    double im = 0.0;
    for (unsigned long long i = (unsigned long long)threadIdx.x; i < rows; i += (unsigned long long)blockDim.x) {
        double2 a = pa[i];
        double2 b = pb[i];
        re = fma(a.x, b.x, fma(a.y, b.y, re));
        im = fma(a.x, b.y, fma(-a.y, b.x, im));
    }

    __shared__ double s_re[256];
    __shared__ double s_im[256];
    s_re[threadIdx.x] = re;
    s_im[threadIdx.x] = im;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if ((int)threadIdx.x < stride) {
            s_re[threadIdx.x] += s_re[threadIdx.x + stride];
            s_im[threadIdx.x] += s_im[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        A_out[col * ucols + row] = make_double2(s_re[0], row == col ? 0.0 : s_im[0]);
    }
}

extern "C" __global__ void spectral_recomb_fp64(
    const double2 * __restrict__ S,
    const double2 * __restrict__ C_eff,
    unsigned long long M,
    int K,
    int N,
    double2 * __restrict__ S_out,
    unsigned int y_off)
{
    unsigned long long m = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    int n = (int)(blockIdx.y + y_off);
    if (n >= N) return;
    const double2 *col_c = C_eff + (unsigned long long)n * (unsigned long long)K;
    double re = 0.0;
    double im = 0.0;
    for (int k = 0; k < K; ++k) {
        double2 sv = S[(unsigned long long)k * M + m];
        double2 cv = col_c[k];
        re = fma(sv.x, cv.x, fma(-sv.y, cv.y, re));
        im = fma(sv.x, cv.y, fma(sv.y, cv.x, im));
    }
    S_out[(unsigned long long)n * M + m] = make_double2(re, im);
}

// ---------- Readout and adjoint gradient kernels ----------

extern "C" __global__ void spectral_trace_partials(
    const double2 * __restrict__ kets,
    unsigned long long total_amps,
    double * __restrict__ partials)
{
    double acc = 0.0;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < total_amps;
         i += stride)
    {
        double2 a = kets[i];
        acc = fma(a.x, a.x, fma(a.y, a.y, acc));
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

extern "C" __global__ void spectral_probabilities(
    const double2 * __restrict__ kets,
    unsigned long long dim,
    int r,
    double * __restrict__ probs)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dim) return;
    double acc = 0.0;
    for (int k = 0; k < r; ++k) {
        double2 a = kets[(unsigned long long)k * dim + idx];
        acc = fma(a.x, a.x, fma(a.y, a.y, acc));
    }
    probs[idx] = acc;
}

extern "C" __global__ void spectral_pauli_partials(
    const double2 * __restrict__ kets,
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
    unsigned long long xm = xmasks[m_idx];
    unsigned long long zm = zmasks[m_idx];
    int ny = num_ys[m_idx];

    double re_acc = 0.0;
    double im_acc = 0.0;
    unsigned long long stride = (unsigned long long)blocks_per_mask * blockDim.x;
    for (unsigned long long j = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         j < dim;
         j += stride)
    {
        unsigned long long i = j ^ xm;
        double sign = (__popcll(j & zm) & 1) ? -1.0 : 1.0;
        for (int k = 0; k < r; ++k) {
            const double2 *ket = kets + (unsigned long long)k * dim;
            double2 a = ket[j];
            double2 b = ket[i];
            double pr = fma(b.x, a.x, b.y * a.y);
            double pi = fma(b.x, a.y, -b.y * a.x);
            re_acc = fma(sign, pr, re_acc);
            im_acc = fma(sign, pi, im_acc);
        }
    }
    double2 sum = spectral_mul_i_pow(make_double2(re_acc, im_acc), ny);

    __shared__ double s_re[256];
    s_re[threadIdx.x] = sum.x;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) s_re[threadIdx.x] += s_re[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        partials[(unsigned long long)m_idx * blocks_per_mask + blockIdx.x] = s_re[0];
    }
}

extern "C" __global__ void spectral_build_lambda_and_value(
    const double2 * __restrict__ phi,
    double2 * __restrict__ lambda,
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
            const double2 *pk = phi + (unsigned long long)k * dim;
            double2 *lk = lambda + (unsigned long long)k * dim;
            double re = 0.0;
            double im = 0.0;
            for (int t = 0; t < num_terms; ++t) {
                unsigned long long j = i ^ xmasks[t];
                double sign = (__popcll(j & zmasks[t]) & 1) ? -1.0 : 1.0;
                double w = coeffs[t] * sign;
                double2 v = spectral_mul_i_pow(pk[j], num_ys[t]);
                re = fma(w, v.x, re);
                im = fma(w, v.y, im);
            }
            lk[i] = make_double2(re, im);
            double2 pi = pk[i];
            val_acc = fma(pi.x, re, fma(pi.y, im, val_acc));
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

extern "C" __global__ void spectral_accum_gen_grad(
    const double2 * __restrict__ phi,
    const double2 * __restrict__ lambda,
    unsigned long long dim,
    int r,
    unsigned long long xmask,
    unsigned long long zmask,
    int num_y,
    double * __restrict__ partials)
{
    double re_acc = 0.0;
    double im_acc = 0.0;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long j = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         j < dim;
         j += stride)
    {
        unsigned long long i = j ^ xmask;
        double sign = (__popcll(j & zmask) & 1) ? -1.0 : 1.0;
        for (int k = 0; k < r; ++k) {
            double2 a = phi[(unsigned long long)k * dim + j];
            double2 b = lambda[(unsigned long long)k * dim + i];
            double pr = fma(b.x, a.x, b.y * a.y);
            double pi = fma(b.x, a.y, -b.y * a.x);
            re_acc = fma(sign, pr, re_acc);
            im_acc = fma(sign, pi, im_acc);
        }
    }
    double2 sum = spectral_mul_i_pow(make_double2(re_acc, im_acc), num_y);

    __shared__ double s_im[256];
    s_im[threadIdx.x] = sum.y;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) s_im[threadIdx.x] += s_im[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) partials[blockIdx.x] = s_im[0];
}
