// Double-double Gram accumulation, column scaling, and bond expansion for the GPU
// super-site engine. Compiled after spectral.cu, whose residue packing it reads.

// Product of the 16 moduli in `OZAKI_MOD`, scaled by 2^-126, as a double-double.
#define SUPERSITE_M_HI 0x1.24579354eab85p-1
#define SUPERSITE_M_LO -0x1.40251f161a382p-56

struct SupersiteDd {
    double hi;
    double lo;
};

__device__ __forceinline__ SupersiteDd supersite_quick_two_sum(double a, double b) {
    SupersiteDd r;
    r.hi = a + b;
    r.lo = b - (r.hi - a);
    return r;
}

__device__ __forceinline__ SupersiteDd supersite_dd_add(SupersiteDd a, SupersiteDd b) {
    double s = a.hi + b.hi;
    double v = s - a.hi;
    double e = (a.hi - (s - v)) + (b.hi - v);
    double t = a.lo + b.lo;
    double w = t - a.lo;
    double f = (a.lo - (t - w)) + (b.lo - w);
    SupersiteDd r = supersite_quick_two_sum(s, e + t);
    return supersite_quick_two_sum(r.hi, r.lo + f);
}

// `(hi, lo)` is the signed fraction `x / M` in units of 2^-128. Returns `x * 2^scale_exp`.
__device__ __forceinline__ SupersiteDd supersite_crt128_to_dd(
    unsigned long long hi, unsigned long long lo, int scale_exp)
{
    bool neg = (hi >> 63) != 0ULL;
    if (neg) {
        lo = ~lo + 1ULL;
        hi = ~hi + (lo == 0ULL ? 1ULL : 0ULL);
    }
    double c2 = ldexp((double)(hi >> 21), 85);
    double c1 = ldexp((double)(((hi & 0x1FFFFFULL) << 21) | (lo >> 43)), 43);
    double c0 = (double)(lo & 0x7FFFFFFFFFFULL);
    SupersiteDd f = supersite_quick_two_sum(c2, c1);
    f = supersite_quick_two_sum(f.hi, f.lo + c0);
    double p = f.hi * SUPERSITE_M_HI;
    double e = fma(f.hi, SUPERSITE_M_HI, -p);
    e = fma(f.hi, SUPERSITE_M_LO, fma(f.lo, SUPERSITE_M_HI, e));
    SupersiteDd r = supersite_quick_two_sum(p, e);
    int ex = scale_exp + 126 - 128;
    double sign = neg ? -1.0 : 1.0;
    r.hi = sign * ldexp(r.hi, ex);
    r.lo = sign * ldexp(r.lo, ex);
    return r;
}

// Accumulate one residue chunk of `S^H S` into column-major `G` entries stored as
// `(re_hi, re_lo, im_hi, im_lo)`. A tripped `bad_flag` puts NaN in `G[0]`.
extern "C" __global__ void supersite_gram_crt_dd(
    const int * __restrict__ C_rr,
    const int * __restrict__ C_ii,
    const int * __restrict__ C_ri,
    int cols,
    int cols_pad,
    const int * __restrict__ col_exps,
    const unsigned int * __restrict__ bad_flag,
    double * __restrict__ G)
{
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int ucols = (unsigned int)cols;
    if (idx >= ucols * ucols) return;
    if (idx == 0U && *bad_flag != 0U) {
        G[0] = __longlong_as_double(0x7ff8000000000000LL);
        return;
    }
    unsigned int row = idx % ucols;
    unsigned int col = idx / ucols;
    int er = col_exps[row];
    int ec = col_exps[col];
    if (er == 0 || ec == 0) return;

    unsigned int pad = (unsigned int)cols_pad;
    unsigned int off_rc = col * pad + row;
    unsigned int off_cr = row * pad + col;
    unsigned long long sr_hi = 0ULL, sr_lo = 0ULL, si_hi = 0ULL, si_lo = 0ULL;
    #pragma unroll
    for (int s = 0; s < SPECTRAL_G16_MOD_COUNT; ++s) {
        unsigned int base = (unsigned int)s * pad * pad;
        long long c_re = (long long)C_rr[base + off_rc] + (long long)C_ii[base + off_rc];
        long long c_im = (long long)C_ri[base + off_rc] - (long long)C_ri[base + off_cr];
        spectral_g16_crt_accum128(sr_hi, sr_lo, c_re, s);
        spectral_g16_crt_accum128(si_hi, si_lo, c_im, s);
    }
    int scale_exp = (er - 1075) + (ec - 1075);
    double *g = G + 4ULL * idx;
    SupersiteDd re = { g[0], g[1] };
    re = supersite_dd_add(re, supersite_crt128_to_dd(sr_hi, sr_lo, scale_exp));
    g[0] = re.hi;
    g[1] = re.lo;
    if (row != col) {
        SupersiteDd im = { g[2], g[3] };
        im = supersite_dd_add(im, supersite_crt128_to_dd(si_hi, si_lo, scale_exp));
        g[2] = im.hi;
        g[3] = im.lo;
    }
}

// Multiply column `c` of every block by the power of two `scale[c]`.
extern "C" __global__ void supersite_scale_cols(
    double2 * __restrict__ S,
    unsigned long long rows,
    int cols,
    const double * __restrict__ scale,
    unsigned int y_off)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows) return;
    unsigned int slab = blockIdx.y + y_off;
    double f = scale[slab % (unsigned int)cols];
    double2 *p = S + (unsigned long long)slab * rows + i;
    double2 v = *p;
    *p = make_double2(v.x * f, v.y * f);
}

// Write output slab `y` as `op[map[y].y]` on qubit `q` applied to input slab `map[y].x`; a
// negative slab writes zeros and a negative op copies.
extern "C" __global__ void supersite_expand(
    const double2 * __restrict__ src,
    double2 * __restrict__ dst,
    unsigned long long dim,
    int q,
    const int2 * __restrict__ map,
    const double2 * __restrict__ ops,
    unsigned int y_off)
{
    unsigned long long m = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= (dim >> 1)) return;
    unsigned long long y = (unsigned long long)(blockIdx.y + y_off);
    int2 pick = map[y];
    unsigned long long i0 = insert_zero_bit_u64(m, q);
    unsigned long long i1 = i0 | (1ULL << q);
    double2 *d = dst + y * dim;
    if (pick.x < 0) {
        d[i0] = make_double2(0.0, 0.0);
        d[i1] = make_double2(0.0, 0.0);
        return;
    }
    const double2 *s = src + (unsigned long long)pick.x * dim;
    double2 a0 = s[i0];
    double2 a1 = s[i1];
    if (pick.y < 0) {
        d[i0] = a0;
        d[i1] = a1;
        return;
    }
    const double2 *u = ops + 4 * pick.y;
    d[i0] = make_double2(
        fma(u[0].x, a0.x, fma(-u[0].y, a0.y, fma(u[1].x, a1.x, -u[1].y * a1.y))),
        fma(u[0].x, a0.y, fma(u[0].y, a0.x, fma(u[1].x, a1.y, u[1].y * a1.x))));
    d[i1] = make_double2(
        fma(u[2].x, a0.x, fma(-u[2].y, a0.y, fma(u[3].x, a1.x, -u[3].y * a1.y))),
        fma(u[2].x, a0.y, fma(u[2].y, a0.x, fma(u[3].x, a1.y, u[3].y * a1.x))));
}
