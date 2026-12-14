
// Template constants substituted at device construction from the Rust constants.
#define TILE_Q          {{TILE_Q}}
#define TILE_SIZE       {{TILE_SIZE}}
#define BP_TABLE_SIZE   {{BP_TABLE_SIZE}}
#define BP_GROUP_SIZE   {{BP_GROUP_SIZE}}
#define BR_TABLE_SIZE   {{BR_TABLE_SIZE}}
#define BR_GROUP_SIZE   {{BR_GROUP_SIZE}}
#define DB_TABLE_SIZE   {{DB_TABLE_SIZE}}
#define DB_MAX_QUBITS   {{DB_MAX_QUBITS}}
#define BP_MAX_GROUPS   {{BP_MAX_GROUPS}}
#define PARAM_QUBITS    {{PARAM_QUBITS}}
#define BR_MAX_GROUPS   {{BR_MAX_GROUPS}}
#define DB_MAX_GROUPS   {{DB_MAX_GROUPS}}
#define QFT_TILE_Q      {{QFT_TILE_Q}}
#define MIX_TILE_Q      {{MIX_TILE_Q}}
#define MIX_BLOCK_LOG   {{MIX_BLOCK_LOG}}
#define MIX_MAX_OPS     {{MIX_MAX_OPS}}
#define MIX_MAX_COEFS   {{MIX_MAX_COEFS}}

// The fused 2q matrix travels in kernel parameter space: a pageable host to device
// copy synchronizes the stream before it starts, so uploading the matrix per gate
// serialized the host against every queued kernel. Entry m = a + ib is stored as
// (a, b - a, a + b), row-major. Layout mirrors `FusedMatArg`.
struct FusedMat { double v[48]; };
struct MonoScale { double v[8]; };
struct QubitList { int q[PARAM_QUBITS]; };
struct DiagList { double d[4 * PARAM_QUBITS]; int t[PARAM_QUBITS]; };
struct TileGates { double v[8 * TILE_Q]; unsigned long long qubits; unsigned long long targets; };
struct MixedOps { double c[MIX_MAX_COEFS]; unsigned int op[MIX_MAX_OPS]; unsigned char q[16]; int num_ops; };
struct UnitaryMeta { unsigned long long offsets[16]; int sorted[4]; int k; int _pad; };
struct RdmSubMeta { unsigned char sub[32]; unsigned char sorted[32]; int k; };

// ============================================================================
// Shared device helpers
// ============================================================================

__device__ __forceinline__ void apply2x2(double2 *state,
    unsigned long long i0, unsigned long long i1,
    double m00r, double m00i, double m01r, double m01i,
    double m10r, double m10i, double m11r, double m11i)
{
    double2 a = state[i0];
    double2 b = state[i1];
    state[i0].x = m00r*a.x - m00i*a.y + m01r*b.x - m01i*b.y;
    state[i0].y = m00r*a.y + m00i*a.x + m01r*b.y + m01i*b.x;
    state[i1].x = m10r*a.x - m10i*a.y + m11r*b.x - m11i*b.y;
    state[i1].y = m10r*a.y + m10i*a.x + m11r*b.y + m11i*b.x;
}

__device__ __forceinline__ void apply_phase(double2 *state, unsigned long long i, double pr, double pi)
{
    double2 a = state[i];
    state[i].x = pr*a.x - pi*a.y;
    state[i].y = pr*a.y + pi*a.x;
}

__device__ __forceinline__ double2 cmul(double2 a, double2 b)
{
    return make_double2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

__device__ __forceinline__ double2 mul_unit_axis(double2 v, int code)
{
    if (code == 0) return v;
    if (code == 1) return make_double2(-v.x, -v.y);
    if (code == 2) return make_double2(-v.y, v.x);
    return make_double2(v.y, -v.x);
}

__device__ __forceinline__ unsigned long long insert_zero_bit_u64(
    unsigned long long k, int bit)
{
    unsigned long long low = (1ULL << bit) - 1ULL;
    return ((k & ~low) << 1) | (k & low);
}

__device__ __forceinline__ unsigned long long insert_zero_bits_u8(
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

// ============================================================================
// Initialisation
// ============================================================================

extern "C" __global__ void set_initial_state(double2 *state) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        state[0] = make_double2(1.0, 0.0);
    }
}

// ============================================================================
// Single-qubit gate: generic 2x2
// ============================================================================
//
// Launch: 2^(n-1) threads. Each thread handles one (lo, hi) amplitude pair.

extern "C" __global__ void apply_gate_1q(
    double2 *state, unsigned long long pair_count, int target,
    double m00r, double m00i, double m01r, double m01i,
    double m10r, double m10i, double m11r, double m11i)
{
    unsigned long long k = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= pair_count) return;

    unsigned long long mask = (1ULL << target) - 1;
    unsigned long long i0 = ((k & ~mask) << 1) | (k & mask);
    unsigned long long i1 = i0 | (1ULL << target);

    apply2x2(state, i0, i1, m00r, m00i, m01r, m01i, m10r, m10i, m11r, m11i);
}

// Diagonal 2x2 specialisation.
// state[i0] *= d0, state[i1] *= d1, no cross terms.

extern "C" __global__ void apply_diagonal_1q(
    double2 *state, unsigned long long pair_count, int target,
    double d0r, double d0i, double d1r, double d1i)
{
    unsigned long long k = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= pair_count) return;

    unsigned long long mask = (1ULL << target) - 1;
    unsigned long long i0 = ((k & ~mask) << 1) | (k & mask);
    unsigned long long i1 = i0 | (1ULL << target);

    apply_phase(state, i0, d0r, d0i);
    apply_phase(state, i1, d1r, d1i);
}

// ============================================================================
// Two-qubit gates (CX / CZ / SWAP)
// ============================================================================
//
// All take `pair_count = 2^(n-2)` threads. Each thread computes a compressed index
// and expands via chained insert_zero_bit (q0, q1 in either order).

__device__ __forceinline__ unsigned long long expand_2q(unsigned long long k, int q0, int q1) {
    int lo_q = q0 < q1 ? q0 : q1;
    int hi_q = q0 < q1 ? q1 : q0;
    unsigned long long lo_mask = (1ULL << lo_q) - 1;
    unsigned long long lo = k & lo_mask;
    unsigned long long mid_hi = k >> lo_q;
    mid_hi = (mid_hi << 1);                                 // insert 0 at lo_q
    unsigned long long base = (mid_hi << lo_q) | lo;        // reassemble with gap at lo_q
    // second insertion at hi_q (already accounts for +1 shift from first)
    unsigned long long hi_mask = (1ULL << hi_q) - 1;
    unsigned long long low = base & hi_mask;
    unsigned long long high = base >> hi_q;
    return (high << (hi_q + 1)) | low;
}

extern "C" __global__ void apply_cx(
    double2 *state, unsigned long long pair_count, int control, int target)
{
    unsigned long long k = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= pair_count) return;
    unsigned long long idx = expand_2q(k, control, target);
    unsigned long long i0 = idx | (1ULL << control);
    unsigned long long i1 = i0 | (1ULL << target);
    double2 tmp = state[i0];
    state[i0] = state[i1];
    state[i1] = tmp;
}

extern "C" __global__ void apply_cz(
    double2 *state, unsigned long long pair_count, int q0, int q1)
{
    unsigned long long k = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= pair_count) return;
    unsigned long long idx = expand_2q(k, q0, q1);
    unsigned long long i = idx | (1ULL << q0) | (1ULL << q1);
    state[i].x = -state[i].x;
    state[i].y = -state[i].y;
}

extern "C" __global__ void apply_swap(
    double2 *state, unsigned long long pair_count, int q0, int q1)
{
    unsigned long long k = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= pair_count) return;
    unsigned long long idx = expand_2q(k, q0, q1);
    unsigned long long i01 = idx | (1ULL << q0);
    unsigned long long i10 = idx | (1ULL << q1);
    double2 tmp = state[i01];
    state[i01] = state[i10];
    state[i10] = tmp;
}

// Multi-qubit Pauli rotation exp(-i * theta/2 * P).
// When pivot < 0 (Z-only, xmask == 0), count == 2^n and each thread applies
// the parity phase. Otherwise count == 2^(n-1), pivot is the lowest set bit
// of xmask, and axis_code encodes i^{(num_y + 3) % 4} for mul_unit_axis.
extern "C" __global__ void apply_pauli_rot(
    double2 * __restrict__ state,
    unsigned long long count,
    int pivot,
    unsigned long long xmask,
    unsigned long long zmask,
    int axis_code,
    double cs,
    double sn)
{
    unsigned long long m = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= count) return;
    if (pivot < 0) {
        double si = (__popcll(m & zmask) & 1) ? sn : -sn;
        double2 a = state[m];
        state[m] = make_double2(fma(cs, a.x, -si * a.y), fma(cs, a.y, si * a.x));
        return;
    }
    unsigned long long i = insert_zero_bit_u64(m, pivot);
    unsigned long long j = i ^ xmask;
    double2 ai = state[i];
    double2 aj = state[j];
    double si = (__popcll(j & zmask) & 1) ? -sn : sn;
    double sj = (__popcll(i & zmask) & 1) ? -sn : sn;
    double2 tj = mul_unit_axis(aj, axis_code);
    double2 ti = mul_unit_axis(ai, axis_code);
    state[i] = make_double2(fma(cs, ai.x, si * tj.x), fma(cs, ai.y, si * tj.y));
    state[j] = make_double2(fma(cs, aj.x, sj * ti.x), fma(cs, aj.y, sj * ti.y));
}

// Parity-dependent phase (Rzz and DiagEntry::Parity2q).
// state[i] *= same when ((i>>q0) ^ (i>>q1)) & 1 == 0, else state[i] *= diff.
// Launch over 2^n threads.

extern "C" __global__ void apply_parity_phase(
    double2 *state, unsigned long long dim, int q0, int q1,
    double same_r, double same_i, double diff_r, double diff_i)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    unsigned long long parity = ((i >> q0) ^ (i >> q1)) & 1ULL;
    double pr = parity ? diff_r : same_r;
    double pi = parity ? diff_i : same_i;
    apply_phase(state, i, pr, pi);
}

// ============================================================================
// Controlled-unitary gates
// ============================================================================

extern "C" __global__ void apply_cu(
    double2 *state, unsigned long long pair_count, int control, int target,
    double m00r, double m00i, double m01r, double m01i,
    double m10r, double m10i, double m11r, double m11i)
{
    unsigned long long k = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= pair_count) return;
    unsigned long long idx = expand_2q(k, control, target);
    unsigned long long i0 = idx | (1ULL << control);
    unsigned long long i1 = i0 | (1ULL << target);

    apply2x2(state, i0, i1, m00r, m00i, m01r, m01i, m10r, m10i, m11r, m11i);
}

// Controlled-phase optimisation: state[both_set] *= phase.
// Launch over pair_count = 2^(n-2) threads. Only acts on ctrl=1, tgt=1.

extern "C" __global__ void apply_cu_phase(
    double2 *state, unsigned long long pair_count, int control, int target,
    double pr, double pi)
{
    unsigned long long k = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= pair_count) return;
    unsigned long long idx = expand_2q(k, control, target);
    unsigned long long i = idx | (1ULL << control) | (1ULL << target);
    apply_phase(state, i, pr, pi);
}

// Insert a zero bit at each of the `count` ascending positions in `sorted`.
__device__ __forceinline__ unsigned long long insert_zero_bits(
    unsigned long long idx, const int *sorted, int count)
{
    for (int i = 0; i < count; ++i) {
        int bit = sorted[i];
        unsigned long long mask_lo = (1ULL << bit) - 1;
        unsigned long long lo = idx & mask_lo;
        unsigned long long hi = idx >> bit;
        idx = (hi << (bit + 1)) | lo;
    }
    return idx;
}

// Multi-controlled unitary. `sorted` contains all controls + target, sorted ascending.
// `num_sorted = num_controls + 1`. `ctrl_mask` has bits set at control positions only;
// `tgt_mask = 1 << target`.
// Launch over 2^(n - num_sorted) threads.

extern "C" __global__ void apply_mcu(
    double2 *state, unsigned long long iter_count,
    QubitList sorted, int num_sorted,
    unsigned long long ctrl_mask, unsigned long long tgt_mask,
    double m00r, double m00i, double m01r, double m01i,
    double m10r, double m10i, double m11r, double m11i)
{
    unsigned long long k = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= iter_count) return;
    unsigned long long idx = insert_zero_bits(k, sorted.q, num_sorted);
    unsigned long long i0 = idx | ctrl_mask;
    unsigned long long i1 = i0 | tgt_mask;

    apply2x2(state, i0, i1, m00r, m00i, m01r, m01i, m10r, m10i, m11r, m11i);
}

extern "C" __global__ void apply_mcu_phase(
    double2 *state, unsigned long long iter_count,
    QubitList sorted, int num_sorted,
    unsigned long long all_mask,
    double pr, double pi)
{
    unsigned long long k = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= iter_count) return;
    unsigned long long idx = insert_zero_bits(k, sorted.q, num_sorted);
    unsigned long long i = idx | all_mask;
    apply_phase(state, i, pr, pi);
}

// Dense k-qubit unitary (1 <= k <= 4, dim <= 16). Each thread handles one
// base index across the remaining n - k qubits; offsets[0..dim] carry the
// target bit pattern with targets[0] as the high bit of the matrix index.
extern "C" __global__ void apply_unitary_nq(
    double2 *state, unsigned long long iter_count,
    UnitaryMeta meta, const double2 *mat)
{
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= iter_count) return;
    int k = meta.k;
    int dim = 1 << k;
    unsigned long long base = insert_zero_bits(tid, meta.sorted, k);
    double2 in[16];
    for (int c = 0; c < dim; ++c) {
        in[c] = state[base | meta.offsets[c]];
    }
    for (int r = 0; r < dim; ++r) {
        double ar = 0.0;
        double ai = 0.0;
        const double2 *row = mat + r * dim;
        for (int c = 0; c < dim; ++c) {
            double2 m = row[c];
            double2 a = in[c];
            ar = fma(m.x, a.x, ar);
            ar = fma(-m.y, a.y, ar);
            ai = fma(m.x, a.y, ai);
            ai = fma(m.y, a.x, ai);
        }
        state[base | meta.offsets[r]] = make_double2(ar, ai);
    }
}

// ============================================================================
// Fused 2q: generic 4x4 matrix.
// Launch over pair_count = 2^(n-2) threads; each processes one 4-element group.
// ============================================================================
//
// Each complex product m * x is three multiply-adds in the Gauss form,
// re = a (x + y) - y (a + b) and im = a (x + y) + x (b - a), accumulated per row in
// three independent chains against x + y, x and y. The row costs 12 FMAs and two adds
// where `acc += a*x - b*y` compiles to a multiply, an FMA and an add per component,
// so the group issues 60 FP64 operations instead of 96. The multiply is FP64-issue
// bound on reduced-rate parts (2.33 ms at 24 qubits on a GTX 1080 Ti, against 1.53 ms
// for a pure 4-load 4-store sweep) and lands on the sweep floor in this form.

extern "C" __global__ void apply_fused_2q(
    double2 *state, unsigned long long pair_count, int q0, int q1,
    FusedMat mat)
{
    unsigned long long k = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= pair_count) return;
    unsigned long long idx = expand_2q(k, q0, q1);

    // Basis b = (q0_bit << 1) | q1_bit, as the CPU PreparedGate2q::apply_full.
    unsigned long long indices[4] = {
        idx, idx | (1ULL << q1), idx | (1ULL << q0), idx | (1ULL << q0) | (1ULL << q1)};
    double2 in[4];
    double sum[4];
    #pragma unroll
    for (int col = 0; col < 4; ++col) {
        in[col] = state[indices[col]];
        sum[col] = in[col].x + in[col].y;
    }

    #pragma unroll
    for (int row = 0; row < 4; ++row) {
        double k1 = 0.0, k2 = 0.0, k3 = 0.0;
        #pragma unroll
        for (int col = 0; col < 4; ++col) {
            const double *e = &mat.v[3 * (row * 4 + col)];
            k1 = fma(e[0], sum[col], k1);
            k2 = fma(e[1], in[col].x, k2);
            k3 = fma(e[2], in[col].y, k3);
        }
        state[indices[row]] = make_double2(k1 - k3, k1 + k2);
    }
}

// Monomial 4x4 in the apply_fused_2q basis: row r takes the amplitude of basis state
// `(src >> 2r) & 3` times scale r. Every source is read before any row is written.

extern "C" __global__ void apply_monomial_2q(
    double2 *state, unsigned long long pair_count, int q0, int q1,
    MonoScale scale, unsigned int src)
{
    unsigned long long k = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= pair_count) return;
    unsigned long long idx = expand_2q(k, q0, q1);
    unsigned long long b0 = 1ULL << q0;
    unsigned long long b1 = 1ULL << q1;

    double2 in[4];
    #pragma unroll
    for (int row = 0; row < 4; ++row) {
        unsigned int c = (src >> (2 * row)) & 3u;
        in[row] = state[idx | ((c & 2u) ? b0 : 0ULL) | ((c & 1u) ? b1 : 0ULL)];
    }
    #pragma unroll
    for (int row = 0; row < 4; ++row) {
        unsigned long long i = idx | ((row & 2) ? b0 : 0ULL) | ((row & 1) ? b1 : 0ULL);
        state[i] = cmul(make_double2(scale.v[2 * row], scale.v[2 * row + 1]), in[row]);
    }
}

// ============================================================================
// QftBlock: DIF FFT passes over the field of `num` qubits starting at `start`
// ============================================================================
//
// A field index is x = (high | r << lo | L) for the stages lo .. lo + bits of one pass,
// where L < 2^lo. A block gathers 2^bits rows of 2^row_log consecutive amplitudes each,
// row r at stride 2^(start + lo), and runs the pass's stages in shared memory on the
// plain per-stride twiddles. The L-dependent part of every twiddle collects into one
// phase exp(2 pi i L rev(r) / 2^(lo + bits)) on output row r, read as the product of the
// three staged tables at `phases` (low table scaled by 2^(-bits/2)). With lo = 0, L is
// zero and only the scale applies.

__device__ __forceinline__ double2 qft_phase(
    const double2 * __restrict__ low, unsigned long long x, int low_bits, int mid_bits)
{
    const double2 *mid = low + (1 << low_bits);
    const double2 *high = mid + (1 << mid_bits);
    double2 p = cmul(__ldg(&low[x & ((1ULL << low_bits) - 1ULL)]),
                     __ldg(&mid[(x >> low_bits) & ((1ULL << mid_bits) - 1ULL)]));
    return cmul(p, __ldg(&high[x >> (low_bits + mid_bits)]));
}

extern "C" __global__ void qft_dif_pass(
    double2 *state, int abs_lo, int bits, int row_log, int start,
    const double2 * __restrict__ twiddles,
    const double2 * __restrict__ phases, int low_bits, int mid_bits, double scale)
{
    __shared__ double2 qft_tile[1 << QFT_TILE_Q];
    const int size = 1 << (bits + row_log);
    const int row_mask = (1 << row_log) - 1;
    const int col_blocks_log = abs_lo - row_log;
    unsigned long long g = blockIdx.x;
    unsigned long long col0 = (g & ((1ULL << col_blocks_log) - 1ULL)) << row_log;
    unsigned long long base = ((g >> col_blocks_log) << (abs_lo + bits)) + col0;

    for (int t = threadIdx.x; t < size; t += blockDim.x) {
        qft_tile[t] = state[base + ((unsigned long long)(t >> row_log) << abs_lo) + (t & row_mask)];
    }
    __syncthreads();

    for (int u = bits - 1; u >= 0; --u) {
        const int sh = u + row_log;
        const int low_mask = (1 << sh) - 1;
        const int k_mask = (1 << u) - 1;
        for (int p = threadIdx.x; p < (size >> 1); p += blockDim.x) {
            int t0 = ((p & ~low_mask) << 1) | (p & low_mask);
            int t1 = t0 | (1 << sh);
            double2 w = __ldg(&twiddles[(1 << u) + ((t0 >> row_log) & k_mask)]);
            double2 a = qft_tile[t0];
            double2 b = qft_tile[t1];
            qft_tile[t0] = make_double2(a.x + b.x, a.y + b.y);
            qft_tile[t1] = cmul(make_double2(a.x - b.x, a.y - b.y), w);
        }
        __syncthreads();
    }

    for (int t = threadIdx.x; t < size; t += blockDim.x) {
        int r = t >> row_log;
        double2 v = qft_tile[t];
        if (phases) {
            unsigned long long l = (col0 + (t & row_mask)) >> start;
            unsigned long long rev = __brev((unsigned int)r) >> (32 - bits);
            v = cmul(v, qft_phase(phases, l * rev, low_bits, mid_bits));
        } else {
            v.x *= scale;
            v.y *= scale;
        }
        state[base + ((unsigned long long)r << abs_lo) + (t & row_mask)] = v;
    }
}

// Reverse the `num` field bits at `start` of every index: one thread per index, the
// lower of each pair swaps.
extern "C" __global__ void qft_bit_reverse(
    double2 *state, unsigned long long dim, int start, int num)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    unsigned long long x = (i >> start) & ((1ULL << num) - 1ULL);
    unsigned long long xr = __brevll(x) >> (64 - num);
    if (x >= xr) return;
    unsigned long long j = i ^ ((x ^ xr) << start);
    double2 tmp = state[i];
    state[i] = state[j];
    state[j] = tmp;
}

// Field at bit 0, num >= 10: x = (a << (num - 5)) | (m << 5) | c reverses to
// (rev5(c), rev(m), rev5(a)). A 32 x 8 block loads the 32 x 32 tiles of m and rev(m)
// with coalesced rows and writes each into the other transposed, so stores stay
// coalesced too. The block of the larger middle exits.
extern "C" __global__ void qft_bit_reverse_tiled(double2 *state, int num)
{
    __shared__ double2 tile_a[32][33];
    __shared__ double2 tile_b[32][33];
    const int mid_bits = num - 10;
    unsigned long long m = (unsigned long long)blockIdx.x & ((1ULL << mid_bits) - 1ULL);
    unsigned long long mr = mid_bits ? (__brevll(m) >> (64 - mid_bits)) : 0ULL;
    if (m > mr) return;
    unsigned long long hb = ((unsigned long long)blockIdx.x >> mid_bits) << num;
    const int c = threadIdx.x;
    for (int a = threadIdx.y; a < 32; a += blockDim.y) {
        unsigned long long row = hb | ((unsigned long long)a << (num - 5));
        tile_a[a][c] = state[row | (m << 5) | c];
        tile_b[a][c] = state[row | (mr << 5) | c];
    }
    __syncthreads();
    const int rc = __brev((unsigned int)c) >> 27;
    for (int a = threadIdx.y; a < 32; a += blockDim.y) {
        const int ra = __brev((unsigned int)a) >> 27;
        unsigned long long row = hb | ((unsigned long long)a << (num - 5));
        state[row | (mr << 5) | c] = tile_a[rc][ra];
        state[row | (m << 5) | c] = tile_b[rc][ra];
    }
}

// ============================================================================
// Measurement
// ============================================================================
//
// measure_prob_one: per-block reduction of sum(|amp|^2) over elements where qubit bit is 1.
// Each block reduces 2*BLOCK_SIZE elements (using shared memory) into out_partials, which
// measure_prob_one_finalize then sums on the device.

// One block's share of measure_prob_one, left in sdata[0].
__device__ __forceinline__ void prob_one_block(
    const double2 *state, unsigned long long dim, int qubit, double *sdata)
{
    unsigned long long tid = threadIdx.x;
    unsigned long long i = (unsigned long long)blockIdx.x * (blockDim.x * 2) + tid;
    double s = 0.0;
    if (i < dim && ((i >> qubit) & 1ULL)) {
        double2 a = state[i];
        s += a.x*a.x + a.y*a.y;
    }
    unsigned long long i2 = i + blockDim.x;
    if (i2 < dim && ((i2 >> qubit) & 1ULL)) {
        double2 a = state[i2];
        s += a.x*a.x + a.y*a.y;
    }
    sdata[tid] = s;
    __syncthreads();
    for (unsigned long long stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) sdata[tid] += sdata[tid + stride];
        __syncthreads();
    }
}

extern "C" __global__ void measure_prob_one(
    const double2 *state, unsigned long long dim, int qubit, double *out_partials)
{
    extern __shared__ double sdata[];
    prob_one_block(state, dim, qubit, sdata);
    if (threadIdx.x == 0) out_partials[blockIdx.x] = sdata[0];
}

// Single-block reduction over `partials` (length `count`) into a single f64
// at `result[0]`. Caller launches with a single block of `blockDim.x` threads;
// each thread loops with stride `blockDim.x` over `partials` to accumulate.
// Replaces a num_blocks-element D2H plus a host sum with one 8-byte D2H.
__device__ __forceinline__ double sum_partials(
    const double *partials, unsigned int count, double *sdata)
{
    unsigned int tid = threadIdx.x;
    double s = 0.0;
    for (unsigned int i = tid; i < count; i += blockDim.x) {
        s += __ldcg(partials + i);
    }
    sdata[tid] = s;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) sdata[tid] += sdata[tid + stride];
        __syncthreads();
    }
    return sdata[0];
}

extern "C" __global__ void measure_prob_one_finalize(
    const double *partials, unsigned int count, double *result)
{
    extern __shared__ double sdata[];
    double s = sum_partials(partials, count, sdata);
    if (threadIdx.x == 0) result[0] = s;
}

// measure_decide: the host's measurement step on the device. log[0] holds the pending
// norm; the outcome goes to log[1 + slot] as 0.0 or 1.0 and the updated norm back to
// log[0]. Each operation is rounded as the host rounds it (no contraction), so the
// outcome and norm match a host decision on the same reduction bit for bit.
extern "C" __global__ void measure_decide(
    const double *partials, unsigned int count, double *log, int slot, double u,
    double clamp_min)
{
    extern __shared__ double sdata[];
    double p_raw = sum_partials(partials, count, sdata);
    if (threadIdx.x != 0) return;
    double norm = log[0];
    if (norm > 1e32) norm = 1.0;
    double prob = __dmul_rn(p_raw, __dmul_rn(norm, norm));
    prob = prob < 0.0 ? 0.0 : (prob > 1.0 ? 1.0 : prob);
    int outcome = u < prob;
    double p_out = outcome ? prob : __dsub_rn(1.0, prob);
    p_out = p_out < clamp_min ? clamp_min : (p_out > 1.0 ? 1.0 : p_out);
    log[0] = __dmul_rn(norm, __ddiv_rn(1.0, __dsqrt_rn(p_out)));
    log[1 + slot] = outcome ? 1.0 : 0.0;
}

// rdm_qubit: per-block reduction of the four 1q reduced-density-matrix sums over
// amplitude pairs (i0, i1 = i0 | 1<<qubit): sum |a0|^2, sum |a1|^2, and sum
// a1 * conj(a0) (re, im). Pair index p maps to i0 by inserting a zero bit at
// `qubit`. Each block reduces 2*BLOCK_SIZE pairs into out_partials[4*blockIdx..].
// Shared memory holds four blockDim.x columns.

// One block's share of rdm_qubit, left in the column heads sdata[0], sdata[blockDim.x],
// sdata[2 * blockDim.x] and sdata[3 * blockDim.x].
__device__ __forceinline__ void rdm_block(
    const double2 *state, unsigned long long pairs, int qubit, double *sdata)
{
    double *s0 = sdata;
    double *s1 = sdata + blockDim.x;
    double *sr = sdata + 2 * blockDim.x;
    double *si = sdata + 3 * blockDim.x;
    unsigned long long tid = threadIdx.x;
    unsigned long long low_mask = (1ULL << qubit) - 1ULL;
    double p0 = 0.0, p1 = 0.0, rr = 0.0, ri = 0.0;
    unsigned long long p = (unsigned long long)blockIdx.x * (blockDim.x * 2) + tid;
    for (int rep = 0; rep < 2; ++rep) {
        if (p < pairs) {
            unsigned long long i0 = ((p & ~low_mask) << 1) | (p & low_mask);
            double2 a0 = state[i0];
            double2 a1 = state[i0 | (1ULL << qubit)];
            p0 += a0.x*a0.x + a0.y*a0.y;
            p1 += a1.x*a1.x + a1.y*a1.y;
            rr += a1.x*a0.x + a1.y*a0.y;
            ri += a1.y*a0.x - a1.x*a0.y;
        }
        p += blockDim.x;
    }
    s0[tid] = p0; s1[tid] = p1; sr[tid] = rr; si[tid] = ri;
    __syncthreads();
    for (unsigned long long stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s0[tid] += s0[tid + stride];
            s1[tid] += s1[tid + stride];
            sr[tid] += sr[tid + stride];
            si[tid] += si[tid + stride];
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void rdm_write_partials(double *out_partials, const double *sdata)
{
    if (threadIdx.x == 0) {
        out_partials[4 * blockIdx.x + 0] = sdata[0];
        out_partials[4 * blockIdx.x + 1] = sdata[blockDim.x];
        out_partials[4 * blockIdx.x + 2] = sdata[2 * blockDim.x];
        out_partials[4 * blockIdx.x + 3] = sdata[3 * blockDim.x];
    }
}

extern "C" __global__ void rdm_qubit(
    const double2 *state, unsigned long long pairs, int qubit, double *out_partials)
{
    extern __shared__ double sdata[];
    rdm_block(state, pairs, qubit, sdata);
    rdm_write_partials(out_partials, sdata);
}

// Single-block reduction of the four-column partials (length 4*count) into the column
// heads sdata[0], sdata[blockDim.x], sdata[2 * blockDim.x] and sdata[3 * blockDim.x].
__device__ __forceinline__ void sum_partials4(
    const double *partials, unsigned int count, double *sdata)
{
    double *s0 = sdata;
    double *s1 = sdata + blockDim.x;
    double *sr = sdata + 2 * blockDim.x;
    double *si = sdata + 3 * blockDim.x;
    unsigned int tid = threadIdx.x;
    double p0 = 0.0, p1 = 0.0, rr = 0.0, ri = 0.0;
    for (unsigned int i = tid; i < count; i += blockDim.x) {
        p0 += __ldcg(partials + 4 * i + 0);
        p1 += __ldcg(partials + 4 * i + 1);
        rr += __ldcg(partials + 4 * i + 2);
        ri += __ldcg(partials + 4 * i + 3);
    }
    s0[tid] = p0; s1[tid] = p1; sr[tid] = rr; si[tid] = ri;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s0[tid] += s0[tid + stride];
            s1[tid] += s1[tid + stride];
            sr[tid] += sr[tid + stride];
            si[tid] += si[tid + stride];
        }
        __syncthreads();
    }
}

// rdm_qubit_finalize: sum_partials4 into result[0..4]. Same shape as
// measure_prob_one_finalize; replaces a 4*num_blocks-element D2H plus a host sum with
// one 32-byte D2H.
extern "C" __global__ void rdm_qubit_finalize(
    const double *partials, unsigned int count, double *result)
{
    extern __shared__ double sdata[];
    sum_partials4(partials, count, sdata);
    if (threadIdx.x == 0) {
        result[0] = sdata[0];
        result[1] = sdata[blockDim.x];
        result[2] = sdata[2 * blockDim.x];
        result[3] = sdata[3 * blockDim.x];
    }
}

// Two-qubit reduced density matrix over (q0, q1), basis t = 2*bit(q0) + bit(q1).
// Packs 16 real accumulators per block: the 4 diagonal norms followed by the 6
// lower-triangle entries (1,0), (2,0), (2,1), (3,0), (3,1), (3,2) as re/im pairs.
extern "C" __global__ void rdm_2q(
    const double2 *state, unsigned long long groups, int q0, int q1, double *out_partials)
{
    __shared__ double warp_sums[16][32];
    double acc[16];
#pragma unroll
    for (int m = 0; m < 16; ++m) {
        acc[m] = 0.0;
    }
    unsigned long long m0 = 1ULL << q0;
    unsigned long long m1 = 1ULL << q1;
    unsigned long long m01 = m0 | m1;
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long g = tid; g < groups; g += stride) {
        unsigned long long base = expand_2q(g, q0, q1);
        double2 a0 = state[base];
        double2 a1 = state[base | m1];
        double2 a2 = state[base | m0];
        double2 a3 = state[base | m01];
        acc[0]  += a0.x * a0.x + a0.y * a0.y;
        acc[1]  += a1.x * a1.x + a1.y * a1.y;
        acc[2]  += a2.x * a2.x + a2.y * a2.y;
        acc[3]  += a3.x * a3.x + a3.y * a3.y;
        acc[4]  += a1.x * a0.x + a1.y * a0.y;
        acc[5]  += a1.y * a0.x - a1.x * a0.y;
        acc[6]  += a2.x * a0.x + a2.y * a0.y;
        acc[7]  += a2.y * a0.x - a2.x * a0.y;
        acc[8]  += a2.x * a1.x + a2.y * a1.y;
        acc[9]  += a2.y * a1.x - a2.x * a1.y;
        acc[10] += a3.x * a0.x + a3.y * a0.y;
        acc[11] += a3.y * a0.x - a3.x * a0.y;
        acc[12] += a3.x * a1.x + a3.y * a1.y;
        acc[13] += a3.y * a1.x - a3.x * a1.y;
        acc[14] += a3.x * a2.x + a3.y * a2.y;
        acc[15] += a3.y * a2.x - a3.x * a2.y;
    }
    unsigned int lane = threadIdx.x & 31;
    unsigned int warp = threadIdx.x >> 5;
#pragma unroll
    for (int m = 0; m < 16; ++m) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc[m] += __shfl_down_sync(0xffffffffu, acc[m], offset);
        }
        if (lane == 0) {
            warp_sums[m][warp] = acc[m];
        }
    }
    __syncthreads();
    if (warp == 0) {
        unsigned int num_warps = blockDim.x >> 5;
#pragma unroll
        for (int m = 0; m < 16; ++m) {
            double v = lane < num_warps ? warp_sums[m][lane] : 0.0;
            for (int offset = 16; offset > 0; offset >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, offset);
            }
            if (lane == 0) {
                out_partials[16ULL * blockIdx.x + m] = v;
            }
        }
    }
}

extern "C" __global__ void rdm_2q_finalize(
    const double *partials, unsigned int count, double *result)
{
    __shared__ double warp_sums[16][32];
    double acc[16];
#pragma unroll
    for (int m = 0; m < 16; ++m) {
        acc[m] = 0.0;
    }
    for (unsigned int i = threadIdx.x; i < count; i += blockDim.x) {
        const double *row = partials + 16ULL * i;
#pragma unroll
        for (int m = 0; m < 16; ++m) {
            acc[m] += __ldcg(row + m);
        }
    }
    unsigned int lane = threadIdx.x & 31;
    unsigned int warp = threadIdx.x >> 5;
#pragma unroll
    for (int m = 0; m < 16; ++m) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc[m] += __shfl_down_sync(0xffffffffu, acc[m], offset);
        }
        if (lane == 0) {
            warp_sums[m][warp] = acc[m];
        }
    }
    __syncthreads();
    if (warp == 0) {
        unsigned int num_warps = blockDim.x >> 5;
#pragma unroll
        for (int m = 0; m < 16; ++m) {
            double v = lane < num_warps ? warp_sums[m][lane] : 0.0;
            for (int offset = 16; offset > 0; offset >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, offset);
            }
            if (lane == 0) {
                result[m] = v;
            }
        }
    }
}

// General k-qubit (k >= 3) reduced density matrix over `meta.sub[0..meta.k]`,
// where bit i of row/col index t maps to qubit meta.sub[i] (LSB = sub[0]).
// Each block computes an 8x8 lower-triangle tile (r_tile >= c_tile) over a
// strided slice of the 2^(n-k) environment indices. When num_splits == 1, the
// block writes the Hermitian result directly to `out`; otherwise it writes
// split partials for `rdm_nq_finalize`.
__device__ __forceinline__ void rdm_tile_coords(
    unsigned int tile_idx, unsigned int *r_tile_out, unsigned int *c_tile_out)
{
    unsigned int r = (unsigned int)((sqrt(8.0 * (double)tile_idx + 1.0) - 1.0) * 0.5);
    while ((unsigned long long)(r + 1u) * (r + 2u) / 2ULL <= (unsigned long long)tile_idx) ++r;
    while ((unsigned long long)r * (r + 1u) / 2ULL > (unsigned long long)tile_idx) --r;
    *r_tile_out = r;
    *c_tile_out = tile_idx - (r * (r + 1u)) / 2u;
}

extern "C" __global__ void rdm_nq_tile(
    const double2 * __restrict__ state,
    unsigned long long groups,
    RdmSubMeta meta,
    unsigned int tiles_per_side,
    unsigned int num_tiles,
    unsigned int num_splits,
    double2 * __restrict__ out)
{
    __shared__ unsigned long long off_r[8];
    __shared__ unsigned long long off_c[8];
    __shared__ unsigned long long base_s[32];
    __shared__ double2 sa[8][33];
    __shared__ double2 sb[8][33];

    const unsigned int tid = threadIdx.x;
    const unsigned int tile_idx = blockIdx.x;
    const unsigned int split_idx = blockIdx.y;
    unsigned int r_tile = 0u, c_tile = 0u;
    rdm_tile_coords(tile_idx, &r_tile, &c_tile);
    const unsigned int r_base = r_tile * 8u;
    const unsigned int c_base = c_tile * 8u;

    if (tid < 8u) {
        unsigned int r_idx = r_base + tid;
        unsigned int c_idx = c_base + tid;
        unsigned long long or_v = 0ULL;
        unsigned long long oc_v = 0ULL;
        for (int i = 0; i < meta.k; ++i) {
            unsigned long long bit = 1ULL << meta.sub[i];
            if ((r_idx >> i) & 1u) or_v |= bit;
            if ((c_idx >> i) & 1u) oc_v |= bit;
        }
        off_r[tid] = or_v;
        off_c[tid] = oc_v;
    }
    __syncthreads();

    const unsigned int pair = tid >> 2;
    const unsigned int dr = pair >> 3;
    const unsigned int dc = pair & 7u;
    const unsigned int lane = tid & 3u;
    const unsigned int ldr = tid >> 5;
    const unsigned int lde = tid & 31u;

    double2 acc = make_double2(0.0, 0.0);
    const unsigned long long e_start = (unsigned long long)split_idx * 32ULL;
    const unsigned long long e_stride = (unsigned long long)num_splits * 32ULL;

    for (unsigned long long e_base = e_start; e_base < groups; e_base += e_stride) {
        if (tid < 32u) {
            unsigned long long e = e_base + tid;
            base_s[tid] = (e < groups) ? insert_zero_bits_u8(e, meta.sorted, meta.k) : 0ULL;
        }
        __syncthreads();

        unsigned long long e = e_base + lde;
        if (e < groups) {
            unsigned long long b = base_s[lde];
            sa[ldr][lde] = state[b | off_r[ldr]];
            if (r_tile != c_tile) {
                sb[ldr][lde] = state[b | off_c[ldr]];
            }
        } else {
            sa[ldr][lde] = make_double2(0.0, 0.0);
            if (r_tile != c_tile) {
                sb[ldr][lde] = make_double2(0.0, 0.0);
            }
        }
        __syncthreads();

        if (r_tile == c_tile) {
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                int de = (s << 2) | (int)lane;
                double2 x = sa[dr][de];
                double2 y = sa[dc][de];
                acc.x = fma(x.x, y.x, fma(x.y, y.y, acc.x));
                acc.y = fma(x.y, y.x, fma(-x.x, y.y, acc.y));
            }
        } else {
            #pragma unroll
            for (int s = 0; s < 8; ++s) {
                int de = (s << 2) | (int)lane;
                double2 x = sa[dr][de];
                double2 y = sb[dc][de];
                acc.x = fma(x.x, y.x, fma(x.y, y.y, acc.x));
                acc.y = fma(x.y, y.x, fma(-x.x, y.y, acc.y));
            }
        }
        __syncthreads();
    }

    acc.x += __shfl_down_sync(0xffffffffu, acc.x, 2);
    acc.y += __shfl_down_sync(0xffffffffu, acc.y, 2);
    acc.x += __shfl_down_sync(0xffffffffu, acc.x, 1);
    acc.y += __shfl_down_sync(0xffffffffu, acc.y, 1);

    if (lane == 0u) {
        if (num_splits == 1u) {
            unsigned long long dim = (unsigned long long)tiles_per_side * 8ULL;
            unsigned long long r = (unsigned long long)r_base + dr;
            unsigned long long c = (unsigned long long)c_base + dc;
            if (r == c) {
                out[r * dim + c] = make_double2(acc.x, 0.0);
            } else if (r > c) {
                out[r * dim + c] = acc;
                out[c * dim + r] = make_double2(acc.x, -acc.y);
            }
        } else {
            out[((unsigned long long)split_idx * num_tiles + tile_idx) * 64ULL + pair] = acc;
        }
    }
}

extern "C" __global__ void rdm_nq_finalize(
    const double2 * __restrict__ partials,
    unsigned int tiles_per_side,
    unsigned int num_tiles,
    unsigned int num_splits,
    double2 * __restrict__ out)
{
    const unsigned int tile_idx = blockIdx.x;
    const unsigned int pair = threadIdx.x;
    if (tile_idx >= num_tiles || pair >= 64u) return;
    unsigned int r_tile = 0u, c_tile = 0u;
    rdm_tile_coords(tile_idx, &r_tile, &c_tile);
    const unsigned int dr = pair >> 3;
    const unsigned int dc = pair & 7u;
    const unsigned long long r = (unsigned long long)r_tile * 8ULL + dr;
    const unsigned long long c = (unsigned long long)c_tile * 8ULL + dc;
    if (r < c) return;

    double2 acc = make_double2(0.0, 0.0);
    for (unsigned int s = 0u; s < num_splits; ++s) {
        double2 p = partials[((unsigned long long)s * num_tiles + tile_idx) * 64ULL + pair];
        acc.x += p.x;
        acc.y += p.y;
    }
    const unsigned long long dim = (unsigned long long)tiles_per_side * 8ULL;
    if (r == c) {
        out[r * dim + c] = make_double2(acc.x, 0.0);
    } else {
        out[r * dim + c] = acc;
        out[c * dim + r] = make_double2(acc.x, -acc.y);
    }
}

// ============================================================================
// Trajectory noise decisions
// ============================================================================
//
// One noise site of a trajectory on the device in two launches. A noise_site_* kernel
// runs measure_prob_one or rdm_qubit block for block; the block that finishes last
// reduces every block's partial exactly as the finalize kernels do, and its thread 0
// replays the host's branch choice on that value. apply_gate_1q_from_buffer then applies
// the matrix the host would have passed to apply_1q_matrix. Every step after the reduction
// is rounded as the host rounds it (no contraction), and complex products follow the
// host's (ac - bd) + (ad + bc)i, so the branch and the matrix match the host's bit for
// bit. decision[0] is the kernel the host would pick, decision[1..9] the matrix
// row-major as re, im pairs.

#define NOISE_SKIP 0.0
#define NOISE_DENSE 1.0
#define NOISE_DIAGONAL 2.0
#define NOISE_MAX_KRAUS {{NOISE_MAX_KRAUS}}

// Operator then effect per Kraus operator, 16 doubles each as row-major re, im pairs,
// and whether the normalized operator takes the diagonal kernel. Mirrors `KrausSetArg`.
struct KrausSet { double v[16 * NOISE_MAX_KRAUS]; int diagonal[NOISE_MAX_KRAUS]; int count; };

__device__ __forceinline__ void noise_write(double *decision, double kernel,
    double m00r, double m00i, double m01r, double m01i,
    double m10r, double m10i, double m11r, double m11i)
{
    decision[0] = kernel;
    decision[1] = m00r; decision[2] = m00i; decision[3] = m01r; decision[4] = m01i;
    decision[5] = m10r; decision[6] = m10i; decision[7] = m11r; decision[8] = m11i;
}

// The pending norm: log[0] while the measure log holds it (1.0 when already folded by
// the preceding collapse/reset kernel), else the host's value.
__device__ __forceinline__ double noise_norm(const double *norm_log, double norm)
{
    if (norm_log) {
        double n = norm_log[0];
        return n > 1e32 ? 1.0 : n;
    }
    return norm;
}

// The host's qubit_probability: the raw sum times pending_norm^2, clamped to [0, 1].
__device__ __forceinline__ double noise_prob_one(double p_raw, double norm)
{
    double prob = __dmul_rn(p_raw, __dmul_rn(norm, norm));
    return prob < 0.0 ? 0.0 : (prob > 1.0 ? 1.0 : prob);
}

// True across the block of a reduce grid that finishes last, once every block's partial
// is visible to it. Call after thread 0 writes the block's partial; thread 0 of the last
// block rearms `ticket` for the next launch.
__device__ __forceinline__ bool noise_last_block(unsigned int *ticket)
{
    __shared__ int last;
    if (threadIdx.x == 0) {
        __threadfence();
        last = atomicAdd(ticket, 1u) == gridDim.x - 1;
        if (last) *ticket = 0u;
    }
    __syncthreads();
    return last;
}

__device__ __forceinline__ void noise_decide_damping(double *decision, double p_raw,
    double norm, double gamma, double keep, int moves, double r, double eps)
{
    double p1 = noise_prob_one(p_raw, norm);
    double p_jump = __dmul_rn(gamma, p1);
    if (r < p_jump && p_jump > eps) {
        double s = __dsqrt_rn(__ddiv_rn(gamma, p_jump));
        if (moves) {
            noise_write(decision, NOISE_DENSE, 0.0, 0.0, s, 0.0, 0.0, 0.0, 0.0, 0.0);
        } else {
            noise_write(decision, NOISE_DIAGONAL, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, s, 0.0);
        }
        return;
    }
    double denom = __dsub_rn(1.0, p_jump);
    if (denom <= eps) {
        decision[0] = NOISE_SKIP;
        return;
    }
    double inv = __ddiv_rn(1.0, __dsqrt_rn(denom));
    noise_write(decision, NOISE_DIAGONAL, inv, 0.0, 0.0, 0.0, 0.0, 0.0,
        __dmul_rn(keep, inv), 0.0);
}

// Branch factors in ThermalBranches field order.
__device__ __forceinline__ void noise_decide_thermal(double *decision, double p_raw,
    double norm, double relax, double dephase, double excite, double excited,
    double decay_keep, double dephase_keep, double hot0, double hot1,
    double cold_scale, double cold_keep, double r, double eps)
{
    double p1 = noise_prob_one(p_raw, norm);
    double p0 = __dsub_rn(1.0, p1);
    double p_relax = __dmul_rn(relax, p1);
    double p_dephase = __dmul_rn(dephase, p1);
    double p_excite = __dmul_rn(excite, p0);
    double p_hold_hot = __dmul_rn(excited,
        __dadd_rn(__dmul_rn(decay_keep, p0), __dmul_rn(dephase_keep, p1)));
    double c1 = __dadd_rn(p_relax, p_dephase);
    double c2 = __dadd_rn(c1, p_excite);
    double c3 = __dadd_rn(c2, p_hold_hot);
    if (r < p_relax) {
        double s = __dsqrt_rn(__ddiv_rn(1.0, p1));
        noise_write(decision, NOISE_DENSE, 0.0, 0.0, s, 0.0, 0.0, 0.0, 0.0, 0.0);
    } else if (r < c1) {
        double s = __dsqrt_rn(__ddiv_rn(1.0, p1));
        noise_write(decision, NOISE_DIAGONAL, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, s, 0.0);
    } else if (r < c2) {
        double s = __dsqrt_rn(__ddiv_rn(1.0, p0));
        noise_write(decision, NOISE_DENSE, 0.0, 0.0, 0.0, 0.0, s, 0.0, 0.0, 0.0);
    } else if (r < c3) {
        if (p_hold_hot <= eps) {
            decision[0] = NOISE_SKIP;
            return;
        }
        double inv = __dsqrt_rn(__ddiv_rn(excited, p_hold_hot));
        noise_write(decision, NOISE_DIAGONAL, __dmul_rn(hot0, inv), 0.0, 0.0, 0.0,
            0.0, 0.0, __dmul_rn(hot1, inv), 0.0);
    } else {
        double denom = __dsub_rn(__dsub_rn(__dsub_rn(__dsub_rn(1.0, p_relax), p_dephase),
            p_excite), p_hold_hot);
        if (denom <= eps) {
            decision[0] = NOISE_SKIP;
            return;
        }
        double inv = __ddiv_rn(cold_scale, __dsqrt_rn(denom));
        noise_write(decision, NOISE_DIAGONAL, inv, 0.0, 0.0, 0.0, 0.0, 0.0,
            __dmul_rn(cold_keep, inv), 0.0);
    }
}

// Real part of the complex product (ar + ai i)(br + bi i).
__device__ __forceinline__ double noise_mul_re(double ar, double ai, double br, double bi)
{
    return __dsub_rn(__dmul_rn(ar, br), __dmul_rn(ai, bi));
}

// sums holds the column heads of sum_partials4; r_unit is the uniform draw the host
// scales by the total branch weight.
__device__ __forceinline__ void noise_decide_kraus(double *decision, const double *sums,
    double norm, const KrausSet &set, double r_unit, double eps)
{
    double norm_sq = __dmul_rn(norm, norm);
    double p0 = __dmul_rn(sums[0], norm_sq);
    double p1 = __dmul_rn(sums[blockDim.x], norm_sq);
    double rr = __dmul_rn(sums[2 * blockDim.x], norm_sq);
    double ri = __dmul_rn(sums[3 * blockDim.x], norm_sq);
    double cumulative[NOISE_MAX_KRAUS];
    double total = 0.0;
    for (int k = 0; k < set.count; ++k) {
        const double *e = set.v + 16 * k + 8;
        double p = noise_mul_re(e[0], e[1], p0, 0.0);
        p = __dadd_rn(p, noise_mul_re(e[2], e[3], rr, ri));
        p = __dadd_rn(p, noise_mul_re(e[4], e[5], rr, -ri));
        p = __dadd_rn(p, noise_mul_re(e[6], e[7], p1, 0.0));
        p = p >= 0.0 ? p : 0.0;
        total = __dadd_rn(total, p);
        cumulative[k] = total;
    }
    if (total <= eps) {
        decision[0] = NOISE_SKIP;
        return;
    }
    double r = __dmul_rn(r_unit, total);
    int chosen = set.count - 1;
    for (int k = 0; k < set.count; ++k) {
        if (r < cumulative[k]) {
            chosen = k;
            break;
        }
    }
    double pk = chosen == 0 ? cumulative[0]
                            : __dsub_rn(cumulative[chosen], cumulative[chosen - 1]);
    if (pk <= eps) {
        decision[0] = NOISE_SKIP;
        return;
    }
    double inv = __ddiv_rn(1.0, __dsqrt_rn(pk));
    const double *op = set.v + 16 * chosen;
    decision[0] = set.diagonal[chosen] ? NOISE_DIAGONAL : NOISE_DENSE;
    for (int j = 0; j < 4; ++j) {
        double re = op[2 * j];
        double im = op[2 * j + 1];
        decision[1 + 2 * j] = __dsub_rn(__dmul_rn(re, inv), __dmul_rn(im, 0.0));
        decision[2 + 2 * j] = __dadd_rn(__dmul_rn(re, 0.0), __dmul_rn(im, inv));
    }
}

extern "C" __global__ void noise_site_damping(
    const double2 *state, unsigned long long dim, int qubit, double *partials,
    unsigned int *ticket, double *decision, const double *norm_log, double norm,
    double gamma, double keep, int moves, double r, double eps)
{
    extern __shared__ double sdata[];
    prob_one_block(state, dim, qubit, sdata);
    if (threadIdx.x == 0) partials[blockIdx.x] = sdata[0];
    if (!noise_last_block(ticket)) return;
    double p_raw = sum_partials(partials, gridDim.x, sdata);
    if (threadIdx.x != 0) return;
    noise_decide_damping(decision, p_raw, noise_norm(norm_log, norm), gamma, keep, moves,
        r, eps);
}

extern "C" __global__ void noise_site_thermal(
    const double2 *state, unsigned long long dim, int qubit, double *partials,
    unsigned int *ticket, double *decision, const double *norm_log, double norm,
    double relax, double dephase, double excite, double excited,
    double decay_keep, double dephase_keep, double hot0, double hot1,
    double cold_scale, double cold_keep, double r, double eps)
{
    extern __shared__ double sdata[];
    prob_one_block(state, dim, qubit, sdata);
    if (threadIdx.x == 0) partials[blockIdx.x] = sdata[0];
    if (!noise_last_block(ticket)) return;
    double p_raw = sum_partials(partials, gridDim.x, sdata);
    if (threadIdx.x != 0) return;
    noise_decide_thermal(decision, p_raw, noise_norm(norm_log, norm), relax, dephase,
        excite, excited, decay_keep, dephase_keep, hot0, hot1, cold_scale, cold_keep, r, eps);
}

extern "C" __global__ void noise_site_kraus(
    const double2 *state, unsigned long long pairs, int qubit, double *partials,
    unsigned int *ticket, double *decision, const double *norm_log, double norm,
    KrausSet set, double r_unit, double eps)
{
    extern __shared__ double sdata[];
    rdm_block(state, pairs, qubit, sdata);
    rdm_write_partials(partials, sdata);
    if (!noise_last_block(ticket)) return;
    sum_partials4(partials, gridDim.x, sdata);
    if (threadIdx.x != 0) return;
    noise_decide_kraus(decision, sdata, noise_norm(norm_log, norm), set, r_unit, eps);
}

// apply_gate_1q or apply_diagonal_1q, as decision[0] names, on the matrix in
// decision[1..9]; NOISE_SKIP leaves the state alone.
extern "C" __global__ void apply_gate_1q_from_buffer(
    double2 *state, unsigned long long pair_count, int target, const double *decision)
{
    unsigned long long k = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= pair_count) return;
    double kernel = decision[0];
    if (kernel == NOISE_SKIP) return;

    unsigned long long mask = (1ULL << target) - 1;
    unsigned long long i0 = ((k & ~mask) << 1) | (k & mask);
    unsigned long long i1 = i0 | (1ULL << target);

    if (kernel == NOISE_DIAGONAL) {
        apply_phase(state, i0, decision[1], decision[2]);
        apply_phase(state, i1, decision[7], decision[8]);
    } else {
        apply2x2(state, i0, i1, decision[1], decision[2], decision[3], decision[4],
            decision[5], decision[6], decision[7], decision[8]);
    }
}

// sv_pauli_expect: per-block partials of
// sum_j conj(state[j ^ x]) * state[j] * (-1)^{popcount(j & z)} for every mask of
// group g = group_base + blockIdx.y. A group holds up to PAULI_GROUP_MASKS masks
// sharing one x, so each state load is reused across the group.
//
// When x == 0, threads grid-stride over 0..dim, load state[j] once, and sum
// (-1)^{popcount(j & z)} * |state[j]|^2 directly into a real partial.
// When x != 0, threads grid-stride over 0..(dim / 2) pairs (i0, i1 = i0 ^ x)
// via insert_zero_bit_u64(k, tz(x)). Because partner contributions are
// conjugates with relative sign (-1)^{popcount(x & z)}, each mask needs only
// one scalar accumulator: real when popcount(x & z) is even, imaginary when
// odd, scaled by 2.0 once per block at lane 0.
//
// groups = [x_0 .. x_{G-1}, start_0 .. start_G] and members = [z_0 .. z_{M-1},
// slot_0 .. slot_{M-1}], a group's members contiguous. Partials go to the
// member's slot as [slot][block][re, im] for dm_pauli_expect_finalize.
#define PAULI_GROUP_MASKS {{PAULI_GROUP_MASKS}}

extern "C" __global__ void sv_pauli_expect(
    const double2 *state, unsigned long long dim,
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
    unsigned int imag_bits = 0u;
#pragma unroll
    for (int m = 0; m < PAULI_GROUP_MASKS; ++m) {
        z[m] = (unsigned int)m < count ? members[start + m] : 0ULL;
        acc[m] = 0.0;
        if ((unsigned int)m < count && (__popcll(x & z[m]) & 1)) {
            imag_bits |= (1u << m);
        }
    }
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    if (x == 0ULL) {
        for (unsigned long long j = tid; j < dim; j += stride) {
            double2 a = state[j];
            double p = a.x * a.x + a.y * a.y;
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
            double2 a = state[i0];
            double2 b = state[i1];
            double cr = b.x * a.x + b.y * a.y;
            double ci = b.x * a.y - b.y * a.x;
#pragma unroll
            for (int m = 0; m < PAULI_GROUP_MASKS; ++m) {
                if ((unsigned int)m < count) {
                    double v = ((imag_bits >> m) & 1u) ? ci : cr;
                    double sign = (__popcll(i0 & z[m]) & 1) ? -1.0 : 1.0;
                    acc[m] += sign * v;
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
            if (lane == 0) {
                warp_sums[m][warp] = acc[m];
            }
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
                if (x != 0ULL) {
                    v *= 2.0;
                }
                bool is_imag = ((imag_bits >> m) & 1u) != 0u;
                unsigned long long slot =
                    (members[num_masks + start + m] * gridDim.x + blockIdx.x) * 2ULL;
                out_partials[slot] = is_imag ? 0.0 : v;
                out_partials[slot + 1] = is_imag ? v : 0.0;
            }
        }
    }
}

// sv_group_moments: per-block partials (sum p, sum p h, sum p h^2), p = |state[j]|^2,
// of one commuting group's operator h(j) = sum_i c_i (-1)^popcount(j & z_i). Each
// warp takes 64-index blocks. Within a block the high bits of j are fixed, so each
// term folds its sign into a histogram bin keyed by its low six mask bits, and a
// Walsh-Hadamard transform over the 64 bins gives h at every index of the block,
// as the host weighted_group_moments does. Each lane holds bins lane and lane + 32;
// the top level combines them in registers and the other five go through shuffles.
// Partials land at out_partials[3 * blockIdx.x + {0, 1, 2}].
extern "C" __global__ void sv_group_moments(
    const double2 *state, unsigned long long dim,
    const unsigned long long *zmasks, const double *coeffs, unsigned int num_terms,
    double *out_partials)
{
    __shared__ double bins[32][64];
    __shared__ double warp_sums[3][32];
    unsigned int lane = threadIdx.x & 31;
    unsigned int warp = threadIdx.x >> 5;
    unsigned int num_warps = blockDim.x >> 5;
    double s0 = 0.0, s1 = 0.0, s2 = 0.0;
    unsigned long long num_blocks = (dim + 63ULL) >> 6;
    for (unsigned long long b = (unsigned long long)blockIdx.x * num_warps + warp;
         b < num_blocks; b += (unsigned long long)gridDim.x * num_warps) {
        unsigned long long base = b << 6;
        bins[warp][lane] = 0.0;
        bins[warp][lane + 32] = 0.0;
        __syncwarp();
        for (unsigned int t = lane; t < num_terms; t += 32) {
            unsigned long long z = zmasks[t];
            double c = (__popcll(base & z) & 1) ? -coeffs[t] : coeffs[t];
            atomicAdd(&bins[warp][z & 63ULL], c);
        }
        __syncwarp();
        double lo = bins[warp][lane];
        double hi = bins[warp][lane + 32];
        __syncwarp();
        double sum = lo + hi;
        hi = lo - hi;
        lo = sum;
        for (int half = 16; half > 0; half >>= 1) {
            double plo = __shfl_xor_sync(0xffffffffu, lo, half);
            double phi = __shfl_xor_sync(0xffffffffu, hi, half);
            if (lane & half) {
                lo = plo - lo;
                hi = phi - hi;
            } else {
                lo += plo;
                hi += phi;
            }
        }
        unsigned long long j = base + lane;
        if (j < dim) {
            double2 a = state[j];
            double p = a.x * a.x + a.y * a.y;
            s0 += p;
            s1 += p * lo;
            s2 += p * lo * lo;
        }
        j += 32;
        if (j < dim) {
            double2 a = state[j];
            double p = a.x * a.x + a.y * a.y;
            s0 += p;
            s1 += p * hi;
            s2 += p * hi * hi;
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        s0 += __shfl_down_sync(0xffffffffu, s0, offset);
        s1 += __shfl_down_sync(0xffffffffu, s1, offset);
        s2 += __shfl_down_sync(0xffffffffu, s2, offset);
    }
    if (lane == 0) {
        warp_sums[0][warp] = s0;
        warp_sums[1][warp] = s1;
        warp_sums[2][warp] = s2;
    }
    __syncthreads();
    if (warp == 0) {
        s0 = lane < num_warps ? warp_sums[0][lane] : 0.0;
        s1 = lane < num_warps ? warp_sums[1][lane] : 0.0;
        s2 = lane < num_warps ? warp_sums[2][lane] : 0.0;
        for (int offset = 16; offset > 0; offset >>= 1) {
            s0 += __shfl_down_sync(0xffffffffu, s0, offset);
            s1 += __shfl_down_sync(0xffffffffu, s1, offset);
            s2 += __shfl_down_sync(0xffffffffu, s2, offset);
        }
        if (lane == 0) {
            out_partials[3ULL * blockIdx.x] = s0;
            out_partials[3ULL * blockIdx.x + 1] = s1;
            out_partials[3ULL * blockIdx.x + 2] = s2;
        }
    }
}

// sv_operator_moments: (H psi)[k] for every index k, summed over the X groups of H:
// psi[k ^ xs[g]] times the sum of group g's coefficients (re, im) signed by the parity of
// (k ^ xs[g]) & zs[t]. Each block writes (sum |psi|^2, sum Re conj(psi_k) h_k,
// sum |h_k|^2) to out_partials[3 * blockIdx.x ..], so <H> and <H^2> come out of one pass.
extern "C" __global__ void sv_operator_moments(
    const double2 *state, unsigned long long dim,
    const unsigned long long *xs, const unsigned int *offsets, unsigned int num_groups,
    const unsigned long long *zs, const double2 *coeffs, double *out_partials)
{
    __shared__ double warp_sums[3][32];
    unsigned int lane = threadIdx.x & 31;
    unsigned int warp = threadIdx.x >> 5;
    unsigned int num_warps = blockDim.x >> 5;
    double s0 = 0.0, s1 = 0.0, s2 = 0.0;
    for (unsigned long long k = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         k < dim; k += (unsigned long long)gridDim.x * blockDim.x) {
        double2 a = state[k];
        double hr = 0.0, hi = 0.0;
        for (unsigned int g = 0; g < num_groups; ++g) {
            unsigned long long source = k ^ xs[g];
            double dr = 0.0, di = 0.0;
            for (unsigned int t = offsets[g]; t < offsets[g + 1]; ++t) {
                double2 c = coeffs[t];
                if (__popcll(source & zs[t]) & 1) {
                    dr -= c.x;
                    di -= c.y;
                } else {
                    dr += c.x;
                    di += c.y;
                }
            }
            double2 p = state[source];
            hr += dr * p.x - di * p.y;
            hi += dr * p.y + di * p.x;
        }
        s0 += a.x * a.x + a.y * a.y;
        s1 += a.x * hr + a.y * hi;
        s2 += hr * hr + hi * hi;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        s0 += __shfl_down_sync(0xffffffffu, s0, offset);
        s1 += __shfl_down_sync(0xffffffffu, s1, offset);
        s2 += __shfl_down_sync(0xffffffffu, s2, offset);
    }
    if (lane == 0) {
        warp_sums[0][warp] = s0;
        warp_sums[1][warp] = s1;
        warp_sums[2][warp] = s2;
    }
    __syncthreads();
    if (warp == 0) {
        s0 = lane < num_warps ? warp_sums[0][lane] : 0.0;
        s1 = lane < num_warps ? warp_sums[1][lane] : 0.0;
        s2 = lane < num_warps ? warp_sums[2][lane] : 0.0;
        for (int offset = 16; offset > 0; offset >>= 1) {
            s0 += __shfl_down_sync(0xffffffffu, s0, offset);
            s1 += __shfl_down_sync(0xffffffffu, s1, offset);
            s2 += __shfl_down_sync(0xffffffffu, s2, offset);
        }
        if (lane == 0) {
            out_partials[3ULL * blockIdx.x] = s0;
            out_partials[3ULL * blockIdx.x + 1] = s1;
            out_partials[3ULL * blockIdx.x + 2] = s2;
        }
    }
}

// measure_collapse: zero amplitudes where qubit bit != outcome.
// Launch over 2^n threads, block size BLOCK_SIZE.

extern "C" __global__ void measure_collapse(
    double2 *state, unsigned long long dim, int qubit, int outcome)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    int bit = (int)((i >> qubit) & 1ULL);
    if (bit != outcome) {
        state[i].x = 0.0;
        state[i].y = 0.0;
    }
}

// measure_collapse_logged: measure_collapse with the outcome read from log[1 + slot].

extern "C" __global__ void measure_collapse_logged(
    double2 *state, unsigned long long dim, int qubit, const double *log, int slot)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    int outcome = log[1 + slot] != 0.0;
    int bit = (int)((i >> qubit) & 1ULL);
    if (bit != outcome) {
        state[i].x = 0.0;
        state[i].y = 0.0;
    } else if (log[0] > 1e32) {
        double scale = log[0];
        state[i].x *= scale;
        state[i].y *= scale;
    }
}

// reset_fold_logged: collapse to the outcome in log[1 + slot], then move the kept half
// to |0> on `qubit` and zero |1>, the collapse plus X of a host reset in one pass. Launch
// over the 2^(n-1) amplitude pairs.

extern "C" __global__ void reset_fold_logged(
    double2 *state, unsigned long long pairs, int qubit, const double *log, int slot)
{
    unsigned long long p = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= pairs) return;
    unsigned long long low = p & ((1ULL << qubit) - 1ULL);
    unsigned long long i0 = ((p >> qubit) << (qubit + 1)) | low;
    unsigned long long i1 = i0 | (1ULL << qubit);
    double2 v = (log[1 + slot] != 0.0) ? state[i1] : state[i0];
    if (log[0] > 1e32) {
        double scale = log[0];
        v.x *= scale;
        v.y *= scale;
    }
    state[i0] = v;
    state[i1].x = 0.0;
    state[i1].y = 0.0;
}

// compute_probabilities: out[i] = (amp.x² + amp.y²) * norm_sq for the `count` basis states
// from `start`. Saves half the PCIe traffic compared to dtoh'ing raw amplitudes and squaring
// on the host. `out` may be a pinned host staging slot mapped into the device, so a large
// readback squares one chunk at a time without a 2^n scratch on the device.

extern "C" __global__ void compute_probabilities(
    const double2 *state, unsigned long long start, unsigned long long count, double norm_sq,
    double *out)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    double2 a = state[start + i];
    out[i] = (a.x * a.x + a.y * a.y) * norm_sq;
}

// Terminal sampling over blocks of SAMPLE_BLOCK amplitudes. sample_block_sums writes each
// block's total weight; the host scans those totals and hands sample_walk the blocks that
// own thresholds. Both kernels build the block's inclusive scan with sample_scan_block, so
// the total a block reports is bit for bit the last value its walk sees.
//
// The square is spelled out with __fma_rn so the weights do not depend on NVRTC's
// contraction default. The scan is fixed: a serial run of SAMPLE_RUN per thread, an
// inclusive shuffle scan of run totals per warp, then a serial pass over the warp totals.
// SAMPLE_PAD skips one slot per run so the serial runs fall in distinct banks.

#define SAMPLE_BLOCK_LOG 12
#define SAMPLE_BLOCK (1 << SAMPLE_BLOCK_LOG)
#define SAMPLE_THREADS 256
#define SAMPLE_RUN (SAMPLE_BLOCK / SAMPLE_THREADS)
#define SAMPLE_WARPS (SAMPLE_THREADS / 32)
#define SAMPLE_PAD(i) ((i) + ((i) / SAMPLE_RUN))

__device__ __forceinline__ void sample_scan_block(
    const double2 *state, unsigned long long dim, unsigned long long start,
    double *incl, double *warp_base)
{
    int t = (int)threadIdx.x;
    for (int k = 0; k < SAMPLE_RUN; ++k) {
        int i = k * SAMPLE_THREADS + t;
        unsigned long long g = start + (unsigned long long)i;
        double w = 0.0;
        if (g < dim) {
            double2 a = state[g];
            w = __fma_rn(a.x, a.x, __dmul_rn(a.y, a.y));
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

extern "C" __global__ void sample_block_sums(
    const double2 *state, unsigned long long dim, double *block_sums)
{
    __shared__ double incl[SAMPLE_PAD(SAMPLE_BLOCK)];
    __shared__ double warp_base[SAMPLE_WARPS];
    unsigned long long start = (unsigned long long)blockIdx.x << SAMPLE_BLOCK_LOG;
    sample_scan_block(state, dim, start, incl, warp_base);
    if (threadIdx.x == 0) block_sums[blockIdx.x] = incl[SAMPLE_PAD(SAMPLE_BLOCK - 1)];
}

// One CTA per job (block, lo, hi): thresholds lo..hi belong to `block`, and r[j] is the
// threshold less the block's base. Each takes the first index whose inclusive weight
// exceeds r[j], or reaches the block total when rounding leaves r[j] at or above it.
// Each run and warp adds its offset separately, so the scan can step by an ulp across a
// boundary with no weight under it; the search then backs up to the nearest weighted
// index, which exists because the inclusive weight there is positive.
extern "C" __global__ void sample_walk(
    const double2 *state, unsigned long long dim, const unsigned int *jobs,
    const double *r, unsigned int *out)
{
    __shared__ double incl[SAMPLE_PAD(SAMPLE_BLOCK)];
    __shared__ double warp_base[SAMPLE_WARPS];
    unsigned int block = jobs[3 * blockIdx.x];
    unsigned int lo = jobs[3 * blockIdx.x + 1];
    unsigned int hi = jobs[3 * blockIdx.x + 2];
    unsigned long long start = (unsigned long long)block << SAMPLE_BLOCK_LOG;
    sample_scan_block(state, dim, start, incl, warp_base);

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
                double2 x = state[g];
                if (__fma_rn(x.x, x.x, __dmul_rn(x.y, x.y)) != 0.0) break;
            }
            --a;
        }
        out[j] = (unsigned int)(start + (unsigned long long)a);
    }
}

// apply_multi_fused_tiled: batched non-diagonal MultiFused via shared-memory tiles.
//
// Each block loads the TILE_SIZE amplitudes spanned by the tile qubits into shared memory,
// then applies every sub-gate with no further global memory reads. Pairs (i0, i1) for a
// given gate stay within the tile because every target is a tile qubit; the block id
// supplies the bits of the other qubits.
//
// Gate data rides in parameter space: six bits of `gates.qubits` per tile qubit, four
// bits of `gates.targets` per gate (a position in the tile qubit list), and
// gates.v[8g .. 8g+8] the row-major matrix as re/im pairs.
//
// TILE_Q = 10, TILE_SIZE = 1024, block_size = 512 threads, each thread handles one pair.
// Shared memory usage: 1024 × 16 bytes = 16 KB. Pascal-friendly.
// (TILE_Q / TILE_SIZE are defined in the template header at the top of the file.)

// Scatter the TILE_Q bits of `j` onto the qubit positions `q`.
__device__ __forceinline__ unsigned long long deposit_tile_bits(int j, const int *q)
{
    unsigned long long idx = 0;
    #pragma unroll
    for (int k = 0; k < TILE_Q; ++k) {
        idx |= (unsigned long long)((j >> k) & 1) << q[k];
    }
    return idx;
}

// The tile is the 2^TILE_Q amplitudes spanned by the tile qubits (sorted ascending),
// with every other bit fixed per block. Tile-local index j maps to the global index
// block_base | deposit(j); the five lowest qubits are always in the tile, so a warp's 32
// consecutive j hit 32 consecutive amplitudes and the loads stay coalesced.
extern "C" __global__ void apply_multi_fused_tiled(
    double2 *state, unsigned long long dim,
    TileGates gates,
    int num_gates)
{
    __shared__ double2 tile[TILE_SIZE];

    unsigned long long tiles = dim >> TILE_Q;
    if (blockIdx.x >= tiles) return;

    int q[TILE_Q];
    #pragma unroll
    for (int k = 0; k < TILE_Q; ++k) q[k] = (int)((gates.qubits >> (6 * k)) & 63ULL);
    unsigned long long block_base = blockIdx.x;
    #pragma unroll
    for (int k = 0; k < TILE_Q; ++k) {
        unsigned long long lo = block_base & ((1ULL << q[k]) - 1ULL);
        block_base = ((block_base >> q[k]) << (q[k] + 1)) | lo;
    }

    int tid = (int)threadIdx.x;
    // Load the tile cooperatively, two amplitudes per thread (block_dim = TILE_SIZE/2).
    int a_off = tid;
    int b_off = tid + (TILE_SIZE / 2);
    unsigned long long a_idx = block_base | deposit_tile_bits(a_off, q);
    unsigned long long b_idx = block_base | deposit_tile_bits(b_off, q);
    tile[a_off] = state[a_idx];
    tile[b_off] = state[b_idx];
    __syncthreads();

    // Each thread owns one pair per gate. k is the compressed pair index (0 .. TILE_SIZE/2).
    int k = tid;

    for (int g = 0; g < num_gates; ++g) {
        int t = (int)((gates.targets >> (4 * g)) & 15ULL);
        int mask = (1 << t) - 1;
        int i0 = ((k & ~mask) << 1) | (k & mask);
        int i1 = i0 | (1 << t);

        const double *m = gates.v + 8 * g;
        double2 m00 = make_double2(m[0], m[1]);
        double2 m01 = make_double2(m[2], m[3]);
        double2 m10 = make_double2(m[4], m[5]);
        double2 m11 = make_double2(m[6], m[7]);

        // No sync needed between read and write here: each thread owns an
        // exclusive (i0, i1) pair within a single gate iteration (the compressed-
        // index mapping partitions [0, TILE_SIZE)). The trailing sync below
        // serialises writes across gate boundaries, which is the only hazard.

        apply2x2(tile, i0, i1, m00.x, m00.y, m01.x, m01.y, m10.x, m10.y, m11.x, m11.y);
        __syncthreads();
    }

    // Store tile back to global memory.
    state[a_idx] = tile[a_off];
    state[b_idx] = tile[b_off];
}

// apply_diagonal_batch: applies a mixed batch of diagonal entries (1q / 2q / parity-2q)
// via precomputed per-group LUTs (built on the host by build_diagonal_batch_tables).
// Replaces per-entry dispatch. Launches 2^n threads; each thread folds all group phases.
//
// Table layout: group g owns `1 << group_lens[g]` entries starting at
// group_tables[group_offsets[g]], indexed by the bit pattern `bits`. `meta` packs
// group_shifts[DB_MAX_GROUPS * DB_MAX_QUBITS] (qubit index of the j-th bit in group g),
// then group_lens[DB_MAX_GROUPS], then group_offsets[DB_MAX_GROUPS].

extern "C" __global__ void apply_diagonal_batch(
    double2 *state, unsigned long long dim,
    const double2 * __restrict__ group_tables,
    const int * __restrict__ meta,
    int num_groups)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    const int *group_shifts = meta;
    const int *group_lens = meta + DB_MAX_GROUPS * DB_MAX_QUBITS;
    const int *group_offsets = group_lens + DB_MAX_GROUPS;

    double2 c = make_double2(1.0, 0.0);
    for (int g = 0; g < num_groups; ++g) {
        int len = group_lens[g];
        const int *shifts = group_shifts + g * DB_MAX_QUBITS;
        int bits = 0;
        for (int j = 0; j < len; ++j) {
            bits |= (int)(((i >> shifts[j]) & 1ULL) << j);
        }
        c = cmul(c, group_tables[group_offsets[g] + bits]);
    }

    apply_phase(state, i, c.x, c.y);
}

// apply_batch_rzz: applies a batch of Rzz gates via precomputed parity-phase LUTs (built
// on the host by build_batch_rzz_tables). Replaces per-edge apply_parity_phase launches.
// Launches 2^n threads across the full state; each thread computes parity bits per edge
// per group, indexes the 256-entry LUT, chains multiplies.
//
// Table layout: group g owns `1 << group_lens[g]` entries starting at
// group_tables[group_offsets[g]], indexed by the parity pattern `bits`. `meta` packs
// group_q0s[BR_MAX_GROUPS * BR_GROUP_SIZE] and group_q1s[BR_MAX_GROUPS * BR_GROUP_SIZE]
// (qubit pair of the k-th edge in group g), then group_lens[BR_MAX_GROUPS], then
// group_offsets[BR_MAX_GROUPS].

extern "C" __global__ void apply_batch_rzz(
    double2 *state, unsigned long long dim,
    const double2 * __restrict__ group_tables,
    const int * __restrict__ meta,
    int num_groups)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    const int *group_q0s = meta;
    const int *group_q1s = meta + BR_MAX_GROUPS * BR_GROUP_SIZE;
    const int *group_lens = group_q1s + BR_MAX_GROUPS * BR_GROUP_SIZE;
    const int *group_offsets = group_lens + BR_MAX_GROUPS;

    double2 c = make_double2(1.0, 0.0);
    for (int g = 0; g < num_groups; ++g) {
        int len = group_lens[g];
        const int *q0s = group_q0s + g * BR_GROUP_SIZE;
        const int *q1s = group_q1s + g * BR_GROUP_SIZE;
        int bits = 0;
        for (int k = 0; k < len; ++k) {
            bits |= (int)((((i >> q0s[k]) ^ (i >> q1s[k])) & 1ULL) << k);
        }
        c = cmul(c, group_tables[group_offsets[g] + bits]);
    }

    apply_phase(state, i, c.x, c.y);
}

// apply_batch_phase: applies a batch of controlled-phase gates sharing a control qubit via
// precomputed LUTs (built on the host by build_batch_phase_tables). Replaces per-phase
// launches of apply_cu_phase. One DRAM read/write per amplitude in the ctrl=1 subspace.
//
// Table layout: group g owns `1 << group_lens[g]` entries starting at
// group_tables[group_offsets[g]], indexed by the bit pattern `bits`. `meta` packs
// group_shifts[BP_MAX_GROUPS * BP_GROUP_SIZE] (qubit index of the j-th bit in group g),
// then group_lens[BP_MAX_GROUPS], then group_offsets[BP_MAX_GROUPS].

extern "C" __global__ void apply_batch_phase(
    double2 *state, unsigned long long half_count,
    int control,
    const double2 * __restrict__ group_tables,
    const int * __restrict__ meta,
    int num_groups)
{
    unsigned long long k = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= half_count) return;
    const int *group_shifts = meta;
    const int *group_lens = meta + BP_MAX_GROUPS * BP_GROUP_SIZE;
    const int *group_offsets = group_lens + BP_MAX_GROUPS;
    unsigned long long ctrl_mask = 1ULL << control;
    unsigned long long mask = ctrl_mask - 1ULL;
    unsigned long long idx = ((k & ~mask) << 1) | (k & mask) | ctrl_mask;

    double2 c = make_double2(1.0, 0.0);
    for (int g = 0; g < num_groups; ++g) {
        int len = group_lens[g];
        const int *shifts = group_shifts + g * BP_GROUP_SIZE;
        int bits = 0;
        for (int j = 0; j < len; ++j) {
            bits |= (int)(((idx >> shifts[j]) & 1ULL) << j);
        }
        c = cmul(c, group_tables[group_offsets[g] + bits]);
    }

    apply_phase(state, idx, c.x, c.y);
}

// apply_multi_fused_diagonal: batch of diagonal 1q gates in a single pass. Replaces the
// per sub-gate decomposition on the host for `Gate::MultiFused { all_diagonal: true }`.
//
// Each thread handles one amplitude and folds all `num_gates` diagonal multiplications
// based on the bit pattern of its own index. One DRAM read + one DRAM write per thread;
// compute = num_gates complex multiplies (typically 1-10).
//
// Gate data rides in parameter space: gates.t[g] the target, gates.d[4g .. 4g+4] the
// (d0, d1) re/im pairs. Both entries are loaded uniformly and selected per thread.

extern "C" __global__ void apply_multi_fused_diagonal(
    double2 *state, unsigned long long dim,
    DiagList gates,
    int num_gates)
{
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    double2 a = state[i];
    for (int g = 0; g < num_gates; ++g) {
        int t = gates.t[g];
        int bit = (int)((i >> t) & 1ULL);
        const double *e = gates.d + 4 * g;
        double2 p = bit ? make_double2(e[2], e[3]) : make_double2(e[0], e[1]);
        double nx = p.x * a.x - p.y * a.y;
        double ny = p.x * a.y + p.y * a.x;
        a.x = nx;
        a.y = ny;
    }
    state[i] = a;
}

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

extern "C" __launch_bounds__(MIX_BLOCK, 3) __global__ void apply_mixed_tile(
    double2 *state, MixedOps ops, const double2 * __restrict__ diag_tables)
{
    __shared__ double2 tile[MIX_TILE];
    const int tid = (int)threadIdx.x;

    unsigned long long own = blockIdx.x;
    #pragma unroll
    for (int k = 0; k < MIX_TILE_Q; ++k) {
        int q = ops.q[k];
        own = ((own >> q) << (q + 1)) | (own & ((1ULL << q) - 1ULL));
    }
    #pragma unroll
    for (int k = 0; k < MIX_BLOCK_LOG; ++k) {
        own |= (unsigned long long)((tid >> k) & 1) << ops.q[k];
    }
    #pragma unroll
    for (int m = 0; m < MIX_PER_THREAD; ++m) {
        unsigned long long h = own;
        #pragma unroll
        for (int k = MIX_BLOCK_LOG; k < MIX_TILE_Q; ++k) {
            h |= (unsigned long long)((m >> (k - MIX_BLOCK_LOG)) & 1) << ops.q[k];
        }
        tile[tid + m * MIX_BLOCK] = state[h];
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
        if (!(elem_op && elementwise)) __syncthreads();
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
    if (!elementwise) __syncthreads();

    #pragma unroll
    for (int m = 0; m < MIX_PER_THREAD; ++m) {
        unsigned long long h = own;
        #pragma unroll
        for (int k = MIX_BLOCK_LOG; k < MIX_TILE_Q; ++k) {
            h |= (unsigned long long)((m >> (k - MIX_BLOCK_LOG)) & 1) << ops.q[k];
        }
        state[h] = tile[tid + m * MIX_BLOCK];
    }
}

extern "C" __global__ void combine_shard_c64(
    double2 *state, const double2 *recv, unsigned long long offset, unsigned long long count,
    double c_self_r, double c_self_i, double c_remote_r, double c_remote_i)
{
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= count) return;
    double2 s = state[offset + tid];
    double2 r = recv[tid];
    double2 a = cmul(make_double2(c_self_r, c_self_i), s);
    double2 b = cmul(make_double2(c_remote_r, c_remote_i), r);
    state[offset + tid] = make_double2(a.x + b.x, a.y + b.y);
}
