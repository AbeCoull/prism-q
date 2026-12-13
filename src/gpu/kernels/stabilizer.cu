
// ============================================================================
// Stabilizer tableau kernels
// ============================================================================
//
// CPU reference: src/backend/stabilizer/mod.rs (init, layout) and
// src/backend/stabilizer/kernels/simd.rs (rowmul g-function).
//
// xz is laid out as (2n+1) rows × 2*num_words u64s per row, with X-bits in the
// first num_words words of each row and Z-bits in the second num_words words.
// phase is 2n+1 bytes. The tableau passes 2^31 words near 185,000 qubits, so row
// offsets go through stab_row in 64-bit arithmetic.

__device__ __forceinline__ unsigned long long stab_row(int row, int stride) {
    return (unsigned long long)row * (unsigned long long)stride;
}

extern "C" __global__ void stab_set_initial_tableau(
    unsigned long long *xz,
    int num_qubits,
    int num_words
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_qubits) return;

    int word_idx = i / 64;
    unsigned long long bit = 1ULL << (i % 64);
    int stride = 2 * num_words;

    // Destabilizer row i: X-bit i set in the X-half.
    xz[stab_row(i, stride) + word_idx] = bit;

    // Stabilizer row (num_qubits + i): Z-bit i set in the Z-half.
    xz[stab_row(num_qubits + i, stride) + num_words + word_idx] = bit;
}

// ============================================================================
// Word-grouped Clifford dispatch
// ============================================================================
//
// `stab_apply_word_grouped` mirrors the CPU word-group batching pattern in
// `src/backend/stabilizer/kernels/batch.rs`. The host sorts queued ops into
// groups keyed by the target word (and accumulates cross-word 2q gates
// separately). Inside the kernel each block owns one tableau row:
//
//   1. Threads stripe over the word-group list. Each thread loads one target
//      word, applies every op in that group against register-held `(xw, zw)`,
//      then writes the word back. Groups are word-disjoint, so this is safe.
//   2. The block XOR-reduces the per-group phase contributions.
//   3. Thread 0 walks the cross-word list serially. Those ops commute on
//      qubits but may still touch different bits in the same packed word, so
//      serial execution avoids shared-word RMW races.
//   4. Thread 0 writes the final row phase byte once at the end.
//
// Opcodes (kept in sync with ClifOp in src/backend/stabilizer/mod.rs):
//   0  H     1  S    2  Sdg   3  X    4  Y    5  Z    6  SX   7  SXdg
//   8  Cx   9  Cz   10  Swap
//
// Commutation discipline (enforced on the host before the launch, mirrors
// `apply_instructions_word_batch` in the CPU path):
//   - Different word groups always commute on a row (disjoint target words
//     mean disjoint qubits), so they can be applied in word-index order.
//   - A cross-word op commutes with earlier-issued word-group ops only when
//     their qubits are disjoint. The host tracks a per-word "cross-word
//     qubit mask" and issues a partial launch as soon as a newly-enqueued
//     op would violate the invariant.
//
// Layout:
//   group_words[g]     : word index for group g (strictly increasing).
//   group_offsets[g]   : start of group g's ops in ops_flat. Length
//                         num_groups + 1; group_offsets[num_groups] is the
//                         total op count.
//   ops_flat[4*i ..]   : quad (opcode, a, b, pad) for op i. a and b are
//                         absolute qubit indices; the kernel masks them with
//                         63 to get the bit position within the group's word.
//   cross_word_flat    : quad (opcode, a, b, pad) for each cross-word 2q op,
//                         in insertion order.
__device__ __forceinline__ unsigned int stab_reduce_phase_xor(
    unsigned int local_xor,
    unsigned int tid,
    unsigned int bsz,
    unsigned int *warp_xors
) {
    for (int off = 16; off > 0; off /= 2) {
        local_xor ^= __shfl_down_sync(0xffffffffu, local_xor, off);
    }
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;
    if (lane == 0u) warp_xors[warp] = local_xor;
    __syncthreads();
    if (warp == 0u) {
        unsigned int nwarps = (bsz + 31u) >> 5;
        unsigned int s = (lane < nwarps) ? warp_xors[lane] : 0u;
        for (int off = 16; off > 0; off /= 2) {
            s ^= __shfl_down_sync(0xffffffffu, s, off);
        }
        if (lane == 0u) warp_xors[0] = s;
    }
    __syncthreads();
    return warp_xors[0];
}

extern "C" __global__ void stab_apply_word_grouped(
    unsigned long long *xz,
    unsigned char *phase,
    int row_start,
    int num_rows,
    int num_words,
    const unsigned int *packed,
    int off_offsets,
    int off_ops,
    int off_cross,
    int num_groups,
    int num_cross_word
) {
    int local_row = blockIdx.x;
    if (local_row >= num_rows) return;
    int row = row_start + local_row;
    unsigned int tid = threadIdx.x;
    unsigned int bsz = blockDim.x;
    int stride = 2 * num_words;
    unsigned long long *rx = xz + stab_row(row, stride);
    unsigned long long *rz = rx + num_words;
    const unsigned int *group_words = packed;
    const unsigned int *group_offsets = packed + off_offsets;
    const unsigned int *ops_flat = packed + off_ops;
    const unsigned int *cross_word_flat = packed + off_cross;
    unsigned int local_phase_xor = 0u;

    for (int g = (int)tid; g < num_groups; g += (int)bsz) {
        int w = (int)group_words[g];
        unsigned int start = group_offsets[g];
        unsigned int end = group_offsets[g + 1];
        unsigned long long xw = rx[w];
        unsigned long long zw = rz[w];
        unsigned int p = 0u;

        // Poor-man's SGI. When both words are zero, every op in the group
        // reads zero bits, applies identity, and would write zero back.
        // Skip the inner loop and the write entirely. At sparse tableaus
        // (freshly initialised or shallow circuits) this eliminates the
        // bulk of per-row work.
        if ((xw | zw) == 0ULL) {
            continue;
        }

        for (unsigned int i = start; i < end; ++i) {
            unsigned int opcode = ops_flat[i * 4];
            unsigned int a = ops_flat[i * 4 + 1];
            unsigned int b = ops_flat[i * 4 + 2];
            unsigned int abit = a & 63u;
            unsigned long long mask_a = 1ULL << abit;

            switch (opcode) {
                case 0: {
                    unsigned long long x = xw & mask_a;
                    unsigned long long z = zw & mask_a;
                    if (x != 0ULL && z != 0ULL) p ^= 1u;
                    xw = (xw & ~mask_a) | z;
                    zw = (zw & ~mask_a) | x;
                    break;
                }
                case 1: {
                    unsigned long long x = xw & mask_a;
                    unsigned long long z = zw & mask_a;
                    if (x != 0ULL && z != 0ULL) p ^= 1u;
                    zw ^= x;
                    break;
                }
                case 2: {
                    unsigned long long x = xw & mask_a;
                    zw ^= x;
                    unsigned long long z_new = zw & mask_a;
                    if (x != 0ULL && z_new != 0ULL) p ^= 1u;
                    break;
                }
                case 3: {
                    if ((zw & mask_a) != 0ULL) p ^= 1u;
                    break;
                }
                case 4: {
                    unsigned long long x = xw & mask_a;
                    unsigned long long z = zw & mask_a;
                    if ((x ^ z) != 0ULL) p ^= 1u;
                    break;
                }
                case 5: {
                    if ((xw & mask_a) != 0ULL) p ^= 1u;
                    break;
                }
                case 6: {
                    unsigned long long x = xw & mask_a;
                    unsigned long long z = zw & mask_a;
                    if (z != 0ULL && x == 0ULL) p ^= 1u;
                    xw ^= z;
                    break;
                }
                case 7: {
                    unsigned long long x = xw & mask_a;
                    unsigned long long z = zw & mask_a;
                    if (x != 0ULL && z != 0ULL) p ^= 1u;
                    xw ^= z;
                    break;
                }
                case 8: {
                    unsigned int bbit = b & 63u;
                    unsigned long long mask_b = 1ULL << bbit;
                    unsigned long long xa = (xw >> abit) & 1ULL;
                    unsigned long long za = (zw >> abit) & 1ULL;
                    unsigned long long xb = (xw >> bbit) & 1ULL;
                    unsigned long long zb = (zw >> bbit) & 1ULL;
                    if ((xa & zb & (xb ^ za ^ 1ULL)) == 1ULL) p ^= 1u;
                    if (xa == 1ULL) xw ^= mask_b;
                    if (zb == 1ULL) zw ^= mask_a;
                    break;
                }
                case 9: {
                    unsigned int bbit = b & 63u;
                    unsigned long long mask_b = 1ULL << bbit;
                    unsigned long long xa = (xw >> abit) & 1ULL;
                    unsigned long long xb = (xw >> bbit) & 1ULL;
                    unsigned long long za = (zw >> abit) & 1ULL;
                    unsigned long long zb = (zw >> bbit) & 1ULL;
                    if ((xa & xb & (za ^ zb)) == 1ULL) p ^= 1u;
                    if (xb == 1ULL) zw ^= mask_a;
                    if (xa == 1ULL) zw ^= mask_b;
                    break;
                }
                case 10: {
                    unsigned int bbit = b & 63u;
                    unsigned long long mask_b = 1ULL << bbit;
                    unsigned long long xa = (xw >> abit) & 1ULL;
                    unsigned long long xb = (xw >> bbit) & 1ULL;
                    if (xa != xb) { xw ^= mask_a; xw ^= mask_b; }
                    unsigned long long za = (zw >> abit) & 1ULL;
                    unsigned long long zb = (zw >> bbit) & 1ULL;
                    if (za != zb) { zw ^= mask_a; zw ^= mask_b; }
                    break;
                }
                default: break;
            }
        }

        rx[w] = xw;
        rz[w] = zw;
        local_phase_xor ^= p;
    }

    if (num_cross_word > 0) {
        __syncthreads();
        for (int base = 0; base < num_cross_word; base += (int)bsz) {
            int c = base + (int)tid;
            unsigned long long dx_a = 0ULL, dz_a = 0ULL, dx_b = 0ULL, dz_b = 0ULL;
            int aw = 0, bw = 0;
            if (c < num_cross_word) {
                unsigned int opcode = cross_word_flat[c * 4];
                unsigned int a = cross_word_flat[c * 4 + 1];
                unsigned int b = cross_word_flat[c * 4 + 2];
                aw = (int)(a >> 6);
                int abit = (int)(a & 63u);
                unsigned long long mask_a = 1ULL << abit;
                bw = (int)(b >> 6);
                int bbit = (int)(b & 63u);
                unsigned long long mask_b = 1ULL << bbit;
                unsigned long long rx_a = rx[aw];
                unsigned long long rz_a = rz[aw];
                unsigned long long rx_b = rx[bw];
                unsigned long long rz_b = rz[bw];
                if ((rx_a | rz_a | rx_b | rz_b) != 0ULL) {
                    unsigned long long xa = (rx_a >> abit) & 1ULL;
                    unsigned long long za = (rz_a >> abit) & 1ULL;
                    unsigned long long xb = (rx_b >> bbit) & 1ULL;
                    unsigned long long zb = (rz_b >> bbit) & 1ULL;
                    switch (opcode) {
                        case 8: {
                            if ((xa & zb & (xb ^ za ^ 1ULL)) == 1ULL) local_phase_xor ^= 1u;
                            if (xa == 1ULL) dx_b = mask_b;
                            if (zb == 1ULL) dz_a = mask_a;
                            break;
                        }
                        case 9: {
                            if ((xa & xb & (za ^ zb)) == 1ULL) local_phase_xor ^= 1u;
                            if (xb == 1ULL) dz_a = mask_a;
                            if (xa == 1ULL) dz_b = mask_b;
                            break;
                        }
                        case 10: {
                            if (xa != xb) { dx_a = mask_a; dx_b = mask_b; }
                            if (za != zb) { dz_a = mask_a; dz_b = mask_b; }
                            break;
                        }
                        default: break;
                    }
                }
            }
            __syncthreads();
            if (dx_a != 0ULL) atomicXor(&rx[aw], dx_a);
            if (dz_a != 0ULL) atomicXor(&rz[aw], dz_a);
            if (dx_b != 0ULL) atomicXor(&rx[bw], dx_b);
            if (dz_b != 0ULL) atomicXor(&rz[bw], dz_b);
            __syncthreads();
        }
    }

    __shared__ unsigned int warp_xors[32];
    unsigned int phase_xor = stab_reduce_phase_xor(local_phase_xor, tid, bsz, warp_xors);
    if (tid == 0u && (phase_xor & 1u) != 0u) {
        phase[row] ^= 1;
    }
}

// ============================================================================
// Column-major Clifford wave kernels
// ============================================================================
//
// Transpose gate rows [row_start .. row_start + gate_rows) into per-qubit
// 64-row columns `cols[(2*q + half) * cw + rb]` and bit-packed `col_phase[rb]`,
// apply qubit-disjoint waves of Clifford gates with 1 warp per gate across
// `cw` column words, then transpose back.

extern "C" __global__ void stab_transpose_to_cols(
    const unsigned long long * __restrict__ xz,
    const unsigned char * __restrict__ phase,
    unsigned long long * __restrict__ cols,
    unsigned long long * __restrict__ col_phase,
    int num_qubits,
    int num_words,
    int row_start,
    int gate_rows,
    int cw
) {
    int rb = blockIdx.x;
    int w = blockIdx.y;
    int half = blockIdx.z;
    int tid = threadIdx.x;
    int r = rb * 64 + tid;
    int stride = 2 * num_words;
    unsigned long long val = (r < gate_rows)
        ? xz[stab_row(row_start + r, stride) + half * num_words + w]
        : 0ULL;

    __shared__ unsigned int out_lo[64];
    __shared__ unsigned int out_hi[64];
    __shared__ unsigned int p_lo;
    __shared__ unsigned int p_hi;
    int warp = tid >> 5;
    int lane = tid & 31;
    int q_end = num_qubits - w * 64;
    if (q_end > 64) q_end = 64;

    for (int bit = 0; bit < q_end; ++bit) {
        unsigned int m = __ballot_sync(0xffffffffu, (int)((val >> bit) & 1ULL));
        if (lane == 0) {
            if (warp == 0) out_lo[bit] = m;
            else out_hi[bit] = m;
        }
    }
    if (w == 0 && half == 0) {
        int pbit = (r < gate_rows) ? (int)(phase[row_start + r] & 1u) : 0;
        unsigned int pm = __ballot_sync(0xffffffffu, pbit);
        if (lane == 0) {
            if (warp == 0) p_lo = pm;
            else p_hi = pm;
        }
    }
    __syncthreads();
    if (tid < q_end) {
        int q = w * 64 + tid;
        cols[(unsigned long long)(2 * q + half) * (unsigned long long)cw + (unsigned long long)rb] =
            ((unsigned long long)out_hi[tid] << 32) | (unsigned long long)out_lo[tid];
    }
    if (w == 0 && half == 0 && tid == 0) {
        col_phase[rb] = ((unsigned long long)p_hi << 32) | (unsigned long long)p_lo;
    }
}

extern "C" __global__ void stab_apply_colmajor_wave(
    unsigned long long * __restrict__ cols,
    unsigned long long * __restrict__ col_phase,
    int cw,
    const unsigned int * __restrict__ ops,
    int op_start,
    int op_end
) {
    int gate_idx = op_start + blockIdx.x * 4 + (threadIdx.x >> 5);
    if (gate_idx >= op_end) return;
    int lane = threadIdx.x & 31;
    unsigned int opcode = ops[gate_idx * 4];
    unsigned int a = ops[gate_idx * 4 + 1];
    unsigned int b = ops[gate_idx * 4 + 2];

    unsigned long long *xa_col = cols + (unsigned long long)(2u * a) * (unsigned long long)cw;
    unsigned long long *za_col = xa_col + cw;

    if (opcode >= 8u) {
        unsigned long long *xb_col = cols + (unsigned long long)(2u * b) * (unsigned long long)cw;
        unsigned long long *zb_col = xb_col + cw;
        for (int rb = lane; rb < cw; rb += 32) {
            unsigned long long xa = xa_col[rb];
            unsigned long long za = za_col[rb];
            unsigned long long xb = xb_col[rb];
            unsigned long long zb = zb_col[rb];
            unsigned long long dp = 0ULL;
            if (opcode == 8u) {
                dp = xa & zb & ~(xb ^ za);
                xb_col[rb] = xb ^ xa;
                za_col[rb] = za ^ zb;
            } else if (opcode == 9u) {
                dp = xa & xb & (za ^ zb);
                za_col[rb] = za ^ xb;
                zb_col[rb] = zb ^ xa;
            } else if (opcode == 10u) {
                xa_col[rb] = xb;
                xb_col[rb] = xa;
                za_col[rb] = zb;
                zb_col[rb] = za;
            }
            if (dp != 0ULL) atomicXor(&col_phase[rb], dp);
        }
    } else {
        for (int rb = lane; rb < cw; rb += 32) {
            unsigned long long x = xa_col[rb];
            unsigned long long z = za_col[rb];
            unsigned long long dp = 0ULL;
            switch (opcode) {
                case 0u: dp = x & z; xa_col[rb] = z; za_col[rb] = x; break;
                case 1u: dp = x & z; za_col[rb] = z ^ x; break;
                case 2u: z ^= x; dp = x & z; za_col[rb] = z; break;
                case 3u: dp = z; break;
                case 4u: dp = x ^ z; break;
                case 5u: dp = x; break;
                case 6u: dp = z & ~x; xa_col[rb] = x ^ z; break;
                case 7u: dp = x & z; xa_col[rb] = x ^ z; break;
                default: break;
            }
            if (dp != 0ULL) atomicXor(&col_phase[rb], dp);
        }
    }
}

extern "C" __global__ void stab_transpose_from_cols(
    const unsigned long long * __restrict__ cols,
    const unsigned long long * __restrict__ col_phase,
    unsigned long long * __restrict__ xz,
    unsigned char * __restrict__ phase,
    int num_qubits,
    int num_words,
    int row_start,
    int gate_rows,
    int cw
) {
    int rb = blockIdx.x;
    int w = blockIdx.y;
    int half = blockIdx.z;
    int tid = threadIdx.x;
    int q_end = num_qubits - w * 64;
    if (q_end > 64) q_end = 64;
    int live = gate_rows - rb * 64;
    if (live > 64) live = 64;
    int stride = 2 * num_words;

    unsigned long long val = 0ULL;
    if (tid < q_end) {
        int q = w * 64 + tid;
        val = cols[(unsigned long long)(2 * q + half) * (unsigned long long)cw + (unsigned long long)rb];
    }

    __shared__ unsigned int out_lo[64];
    __shared__ unsigned int out_hi[64];
    int warp = tid >> 5;
    int lane = tid & 31;

    for (int bit = 0; bit < live; ++bit) {
        unsigned int m = __ballot_sync(0xffffffffu, (int)((val >> bit) & 1ULL));
        if (lane == 0) {
            if (warp == 0) out_lo[bit] = m;
            else out_hi[bit] = m;
        }
    }
    __syncthreads();
    if (tid < live) {
        int r = row_start + rb * 64 + tid;
        xz[stab_row(r, stride) + half * num_words + w] =
            ((unsigned long long)out_hi[tid] << 32) | (unsigned long long)out_lo[tid];
        if (w == 0 && half == 0) {
            phase[r] = (unsigned char)((col_phase[rb] >> tid) & 1ULL);
        }
    }
}

// ============================================================================
// rowmul_words
// ============================================================================
//
// XOR source row bits into destination row and update destination phase by
// the Aaronson-Gottesman g-function. Mirrors the scalar CPU implementation at
// rowmul_words_scalar in src/backend/stabilizer/kernels/simd.rs exactly:
//
//     let nonzero = (new_x | new_z) & (x1 | z1) & (x2 | z2);
//     let pos = (x1 & z1 & !x2 & z2)
//             | (x1 & !z1 & x2 & z2)
//             | (!x1 & z1 & x2 & !z2);
//     sum += 2 * popcount(pos)
//     sum -= popcount(nonzero)
//
// The per-word sum contributions are aggregated modulo 4 via unsigned wrapping
// arithmetic, matching CPU `u64::wrapping_add` / `wrapping_sub`. Phase update:
//     phase[dst] = ((sum + 2*src_phase + 2*dst_phase) & 3) >= 2.
//
// Launched as a single block per call. Threads partition the word loop by
// `blockDim.x` stride. Reduction proceeds in two stages:
//   1. Per-warp via __shfl_down_sync.
//   2. Across warps via __shared__ memory + a single-warp reduction.
// No cross-block reduction needed; measurement cascades issue one kernel
// launch per (src, dst) pair, so each rowmul is a distinct launch.
// Device helper shared by `stab_rowmul_words`, `stab_measure_cascade`, and
// `stab_measure_deterministic`. XORs `src_row` into `dst_row` word by word
// and computes the g-function phase contribution. Returns the contribution
// modulo 4 on every thread (broadcast via `warp_sums[0]`). Callers supply a
// 32-slot __shared__ buffer and apply `stab_rowmul_phase` on one thread.
__device__ __forceinline__ unsigned long long stab_rowmul_block(
    unsigned long long *xz,
    int num_words,
    int src_row,
    int dst_row,
    int tid,
    int bsz,
    unsigned long long *warp_sums
) {
    int stride = 2 * num_words;
    unsigned long long *src_x = xz + stab_row(src_row, stride);
    unsigned long long *src_z = src_x + num_words;
    unsigned long long *dst_x = xz + stab_row(dst_row, stride);
    unsigned long long *dst_z = dst_x + num_words;

    unsigned long long local_sum = 0ULL;
    for (int w = tid; w < num_words; w += bsz) {
        unsigned long long x1 = src_x[w];
        unsigned long long z1 = src_z[w];
        unsigned long long x2 = dst_x[w];
        unsigned long long z2 = dst_z[w];
        unsigned long long new_x = x1 ^ x2;
        unsigned long long new_z = z1 ^ z2;
        dst_x[w] = new_x;
        dst_z[w] = new_z;

        if ((x1 | z1 | x2 | z2) != 0ULL) {
            unsigned long long nonzero = (new_x | new_z) & (x1 | z1) & (x2 | z2);
            unsigned long long pos = (x1 & z1 & ~x2 & z2)
                                   | (x1 & ~z1 & x2 & z2)
                                   | (~x1 & z1 & x2 & ~z2);
            local_sum += 2ULL * (unsigned long long)__popcll((long long)pos);
            local_sum -= (unsigned long long)__popcll((long long)nonzero);
        }
    }

    for (int off = 16; off > 0; off /= 2) {
        local_sum += __shfl_down_sync(0xffffffffu, local_sum, off);
    }
    int lane = tid & 31;
    int warp = tid >> 5;
    if (lane == 0) warp_sums[warp] = local_sum;
    __syncthreads();
    if (warp == 0) {
        int nwarps = (bsz + 31) >> 5;
        unsigned long long s = (lane < nwarps) ? warp_sums[lane] : 0ULL;
        for (int off = 16; off > 0; off /= 2) {
            s += __shfl_down_sync(0xffffffffu, s, off);
        }
        if (lane == 0) warp_sums[0] = s;
    }
    __syncthreads();
    return warp_sums[0];
}

// Phase byte of `dst_row` after rowmul from `src_row`, given the block's
// g-function sum from `stab_rowmul_block`.
__device__ __forceinline__ void stab_rowmul_phase(
    unsigned char *phase,
    int src_row,
    int dst_row,
    unsigned long long sum
) {
    unsigned long long initial = 2ULL * (unsigned long long)phase[src_row]
                                + 2ULL * (unsigned long long)phase[dst_row];
    unsigned long long total = (sum + initial) & 3ULL;
    phase[dst_row] = (total >= 2ULL) ? 1 : 0;
}

extern "C" __global__ void stab_rowmul_words(
    unsigned long long *xz,
    unsigned char *phase,
    int num_words,
    int src_row,
    int dst_row
) {
    int tid = threadIdx.x;
    int bsz = blockDim.x;
    __shared__ unsigned long long warp_sums[32];
    unsigned long long sum =
        stab_rowmul_block(xz, num_words, src_row, dst_row, tid, bsz, warp_sums);
    if (tid == 0) stab_rowmul_phase(phase, src_row, dst_row, sum);
}

// ============================================================================
// On-device Z-basis measurement
// ============================================================================
//
// Host orchestration (src/backend/stabilizer/mod.rs:apply_measure_gpu):
//   1. Launch stab_measure_find_pivot, dtoh the 1 i32 sentinel.
//   2. If pivot < 2n (random branch):
//        a. Launch stab_measure_cascade (one block per row, 2n blocks).
//        b. Launch stab_measure_fixup (single block).
//      else (deterministic branch):
//        a. Launch stab_measure_deterministic (single block).
//        b. dtoh the 1 u8 outcome.
//
// Random-branch RNG is picked on the host so no cuRAND wiring is required.
// Reset reuses the same path and queues an X onto the Clifford batch queue
// when the outcome is 1.

/// True when stabilizer row `n + i` carries an X-bit at `target`.
__device__ __forceinline__ bool stab_pivot_candidate(
    const unsigned long long *xz,
    int num_qubits,
    int num_words,
    int target,
    int i
) {
    int stride = 2 * num_words;
    unsigned long long bit = 1ULL << (target % 64);
    return (xz[stab_row(num_qubits + i, stride) + target / 64] & bit) != 0ULL;
}

// Rowmul `pivot_row` into row `blockIdx.x` when that row carries an X-bit at `target`.
__device__ __forceinline__ void stab_cascade_body(
    unsigned long long *xz,
    unsigned char *phase,
    int num_qubits,
    int num_words,
    int target,
    int pivot_row
) {
    int r = blockIdx.x;
    if (r >= 2 * num_qubits) return;
    if (r == pivot_row) return;

    int stride = 2 * num_words;
    unsigned long long bit = 1ULL << (target % 64);
    if ((xz[stab_row(r, stride) + target / 64] & bit) == 0ULL) return;

    int tid = threadIdx.x;
    int bsz = blockDim.x;
    __shared__ unsigned long long warp_sums[32];
    unsigned long long sum =
        stab_rowmul_block(xz, num_words, pivot_row, r, tid, bsz, warp_sums);
    if (tid == 0) stab_rowmul_phase(phase, pivot_row, r, sum);
}

// Move the pivot row into its paired destabilizer and install `Z_target` with
// `outcome` as its phase. `outcome` is read on thread 0 only.
__device__ __forceinline__ void stab_fixup_body(
    unsigned long long *xz,
    unsigned char *phase,
    int num_qubits,
    int num_words,
    int target,
    int pivot_row,
    unsigned char outcome
) {
    int tid = threadIdx.x;
    int bsz = blockDim.x;
    int stride = 2 * num_words;
    int destab_row = pivot_row - num_qubits;
    unsigned long long *pivot = xz + stab_row(pivot_row, stride);
    unsigned long long *destab = xz + stab_row(destab_row, stride);

    __shared__ unsigned char pivot_phase_saved;
    if (tid == 0) pivot_phase_saved = phase[pivot_row];
    __syncthreads();

    for (int w = tid; w < stride; w += bsz) {
        destab[w] = pivot[w];
        pivot[w] = 0ULL;
    }
    __syncthreads();

    if (tid == 0) {
        phase[destab_row] = pivot_phase_saved;
        phase[pivot_row] = outcome;
        unsigned long long bit = 1ULL << (target % 64);
        pivot[num_words + target / 64] = bit;
    }
}

// Rowmul into the scratch row every stabilizer whose paired destabilizer carries an
// X-bit at `target`, in row order. Returns the scratch phase, valid on thread 0.
__device__ __forceinline__ unsigned char stab_deterministic_body(
    unsigned long long *xz,
    unsigned char *phase,
    int num_qubits,
    int num_words,
    int target
) {
    int tid = threadIdx.x;
    int bsz = blockDim.x;
    int scratch = 2 * num_qubits;
    int stride = 2 * num_words;
    unsigned long long *scratch_row = xz + stab_row(scratch, stride);

    for (int w = tid; w < stride; w += bsz) {
        scratch_row[w] = 0ULL;
    }
    if (tid == 0) phase[scratch] = 0;
    __syncthreads();

    int word_idx = target / 64;
    unsigned long long bit = 1ULL << (target % 64);
    __shared__ unsigned long long warp_sums[32];

    for (int i = 0; i < num_qubits; ++i) {
        if ((xz[stab_row(i, stride) + word_idx] & bit) == 0ULL) continue;
        int src_row = num_qubits + i;
        unsigned long long sum =
            stab_rowmul_block(xz, num_words, src_row, scratch, tid, bsz, warp_sums);
        if (tid == 0) stab_rowmul_phase(phase, src_row, scratch, sum);
        __syncthreads();
    }
    return phase[scratch];
}

// Scan stabilizer rows n..2n for the minimum row index with an X-bit at
// `target`. `out_pivot` must be initialised to a sentinel >= 2n on the host;
// atomicMin leaves the sentinel untouched when no row carries the X-bit.
extern "C" __global__ void stab_measure_find_pivot(
    const unsigned long long *xz,
    int num_qubits,
    int num_words,
    int target,
    int *out_pivot
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_qubits) return;
    if (stab_pivot_candidate(xz, num_qubits, num_words, target, i)) {
        atomicMin(out_pivot, num_qubits + i);
    }
}

// Rowmul `pivot_row` into every row in [0, 2n) that carries an X-bit at
// `target`, skipping `pivot_row` itself. One block per candidate row; blocks
// that do not carry the X-bit early-exit. `pivot_row` is read-only throughout
// (the fixup kernel runs afterwards and is the only writer).
extern "C" __global__ void stab_measure_cascade(
    unsigned long long *xz,
    unsigned char *phase,
    int num_qubits,
    int num_words,
    int target,
    int pivot_row
) {
    stab_cascade_body(xz, phase, num_qubits, num_words, target, pivot_row);
}

// After the cascade: copy pivot row into the paired destabiliser row
// (`pivot_row - num_qubits`), zero the pivot row, set its Z-bit at `target`,
// and store the measured outcome in the pivot's phase. Single-block launch
// so thread 0 can hand-off the pre-zero phase value via shared memory.
extern "C" __global__ void stab_measure_fixup(
    unsigned long long *xz,
    unsigned char *phase,
    int num_qubits,
    int num_words,
    int target,
    int pivot_row,
    unsigned char outcome
) {
    stab_fixup_body(xz, phase, num_qubits, num_words, target, pivot_row, outcome);
}

// Deterministic branch: build the scratch row at index 2n by serially
// rowmul'ing stabiliser row n+i into it whenever destabiliser row i carries
// an X-bit at `target`. Single block; the serial loop keeps scratch's phase
// consistent across rowmul iterations. Thread 0 writes the scratch phase to
// `out_outcome` on exit.
extern "C" __global__ void stab_measure_deterministic(
    unsigned long long *xz,
    unsigned char *phase,
    int num_qubits,
    int num_words,
    int target,
    unsigned char *out_outcome
) {
    unsigned char outcome =
        stab_deterministic_body(xz, phase, num_qubits, num_words, target);
    if (threadIdx.x == 0) *out_outcome = outcome;
}

// ============================================================================
// Measurement runs
// ============================================================================
//
// A run of `M` measurements on distinct qubits keeps its state in one u32 buffer, so
// collapses chain through stream order with no readback between them:
//
//   run[0]                          cursor: random bits consumed so far
//   run[1 .. 1+M]                   target qubit of measurement m
//   run[1+M .. 1+2M]                pivot row of m, the sentinel 2n until one is found
//   run[1+2M .. 1+2M+ceil(M/32)]    random bits drawn on the host, taken in collapse order
//   then M words                    outcome of m, written by kernels only
//
// Every run kernel takes `m` by value, so a collapse launches with no upload.

__device__ __forceinline__ unsigned int *stab_run_targets(unsigned int *run) {
    return run + 1;
}

__device__ __forceinline__ unsigned int *stab_run_pivots(unsigned int *run, int num_meas) {
    return run + 1 + num_meas;
}

__device__ __forceinline__ unsigned int *stab_run_rand(unsigned int *run, int num_meas) {
    return run + 1 + 2 * num_meas;
}

__device__ __forceinline__ unsigned int *stab_run_outcomes(unsigned int *run, int num_meas) {
    return run + 1 + 2 * num_meas + (num_meas + 31) / 32;
}

// OR (`use_xor` false) or XOR (`use_xor` true) of `v` over the block, returned on
// every thread. `buf` is a 32-slot shared buffer.
__device__ __forceinline__ unsigned long long stab_reduce_bits(
    unsigned long long v,
    bool use_xor,
    unsigned int tid,
    unsigned int bsz,
    unsigned long long *buf
) {
    for (int off = 16; off > 0; off /= 2) {
        unsigned long long o = __shfl_down_sync(0xffffffffu, v, off);
        v = use_xor ? (v ^ o) : (v | o);
    }
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;
    if (lane == 0u) buf[warp] = v;
    __syncthreads();
    if (warp == 0u) {
        unsigned int nwarps = (bsz + 31u) >> 5;
        unsigned long long s = (lane < nwarps) ? buf[lane] : 0ULL;
        for (int off = 16; off > 0; off /= 2) {
            unsigned long long o = __shfl_down_sync(0xffffffffu, s, off);
            s = use_xor ? (s ^ o) : (s | o);
        }
        if (lane == 0u) buf[0] = s;
    }
    __syncthreads();
    return buf[0];
}

// Block `w` stores the OR of X word `w` over the stabilizer rows. A qubit whose bit
// is clear commutes with every stabilizer, so its measurement is deterministic.
extern "C" __global__ void stab_run_random_mask(
    const unsigned long long *xz,
    int num_qubits,
    int num_words,
    unsigned long long *mask
) {
    int w = blockIdx.x;
    if (w >= num_words) return;
    unsigned int tid = threadIdx.x;
    unsigned int bsz = blockDim.x;
    int stride = 2 * num_words;
    unsigned long long acc = 0ULL;
    for (int i = (int)tid; i < num_qubits; i += (int)bsz) {
        acc |= xz[stab_row(num_qubits + i, stride) + w];
    }
    __shared__ unsigned long long buf[32];
    unsigned long long total = stab_reduce_bits(acc, false, tid, bsz, buf);
    if (tid == 0u) mask[w] = total;
}

extern "C" __global__ void stab_run_find_pivot(
    const unsigned long long *xz,
    int num_qubits,
    int num_words,
    unsigned int *run,
    int num_meas,
    int m
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_qubits) return;
    int target = (int)stab_run_targets(run)[m];
    if (stab_pivot_candidate(xz, num_qubits, num_words, target, i)) {
        atomicMin(&stab_run_pivots(run, num_meas)[m], (unsigned int)(num_qubits + i));
    }
}

// A no-op when measurement `m` turned deterministic after an earlier collapse.
extern "C" __global__ void stab_run_cascade(
    unsigned long long *xz,
    unsigned char *phase,
    int num_qubits,
    int num_words,
    unsigned int *run,
    int num_meas,
    int m
) {
    unsigned int pivot = stab_run_pivots(run, num_meas)[m];
    if (pivot >= (unsigned int)(2 * num_qubits)) return;
    int target = (int)stab_run_targets(run)[m];
    stab_cascade_body(xz, phase, num_qubits, num_words, target, (int)pivot);
}

// Takes random bit `cursor` as the outcome of `m`, records it, and advances the cursor.
extern "C" __global__ void stab_run_fixup(
    unsigned long long *xz,
    unsigned char *phase,
    int num_qubits,
    int num_words,
    unsigned int *run,
    int num_meas,
    int m
) {
    unsigned int pivot = stab_run_pivots(run, num_meas)[m];
    if (pivot >= (unsigned int)(2 * num_qubits)) return;
    int target = (int)stab_run_targets(run)[m];
    unsigned char outcome = 0;
    if (threadIdx.x == 0) {
        unsigned int c = run[0];
        outcome = (unsigned char)((stab_run_rand(run, num_meas)[c >> 5] >> (c & 31u)) & 1u);
        stab_run_outcomes(run, num_meas)[m] = outcome;
        run[0] = c + 1u;
    }
    stab_fixup_body(xz, phase, num_qubits, num_words, target, (int)pivot, outcome);
}

// Multi-block deterministic outcome for every uncollapsed measurement in a run,
// holding each block's 2*num_words scratch row in dynamic shared memory.
extern "C" __global__ void stab_run_deterministic_batch(
    const unsigned long long * __restrict__ xz,
    const unsigned char * __restrict__ phase,
    int num_qubits,
    int num_words,
    unsigned int * __restrict__ run,
    int num_meas
) {
    extern __shared__ unsigned long long smem[];
    int m = blockIdx.x;
    if (m >= num_meas) return;
    if (stab_run_pivots(run, num_meas)[m] < (unsigned int)(2 * num_qubits)) return;

    int tid = threadIdx.x;
    int bsz = blockDim.x;
    int target = (int)stab_run_targets(run)[m];
    int word_idx = target / 64;
    unsigned long long bit = 1ULL << (target % 64);
    int stride = 2 * num_words;

    unsigned long long *sx = smem;
    unsigned long long *sz = smem + num_words;
    for (int w = tid; w < num_words; w += bsz) {
        sx[w] = 0ULL;
        sz[w] = 0ULL;
    }
    __syncthreads();

    __shared__ unsigned long long warp_sums[32];
    unsigned char acc_phase = 0;

    for (int i = 0; i < num_qubits; ++i) {
        if ((xz[stab_row(i, stride) + word_idx] & bit) == 0ULL) continue;
        int src_row = num_qubits + i;
        const unsigned long long *src_x = xz + stab_row(src_row, stride);
        const unsigned long long *src_z = src_x + num_words;

        unsigned long long local_sum = 0ULL;
        for (int w = tid; w < num_words; w += bsz) {
            unsigned long long x1 = src_x[w];
            unsigned long long z1 = src_z[w];
            unsigned long long x2 = sx[w];
            unsigned long long z2 = sz[w];
            unsigned long long nx = x1 ^ x2;
            unsigned long long nz = z1 ^ z2;
            sx[w] = nx;
            sz[w] = nz;
            if ((x1 | z1 | x2 | z2) != 0ULL) {
                unsigned long long nonzero = (nx | nz) & (x1 | z1) & (x2 | z2);
                unsigned long long pos = (x1 & z1 & ~x2 & z2)
                                       | (x1 & ~z1 & x2 & z2)
                                       | (~x1 & z1 & x2 & ~z2);
                local_sum += 2ULL * (unsigned long long)__popcll((long long)pos);
                local_sum -= (unsigned long long)__popcll((long long)nonzero);
            }
        }
        for (int off = 16; off > 0; off /= 2) {
            local_sum += __shfl_down_sync(0xffffffffu, local_sum, off);
        }
        int lane = tid & 31;
        int warp = tid >> 5;
        if (lane == 0) warp_sums[warp] = local_sum;
        __syncthreads();
        if (warp == 0) {
            int nwarps = (bsz + 31) >> 5;
            unsigned long long s = (lane < nwarps) ? warp_sums[lane] : 0ULL;
            for (int off = 16; off > 0; off /= 2) {
                s += __shfl_down_sync(0xffffffffu, s, off);
            }
            if (lane == 0) {
                unsigned long long initial =
                    2ULL * (unsigned long long)phase[src_row]
                    + 2ULL * (unsigned long long)acc_phase;
                unsigned long long total = (s + initial) & 3ULL;
                acc_phase = (total >= 2ULL) ? 1 : 0;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        stab_run_outcomes(run, num_meas)[m] = (unsigned int)acc_phase;
    }
}

// Serial deterministic outcome of measurement `m`, for a state that keeps X support.
extern "C" __global__ void stab_run_deterministic(
    unsigned long long *xz,
    unsigned char *phase,
    int num_qubits,
    int num_words,
    unsigned int *run,
    int num_meas,
    int m
) {
    int target = (int)stab_run_targets(run)[m];
    unsigned char outcome =
        stab_deterministic_body(xz, phase, num_qubits, num_words, target);
    if (threadIdx.x == 0) stab_run_outcomes(run, num_meas)[m] = outcome;
}

// Block `w` stores the XOR of X word `w` over the destabilizer rows whose paired
// stabilizer carries phase -1. With every stabilizer diagonal, a deterministic outcome
// on qubit q is bit q of that word: multiplying the selected stabilizers adds no
// phase, so only their signs count.
extern "C" __global__ void stab_run_det_accumulate(
    const unsigned long long *xz,
    const unsigned char *phase,
    int num_qubits,
    int num_words,
    unsigned long long *acc
) {
    int w = blockIdx.x;
    if (w >= num_words) return;
    unsigned int tid = threadIdx.x;
    unsigned int bsz = blockDim.x;
    int stride = 2 * num_words;
    unsigned long long a = 0ULL;
    for (int i = (int)tid; i < num_qubits; i += (int)bsz) {
        if (phase[num_qubits + i] != 0) a ^= xz[stab_row(i, stride) + w];
    }
    __shared__ unsigned long long buf[32];
    unsigned long long total = stab_reduce_bits(a, true, tid, bsz, buf);
    if (tid == 0u) acc[w] = total;
}

// Outcome of every measurement left without a pivot, read off `acc`.
extern "C" __global__ void stab_run_det_outcomes(
    const unsigned long long *acc,
    int num_qubits,
    unsigned int *run,
    int num_meas
) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= num_meas) return;
    if (stab_run_pivots(run, num_meas)[m] < (unsigned int)(2 * num_qubits)) return;
    unsigned int q = stab_run_targets(run)[m];
    stab_run_outcomes(run, num_meas)[m] = (unsigned int)((acc[q >> 6] >> (q & 63u)) & 1ULL);
}

// ============================================================================
// CX chains
// ============================================================================
//
// `CX(k, k + 1)` for `k` in `start..end`, in that order, with one thread per row walking
// words `start / 64 ..= end / 64` in series. Port of `apply_cx_chain` and
// `GateRows::apply_cx_chain_run` in src/backend/stabilizer/kernels/batch.rs.

// The chain over bits `first..last` of one word. Control k reads the prefix parity of
// the original X bits from `first`, each target's bits are the originals, and each
// control's Z bit is still its original, so every phase term comes from the input
// words alone.
__device__ __forceinline__ void stab_cx_chain_word(
    unsigned long long *xw,
    unsigned long long *zw,
    unsigned int *p,
    int first,
    int last
) {
    unsigned long long range = (~0ULL >> (63 - last)) & (~0ULL << first);
    unsigned long long controls = range & ~(1ULL << last);
    unsigned long long prefix = *xw & range;
    prefix ^= prefix << 1;
    prefix ^= prefix << 2;
    prefix ^= prefix << 4;
    prefix ^= prefix << 8;
    prefix ^= prefix << 16;
    prefix ^= prefix << 32;
    prefix &= range;
    unsigned long long z = *zw;
    unsigned long long x = *xw;
    unsigned long long terms = prefix & controls & (z >> 1) & ~((x >> 1) ^ z);
    *p ^= (unsigned int)__popcll((long long)terms) & 1u;
    *xw = (x & ~range) | prefix;
    *zw = (z & ~controls) | ((z ^ (z >> 1)) & controls);
}

// The prefix parity of each word carries into the next word's low bit, and the gate
// across the boundary runs between the two words: its control is that carry, its
// target's bits are read before anything touches them, and its control's Z bit is
// the original because the chain inside a word never writes the last bit of its range.
extern "C" __global__ void stab_apply_cx_chain(
    unsigned long long *xz,
    unsigned char *phase,
    int row_start,
    int num_rows,
    int num_words,
    int start,
    int end
) {
    int local_row = blockIdx.x * blockDim.x + threadIdx.x;
    if (local_row >= num_rows) return;
    int row = row_start + local_row;
    unsigned long long *rx = xz + stab_row(row, 2 * num_words);
    unsigned long long *rz = rx + num_words;
    int ws = start / 64;
    int we = end / 64;
    unsigned int p = 0u;
    unsigned long long carry = 0ULL;
    for (int w = ws; w <= we; ++w) {
        int lo = (w == ws) ? start % 64 : 0;
        int hi = (w == we) ? end % 64 : 63;
        unsigned long long z_next = (w < we) ? (rz[w + 1] & 1ULL) : 0ULL;
        unsigned long long xw = rx[w] ^ carry;
        unsigned long long zw = rz[w];
        if ((xw | zw) == 0ULL && z_next == 0ULL) {
            if (carry != 0ULL) rx[w] = 0ULL;
            carry = 0ULL;
            continue;
        }
        stab_cx_chain_word(&xw, &zw, &p, lo, hi);
        if (w < we) {
            unsigned long long x_next = rx[w + 1] & 1ULL;
            unsigned long long control = xw >> 63;
            unsigned long long z_control = zw >> 63;
            p ^= (unsigned int)((control & z_next & ~(x_next ^ z_control)) & 1ULL);
            zw ^= z_next << 63;
            carry = control;
        }
        rx[w] = xw;
        rz[w] = zw;
    }
    if (p != 0u) phase[row] ^= 1;
}
