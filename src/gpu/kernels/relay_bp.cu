// SMEM resident 1-shot-per-CTA fp16 check-layered min-sum and disordered memory
// Relay-BP kernel for sparse QEC Tanner graphs.
//
// Zero external CUDA headers: fp16 conversions use inline PTX (`cvt.rn.f16.f32` and
// `cvt.f32.f16`), which NVRTC lowers directly to single-instruction SASS on sm_60+.

__device__ __forceinline__ unsigned short bp_f32_to_f16(float x) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
    return h;
}

__device__ __forceinline__ float bp_f16_to_f32(unsigned short h) {
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(h));
    return x;
}

__device__ __forceinline__ float bp_clampf(float x, float lim) {
    return fminf(fmaxf(x, -lim), lim);
}

// Deterministic column memory weight in [-0.24, 0.66] for Relay-BP leg >= 1,
// matching `src/qec/bposd/bp.rs::relay_gamma`.
__device__ __forceinline__ float bp_relay_gamma(int leg, int col) {
    unsigned long long x =
        ((unsigned long long)(unsigned int)leg * 0x9E3779B97F4A7C15ULL) ^
        (((unsigned long long)(unsigned int)col + 1ULL) * 0xBF58476D1CE4E5B9ULL);
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x ^= (x >> 31);
    float u = (float)(unsigned int)(x >> 40) * (1.0f / 16777216.0f);
    return -0.24f + 0.90f * u;
}

__device__ __forceinline__ void bp_emit_converged_obs(
    const unsigned short * __restrict__ post_h,
    const unsigned long long * __restrict__ col_obs,
    int num_cols,
    int obs_words,
    int local_shot,
    int tid,
    int nthreads,
    unsigned long long *warp_xor,
    unsigned long long * __restrict__ out_obs)
{
    int lane = tid & 31;
    int warp = tid >> 5;
    int nwarps = nthreads >> 5;
    for (int w = 0; w < obs_words; ++w) {
        unsigned long long acc = 0ULL;
        for (int col = tid; col < num_cols; col += nthreads) {
            if (bp_f16_to_f32(post_h[col]) < 0.0f) {
                acc ^= __ldg(
                    col_obs + (unsigned long long)col * (unsigned long long)obs_words
                    + (unsigned long long)w
                );
            }
        }
        acc ^= __shfl_xor_sync(0xFFFFFFFFU, acc, 16);
        acc ^= __shfl_xor_sync(0xFFFFFFFFU, acc, 8);
        acc ^= __shfl_xor_sync(0xFFFFFFFFU, acc, 4);
        acc ^= __shfl_xor_sync(0xFFFFFFFFU, acc, 2);
        acc ^= __shfl_xor_sync(0xFFFFFFFFU, acc, 1);
        if (lane == 0) {
            warp_xor[warp] = acc;
        }
        __syncthreads();
        if (tid == 0) {
            unsigned long long total = 0ULL;
            for (int wp = 0; wp < nwarps; ++wp) {
                total ^= warp_xor[wp];
            }
            out_obs[
                (unsigned long long)local_shot * (unsigned long long)obs_words
                + (unsigned long long)w
            ] = total;
        }
        __syncthreads();
    }
}

extern "C" __global__ void bp_smem_shot_relay_fp16(
    const unsigned int * __restrict__ check_offsets,
    const unsigned int * __restrict__ slot_column,
    const unsigned int * __restrict__ color_offsets,
    const unsigned int * __restrict__ check_to_orig,
    const unsigned short * __restrict__ prior_h,
    const unsigned long long * __restrict__ col_obs,
    const unsigned long long * __restrict__ syn_words,
    int num_checks,
    int num_cols,
    int nnz,
    int num_colors,
    int obs_words,
    int max_iters,
    int relay_legs,
    float scaling,
    int nonnegative_priors,
    int has_deg1,
    int is_meas_major,
    int syn_stride_words,
    int shot_offset,
    int chunk_shots,
    int post_cap,
    unsigned long long * __restrict__ out_obs,
    unsigned int * __restrict__ unconv_count,
    unsigned int * __restrict__ unconv_shots,
    unsigned short * __restrict__ unconv_post_h)
{
    int local_shot = (int)blockIdx.x;
    if (local_shot >= chunk_shots) return;

    int global_shot = shot_offset + local_shot;
    int tid = (int)threadIdx.x;
    int nthreads = (int)blockDim.x;

    __shared__ unsigned long long warp_xor[4];
    __shared__ unsigned int s_slot;
    extern __shared__ unsigned char bp_smem[];

    size_t off = 0;
    unsigned short *post_h = (unsigned short *)(bp_smem + off);
    off += (size_t)((num_cols * 2 + 3) & ~3);
    unsigned short *c2v_h = (unsigned short *)(bp_smem + off);
    off += (size_t)((nnz * 2 + 3) & ~3);
    unsigned short *mem_h = (relay_legs > 0) ? (unsigned short *)(bp_smem + off) : (unsigned short *)0;
    if (relay_legs > 0) {
        off += (size_t)((num_cols * 2 + 3) & ~3);
    }
    unsigned int *syn_bits = (unsigned int *)(bp_smem + off);
    int syn_u32 = (num_checks + 31) >> 5;

    // Load the shot syndrome in color check order and detect trivial zero syndromes.
    int local_any = 0;
    if (is_meas_major != 0) {
        unsigned long long sw = (unsigned long long)(global_shot >> 6);
        unsigned int sb = (unsigned int)(global_shot & 63);
        unsigned long long stride = (unsigned long long)syn_stride_words;
        for (int w = tid; w < syn_u32; w += nthreads) {
            unsigned int word = 0U;
            int base_c = w << 5;
            int lim = num_checks - base_c;
            if (lim > 32) lim = 32;
            for (int b = 0; b < lim; ++b) {
                unsigned int orig = __ldg(check_to_orig + base_c + b);
                unsigned long long raw = __ldg(syn_words + (unsigned long long)orig * stride + sw);
                if ((raw >> sb) & 1ULL) {
                    word |= (1U << b);
                }
            }
            syn_bits[w] = word;
            local_any |= (word != 0U);
        }
    } else {
        const unsigned long long *shot_row =
            syn_words + (unsigned long long)global_shot * (unsigned long long)syn_stride_words;
        for (int w = tid; w < syn_u32; w += nthreads) {
            unsigned int word = 0U;
            int base_c = w << 5;
            int lim = num_checks - base_c;
            if (lim > 32) lim = 32;
            for (int b = 0; b < lim; ++b) {
                unsigned int orig = __ldg(check_to_orig + base_c + b);
                unsigned long long raw = __ldg(shot_row + (orig >> 6));
                if ((raw >> (orig & 63U)) & 1ULL) {
                    word |= (1U << b);
                }
            }
            syn_bits[w] = word;
            local_any |= (word != 0U);
        }
    }

    int any_defect = __syncthreads_or(local_any);
    if (!any_defect && nonnegative_priors != 0) {
        for (int w = tid; w < obs_words; w += nthreads) {
            out_obs[
                (unsigned long long)local_shot * (unsigned long long)obs_words
                + (unsigned long long)w
            ] = 0ULL;
        }
        return;
    }

    for (int col = tid; col < num_cols; col += nthreads) {
        post_h[col] = __ldg(prior_h + col);
    }
    for (int e = tid; e < nnz; e += nthreads) {
        c2v_h[e] = 0U;
    }
    __syncthreads();

    if (nonnegative_priors == 0) {
        int unsat0 = 0;
        for (int c = tid; c < num_checks; c += nthreads) {
            unsigned int begin = __ldg(check_offsets + c);
            unsigned int end = __ldg(check_offsets + c + 1);
            unsigned int parity = 0U;
            for (unsigned int e = begin; e < end; ++e) {
                unsigned int col = __ldg(slot_column + e);
                parity ^= (bp_f16_to_f32(post_h[col]) < 0.0f) ? 1U : 0U;
            }
            unsigned int sbit = (syn_bits[c >> 5] >> (c & 31)) & 1U;
            unsat0 |= (parity != sbit);
        }
        if (!__syncthreads_or(unsat0)) {
            bp_emit_converged_obs(
                post_h, col_obs, num_cols, obs_words, local_shot, tid, nthreads, warp_xor, out_obs
            );
            return;
        }
    }

    const float q_lim = 32.0f;
    const float post_lim = (has_deg1 != 0) ? 1024.0f : 32.0f;
    const float deg1_llr = 512.0f;

    int converged = 0;
    for (int leg = 0; leg <= relay_legs; ++leg) {
        if (leg > 0) {
            for (int col = tid; col < num_cols; col += nthreads) {
                float p = bp_f16_to_f32(__ldg(prior_h + col));
                float g = bp_relay_gamma(leg, col);
                float clamped = bp_clampf(bp_f16_to_f32(post_h[col]), q_lim);
                float m = bp_clampf(fmaf(1.0f - g, p, g * clamped), q_lim);
                unsigned short mh = bp_f32_to_f16(m);
                mem_h[col] = mh;
                post_h[col] = mh;
            }
            for (int e = tid; e < nnz; e += nthreads) {
                c2v_h[e] = 0U;
            }
            __syncthreads();
        }

        for (int iter = 0; iter < max_iters; ++iter) {
            for (int color = 0; color < num_colors; ++color) {
                unsigned int c_begin = __ldg(color_offsets + color);
                unsigned int c_end = __ldg(color_offsets + color + 1);
                for (unsigned int c = c_begin + (unsigned int)tid;
                     c < c_end;
                     c += (unsigned int)nthreads)
                {
                    unsigned int begin = __ldg(check_offsets + c);
                    unsigned int end = __ldg(check_offsets + c + 1);
                    unsigned int deg = end - begin;
                    if (deg == 0U) continue;
                    unsigned int sbit = (syn_bits[c >> 5] >> (c & 31)) & 1U;
                    if (deg == 1U) {
                        unsigned int col = __ldg(slot_column + begin);
                        float q = bp_f16_to_f32(post_h[col]) - bp_f16_to_f32(c2v_h[begin]);
                        float new_c2v = sbit ? -deg1_llr : deg1_llr;
                        c2v_h[begin] = bp_f32_to_f16(new_c2v);
                        post_h[col] = bp_f32_to_f16(bp_clampf(q + new_c2v, post_lim));
                        continue;
                    }
                    unsigned int neg = sbit;
                    float min1 = 1.0e30f;
                    float min2 = 1.0e30f;
                    unsigned int arg_e = begin;
                    for (unsigned int e = begin; e < end; ++e) {
                        unsigned int col = __ldg(slot_column + e);
                        float q = bp_clampf(
                            bp_f16_to_f32(post_h[col]) - bp_f16_to_f32(c2v_h[e]),
                            q_lim
                        );
                        neg ^= (q < 0.0f) ? 1U : 0U;
                        float mag = fabsf(q);
                        if (mag < min1) {
                            min2 = min1;
                            min1 = mag;
                            arg_e = e;
                        } else if (mag < min2) {
                            min2 = mag;
                        }
                    }
                    float s_min1 = scaling * min1;
                    float s_min2 = scaling * min2;
                    for (unsigned int e = begin; e < end; ++e) {
                        unsigned int col = __ldg(slot_column + e);
                        float q_raw = bp_f16_to_f32(post_h[col]) - bp_f16_to_f32(c2v_h[e]);
                        float q = bp_clampf(q_raw, q_lim);
                        float mag = (e == arg_e) ? s_min2 : s_min1;
                        unsigned int sneg = neg ^ ((q < 0.0f) ? 1U : 0U);
                        float new_c2v = sneg ? -mag : mag;
                        float new_post = bp_clampf(q_raw + new_c2v, post_lim);
                        c2v_h[e] = bp_f32_to_f16(new_c2v);
                        post_h[col] = bp_f32_to_f16(new_post);
                    }
                }
                __syncthreads();
            }

            int unsat = 0;
            for (int c = tid; c < num_checks; c += nthreads) {
                unsigned int begin = __ldg(check_offsets + c);
                unsigned int end = __ldg(check_offsets + c + 1);
                unsigned int parity = 0U;
                for (unsigned int e = begin; e < end; ++e) {
                    unsigned int col = __ldg(slot_column + e);
                    parity ^= (bp_f16_to_f32(post_h[col]) < 0.0f) ? 1U : 0U;
                }
                unsigned int sbit = (syn_bits[c >> 5] >> (c & 31)) & 1U;
                unsat |= (parity != sbit);
            }
            if (!__syncthreads_or(unsat)) {
                converged = 1;
                break;
            }

            if (leg > 0 && iter + 1 < max_iters) {
                for (int col = tid; col < num_cols; col += nthreads) {
                    float p = bp_f16_to_f32(__ldg(prior_h + col));
                    float g = bp_relay_gamma(leg, col);
                    float old_mem = bp_f16_to_f32(mem_h[col]);
                    float cur_post = bp_f16_to_f32(post_h[col]);
                    float clamped = bp_clampf(cur_post, q_lim);
                    float new_mem = bp_clampf(fmaf(1.0f - g, p, g * clamped), q_lim);
                    mem_h[col] = bp_f32_to_f16(new_mem);
                    post_h[col] = bp_f32_to_f16(bp_clampf(cur_post + (new_mem - old_mem), post_lim));
                }
                __syncthreads();
            }
        }
        if (converged != 0) break;
    }

    if (converged != 0) {
        bp_emit_converged_obs(
            post_h, col_obs, num_cols, obs_words, local_shot, tid, nthreads, warp_xor, out_obs
        );
        return;
    }

    if (tid == 0) {
        unsigned int slot = atomicAdd(unconv_count, 1U);
        unconv_shots[slot] = (unsigned int)local_shot;
        s_slot = slot;
    }
    for (int w = tid; w < obs_words; w += nthreads) {
        out_obs[
            (unsigned long long)local_shot * (unsigned long long)obs_words
            + (unsigned long long)w
        ] = 0ULL;
    }
    __syncthreads();
    unsigned int slot = s_slot;
    if ((int)slot < post_cap) {
        unsigned short *dst =
            unconv_post_h + (unsigned long long)slot * (unsigned long long)num_cols;
        for (int col = tid; col < num_cols; col += nthreads) {
            dst[col] = post_h[col];
        }
    }
}
