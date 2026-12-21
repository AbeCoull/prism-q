//! GPU launchers and fp16 helpers for SMEM-resident Relay-BP decoding.

use cudarc::driver::{LaunchConfig, PushKernelArg};

use crate::error::Result;
use crate::gpu::{GpuBuffer, GpuContext};

use super::{launch_counted, require_i32, require_u32, stream_and_fn};

pub(crate) const KERNEL_SOURCE: &str = include_str!("relay_bp.cu");

/// Strict upper bound on dynamic shared memory per CTA for GPU Relay-BP (96 KiB).
pub(crate) const MAX_SMEM_BYTES: usize = 96 * 1024;

#[inline]
const fn align4(n: usize) -> usize {
    (n + 3) & !3
}

/// Dynamic shared memory in bytes required by `bp_smem_shot_relay_fp16` for one shot.
pub(crate) const fn smem_bytes_for_graph(
    num_checks: usize,
    num_cols: usize,
    nnz: usize,
    use_relay: bool,
) -> usize {
    let post = align4(num_cols * 2);
    let c2v = align4(nnz * 2);
    let mem = if use_relay { align4(num_cols * 2) } else { 0 };
    let syn = num_checks.div_ceil(32) * 4;
    post + c2v + mem + syn
}

/// IEEE 754 binary32 to binary16 round-to-nearest-even conversion (host side).
#[inline]
pub(crate) fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 0xFF {
        if frac != 0 {
            return sign | 0x7E00 | ((frac >> 13) as u16).max(1);
        }
        return sign | 0x7C00;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased < -14 {
        if unbiased < -25 {
            return sign;
        }
        let mant = frac | 0x0080_0000;
        let shift = (-14 - unbiased) as u32 + 13;
        let half = 1u32 << (shift - 1);
        let rem = mant & ((1u32 << shift) - 1);
        let mut out = mant >> shift;
        if rem > half || (rem == half && (out & 1) != 0) {
            out += 1;
        }
        return sign | (out as u16);
    }

    let h_exp = ((unbiased + 15) as u32) << 10;
    let h_frac = frac >> 13;
    let rem = frac & 0x1FFF;
    let mut combined = h_exp | h_frac;
    if rem > 0x1000 || (rem == 0x1000 && (combined & 1) != 0) {
        combined += 1;
    }
    sign | (combined as u16)
}

/// IEEE 754 binary16 to binary32 exact conversion (host side).
#[inline]
pub(crate) fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from((bits >> 10) & 0x1F);
    let frac = u32::from(bits & 0x03FF);

    let out = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e = -14i32;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 0x1F {
        sign | 0x7F80_0000 | (frac << 13)
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    };
    f32::from_bits(out)
}

/// Device-resident Tanner graph arrays and reusable per-chunk buffers for SMEM Relay-BP.
pub(crate) struct GpuRelayBpGraph {
    pub(crate) check_offsets: GpuBuffer<u32>,
    pub(crate) slot_column: GpuBuffer<u32>,
    pub(crate) color_offsets: GpuBuffer<u32>,
    pub(crate) check_to_orig: GpuBuffer<u32>,
    pub(crate) prior_h: GpuBuffer<u16>,
    pub(crate) col_obs: GpuBuffer<u64>,
    pub(crate) num_checks: usize,
    pub(crate) num_cols: usize,
    pub(crate) nnz: usize,
    pub(crate) num_colors: usize,
    pub(crate) obs_words: usize,
    pub(crate) has_deg1: bool,
    pub(crate) block_threads: u32,
}

/// Arguments for one chunk launch of `bp_smem_shot_relay_fp16`.
pub(crate) struct RelayBpLaunch<'a> {
    pub(crate) graph: &'a GpuRelayBpGraph,
    pub(crate) syn_words: &'a GpuBuffer<u64>,
    pub(crate) is_meas_major: bool,
    pub(crate) syn_stride_words: usize,
    pub(crate) shot_offset: usize,
    pub(crate) chunk_shots: usize,
    pub(crate) max_iters: usize,
    pub(crate) relay_legs: usize,
    pub(crate) scaling: f32,
    pub(crate) nonnegative_priors: bool,
    pub(crate) smem_bytes: usize,
    pub(crate) post_cap: usize,
    pub(crate) out_obs: &'a mut GpuBuffer<u64>,
    pub(crate) unconv_count: &'a mut GpuBuffer<u32>,
    pub(crate) unconv_shots: &'a mut GpuBuffer<u32>,
    pub(crate) unconv_post_h: &'a mut GpuBuffer<u16>,
}

pub(crate) fn launch_relay_bp_smem_fp16(ctx: &GpuContext, args: RelayBpLaunch<'_>) -> Result<()> {
    if args.chunk_shots == 0 {
        return Ok(());
    }
    let device = ctx.device();
    let (stream, func) = stream_and_fn(ctx, "bp_smem_shot_relay_fp16")?;
    let g = args.graph;

    let num_checks_i = require_i32("bp_smem_shot_relay_fp16", "num_checks", g.num_checks)?;
    let num_cols_i = require_i32("bp_smem_shot_relay_fp16", "num_cols", g.num_cols)?;
    let nnz_i = require_i32("bp_smem_shot_relay_fp16", "nnz", g.nnz)?;
    let num_colors_i = require_i32("bp_smem_shot_relay_fp16", "num_colors", g.num_colors)?;
    let obs_words_i = require_i32("bp_smem_shot_relay_fp16", "obs_words", g.obs_words)?;
    let max_iters_i = require_i32("bp_smem_shot_relay_fp16", "max_iters", args.max_iters)?;
    let relay_legs_i = require_i32("bp_smem_shot_relay_fp16", "relay_legs", args.relay_legs)?;
    let nonneg_i = i32::from(args.nonnegative_priors);
    let has_deg1_i = i32::from(g.has_deg1);
    let is_mm_i = i32::from(args.is_meas_major);
    let stride_i = require_i32(
        "bp_smem_shot_relay_fp16",
        "syn_stride_words",
        args.syn_stride_words,
    )?;
    let shot_off_i = require_i32("bp_smem_shot_relay_fp16", "shot_offset", args.shot_offset)?;
    let chunk_i = require_i32("bp_smem_shot_relay_fp16", "chunk_shots", args.chunk_shots)?;
    let post_cap_i = require_i32("bp_smem_shot_relay_fp16", "post_cap", args.post_cap)?;
    let grid_x = require_u32("bp_smem_shot_relay_fp16", "chunk_shots", args.chunk_shots)?;
    let smem_u32 = require_u32("bp_smem_shot_relay_fp16", "smem_bytes", args.smem_bytes)?;

    debug_assert!(matches!(g.block_threads, 32 | 64 | 128));
    let cfg = LaunchConfig {
        grid_dim: (grid_x, 1, 1),
        block_dim: (g.block_threads, 1, 1),
        shared_mem_bytes: smem_u32,
    };

    let mut builder = stream.launch_builder(&func);
    builder
        .arg(g.check_offsets.raw())
        .arg(g.slot_column.raw())
        .arg(g.color_offsets.raw())
        .arg(g.check_to_orig.raw())
        .arg(g.prior_h.raw())
        .arg(g.col_obs.raw())
        .arg(args.syn_words.raw())
        .arg(&num_checks_i)
        .arg(&num_cols_i)
        .arg(&nnz_i)
        .arg(&num_colors_i)
        .arg(&obs_words_i)
        .arg(&max_iters_i)
        .arg(&relay_legs_i)
        .arg(&args.scaling)
        .arg(&nonneg_i)
        .arg(&has_deg1_i)
        .arg(&is_mm_i)
        .arg(&stride_i)
        .arg(&shot_off_i)
        .arg(&chunk_i)
        .arg(&post_cap_i)
        .arg(args.out_obs.raw_mut())
        .arg(args.unconv_count.raw_mut())
        .arg(args.unconv_shots.raw_mut())
        .arg(args.unconv_post_h.raw_mut());

    // SAFETY: kernel signature matches the argument list in order and type; every graph
    // buffer matches the dimensions of `g`, `out_obs` holds `chunk_shots * obs_words`
    // words, `unconv_shots` holds `chunk_shots` u32s, `unconv_post_h` holds
    // `post_cap * num_cols` u16s, and dynamic SMEM is sized by `smem_bytes_for_graph`.
    unsafe { launch_counted(builder, cfg, "bp_smem_shot_relay_fp16", device, 1) }
}

#[cfg(test)]
mod tests {
    use super::{f16_bits_to_f32, f32_to_f16_bits, smem_bytes_for_graph};

    #[test]
    fn fp16_roundtrip_covers_qec_llr_range_and_specials() {
        let samples = [
            0.0f32, -0.0, 1.0, -1.0, 0.625, -0.24, 0.66, 9.210_24, -9.210_24, 32.0, -32.0, 512.0,
            -512.0, 1024.0, -1024.0, 65504.0, -65504.0, 1e-4, -1e-4,
        ];
        for &v in &samples {
            let h = f32_to_f16_bits(v);
            let back = f16_bits_to_f32(h);
            let tol = v.abs() * 1e-3 + 1e-6;
            assert!(
                (back - v).abs() <= tol,
                "v={v} h=0x{h:04x} back={back} tol={tol}"
            );
            assert_eq!(back.is_sign_negative(), v.is_sign_negative());
        }
        assert!(f16_bits_to_f32(f32_to_f16_bits(1e9)).is_infinite());
        assert!(f16_bits_to_f32(f32_to_f16_bits(-1e9)).is_infinite());
    }

    #[test]
    fn smem_formula_matches_bb144_bb288_and_caps_bb720() {
        let bb144 = smem_bytes_for_graph(864, 2520, 6768, true);
        let bb288 = smem_bytes_for_graph(1728, 5040, 13536, true);
        let bb720 = smem_bytes_for_graph(4320, 12600, 33840, true);
        assert!(bb144 < 32 * 1024, "bb144={bb144}");
        assert!(bb288 < 64 * 1024, "bb288={bb288}");
        assert!(bb720 > super::MAX_SMEM_BYTES, "bb720={bb720}");
    }
}
