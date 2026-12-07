//! Real mixed shared-memory tile launcher (`RMIX_TILE_Q = 12`, 32 KiB SMEM, 3 blocks/SM).

use cudarc::driver::PushKernelArg;

use crate::error::Result;
use crate::gpu::GpuContext;
use crate::gpu::real_state::GpuRealState;
use crate::gpu::real_tiles::RealTileOp;
use crate::gpu::tiles::Geometry;

use super::super::{launch_counted, linear_cfg, stream_and_fn};

/// Qubits one `real_apply_mixed_tile` block holds in shared memory: `2^12 * 8 B = 32 KiB`.
pub(super) const RMIX_TILE_Q: usize = 12;
pub(super) const RMIX_BLOCK_LOG: usize = 8;
/// Rebalanced for real gates (`4` coefs per 1q, `16` per dense 2q, `0` per X/Z/CX/CZ/SWAP).
pub(super) const RMIX_MAX_OPS: usize = 192;
pub(super) const RMIX_MAX_COEFS: usize = 408;

/// Anchor the 2 lowest qubits (`4 * 8 B = 32 B`, one full GDDR7 memory sector), leaving
/// 10 free qubits per 12-qubit tile.
const RMIX_ANCHOR_LOG: usize = 2;

pub(crate) const RMIX_TILE_GEOMETRY: Geometry = Geometry {
    anchor: (1 << RMIX_ANCHOR_LOG) - 1,
    budget: (RMIX_TILE_Q - RMIX_ANCHOR_LOG) as u32,
    max_ops: RMIX_MAX_OPS,
    max_coefs: RMIX_MAX_COEFS,
};

/// One real tile's ops by value; mirrors `struct RealMixedOps` in `real_dense.cu`.
#[repr(C)]
#[derive(Clone, Copy)]
struct RealMixedOpsArg {
    c: [f64; RMIX_MAX_COEFS],
    op: [u32; RMIX_MAX_OPS],
    q: [u8; 16],
    num_ops: i32,
}

// SAFETY: plain `repr(C)` arrays and an i32 matching `struct RealMixedOps`.
unsafe impl cudarc::driver::DeviceRepr for RealMixedOpsArg {}

// State pointer + RealMixedOpsArg must stay inside Pascal's 4 KiB kernel parameter limit.
const _: () = assert!(size_of::<RealMixedOpsArg>() + size_of::<u64>() <= 4096);

const RMIX_MAT1: u32 = 0;
const RMIX_DIAG1: u32 = 1;
const RMIX_ANTI1: u32 = 2;
const RMIX_CX: u32 = 3;
const RMIX_SWAP: u32 = 4;
const RMIX_DIAG2: u32 = 5;
const RMIX_DENSE2Q: u32 = 6;

pub(crate) fn launch_apply_mixed_tile<'a>(
    ctx: &GpuContext,
    state: &mut GpuRealState,
    tile_qubits: u64,
    ops: impl IntoIterator<Item = &'a RealTileOp<'a>>,
) -> Result<()> {
    let n = state.num_qubits();
    debug_assert!(n >= RMIX_TILE_Q);

    let mut mask = tile_qubits;
    for q in 0..n {
        if mask.count_ones() as usize == RMIX_TILE_Q {
            break;
        }
        mask |= 1u64 << q;
    }
    debug_assert_eq!(mask.count_ones() as usize, RMIX_TILE_Q);

    let mut arg = RealMixedOpsArg {
        c: [0.0; RMIX_MAX_COEFS],
        op: [0; RMIX_MAX_OPS],
        q: [0; 16],
        num_ops: 0,
    };
    let mut position = [0u32; 64];
    let mut m = mask;
    let mut pos = 0usize;
    while m != 0 {
        let q = m.trailing_zeros() as usize;
        arg.q[pos] = q as u8;
        position[q] = pos as u32;
        pos += 1;
        m &= m - 1;
    }

    let mut num_ops = 0usize;
    let mut coef_off = 0usize;
    let encode = |kind: u32, a: u32, b: u32, flag: bool, c: usize| -> u32 {
        kind | (a << 3) | (b << 7) | (u32::from(flag) << 11) | ((c as u32) << 12)
    };

    for op in ops {
        let word = match *op {
            RealTileOp::Mat1 { q, m } => {
                let c = coef_off;
                arg.c[c] = m[0][0];
                arg.c[c + 1] = m[0][1];
                arg.c[c + 2] = m[1][0];
                arg.c[c + 3] = m[1][1];
                coef_off += 4;
                encode(RMIX_MAT1, position[q], 0, false, c)
            }
            RealTileOp::Diag1 { q, d } => {
                if op.is_pure_z() {
                    encode(RMIX_DIAG1, position[q], 0, true, 0)
                } else {
                    let c = coef_off;
                    arg.c[c] = d[0];
                    arg.c[c + 1] = d[1];
                    coef_off += 2;
                    encode(RMIX_DIAG1, position[q], 0, false, c)
                }
            }
            RealTileOp::Anti1 { q, d } => {
                if op.is_pure_x() {
                    encode(RMIX_ANTI1, position[q], 0, true, 0)
                } else {
                    let c = coef_off;
                    arg.c[c] = d[0];
                    arg.c[c + 1] = d[1];
                    coef_off += 2;
                    encode(RMIX_ANTI1, position[q], 0, false, c)
                }
            }
            RealTileOp::Cx { control, target } => {
                encode(RMIX_CX, position[control], position[target], false, 0)
            }
            RealTileOp::Swap { a, b } => encode(RMIX_SWAP, position[a], position[b], false, 0),
            RealTileOp::Diag2 { a, b, d } => {
                if op.is_pure_cz() {
                    encode(RMIX_DIAG2, position[a], position[b], true, 0)
                } else {
                    let c = coef_off;
                    arg.c[c..c + 4].copy_from_slice(&d);
                    coef_off += 4;
                    encode(RMIX_DIAG2, position[a], position[b], false, c)
                }
            }
            RealTileOp::Dense2q { hi, lo, m } => {
                let c = coef_off;
                for (r, row) in m.iter().enumerate() {
                    arg.c[c + 4 * r..c + 4 * r + 4].copy_from_slice(row);
                }
                coef_off += 16;
                encode(RMIX_DENSE2Q, position[hi], position[lo], false, c)
            }
            RealTileOp::Gate { .. } => unreachable!("untiled gate reached mixed tile launcher"),
        };
        arg.op[num_ops] = word;
        num_ops += 1;
    }
    arg.num_ops = num_ops as i32;

    let blocks = 1u32 << (n - RMIX_TILE_Q);
    let cfg = linear_cfg(1u32 << RMIX_BLOCK_LOG, blocks);
    let (stream, func) = stream_and_fn(ctx, "real_apply_mixed_tile")?;
    let mut builder = stream.launch_builder(&func);
    builder.arg(state.buffer_mut().raw_mut()).arg(&arg);
    // SAFETY: signature matches; `blocks = 2^(n - RMIX_TILE_Q)` covers all `2^n` amplitudes
    // in disjoint `2^RMIX_TILE_Q` tiles, and every op position `< RMIX_TILE_Q`.
    let res = unsafe { launch_counted(builder, cfg, "real_apply_mixed_tile", ctx.device(), 1) };
    if res.is_ok() {
        ctx.device().count_tile();
    }
    res
}
