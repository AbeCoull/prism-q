//! Guarded 3M Ozaki-II 5-qubit statevector kernel launcher.

use cudarc::driver::{LaunchConfig, PushKernelArg};
use num_complex::Complex64;

use crate::error::Result;
use crate::gpu::tiles::TileOp;
use crate::gpu::{GpuContext, GpuState};

use super::super::{ensure_capacity, launch_counted, linear_cfg, stage_complex, stream_and_fn};

/// Narrowest state where the 5-qubit Ozaki-II cluster path runs.
pub(crate) const OZAKI_5Q_MIN_QUBITS: usize = 20;

/// Minimum FP64 instruction score a 5-qubit cluster must absorb to beat `apply_mixed_tile`
/// (`Dense2q = 15`, general `Mat1 = 8`, structured `Mat1 = 4`, non-trivial `Diag1 = 1`, `Diag2 = 2`).
pub(crate) const OZAKI_5Q_MIN_WORK: usize = 60;

const OZAKI_NUM_MOD: usize = 15;
const OZAKI_5Q_PACKED_WORDS: usize = OZAKI_NUM_MOD * 2 * 3 * 4 * 32;
const OZAKI_5Q_EXP_LEN: usize = 32;
const OZAKI_5Q_BLOCK_THREADS: u32 = 128;
const OZAKI_5Q_MAX_BLOCKS: u64 = 1024;

fn local_pos(qubits: [usize; 5], q: usize) -> usize {
    qubits
        .iter()
        .position(|&x| x == q)
        .expect("op qubit outside 5-qubit cluster")
}

/// Compose `ops` acting on sorted `qubits` into a row-major 32x32 unitary matrix.
pub(crate) fn compose_5q_unitary<'a: 'b, 'b>(
    qubits: [usize; 5],
    ops: impl IntoIterator<Item = &'b TileOp<'a>>,
) -> [Complex64; 1024] {
    let mut u = [Complex64::new(0.0, 0.0); 1024];
    for i in 0..32 {
        u[i * 32 + i] = Complex64::new(1.0, 0.0);
    }
    for op in ops {
        match *op {
            TileOp::Mat1 { q, m } => {
                let bit = 1usize << local_pos(qubits, q);
                for r in 0..32 {
                    if r & bit != 0 {
                        continue;
                    }
                    let r0 = r * 32;
                    let r1 = (r | bit) * 32;
                    for c in 0..32 {
                        let a = u[r0 + c];
                        let b = u[r1 + c];
                        u[r0 + c] = m[0][0] * a + m[0][1] * b;
                        u[r1 + c] = m[1][0] * a + m[1][1] * b;
                    }
                }
            }
            TileOp::Diag1 { q, d } => {
                let p = local_pos(qubits, q);
                for r in 0..32 {
                    let s = d[(r >> p) & 1];
                    let row = &mut u[r * 32..(r + 1) * 32];
                    for v in row {
                        *v *= s;
                    }
                }
            }
            TileOp::Anti1 { q, d } => {
                let bit = 1usize << local_pos(qubits, q);
                for r in 0..32 {
                    if r & bit != 0 {
                        continue;
                    }
                    let r0 = r * 32;
                    let r1 = (r | bit) * 32;
                    for c in 0..32 {
                        let a = u[r0 + c];
                        let b = u[r1 + c];
                        u[r0 + c] = d[0] * b;
                        u[r1 + c] = d[1] * a;
                    }
                }
            }
            TileOp::Cx { control, target } => {
                let cbit = 1usize << local_pos(qubits, control);
                let tbit = 1usize << local_pos(qubits, target);
                for r in 0..32 {
                    if (r & cbit) != 0 && (r & tbit) == 0 {
                        let r0 = r * 32;
                        let r1 = (r | tbit) * 32;
                        for c in 0..32 {
                            u.swap(r0 + c, r1 + c);
                        }
                    }
                }
            }
            TileOp::Swap { a, b } => {
                let abit = 1usize << local_pos(qubits, a);
                let bbit = 1usize << local_pos(qubits, b);
                for r in 0..32 {
                    if (r & abit) != 0 && (r & bbit) == 0 {
                        let r0 = r * 32;
                        let r1 = (r ^ abit ^ bbit) * 32;
                        for c in 0..32 {
                            u.swap(r0 + c, r1 + c);
                        }
                    }
                }
            }
            TileOp::Diag2 { a, b, d } => {
                let pa = local_pos(qubits, a);
                let pb = local_pos(qubits, b);
                for r in 0..32 {
                    let s = d[2 * ((r >> pa) & 1) + ((r >> pb) & 1)];
                    let row = &mut u[r * 32..(r + 1) * 32];
                    for v in row {
                        *v *= s;
                    }
                }
            }
            TileOp::Dense2q { hi, lo, m } => {
                let hbit = 1usize << local_pos(qubits, hi);
                let lbit = 1usize << local_pos(qubits, lo);
                for r in 0..32 {
                    if (r & hbit) != 0 || (r & lbit) != 0 {
                        continue;
                    }
                    let rows = [
                        r * 32,
                        (r | lbit) * 32,
                        (r | hbit) * 32,
                        (r | hbit | lbit) * 32,
                    ];
                    for c in 0..32 {
                        let v = [
                            u[rows[0] + c],
                            u[rows[1] + c],
                            u[rows[2] + c],
                            u[rows[3] + c],
                        ];
                        for i in 0..4 {
                            u[rows[i] + c] =
                                m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2] + m[i][3] * v[3];
                        }
                    }
                }
            }
            TileOp::PauliRot {
                xmask,
                zmask,
                theta,
            } => {
                let (mut lx, mut lz) = (0usize, 0usize);
                let mut m = xmask;
                while m != 0 {
                    let q = m.trailing_zeros() as usize;
                    lx |= 1usize << local_pos(qubits, q);
                    m &= m - 1;
                }
                let mut m = zmask;
                while m != 0 {
                    let q = m.trailing_zeros() as usize;
                    lz |= 1usize << local_pos(qubits, q);
                    m &= m - 1;
                }
                let (sn, cs) = (theta * 0.5).sin_cos();
                if lx == 0 {
                    let even = Complex64::new(cs, -sn);
                    let odd = Complex64::new(cs, sn);
                    for r in 0..32 {
                        let s = if (r & lz).count_ones() & 1 == 0 {
                            even
                        } else {
                            odd
                        };
                        let row = &mut u[r * 32..(r + 1) * 32];
                        for v in row {
                            *v *= s;
                        }
                    }
                } else {
                    let num_y = (lx & lz).count_ones();
                    let factor = match (num_y + 3) & 3 {
                        0 => Complex64::new(sn, 0.0),
                        1 => Complex64::new(0.0, sn),
                        2 => Complex64::new(-sn, 0.0),
                        _ => Complex64::new(0.0, -sn),
                    };
                    let pivot_bit = 1usize << lx.trailing_zeros();
                    for r in 0..32 {
                        if r & pivot_bit != 0 {
                            continue;
                        }
                        let j = r ^ lx;
                        let fi = if (j & lz).count_ones() & 1 == 0 {
                            factor
                        } else {
                            -factor
                        };
                        let fj = if (r & lz).count_ones() & 1 == 0 {
                            factor
                        } else {
                            -factor
                        };
                        let r0 = r * 32;
                        let r1 = j * 32;
                        for c in 0..32 {
                            let a = u[r0 + c];
                            let b = u[r1 + c];
                            u[r0 + c] = a * cs + fi * b;
                            u[r1 + c] = b * cs + fj * a;
                        }
                    }
                }
            }
            TileOp::Gate { .. } => unreachable!("ozaki 5q cluster never holds TileOp::Gate"),
        }
    }
    u
}

/// Apply `ops` on sorted `qubits` through the guarded 3M Ozaki-II 5-qubit kernel.
pub(crate) fn launch_apply_ozaki_5q<'a: 'b, 'b>(
    ctx: &GpuContext,
    state: &mut GpuState,
    qubits: [usize; 5],
    ops: impl IntoIterator<Item = &'b TileOp<'a>>,
) -> Result<()> {
    debug_assert!(qubits.windows(2).all(|w| w[0] < w[1]));
    let n = state.num_qubits();
    debug_assert!(n >= 5 && qubits[4] < n);

    let u_mat = compose_5q_unitary(qubits, ops);
    let device = ctx.device();
    let mut scratch = ctx.launcher_scratch();
    let scratch = &mut *scratch;
    let staged_u = stage_complex(&mut scratch.blob, device, &u_mat)?;
    let u_ptr = staged_u.f64s;

    let packed_buf = ensure_capacity(&mut scratch.ozaki_a, device, OZAKI_5Q_PACKED_WORDS)?;
    let exp_buf = ensure_capacity(&mut scratch.ozaki_exp, device, OZAKI_5Q_EXP_LEN)?;

    {
        let (stream, pack_fn) = stream_and_fn(ctx, "ozaki_pack_5q_3m")?;
        let pack_cfg = linear_cfg(256, 1);
        let mut builder = stream.launch_builder(&pack_fn);
        builder
            .arg(&u_ptr)
            .arg(packed_buf.raw_mut())
            .arg(exp_buf.raw_mut());
        // SAFETY: `u_ptr` points to 1024 staged Complex64 values, `packed_buf` holds
        // `OZAKI_5Q_PACKED_WORDS` u32s, and `exp_buf` holds 32 i32s; scratch lock holds all three.
        unsafe { launch_counted(builder, pack_cfg, "ozaki_pack_5q_3m", device, 0) }?;
    }

    let groups: u64 = 1u64 << (n - 5);
    let total_warps = groups.div_ceil(8);
    let grid_blocks = total_warps.div_ceil(4).clamp(1, OZAKI_5Q_MAX_BLOCKS) as u32;
    let apply_cfg = LaunchConfig {
        grid_dim: (grid_blocks, 1, 1),
        block_dim: (OZAKI_5Q_BLOCK_THREADS, 1, 1),
        shared_mem_bytes: 0,
    };

    let (stream, apply_fn) = stream_and_fn(ctx, "ozaki_apply_5q_3m")?;
    let q0 = qubits[0] as i32;
    let q1 = qubits[1] as i32;
    let q2 = qubits[2] as i32;
    let q3 = qubits[3] as i32;
    let q4 = qubits[4] as i32;
    let mut builder = stream.launch_builder(&apply_fn);
    let buffer = state.buffer_mut().raw_mut();
    builder
        .arg(buffer)
        .arg(&groups)
        .arg(&q0)
        .arg(&q1)
        .arg(&q2)
        .arg(&q3)
        .arg(&q4)
        .arg(packed_buf.raw())
        .arg(exp_buf.raw())
        .arg(&u_ptr);
    // SAFETY: signature matches `ozaki_apply_5q_3m`; `q0 < q1 < q2 < q3 < q4 < n` ensures
    // bit-insert indexing stays within `2^n` amplitudes, and scratch buffers remain live
    // on the same CUDA stream through execution.
    unsafe { launch_counted(builder, apply_cfg, "ozaki_apply_5q_3m", device, 1) }?;
    device.count_tile();
    Ok(())
}
