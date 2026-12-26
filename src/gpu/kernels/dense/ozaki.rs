//! Guarded 3M Ozaki-II 5-qubit and 6-qubit statevector kernel launchers.

use cudarc::driver::{LaunchConfig, PushKernelArg};
use num_complex::Complex64;

use crate::error::Result;
use crate::gates::Block2x2Pairing;
use crate::gpu::tiles::TileOp;
use crate::gpu::{GpuContext, GpuState};

use super::super::{ensure_capacity, launch_counted, linear_cfg, stage_complex, stream_and_fn};

/// Narrowest state where the Ozaki-II cluster path runs.
pub(crate) const OZAKI_5Q_MIN_QUBITS: usize = 20;

/// Minimum FP64 instruction score a 5-qubit cluster must absorb to beat `apply_mixed_tile`
/// (`Dense2q = 15`, general `Mat1 = 8`, structured `Mat1 = 4`, non-trivial `Diag1 = 1`,
/// `Diag2 = 2`).
pub(crate) const OZAKI_5Q_MIN_WORK: usize = 60;

/// Minimum FP64 instruction score a 6-qubit cluster must absorb to beat a 5-qubit Ozaki
/// pass (~1.36x pass cost for 2x matrix dimension).
pub(crate) const OZAKI_6Q_MIN_WORK: usize = 105;

const OZAKI_NUM_MOD: usize = 15;
const OZAKI_5Q_PACKED_WORDS: usize = OZAKI_NUM_MOD * 2 * 3 * 4 * 32;
const OZAKI_5Q_EXP_LEN: usize = 32;
const OZAKI_6Q_PACKED_WORDS: usize = OZAKI_NUM_MOD * 4 * 2 * 3 * 4 * 32;
const OZAKI_6Q_EXP_LEN: usize = 64;
const OZAKI_BLOCK_THREADS: u32 = 128;
const OZAKI_MAX_BLOCKS: u64 = 1024;

fn local_pos(qubits: &[usize], q: usize) -> usize {
    qubits
        .iter()
        .position(|&x| x == q)
        .expect("op qubit outside ozaki cluster")
}

fn compose_unitary<'a: 'b, 'b>(
    qubits: &[usize],
    ops: impl IntoIterator<Item = &'b TileOp<'a>>,
    u: &mut [Complex64],
) {
    let dim = 1usize << qubits.len();
    debug_assert_eq!(u.len(), dim * dim);
    for i in 0..dim {
        u[i * dim + i] = Complex64::new(1.0, 0.0);
    }
    for op in ops {
        match *op {
            TileOp::Mat1 { q, m } => {
                let bit = 1usize << local_pos(qubits, q);
                for r in 0..dim {
                    if r & bit != 0 {
                        continue;
                    }
                    let r0 = r * dim;
                    let r1 = (r | bit) * dim;
                    for c in 0..dim {
                        let a = u[r0 + c];
                        let b = u[r1 + c];
                        u[r0 + c] = m[0][0] * a + m[0][1] * b;
                        u[r1 + c] = m[1][0] * a + m[1][1] * b;
                    }
                }
            }
            TileOp::Diag1 { q, d } => {
                let p = local_pos(qubits, q);
                for r in 0..dim {
                    let s = d[(r >> p) & 1];
                    let row = &mut u[r * dim..(r + 1) * dim];
                    for v in row {
                        *v *= s;
                    }
                }
            }
            TileOp::Anti1 { q, d } => {
                let bit = 1usize << local_pos(qubits, q);
                for r in 0..dim {
                    if r & bit != 0 {
                        continue;
                    }
                    let r0 = r * dim;
                    let r1 = (r | bit) * dim;
                    for c in 0..dim {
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
                for r in 0..dim {
                    if (r & cbit) != 0 && (r & tbit) == 0 {
                        let r0 = r * dim;
                        let r1 = (r | tbit) * dim;
                        for c in 0..dim {
                            u.swap(r0 + c, r1 + c);
                        }
                    }
                }
            }
            TileOp::Swap { a, b } => {
                let abit = 1usize << local_pos(qubits, a);
                let bbit = 1usize << local_pos(qubits, b);
                for r in 0..dim {
                    if (r & abit) != 0 && (r & bbit) == 0 {
                        let r0 = r * dim;
                        let r1 = (r ^ abit ^ bbit) * dim;
                        for c in 0..dim {
                            u.swap(r0 + c, r1 + c);
                        }
                    }
                }
            }
            TileOp::Diag2 { a, b, d } => {
                let pa = local_pos(qubits, a);
                let pb = local_pos(qubits, b);
                for r in 0..dim {
                    let s = d[2 * ((r >> pa) & 1) + ((r >> pb) & 1)];
                    let row = &mut u[r * dim..(r + 1) * dim];
                    for v in row {
                        *v *= s;
                    }
                }
            }
            TileOp::Mono2q { hi, lo, src, scale } => {
                let hbit = 1usize << local_pos(qubits, hi);
                let lbit = 1usize << local_pos(qubits, lo);
                for r in 0..dim {
                    if (r & hbit) != 0 || (r & lbit) != 0 {
                        continue;
                    }
                    let rows = [
                        r * dim,
                        (r | lbit) * dim,
                        (r | hbit) * dim,
                        (r | hbit | lbit) * dim,
                    ];
                    for c in 0..dim {
                        let v = [
                            u[rows[0] + c],
                            u[rows[1] + c],
                            u[rows[2] + c],
                            u[rows[3] + c],
                        ];
                        for i in 0..4 {
                            u[rows[i] + c] = scale[i] * v[src[i] as usize];
                        }
                    }
                }
            }
            TileOp::Block2q {
                hi,
                lo,
                pairing,
                b0,
                b1,
            } => {
                let hbit = 1usize << local_pos(qubits, hi);
                let lbit = 1usize << local_pos(qubits, lo);
                for r in 0..dim {
                    if (r & hbit) != 0 || (r & lbit) != 0 {
                        continue;
                    }
                    let rows = [
                        r * dim,
                        (r | lbit) * dim,
                        (r | hbit) * dim,
                        (r | hbit | lbit) * dim,
                    ];
                    let ((p0, p1), (q0, q1)) = match pairing {
                        Block2x2Pairing::Low => ((rows[0], rows[1]), (rows[2], rows[3])),
                        Block2x2Pairing::High => ((rows[0], rows[2]), (rows[1], rows[3])),
                        Block2x2Pairing::Fsim => ((rows[0], rows[3]), (rows[1], rows[2])),
                    };
                    for c in 0..dim {
                        let (a0, a1) = (u[p0 + c], u[p1 + c]);
                        u[p0 + c] = b0[0][0] * a0 + b0[0][1] * a1;
                        u[p1 + c] = b0[1][0] * a0 + b0[1][1] * a1;
                        let (c0, c1) = (u[q0 + c], u[q1 + c]);
                        u[q0 + c] = b1[0][0] * c0 + b1[0][1] * c1;
                        u[q1 + c] = b1[1][0] * c0 + b1[1][1] * c1;
                    }
                }
            }
            TileOp::Dense2q { hi, lo, m } => {
                let hbit = 1usize << local_pos(qubits, hi);
                let lbit = 1usize << local_pos(qubits, lo);
                for r in 0..dim {
                    if (r & hbit) != 0 || (r & lbit) != 0 {
                        continue;
                    }
                    let rows = [
                        r * dim,
                        (r | lbit) * dim,
                        (r | hbit) * dim,
                        (r | hbit | lbit) * dim,
                    ];
                    for c in 0..dim {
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
                    for r in 0..dim {
                        let s = if (r & lz).count_ones() & 1 == 0 {
                            even
                        } else {
                            odd
                        };
                        let row = &mut u[r * dim..(r + 1) * dim];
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
                    for r in 0..dim {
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
                        let r0 = r * dim;
                        let r1 = j * dim;
                        for c in 0..dim {
                            let a = u[r0 + c];
                            let b = u[r1 + c];
                            u[r0 + c] = a * cs + fi * b;
                            u[r1 + c] = b * cs + fj * a;
                        }
                    }
                }
            }
            TileOp::Gate { .. } => unreachable!("ozaki cluster never holds TileOp::Gate"),
        }
    }
}

/// Compose `ops` acting on sorted `qubits` into a row-major 32x32 unitary matrix.
pub(crate) fn compose_5q_unitary<'a: 'b, 'b>(
    qubits: [usize; 5],
    ops: impl IntoIterator<Item = &'b TileOp<'a>>,
) -> [Complex64; 1024] {
    let mut u = [Complex64::new(0.0, 0.0); 1024];
    compose_unitary(&qubits, ops, &mut u);
    u
}

/// Compose `ops` acting on sorted `qubits` into a row-major 64x64 unitary matrix.
pub(crate) fn compose_6q_unitary<'a: 'b, 'b>(
    qubits: [usize; 6],
    ops: impl IntoIterator<Item = &'b TileOp<'a>>,
) -> Vec<Complex64> {
    let mut u = vec![Complex64::new(0.0, 0.0); 4096];
    compose_unitary(&qubits, ops, &mut u);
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
    let grid_blocks = total_warps.div_ceil(4).clamp(1, OZAKI_MAX_BLOCKS) as u32;
    let apply_cfg = LaunchConfig {
        grid_dim: (grid_blocks, 1, 1),
        block_dim: (OZAKI_BLOCK_THREADS, 1, 1),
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

/// Apply `ops` on sorted `qubits` through the 2-warp cooperative 3M Ozaki-II 6-qubit kernel.
pub(crate) fn launch_apply_ozaki_6q<'a: 'b, 'b>(
    ctx: &GpuContext,
    state: &mut GpuState,
    qubits: [usize; 6],
    ops: impl IntoIterator<Item = &'b TileOp<'a>>,
) -> Result<()> {
    debug_assert!(qubits.windows(2).all(|w| w[0] < w[1]));
    let n = state.num_qubits();
    debug_assert!(n >= 6 && qubits[5] < n);

    let u_mat = compose_6q_unitary(qubits, ops);
    let device = ctx.device();
    let mut scratch = ctx.launcher_scratch();
    let scratch = &mut *scratch;
    let staged_u = stage_complex(&mut scratch.blob, device, &u_mat)?;
    let u_ptr = staged_u.f64s;

    let packed_buf = ensure_capacity(&mut scratch.ozaki_a, device, OZAKI_6Q_PACKED_WORDS)?;
    let exp_buf = ensure_capacity(&mut scratch.ozaki_exp, device, OZAKI_6Q_EXP_LEN)?;

    {
        let (stream, pack_fn) = stream_and_fn(ctx, "ozaki_pack_6q_3m")?;
        let pack_cfg = linear_cfg(256, 2);
        let mut builder = stream.launch_builder(&pack_fn);
        builder
            .arg(&u_ptr)
            .arg(packed_buf.raw_mut())
            .arg(exp_buf.raw_mut());
        // SAFETY: `u_ptr` points to 4096 staged Complex64 values, `packed_buf` holds
        // `OZAKI_6Q_PACKED_WORDS` u32s, and `exp_buf` holds 64 i32s; scratch lock holds all three.
        unsafe { launch_counted(builder, pack_cfg, "ozaki_pack_6q_3m", device, 0) }?;
    }

    let groups: u64 = 1u64 << (n - 6);
    let total_pairs = groups.div_ceil(8);
    let total_cta_steps = total_pairs.div_ceil(2);
    let grid_blocks = total_cta_steps.clamp(1, OZAKI_MAX_BLOCKS) as u32;
    let apply_cfg = LaunchConfig {
        grid_dim: (grid_blocks, 1, 1),
        block_dim: (OZAKI_BLOCK_THREADS, 1, 1),
        shared_mem_bytes: 0,
    };

    let (stream, apply_fn) = stream_and_fn(ctx, "ozaki_apply_6q_3m")?;
    let q0 = qubits[0] as i32;
    let q1 = qubits[1] as i32;
    let q2 = qubits[2] as i32;
    let q3 = qubits[3] as i32;
    let q4 = qubits[4] as i32;
    let q5 = qubits[5] as i32;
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
        .arg(&q5)
        .arg(packed_buf.raw())
        .arg(exp_buf.raw())
        .arg(&u_ptr);
    // SAFETY: signature matches `ozaki_apply_6q_3m`; `q0 < ... < q5 < n` ensures bit-insert
    // indexing stays within `2^n` amplitudes, and scratch buffers remain live on the same
    // CUDA stream through execution.
    unsafe { launch_counted(builder, apply_cfg, "ozaki_apply_6q_3m", device, 1) }?;
    device.count_tile();
    Ok(())
}
