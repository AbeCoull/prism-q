//! CUDA GPU Pauli propagation (`PauliPath` / `SPD`) engine for up to 128 qubits.
//!
//! Uses real `f64` coefficients in SoA layout (`24 B/term` for `n <= 64`,
//! `40 B/term` for `64 < n <= 128`), fused Clifford and unital noise batches, a
//! lock-free L2 hash table exploiting the rotation bijection, exact A*
//! forward reachability pruning, and a 4 KiB shared-memory histogram top B truncator.

use std::f64::consts::FRAC_PI_4;
use std::sync::Arc;

use super::astar::{ASTAR_TRIGGER_TERMS, ForwardReachability};
use super::pauli_path::{
    ChannelAction, PathOp, PauliPathMarginalsResult, PauliPathResult, pauli_path_ops,
};
use super::spd::{InlinePauli, SpdKey, SpdObservableResult, SpdTruncation};
use super::{
    PauliAxis, PauliTerm, count_branching_gates, pauli_vec_hermitian_from_terms, snapped_sin_cos,
};
use crate::circuit::Circuit;
use crate::circuit::noise::NoiseModel;
use crate::error::{PrismError, Result};
use crate::gates::Gate;
use crate::gpu::kernels::pauli_path::{
    self as pk, PpAstarParams, PpCliffordOp, PpRotParams, PpTermArrays,
};
use crate::gpu::{GpuBuffer, GpuContext};

/// Maximum qubit width supported by the 128-bit GPU Pauli bitmask kernels.
pub const GPU_PAULI_PATH_MAX_QUBITS: usize = 128;

/// Maximum retained term budget supported by the GPU Pauli propagation engine.
const GPU_MAX_TERMS_CEILING: usize = 16_777_216;

/// Working term cap used for exact (`max_terms == 0`) GPU runs.
const GPU_EXACT_DEFAULT_CAP: usize = 4_194_304;

const MAX_CLIFFORD_BATCH: usize = 256;

#[derive(Clone, Copy)]
enum GpuStep {
    Clifford(PpCliffordOp),
    Rotation(PpRotParams),
    NonUnital {
        q: u32,
        lx: f64,
        ly: f64,
        lz: f64,
        z_shift: f64,
    },
}

fn clifford_op(kind: u32, q0: usize, q1: usize, p0: f64, p1: f64, p2: f64) -> PpCliffordOp {
    PpCliffordOp {
        kind,
        q0: q0 as u32,
        q1: q1 as u32,
        pad: 0,
        p0,
        p1,
        p2,
    }
}

fn lower_rz_step(q: usize, theta: f64) -> Option<GpuStep> {
    let (s, c) = snapped_sin_cos(theta);
    if s == 0.0 {
        if c < 0.0 {
            Some(GpuStep::Clifford(clifford_op(7, q, 0, 0.0, 0.0, 0.0)))
        } else {
            None
        }
    } else if c == 0.0 {
        let kind = if s > 0.0 { 1 } else { 2 };
        Some(GpuStep::Clifford(clifford_op(kind, q, 0, 0.0, 0.0, 0.0)))
    } else {
        Some(GpuStep::Rotation(PpRotParams {
            rot_kind: 0,
            q0: q as u32,
            q1: 0,
            gx0: 0,
            gx1: 0,
            gz0: 0,
            gz1: 0,
            g_num_y: 0,
            sin_t: s,
            cos_t: c,
        }))
    }
}

fn lower_path_op(op: &PathOp, out: &mut Vec<GpuStep>) -> Result<()> {
    match op {
        PathOp::Gate(gate, targets) => match gate {
            Gate::Id => {}
            Gate::H => out.push(GpuStep::Clifford(clifford_op(
                0, targets[0], 0, 0.0, 0.0, 0.0,
            ))),
            Gate::S => out.push(GpuStep::Clifford(clifford_op(
                1, targets[0], 0, 0.0, 0.0, 0.0,
            ))),
            Gate::Sdg => out.push(GpuStep::Clifford(clifford_op(
                2, targets[0], 0, 0.0, 0.0, 0.0,
            ))),
            Gate::SX => out.push(GpuStep::Clifford(clifford_op(
                3, targets[0], 0, 0.0, 0.0, 0.0,
            ))),
            Gate::SXdg => out.push(GpuStep::Clifford(clifford_op(
                4, targets[0], 0, 0.0, 0.0, 0.0,
            ))),
            Gate::X => out.push(GpuStep::Clifford(clifford_op(
                5, targets[0], 0, 0.0, 0.0, 0.0,
            ))),
            Gate::Y => out.push(GpuStep::Clifford(clifford_op(
                6, targets[0], 0, 0.0, 0.0, 0.0,
            ))),
            Gate::Z => out.push(GpuStep::Clifford(clifford_op(
                7, targets[0], 0, 0.0, 0.0, 0.0,
            ))),
            Gate::Cx => out.push(GpuStep::Clifford(clifford_op(
                8, targets[0], targets[1], 0.0, 0.0, 0.0,
            ))),
            Gate::Cz => out.push(GpuStep::Clifford(clifford_op(
                9, targets[0], targets[1], 0.0, 0.0, 0.0,
            ))),
            Gate::Swap => out.push(GpuStep::Clifford(clifford_op(
                10, targets[0], targets[1], 0.0, 0.0, 0.0,
            ))),
            Gate::T => {
                if let Some(s) = lower_rz_step(targets[0], FRAC_PI_4) {
                    out.push(s);
                }
            }
            Gate::Tdg => {
                if let Some(s) = lower_rz_step(targets[0], -FRAC_PI_4) {
                    out.push(s);
                }
            }
            Gate::Rz(theta) | Gate::P(theta) => {
                if let Some(s) = lower_rz_step(targets[0], *theta) {
                    out.push(s);
                }
            }
            Gate::Rx(theta) => {
                let (s, c) = snapped_sin_cos(*theta);
                if s == 0.0 {
                    if c < 0.0 {
                        out.push(GpuStep::Clifford(clifford_op(
                            5, targets[0], 0, 0.0, 0.0, 0.0,
                        )));
                    }
                } else if c == 0.0 {
                    let kind = if s > 0.0 { 3 } else { 4 };
                    out.push(GpuStep::Clifford(clifford_op(
                        kind, targets[0], 0, 0.0, 0.0, 0.0,
                    )));
                } else {
                    out.push(GpuStep::Rotation(PpRotParams {
                        rot_kind: 1,
                        q0: targets[0] as u32,
                        q1: 0,
                        gx0: 0,
                        gx1: 0,
                        gz0: 0,
                        gz1: 0,
                        g_num_y: 0,
                        sin_t: s,
                        cos_t: c,
                    }));
                }
            }
            Gate::Ry(theta) => {
                let (s, c) = snapped_sin_cos(*theta);
                if s == 0.0 {
                    if c < 0.0 {
                        out.push(GpuStep::Clifford(clifford_op(
                            6, targets[0], 0, 0.0, 0.0, 0.0,
                        )));
                    }
                } else if c == 0.0 {
                    out.push(GpuStep::Clifford(clifford_op(
                        15, targets[0], 0, s, 0.0, 0.0,
                    )));
                } else {
                    out.push(GpuStep::Rotation(PpRotParams {
                        rot_kind: 2,
                        q0: targets[0] as u32,
                        q1: 0,
                        gx0: 0,
                        gx1: 0,
                        gz0: 0,
                        gz1: 0,
                        g_num_y: 0,
                        sin_t: s,
                        cos_t: c,
                    }));
                }
            }
            Gate::Rzz(theta) => {
                let (s, c) = snapped_sin_cos(*theta);
                if s == 0.0 {
                    if c < 0.0 {
                        out.push(GpuStep::Clifford(clifford_op(
                            7, targets[0], 0, 0.0, 0.0, 0.0,
                        )));
                        out.push(GpuStep::Clifford(clifford_op(
                            7, targets[1], 0, 0.0, 0.0, 0.0,
                        )));
                    }
                } else if c == 0.0 {
                    out.push(GpuStep::Clifford(clifford_op(
                        16, targets[0], targets[1], s, 0.0, 0.0,
                    )));
                } else {
                    out.push(GpuStep::Rotation(PpRotParams {
                        rot_kind: 3,
                        q0: targets[0] as u32,
                        q1: targets[1] as u32,
                        gx0: 0,
                        gx1: 0,
                        gz0: 0,
                        gz1: 0,
                        g_num_y: 0,
                        sin_t: s,
                        cos_t: c,
                    }));
                }
            }
            Gate::PauliRot(data) => {
                let (s, c) = snapped_sin_cos(data.theta());
                if s == 0.0 && c > 0.0 {
                    return Ok(());
                }
                let (mut gx0, mut gx1, mut gz0, mut gz1, mut num_y) =
                    (0u64, 0u64, 0u64, 0u64, 0u32);
                for (&q, &ax) in targets.iter().zip(data.axes()) {
                    let bit = 1u64 << (q % 64);
                    let high = q >= 64;
                    match ax {
                        PauliAxis::X => {
                            if high {
                                gx1 |= bit;
                            } else {
                                gx0 |= bit;
                            }
                        }
                        PauliAxis::Z => {
                            if high {
                                gz1 |= bit;
                            } else {
                                gz0 |= bit;
                            }
                        }
                        PauliAxis::Y => {
                            if high {
                                gx1 |= bit;
                                gz1 |= bit;
                            } else {
                                gx0 |= bit;
                                gz0 |= bit;
                            }
                            num_y += 1;
                        }
                    }
                }
                out.push(GpuStep::Rotation(PpRotParams {
                    rot_kind: 4,
                    q0: 0,
                    q1: 0,
                    gx0,
                    gx1,
                    gz0,
                    gz1,
                    g_num_y: num_y,
                    sin_t: s,
                    cos_t: c,
                }));
            }
            other => {
                return Err(PrismError::BackendUnsupported {
                    backend: "PauliPathGpu".into(),
                    operation: format!("gate `{other:?}` has no GPU Pauli-basis form"),
                });
            }
        },
        PathOp::Channel(action, qubits) => match *action {
            ChannelAction::Local {
                lambda,
                z_to_identity,
            } => {
                if z_to_identity == 0.0 {
                    if (lambda[0] - lambda[1]).abs() == 0.0 && (lambda[0] - lambda[2]).abs() == 0.0
                    {
                        if (lambda[0] - 1.0).abs() > 0.0 {
                            out.push(GpuStep::Clifford(clifford_op(
                                11, qubits[0], 0, lambda[0], 0.0, 0.0,
                            )));
                        }
                    } else if (lambda[0] - lambda[1]).abs() == 0.0 && (lambda[2] - 1.0).abs() == 0.0
                    {
                        out.push(GpuStep::Clifford(clifford_op(
                            14, qubits[0], 0, lambda[0], 0.0, 0.0,
                        )));
                    } else {
                        out.push(GpuStep::Clifford(clifford_op(
                            13, qubits[0], 0, lambda[0], lambda[1], lambda[2],
                        )));
                    }
                } else {
                    out.push(GpuStep::NonUnital {
                        q: qubits[0] as u32,
                        lx: lambda[0],
                        ly: lambda[1],
                        lz: lambda[2],
                        z_shift: z_to_identity,
                    });
                }
            }
            ChannelAction::Depolarizing2q { lambda } => {
                if (lambda - 1.0).abs() > 0.0 {
                    out.push(GpuStep::Clifford(clifford_op(
                        12, qubits[0], qubits[1], lambda, 0.0, 0.0,
                    )));
                }
            }
            ChannelAction::Ptm1q { .. } | ChannelAction::Ptm2q { .. } => {
                return Err(PrismError::BackendUnsupported {
                    backend: "PauliPathGpu".into(),
                    operation: "custom Kraus PTM channels are supported on CPU PauliPath only"
                        .into(),
                });
            }
        },
    }
    Ok(())
}

fn checked_hash_table_size(num_terms: usize, cap_terms: usize, ht_cap: usize) -> Result<usize> {
    if num_terms.saturating_mul(2) > cap_terms {
        return Err(PrismError::BackendUnsupported {
            backend: "PauliPathGpu".into(),
            operation: format!(
                "weighted-Pauli sum exceeded GPU working capacity ({} terms); pass a \
                 smaller max_terms or larger epsilon",
                cap_terms / 2
            ),
        });
    }
    let ht_size = (num_terms * 2).max(2048).next_power_of_two().min(ht_cap);
    if ht_size <= num_terms {
        return Err(PrismError::BackendUnsupported {
            backend: "PauliPathGpu".into(),
            operation: format!(
                "weighted-Pauli sum ({num_terms} terms) exceeded GPU hash table capacity ({ht_cap})"
            ),
        });
    }
    Ok(ht_size)
}

struct GpuPauliState {
    buf_a: PpTermArrays,
    buf_b: PpTermArrays,
    d_ops: GpuBuffer<PpCliffordOp>,
    d_ht_idx: GpuBuffer<i32>,
    d_count: GpuBuffer<u32>,
    d_hist1: GpuBuffer<u32>,
    d_hist2: GpuBuffer<u32>,
    d_b1_cut: GpuBuffer<u32>,
    d_rem1: GpuBuffer<u32>,
    d_b2_cut: GpuBuffer<u32>,
    d_rem2: GpuBuffer<i32>,
    d_l1_disc: GpuBuffer<f64>,
    d_l2_disc: GpuBuffer<f64>,
    d_expect: GpuBuffer<f64>,
    wide: bool,
    cap_terms: usize,
    ht_cap: usize,
    num_terms: usize,
}

impl GpuPauliState {
    fn alloc_arrays(ctx: &GpuContext, cap: usize, wide: bool) -> Result<PpTermArrays> {
        let dev = ctx.device();
        let hi_len = if wide { cap } else { 1 };
        Ok(PpTermArrays {
            x0: GpuBuffer::alloc_zeros(dev, cap)?,
            x1: GpuBuffer::alloc_zeros(dev, hi_len)?,
            z0: GpuBuffer::alloc_zeros(dev, cap)?,
            z1: GpuBuffer::alloc_zeros(dev, hi_len)?,
            c: GpuBuffer::alloc_zeros(dev, cap)?,
        })
    }

    fn new(ctx: &GpuContext, max_budget: usize, wide: bool) -> Result<Self> {
        let cap_terms = max_budget
            .checked_mul(2)
            .and_then(|v| v.checked_add(65_536))
            .ok_or_else(|| PrismError::InvalidParameter {
                message: format!("max_terms={max_budget} overflows capacity"),
            })?
            .max(131_072);
        let ht_cap = max_budget
            .saturating_mul(2)
            .max(8_192)
            .next_power_of_two()
            .min(33_554_432);

        let bytes_per_term = if wide { 40usize } else { 24usize };
        let needed = cap_terms
            .checked_mul(bytes_per_term)
            .and_then(|v| v.checked_mul(2))
            .and_then(|v| v.checked_add(ht_cap.saturating_mul(4)))
            .and_then(|v| v.checked_add(65_536));
        ctx.require_device_bytes("PauliPathGpu", format!("max_terms={max_budget}"), needed)?;

        let dev = ctx.device();
        Ok(Self {
            buf_a: Self::alloc_arrays(ctx, cap_terms, wide)?,
            buf_b: Self::alloc_arrays(ctx, cap_terms, wide)?,
            d_ops: GpuBuffer::alloc_zeros(dev, MAX_CLIFFORD_BATCH)?,
            d_ht_idx: GpuBuffer::alloc_zeros(dev, ht_cap)?,
            d_count: GpuBuffer::alloc_zeros(dev, 1)?,
            d_hist1: GpuBuffer::alloc_zeros(dev, 1024)?,
            d_hist2: GpuBuffer::alloc_zeros(dev, 1024)?,
            d_b1_cut: GpuBuffer::alloc_zeros(dev, 1)?,
            d_rem1: GpuBuffer::alloc_zeros(dev, 1)?,
            d_b2_cut: GpuBuffer::alloc_zeros(dev, 1)?,
            d_rem2: GpuBuffer::alloc_zeros(dev, 1)?,
            d_l1_disc: GpuBuffer::alloc_zeros(dev, 1)?,
            d_l2_disc: GpuBuffer::alloc_zeros(dev, 1)?,
            d_expect: GpuBuffer::alloc_zeros(dev, 1)?,
            wide,
            cap_terms,
            ht_cap,
            num_terms: 0,
        })
    }

    fn init_single_term(
        &mut self,
        ctx: &GpuContext,
        x0: u64,
        x1: u64,
        z0: u64,
        z1: u64,
    ) -> Result<()> {
        let dev = ctx.device();
        self.buf_a.x0.copy_prefix_from_host(dev, &[x0])?;
        self.buf_a.z0.copy_prefix_from_host(dev, &[z0])?;
        self.buf_a.c.copy_prefix_from_host(dev, &[1.0])?;
        if self.wide {
            self.buf_a.x1.copy_prefix_from_host(dev, &[x1])?;
            self.buf_a.z1.copy_prefix_from_host(dev, &[z1])?;
        }
        self.d_l1_disc.zero(dev)?;
        self.d_l2_disc.zero(dev)?;
        self.d_expect.zero(dev)?;
        self.num_terms = 1;
        Ok(())
    }

    fn read_count(&self, ctx: &GpuContext) -> Result<usize> {
        let mut out = [0u32; 1];
        self.d_count.copy_prefix_to_host(ctx.device(), &mut out)?;
        Ok(out[0] as usize)
    }

    fn flush_cliffords(&mut self, ctx: &GpuContext, batch: &mut Vec<PpCliffordOp>) -> Result<()> {
        if batch.is_empty() || self.num_terms == 0 {
            batch.clear();
            return Ok(());
        }
        self.d_ops.copy_prefix_from_host(ctx.device(), batch)?;
        pk::apply_clifford_noise_batch(
            ctx,
            &mut self.buf_a,
            self.num_terms,
            self.wide,
            &self.d_ops,
            batch.len(),
        )?;
        batch.clear();
        Ok(())
    }

    fn prepare_hash_table(&mut self, ctx: &GpuContext) -> Result<u32> {
        let ht_size = checked_hash_table_size(self.num_terms, self.cap_terms, self.ht_cap)?;
        let ht_mask = (ht_size - 1) as u32;
        pk::fill_i32_neg1(ctx, &mut self.d_ht_idx, ht_size)?;
        Ok(ht_mask)
    }

    fn apply_rotation(&mut self, ctx: &GpuContext, rot: &PpRotParams) -> Result<()> {
        if self.num_terms == 0 {
            return Ok(());
        }
        let ht_mask = self.prepare_hash_table(ctx)?;
        pk::hash_insert_anticommuting(
            ctx,
            &self.buf_a,
            self.num_terms,
            self.wide,
            rot,
            &mut self.d_ht_idx,
            ht_mask,
        )?;
        self.d_count
            .copy_prefix_from_host(ctx.device(), &[self.num_terms as u32])?;
        pk::rot_probe_and_emit(
            ctx,
            &mut self.buf_a,
            &mut self.buf_b.c,
            self.num_terms,
            self.wide,
            rot,
            &self.d_ht_idx,
            ht_mask,
            &mut self.d_count,
        )?;
        std::mem::swap(&mut self.buf_a.c, &mut self.buf_b.c);
        self.num_terms = self.read_count(ctx)?;
        Ok(())
    }

    fn apply_nonunital(
        &mut self,
        ctx: &GpuContext,
        q: u32,
        lx: f64,
        ly: f64,
        lz: f64,
        z_shift: f64,
    ) -> Result<()> {
        if self.num_terms == 0 {
            return Ok(());
        }
        let ht_mask = self.prepare_hash_table(ctx)?;
        pk::nonunital_p1(
            ctx,
            &self.buf_a,
            &mut self.buf_b.c,
            self.num_terms,
            self.wide,
            q,
            lx,
            ly,
            lz,
            &mut self.d_ht_idx,
            ht_mask,
        )?;
        self.d_count
            .copy_prefix_from_host(ctx.device(), &[self.num_terms as u32])?;
        pk::nonunital_p2(
            ctx,
            &mut self.buf_a,
            &mut self.buf_b.c,
            self.num_terms,
            self.wide,
            q,
            z_shift,
            &self.d_ht_idx,
            ht_mask,
            &mut self.d_count,
        )?;
        std::mem::swap(&mut self.buf_a.c, &mut self.buf_b.c);
        self.num_terms = self.read_count(ctx)?;
        Ok(())
    }

    fn apply_astar_filter(&mut self, ctx: &GpuContext, params: &PpAstarParams) -> Result<()> {
        if self.num_terms == 0 {
            return Ok(());
        }
        self.d_count.zero(ctx.device())?;
        pk::astar_filter(
            ctx,
            &self.buf_a,
            &mut self.buf_b,
            self.num_terms,
            self.wide,
            params,
            &mut self.d_count,
        )?;
        std::mem::swap(&mut self.buf_a, &mut self.buf_b);
        self.num_terms = self.read_count(ctx)?;
        Ok(())
    }

    fn prune_top_b(&mut self, ctx: &GpuContext, budget: usize) -> Result<()> {
        if self.num_terms <= budget {
            return Ok(());
        }
        pk::prune_top_b(
            ctx,
            &self.buf_a,
            &mut self.buf_b,
            self.num_terms,
            budget,
            self.wide,
            &mut self.d_hist1,
            &mut self.d_hist2,
            &mut self.d_b1_cut,
            &mut self.d_rem1,
            &mut self.d_b2_cut,
            &mut self.d_rem2,
            &mut self.d_count,
            &mut self.d_l1_disc,
            &mut self.d_l2_disc,
        )?;
        std::mem::swap(&mut self.buf_a, &mut self.buf_b);
        self.num_terms = budget;
        Ok(())
    }

    fn prune_epsilon(&mut self, ctx: &GpuContext, epsilon: f64) -> Result<()> {
        if self.num_terms == 0 || epsilon <= 0.0 {
            return Ok(());
        }
        self.d_count.zero(ctx.device())?;
        pk::prune_epsilon(
            ctx,
            &self.buf_a,
            &mut self.buf_b,
            self.num_terms,
            epsilon * epsilon,
            self.wide,
            &mut self.d_count,
            &mut self.d_l1_disc,
            &mut self.d_l2_disc,
        )?;
        std::mem::swap(&mut self.buf_a, &mut self.buf_b);
        self.num_terms = self.read_count(ctx)?;
        Ok(())
    }

    fn readout(&mut self, ctx: &GpuContext) -> Result<(f64, f64)> {
        let dev = ctx.device();
        self.d_expect.zero(dev)?;
        pk::expect_z_sum(
            ctx,
            &self.buf_a,
            self.num_terms,
            self.wide,
            &mut self.d_expect,
        )?;
        let mut mean = [0.0f64; 1];
        let mut l1 = [0.0f64; 1];
        self.d_expect.copy_prefix_to_host(dev, &mut mean)?;
        self.d_l1_disc.copy_prefix_to_host(dev, &mut l1)?;
        Ok((mean[0], l1[0]))
    }
}

/// Hoisted circuit lowering, forward reachability, and device buffers shared across
/// repeated GPU Pauli path observable evaluations.
struct PreparedGpuPauliPath {
    num_qubits: usize,
    wide: bool,
    truncation: SpdTruncation,
    eps_opt: Option<(f64, usize)>,
    ops: Vec<PathOp>,
    lowered_per_op: Vec<Vec<GpuStep>>,
    reach: ForwardReachability,
    state: GpuPauliState,
    batch: Vec<PpCliffordOp>,
}

impl PreparedGpuPauliPath {
    fn new(
        ctx: &Arc<GpuContext>,
        circuit: &Circuit,
        noise: &NoiseModel,
        truncation: SpdTruncation,
    ) -> Result<Self> {
        let n = circuit.num_qubits;
        if n > GPU_PAULI_PATH_MAX_QUBITS {
            return Err(PrismError::BackendUnsupported {
                backend: "PauliPathGpu".into(),
                operation: format!(
                    "qubit count {n} exceeds the {GPU_PAULI_PATH_MAX_QUBITS}-qubit GPU bitmask limit"
                ),
            });
        }

        let (max_budget, eps_opt) = match truncation {
            SpdTruncation::Threshold { epsilon, max_terms } => {
                if !epsilon.is_finite() || epsilon < 0.0 {
                    return Err(PrismError::InvalidParameter {
                        message: format!("epsilon must be finite and non-negative, got {epsilon}"),
                    });
                }
                if max_terms > GPU_MAX_TERMS_CEILING {
                    return Err(PrismError::InvalidParameter {
                        message: format!(
                            "max_terms={max_terms} exceeds GPU ceiling {GPU_MAX_TERMS_CEILING}"
                        ),
                    });
                }
                let cap = if max_terms == 0 {
                    GPU_EXACT_DEFAULT_CAP
                } else {
                    max_terms.max(GPU_EXACT_DEFAULT_CAP.min(max_terms.saturating_mul(2)))
                };
                (cap.min(GPU_MAX_TERMS_CEILING), Some((epsilon, max_terms)))
            }
            SpdTruncation::Budget { max_terms } => {
                if max_terms == 0 || max_terms > GPU_MAX_TERMS_CEILING {
                    return Err(PrismError::InvalidParameter {
                        message: format!(
                            "budget max_terms must be in 1..={GPU_MAX_TERMS_CEILING}, got {max_terms}"
                        ),
                    });
                }
                (max_terms, None)
            }
        };

        let ops = pauli_path_ops(circuit, noise, "PauliPathGpu")?;
        let mut lowered_per_op: Vec<Vec<GpuStep>> = Vec::with_capacity(ops.len());
        for op in &ops {
            let mut steps = Vec::new();
            lower_path_op(op, &mut steps)?;
            lowered_per_op.push(steps);
        }

        let wide = n > 64;
        let reach = ForwardReachability::from_path_ops(n, &ops, ops.len());
        let state = GpuPauliState::new(ctx, max_budget, wide)?;
        Ok(Self {
            num_qubits: n,
            wide,
            truncation,
            eps_opt,
            ops,
            lowered_per_op,
            reach,
            state,
            batch: Vec::with_capacity(MAX_CLIFFORD_BATCH),
        })
    }

    fn eval_observable(
        &mut self,
        ctx: &Arc<GpuContext>,
        observable: &[PauliTerm],
    ) -> Result<PauliPathResult> {
        let init_pv = pauli_vec_hermitian_from_terms(self.num_qubits, observable)?;
        let x0 = init_pv.x.first().copied().unwrap_or(0);
        let x1 = init_pv.x.get(1).copied().unwrap_or(0);
        let z0 = init_pv.z.first().copied().unwrap_or(0);
        let z1 = init_pv.z.get(1).copied().unwrap_or(0);

        let astar_plan = if self.wide {
            let key = InlinePauli::<2>::from_words(&[x0, x1], &[z0, z1]);
            self.reach
                .plan_for_path_ops(&self.ops, self.ops.len(), &[(key, 1.0)])
        } else {
            let key = InlinePauli::<1>::from_words(&[x0], &[z0]);
            self.reach
                .plan_for_path_ops(&self.ops, self.ops.len(), &[(key, 1.0)])
        };

        self.state.init_single_term(ctx, x0, x1, z0, z1)?;
        self.batch.clear();

        if let Some(init_params) = astar_plan
            .filter(self.ops.len())
            .to_gpu_params(&self.reach.basis)
        {
            self.state.apply_astar_filter(ctx, &init_params)?;
            if self.state.num_terms == 0 {
                return Ok(PauliPathResult {
                    mean: 0.0,
                    peak_terms: 1,
                    total_discarded: 0.0,
                });
            }
        }

        let mut peak_terms = self.state.num_terms;

        for t in (0..self.ops.len()).rev() {
            if astar_plan.skip_op[t] {
                continue;
            }
            let step_filter = astar_plan.filter(t).to_gpu_params(&self.reach.basis);
            let steps = &self.lowered_per_op[t];

            for &step in steps {
                match step {
                    GpuStep::Clifford(op) => {
                        let thresh_noise_flush = matches!(
                            self.eps_opt,
                            Some((eps, max_t)) if eps > 0.0 && max_t > 0 && self.state.num_terms > max_t
                        ) && (11..=14).contains(&op.kind);

                        if thresh_noise_flush || step_filter.is_some() {
                            self.state.flush_cliffords(ctx, &mut self.batch)?;
                            self.batch.push(op);
                            self.state.flush_cliffords(ctx, &mut self.batch)?;
                        } else {
                            self.batch.push(op);
                            if self.batch.len() == MAX_CLIFFORD_BATCH {
                                self.state.flush_cliffords(ctx, &mut self.batch)?;
                            }
                        }
                    }
                    GpuStep::Rotation(rot) => {
                        self.state.flush_cliffords(ctx, &mut self.batch)?;
                        self.state.apply_rotation(ctx, &rot)?;
                    }
                    GpuStep::NonUnital {
                        q,
                        lx,
                        ly,
                        lz,
                        z_shift,
                    } => {
                        self.state.flush_cliffords(ctx, &mut self.batch)?;
                        self.state.apply_nonunital(ctx, q, lx, ly, lz, z_shift)?;
                    }
                }
            }

            if let Some(params) = step_filter
                && self.state.num_terms >= ASTAR_TRIGGER_TERMS
            {
                self.state.flush_cliffords(ctx, &mut self.batch)?;
                self.state.apply_astar_filter(ctx, &params)?;
                if self.state.num_terms == 0 {
                    break;
                }
            }

            match self.truncation {
                SpdTruncation::Budget { max_terms } => {
                    if self.state.num_terms > max_terms {
                        self.state.flush_cliffords(ctx, &mut self.batch)?;
                        self.state.prune_top_b(ctx, max_terms)?;
                    }
                }
                SpdTruncation::Threshold { epsilon, max_terms } => {
                    if max_terms > 0 && self.state.num_terms > max_terms {
                        self.state.flush_cliffords(ctx, &mut self.batch)?;
                        self.state.prune_epsilon(ctx, epsilon)?;
                    }
                }
            }
            peak_terms = peak_terms.max(self.state.num_terms);
        }

        self.state.flush_cliffords(ctx, &mut self.batch)?;

        if let SpdTruncation::Threshold { epsilon, .. } = self.truncation
            && epsilon > 0.0
        {
            self.state.prune_epsilon(ctx, epsilon)?;
        }

        let (mean, total_discarded) = self.state.readout(ctx)?;
        Ok(PauliPathResult {
            mean,
            peak_terms,
            total_discarded,
        })
    }
}

fn run_gpu_core(
    ctx: &Arc<GpuContext>,
    circuit: &Circuit,
    noise: &NoiseModel,
    observable: &[PauliTerm],
    truncation: SpdTruncation,
) -> Result<PauliPathResult> {
    // Validate observable before allocating GPU buffers.
    let _ = pauli_vec_hermitian_from_terms(circuit.num_qubits, observable)?;
    PreparedGpuPauliPath::new(ctx, circuit, noise, truncation)?.eval_observable(ctx, observable)
}

/// Evaluate `Tr(rho P)` on a CUDA GPU under any [`SpdTruncation`] policy (`Threshold`
/// or `Budget`).
pub fn run_pauli_path_observable_with_gpu(
    ctx: &Arc<GpuContext>,
    circuit: &Circuit,
    noise: &NoiseModel,
    observable: &[PauliTerm],
    truncation: SpdTruncation,
) -> Result<PauliPathResult> {
    run_gpu_core(ctx, circuit, noise, observable, truncation)
}

/// Evaluate multiple Pauli observables on a CUDA GPU, hoisting circuit lowering,
/// forward reachability, and device buffer allocation once across the batch.
pub fn run_pauli_path_observables_gpu(
    ctx: &Arc<GpuContext>,
    circuit: &Circuit,
    noise: &NoiseModel,
    observables: &[Vec<PauliTerm>],
    truncation: SpdTruncation,
) -> Result<Vec<PauliPathResult>> {
    for obs in observables {
        let _ = pauli_vec_hermitian_from_terms(circuit.num_qubits, obs)?;
    }
    let mut prepared = PreparedGpuPauliPath::new(ctx, circuit, noise, truncation)?;
    let mut out = Vec::with_capacity(observables.len());
    for obs in observables {
        out.push(prepared.eval_observable(ctx, obs)?);
    }
    Ok(out)
}

/// Evaluate multiple Pauli observables on a CUDA GPU under fixed-budget truncation.
pub fn run_pauli_path_observables_budgeted_gpu(
    ctx: &Arc<GpuContext>,
    circuit: &Circuit,
    noise: &NoiseModel,
    observables: &[Vec<PauliTerm>],
    max_terms: usize,
) -> Result<Vec<PauliPathResult>> {
    run_pauli_path_observables_gpu(
        ctx,
        circuit,
        noise,
        observables,
        SpdTruncation::Budget { max_terms },
    )
}

/// Per-qubit `(P(0), P(1))` marginals on a CUDA GPU sharing one hoisted circuit lowering
/// and device allocation across all qubits.
pub fn run_pauli_path_marginals_gpu(
    ctx: &Arc<GpuContext>,
    circuit: &Circuit,
    noise: &NoiseModel,
    truncation: SpdTruncation,
) -> Result<PauliPathMarginalsResult> {
    let observables: Vec<Vec<PauliTerm>> = (0..circuit.num_qubits)
        .map(|q| vec![PauliTerm::z(q)])
        .collect();
    let results = run_pauli_path_observables_gpu(ctx, circuit, noise, &observables, truncation)?;
    let mut marginals = Vec::with_capacity(results.len());
    let mut peak_terms = 0usize;
    let mut total_discarded = 0.0f64;
    for r in results {
        let p0 = ((1.0 + r.mean) * 0.5).clamp(0.0, 1.0);
        marginals.push((p0, 1.0 - p0));
        peak_terms = peak_terms.max(r.peak_terms);
        total_discarded = total_discarded.max(r.total_discarded);
    }
    Ok(PauliPathMarginalsResult {
        marginals,
        peak_terms,
        total_discarded,
    })
}

/// Evaluate `Tr(rho P)` for a joint Pauli observable on a noisy circuit on a CUDA GPU
/// with epsilon threshold truncation once the sum exceeds `max_terms`.
///
/// Supports up to 128 qubits (`24 B/term` up to 64 qubits, `40 B/term` up to 128 qubits)
/// with exact A* forward reachability pruning. Setting `max_terms == 0` disables
/// truncation during propagation up to the device working cap.
///
/// # Errors
///
/// Returns an error if `circuit.num_qubits > 128`, `epsilon` is negative or not finite,
/// the circuit carries unsupported gates or custom Kraus channels, or free VRAM cannot
/// hold the requested term buffers.
pub fn run_pauli_path_observable_gpu(
    ctx: &Arc<GpuContext>,
    circuit: &Circuit,
    noise: &NoiseModel,
    observable: &[PauliTerm],
    epsilon: f64,
    max_terms: usize,
) -> Result<PauliPathResult> {
    run_gpu_core(
        ctx,
        circuit,
        noise,
        observable,
        SpdTruncation::Threshold { epsilon, max_terms },
    )
}

/// Evaluate `Tr(rho P)` for a joint Pauli observable on a noisy circuit on a CUDA GPU,
/// retaining at most `max_terms` Pauli strings of largest magnitude after each step.
///
/// Preserves exact `|c_P|` ordering via a 4 KiB shared-memory histogram and accumulates
/// exact discarded L1 weight into `PauliPathResult::total_discarded`.
///
/// # Errors
///
/// Returns an error if `circuit.num_qubits > 128`, `max_terms` is outside `1..=16_777_216`,
/// the circuit carries unsupported gates or custom Kraus channels, or free VRAM cannot
/// hold the requested term buffers.
pub fn run_pauli_path_observable_budgeted_gpu(
    ctx: &Arc<GpuContext>,
    circuit: &Circuit,
    noise: &NoiseModel,
    observable: &[PauliTerm],
    max_terms: usize,
) -> Result<PauliPathResult> {
    run_gpu_core(
        ctx,
        circuit,
        noise,
        observable,
        SpdTruncation::Budget { max_terms },
    )
}

/// Evaluate `<0^n| U^dag P U |0^n>` on a noiseless circuit on a CUDA GPU, retaining at
/// most `max_terms` Pauli strings of largest magnitude after each step.
///
/// # Errors
///
/// Returns an error if `circuit.num_qubits > 128`, `max_terms` is outside `1..=16_777_216`,
/// the circuit carries unsupported gates, or free VRAM cannot hold the requested buffers.
pub fn run_spd_observable_budgeted_gpu(
    ctx: &Arc<GpuContext>,
    circuit: &Circuit,
    observable: &[PauliTerm],
    max_terms: usize,
) -> Result<SpdObservableResult> {
    let noise = NoiseModel::noiseless_for(circuit);
    let res = run_gpu_core(
        ctx,
        circuit,
        &noise,
        observable,
        SpdTruncation::Budget { max_terms },
    )?;
    Ok(SpdObservableResult {
        mean: res.mean,
        t_count: count_branching_gates(circuit),
        peak_terms: res.peak_terms,
        total_discarded: res.total_discarded,
    })
}

#[cfg(test)]
mod tests {
    use super::{GpuStep, checked_hash_table_size, lower_path_op};
    use crate::circuit::Circuit;
    use crate::circuit::noise::NoiseModel;
    use crate::engines::unified_pauli::pauli_path::pauli_path_ops;
    use crate::gates::Gate;

    #[test]
    fn hash_table_size_guard_rejects_full_or_oversized_table() {
        assert_eq!(checked_hash_table_size(100, 1024, 8192).unwrap(), 2048);
        assert_eq!(checked_hash_table_size(4096, 16_384, 8192).unwrap(), 8192);
        // When num_terms >= ht_cap, linear probing cannot terminate; must error.
        assert!(checked_hash_table_size(8192, 32_768, 8192).is_err());
        assert!(checked_hash_table_size(10_000, 32_768, 8192).is_err());
        // Working capacity guard.
        assert!(checked_hash_table_size(513, 1024, 8192).is_err());
    }

    #[test]
    fn gpu_lowering_accepts_reset_cu_and_mcu_gates() {
        let mut c = Circuit::new(3, 0);
        c.add_gate(Gate::cu(Gate::H.matrix_2x2()), &[0, 1]);
        c.add_gate(Gate::mcu(Gate::X.matrix_2x2(), 2), &[0, 1, 2]);
        c.add_reset(1);
        let noise = NoiseModel::noiseless_for(&c);
        let ops = pauli_path_ops(&c, &noise, "PauliPathGpu").unwrap();
        let mut steps = Vec::new();
        for op in &ops {
            lower_path_op(op, &mut steps).unwrap();
        }
        assert!(steps.iter().any(|s| matches!(
            s,
            GpuStep::NonUnital {
                q: 1,
                lx,
                ly,
                lz,
                z_shift,
            } if *lx == 0.0 && *ly == 0.0 && *lz == 0.0 && (*z_shift - 1.0).abs() < 1e-12
        )));
    }
}
