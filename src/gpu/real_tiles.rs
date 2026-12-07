//! Strictly real device lowering for [`crate::circuit::fusion::FusionProfile::Device`].
//!
//! Converts real gates into [`RealTileOp`]s and schedules them onto `real_apply_mixed_tile`
//! using [`crate::gpu::tiles::plan_shapes`]. Never injects complex phase factors.

use std::f64::consts::FRAC_1_SQRT_2;

use num_complex::Complex64;

use crate::error::{PrismError, Result};
use crate::gates::{DiagEntry, Gate};
use crate::gpu::kernels::real_dense as rk;
use crate::gpu::kernels::{check_pair, check_qubit};
use crate::gpu::real_state::GpuRealState;
use crate::gpu::tiles::{Plan, Shape, Step, plan_shapes};

/// Imaginary tolerance matching `backend::real_statevector::REAL_EPS`.
const REAL_EPS: f64 = 1e-13;

/// Tighter tolerance for eliding identities or specializing real diagonal/anti-diagonal
/// ops so small real rotations such as `Ry(1e-13)` are not silently dropped.
const SPECIALIZE_EPS: f64 = 1e-15;

#[inline]
fn c_to_real(z: Complex64) -> Option<f64> {
    (z.im.abs() <= REAL_EPS).then_some(z.re)
}

fn mat2_to_real(m: &[[Complex64; 2]; 2]) -> Option<[[f64; 2]; 2]> {
    Some([
        [c_to_real(m[0][0])?, c_to_real(m[0][1])?],
        [c_to_real(m[1][0])?, c_to_real(m[1][1])?],
    ])
}

fn mat4_to_real(m: &[[Complex64; 4]; 4]) -> Option<[[f64; 4]; 4]> {
    let mut out = [[0.0_f64; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            out[r][c] = c_to_real(m[r][c])?;
        }
    }
    Some(out)
}

fn reject_complex(name: &str) -> PrismError {
    PrismError::BackendUnsupported {
        backend: "real_statevector".to_string(),
        operation: format!("gate {name} has nonzero imaginary entries"),
    }
}

/// One real gate of a lowered window, on global qubits.
#[derive(Clone, Copy, Debug)]
pub(crate) enum RealTileOp<'a> {
    Mat1 {
        q: usize,
        m: [[f64; 2]; 2],
    },
    Diag1 {
        q: usize,
        d: [f64; 2],
    },
    Anti1 {
        q: usize,
        d: [f64; 2],
    },
    Cx {
        control: usize,
        target: usize,
    },
    Swap {
        a: usize,
        b: usize,
    },
    Diag2 {
        a: usize,
        b: usize,
        d: [f64; 4],
    },
    Dense2q {
        hi: usize,
        lo: usize,
        m: [[f64; 4]; 4],
    },
    Gate {
        gate: &'a Gate,
        targets: &'a [usize],
    },
}

fn classify_real_1q(q: usize, m: [[f64; 2]; 2]) -> Option<RealTileOp<'static>> {
    if (m[0][1]).abs() <= SPECIALIZE_EPS && (m[1][0]).abs() <= SPECIALIZE_EPS {
        if (m[0][0] - 1.0).abs() <= SPECIALIZE_EPS && (m[1][1] - 1.0).abs() <= SPECIALIZE_EPS {
            return None;
        }
        return Some(RealTileOp::Diag1 {
            q,
            d: [m[0][0], m[1][1]],
        });
    }
    if (m[0][0]).abs() <= SPECIALIZE_EPS && (m[1][1]).abs() <= SPECIALIZE_EPS {
        return Some(RealTileOp::Anti1 {
            q,
            d: [m[0][1], m[1][0]],
        });
    }
    Some(RealTileOp::Mat1 { q, m })
}

fn classify_real_2q(hi: usize, lo: usize, m: [[f64; 4]; 4]) -> Option<RealTileOp<'static>> {
    let mut off_max = 0.0_f64;
    for (r, row) in m.iter().enumerate() {
        for (c, &v) in row.iter().enumerate() {
            if r != c {
                off_max = off_max.max(v.abs());
            }
        }
    }
    if off_max <= SPECIALIZE_EPS {
        let d = [m[0][0], m[1][1], m[2][2], m[3][3]];
        if d.iter().all(|&x| (x - 1.0).abs() <= SPECIALIZE_EPS) {
            return None;
        }
        return Some(RealTileOp::Diag2 { a: hi, b: lo, d });
    }
    Some(RealTileOp::Dense2q { hi, lo, m })
}

impl RealTileOp<'_> {
    fn check(&self, n: usize) -> Result<()> {
        match *self {
            Self::Mat1 { q, .. } | Self::Diag1 { q, .. } | Self::Anti1 { q, .. } => {
                check_qubit(n, q)
            }
            Self::Cx { control, target } => check_pair(n, control, target),
            Self::Swap { a, b } | Self::Diag2 { a, b, .. } => check_pair(n, a, b),
            Self::Dense2q { hi, lo, .. } => check_pair(n, hi, lo),
            Self::Gate { .. } => Ok(()),
        }
    }

    fn masks(&self) -> (u64, u64) {
        let bit = |q: usize| if q < 64 { 1u64 << q } else { 0 };
        match *self {
            Self::Diag1 { q, .. } => (bit(q), 0),
            Self::Diag2 { a, b, .. } => (bit(a) | bit(b), 0),
            Self::Mat1 { q, .. } | Self::Anti1 { q, .. } => {
                let m = bit(q);
                (m, m)
            }
            Self::Cx { control, target } => (bit(control) | bit(target), bit(target)),
            Self::Swap { a, b } | Self::Dense2q { hi: a, lo: b, .. } => {
                let m = bit(a) | bit(b);
                (m, m)
            }
            Self::Gate { gate, targets } => {
                let mut m = 0u64;
                for &q in targets {
                    m |= bit(q);
                }
                if let Gate::MultiPauliRot(data) = gate {
                    m |= data.support() as u64;
                }
                (m, m)
            }
        }
    }

    pub(crate) fn is_pure_z(&self) -> bool {
        matches!(
            *self,
            Self::Diag1 { d, .. }
                if (d[0] - 1.0).abs() <= SPECIALIZE_EPS && (d[1] + 1.0).abs() <= SPECIALIZE_EPS
        )
    }

    pub(crate) fn is_pure_x(&self) -> bool {
        matches!(
            *self,
            Self::Anti1 { d, .. }
                if (d[0] - 1.0).abs() <= SPECIALIZE_EPS && (d[1] - 1.0).abs() <= SPECIALIZE_EPS
        )
    }

    pub(crate) fn is_pure_cz(&self) -> bool {
        matches!(
            *self,
            Self::Diag2 { d, .. }
                if (d[0] - 1.0).abs() <= SPECIALIZE_EPS
                    && (d[1] - 1.0).abs() <= SPECIALIZE_EPS
                    && (d[2] - 1.0).abs() <= SPECIALIZE_EPS
                    && (d[3] + 1.0).abs() <= SPECIALIZE_EPS
        )
    }

    fn coefs(&self) -> Option<usize> {
        match self {
            Self::Mat1 { .. } => Some(4),
            Self::Diag1 { .. } => Some(if self.is_pure_z() { 0 } else { 2 }),
            Self::Anti1 { .. } => Some(if self.is_pure_x() { 0 } else { 2 }),
            Self::Cx { .. } | Self::Swap { .. } => Some(0),
            Self::Diag2 { .. } => Some(if self.is_pure_cz() { 0 } else { 4 }),
            Self::Dense2q { .. } => Some(16),
            Self::Gate { .. } => None,
        }
    }
}

/// Atomically validate and lower one real gate into `out`. Returns `BackendUnsupported`
/// without leaving partial ops in `out` if any entry is complex.
fn lower_real<'a>(
    out: &mut Vec<RealTileOp<'a>>,
    gate: &'a Gate,
    targets: &'a [usize],
) -> Result<()> {
    let start = out.len();
    let res = lower_real_inner(out, gate, targets);
    if res.is_err() {
        out.truncate(start);
    }
    res
}

fn lower_real_inner<'a>(
    out: &mut Vec<RealTileOp<'a>>,
    gate: &'a Gate,
    targets: &'a [usize],
) -> Result<()> {
    match gate {
        Gate::Id => Ok(()),
        Gate::H => {
            let s = FRAC_1_SQRT_2;
            out.push(RealTileOp::Mat1 {
                q: targets[0],
                m: [[s, s], [s, -s]],
            });
            Ok(())
        }
        Gate::X => {
            out.push(RealTileOp::Anti1 {
                q: targets[0],
                d: [1.0, 1.0],
            });
            Ok(())
        }
        Gate::Z => {
            out.push(RealTileOp::Diag1 {
                q: targets[0],
                d: [1.0, -1.0],
            });
            Ok(())
        }
        Gate::Ry(theta) => {
            let c = (theta / 2.0).cos();
            let s = (theta / 2.0).sin();
            if let Some(op) = classify_real_1q(targets[0], [[c, -s], [s, c]]) {
                out.push(op);
            }
            Ok(())
        }
        Gate::Cx => {
            out.push(RealTileOp::Cx {
                control: targets[0],
                target: targets[1],
            });
            Ok(())
        }
        Gate::Cz => {
            out.push(RealTileOp::Diag2 {
                a: targets[0],
                b: targets[1],
                d: [1.0, 1.0, 1.0, -1.0],
            });
            Ok(())
        }
        Gate::Swap => {
            out.push(RealTileOp::Swap {
                a: targets[0],
                b: targets[1],
            });
            Ok(())
        }
        Gate::Y | Gate::S | Gate::Sdg | Gate::T | Gate::Tdg | Gate::SX | Gate::SXdg => {
            Err(reject_complex(gate.name()))
        }
        Gate::QftBlock { .. } => Err(reject_complex("qft_block")),
        Gate::Rx(_) | Gate::Rz(_) | Gate::P(_) => {
            let m = mat2_to_real(&gate.matrix_2x2()).ok_or_else(|| reject_complex(gate.name()))?;
            if let Some(op) = classify_real_1q(targets[0], m) {
                out.push(op);
            }
            Ok(())
        }
        Gate::Rzz(_) => {
            let m = mat4_to_real(&gate.matrix_4x4()).ok_or_else(|| reject_complex("rzz"))?;
            if let Some(op) = classify_real_2q(targets[0], targets[1], m) {
                out.push(op);
            }
            Ok(())
        }
        Gate::Fused(m) => {
            let rm = mat2_to_real(m).ok_or_else(|| reject_complex("fused"))?;
            if let Some(op) = classify_real_1q(targets[0], rm) {
                out.push(op);
            }
            Ok(())
        }
        Gate::Fused2q(m) => {
            let rm = mat4_to_real(m).ok_or_else(|| reject_complex("fused_2q"))?;
            if let Some(op) = classify_real_2q(targets[0], targets[1], rm) {
                out.push(op);
            }
            Ok(())
        }
        Gate::MultiFused(data) => {
            for &(q, ref m) in &data.gates {
                let rm = mat2_to_real(m).ok_or_else(|| reject_complex("multi_fused"))?;
                if let Some(op) = classify_real_1q(q, rm) {
                    out.push(op);
                }
            }
            Ok(())
        }
        Gate::Multi2q(data) => {
            for &(q0, q1, ref m) in data.gates() {
                let rm = mat4_to_real(m).ok_or_else(|| reject_complex("multi_2q"))?;
                if let Some(op) = classify_real_2q(q0, q1, rm) {
                    out.push(op);
                }
            }
            Ok(())
        }
        Gate::BatchPhase(data) => {
            let ctrl = targets[0];
            for &(q, phase) in &data.phases {
                let r = c_to_real(phase).ok_or_else(|| reject_complex("batch_phase"))?;
                if (r - 1.0).abs() > SPECIALIZE_EPS {
                    out.push(RealTileOp::Diag2 {
                        a: ctrl,
                        b: q,
                        d: [1.0, 1.0, 1.0, r],
                    });
                }
            }
            Ok(())
        }
        Gate::BatchRzz(data) => {
            for &(q0, q1, theta) in &data.edges {
                let m = mat4_to_real(&Gate::Rzz(theta).matrix_4x4())
                    .ok_or_else(|| reject_complex("batch_rzz"))?;
                if let Some(op) = classify_real_2q(q0, q1, m) {
                    out.push(op);
                }
            }
            Ok(())
        }
        Gate::DiagonalBatch(data) => {
            for entry in &data.entries {
                match *entry {
                    DiagEntry::Phase1q { qubit, d0, d1 } => {
                        let r0 = c_to_real(d0).ok_or_else(|| reject_complex("diagonal_batch"))?;
                        let r1 = c_to_real(d1).ok_or_else(|| reject_complex("diagonal_batch"))?;
                        if let Some(op) = classify_real_1q(qubit, [[r0, 0.0], [0.0, r1]]) {
                            out.push(op);
                        }
                    }
                    DiagEntry::Phase2q { q0, q1, phase } => {
                        let rp =
                            c_to_real(phase).ok_or_else(|| reject_complex("diagonal_batch"))?;
                        if (rp - 1.0).abs() > SPECIALIZE_EPS {
                            out.push(RealTileOp::Diag2 {
                                a: q0,
                                b: q1,
                                d: [1.0, 1.0, 1.0, rp],
                            });
                        }
                    }
                    DiagEntry::Parity2q { q0, q1, same, diff } => {
                        let rs = c_to_real(same).ok_or_else(|| reject_complex("diagonal_batch"))?;
                        let rd = c_to_real(diff).ok_or_else(|| reject_complex("diagonal_batch"))?;
                        out.push(RealTileOp::Diag2 {
                            a: q0,
                            b: q1,
                            d: [rs, rd, rd, rs],
                        });
                    }
                }
            }
            Ok(())
        }
        Gate::Cu(m) => {
            let rm = mat2_to_real(m).ok_or_else(|| reject_complex("cu"))?;
            let mat4 = [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, rm[0][0], rm[0][1]],
                [0.0, 0.0, rm[1][0], rm[1][1]],
            ];
            if let Some(op) = classify_real_2q(targets[0], targets[1], mat4) {
                out.push(op);
            }
            Ok(())
        }
        Gate::Mcu(_) | Gate::Unitary(_) | Gate::PauliRot(_) | Gate::MultiPauliRot(_) => {
            out.push(RealTileOp::Gate { gate, targets });
            Ok(())
        }
    }
}

/// Lowered real gates of one window, planned and launched on [`RealWindow::flush`].
#[derive(Default)]
pub(crate) struct RealWindow<'a> {
    ops: Vec<RealTileOp<'a>>,
    plan: Plan,
}

impl<'a> RealWindow<'a> {
    /// Atomically validate and lower `gate` for an `n`-qubit real state.
    pub(crate) fn push(&mut self, gate: &'a Gate, targets: &'a [usize], n: usize) -> Result<()> {
        let start = self.ops.len();
        if let Err(err) = lower_real(&mut self.ops, gate, targets) {
            self.ops.truncate(start);
            return Err(err);
        }
        if let Err(err) = self.ops[start..].iter().try_for_each(|op| op.check(n)) {
            self.ops.truncate(start);
            return Err(err);
        }
        Ok(())
    }

    /// Plan and launch every pushed op, sending [`RealTileOp::Gate`] to `dispatch`.
    pub(crate) fn flush(
        &mut self,
        state: &mut GpuRealState,
        mut dispatch: impl FnMut(&mut GpuRealState, &Gate, &[usize]) -> Result<()>,
    ) -> Result<()> {
        if self.ops.is_empty() {
            return Ok(());
        }
        let ctx = state.context().clone();
        let shapes: Vec<Shape> = self
            .ops
            .iter()
            .map(|op| {
                let (touched, moved) = op.masks();
                Shape {
                    touched,
                    moved,
                    coefs: op.coefs().map_or(u32::MAX, |c| c as u32),
                }
            })
            .collect();
        plan_shapes(
            &shapes,
            state.num_qubits(),
            &rk::RMIX_TILE_GEOMETRY,
            &mut self.plan,
        );
        for step in &self.plan.steps {
            match step {
                Step::Tile { qubits, ops } => {
                    let tile_ops = self.plan.order[ops.clone()]
                        .iter()
                        .map(|&i| &self.ops[i as usize]);
                    rk::launch_apply_mixed_tile(&ctx, state, *qubits, tile_ops)?;
                }
                Step::Ozaki5q { .. } => unreachable!("real planner emits no Ozaki5q steps"),
                Step::Single(i) => match self.ops[*i as usize] {
                    RealTileOp::Gate { gate, targets } => dispatch(state, gate, targets)?,
                    op => launch_single(&ctx, state, &op)?,
                },
            }
        }
        self.ops.clear();
        Ok(())
    }
}

fn launch_single(
    ctx: &crate::gpu::GpuContext,
    state: &mut GpuRealState,
    op: &RealTileOp<'_>,
) -> Result<()> {
    match *op {
        RealTileOp::Mat1 { q, m } => rk::launch_apply_gate_1q(ctx, state, q, m),
        RealTileOp::Diag1 { q, d } => rk::launch_apply_diagonal_1q(ctx, state, q, d[0], d[1]),
        RealTileOp::Anti1 { q, d } => {
            rk::launch_apply_gate_1q(ctx, state, q, [[0.0, d[0]], [d[1], 0.0]])
        }
        RealTileOp::Cx { control, target } => rk::launch_apply_cx(ctx, state, control, target),
        RealTileOp::Swap { a, b } => rk::launch_apply_swap(ctx, state, a, b),
        RealTileOp::Diag2 { a, b, d } => {
            if op.is_pure_cz() {
                rk::launch_apply_cz(ctx, state, a, b)
            } else {
                let mut m = [[0.0_f64; 4]; 4];
                for (r, &v) in d.iter().enumerate() {
                    m[r][r] = v;
                }
                rk::launch_apply_fused_2q(ctx, state, a, b, &m)
            }
        }
        RealTileOp::Dense2q { hi, lo, m } => rk::launch_apply_fused_2q(ctx, state, hi, lo, &m),
        RealTileOp::Gate { .. } => unreachable!("gates dispatch through the backend"),
    }
}
