//! Real IEEE-754 `f64` statevector simulation backend.
//!
//! Stores a contiguous `Vec<f64>` of length `2^n` (8 bytes per amplitude) for circuits
//! whose gate matrices are strictly real (`H`, `X`, `Z`, `Ry`, `Cx`, `Cz`, `Swap`, odd Y
//! Pauli rotations, and real fused, controlled, or dense unitaries).
//!
//! # Memory layout
//!
//! State is a contiguous `Vec<f64>` of length `2^n` on the host (or a `2^n` `f64` device
//! buffer when attached to a CUDA context via `with_gpu` or `with_gpu_auto`), indexed with
//! qubit 0 as the least significant bit. Footprint is half that of [`StatevectorBackend`],
//! fitting one additional qubit in host RAM or VRAM and packing 2^15 amplitudes into a
//! 256 KiB L2 tile (or 2^12 amplitudes into a 32 KiB GPU shared-memory tile).
//!
//! # Gate support
//!
//! Supports all real gates natively, including `Fused`, `Fused2q`, `MultiFused`,
//! `Multi2q`, `Cu`, `Mcu`, `Unitary`, `BatchPhase`, `DiagonalBatch`, and odd `Y`
//! `PauliRot`. Gates with nonzero imaginary matrix entries return `BackendUnsupported`.
//! Use [`circuit_is_real`] before running, or [`RealStatevectorBackend::promote_to_complex`]
//! to hand off to [`StatevectorBackend`].
//!
//! # When to prefer this backend
//!
//! - Real amplitude variational ansatze (`RealAmplitudes`, `Ry + Cx`), Grover search,
//!   and time reversal symmetric quantum chemistry circuits at 20 qubits and up.
//! - Workloads near the memory limit that benefit from half the amplitude footprint.
//!
//! # When NOT to use this backend
//!
//! - Circuits containing complex gates (`S`, `T`, `Rx`, `Rz`, `Rzz`, `P`, `QftBlock`,
//!   or general complex unitaries).

#[cfg(feature = "gpu")]
mod gpu;
pub(crate) mod kernels;
mod schedule;
#[cfg(test)]
mod tests;

use std::borrow::Cow;
use std::f64::consts::FRAC_1_SQRT_2;
#[cfg(feature = "gpu")]
use std::sync::Arc;

use num_complex::Complex64;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

#[cfg(feature = "parallel")]
use crate::backend::kernel_parallel_qubits;
use crate::backend::statevector::StatevectorBackend;
use crate::backend::{
    Backend, NORM_CLAMP_MIN, check_state_allocation, dense_statevector_len, overlap,
    reserve_dense_output, statevector_probability_len,
};
use crate::circuit::fusion::{FusionProfile, fuse_circuit_for_profile};
use crate::circuit::{Circuit, Instruction};
use crate::error::{PrismError, Result};
use crate::gates::{
    BatchPhaseData, BatchRzzData, DiagEntry, DiagonalBatchData, Gate, McuData, Multi2qData,
    MultiFusedData, MultiPauliRotData, PauliRotData,
};
#[cfg(feature = "gpu")]
use crate::gpu::GpuContext;
#[cfg(feature = "gpu")]
use crate::gpu::real_state::GpuRealState;
use crate::limits::{LimitKnob, ResolvedLimits};
use crate::metadata::Placement;
use crate::observable::pauli_masks;
use crate::pauli::{PauliAxis, PauliTerm};

pub(crate) use crate::gates::{REAL_EPS, SPECIALIZE_EPS, c_to_real, mat2_to_real, mat4_to_real};

#[inline(always)]
fn entry_is_real<const STRUCTURAL: bool>(z: Complex64) -> bool {
    if STRUCTURAL {
        z.im == 0.0 && z.re.is_finite()
    } else {
        z.im.abs() <= REAL_EPS
    }
}

fn gate_is_real_impl<const STRUCTURAL: bool>(gate: &Gate) -> bool {
    match gate {
        Gate::Id | Gate::H | Gate::X | Gate::Z | Gate::Cx | Gate::Cz | Gate::Swap => true,
        Gate::Ry(theta) => !STRUCTURAL || theta.is_finite(),
        Gate::Y
        | Gate::S
        | Gate::Sdg
        | Gate::T
        | Gate::Tdg
        | Gate::SX
        | Gate::SXdg
        | Gate::QftBlock { .. } => false,
        Gate::Rx(theta) | Gate::Rz(theta) | Gate::Rzz(theta) => {
            !STRUCTURAL && (theta / 2.0).sin().abs() <= REAL_EPS
        }
        Gate::P(theta) => !STRUCTURAL && theta.sin().abs() <= REAL_EPS,
        Gate::Cu(m) | Gate::Fused(m) => m.iter().flatten().all(|&z| entry_is_real::<STRUCTURAL>(z)),
        Gate::Mcu(data) => data
            .mat
            .iter()
            .flatten()
            .all(|&z| entry_is_real::<STRUCTURAL>(z)),
        Gate::Fused2q(m) => m.iter().flatten().all(|&z| entry_is_real::<STRUCTURAL>(z)),
        Gate::MultiFused(data) => data
            .gates
            .iter()
            .all(|(_, m)| m.iter().flatten().all(|&z| entry_is_real::<STRUCTURAL>(z))),
        Gate::Multi2q(data) => data
            .gates()
            .iter()
            .all(|(_, _, m)| m.iter().flatten().all(|&z| entry_is_real::<STRUCTURAL>(z))),
        Gate::Unitary(data) => data
            .matrix()
            .iter()
            .all(|&z| entry_is_real::<STRUCTURAL>(z)),
        Gate::BatchPhase(data) => data
            .phases
            .iter()
            .all(|&(_, phase)| entry_is_real::<STRUCTURAL>(phase)),
        Gate::BatchRzz(data) => {
            !STRUCTURAL
                && data
                    .edges
                    .iter()
                    .all(|&(_, _, theta)| (theta / 2.0).sin().abs() <= REAL_EPS)
        }
        Gate::DiagonalBatch(data) => data.entries.iter().all(|e| match e {
            DiagEntry::Phase1q { d0, d1, .. } => {
                entry_is_real::<STRUCTURAL>(*d0) && entry_is_real::<STRUCTURAL>(*d1)
            }
            DiagEntry::Phase2q { phase, .. } => entry_is_real::<STRUCTURAL>(*phase),
            DiagEntry::Parity2q { same, diff, .. } => {
                entry_is_real::<STRUCTURAL>(*same) && entry_is_real::<STRUCTURAL>(*diff)
            }
        }),
        Gate::PauliRot(data) => {
            data.theta.is_finite()
                && (count_y_axes(&data.axes) % 2 == 1
                    || (!STRUCTURAL && (data.theta / 2.0).sin().abs() <= REAL_EPS))
        }
        Gate::MultiPauliRot(data) => data.rotations.iter().all(|&(xm, zm, theta)| {
            theta.is_finite()
                && ((xm & zm).count_ones() % 2 == 1
                    || (!STRUCTURAL && (theta / 2.0).sin().abs() <= REAL_EPS))
        }),
    }
}

/// Return true if `gate` has a real matrix in the computational basis (up to `1e-13`).
pub fn gate_is_real(gate: &Gate) -> bool {
    gate_is_real_impl::<false>(gate)
}

/// Structural real check for automatic dispatch independent of rotation angles.
/// Disqualifies `Rx`/`Rz`/`P`/`Rzz` families so parameter binding or fusion cannot turn
/// a circuit routed to the real statevector complex.
pub(crate) fn gate_is_structurally_real(gate: &Gate) -> bool {
    gate_is_real_impl::<true>(gate)
}

/// Return true if every gate in `circuit` (including inside conditionals and regions) is
/// strictly real in the computational basis.
pub fn circuit_is_real(circuit: &Circuit) -> bool {
    instructions_are_real(&circuit.instructions)
}

fn instructions_are_real(instructions: &[Instruction]) -> bool {
    instructions.iter().all(|inst| match inst {
        Instruction::Gate { gate, .. } | Instruction::Conditional { gate, .. } => {
            gate_is_real(gate)
        }
        Instruction::Region(region) => instructions_are_real(region.body()),
        Instruction::Measure { .. }
        | Instruction::Reset { .. }
        | Instruction::Barrier { .. }
        | Instruction::Save { .. } => true,
    })
}

#[inline]
fn real_only(z: Complex64) -> Complex64 {
    Complex64::new(z.re, 0.0)
}

#[inline]
fn count_y_axes(axes: &[PauliAxis]) -> usize {
    axes.iter().filter(|&&a| matches!(a, PauliAxis::Y)).count()
}

#[inline]
fn snap_half_angle(theta: f64) -> f64 {
    if (theta / 2.0).cos() < 0.0 {
        std::f64::consts::TAU
    } else {
        0.0
    }
}

#[inline]
fn parity_sign(bits: usize) -> f64 {
    if bits.count_ones() & 1 == 1 {
        -1.0
    } else {
        1.0
    }
}

fn zero_mat<const N: usize>(m: &[[Complex64; N]; N]) -> [[Complex64; N]; N] {
    let mut out = [[Complex64::new(0.0, 0.0); N]; N];
    for r in 0..N {
        for c in 0..N {
            out[r][c] = real_only(m[r][c]);
        }
    }
    out
}

fn gate_needs_real_snap(gate: &Gate) -> bool {
    match gate {
        Gate::Id | Gate::H | Gate::X | Gate::Z | Gate::Ry(_) | Gate::Cx | Gate::Cz | Gate::Swap => {
            false
        }
        Gate::Rx(_) | Gate::Rz(_) | Gate::Rzz(_) | Gate::P(_) => true,
        Gate::Cu(m) | Gate::Fused(m) => m.iter().flatten().any(|z| z.im != 0.0),
        Gate::Mcu(data) => data.mat.iter().flatten().any(|z| z.im != 0.0),
        Gate::Fused2q(m) => m.iter().flatten().any(|z| z.im != 0.0),
        Gate::MultiFused(data) => data
            .gates
            .iter()
            .any(|(_, m)| m.iter().flatten().any(|z| z.im != 0.0)),
        Gate::Multi2q(data) => data
            .gates()
            .iter()
            .any(|(_, _, m)| m.iter().flatten().any(|z| z.im != 0.0)),
        Gate::Unitary(data) => data.matrix().iter().any(|z| z.im != 0.0),
        Gate::BatchPhase(data) => data.phases.iter().any(|(_, p)| p.im != 0.0),
        Gate::BatchRzz(data) => !data.edges.is_empty(),
        Gate::DiagonalBatch(data) => data.entries.iter().any(|e| match e {
            DiagEntry::Phase1q { d0, d1, .. } => d0.im != 0.0 || d1.im != 0.0,
            DiagEntry::Phase2q { phase, .. } => phase.im != 0.0,
            DiagEntry::Parity2q { same, diff, .. } => same.im != 0.0 || diff.im != 0.0,
        }),
        Gate::PauliRot(data) => {
            count_y_axes(&data.axes).is_multiple_of(2) && (data.theta / 2.0).sin() != 0.0
        }
        Gate::MultiPauliRot(data) => data.rotations.iter().any(|&(xm, zm, theta)| {
            (xm & zm).count_ones().is_multiple_of(2) && (theta / 2.0).sin() != 0.0
        }),
        Gate::Y
        | Gate::S
        | Gate::Sdg
        | Gate::T
        | Gate::Tdg
        | Gate::SX
        | Gate::SXdg
        | Gate::QftBlock { .. } => false,
    }
}

fn snap_real_gate(gate: &Gate) -> Gate {
    match gate {
        Gate::P(theta) => {
            if theta.cos() < 0.0 {
                Gate::Z
            } else {
                Gate::Id
            }
        }
        Gate::Rx(theta) | Gate::Rz(theta) => {
            if (theta / 2.0).cos() < 0.0 {
                Gate::Fused(Box::new([
                    [Complex64::new(-1.0, 0.0), Complex64::new(0.0, 0.0)],
                    [Complex64::new(0.0, 0.0), Complex64::new(-1.0, 0.0)],
                ]))
            } else {
                Gate::Id
            }
        }
        Gate::Rzz(theta) => {
            if (theta / 2.0).cos() < 0.0 {
                let mut m = [[Complex64::new(0.0, 0.0); 4]; 4];
                for (i, row) in m.iter_mut().enumerate() {
                    row[i] = Complex64::new(-1.0, 0.0);
                }
                Gate::Fused2q(Box::new(m))
            } else {
                Gate::Id
            }
        }
        Gate::Cu(m) => Gate::Cu(Box::new(zero_mat(m))),
        Gate::Mcu(data) => Gate::Mcu(Box::new(McuData {
            num_controls: data.num_controls,
            mat: zero_mat(&data.mat),
        })),
        Gate::Fused(m) => Gate::Fused(Box::new(zero_mat(m))),
        Gate::Fused2q(m) => Gate::Fused2q(Box::new(zero_mat(m))),
        Gate::MultiFused(data) => Gate::MultiFused(Box::new(MultiFusedData {
            gates: data
                .gates
                .iter()
                .map(|&(q, ref m)| (q, zero_mat(m)))
                .collect(),
            all_diagonal: data.all_diagonal,
        })),
        Gate::Multi2q(data) => Gate::Multi2q(Box::new(Multi2qData::new(
            data.gates()
                .iter()
                .map(|&(q0, q1, ref m)| (q0, q1, zero_mat(m)))
                .collect(),
        ))),
        Gate::Unitary(data) => {
            let real_mat: Vec<Complex64> = data.matrix().iter().map(|&z| real_only(z)).collect();
            Gate::unitary(real_mat, data.num_qubits()).unwrap_or_else(|_| gate.clone())
        }
        Gate::BatchPhase(data) => Gate::BatchPhase(Box::new(BatchPhaseData {
            phases: data
                .phases
                .iter()
                .map(|&(q, p)| (q, real_only(p)))
                .collect(),
        })),
        Gate::BatchRzz(data) => Gate::BatchRzz(Box::new(BatchRzzData {
            edges: data
                .edges
                .iter()
                .map(|&(q0, q1, theta)| (q0, q1, snap_half_angle(theta)))
                .collect(),
        })),
        Gate::DiagonalBatch(data) => Gate::DiagonalBatch(Box::new(DiagonalBatchData {
            entries: data
                .entries
                .iter()
                .map(|e| match *e {
                    DiagEntry::Phase1q { qubit, d0, d1 } => DiagEntry::Phase1q {
                        qubit,
                        d0: real_only(d0),
                        d1: real_only(d1),
                    },
                    DiagEntry::Phase2q { q0, q1, phase } => DiagEntry::Phase2q {
                        q0,
                        q1,
                        phase: real_only(phase),
                    },
                    DiagEntry::Parity2q { q0, q1, same, diff } => DiagEntry::Parity2q {
                        q0,
                        q1,
                        same: real_only(same),
                        diff: real_only(diff),
                    },
                })
                .collect(),
        })),
        Gate::PauliRot(data) => {
            if count_y_axes(&data.axes).is_multiple_of(2) {
                Gate::PauliRot(Box::new(PauliRotData {
                    axes: data.axes.clone(),
                    theta: snap_half_angle(data.theta),
                }))
            } else {
                gate.clone()
            }
        }
        Gate::MultiPauliRot(data) => Gate::MultiPauliRot(Box::new(MultiPauliRotData {
            rotations: data
                .rotations
                .iter()
                .map(|&(xm, zm, theta)| {
                    if (xm & zm).count_ones().is_multiple_of(2) {
                        (xm, zm, snap_half_angle(theta))
                    } else {
                        (xm, zm, theta)
                    }
                })
                .collect(),
        })),
        Gate::Id
        | Gate::H
        | Gate::X
        | Gate::Y
        | Gate::Z
        | Gate::S
        | Gate::Sdg
        | Gate::T
        | Gate::Tdg
        | Gate::SX
        | Gate::SXdg
        | Gate::Ry(_)
        | Gate::Cx
        | Gate::Cz
        | Gate::Swap
        | Gate::QftBlock { .. } => gate.clone(),
    }
}

fn instructions_need_real_snap(instructions: &[Instruction]) -> bool {
    instructions.iter().any(|inst| match inst {
        Instruction::Gate { gate, .. } | Instruction::Conditional { gate, .. } => {
            gate_needs_real_snap(gate)
        }
        Instruction::Region(region) => instructions_need_real_snap(region.body()),
        _ => false,
    })
}

fn snap_instructions_in_place(instructions: &mut [Instruction]) {
    for inst in instructions {
        match inst {
            Instruction::Gate { gate, .. } | Instruction::Conditional { gate, .. }
                if gate_needs_real_snap(gate) =>
            {
                *gate = snap_real_gate(gate);
            }
            Instruction::Region(region) if instructions_need_real_snap(region.body()) => {
                let mut body = region.body().to_vec();
                snap_instructions_in_place(&mut body);
                **region = crate::circuit::GuardedRegion::new(region.condition().clone(), body);
            }
            _ => {}
        }
    }
}

/// Zero out sub-`REAL_EPS` imaginary parts before fusion so chained real gates
/// cannot drift above `REAL_EPS` during matrix multiplication.
fn snap_real_circuit(circuit: &Circuit) -> Cow<'_, Circuit> {
    if !instructions_need_real_snap(&circuit.instructions) {
        return Cow::Borrowed(circuit);
    }
    let mut out = circuit.clone();
    snap_instructions_in_place(&mut out.instructions);
    Cow::Owned(out)
}

/// Real `f64` statevector backend.
pub struct RealStatevectorBackend {
    num_qubits: usize,
    amps: Vec<f64>,
    classical_bits: Vec<bool>,
    rng: ChaCha8Rng,
    limits: ResolvedLimits,
    schedule: crate::backend::statevector::schedule::Schedule,
    #[cfg(feature = "gpu")]
    gpu_context: Option<Arc<GpuContext>>,
    #[cfg(feature = "gpu")]
    gpu_state: Option<GpuRealState>,
    #[cfg(feature = "gpu")]
    gpu_soft: bool,
    #[cfg(feature = "gpu")]
    measure_defer: Option<crate::gpu::MeasureDefer>,
}

impl RealStatevectorBackend {
    /// Backend under the process default [`Limits`](crate::Limits).
    pub fn new(seed: u64) -> Self {
        Self::with_limits(seed, &ResolvedLimits::process_default())
    }

    pub(crate) fn with_limits(seed: u64, limits: &ResolvedLimits) -> Self {
        Self {
            num_qubits: 0,
            amps: Vec::new(),
            classical_bits: Vec::new(),
            rng: ChaCha8Rng::seed_from_u64(seed),
            limits: *limits,
            schedule: crate::backend::statevector::schedule::Schedule::default(),
            #[cfg(feature = "gpu")]
            gpu_context: None,
            #[cfg(feature = "gpu")]
            gpu_state: None,
            #[cfg(feature = "gpu")]
            gpu_soft: false,
            #[cfg(feature = "gpu")]
            measure_defer: None,
        }
    }

    /// True when the state currently lives in CUDA device memory.
    #[inline]
    pub(crate) fn is_gpu_resident(&self) -> bool {
        #[cfg(feature = "gpu")]
        {
            self.gpu_state.is_some()
        }
        #[cfg(not(feature = "gpu"))]
        {
            false
        }
    }

    /// Borrow the underlying host real amplitude slice of length `2^n` (empty when
    /// resident on a GPU device).
    pub fn real_state_vector(&self) -> &[f64] {
        &self.amps
    }

    /// Borrow the underlying host real amplitude slice mutably.
    pub(crate) fn real_state_vector_mut(&mut self) -> &mut [f64] {
        &mut self.amps
    }

    /// Ensure the host real amplitude buffer is sized for `num_qubits` and return it for
    /// in-place overwrite, reusing the existing allocation when the width matches.
    pub(crate) fn ensure_host_real_state_mut(
        &mut self,
        num_qubits: usize,
        num_classical_bits: usize,
    ) -> Result<&mut [f64]> {
        #[cfg(feature = "parallel")]
        crate::backend::init_thread_pool();
        let mut cap = self.limits.statevector_qubits;
        cap.value = cap.value.saturating_add(1);
        check_state_allocation(self.name(), num_qubits, cap, LimitKnob::StatevectorQubits)?;
        crate::backend::init_classical_bits(&mut self.classical_bits, num_classical_bits);
        #[cfg(feature = "gpu")]
        {
            self.gpu_state = None;
            self.measure_defer = None;
        }
        let dim = 1usize << num_qubits;
        if self.amps.len() != dim {
            self.num_qubits = 0;
            self.amps.clear();
            reserve_dense_output(&mut self.amps, dim, "RealStatevector", "host state buffer")?;
            self.amps.resize(dim, 0.0);
        }
        self.num_qubits = num_qubits;
        Ok(&mut self.amps)
    }

    /// Copy `src` into this backend's host real amplitude buffer in place.
    pub(crate) fn load_host_real_state_in_place(
        &mut self,
        src: &[f64],
        num_qubits: usize,
        num_classical_bits: usize,
    ) -> Result<()> {
        let dst = self.ensure_host_real_state_mut(num_qubits, num_classical_bits)?;
        debug_assert_eq!(dst.len(), src.len());
        #[cfg(feature = "parallel")]
        if num_qubits >= 20 {
            use rayon::prelude::*;
            dst.par_chunks_mut(1 << 16)
                .zip(src.par_chunks(1 << 16))
                .for_each(|(d, s)| d.copy_from_slice(s));
            return Ok(());
        }
        dst.copy_from_slice(src);
        Ok(())
    }

    /// Initialize directly from an owned real state vector (used by adjoint gradients).
    pub(crate) fn init_from_real_state(
        &mut self,
        state: Vec<f64>,
        num_classical_bits: usize,
    ) -> Result<()> {
        debug_assert!(state.len().is_power_of_two() && !state.is_empty());
        let n = state.len().trailing_zeros() as usize;
        self.num_qubits = n;
        self.amps = state;
        self.classical_bits = vec![false; num_classical_bits];
        #[cfg(feature = "gpu")]
        {
            self.gpu_state = None;
            self.measure_defer = None;
        }
        Ok(())
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn init_gpu_zeros(
        &mut self,
        num_qubits: usize,
        num_classical_bits: usize,
    ) -> Result<()> {
        let ctx = self
            .gpu_context
            .as_ref()
            .expect("init_gpu_zeros requires a GPU context")
            .clone();
        self.num_qubits = num_qubits;
        self.amps.clear();
        self.classical_bits = vec![false; num_classical_bits];
        self.measure_defer = None;
        if let Some(existing) = self.gpu_state.as_mut()
            && existing.num_qubits() == num_qubits
        {
            existing.reset_all_zeros()?;
            return Ok(());
        }
        self.gpu_state = None;
        self.gpu_state = Some(GpuRealState::alloc_zeros(ctx, num_qubits)?);
        Ok(())
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn gpu_buffer(&self) -> Option<&crate::gpu::GpuBuffer<f64>> {
        self.gpu_state.as_ref().map(|g| g.buffer())
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn gpu_buffer_mut(&mut self) -> Option<&mut crate::gpu::GpuBuffer<f64>> {
        self.gpu_state.as_mut().map(|g| g.buffer_mut())
    }

    /// Execute `circuit` on this backend, fusing unitary gates through the active fusion
    /// profile.
    pub fn run_circuit(&mut self, circuit: &Circuit) -> Result<()> {
        if !circuit_is_real(circuit) {
            return Err(PrismError::BackendUnsupported {
                backend: self.name().into(),
                operation: "circuit contains complex gates".into(),
            });
        }
        self.init(circuit.num_qubits, circuit.num_classical_bits)?;
        let snapped = snap_real_circuit(circuit);
        let profile = self.fusion_profile(circuit.num_qubits);
        let fused: Cow<'_, Circuit> =
            fuse_circuit_for_profile(&snapped, true, circuit.num_qubits, profile);
        self.apply_instructions(&fused.instructions)
    }

    fn widen_amps_to_complex(&self, op: &str) -> Result<Vec<Complex64>> {
        let len = self.amps.len();
        let mut out = Vec::new();
        reserve_dense_output(&mut out, len, self.name(), op)?;
        let dst = &mut out.spare_capacity_mut()[..len];

        #[cfg(feature = "parallel")]
        if self.num_qubits >= kernel_parallel_qubits() {
            use rayon::prelude::*;
            dst.par_chunks_mut(4096)
                .zip(self.amps.par_chunks(4096))
                .for_each(|(out_chunk, amp_chunk)| {
                    for (slot, &re) in out_chunk.iter_mut().zip(amp_chunk.iter()) {
                        slot.write(Complex64::new(re, 0.0));
                    }
                });
        } else {
            for (slot, &re) in dst.iter_mut().zip(self.amps.iter()) {
                slot.write(Complex64::new(re, 0.0));
            }
        }
        #[cfg(not(feature = "parallel"))]
        for (slot, &re) in dst.iter_mut().zip(self.amps.iter()) {
            slot.write(Complex64::new(re, 0.0));
        }

        // SAFETY: `len == self.amps.len()`, every slot in `0..len` was initialized via
        // `MaybeUninit::write`, and `reserve_dense_output` allocated at least `len` capacity.
        unsafe {
            out.set_len(len);
        }
        Ok(out)
    }

    /// Promote the current real state into a host complex [`StatevectorBackend`] with
    /// zero precision loss.
    pub fn promote_to_complex(&self) -> Result<StatevectorBackend> {
        #[cfg(feature = "gpu")]
        let complex = if self.gpu_state.is_some() {
            self.export_statevector_gpu()?
        } else {
            self.widen_amps_to_complex("promote_to_complex")?
        };
        #[cfg(not(feature = "gpu"))]
        let complex = self.widen_amps_to_complex("promote_to_complex")?;

        let mut sv = StatevectorBackend::with_limits(0, &self.limits);
        sv.num_qubits = self.num_qubits;
        sv.state = complex;
        sv.classical_bits = self.classical_bits.clone();
        sv.rng = self.rng.clone();
        Ok(sv)
    }

    #[cfg(not(feature = "gpu"))]
    pub(crate) fn walks_on_device(&self, _num_shots: usize) -> bool {
        false
    }

    #[cfg(not(feature = "gpu"))]
    pub(crate) fn sample_sorted_on_device(&self, _sorted: &[f64]) -> Result<Option<Vec<u32>>> {
        Ok(None)
    }

    fn reject_complex(&self, gate_name: &str) -> PrismError {
        PrismError::BackendUnsupported {
            backend: self.name().into(),
            operation: format!(
                "gate `{gate_name}` has complex matrix entries (real statevector supports real gates only)"
            ),
        }
    }

    #[inline]
    fn apply_1q_mat(&mut self, target: usize, rm: &[[f64; 2]; 2]) {
        kernels::apply_1q_real(&mut self.amps, self.num_qubits, target, rm);
    }

    fn apply_1q_checked(
        &mut self,
        target: usize,
        m: &[[Complex64; 2]; 2],
        name: &str,
    ) -> Result<()> {
        let rm = mat2_to_real(m).ok_or_else(|| self.reject_complex(name))?;
        self.apply_1q_mat(target, &rm);
        Ok(())
    }

    fn apply_2q_checked(
        &mut self,
        q0: usize,
        q1: usize,
        m: &[[Complex64; 4]; 4],
        name: &str,
    ) -> Result<()> {
        let rm = mat4_to_real(m).ok_or_else(|| self.reject_complex(name))?;
        kernels::apply_2q_real(&mut self.amps, self.num_qubits, q0, q1, &rm);
        Ok(())
    }

    fn apply_mcu_real(&mut self, targets: &[usize], m: &[[f64; 2]; 2]) {
        let (&target, controls) = targets.split_last().expect("mcu has target");
        assert!(
            target < self.num_qubits,
            "real_statevector mcu target {target} out of bounds for {} qubits",
            self.num_qubits
        );
        kernels::apply_mcu_real_fast(&mut self.amps, self.num_qubits, controls, target, m);
    }

    fn apply_dense_unitary_real(&mut self, targets: &[usize], mat: &[f64]) {
        let k = targets.len();
        let sub_dim = 1usize << k;
        let len = self.amps.len();
        let mut target_mask = 0usize;
        for &q in targets {
            assert!(
                q < self.num_qubits && (target_mask & (1usize << q)) == 0,
                "real_statevector unitary target {q} invalid for {} qubits",
                self.num_qubits
            );
            target_mask |= 1usize << q;
        }
        let mut buf = vec![0.0f64; sub_dim];
        let mut out = vec![0.0f64; sub_dim];
        let mut idx_map = vec![0usize; sub_dim];
        for i in 0..len {
            if (i & target_mask) != 0 {
                continue;
            }
            for s in 0..sub_dim {
                let mut idx = i;
                for (bit, &q) in targets.iter().enumerate() {
                    if ((s >> (k - 1 - bit)) & 1) != 0 {
                        idx |= 1usize << q;
                    }
                }
                idx_map[s] = idx;
                buf[s] = self.amps[idx];
            }
            for r in 0..sub_dim {
                let row = &mat[r * sub_dim..(r + 1) * sub_dim];
                let mut acc = 0.0;
                for c in 0..sub_dim {
                    acc += row[c] * buf[c];
                }
                out[r] = acc;
            }
            for s in 0..sub_dim {
                self.amps[idx_map[s]] = out[s];
            }
        }
    }

    fn apply_pauli_rot_masks(&mut self, xmask: usize, zmask: usize, angle: f64) -> Result<()> {
        if !angle.is_finite() {
            return Err(self.reject_complex("pauli_rot"));
        }
        let num_y = (xmask & zmask).count_ones() as usize;
        let cos = (angle / 2.0).cos();
        let sin = (angle / 2.0).sin();
        if num_y.is_multiple_of(2) {
            if sin.abs() > REAL_EPS {
                return Err(self.reject_complex("pauli_rot"));
            }
            if cos < 0.0 {
                for a in &mut self.amps {
                    *a = -*a;
                }
            }
            return Ok(());
        }

        // Odd number of Y factors: (-i) * i^{num_y} = (-1)^{(num_y - 1)/2} is real.
        let coeff = if ((num_y - 1) / 2).is_multiple_of(2) {
            sin
        } else {
            -sin
        };
        let len = self.amps.len();
        assert!(
            xmask < len && zmask < len,
            "real_statevector pauli_rot masks ({xmask:#x}, {zmask:#x}) out of bounds for len {len}"
        );
        for i in 0..len {
            let j = i ^ xmask;
            if i < j {
                let s_ij = parity_sign(j & zmask);
                let a = self.amps[i];
                let b = self.amps[j];
                let k_val = coeff * s_ij;
                self.amps[i] = cos * a + k_val * b;
                self.amps[j] = cos * b - k_val * a;
            }
        }
        Ok(())
    }

    fn apply_pauli_rot_real(
        &mut self,
        targets: &[usize],
        axes: &[PauliAxis],
        angle: f64,
    ) -> Result<()> {
        let mut xmask = 0usize;
        let mut zmask = 0usize;
        for (&q, &axis) in targets.iter().zip(axes.iter()) {
            assert!(
                q < self.num_qubits,
                "real_statevector pauli_rot target {q} out of bounds for {} qubits",
                self.num_qubits
            );
            let bit = 1usize << q;
            match axis {
                PauliAxis::X => xmask |= bit,
                PauliAxis::Z => zmask |= bit,
                PauliAxis::Y => {
                    xmask |= bit;
                    zmask |= bit;
                }
            }
        }
        self.apply_pauli_rot_masks(xmask, zmask, angle)
    }

    fn dispatch_gate(&mut self, gate: &Gate, targets: &[usize]) -> Result<()> {
        match gate {
            Gate::Id => Ok(()),
            Gate::H => {
                let m = [
                    [FRAC_1_SQRT_2, FRAC_1_SQRT_2],
                    [FRAC_1_SQRT_2, -FRAC_1_SQRT_2],
                ];
                self.apply_1q_mat(targets[0], &m);
                Ok(())
            }
            Gate::X => {
                kernels::apply_x_real(&mut self.amps, self.num_qubits, targets[0]);
                Ok(())
            }
            Gate::Z => {
                kernels::apply_z_real(&mut self.amps, self.num_qubits, targets[0]);
                Ok(())
            }
            Gate::Ry(theta) => {
                let c = (theta / 2.0).cos();
                let s = (theta / 2.0).sin();
                let m = [[c, -s], [s, c]];
                self.apply_1q_mat(targets[0], &m);
                Ok(())
            }
            Gate::Cx => {
                kernels::apply_cx_real(&mut self.amps, self.num_qubits, targets[0], targets[1]);
                Ok(())
            }
            Gate::Cz => {
                kernels::apply_cz_real(&mut self.amps, self.num_qubits, targets[0], targets[1]);
                Ok(())
            }
            Gate::Swap => {
                kernels::apply_swap_real(&mut self.amps, self.num_qubits, targets[0], targets[1]);
                Ok(())
            }
            Gate::Y | Gate::S | Gate::Sdg | Gate::T | Gate::Tdg | Gate::SX | Gate::SXdg => {
                Err(self.reject_complex(gate.name()))
            }
            Gate::Rx(_) | Gate::Rz(_) | Gate::P(_) => {
                let m = gate.matrix_2x2();
                self.apply_1q_checked(targets[0], &m, gate.name())
            }
            Gate::Rzz(_) => {
                let m = gate.matrix_4x4();
                self.apply_2q_checked(targets[0], targets[1], &m, gate.name())
            }
            Gate::Cu(m) => {
                let rm = mat2_to_real(m).ok_or_else(|| self.reject_complex("cu"))?;
                self.apply_mcu_real(targets, &rm);
                Ok(())
            }
            Gate::Mcu(data) => {
                let rm = mat2_to_real(&data.mat).ok_or_else(|| self.reject_complex("mcu"))?;
                self.apply_mcu_real(targets, &rm);
                Ok(())
            }
            Gate::Fused(m) => self.apply_1q_checked(targets[0], m, "fused"),
            Gate::Fused2q(m) => self.apply_2q_checked(targets[0], targets[1], m, "fused_2q"),
            Gate::MultiFused(data) => {
                let mut real_gates = Vec::with_capacity(data.gates.len());
                for &(q, ref m) in &data.gates {
                    let rm = mat2_to_real(m).ok_or_else(|| self.reject_complex("multi_fused"))?;
                    real_gates.push((q, rm));
                }
                kernels::apply_multi_1q_real(&mut self.amps, self.num_qubits, &real_gates);
                Ok(())
            }
            Gate::Multi2q(data) => {
                let mut real_gates = Vec::with_capacity(data.gates().len());
                for &(q0, q1, ref m) in data.gates() {
                    let rm = mat4_to_real(m).ok_or_else(|| self.reject_complex("multi_2q"))?;
                    real_gates.push((q0, q1, rm));
                }
                kernels::apply_multi_2q_real(&mut self.amps, self.num_qubits, &real_gates);
                Ok(())
            }
            Gate::Unitary(data) => {
                let mut rmat = Vec::with_capacity(data.matrix().len());
                for &z in data.matrix() {
                    rmat.push(c_to_real(z).ok_or_else(|| self.reject_complex("unitary"))?);
                }
                self.apply_dense_unitary_real(targets, &rmat);
                Ok(())
            }
            Gate::BatchPhase(data) => {
                let ctrl = targets[0];
                let mut pairs = Vec::with_capacity(data.phases.len());
                for &(q, phase) in &data.phases {
                    let r = c_to_real(phase).ok_or_else(|| self.reject_complex("batch_phase"))?;
                    pairs.push((q, r));
                }
                for (q, r) in pairs {
                    if (r + 1.0).abs() <= REAL_EPS {
                        kernels::apply_cz_real(&mut self.amps, self.num_qubits, ctrl, q);
                    } else if (r - 1.0).abs() > REAL_EPS {
                        let m = [
                            [1.0, 0.0, 0.0, 0.0],
                            [0.0, 1.0, 0.0, 0.0],
                            [0.0, 0.0, 1.0, 0.0],
                            [0.0, 0.0, 0.0, r],
                        ];
                        kernels::apply_2q_real(&mut self.amps, self.num_qubits, ctrl, q, &m);
                    }
                }
                Ok(())
            }
            Gate::BatchRzz(data) => {
                let mut real_edges = Vec::with_capacity(data.edges.len());
                for &(q0, q1, theta) in &data.edges {
                    let m = Gate::Rzz(theta).matrix_4x4();
                    let rm = mat4_to_real(&m).ok_or_else(|| self.reject_complex("batch_rzz"))?;
                    real_edges.push((q0, q1, rm));
                }
                for (q0, q1, rm) in real_edges {
                    kernels::apply_2q_real(&mut self.amps, self.num_qubits, q0, q1, &rm);
                }
                Ok(())
            }
            Gate::DiagonalBatch(data) => {
                enum RealDiag {
                    Phase1q(usize, f64, f64),
                    Phase2q(usize, usize, f64),
                    Parity2q(usize, usize, f64, f64),
                }
                let mut entries = Vec::with_capacity(data.entries.len());
                for entry in &data.entries {
                    match *entry {
                        DiagEntry::Phase1q { qubit, d0, d1 } => {
                            let r0 = c_to_real(d0)
                                .ok_or_else(|| self.reject_complex("diagonal_batch"))?;
                            let r1 = c_to_real(d1)
                                .ok_or_else(|| self.reject_complex("diagonal_batch"))?;
                            entries.push(RealDiag::Phase1q(qubit, r0, r1));
                        }
                        DiagEntry::Phase2q { q0, q1, phase } => {
                            let rp = c_to_real(phase)
                                .ok_or_else(|| self.reject_complex("diagonal_batch"))?;
                            entries.push(RealDiag::Phase2q(q0, q1, rp));
                        }
                        DiagEntry::Parity2q { q0, q1, same, diff } => {
                            let rs = c_to_real(same)
                                .ok_or_else(|| self.reject_complex("diagonal_batch"))?;
                            let rd = c_to_real(diff)
                                .ok_or_else(|| self.reject_complex("diagonal_batch"))?;
                            entries.push(RealDiag::Parity2q(q0, q1, rs, rd));
                        }
                    }
                }
                for entry in entries {
                    match entry {
                        RealDiag::Phase1q(qubit, r0, r1) => {
                            let m = [[r0, 0.0], [0.0, r1]];
                            self.apply_1q_mat(qubit, &m);
                        }
                        RealDiag::Phase2q(q0, q1, rp) => {
                            if (rp + 1.0).abs() <= REAL_EPS {
                                kernels::apply_cz_real(&mut self.amps, self.num_qubits, q0, q1);
                            } else {
                                let m = [
                                    [1.0, 0.0, 0.0, 0.0],
                                    [0.0, 1.0, 0.0, 0.0],
                                    [0.0, 0.0, 1.0, 0.0],
                                    [0.0, 0.0, 0.0, rp],
                                ];
                                kernels::apply_2q_real(&mut self.amps, self.num_qubits, q0, q1, &m);
                            }
                        }
                        RealDiag::Parity2q(q0, q1, rs, rd) => {
                            let m = [
                                [rs, 0.0, 0.0, 0.0],
                                [0.0, rd, 0.0, 0.0],
                                [0.0, 0.0, rd, 0.0],
                                [0.0, 0.0, 0.0, rs],
                            ];
                            kernels::apply_2q_real(&mut self.amps, self.num_qubits, q0, q1, &m);
                        }
                    }
                }
                Ok(())
            }
            Gate::PauliRot(data) => self.apply_pauli_rot_real(targets, &data.axes, data.theta),
            Gate::MultiPauliRot(data) => {
                for &(xm, zm, theta) in &data.rotations {
                    let num_y = (xm & zm).count_ones() as usize;
                    if !theta.is_finite()
                        || (num_y.is_multiple_of(2) && (theta / 2.0).sin().abs() > REAL_EPS)
                    {
                        return Err(self.reject_complex("multi_pauli_rot"));
                    }
                }
                for &(xm, zm, theta) in &data.rotations {
                    self.apply_pauli_rot_masks(xm, zm, theta)?;
                }
                Ok(())
            }
            Gate::QftBlock { .. } => Err(self.reject_complex("qft_block")),
        }
    }

    fn prob_one_cpu(&self, qubit: usize) -> f64 {
        assert!(
            qubit < self.num_qubits,
            "real_statevector qubit {qubit} out of bounds for {} qubits",
            self.num_qubits
        );
        let step = 1usize << qubit;
        let block = step << 1;

        #[cfg(feature = "parallel")]
        if self.num_qubits >= kernel_parallel_qubits() {
            use crate::backend::{MIN_PAR_ELEMS, chunk_min_len};
            use rayon::prelude::*;
            return if step < MIN_PAR_ELEMS {
                self.amps
                    .par_chunks_exact(block)
                    .with_min_len(chunk_min_len(block))
                    .map(|blk| blk[step..].iter().map(|&a| a * a).sum::<f64>())
                    .sum()
            } else {
                self.amps
                    .par_chunks_exact(MIN_PAR_ELEMS)
                    .enumerate()
                    .filter(|&(ci, _)| ((ci * MIN_PAR_ELEMS) & step) != 0)
                    .map(|(_, chunk)| chunk.iter().map(|&a| a * a).sum::<f64>())
                    .sum()
            };
        }

        self.amps
            .chunks_exact(block)
            .map(|blk| blk[step..].iter().map(|&a| a * a).sum::<f64>())
            .sum()
    }

    fn measure_qubit(&mut self, qubit: usize) -> bool {
        let p1 = self.prob_one_cpu(qubit);
        let outcome = self.rng.random::<f64>() < p1.clamp(0.0, 1.0);
        let norm = if outcome { p1 } else { 1.0 - p1 }
            .clamp(NORM_CLAMP_MIN, 1.0)
            .sqrt();
        let inv = 1.0 / norm;
        let step = 1usize << qubit;
        let block = step << 1;

        #[cfg(feature = "parallel")]
        if self.num_qubits >= kernel_parallel_qubits() {
            use crate::backend::{MIN_PAR_ELEMS, chunk_min_len};
            use rayon::prelude::*;
            if step < MIN_PAR_ELEMS {
                self.amps
                    .par_chunks_exact_mut(block)
                    .with_min_len(chunk_min_len(block))
                    .for_each(|blk| {
                        let (lo, hi) = blk.split_at_mut(step);
                        if outcome {
                            lo.fill(0.0);
                            for a in hi {
                                *a *= inv;
                            }
                        } else {
                            for a in lo {
                                *a *= inv;
                            }
                            hi.fill(0.0);
                        }
                    });
            } else {
                self.amps
                    .par_chunks_exact_mut(MIN_PAR_ELEMS)
                    .enumerate()
                    .for_each(|(ci, chunk)| {
                        if (((ci * MIN_PAR_ELEMS) & step) != 0) == outcome {
                            for a in chunk {
                                *a *= inv;
                            }
                        } else {
                            chunk.fill(0.0);
                        }
                    });
            }
            return outcome;
        }

        for blk in self.amps.chunks_exact_mut(block) {
            let (lo, hi) = blk.split_at_mut(step);
            if outcome {
                lo.fill(0.0);
                for a in hi {
                    *a *= inv;
                }
            } else {
                for a in lo {
                    *a *= inv;
                }
                hi.fill(0.0);
            }
        }
        outcome
    }
}

impl crate::backend::sealed::Sealed for RealStatevectorBackend {
    fn limits(&self) -> ResolvedLimits {
        self.limits
    }

    fn capabilities(&self) -> crate::backend::BackendCapabilities {
        crate::backend::BackendCapabilities {
            initial_state: true,
            pauli_rotation: true,
            native_sampling: true,
            pauli_expectation: true,
            ..crate::backend::BackendCapabilities::DEFAULT
        }
    }

    fn backend_ref(&self) -> crate::backend::BackendRef<'_> {
        crate::backend::BackendRef::RealStatevector(self)
    }

    #[cfg(feature = "gpu")]
    fn begin_deferred_measurements(&mut self, capacity: usize) -> Result<()> {
        self.begin_deferred_measurements_gpu(capacity)
    }

    #[cfg(feature = "gpu")]
    fn sync_deferred_measurements(&mut self) -> Result<()> {
        self.sync_measure_log()
    }

    #[cfg(feature = "gpu")]
    fn end_deferred_measurements(&mut self) -> Result<()> {
        self.end_deferred_measurements_gpu()
    }
}

impl Backend for RealStatevectorBackend {
    fn name(&self) -> &'static str {
        "real_statevector"
    }

    fn resolved(&self) -> crate::metadata::ResolvedBackend {
        crate::metadata::ResolvedBackend::RealStatevector
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn placement(&self) -> Placement {
        if self.is_gpu_resident() {
            Placement::Device
        } else {
            Placement::Host
        }
    }

    fn fusion_profile(&self, num_qubits: usize) -> FusionProfile {
        #[cfg(feature = "gpu")]
        if self.gpu_context.is_some() && crate::gpu::tiles::enabled(num_qubits) {
            return FusionProfile::Device;
        }
        let _ = num_qubits;
        FusionProfile::Host
    }

    fn sample_basis_states(
        &mut self,
        num_shots: usize,
        seed: u64,
    ) -> Result<crate::backend::BasisSamples> {
        let mut samples = crate::backend::BasisSamples::new(num_shots, self.num_qubits);
        if num_shots == 0 {
            return Ok(samples);
        }
        #[cfg(feature = "gpu")]
        if self.gpu_state.is_some() {
            return self.sample_basis_states_gpu(num_shots, seed);
        }
        if self.amps.is_empty() {
            return Ok(samples);
        }
        #[cfg(feature = "parallel")]
        let norm_sq: f64 = if self.num_qubits >= kernel_parallel_qubits() {
            use rayon::prelude::*;
            let chunk_sums: Vec<f64> = self
                .amps
                .par_chunks(4096)
                .map(|chunk| chunk.iter().map(|&a| a * a).sum())
                .collect();
            chunk_sums.into_iter().sum()
        } else {
            self.amps.iter().map(|&a| a * a).sum()
        };
        #[cfg(not(feature = "parallel"))]
        let norm_sq: f64 = self.amps.iter().map(|&a| a * a).sum();
        if norm_sq <= 0.0 || !norm_sq.is_finite() {
            return Ok(samples);
        }

        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut draws: Vec<(f64, usize)> = (0..num_shots)
            .map(|shot| (rng.random::<f64>() * norm_sq, shot))
            .collect();
        draws.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut acc = 0.0f64;
        let mut cursor = 0usize;
        let mut last_nonzero = 0usize;
        for (idx, &a) in self.amps.iter().enumerate() {
            let p = a * a;
            if p > 0.0 {
                last_nonzero = idx;
                acc += p;
                while cursor < draws.len() && draws[cursor].0 < acc {
                    samples.set_index(draws[cursor].1, idx);
                    cursor += 1;
                }
                if cursor == draws.len() {
                    break;
                }
            }
        }
        while cursor < draws.len() {
            samples.set_index(draws[cursor].1, last_nonzero);
            cursor += 1;
        }
        Ok(samples)
    }

    fn init(&mut self, num_qubits: usize, num_classical_bits: usize) -> Result<()> {
        #[cfg(feature = "parallel")]
        crate::backend::init_thread_pool();

        #[cfg(feature = "gpu")]
        if self.try_init_gpu(num_qubits)? {
            self.num_qubits = num_qubits;
            crate::backend::init_classical_bits(&mut self.classical_bits, num_classical_bits);
            return Ok(());
        }

        let mut cap = self.limits.statevector_qubits;
        cap.value = cap.value.saturating_add(1);
        check_state_allocation(self.name(), num_qubits, cap, LimitKnob::StatevectorQubits)?;

        let name = self.name();
        self.num_qubits = 0;
        kernels::init_zero_state(&mut self.amps, num_qubits, name)?;
        self.num_qubits = num_qubits;
        crate::backend::init_classical_bits(&mut self.classical_bits, num_classical_bits);
        Ok(())
    }

    fn init_from_amplitudes(
        &mut self,
        amplitudes: Vec<Complex64>,
        num_classical_bits: usize,
    ) -> Result<()> {
        #[cfg(feature = "parallel")]
        crate::backend::init_thread_pool();

        crate::backend::validate_initial_amplitudes(&amplitudes)?;
        let n = amplitudes.len().trailing_zeros() as usize;

        let mut real = Vec::new();
        reserve_dense_output(
            &mut real,
            amplitudes.len(),
            self.name(),
            "init_from_amplitudes",
        )?;
        for z in amplitudes {
            real.push(c_to_real(z).ok_or_else(|| PrismError::BackendUnsupported {
                backend: self.name().into(),
                operation: "initial state has nonzero imaginary amplitudes".into(),
            })?);
        }

        #[cfg(feature = "gpu")]
        if self.try_init_from_real_gpu(&real)? {
            self.num_qubits = n;
            crate::backend::init_classical_bits(&mut self.classical_bits, num_classical_bits);
            return Ok(());
        }

        let mut cap = self.limits.statevector_qubits;
        cap.value = cap.value.saturating_add(1);
        check_state_allocation(self.name(), n, cap, LimitKnob::StatevectorQubits)?;

        self.num_qubits = n;
        self.amps = real;
        crate::backend::init_classical_bits(&mut self.classical_bits, num_classical_bits);
        Ok(())
    }

    fn apply(&mut self, instruction: &Instruction) -> Result<()> {
        #[cfg(feature = "gpu")]
        if self.gpu_state.is_some() {
            match instruction {
                Instruction::Gate { gate, targets } => self.dispatch_gate_gpu(gate, targets)?,
                Instruction::Measure {
                    qubit,
                    classical_bit,
                } => self.apply_measure_gpu(*qubit, *classical_bit)?,
                Instruction::Reset { qubit } => self.apply_reset_gpu(*qubit)?,
                Instruction::Barrier { .. } => {}
                Instruction::Save { label, .. } => {
                    self.sync_measure_log()?;
                    return Err(crate::backend::save_not_applied("RealStatevector", label));
                }
                Instruction::Conditional {
                    condition,
                    gate,
                    targets,
                } => {
                    self.sync_measure_log()?;
                    if condition.evaluate(&self.classical_bits) {
                        self.dispatch_gate_gpu(gate, targets)?;
                    }
                }
                Instruction::Region(region) => {
                    self.sync_measure_log()?;
                    let saved = self.measure_defer.take();
                    let res = self.apply_region(region);
                    self.measure_defer = saved;
                    res?;
                }
            }
            return Ok(());
        }
        match instruction {
            Instruction::Gate { gate, targets } => self.dispatch_gate(gate, targets)?,
            Instruction::Measure {
                qubit,
                classical_bit,
            } => {
                let outcome = self.measure_qubit(*qubit);
                self.classical_bits[*classical_bit] = outcome;
            }
            Instruction::Reset { qubit } => {
                if self.measure_qubit(*qubit) {
                    kernels::apply_x_real(&mut self.amps, self.num_qubits, *qubit);
                }
            }
            Instruction::Barrier { .. } => {}
            Instruction::Save { label, .. } => {
                return Err(crate::backend::save_not_applied("RealStatevector", label));
            }
            Instruction::Conditional {
                condition,
                gate,
                targets,
            } => {
                if condition.evaluate(&self.classical_bits) {
                    self.dispatch_gate(gate, targets)?;
                }
            }
            Instruction::Region(region) => self.apply_region(region)?,
        }
        Ok(())
    }

    fn apply_instructions(&mut self, instructions: &[Instruction]) -> Result<()> {
        #[cfg(feature = "gpu")]
        if self.gpu_state.is_some() {
            return self.apply_instructions_gpu(instructions);
        }
        #[cfg(feature = "parallel")]
        {
            let narrow = crate::backend::hybrid::route_wants_narrow_pool(
                crate::metadata::ResolvedBackend::RealStatevector,
                self.num_qubits,
            );
            crate::backend::hybrid::on_narrow_pool(narrow, || self.apply_stream_cpu(instructions))
        }
        #[cfg(not(feature = "parallel"))]
        {
            self.apply_stream_cpu(instructions)
        }
    }

    fn reset(&mut self, qubit: usize) -> Result<()> {
        #[cfg(feature = "gpu")]
        if self.gpu_state.is_some() {
            return self.apply_reset_gpu(qubit);
        }
        if self.measure_qubit(qubit) {
            kernels::apply_x_real(&mut self.amps, self.num_qubits, qubit);
        }
        Ok(())
    }

    fn apply_1q_matrix(&mut self, qubit: usize, matrix: &[[Complex64; 2]; 2]) -> Result<()> {
        #[cfg(feature = "gpu")]
        if self.gpu_state.is_some() {
            return self.apply_1q_matrix_gpu(qubit, matrix, "apply_1q_matrix");
        }
        self.apply_1q_checked(qubit, matrix, "apply_1q_matrix")
    }

    fn reduced_density_matrix_1q(&self, qubit: usize) -> Result<[[Complex64; 2]; 2]> {
        #[cfg(feature = "gpu")]
        if self.gpu_state.is_some() {
            return self.reduced_density_matrix_1q_gpu(qubit);
        }
        assert!(
            qubit < self.num_qubits,
            "real_statevector reduced_density_matrix_1q target {qubit} out of bounds for {} qubits",
            self.num_qubits
        );
        let step = 1usize << qubit;
        let block = step << 1;
        let mut p0 = 0.0f64;
        let mut p1 = 0.0f64;
        let mut r = 0.0f64;
        for blk in self.amps.chunks_exact(block) {
            let (lo, hi) = blk.split_at(step);
            for (&a, &b) in lo.iter().zip(hi.iter()) {
                p0 += a * a;
                p1 += b * b;
                r += b * a;
            }
        }
        Ok([
            [Complex64::new(p0, 0.0), Complex64::new(r, 0.0)],
            [Complex64::new(r, 0.0), Complex64::new(p1, 0.0)],
        ])
    }

    fn qubit_probability(&self, qubit: usize) -> Result<f64> {
        #[cfg(feature = "gpu")]
        if self.gpu_state.is_some() {
            return self.qubit_probability_gpu(qubit);
        }
        Ok(self.prob_one_cpu(qubit).clamp(0.0, 1.0))
    }

    fn overlap_sq(&self, other: &dyn Backend) -> Result<f64> {
        if !self.is_gpu_resident() {
            if let crate::backend::BackendRef::RealStatevector(rhs) = other.backend_ref()
                && !rhs.is_gpu_resident()
                && rhs.num_qubits == self.num_qubits
                && rhs.amps.len() == self.amps.len()
            {
                #[cfg(feature = "parallel")]
                let (inner, nl, nr) = if self.num_qubits >= kernel_parallel_qubits() {
                    use rayon::prelude::*;
                    self.amps
                        .par_chunks(4096)
                        .zip(rhs.amps.par_chunks(4096))
                        .map(|(lc, rc)| {
                            let (mut i, mut l, mut r) = (0.0f64, 0.0f64, 0.0f64);
                            for (&a, &b) in lc.iter().zip(rc.iter()) {
                                i += a * b;
                                l += a * a;
                                r += b * b;
                            }
                            (i, l, r)
                        })
                        .reduce(
                            || (0.0, 0.0, 0.0),
                            |(ia, la, ra), (ib, lb, rb)| (ia + ib, la + lb, ra + rb),
                        )
                } else {
                    let (mut i, mut l, mut r) = (0.0f64, 0.0f64, 0.0f64);
                    for (&a, &b) in self.amps.iter().zip(rhs.amps.iter()) {
                        i += a * b;
                        l += a * a;
                        r += b * b;
                    }
                    (i, l, r)
                };
                #[cfg(not(feature = "parallel"))]
                let (inner, nl, nr) = {
                    let (mut i, mut l, mut r) = (0.0f64, 0.0f64, 0.0f64);
                    for (&a, &b) in self.amps.iter().zip(rhs.amps.iter()) {
                        i += a * b;
                        l += a * a;
                        r += b * b;
                    }
                    (i, l, r)
                };
                return Ok(overlap::normalized(inner * inner, nl, nr));
            }
            if let crate::backend::BackendRef::Statevector(rhs) = other.backend_ref()
                && !rhs.is_gpu_resident()
                && rhs.num_qubits() == self.num_qubits
                && rhs.state_vector().len() == self.amps.len()
            {
                let rhs_amps = rhs.state_vector();
                #[cfg(feature = "parallel")]
                let (re, im, nl, nr) = if self.num_qubits >= kernel_parallel_qubits() {
                    use rayon::prelude::*;
                    self.amps
                        .par_chunks(4096)
                        .zip(rhs_amps.par_chunks(4096))
                        .map(|(lc, rc)| {
                            let (mut r_re, mut r_im, mut l, mut r) =
                                (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                            for (&a, &z) in lc.iter().zip(rc.iter()) {
                                r_re += a * z.re;
                                r_im += a * z.im;
                                l += a * a;
                                r += z.norm_sqr();
                            }
                            (r_re, r_im, l, r)
                        })
                        .reduce(
                            || (0.0, 0.0, 0.0, 0.0),
                            |(rea, ima, la, ra), (reb, imb, lb, rb)| {
                                (rea + reb, ima + imb, la + lb, ra + rb)
                            },
                        )
                } else {
                    let (mut r_re, mut r_im, mut l, mut r) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                    for (&a, &z) in self.amps.iter().zip(rhs_amps.iter()) {
                        r_re += a * z.re;
                        r_im += a * z.im;
                        l += a * a;
                        r += z.norm_sqr();
                    }
                    (r_re, r_im, l, r)
                };
                #[cfg(not(feature = "parallel"))]
                let (re, im, nl, nr) = {
                    let (mut r_re, mut r_im, mut l, mut r) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
                    for (&a, &z) in self.amps.iter().zip(rhs_amps.iter()) {
                        r_re += a * z.re;
                        r_im += a * z.im;
                        l += a * a;
                        r += z.norm_sqr();
                    }
                    (r_re, r_im, l, r)
                };
                return Ok(overlap::normalized(re * re + im * im, nl, nr));
            }
        }
        overlap::export_overlap_sq(
            self.name(),
            self.num_qubits(),
            || self.export_statevector(),
            other,
            &self.limits,
        )
    }

    fn classical_results(&self) -> &[bool] {
        &self.classical_bits
    }

    fn set_classical_bit(&mut self, bit: usize, value: bool) -> Result<()> {
        #[cfg(feature = "gpu")]
        if self.gpu_state.is_some() {
            self.sync_measure_log()?;
        }
        self.classical_bits[bit] = value;
        Ok(())
    }

    fn probabilities(&self) -> Result<Vec<f64>> {
        let dim = statevector_probability_len(self.name(), self.num_qubits, &self.limits)?;
        #[cfg(feature = "gpu")]
        if self.gpu_state.is_some() {
            return self.probabilities_gpu();
        }
        if self.amps.is_empty() {
            return Ok(Vec::new());
        }
        assert_eq!(
            self.amps.len(),
            dim,
            "real statevector amplitude length must match 2^num_qubits"
        );
        let mut probs = Vec::new();
        reserve_dense_output(&mut probs, dim, self.name(), "probabilities")?;
        let dst = &mut probs.spare_capacity_mut()[..dim];

        #[cfg(feature = "parallel")]
        if self.num_qubits >= kernel_parallel_qubits() {
            use rayon::prelude::*;
            dst.par_chunks_mut(4096)
                .zip(self.amps.par_chunks(4096))
                .for_each(|(out_chunk, amp_chunk)| {
                    for (slot, &a) in out_chunk.iter_mut().zip(amp_chunk.iter()) {
                        slot.write(a * a);
                    }
                });
        } else {
            for (slot, &a) in dst.iter_mut().zip(self.amps.iter()) {
                slot.write(a * a);
            }
        }
        #[cfg(not(feature = "parallel"))]
        for (slot, &a) in dst.iter_mut().zip(self.amps.iter()) {
            slot.write(a * a);
        }

        // SAFETY: `self.amps.len() == dim` is asserted above, so every slot in `0..dim`
        // was initialized via `MaybeUninit::write` and `reserve_dense_output` allocated
        // capacity for at least `dim` elements; avoiding `resize(dim, 0.0)` removes a
        // serial zeroing and page fault pass before parallel writes (helping reach -53.8%
        // on `auto/real_below_cap/run/hea_real/24`).
        unsafe {
            probs.set_len(dim);
        }
        Ok(probs)
    }

    fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    fn pauli_expectations(&self, observables: &[Vec<PauliTerm>]) -> Result<Vec<f64>> {
        if observables.is_empty() {
            return Ok(Vec::new());
        }
        #[cfg(feature = "gpu")]
        if self.gpu_state.is_some() {
            return self.pauli_expectations_gpu(observables);
        }
        let parsed: Vec<(usize, usize, u32)> = observables
            .iter()
            .map(|obs| pauli_masks(obs, self.num_qubits))
            .collect::<Result<Vec<_>>>()?;

        const CHUNK: usize = 4096;
        let mut diag_indices = Vec::new();
        let mut diag_zmasks = Vec::new();
        let mut low_off_indices = Vec::new();
        let mut low_off_masks = Vec::new();
        let mut high_off_indices = Vec::new();
        let mut high_off_masks = Vec::new();
        for (idx, &(xmask, zmask, num_y)) in parsed.iter().enumerate() {
            // Odd number of Y factors yields a purely imaginary skew Hermitian
            // contribution on a real statevector, so <psi|P|psi> = 0 identically.
            if num_y % 2 == 1 {
                continue;
            }
            let phase = if (num_y / 2).is_multiple_of(2) {
                1.0
            } else {
                -1.0
            };
            if xmask == 0 {
                diag_indices.push((idx, phase));
                diag_zmasks.push(zmask);
            } else if xmask < CHUNK {
                low_off_indices.push((idx, phase));
                low_off_masks.push((xmask, zmask));
            } else {
                high_off_indices.push((idx, phase));
                high_off_masks.push((xmask, zmask));
            }
        }

        if diag_zmasks.is_empty() && low_off_masks.is_empty() && high_off_masks.is_empty() {
            return Ok(vec![0.0; parsed.len()]);
        }

        let amps = &self.amps;
        let n_diag = diag_zmasks.len();
        let n_low = low_off_masks.len();
        let n_high = high_off_masks.len();
        let eval_chunk = |base: usize,
                          slice: &[f64],
                          norm: &mut f64,
                          diag_acc: &mut [f64],
                          low_acc: &mut [f64],
                          high_acc: &mut [f64],
                          active_high: &mut Vec<(usize, usize, usize)>| {
            active_high.clear();
            for (slot, &(xmask, zmask)) in high_off_masks.iter().enumerate() {
                if base < (base ^ xmask) {
                    active_high.push((slot, xmask, zmask));
                }
            }
            if n_low == 0 && active_high.is_empty() {
                for (offset, &a) in slice.iter().enumerate() {
                    let p = a * a;
                    *norm += p;
                    let idx = base + offset;
                    for (acc, &zm) in diag_acc.iter_mut().zip(diag_zmasks.iter()) {
                        *acc += if (idx & zm).count_ones() & 1 == 1 {
                            -p
                        } else {
                            p
                        };
                    }
                }
            } else {
                for (offset, &a) in slice.iter().enumerate() {
                    let p = a * a;
                    *norm += p;
                    let idx = base + offset;
                    for (acc, &zm) in diag_acc.iter_mut().zip(diag_zmasks.iter()) {
                        *acc += if (idx & zm).count_ones() & 1 == 1 {
                            -p
                        } else {
                            p
                        };
                    }
                    for (acc, &(xmask, zmask)) in low_acc.iter_mut().zip(low_off_masks.iter()) {
                        let prod = slice[offset ^ xmask] * a;
                        *acc += if (idx & zmask).count_ones() & 1 == 1 {
                            -prod
                        } else {
                            prod
                        };
                    }
                    for &(slot, xmask, zmask) in active_high.iter() {
                        let prod = amps[idx ^ xmask] * a;
                        high_acc[slot] += if (idx & zmask).count_ones() & 1 == 1 {
                            -prod
                        } else {
                            prod
                        };
                    }
                }
            }
        };

        #[cfg(feature = "parallel")]
        let (norm_sq, diag_sums, low_sums, high_sums) =
            if self.num_qubits >= kernel_parallel_qubits() {
                use rayon::prelude::*;
                let (norm, diag, low, high, _) = amps
                    .par_chunks(CHUNK)
                    .enumerate()
                    .fold(
                        || {
                            (
                                0.0f64,
                                vec![0.0f64; n_diag],
                                vec![0.0f64; n_low],
                                vec![0.0f64; n_high],
                                Vec::with_capacity(n_high),
                            )
                        },
                        |(mut norm, mut diag_acc, mut low_acc, mut high_acc, mut active_high),
                         (ci, slice)| {
                            eval_chunk(
                                ci * CHUNK,
                                slice,
                                &mut norm,
                                &mut diag_acc,
                                &mut low_acc,
                                &mut high_acc,
                                &mut active_high,
                            );
                            (norm, diag_acc, low_acc, high_acc, active_high)
                        },
                    )
                    .reduce(
                        || {
                            (
                                0.0f64,
                                vec![0.0f64; n_diag],
                                vec![0.0f64; n_low],
                                vec![0.0f64; n_high],
                                Vec::new(),
                            )
                        },
                        |(na, mut da, mut la, mut ha, _), (nb, db, lb, hb, _)| {
                            for (a, b) in da.iter_mut().zip(db) {
                                *a += b;
                            }
                            for (a, b) in la.iter_mut().zip(lb) {
                                *a += b;
                            }
                            for (a, b) in ha.iter_mut().zip(hb) {
                                *a += b;
                            }
                            (na + nb, da, la, ha, Vec::new())
                        },
                    );
                (norm, diag, low, high)
            } else {
                let mut norm = 0.0f64;
                let mut diag_acc = vec![0.0f64; n_diag];
                let mut low_acc = vec![0.0f64; n_low];
                let mut high_acc = vec![0.0f64; n_high];
                let mut active_high = Vec::with_capacity(n_high);
                for (ci, slice) in amps.chunks(CHUNK).enumerate() {
                    eval_chunk(
                        ci * CHUNK,
                        slice,
                        &mut norm,
                        &mut diag_acc,
                        &mut low_acc,
                        &mut high_acc,
                        &mut active_high,
                    );
                }
                (norm, diag_acc, low_acc, high_acc)
            };
        #[cfg(not(feature = "parallel"))]
        let (norm_sq, diag_sums, low_sums, high_sums) = {
            let mut norm = 0.0f64;
            let mut diag_acc = vec![0.0f64; n_diag];
            let mut low_acc = vec![0.0f64; n_low];
            let mut high_acc = vec![0.0f64; n_high];
            let mut active_high = Vec::with_capacity(n_high);
            for (ci, slice) in amps.chunks(CHUNK).enumerate() {
                eval_chunk(
                    ci * CHUNK,
                    slice,
                    &mut norm,
                    &mut diag_acc,
                    &mut low_acc,
                    &mut high_acc,
                    &mut active_high,
                );
            }
            (norm, diag_acc, low_acc, high_acc)
        };

        if norm_sq == 0.0 {
            return Ok(vec![0.0; parsed.len()]);
        }
        let inv_norm = 1.0 / norm_sq;
        let mut out = vec![0.0f64; parsed.len()];
        for (&(idx, phase), sum) in diag_indices.iter().zip(diag_sums) {
            out[idx] = phase * sum * inv_norm;
        }
        for (&(idx, phase), sum) in low_off_indices.iter().zip(low_sums) {
            out[idx] = phase * sum * inv_norm;
        }
        for (&(idx, phase), sum) in high_off_indices.iter().zip(high_sums) {
            out[idx] = 2.0 * phase * sum * inv_norm;
        }
        Ok(out)
    }

    fn export_statevector(&self) -> Result<Vec<Complex64>> {
        #[cfg(feature = "gpu")]
        if self.gpu_state.is_some() {
            return self.export_statevector_gpu();
        }
        let dim = dense_statevector_len(
            self.name(),
            "statevector export",
            self.num_qubits,
            &self.limits,
        )?;
        if self.amps.is_empty() {
            return Ok(Vec::new());
        }
        assert_eq!(
            self.amps.len(),
            dim,
            "real statevector amplitude length must match 2^num_qubits"
        );
        self.widen_amps_to_complex("statevector export")
    }
}
