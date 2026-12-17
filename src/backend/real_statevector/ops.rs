//! Execution, measurement, expectation, and promotion helpers for [`RealStatevectorBackend`].

use std::borrow::Cow;
use std::f64::consts::FRAC_1_SQRT_2;

use num_complex::Complex64;
use rand::RngExt;

#[cfg(feature = "parallel")]
use crate::backend::kernel_parallel_qubits;
use crate::backend::statevector::StatevectorBackend;
use crate::backend::{Backend, NORM_CLAMP_MIN, check_state_allocation, reserve_dense_output};
use crate::circuit::Circuit;
use crate::circuit::fusion::fuse_circuit_for_profile;
use crate::error::{PrismError, Result};
use crate::gates::{DiagEntry, Gate};
#[cfg(feature = "gpu")]
use crate::gpu::real_state::GpuRealState;
use crate::limits::LimitKnob;
use crate::pauli::PauliAxis;

pub(crate) use crate::gates::{REAL_EPS, c_to_real, mat2_to_real, mat4_to_real};

use super::*;

impl RealStatevectorBackend {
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
        self.classical_bits = vec![false; num_classical_bits];
        #[cfg(feature = "gpu")]
        if self.try_init_from_real_gpu(&state)? {
            return Ok(());
        }
        self.amps = state;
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

    pub(super) fn widen_amps_to_complex(&self, op: &str) -> Result<Vec<Complex64>> {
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

    pub(super) fn reject_complex(&self, gate_name: &str) -> PrismError {
        PrismError::BackendUnsupported {
            backend: self.name().into(),
            operation: format!(
                "gate `{gate_name}` has complex matrix entries (real statevector supports real gates only)"
            ),
        }
    }

    #[inline]
    pub(super) fn apply_1q_mat(&mut self, target: usize, rm: &[[f64; 2]; 2]) {
        kernels::apply_1q_real(&mut self.amps, self.num_qubits, target, rm);
    }

    pub(super) fn apply_1q_checked(
        &mut self,
        target: usize,
        m: &[[Complex64; 2]; 2],
        name: &str,
    ) -> Result<()> {
        let rm = mat2_to_real(m).ok_or_else(|| self.reject_complex(name))?;
        self.apply_1q_mat(target, &rm);
        Ok(())
    }

    pub(super) fn apply_2q_checked(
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

    pub(super) fn apply_mcu_real(&mut self, targets: &[usize], m: &[[f64; 2]; 2]) {
        let (&target, controls) = targets.split_last().expect("mcu has target");
        assert!(
            target < self.num_qubits,
            "real_statevector mcu target {target} out of bounds for {} qubits",
            self.num_qubits
        );
        kernels::apply_mcu_real_fast(&mut self.amps, self.num_qubits, controls, target, m);
    }

    pub(super) fn apply_dense_unitary_real(&mut self, targets: &[usize], mat: &[f64]) {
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

    pub(super) fn apply_pauli_rot_masks(
        &mut self,
        xmask: usize,
        zmask: usize,
        angle: f64,
    ) -> Result<()> {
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

    pub(super) fn apply_pauli_rot_real(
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

    pub(super) fn dispatch_gate(&mut self, gate: &Gate, targets: &[usize]) -> Result<()> {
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

    pub(super) fn prob_one_cpu(&self, qubit: usize) -> f64 {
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

    pub(super) fn measure_qubit(&mut self, qubit: usize) -> bool {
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
