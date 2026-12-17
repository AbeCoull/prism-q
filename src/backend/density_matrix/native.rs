//! Native projection, measurement, reset, normalization, and session helpers
//! for [`DensityMatrixBackend`].

use num_complex::Complex64;
use rand::RngExt;
use rand_chacha::ChaCha8Rng;

use super::DensityMatrixBackend;
use crate::backend::simd;
use crate::backend::validate::PROJECT_ZERO_EPS;
use crate::error::{PrismError, Result};

impl DensityMatrixBackend {
    /// Project `qubit` onto computational basis `outcome` (`false` for `|0>`, `true`
    /// for `|1>`), returning `Tr(P rho)` before projection.
    ///
    /// When `normalize` is `true`, updates `rho -> P rho P / p`.
    /// When `normalize` is `false`, updates `rho -> P rho P` without dividing by `p`.
    ///
    /// # Errors
    /// Returns `InvalidQubit` if `qubit >= self.num_qubits`.
    /// Returns `InvalidParameter` if `p <= 1e-15`, leaving `rho` unchanged.
    pub fn project_qubit(&mut self, qubit: usize, outcome: bool, normalize: bool) -> Result<f64> {
        if qubit >= self.num_qubits {
            return Err(PrismError::InvalidQubit {
                index: qubit,
                register_size: self.num_qubits,
            });
        }
        let p1 = self.prob_one(qubit)?;
        let p = if outcome { p1 } else { (1.0 - p1).max(0.0) };
        if !p.is_finite() || p <= PROJECT_ZERO_EPS {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "impossible postselection: qubit {qubit} has probability {p:.3e} for outcome {}",
                    usize::from(outcome)
                ),
            });
        }
        let scale_denom = if normalize { p } else { 1.0 };
        self.project(qubit, outcome, scale_denom)?;
        Ok(p)
    }

    /// Measure `qubit` in the computational basis, collapsing `rho -> P_m rho P_m / p_m`
    /// and returning the sampled outcome.
    ///
    /// # Errors
    /// Returns `InvalidQubit` if `qubit >= self.num_qubits`.
    pub fn measure_qubit(&mut self, qubit: usize) -> Result<bool> {
        if qubit >= self.num_qubits {
            return Err(PrismError::InvalidQubit {
                index: qubit,
                register_size: self.num_qubits,
            });
        }
        let p1 = self.prob_one(qubit)?;
        let u: f64 = self.rng.random();
        let outcome = u < p1;
        let p = if outcome { p1 } else { (1.0 - p1).max(0.0) };
        self.project(qubit, outcome, p)?;
        Ok(outcome)
    }

    /// Apply the exact reset channel `rho -> |0><0| (x) Tr_q(rho)` to `qubit`.
    ///
    /// # Errors
    /// Returns `InvalidQubit` if `qubit >= self.num_qubits`.
    pub fn reset_qubit(&mut self, qubit: usize) -> Result<()> {
        if qubit >= self.num_qubits {
            return Err(PrismError::InvalidQubit {
                index: qubit,
                register_size: self.num_qubits,
            });
        }
        self.apply_reset(qubit)
    }

    /// Renormalize `rho` in place to unit trace, returning `Tr(rho)` before scaling.
    ///
    /// # Errors
    /// Returns `InvalidParameter` if the trace is zero or non-finite, leaving `rho` unchanged.
    pub fn normalize_state(&mut self) -> Result<f64> {
        #[cfg(feature = "gpu")]
        {
            let n = self.num_qubits;
            if let Some((ctx, gpu)) = self.device() {
                let diag = crate::gpu::kernels::density::diagonal(&ctx, gpu, n)?;
                let trace: f64 = diag.iter().sum();
                if !trace.is_finite() || trace <= PROJECT_ZERO_EPS {
                    return Err(PrismError::InvalidParameter {
                        message: format!(
                            "cannot normalize GPU density matrix with trace {trace:.3e}"
                        ),
                    });
                }
                let len = gpu.buffer().len() as u64;
                crate::gpu::kernels::common::launch_scale_f64_buffer(
                    &ctx,
                    gpu.buffer_mut().raw_mut(),
                    len,
                    1.0 / trace,
                )?;
                return Ok(trace);
            }
        }
        let d = self.dim();
        let mut trace = 0.0;
        for r in 0..d {
            trace += self.sv.state[r * d + r].re;
        }
        if !trace.is_finite() || trace <= PROJECT_ZERO_EPS {
            return Err(PrismError::InvalidParameter {
                message: format!("cannot normalize density matrix with trace {trace:.3e}"),
            });
        }
        let scale = Complex64::new(1.0 / trace, 0.0);
        #[cfg(feature = "parallel")]
        if 2 * self.num_qubits >= crate::platform::PARALLEL_THRESHOLD_QUBITS {
            use crate::backend::MIN_PAR_ELEMS;
            use rayon::prelude::*;
            self.sv
                .state
                .par_chunks_mut(MIN_PAR_ELEMS)
                .for_each(|chunk| simd::scale_complex_slice(chunk, scale));
            return Ok(trace);
        }
        simd::scale_complex_slice(&mut self.sv.state, scale);
        Ok(trace)
    }

    /// Overwrite the host density matrix buffer in place, reusing its allocation.
    pub(crate) fn load_host_rho_in_place(
        &mut self,
        src: &[Complex64],
        num_qubits: usize,
        num_classical_bits: usize,
    ) -> Result<()> {
        self.check_capacity(num_qubits)?;
        self.num_qubits = num_qubits;
        crate::backend::init_classical_bits(&mut self.classical_bits, num_classical_bits);
        self.sv.load_host_state_in_place(src, 2 * num_qubits, 0)
    }

    /// Initialize `rho = |psi><psi|` directly from a pure statevector without
    /// allocating an intermediate matrix.
    pub(crate) fn init_from_pure_state(
        &mut self,
        psi: &[Complex64],
        num_qubits: usize,
        num_classical_bits: usize,
    ) -> Result<()> {
        self.check_capacity(num_qubits)?;
        let d = 1usize << num_qubits;
        debug_assert_eq!(psi.len(), d);
        self.num_qubits = num_qubits;
        crate::backend::init_classical_bits(&mut self.classical_bits, num_classical_bits);
        let dst = self.sv.ensure_host_state_mut(2 * num_qubits, 0)?;

        #[cfg(feature = "parallel")]
        if 2 * num_qubits >= crate::platform::PARALLEL_THRESHOLD_QUBITS {
            use rayon::prelude::*;
            dst.par_chunks_mut(d).enumerate().for_each(|(r, row)| {
                let pr = psi[r];
                for (slot, &pc) in row.iter_mut().zip(psi.iter()) {
                    *slot = pr * pc.conj();
                }
            });
            return Ok(());
        }

        for (r, row) in dst.chunks_exact_mut(d).enumerate() {
            let pr = psi[r];
            for (slot, &pc) in row.iter_mut().zip(psi.iter()) {
                *slot = pr * pc.conj();
            }
        }
        Ok(())
    }

    /// Approximate host memory footprint in bytes.
    pub fn memory_usage_bytes(&self) -> usize {
        self.sv.memory_usage_bytes() + self.classical_bits.capacity() * std::mem::size_of::<bool>()
    }

    pub(crate) fn rng(&self) -> &ChaCha8Rng {
        &self.rng
    }

    pub(crate) fn rng_mut(&mut self) -> &mut ChaCha8Rng {
        &mut self.rng
    }

    pub(crate) fn set_rng(&mut self, rng: ChaCha8Rng) {
        self.rng = rng;
    }

    pub(crate) fn raw_rho_slice(&self) -> &[Complex64] {
        &self.sv.state
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn is_gpu_resident(&self) -> bool {
        self.sv.is_gpu_resident()
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn duplicate_gpu_buffer(
        &mut self,
        label: &str,
    ) -> Result<(
        std::sync::Arc<crate::gpu::GpuContext>,
        crate::gpu::GpuBuffer<f64>,
    )> {
        let (ctx, buf, _) = self.sv.duplicate_gpu_buffer(label)?;
        Ok((ctx, buf))
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn restore_gpu_buffer(&mut self, src: &crate::gpu::GpuBuffer<f64>) -> Result<()> {
        self.sv.restore_gpu_buffer(src, 1.0)
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn init_from_gpu_buffer(
        &mut self,
        ctx: std::sync::Arc<crate::gpu::GpuContext>,
        src: &crate::gpu::GpuBuffer<f64>,
        num_qubits: usize,
    ) -> Result<()> {
        self.num_qubits = num_qubits;
        self.classical_bits.clear();
        self.gpu_context = Some(ctx.clone());
        self.sv.init_from_gpu_buffer(ctx, src, 2 * num_qubits, 1.0)
    }

    /// Apply a controlled `2^k x 2^k` unitary on `targets` gated on `controls`
    /// matching `control_values` without allocating a `2^(c+k)` matrix.
    pub(crate) fn apply_controlled_matrix(
        &mut self,
        controls: &[usize],
        control_values: &[bool],
        targets: &[usize],
        mat: &[Complex64],
    ) -> Result<()> {
        #[cfg(feature = "gpu")]
        if self.sv.is_gpu_resident() {
            return Err(PrismError::BackendUnsupported {
                backend: "density_matrix_gpu".into(),
                operation: "direct controlled unitary".into(),
            });
        }
        let n = self.num_qubits;
        let ket_ctrls: Vec<usize> = controls.iter().map(|&q| q + n).collect();
        let ket_tgts: Vec<usize> = targets.iter().map(|&q| q + n).collect();
        self.sv
            .apply_controlled_matrix(&ket_ctrls, control_values, &ket_tgts, mat);
        let conj_mat: Vec<Complex64> = mat.iter().map(Complex64::conj).collect();
        self.sv
            .apply_controlled_matrix(controls, control_values, targets, &conj_mat);
        Ok(())
    }
}
