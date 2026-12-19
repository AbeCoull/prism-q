//! Real Pauli-transfer matrix (PTM) exact dense density-matrix engine.
//!
//! # Memory layout
//!
//! Stores an arbitrary `n`-qubit Hermitian density matrix `rho` as `4^n` real
//! `f64` coordinates `c_P = Tr(P rho) / sqrt(2^n)` in the orthonormal Pauli
//! basis `P in {I, X, Y, Z}^n`, using `8 * 4^n` bytes (half the memory of a
//! complex density matrix). Qubit `q` occupies bits `(2*q, 2*q + 1)` as
//! `0 = I, 1 = X, 2 = Y, 3 = Z`.
//!
//! # Gate support
//!
//! Exact evolution for 1q/2q unitaries, resets, 1q/2q Kraus channels, and
//! arbitrary memoryless `NoiseModel`s (including non-unital amplitude damping
//! and thermal relaxation). Both CPU and GPU paths pack 1q/2q gates and 1q/2q
//! noise channels together into 6-qubit tiles (32 KiB L1d / SMEM).
//!
//! # When to prefer this backend
//!
//! - Exact noisy density-matrix simulation at 10-15 qubits on CPU or GPU.
//! - Pauli observable readout (`O(1)` per observable) and purity (`sum c_P^2`).
//! - Circuits with 2q depolarizing or Pauli noise (diagonal in the PTM basis).
//!
//! # When NOT to use this backend
//!
//! - Pure-state circuits (a statevector covers twice the qubits in the same memory).
//! - Undecomposed 3q+ gates (`Mcu`, `QftBlock`, wide `PauliRot`) before 1q/2q expansion.

#[cfg(feature = "gpu")]
use std::sync::Arc;

#[cfg(test)]
use num_complex::Complex64;

#[cfg(test)]
use crate::circuit::Circuit;
#[cfg(test)]
use crate::circuit::noise::NoiseModel;
use crate::error::{PrismError, Result};
#[cfg(feature = "gpu")]
use crate::gpu::{GpuContext, kernels::ptm as pk, memory::GpuBuffer};
use crate::pauli::PauliTerm;

pub(crate) mod cpu;
pub(crate) mod ops;
pub(crate) mod tile;

#[cfg(test)]
mod tests;

use ops::{PtmOp, observable_to_ptm_index};
#[cfg(test)]
use ops::{lower_circuit_to_ptm, ptm_1q_from_kraus, ptm_2q_depolarizing_alpha, ptm_2q_from_kraus};
use tile::{PTM_CPU_MAX_COEFS, PTM_CPU_MAX_OPS, PTM_CPU_TILE_Q, plan_ptm_tiles};
#[cfg(feature = "gpu")]
use tile::{PTM_GPU_MAX_COEFS, PTM_GPU_MAX_OPS, PTM_GPU_TILE_Q};

/// Exact real-valued Pauli-transfer matrix density-matrix engine.
pub(crate) struct PtmDensityMatrixBackend {
    num_qubits: usize,
    state: Vec<f64>,
    #[cfg(feature = "gpu")]
    gpu_context: Option<Arc<GpuContext>>,
    #[cfg(feature = "gpu")]
    gpu_state: Option<GpuBuffer<f64>>,
}

#[cfg(test)]
impl Default for PtmDensityMatrixBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl PtmDensityMatrixBackend {
    /// Construct a host-resident PTM density-matrix engine.
    pub(crate) fn new() -> Self {
        Self {
            num_qubits: 0,
            state: Vec::new(),
            #[cfg(feature = "gpu")]
            gpu_context: None,
            #[cfg(feature = "gpu")]
            gpu_state: None,
        }
    }

    /// Bind this engine to the CUDA device in `context`.
    #[cfg(feature = "gpu")]
    pub(crate) fn with_gpu(mut self, context: Arc<GpuContext>) -> Self {
        self.gpu_context = Some(context);
        self
    }

    #[cfg(feature = "gpu")]
    pub(crate) fn is_gpu(&self) -> bool {
        self.gpu_state.is_some()
    }

    fn require_initialized(&self) -> Result<()> {
        if self.num_qubits == 0 {
            return Err(PrismError::InvalidParameter {
                message: "PTM density matrix has not been initialized".into(),
            });
        }
        let expected = 1usize << (2 * self.num_qubits);
        #[cfg(feature = "gpu")]
        if self.gpu_context.is_some() {
            let ready = self
                .gpu_state
                .as_ref()
                .is_some_and(|buf| buf.len() == expected);
            if !ready {
                return Err(PrismError::InvalidParameter {
                    message: "GPU PTM density matrix buffer is not initialized".into(),
                });
            }
            return Ok(());
        }
        if self.state.len() != expected {
            return Err(PrismError::InvalidParameter {
                message: "host PTM density matrix buffer is not initialized".into(),
            });
        }
        Ok(())
    }

    /// Initialize the `n`-qubit mixture to `|0...0><0...0|`.
    pub(crate) fn init(&mut self, num_qubits: usize) -> Result<()> {
        if num_qubits == 0 || num_qubits > 24 {
            return Err(PrismError::InvalidParameter {
                message: format!("PTM density matrix requires 1..=24 qubits, got {num_qubits}"),
            });
        }
        let len = 1usize << (2 * num_qubits);
        #[cfg(feature = "gpu")]
        if let Some(ctx) = self.gpu_context.clone() {
            let bytes = len.checked_mul(std::mem::size_of::<f64>());
            ctx.require_device_bytes(
                "ptm_density_matrix-gpu",
                format!("the 4^n real PTM buffer of a {num_qubits}-qubit mixture"),
                bytes,
            )?;
            self.num_qubits = 0;
            self.state.clear();
            let mut buf = match self.gpu_state.take() {
                Some(b) if b.len() == len => b,
                _ => GpuBuffer::alloc_zeros(ctx.device(), len)?,
            };
            pk::init_zero(&ctx, &mut buf, num_qubits)?;
            self.gpu_state = Some(buf);
            self.num_qubits = num_qubits;
            return Ok(());
        }

        if self.state.len() != len {
            self.state.resize(len, 0.0);
        }
        cpu::init_zero_cpu(&mut self.state, num_qubits);
        self.num_qubits = num_qubits;
        Ok(())
    }

    /// Load an arbitrary `2^n x 2^n` row-major complex density matrix into the PTM basis.
    #[cfg(test)]
    pub(crate) fn init_from_density_matrix(
        &mut self,
        rho: &[Complex64],
        num_qubits: usize,
    ) -> Result<()> {
        if num_qubits == 0 || num_qubits > 24 {
            return Err(PrismError::InvalidParameter {
                message: format!("PTM density matrix requires 1..=24 qubits, got {num_qubits}"),
            });
        }
        let len = 1usize << (2 * num_qubits);
        if rho.len() != len {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "density matrix length {} does not match 4^{num_qubits} ({len})",
                    rho.len()
                ),
            });
        }
        crate::backend::validate_initial_density_matrix(rho)?;
        let coords = cpu::density_matrix_to_ptm(rho, num_qubits);
        #[cfg(feature = "gpu")]
        if let Some(ctx) = self.gpu_context.clone() {
            let bytes = len.checked_mul(std::mem::size_of::<f64>());
            ctx.require_device_bytes(
                "ptm_density_matrix-gpu",
                format!("the 4^n real PTM buffer of a {num_qubits}-qubit mixture"),
                bytes,
            )?;
            self.num_qubits = 0;
            self.state.clear();
            let mut buf = match self.gpu_state.take() {
                Some(b) if b.len() == len => b,
                _ => GpuBuffer::alloc_zeros(ctx.device(), len)?,
            };
            buf.copy_from_host(ctx.device(), &coords)?;
            self.gpu_state = Some(buf);
            self.num_qubits = num_qubits;
            return Ok(());
        }

        self.state = coords;
        self.num_qubits = num_qubits;
        Ok(())
    }

    pub(crate) fn execute_ops(&mut self, ops: &[PtmOp]) -> Result<()> {
        self.require_initialized()?;
        if ops.is_empty() {
            return Ok(());
        }
        #[cfg(feature = "gpu")]
        if let Some(ctx) = self.gpu_context.as_ref() {
            let buf = self.gpu_state.as_mut().unwrap();
            let tiles = plan_ptm_tiles(
                ops,
                self.num_qubits,
                PTM_GPU_TILE_Q,
                1,
                PTM_GPU_MAX_OPS,
                PTM_GPU_MAX_COEFS,
            );
            let (tile_plans, all_coefs) = pack_gpu_tile_plans(self.num_qubits, ops, &tiles);
            return pk::execute_tiles(ctx, buf, &tile_plans, &all_coefs);
        }

        let tiles = plan_ptm_tiles(
            ops,
            self.num_qubits,
            PTM_CPU_TILE_Q,
            2,
            PTM_CPU_MAX_OPS,
            PTM_CPU_MAX_COEFS,
        );
        cpu::execute_ptm_tiles_cpu(&mut self.state, self.num_qubits, ops, &tiles);
        Ok(())
    }

    /// Evolve the initialized mixture through `circuit` and optional `noise`.
    #[cfg(test)]
    pub(crate) fn evolve(&mut self, circuit: &Circuit, noise: Option<&NoiseModel>) -> Result<()> {
        self.require_initialized()?;
        if circuit.num_qubits != self.num_qubits {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "circuit width {} does not match initialized PTM width {}",
                    circuit.num_qubits, self.num_qubits
                ),
            });
        }
        let ops = lower_circuit_to_ptm(circuit, noise)?;
        self.execute_ops(&ops)
    }

    /// Apply a general one-qubit Kraus channel to `qubit`.
    #[cfg(test)]
    pub(crate) fn apply_1q_kraus(
        &mut self,
        qubit: usize,
        kraus: &[[[Complex64; 2]; 2]],
    ) -> Result<()> {
        self.require_initialized()?;
        if qubit >= self.num_qubits {
            return Err(PrismError::InvalidQubit {
                index: qubit,
                register_size: self.num_qubits,
            });
        }
        if kraus.is_empty() {
            return Err(PrismError::InvalidParameter {
                message: "1-qubit Kraus operator list must be non-empty".into(),
            });
        }
        let m = ptm_1q_from_kraus(kraus);
        self.execute_ops(&[PtmOp::Mat1 { q: qubit, m }])
    }

    /// Apply a general two-qubit Kraus channel to `(q0, q1)`.
    #[cfg(test)]
    pub(crate) fn apply_2q_kraus(
        &mut self,
        q0: usize,
        q1: usize,
        kraus: &[[[Complex64; 4]; 4]],
    ) -> Result<()> {
        self.require_initialized()?;
        if q0 >= self.num_qubits || q1 >= self.num_qubits || q0 == q1 {
            return Err(PrismError::InvalidQubit {
                index: q0.max(q1),
                register_size: self.num_qubits,
            });
        }
        if kraus.is_empty() {
            return Err(PrismError::InvalidParameter {
                message: "2-qubit Kraus operator list must be non-empty".into(),
            });
        }
        let m = ptm_2q_from_kraus(kraus);
        self.execute_ops(&[PtmOp::Mat2 {
            a: q0,
            b: q1,
            m: Box::new(m),
        }])
    }

    /// Apply symmetric two-qubit depolarizing noise of strength `p` to `(q0, q1)`.
    #[cfg(test)]
    pub(crate) fn apply_2q_depolarizing(&mut self, q0: usize, q1: usize, p: f64) -> Result<()> {
        self.require_initialized()?;
        if q0 >= self.num_qubits || q1 >= self.num_qubits || q0 == q1 {
            return Err(PrismError::InvalidQubit {
                index: q0.max(q1),
                register_size: self.num_qubits,
            });
        }
        if !p.is_finite() || !(0.0..=1.0).contains(&p) {
            return Err(PrismError::InvalidParameter {
                message: format!("two-qubit depolarizing probability must be in [0, 1], got {p}"),
            });
        }
        self.execute_ops(&[PtmOp::Depol2 {
            a: q0,
            b: q1,
            alpha: ptm_2q_depolarizing_alpha(p),
        }])
    }

    /// Purity `Tr(rho^2) = sum_P c_P^2`.
    #[cfg(test)]
    pub(crate) fn purity(&self) -> Result<f64> {
        self.require_initialized()?;
        #[cfg(feature = "gpu")]
        if let Some(ctx) = self.gpu_context.as_ref() {
            let buf = self.gpu_state.as_ref().unwrap();
            return pk::norm_sqr(ctx, buf, self.num_qubits);
        }
        Ok(cpu::purity_cpu(&self.state))
    }

    /// Exact computational-basis probabilities via fast Walsh-Hadamard transform over `{I, Z}^n`.
    pub(crate) fn probabilities(&self) -> Result<Vec<f64>> {
        self.require_initialized()?;
        #[cfg(feature = "gpu")]
        if let Some(ctx) = self.gpu_context.as_ref() {
            let buf = self.gpu_state.as_ref().unwrap();
            let mut iz = pk::extract_iz(ctx, buf, self.num_qubits)?;
            cpu::probabilities_from_iz(&mut iz, self.num_qubits);
            return Ok(iz);
        }
        Ok(cpu::probabilities_cpu(&self.state, self.num_qubits))
    }

    /// Exact `Tr(rho P_k)` for each joint Pauli observable in `O(1)` per observable.
    pub(crate) fn pauli_expectations(&self, observables: &[Vec<PauliTerm>]) -> Result<Vec<f64>> {
        self.require_initialized()?;
        let scale = 2.0_f64.powf(0.5 * self.num_qubits as f64);
        let indices: Vec<usize> = observables
            .iter()
            .map(|obs| observable_to_ptm_index(obs, self.num_qubits))
            .collect::<Result<Vec<_>>>()?;

        #[cfg(feature = "gpu")]
        if let Some(ctx) = self.gpu_context.as_ref() {
            let buf = self.gpu_state.as_ref().unwrap();
            let u64_indices: Vec<u64> = indices.iter().map(|&i| i as u64).collect();
            let raw = pk::gather_indices(ctx, buf, &u64_indices)?;
            return Ok(raw.into_iter().map(|c| c * scale).collect());
        }

        Ok(indices.into_iter().map(|i| self.state[i] * scale).collect())
    }

    /// Exact `(Tr(rho T), Tr(rho T^2))` for a traceless weighted Pauli sum `T` from the
    /// evolved PTM mixture in one pass, avoiding a second circuit evolution and `PauliObservable::square`.
    pub(crate) fn operator_moments(
        &self,
        traceless: &[(f64, Vec<PauliTerm>)],
    ) -> Result<(f64, f64)> {
        self.require_initialized()?;
        if traceless.is_empty() {
            return Ok((0.0, 0.0));
        }
        let scale = 2.0_f64.powf(0.5 * self.num_qubits as f64);
        let mut parsed: Vec<(f64, usize, usize, u32, usize)> = Vec::with_capacity(traceless.len());
        for (coeff, terms) in traceless {
            let (xm, zm, ny) = crate::observable::pauli_masks(terms, self.num_qubits)?;
            if *coeff == 0.0 {
                continue;
            }
            let ptm_idx = observable_to_ptm_index(terms, self.num_qubits)?;
            parsed.push((*coeff, xm, zm, ny, ptm_idx));
        }
        if parsed.is_empty() {
            return Ok((0.0, 0.0));
        }

        #[cfg(feature = "gpu")]
        if let Some(ctx) = self.gpu_context.as_ref() {
            let mut weights_first: crate::hash::FxHashMap<usize, f64> =
                crate::hash::FxHashMap::default();
            let mut weights_second: crate::hash::FxHashMap<usize, f64> =
                crate::hash::FxHashMap::default();
            let mut diag_sq = 0.0f64;
            for (a, &(ca, xa, za, nya, idxa)) in parsed.iter().enumerate() {
                *weights_first.entry(idxa).or_insert(0.0) += ca;
                diag_sq += ca * ca;
                for &(cb, xb, zb, nyb, idxb) in &parsed[a + 1..] {
                    if (((xa & zb) ^ (za & xb)).count_ones() & 1) != 0 {
                        continue;
                    }
                    let nyc = ((xa ^ xb) & (za ^ zb)).count_ones();
                    let exp = (nya + nyb + 2 * (za & xb).count_ones()).wrapping_sub(nyc);
                    let sign = if (exp & 3) == 2 { -1.0 } else { 1.0 };
                    *weights_second.entry(idxa ^ idxb).or_insert(0.0) += 2.0 * ca * cb * sign;
                }
            }
            *weights_second.entry(0).or_insert(0.0) += diag_sq;

            let mut unique_indices: Vec<usize> =
                Vec::with_capacity(weights_first.len() + weights_second.len());
            let mut index_pos: crate::hash::FxHashMap<usize, usize> =
                crate::hash::FxHashMap::default();
            for &idx in weights_first.keys().chain(weights_second.keys()) {
                index_pos.entry(idx).or_insert_with(|| {
                    let pos = unique_indices.len();
                    unique_indices.push(idx);
                    pos
                });
            }
            let u64_indices: Vec<u64> = unique_indices.iter().map(|&i| i as u64).collect();
            let buf = self.gpu_state.as_ref().unwrap();
            let gathered = pk::gather_indices(ctx, buf, &u64_indices)?;
            let mut first = 0.0f64;
            for (idx, w) in weights_first {
                first += w * gathered[index_pos[&idx]];
            }
            let mut second = 0.0f64;
            for (idx, w) in weights_second {
                second += w * gathered[index_pos[&idx]];
            }
            return Ok((first * scale, second * scale));
        }

        let mut first = 0.0f64;
        let mut diag_sq = 0.0f64;
        let mut off_sq = 0.0f64;
        for (a, &(ca, xa, za, nya, idxa)) in parsed.iter().enumerate() {
            first += ca * self.state[idxa];
            diag_sq += ca * ca;
            for &(cb, xb, zb, nyb, idxb) in &parsed[a + 1..] {
                if (((xa & zb) ^ (za & xb)).count_ones() & 1) != 0 {
                    continue;
                }
                let nyc = ((xa ^ xb) & (za ^ zb)).count_ones();
                let exp = (nya + nyb + 2 * (za & xb).count_ones()).wrapping_sub(nyc);
                let sign = if (exp & 3) == 2 { -1.0 } else { 1.0 };
                off_sq += (2.0 * ca * cb * sign) * self.state[idxa ^ idxb];
            }
        }
        let second = diag_sq * self.state[0] + off_sq;
        Ok((first * scale, second * scale))
    }

    /// Export the computational-basis `4^n` complex density matrix via inverse Pauli butterfly.
    #[cfg(test)]
    pub(crate) fn density_matrix(&self) -> Result<Vec<Complex64>> {
        self.require_initialized()?;
        #[cfg(feature = "gpu")]
        if let Some(ctx) = self.gpu_context.as_ref() {
            let buf = self.gpu_state.as_ref().unwrap();
            let mut host = vec![0.0_f64; buf.len()];
            buf.copy_to_host(ctx.device(), &mut host)?;
            return Ok(cpu::ptm_to_density_matrix(&host, self.num_qubits));
        }
        Ok(cpu::ptm_to_density_matrix(&self.state, self.num_qubits))
    }
}

#[cfg(feature = "gpu")]
fn pack_gpu_tile_plans(
    n: usize,
    ops: &[PtmOp],
    tiles: &[tile::PtmTile],
) -> (Vec<pk::GpuPtmTilePlan>, Vec<f64>) {
    let mut all_coefs: Vec<f64> = Vec::with_capacity(tiles.len() * 256);
    let mut tile_plans: Vec<pk::GpuPtmTilePlan> = Vec::with_capacity(tiles.len());

    for tile in tiles {
        let k = tile.qubits.len();
        debug_assert!((1..=6).contains(&k) && n <= 24);
        let mut map = [usize::MAX; 32];
        let mut meta = pk::PtmTileMetaArg {
            tile_q: [0u8; 8],
            outer_q: [0u8; 24],
            k: k as i32,
            num_outer: (n - k) as i32,
            num_ops: tile.op_indices.len() as i32,
            ops: [0u32; pk::PTM_GPU_MAX_OPS],
        };
        for (local, &g) in tile.qubits.iter().enumerate() {
            map[g] = local;
            meta.tile_q[local] = g as u8;
        }
        let mut o_idx = 0usize;
        for (g, &slot) in map.iter().enumerate().take(n) {
            if slot == usize::MAX {
                meta.outer_q[o_idx] = g as u8;
                o_idx += 1;
            }
        }
        let coef_base = all_coefs.len();
        for (slot, &op_idx) in tile.op_indices.iter().enumerate() {
            let coff = all_coefs.len() - coef_base;
            meta.ops[slot] = match &ops[op_idx] {
                PtmOp::Diag1 { q, d } => {
                    all_coefs.extend_from_slice(d);
                    pk::pack_op(pk::PTM_OP_DIAG1, map[*q], 0, coff)
                }
                PtmOp::Mat1 { q, m } => {
                    for row in m {
                        all_coefs.extend_from_slice(row);
                    }
                    pk::pack_op(pk::PTM_OP_MAT1, map[*q], 0, coff)
                }
                PtmOp::Cx { control, target } => {
                    pk::pack_op(pk::PTM_OP_CX, map[*control], map[*target], 0)
                }
                PtmOp::Cz { a, b } => pk::pack_op(pk::PTM_OP_CZ, map[*a], map[*b], 0),
                PtmOp::Swap { a, b } => pk::pack_op(pk::PTM_OP_SWAP, map[*a], map[*b], 0),
                PtmOp::Depol2 { a, b, alpha } => {
                    all_coefs.push(*alpha);
                    pk::pack_op(pk::PTM_OP_DEPOL2, map[*a], map[*b], coff)
                }
                PtmOp::Rzz { a, b, c, s } => {
                    all_coefs.push(*c);
                    all_coefs.push(*s);
                    pk::pack_op(pk::PTM_OP_RZZ, map[*a], map[*b], coff)
                }
                PtmOp::Mat2 { a, b, m } => {
                    for row in m.iter() {
                        all_coefs.extend_from_slice(row);
                    }
                    pk::pack_op(pk::PTM_OP_MAT2, map[*a], map[*b], coff)
                }
            };
        }
        tile_plans.push(pk::GpuPtmTilePlan {
            meta,
            coef_base,
            num_tiles: 1usize << (2 * (n - k)),
        });
    }
    all_coefs.push(0.0);
    (tile_plans, all_coefs)
}
