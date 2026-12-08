//! Spectral density matrix state and reverse-mode noisy adjoint engine on the GPU.

use std::sync::{Arc, Mutex};

use num_complex::Complex64;

use crate::backend::reserve_dense_output;
use crate::circuit::fusion::{FusionProfile, fuse_circuit_for_profile};
use crate::circuit::parameter::Parameters;
use crate::circuit::{Circuit, Instruction, QftTextbookStep, qft_textbook_steps};
use crate::engines::adjoint_gradient::generator_masks;
use crate::engines::noise::{NoiseChannel, NoiseEvent, NoiseModel, kraus_1q};
use crate::error::{PrismError, ResourceKind, ResourceLimit, Result};
use crate::gates::{Gate, is_diagonal_2x2, pauli_rot_masks};
use crate::gpu::kernels::spectral::{
    SpectralScratch, accum_gen_grad_device, build_lambda_and_value_device, gram_hermitian_device,
    launch_apply_1q, launch_apply_2q, launch_apply_cx, launch_apply_cz, launch_apply_diag_1q,
    launch_apply_mcu, launch_apply_pauli_rot, launch_apply_ry, launch_apply_rzz, launch_apply_swap,
    launch_apply_unitary_nq, launch_pack_1q, launch_pack_2q, launch_set_initial_state,
    launch_unpack_1q, launch_unpack_2q, pauli_expectations_device, probabilities_device,
    recomb_device, trace_device,
};
use crate::gpu::{GpuBuffer, GpuContext, complex_as_interleaved};
use crate::limits::LimitSource;
use crate::observable::{PauliObservable, pauli_masks};

use super::linalg::hermitian_evd_descending_into;
use super::{
    CompressionKind, ONE, RecordedCompression, SpectralDmGradient, SpectralDmOptions,
    SpectralDmReport, ZERO, depolarizing_2q_kraus, ensure_complex_scratch, select_retained_rank,
    validate_channel_targets, validate_kraus_finite, validate_target,
};

/// Minimum free VRAM headroom retained when allocating a device adjoint checkpoint before
/// spilling snapshots to host memory.
const CHECKPOINT_VRAM_HEADROOM: usize = 256 << 20;

/// Element cap on host download for the ill-conditioned thin QR and SVD fallback (`~64 MiB`).
#[cfg(feature = "parallel")]
const SVD_FALLBACK_MAX_ELEMS: usize = 1 << 22;

/// Ket slab and scratch buffers on the GPU for [`super::SpectralDmState`].
pub(super) struct GpuSpectralState {
    // Device allocations declared before `ctx` so they drop while the CUDA context is live.
    kets: GpuBuffer<f64>,
    scratch: Mutex<SpectralScratch>,
    ctx: Arc<GpuContext>,
    num_qubits: usize,
    rank: usize,
    cap_rank: usize,
    host_a: Vec<Complex64>,
    host_g: Vec<Complex64>,
    host_c: Vec<Complex64>,
    host_evals: Vec<f64>,
    host_evecs: Vec<Complex64>,
    host_order: Vec<(usize, f64)>,
}

enum GpuCheckpoint {
    Device { buf: GpuBuffer<f64>, rank: usize },
    Host { data: Vec<f64>, rank: usize },
}

fn lock_scratch(m: &Mutex<SpectralScratch>) -> std::sync::MutexGuard<'_, SpectralScratch> {
    m.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn ket_slab_bytes(num_qubits: usize, rank: usize) -> Option<usize> {
    (1usize << num_qubits)
        .checked_mul(rank)
        .and_then(|amps| amps.checked_mul(16))
}

fn require_ket_slab_bytes(
    ctx: &GpuContext,
    num_qubits: usize,
    rank: usize,
    operation: String,
) -> Result<()> {
    let Some(bytes) = ket_slab_bytes(num_qubits, rank) else {
        let required = (1u128 << num_qubits)
            .saturating_mul(rank as u128)
            .saturating_mul(16);
        let limit = ctx.vram_available().unwrap_or(0) as u128;
        return Err(PrismError::ResourceLimit(Box::new(ResourceLimit {
            backend: "spectral_dm-gpu".to_string(),
            operation,
            resource: ResourceKind::DeviceBytes,
            required,
            limit,
            env_var: None,
            knob: None,
            limit_source: LimitSource::Detected,
        })));
    };
    ctx.require_device_bytes("spectral_dm-gpu", operation, Some(bytes))
}

impl GpuSpectralState {
    pub(super) fn new(
        ctx: Arc<GpuContext>,
        num_qubits: usize,
        options: SpectralDmOptions,
    ) -> Result<Self> {
        require_ket_slab_bytes(
            &ctx,
            num_qubits,
            options.max_rank,
            format!("init ({num_qubits} qubits, max_rank={})", options.max_rank),
        )?;
        let dim = 1usize << num_qubits;
        let mut kets = GpuBuffer::<f64>::alloc_zeros(ctx.device(), 2 * dim)?;
        launch_set_initial_state(&ctx, &mut kets)?;
        Ok(Self {
            kets,
            scratch: Mutex::new(SpectralScratch::default()),
            ctx,
            num_qubits,
            rank: 1,
            cap_rank: 1,
            host_a: Vec::new(),
            host_g: Vec::new(),
            host_c: Vec::new(),
            host_evals: Vec::new(),
            host_evecs: Vec::new(),
            host_order: Vec::new(),
        })
    }

    pub(super) fn from_pure_state(
        ctx: Arc<GpuContext>,
        num_qubits: usize,
        amplitudes: &[Complex64],
        options: SpectralDmOptions,
    ) -> Result<Self> {
        require_ket_slab_bytes(
            &ctx,
            num_qubits,
            options.max_rank,
            format!(
                "from_pure_state ({num_qubits} qubits, max_rank={})",
                options.max_rank
            ),
        )?;
        let kets = GpuBuffer::<f64>::from_host(ctx.device(), complex_as_interleaved(amplitudes))?;
        Ok(Self {
            kets,
            scratch: Mutex::new(SpectralScratch::default()),
            ctx,
            num_qubits,
            rank: 1,
            cap_rank: 1,
            host_a: Vec::new(),
            host_g: Vec::new(),
            host_c: Vec::new(),
            host_evals: Vec::new(),
            host_evecs: Vec::new(),
            host_order: Vec::new(),
        })
    }

    pub(super) fn rank(&self) -> usize {
        self.rank
    }

    fn ensure_ket_capacity(&mut self, needed_rank: usize, max_rank: usize) -> Result<()> {
        if needed_rank <= self.cap_rank {
            return Ok(());
        }
        let target_cap = needed_rank
            .next_power_of_two()
            .min(max_rank.max(needed_rank));
        require_ket_slab_bytes(
            &self.ctx,
            self.num_qubits,
            target_cap,
            format!("grow kets ({} qubits, rank={target_cap})", self.num_qubits),
        )?;
        let dim = 1usize << self.num_qubits;
        let mut new_buf = GpuBuffer::<f64>::alloc_zeros(self.ctx.device(), 2 * dim * target_cap)?;
        if self.rank > 0 {
            new_buf.copy_prefix_from_device(self.ctx.device(), &self.kets, 2 * dim * self.rank)?;
        }
        self.kets = new_buf;
        self.cap_rank = target_cap;
        Ok(())
    }

    pub(super) fn apply_gate_unchecked(&mut self, gate: &Gate, targets: &[usize]) -> Result<()> {
        let mut scratch = lock_scratch(&self.scratch);
        apply_gate_to_buffer(
            &self.ctx,
            &mut self.kets,
            &mut scratch,
            self.num_qubits,
            self.rank,
            gate,
            targets,
        )
    }

    pub(super) fn apply_unitary_stretch(
        &mut self,
        instructions: &[Instruction],
        fuse_unitary_runs: bool,
    ) -> Result<()> {
        if instructions.is_empty() {
            return Ok(());
        }
        let stream: std::borrow::Cow<'_, [Instruction]> =
            if fuse_unitary_runs && instructions.len() > 1 {
                let mut sub = Circuit::new(self.num_qubits, 0);
                sub.instructions = instructions.to_vec();
                match fuse_circuit_for_profile(&sub, true, self.num_qubits, FusionProfile::Host) {
                    std::borrow::Cow::Borrowed(_) => std::borrow::Cow::Borrowed(instructions),
                    std::borrow::Cow::Owned(fused) => std::borrow::Cow::Owned(fused.instructions),
                }
            } else {
                std::borrow::Cow::Borrowed(instructions)
            };
        let mut scratch = lock_scratch(&self.scratch);
        for inst in stream.as_ref() {
            if let Instruction::Gate { gate, targets } = inst {
                apply_gate_to_buffer(
                    &self.ctx,
                    &mut self.kets,
                    &mut scratch,
                    self.num_qubits,
                    self.rank,
                    gate,
                    targets,
                )?;
            }
        }
        Ok(())
    }

    pub(super) fn apply_1q_kraus_recorded(
        &mut self,
        qubit: usize,
        kraus: &[[[Complex64; 2]; 2]],
        options: SpectralDmOptions,
        mut tape: Option<&mut Vec<RecordedCompression>>,
    ) -> Result<(usize, f64, bool)> {
        validate_target(qubit, self.num_qubits)?;
        if kraus.is_empty() {
            return Err(PrismError::InvalidParameter {
                message: "single-qubit Kraus set must not be empty".into(),
            });
        }
        validate_kraus_finite(kraus, "single-qubit")?;
        let r = self.rank;
        if kraus.len() == 1 {
            let op = kraus[0];
            if let Some(ref mut log) = tape {
                let mut c_mat = vec![ZERO; (2 * r) * (2 * r)];
                for a in 0..r {
                    c_mat[a * (2 * r) + a] = op[0][0];
                    c_mat[a * (2 * r) + (r + a)] = op[0][1];
                    c_mat[(r + a) * (2 * r) + a] = op[1][0];
                    c_mat[(r + a) * (2 * r) + (r + a)] = op[1][1];
                }
                log.push(RecordedCompression {
                    kind: CompressionKind::OneQubit(qubit),
                    r_in: r,
                    r_out: r,
                    c_mat,
                });
            }
            launch_apply_1q(&self.ctx, &mut self.kets, self.num_qubits, r, qubit, &op)?;
            return Ok((r, 0.0, false));
        }

        let m = kraus.len();
        let half = 1usize << (self.num_qubits - 1);
        let cols_s = 2 * r;
        let s_f64_len = 2 * half * cols_s;

        {
            let mut scratch = lock_scratch(&self.scratch);
            ensure_sector_buf(&self.ctx, &mut scratch.s_buf, s_f64_len, "apply_1q_kraus")?;
            let s_buf = scratch.s_buf.as_mut().unwrap();
            launch_pack_1q(&self.ctx, &self.kets, s_buf, self.num_qubits, r, qubit)?;
            let s_owned = scratch.s_buf.take().unwrap();
            let res = gram_hermitian_device(
                &self.ctx,
                &s_owned,
                half,
                cols_s,
                &mut scratch,
                &mut self.host_a,
            );
            scratch.s_buf = Some(s_owned);
            res?;
        }

        let mr = m * r;
        let g_len = mr * mr;
        ensure_complex_scratch(&mut self.host_g, g_len, "apply_1q_kraus")?;
        let a_mat = &self.host_a[..cols_s * cols_s];
        for c in 0..m {
            for d in c..m {
                let kc = &kraus[c];
                let kd = &kraus[d];
                let mut mcd = [[ZERO; 2]; 2];
                for u in 0..2 {
                    for v in 0..2 {
                        mcd[u][v] = kc[0][u].conj() * kd[0][v] + kc[1][u].conj() * kd[1][v];
                    }
                }
                for a in 0..r {
                    let b_start = if c == d { a } else { 0 };
                    for b in b_start..r {
                        let a00 = a_mat[b * cols_s + a];
                        let a01 = a_mat[(r + b) * cols_s + a];
                        let a10 = a_mat[b * cols_s + (r + a)];
                        let a11 = a_mat[(r + b) * cols_s + (r + a)];
                        let val =
                            mcd[0][0] * a00 + mcd[0][1] * a01 + mcd[1][0] * a10 + mcd[1][1] * a11;
                        let i = c * r + a;
                        let j = d * r + b;
                        if i == j {
                            self.host_g[j * mr + i] = Complex64::new(val.re, 0.0);
                        } else {
                            self.host_g[j * mr + i] = val;
                            self.host_g[i * mr + j] = val.conj();
                        }
                    }
                }
            }
        }

        hermitian_evd_descending_into(
            &self.host_g[..g_len],
            mr,
            &mut self.host_evals,
            &mut self.host_evecs,
            &mut self.host_order,
        )?;

        #[cfg(feature = "parallel")]
        if needs_svd_guard(&self.host_evals[..mr], options)
            && half * cols_s <= SVD_FALLBACK_MAX_ELEMS
        {
            let mut s_host = vec![0.0f64; s_f64_len];
            {
                let scratch = lock_scratch(&self.scratch);
                scratch
                    .s_buf
                    .as_ref()
                    .unwrap()
                    .copy_prefix_to_host(self.ctx.device(), &mut s_host)?;
            }
            qr_svd_kraus_1q(
                &s_host,
                half,
                r,
                kraus,
                &mut self.host_evals,
                &mut self.host_evecs,
            );
        }

        let (r_new, dropped) = select_retained_rank(&self.host_evals[..mr], options);
        let rows_c = 2 * r;
        let cols_c = 2 * r_new;
        let c_len = rows_c * cols_c;
        ensure_complex_scratch(&mut self.host_c, c_len, "apply_1q_kraus")?;
        let evecs = &self.host_evecs[..mr * mr];
        for a in 0..r {
            for j in 0..r_new {
                let mut s00 = ZERO;
                let mut s01 = ZERO;
                let mut s10 = ZERO;
                let mut s11 = ZERO;
                for (c, kc) in kraus.iter().enumerate() {
                    let w = evecs[j * mr + (c * r + a)];
                    s00 += w * kc[0][0];
                    s01 += w * kc[0][1];
                    s10 += w * kc[1][0];
                    s11 += w * kc[1][1];
                }
                self.host_c[j * rows_c + a] = s00;
                self.host_c[j * rows_c + (r + a)] = s01;
                self.host_c[(r_new + j) * rows_c + a] = s10;
                self.host_c[(r_new + j) * rows_c + (r + a)] = s11;
            }
        }

        self.ensure_ket_capacity(r_new, options.max_rank)?;
        {
            let mut scratch = lock_scratch(&self.scratch);
            ensure_sector_buf(
                &self.ctx,
                &mut scratch.out_buf,
                2 * half * cols_c,
                "apply_1q_kraus",
            )?;
            let s_owned = scratch.s_buf.take().unwrap();
            let res = recomb_device(
                &self.ctx,
                &s_owned,
                &self.host_c[..c_len],
                half,
                rows_c,
                cols_c,
                false,
                &mut scratch,
            );
            scratch.s_buf = Some(s_owned);
            res?;
            let out_buf = scratch.out_buf.as_ref().unwrap();
            launch_unpack_1q(
                &self.ctx,
                out_buf,
                &mut self.kets,
                self.num_qubits,
                r_new,
                qubit,
            )?;
        }
        self.rank = r_new;

        if let Some(log) = tape {
            log.push(RecordedCompression {
                kind: CompressionKind::OneQubit(qubit),
                r_in: r,
                r_out: r_new,
                c_mat: self.host_c[..c_len].to_vec(),
            });
        }
        Ok((r_new, dropped, true))
    }

    pub(super) fn apply_2q_kraus_recorded(
        &mut self,
        q0: usize,
        q1: usize,
        kraus: &[[[Complex64; 4]; 4]],
        options: SpectralDmOptions,
        mut tape: Option<&mut Vec<RecordedCompression>>,
    ) -> Result<(usize, f64, bool)> {
        validate_target(q0, self.num_qubits)?;
        validate_target(q1, self.num_qubits)?;
        if q0 == q1 {
            return Err(PrismError::InvalidParameter {
                message: format!("two-qubit Kraus targets must be distinct, got ({q0}, {q1})"),
            });
        }
        if kraus.is_empty() {
            return Err(PrismError::InvalidParameter {
                message: "two-qubit Kraus set must not be empty".into(),
            });
        }
        validate_kraus_finite(kraus, "two-qubit")?;
        let r = self.rank;
        if kraus.len() == 1 {
            let op = kraus[0];
            if let Some(ref mut log) = tape {
                let rows_c = 4 * r;
                let mut c_mat = vec![ZERO; rows_c * rows_c];
                for out_s in 0..4 {
                    for in_s in 0..4 {
                        let v = op[out_s][in_s];
                        if v == ZERO {
                            continue;
                        }
                        for a in 0..r {
                            c_mat[(out_s * r + a) * rows_c + (in_s * r + a)] = v;
                        }
                    }
                }
                log.push(RecordedCompression {
                    kind: CompressionKind::TwoQubit(q0, q1),
                    r_in: r,
                    r_out: r,
                    c_mat,
                });
            }
            launch_apply_2q(&self.ctx, &mut self.kets, self.num_qubits, r, q0, q1, &op)?;
            return Ok((r, 0.0, false));
        }

        let m = kraus.len();
        let quarter = 1usize << (self.num_qubits - 2);
        let cols_s = 4 * r;
        let s_f64_len = 2 * quarter * cols_s;

        {
            let mut scratch = lock_scratch(&self.scratch);
            ensure_sector_buf(&self.ctx, &mut scratch.s_buf, s_f64_len, "apply_2q_kraus")?;
            let s_buf = scratch.s_buf.as_mut().unwrap();
            launch_pack_2q(&self.ctx, &self.kets, s_buf, self.num_qubits, r, q0, q1)?;
            let s_owned = scratch.s_buf.take().unwrap();
            let res = gram_hermitian_device(
                &self.ctx,
                &s_owned,
                quarter,
                cols_s,
                &mut scratch,
                &mut self.host_a,
            );
            scratch.s_buf = Some(s_owned);
            res?;
        }

        let mr = m * r;
        let g_len = mr * mr;
        ensure_complex_scratch(&mut self.host_g, g_len, "apply_2q_kraus")?;
        let a_mat = &self.host_a[..cols_s * cols_s];
        for c in 0..m {
            for d in c..m {
                let kc = &kraus[c];
                let kd = &kraus[d];
                let mut mcd = [[ZERO; 4]; 4];
                for u in 0..4 {
                    for v in 0..4 {
                        let mut acc = ZERO;
                        for w in 0..4 {
                            acc += kc[w][u].conj() * kd[w][v];
                        }
                        mcd[u][v] = acc;
                    }
                }
                for a in 0..r {
                    let b_start = if c == d { a } else { 0 };
                    for b in b_start..r {
                        let mut val = ZERO;
                        for (u, mcd_row) in mcd.iter().enumerate() {
                            let row_a = u * r + a;
                            for (v, &coeff) in mcd_row.iter().enumerate() {
                                if coeff != ZERO {
                                    val += coeff * a_mat[(v * r + b) * cols_s + row_a];
                                }
                            }
                        }
                        let i = c * r + a;
                        let j = d * r + b;
                        if i == j {
                            self.host_g[j * mr + i] = Complex64::new(val.re, 0.0);
                        } else {
                            self.host_g[j * mr + i] = val;
                            self.host_g[i * mr + j] = val.conj();
                        }
                    }
                }
            }
        }

        hermitian_evd_descending_into(
            &self.host_g[..g_len],
            mr,
            &mut self.host_evals,
            &mut self.host_evecs,
            &mut self.host_order,
        )?;

        #[cfg(feature = "parallel")]
        if needs_svd_guard(&self.host_evals[..mr], options)
            && quarter * cols_s <= SVD_FALLBACK_MAX_ELEMS
        {
            let mut s_host = vec![0.0f64; s_f64_len];
            {
                let scratch = lock_scratch(&self.scratch);
                scratch
                    .s_buf
                    .as_ref()
                    .unwrap()
                    .copy_prefix_to_host(self.ctx.device(), &mut s_host)?;
            }
            qr_svd_kraus_2q(
                &s_host,
                quarter,
                r,
                kraus,
                &mut self.host_evals,
                &mut self.host_evecs,
            );
        }

        let (r_new, dropped) = select_retained_rank(&self.host_evals[..mr], options);
        let rows_c = 4 * r;
        let cols_c = 4 * r_new;
        let c_len = rows_c * cols_c;
        ensure_complex_scratch(&mut self.host_c, c_len, "apply_2q_kraus")?;
        let evecs = &self.host_evecs[..mr * mr];
        for a in 0..r {
            for j in 0..r_new {
                let mut blk = [[ZERO; 4]; 4];
                for (c, kc) in kraus.iter().enumerate() {
                    let w = evecs[j * mr + (c * r + a)];
                    if w == ZERO {
                        continue;
                    }
                    for u in 0..4 {
                        for v in 0..4 {
                            blk[u][v] += w * kc[u][v];
                        }
                    }
                }
                for (out_s, blk_row) in blk.iter().enumerate() {
                    let dst_col = out_s * r_new + j;
                    for (in_s, &entry) in blk_row.iter().enumerate() {
                        self.host_c[dst_col * rows_c + (in_s * r + a)] = entry;
                    }
                }
            }
        }

        self.ensure_ket_capacity(r_new, options.max_rank)?;
        {
            let mut scratch = lock_scratch(&self.scratch);
            ensure_sector_buf(
                &self.ctx,
                &mut scratch.out_buf,
                2 * quarter * cols_c,
                "apply_2q_kraus",
            )?;
            let s_owned = scratch.s_buf.take().unwrap();
            let res = recomb_device(
                &self.ctx,
                &s_owned,
                &self.host_c[..c_len],
                quarter,
                rows_c,
                cols_c,
                false,
                &mut scratch,
            );
            scratch.s_buf = Some(s_owned);
            res?;
            let out_buf = scratch.out_buf.as_ref().unwrap();
            launch_unpack_2q(
                &self.ctx,
                out_buf,
                &mut self.kets,
                self.num_qubits,
                r_new,
                q0,
                q1,
            )?;
        }
        self.rank = r_new;

        if let Some(log) = tape {
            log.push(RecordedCompression {
                kind: CompressionKind::TwoQubit(q0, q1),
                r_in: r,
                r_out: r_new,
                c_mat: self.host_c[..c_len].to_vec(),
            });
        }
        Ok((r_new, dropped, true))
    }

    pub(super) fn trace(&self) -> Result<f64> {
        let mut scratch = lock_scratch(&self.scratch);
        trace_device(
            &self.ctx,
            &self.kets,
            self.num_qubits,
            self.rank,
            &mut scratch,
        )
    }

    pub(super) fn purity(&self) -> Result<f64> {
        if self.rank == 1 {
            let t = self.trace()?;
            return Ok(t * t);
        }
        let dim = 1usize << self.num_qubits;
        let mut gram = Vec::new();
        {
            let mut scratch = lock_scratch(&self.scratch);
            gram_hermitian_device(
                &self.ctx,
                &self.kets,
                dim,
                self.rank,
                &mut scratch,
                &mut gram,
            )?;
        }
        Ok(gram.iter().map(Complex64::norm_sqr).sum())
    }

    pub(super) fn probabilities(&self, out: &mut [f64]) -> Result<()> {
        let mut scratch = lock_scratch(&self.scratch);
        probabilities_device(
            &self.ctx,
            &self.kets,
            self.num_qubits,
            self.rank,
            &mut scratch,
            out,
        )
    }

    pub(super) fn pauli_expectations(&self, masks: &[(usize, usize, u32)]) -> Result<Vec<f64>> {
        let mut scratch = lock_scratch(&self.scratch);
        pauli_expectations_device(
            &self.ctx,
            &self.kets,
            self.num_qubits,
            self.rank,
            masks,
            &mut scratch,
        )
    }

    pub(super) fn export_density_matrix(&self) -> Result<Vec<Complex64>> {
        let dim = 1usize << self.num_qubits;
        let mut raw = vec![0.0f64; 2 * dim * self.rank];
        self.kets.copy_prefix_to_host(self.ctx.device(), &mut raw)?;
        let mut rho = Vec::new();
        reserve_dense_output(&mut rho, dim * dim, "spectral_dm", "export_density_matrix")?;
        rho.resize(dim * dim, ZERO);
        for k in 0..self.rank {
            let base = k * 2 * dim;
            for r in 0..dim {
                let sr = Complex64::new(raw[base + 2 * r], raw[base + 2 * r + 1]);
                if sr == ZERO {
                    continue;
                }
                let row = &mut rho[r * dim..(r + 1) * dim];
                for (c, slot) in row.iter_mut().enumerate() {
                    let sc = Complex64::new(raw[base + 2 * c], raw[base + 2 * c + 1]);
                    *slot += sr * sc.conj();
                }
            }
        }
        Ok(rho)
    }

    fn snapshot_checkpoint(&self, dev_pool: &mut Vec<GpuBuffer<f64>>) -> Result<GpuCheckpoint> {
        let dim = 1usize << self.num_qubits;
        let f64_len = 2 * dim * self.rank;
        let device = self.ctx.device();
        if let Some(pos) = dev_pool.iter().position(|b| b.len() >= f64_len) {
            let mut buf = dev_pool.swap_remove(pos);
            buf.copy_prefix_from_device(device, &self.kets, f64_len)?;
            return Ok(GpuCheckpoint::Device {
                buf,
                rank: self.rank,
            });
        }
        let needed_bytes = f64_len * std::mem::size_of::<f64>();
        let can_alloc_dev = self
            .ctx
            .vram_available()
            .is_ok_and(|free| free >= needed_bytes.saturating_add(CHECKPOINT_VRAM_HEADROOM));
        if can_alloc_dev {
            let mut buf = GpuBuffer::<f64>::alloc_zeros(device, f64_len)?;
            buf.copy_prefix_from_device(device, &self.kets, f64_len)?;
            return Ok(GpuCheckpoint::Device {
                buf,
                rank: self.rank,
            });
        }
        let mut data = vec![0.0f64; f64_len];
        self.kets.copy_prefix_to_host(device, &mut data)?;
        Ok(GpuCheckpoint::Host {
            data,
            rank: self.rank,
        })
    }

    fn restore_checkpoint_owned(
        &mut self,
        cp: GpuCheckpoint,
        max_rank: usize,
        dev_pool: &mut Vec<GpuBuffer<f64>>,
    ) -> Result<()> {
        let dim = 1usize << self.num_qubits;
        match cp {
            GpuCheckpoint::Device { buf, rank } => {
                self.ensure_ket_capacity(rank, max_rank)?;
                let device = self.ctx.device();
                self.kets
                    .copy_prefix_from_device(device, &buf, 2 * dim * rank)?;
                self.rank = rank;
                dev_pool.push(buf);
            }
            GpuCheckpoint::Host { data, rank } => {
                self.ensure_ket_capacity(rank, max_rank)?;
                let device = self.ctx.device();
                self.kets.copy_prefix_from_host(device, &data)?;
                self.rank = rank;
            }
        }
        Ok(())
    }

    fn restore_checkpoint_ref(&mut self, cp: &GpuCheckpoint, max_rank: usize) -> Result<()> {
        let dim = 1usize << self.num_qubits;
        match cp {
            GpuCheckpoint::Device { buf, rank } => {
                self.ensure_ket_capacity(*rank, max_rank)?;
                let device = self.ctx.device();
                self.kets
                    .copy_prefix_from_device(device, buf, 2 * dim * (*rank))?;
                self.rank = *rank;
            }
            GpuCheckpoint::Host { data, rank } => {
                self.ensure_ket_capacity(*rank, max_rank)?;
                let device = self.ctx.device();
                self.kets.copy_prefix_from_host(device, data)?;
                self.rank = *rank;
            }
        }
        Ok(())
    }
}

fn ensure_sector_buf(
    ctx: &GpuContext,
    slot: &mut Option<GpuBuffer<f64>>,
    f64_len: usize,
    op: &str,
) -> Result<()> {
    let needed = f64_len.max(1);
    let realloc = slot.as_ref().is_none_or(|b| b.len() < needed);
    if realloc {
        ctx.require_device_bytes(
            "spectral_dm-gpu",
            op.to_string(),
            needed.checked_mul(std::mem::size_of::<f64>()),
        )?;
        *slot = Some(GpuBuffer::<f64>::alloc_zeros(ctx.device(), needed)?);
    }
    Ok(())
}

/// Exhaustive gate dispatch on a contiguous device ket slab (`r` kets of stride `2^n`).
fn apply_gate_to_buffer(
    ctx: &GpuContext,
    kets: &mut GpuBuffer<f64>,
    scratch: &mut SpectralScratch,
    num_qubits: usize,
    rank: usize,
    gate: &Gate,
    targets: &[usize],
) -> Result<()> {
    match gate {
        Gate::Id => Ok(()),
        Gate::Z | Gate::S | Gate::Sdg | Gate::T | Gate::Tdg | Gate::Rz(_) | Gate::P(_) => {
            let m = gate.matrix_2x2();
            launch_apply_diag_1q(ctx, kets, num_qubits, rank, targets[0], m[0][0], m[1][1])
        }
        Gate::Ry(theta) => launch_apply_ry(ctx, kets, num_qubits, rank, targets[0], *theta),
        Gate::X | Gate::Y | Gate::H | Gate::SX | Gate::SXdg | Gate::Rx(_) => {
            let m = gate.matrix_2x2();
            launch_apply_1q(ctx, kets, num_qubits, rank, targets[0], &m)
        }
        Gate::Fused(mat) => {
            if is_diagonal_2x2(mat) {
                launch_apply_diag_1q(
                    ctx, kets, num_qubits, rank, targets[0], mat[0][0], mat[1][1],
                )
            } else {
                launch_apply_1q(ctx, kets, num_qubits, rank, targets[0], mat)
            }
        }
        Gate::Cx => launch_apply_cx(ctx, kets, num_qubits, rank, targets[0], targets[1]),
        Gate::Cz => launch_apply_cz(ctx, kets, num_qubits, rank, targets[0], targets[1]),
        Gate::Swap => launch_apply_swap(ctx, kets, num_qubits, rank, targets[0], targets[1]),
        Gate::Rzz(theta) => {
            launch_apply_rzz(ctx, kets, num_qubits, rank, targets[0], targets[1], *theta)
        }
        Gate::Cu(mat) => {
            launch_apply_mcu(ctx, kets, num_qubits, rank, &[targets[0]], targets[1], mat)
        }
        Gate::Mcu(data) => {
            let n_ctrl = data.num_controls() as usize;
            launch_apply_mcu(
                ctx,
                kets,
                num_qubits,
                rank,
                &targets[..n_ctrl],
                targets[n_ctrl],
                data.mat(),
            )
        }
        Gate::Fused2q(mat) => {
            launch_apply_2q(ctx, kets, num_qubits, rank, targets[0], targets[1], mat)
        }
        Gate::BatchPhase(data) => {
            let ctrl = targets[0];
            for &(tgt, phase) in data.phases() {
                let u = [[ONE, ZERO], [ZERO, phase]];
                launch_apply_mcu(ctx, kets, num_qubits, rank, &[ctrl], tgt, &u)?;
            }
            Ok(())
        }
        Gate::BatchRzz(data) => {
            for &(q0, q1, theta) in data.edges() {
                launch_apply_rzz(ctx, kets, num_qubits, rank, q0, q1, theta)?;
            }
            Ok(())
        }
        Gate::DiagonalBatch(data) => {
            for entry in data.entries() {
                if let Some((q, mat)) = entry.as_1q_matrix() {
                    launch_apply_diag_1q(ctx, kets, num_qubits, rank, q, mat[0][0], mat[1][1])?;
                } else if let Some((q0, q1, mat)) = entry.as_2q_matrix() {
                    launch_apply_2q(ctx, kets, num_qubits, rank, q0, q1, &mat)?;
                }
            }
            Ok(())
        }
        Gate::MultiFused(data) => {
            for &(q, ref mat) in data.gates() {
                if is_diagonal_2x2(mat) {
                    launch_apply_diag_1q(ctx, kets, num_qubits, rank, q, mat[0][0], mat[1][1])?;
                } else {
                    launch_apply_1q(ctx, kets, num_qubits, rank, q, mat)?;
                }
            }
            Ok(())
        }
        Gate::Multi2q(data) => {
            for &(q0, q1, ref mat) in data.gates() {
                launch_apply_2q(ctx, kets, num_qubits, rank, q0, q1, mat)?;
            }
            Ok(())
        }
        Gate::QftBlock {
            start,
            num,
            inverse,
            swaps,
            big_endian,
        } => {
            for step in qft_textbook_steps(
                *start as usize,
                *num as usize,
                *inverse,
                *swaps,
                *big_endian,
            ) {
                match step {
                    QftTextbookStep::Hadamard(q) => {
                        let m = Gate::H.matrix_2x2();
                        launch_apply_1q(ctx, kets, num_qubits, rank, q, &m)?;
                    }
                    QftTextbookStep::CPhase {
                        control,
                        target,
                        theta,
                    } => {
                        let phase = Complex64::from_polar(1.0, theta);
                        let u = [[ONE, ZERO], [ZERO, phase]];
                        launch_apply_mcu(ctx, kets, num_qubits, rank, &[control], target, &u)?;
                    }
                    QftTextbookStep::Swap(a, b) => {
                        launch_apply_swap(ctx, kets, num_qubits, rank, a, b)?;
                    }
                }
            }
            Ok(())
        }
        Gate::PauliRot(data) => {
            let (xm, zm, ny) = pauli_rot_masks(targets, data.axes());
            launch_apply_pauli_rot(ctx, kets, num_qubits, rank, xm, zm, ny, data.theta())
        }
        Gate::MultiPauliRot(data) => {
            for &(xm, zm, theta) in data.rotations() {
                let ny = (xm & zm).count_ones();
                launch_apply_pauli_rot(ctx, kets, num_qubits, rank, xm, zm, ny, theta)?;
            }
            Ok(())
        }
        Gate::Unitary(data) => {
            launch_apply_unitary_nq(ctx, kets, scratch, num_qubits, rank, targets, data.matrix())
        }
    }
}

#[cfg(feature = "parallel")]
fn needs_svd_guard(evals: &[f64], options: SpectralDmOptions) -> bool {
    let Some(&max_ev) = evals.first() else {
        return false;
    };
    if !max_ev.is_finite() || max_ev <= 0.0 {
        return false;
    }
    let neg_floor = -max_ev * 1e-12;
    let extreme_cond =
        evals.len() > 1 && evals[1] > options.eigen_cutoff * 0.1 && evals[1] <= max_ev * 1e-11;
    extreme_cond || evals.iter().any(|&ev| ev < neg_floor)
}

/// Thin QR and SVD fallback for ill-conditioned 1q Kraus spectra (`lambda_j / lambda_0 <= 1e-12`).
#[cfg(feature = "parallel")]
fn qr_svd_kraus_1q(
    s_interleaved: &[f64],
    rows: usize,
    r: usize,
    kraus: &[[[Complex64; 2]; 2]],
    evals_out: &mut Vec<f64>,
    evecs_out: &mut Vec<Complex64>,
) {
    let cols = 2 * r;
    let m = kraus.len();
    let mr = m * r;
    let r_mat = thin_qr_factor(s_interleaved, rows, cols);
    let r_rows = r_mat.nrows();
    let t_rows = 2 * r_rows;
    let mut t_mat = faer::Mat::<faer::c64>::zeros(t_rows, mr);
    for (c, kc) in kraus.iter().enumerate() {
        for a in 0..r {
            let dst_col = c * r + a;
            for (v, kc_row) in kc.iter().enumerate() {
                let k0 = kc_row[0];
                let k1 = kc_row[1];
                let row_off = v * r_rows;
                for row in 0..r_rows {
                    let s0 = r_mat[(row, a)];
                    let s1 = r_mat[(row, r + a)];
                    let val = faer::c64::new(
                        k0.re * s0.re - k0.im * s0.im + k1.re * s1.re - k1.im * s1.im,
                        k0.re * s0.im + k0.im * s0.re + k1.re * s1.im + k1.im * s1.re,
                    );
                    t_mat[(row_off + row, dst_col)] = val;
                }
            }
        }
    }
    fill_svd_spectrum(&t_mat, mr, evals_out, evecs_out);
}

/// Thin QR and SVD fallback for ill-conditioned 2q Kraus spectra (`lambda_j / lambda_0 <= 1e-12`).
#[cfg(feature = "parallel")]
fn qr_svd_kraus_2q(
    s_interleaved: &[f64],
    rows: usize,
    r: usize,
    kraus: &[[[Complex64; 4]; 4]],
    evals_out: &mut Vec<f64>,
    evecs_out: &mut Vec<Complex64>,
) {
    let cols = 4 * r;
    let m = kraus.len();
    let mr = m * r;
    let r_mat = thin_qr_factor(s_interleaved, rows, cols);
    let r_rows = r_mat.nrows();
    let t_rows = 4 * r_rows;
    let mut t_mat = faer::Mat::<faer::c64>::zeros(t_rows, mr);
    for (c, kc) in kraus.iter().enumerate() {
        for a in 0..r {
            let dst_col = c * r + a;
            for (v, kc_row) in kc.iter().enumerate() {
                let row_off = v * r_rows;
                for row in 0..r_rows {
                    let mut re = 0.0f64;
                    let mut im = 0.0f64;
                    for (u, &k) in kc_row.iter().enumerate() {
                        let s = r_mat[(row, u * r + a)];
                        re += k.re * s.re - k.im * s.im;
                        im += k.re * s.im + k.im * s.re;
                    }
                    t_mat[(row_off + row, dst_col)] = faer::c64::new(re, im);
                }
            }
        }
    }
    fill_svd_spectrum(&t_mat, mr, evals_out, evecs_out);
}

#[cfg(feature = "parallel")]
fn thin_qr_factor(s_interleaved: &[f64], rows: usize, cols: usize) -> faer::Mat<faer::c64> {
    let mut s_mat = faer::Mat::<faer::c64>::zeros(rows, cols);
    for c in 0..cols {
        let base = c * 2 * rows;
        for row in 0..rows {
            s_mat[(row, c)] = faer::c64::new(
                s_interleaved[base + 2 * row],
                s_interleaved[base + 2 * row + 1],
            );
        }
    }
    if rows < cols {
        return s_mat;
    }
    let qr = s_mat.as_ref().qr();
    let r_view = qr.R();
    let mut r_mat = faer::Mat::<faer::c64>::zeros(cols, cols);
    for c in 0..cols {
        for row in 0..=c {
            r_mat[(row, c)] = r_view[(row, c)];
        }
    }
    r_mat
}

#[cfg(feature = "parallel")]
fn fill_svd_spectrum(
    t_mat: &faer::Mat<faer::c64>,
    mr: usize,
    evals_out: &mut Vec<f64>,
    evecs_out: &mut Vec<Complex64>,
) {
    let Ok(svd) = t_mat.as_ref().svd() else {
        return;
    };
    let s_diag = svd.S().column_vector();
    let v_mat = svd.V();
    let k = s_diag.nrows().min(mr);
    let v_cols = v_mat.ncols().min(mr);
    for j in 0..k {
        if !s_diag[j].re.is_finite() {
            return;
        }
    }
    for col in 0..v_cols {
        for row in 0..mr {
            let z = v_mat[(row, col)];
            if !z.re.is_finite() || !z.im.is_finite() {
                return;
            }
        }
    }
    evals_out.clear();
    evals_out.resize(mr, 0.0);
    for j in 0..k {
        let sv = s_diag[j].re;
        evals_out[j] = sv * sv;
    }
    evecs_out.clear();
    evecs_out.resize(mr * mr, ZERO);
    for col in 0..v_cols {
        for row in 0..mr {
            let z = v_mat[(row, col)];
            evecs_out[col * mr + row] = Complex64::new(z.re, z.im);
        }
    }
}

// ---------- GPU Reverse-Mode Noisy Adjoint Gradient ----------

struct LambdaBuf {
    buf: GpuBuffer<f64>,
    rank: usize,
    cap_rank: usize,
}

impl LambdaBuf {
    fn ensure_capacity(
        &mut self,
        ctx: &GpuContext,
        num_qubits: usize,
        needed: usize,
        max_rank: usize,
    ) -> Result<()> {
        if needed <= self.cap_rank {
            return Ok(());
        }
        let target_cap = needed.next_power_of_two().min(max_rank.max(needed));
        require_ket_slab_bytes(
            ctx,
            num_qubits,
            target_cap,
            format!("grow lambda ({num_qubits} qubits, rank={target_cap})"),
        )?;
        let dim = 1usize << num_qubits;
        self.buf = GpuBuffer::<f64>::alloc_zeros(ctx.device(), 2 * dim * target_cap)?;
        self.cap_rank = target_cap;
        Ok(())
    }
}

fn replay_compression_forward_gpu(
    phi: &mut GpuSpectralState,
    rec: &RecordedCompression,
    max_rank: usize,
) -> Result<()> {
    let n = phi.num_qubits;
    match rec.kind {
        CompressionKind::OneQubit(q) => {
            let half = 1usize << (n - 1);
            let k = 2 * rec.r_in;
            let cols = 2 * rec.r_out;
            phi.ensure_ket_capacity(rec.r_out, max_rank)?;
            let mut scratch = lock_scratch(&phi.scratch);
            ensure_sector_buf(&phi.ctx, &mut scratch.s_buf, 2 * half * k, "replay_1q")?;
            ensure_sector_buf(&phi.ctx, &mut scratch.out_buf, 2 * half * cols, "replay_1q")?;
            let s_buf = scratch.s_buf.as_mut().unwrap();
            launch_pack_1q(&phi.ctx, &phi.kets, s_buf, n, rec.r_in, q)?;
            let s_owned = scratch.s_buf.take().unwrap();
            let res = recomb_device(
                &phi.ctx,
                &s_owned,
                &rec.c_mat,
                half,
                k,
                cols,
                false,
                &mut scratch,
            );
            scratch.s_buf = Some(s_owned);
            res?;
            let out_buf = scratch.out_buf.as_ref().unwrap();
            launch_unpack_1q(&phi.ctx, out_buf, &mut phi.kets, n, rec.r_out, q)?;
            phi.rank = rec.r_out;
        }
        CompressionKind::TwoQubit(q0, q1) => {
            let quarter = 1usize << (n - 2);
            let k = 4 * rec.r_in;
            let cols = 4 * rec.r_out;
            phi.ensure_ket_capacity(rec.r_out, max_rank)?;
            let mut scratch = lock_scratch(&phi.scratch);
            ensure_sector_buf(&phi.ctx, &mut scratch.s_buf, 2 * quarter * k, "replay_2q")?;
            ensure_sector_buf(
                &phi.ctx,
                &mut scratch.out_buf,
                2 * quarter * cols,
                "replay_2q",
            )?;
            let s_buf = scratch.s_buf.as_mut().unwrap();
            launch_pack_2q(&phi.ctx, &phi.kets, s_buf, n, rec.r_in, q0, q1)?;
            let s_owned = scratch.s_buf.take().unwrap();
            let res = recomb_device(
                &phi.ctx,
                &s_owned,
                &rec.c_mat,
                quarter,
                k,
                cols,
                false,
                &mut scratch,
            );
            scratch.s_buf = Some(s_owned);
            res?;
            let out_buf = scratch.out_buf.as_ref().unwrap();
            launch_unpack_2q(&phi.ctx, out_buf, &mut phi.kets, n, rec.r_out, q0, q1)?;
            phi.rank = rec.r_out;
        }
    }
    Ok(())
}

fn backprop_compression_gpu(
    ctx: &GpuContext,
    lambda: &mut LambdaBuf,
    n: usize,
    rec: &RecordedCompression,
    max_rank: usize,
    scratch: &mut SpectralScratch,
) -> Result<()> {
    match rec.kind {
        CompressionKind::OneQubit(q) => {
            let half = 1usize << (n - 1);
            let k = 2 * rec.r_out;
            let cols = 2 * rec.r_in;
            ensure_sector_buf(ctx, &mut scratch.s_buf, 2 * half * k, "backprop_1q")?;
            ensure_sector_buf(ctx, &mut scratch.out_buf, 2 * half * cols, "backprop_1q")?;
            let s_buf = scratch.s_buf.as_mut().unwrap();
            launch_pack_1q(ctx, &lambda.buf, s_buf, n, rec.r_out, q)?;
            let s_owned = scratch.s_buf.take().unwrap();
            let res = recomb_device(ctx, &s_owned, &rec.c_mat, half, k, cols, true, scratch);
            scratch.s_buf = Some(s_owned);
            res?;
            lambda.ensure_capacity(ctx, n, rec.r_in, max_rank)?;
            let out_buf = scratch.out_buf.as_ref().unwrap();
            launch_unpack_1q(ctx, out_buf, &mut lambda.buf, n, rec.r_in, q)?;
            lambda.rank = rec.r_in;
        }
        CompressionKind::TwoQubit(q0, q1) => {
            let quarter = 1usize << (n - 2);
            let k = 4 * rec.r_out;
            let cols = 4 * rec.r_in;
            ensure_sector_buf(ctx, &mut scratch.s_buf, 2 * quarter * k, "backprop_2q")?;
            ensure_sector_buf(ctx, &mut scratch.out_buf, 2 * quarter * cols, "backprop_2q")?;
            let s_buf = scratch.s_buf.as_mut().unwrap();
            launch_pack_2q(ctx, &lambda.buf, s_buf, n, rec.r_out, q0, q1)?;
            let s_owned = scratch.s_buf.take().unwrap();
            let res = recomb_device(ctx, &s_owned, &rec.c_mat, quarter, k, cols, true, scratch);
            scratch.s_buf = Some(s_owned);
            res?;
            lambda.ensure_capacity(ctx, n, rec.r_in, max_rank)?;
            let out_buf = scratch.out_buf.as_ref().unwrap();
            launch_unpack_2q(ctx, out_buf, &mut lambda.buf, n, rec.r_in, q0, q1)?;
            lambda.rank = rec.r_in;
        }
    }
    Ok(())
}

fn step_backward_gate_gpu(
    phi: &mut GpuSpectralState,
    lambda: &mut LambdaBuf,
    inst: &Instruction,
    links: &[(usize, f64)],
    invert: bool,
    gradient: &mut [f64],
) -> Result<()> {
    if let Instruction::Gate { gate, targets } = inst {
        if !links.is_empty()
            && let Some(kind) = gate.pauli_generator()
        {
            let (xm, zm, ny) = generator_masks(kind, targets);
            let sum_im = {
                let mut scratch = lock_scratch(&phi.scratch);
                accum_gen_grad_device(
                    &phi.ctx,
                    &phi.kets,
                    &lambda.buf,
                    phi.num_qubits,
                    phi.rank,
                    xm,
                    zm,
                    ny,
                    &mut scratch,
                )?
            };
            for &(slot, scale) in links {
                gradient[slot] += scale * sum_im;
            }
        }
        if invert {
            let inv_g = gate.inverse();
            let mut scratch = lock_scratch(&phi.scratch);
            apply_gate_to_buffer(
                &phi.ctx,
                &mut phi.kets,
                &mut scratch,
                phi.num_qubits,
                phi.rank,
                &inv_g,
                targets,
            )?;
            apply_gate_to_buffer(
                &phi.ctx,
                &mut lambda.buf,
                &mut scratch,
                phi.num_qubits,
                lambda.rank,
                &inv_g,
                targets,
            )?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn apply_channel_recorded_gpu(
    phi: &mut GpuSpectralState,
    targets: &[usize],
    channel: &NoiseChannel,
    options: SpectralDmOptions,
    tape: &mut Vec<RecordedCompression>,
    discarded_trace: &mut f64,
    max_rank_seen: &mut usize,
    compression_steps: &mut usize,
) -> Result<()> {
    validate_channel_targets(targets, channel, phi.num_qubits)?;
    let (r_new, dropped, compressed) = match channel {
        NoiseChannel::Pauli { px, py, pz } if *px == 0.0 && *py == 0.0 && *pz == 0.0 => {
            return Ok(());
        }
        NoiseChannel::Depolarizing { p } if *p == 0.0 => return Ok(()),
        NoiseChannel::AmplitudeDamping { gamma } | NoiseChannel::PhaseDamping { gamma }
            if *gamma == 0.0 =>
        {
            return Ok(());
        }
        NoiseChannel::TwoQubitDepolarizing { p } if *p == 0.0 => return Ok(()),
        NoiseChannel::Pauli { .. }
        | NoiseChannel::Depolarizing { .. }
        | NoiseChannel::AmplitudeDamping { .. }
        | NoiseChannel::PhaseDamping { .. }
        | NoiseChannel::ThermalRelaxation { .. }
        | NoiseChannel::Custom { .. } => {
            let ops = kraus_1q(channel);
            phi.apply_1q_kraus_recorded(targets[0], &ops, options, Some(tape))?
        }
        NoiseChannel::TwoQubitDepolarizing { p } => {
            let ops = depolarizing_2q_kraus(*p);
            phi.apply_2q_kraus_recorded(targets[0], targets[1], &ops, options, Some(tape))?
        }
        NoiseChannel::Kraus2q { kraus } => {
            phi.apply_2q_kraus_recorded(targets[0], targets[1], kraus, options, Some(tape))?
        }
        NoiseChannel::Leakage { .. }
        | NoiseChannel::Seepage { .. }
        | NoiseChannel::LeakageTransport { .. }
        | NoiseChannel::QuasiStatic { .. } => unreachable!("validated above"),
    };
    *discarded_trace += dropped;
    *max_rank_seen = (*max_rank_seen).max(r_new);
    if compressed {
        *compression_steps += 1;
    }
    Ok(())
}

pub(super) fn run_spectral_dm_gradient_gpu(
    circuit: &Circuit,
    noise: Option<&NoiseModel>,
    hamiltonian: &PauliObservable,
    params: &Parameters,
    options: SpectralDmOptions,
    ctx: Arc<GpuContext>,
) -> Result<SpectralDmGradient> {
    let n = circuit.num_qubits;
    let num_inst = circuit.instructions.len();
    let mut links_by_inst: Vec<Vec<(usize, f64)>> = vec![Vec::new(); num_inst];
    for link in params.links() {
        links_by_inst[link.instruction].push((link.slot, link.scale));
    }

    let nonunitary_insts: Vec<usize> = (0..num_inst)
        .filter(|&i| {
            matches!(circuit.instructions[i], Instruction::Reset { .. })
                || noise
                    .and_then(|m| m.after_gate.get(i))
                    .is_some_and(|evs| !evs.is_empty())
        })
        .collect();
    let stride = (nonunitary_insts.len() as f64).sqrt().ceil().max(1.0) as usize;

    let mut phi = GpuSpectralState::new(Arc::clone(&ctx), n, options)?;
    let mut discarded_trace = 0.0f64;
    let mut max_rank_seen = 1usize;
    let mut compression_steps = 0usize;

    let mut tape: Vec<RecordedCompression> = Vec::new();
    let mut tape_range: Vec<(usize, usize)> = Vec::with_capacity(num_inst);
    let mut checkpoints: Vec<(usize, GpuCheckpoint)> = Vec::new();
    let mut dev_pool: Vec<GpuBuffer<f64>> = Vec::new();
    let mut nonunitary_seen = 0usize;

    for (idx, inst) in circuit.instructions.iter().enumerate() {
        let events: &[NoiseEvent] = noise
            .and_then(|m| m.after_gate.get(idx))
            .map_or(&[], Vec::as_slice);
        let is_nonunitary = matches!(inst, Instruction::Reset { .. }) || !events.is_empty();
        if is_nonunitary {
            if nonunitary_seen.is_multiple_of(stride) {
                checkpoints.push((idx, phi.snapshot_checkpoint(&mut dev_pool)?));
            }
            nonunitary_seen += 1;
        }

        let t_start = tape.len();
        match inst {
            Instruction::Gate { gate, targets } => {
                phi.apply_gate_unchecked(gate, targets)?;
                for ev in events {
                    apply_channel_recorded_gpu(
                        &mut phi,
                        &ev.qubits,
                        &ev.channel,
                        options,
                        &mut tape,
                        &mut discarded_trace,
                        &mut max_rank_seen,
                        &mut compression_steps,
                    )?;
                }
            }
            Instruction::Reset { qubit } => {
                let reset_kraus = [[[ONE, ZERO], [ZERO, ZERO]], [[ZERO, ONE], [ZERO, ZERO]]];
                let (r_new, dropped, compressed) =
                    phi.apply_1q_kraus_recorded(*qubit, &reset_kraus, options, Some(&mut tape))?;
                discarded_trace += dropped;
                max_rank_seen = max_rank_seen.max(r_new);
                if compressed {
                    compression_steps += 1;
                }
                for ev in events {
                    apply_channel_recorded_gpu(
                        &mut phi,
                        &ev.qubits,
                        &ev.channel,
                        options,
                        &mut tape,
                        &mut discarded_trace,
                        &mut max_rank_seen,
                        &mut compression_steps,
                    )?;
                }
            }
            Instruction::Barrier { .. } => {
                for ev in events {
                    apply_channel_recorded_gpu(
                        &mut phi,
                        &ev.qubits,
                        &ev.channel,
                        options,
                        &mut tape,
                        &mut discarded_trace,
                        &mut max_rank_seen,
                        &mut compression_steps,
                    )?;
                }
            }
            Instruction::Measure { .. }
            | Instruction::Conditional { .. }
            | Instruction::Region(_)
            | Instruction::Save { .. } => unreachable!("validated above"),
        }
        tape_range.push((t_start, tape.len()));
    }

    let report = SpectralDmReport {
        rank: phi.rank(),
        max_rank_seen,
        trace: phi.trace()?,
        purity: phi.purity()?,
        discarded_trace,
        compression_steps,
    };

    let (id_offset, traceless) = hamiltonian.split_identity();
    let masked: Vec<(f64, usize, usize, u32)> = traceless
        .terms()
        .iter()
        .map(|(coeff, terms)| {
            let (xm, zm, ny) = pauli_masks(terms, n)?;
            Ok((*coeff, xm, zm, ny))
        })
        .collect::<Result<_>>()?;

    let dim = 1usize << n;
    let init_cap = phi.rank().max(1);
    require_ket_slab_bytes(
        &ctx,
        n,
        init_cap,
        format!("init lambda ({n} qubits, rank={init_cap})"),
    )?;
    let mut lambda = LambdaBuf {
        buf: GpuBuffer::<f64>::alloc_zeros(ctx.device(), 2 * dim * init_cap)?,
        rank: phi.rank(),
        cap_rank: init_cap,
    };
    let traceless_value = {
        let mut scratch = lock_scratch(&phi.scratch);
        build_lambda_and_value_device(
            &ctx,
            &phi.kets,
            &mut lambda.buf,
            n,
            phi.rank(),
            &masked,
            &mut scratch,
        )?
    };
    let value = id_offset * report.trace + traceless_value;

    let mut gradient = vec![0.0f64; params.num_slots()];
    let earliest = match params.links().iter().map(|l| l.instruction).min() {
        Some(e) => e,
        None => {
            return Ok(SpectralDmGradient {
                value,
                gradient,
                report,
            });
        }
    };

    let last_nonunitary = nonunitary_insts.last().copied();
    if checkpoints.is_empty() || last_nonunitary.is_some_and(|last_nu| earliest > last_nu) {
        for idx in (earliest..num_inst).rev() {
            step_backward_gate_gpu(
                &mut phi,
                &mut lambda,
                &circuit.instructions[idx],
                &links_by_inst[idx],
                idx > earliest,
                &mut gradient,
            )?;
        }
        return Ok(SpectralDmGradient {
            value,
            gradient,
            report,
        });
    }

    let num_segs = checkpoints.len();
    let mut seg_starts: Vec<usize> = checkpoints.iter().map(|&(i, _)| i).collect();
    seg_starts.push(num_inst);
    let first_cp_idx = checkpoints[0].0;

    for seg in (0..num_segs).rev() {
        let s_start = seg_starts[seg];
        let s_end = seg_starts[seg + 1];
        if s_end <= earliest {
            break;
        }

        if seg > 0 || earliest >= first_cp_idx {
            let (_, cp_snap) = checkpoints.pop().expect("checkpoint exists for segment");
            phi.restore_checkpoint_owned(cp_snap, options.max_rank, &mut dev_pool)?;
        } else {
            phi.restore_checkpoint_ref(&checkpoints[0].1, options.max_rank)?;
        }

        let mut post_gate_snaps: Vec<(usize, GpuCheckpoint)> = Vec::new();
        for (idx, inst) in circuit.instructions[s_start..s_end].iter().enumerate() {
            let abs_idx = s_start + idx;
            let (t0, t1) = tape_range[abs_idx];
            if let Instruction::Gate { gate, targets } = inst {
                phi.apply_gate_unchecked(gate, targets)?;
            }
            if t0 < t1 {
                post_gate_snaps.push((abs_idx, phi.snapshot_checkpoint(&mut dev_pool)?));
                for rec in &tape[t0..t1] {
                    replay_compression_forward_gpu(&mut phi, rec, options.max_rank)?;
                }
            }
        }

        let stop = s_start.max(earliest);
        for abs_idx in (stop..s_end).rev() {
            let (t0, t1) = tape_range[abs_idx];
            if t0 < t1 {
                {
                    let mut scratch = lock_scratch(&phi.scratch);
                    for rec in tape[t0..t1].iter().rev() {
                        backprop_compression_gpu(
                            &ctx,
                            &mut lambda,
                            n,
                            rec,
                            options.max_rank,
                            &mut scratch,
                        )?;
                    }
                }
                let (snap_idx, snap) = post_gate_snaps
                    .pop()
                    .expect("non-unitary snapshot recorded during replay");
                debug_assert_eq!(snap_idx, abs_idx);
                phi.restore_checkpoint_owned(snap, options.max_rank, &mut dev_pool)?;
            }

            step_backward_gate_gpu(
                &mut phi,
                &mut lambda,
                &circuit.instructions[abs_idx],
                &links_by_inst[abs_idx],
                abs_idx > earliest,
                &mut gradient,
            )?;
        }
    }

    if earliest < first_cp_idx {
        let (_, cp0) = checkpoints.pop().expect("checkpoint 0 retained for prefix");
        phi.restore_checkpoint_owned(cp0, options.max_rank, &mut dev_pool)?;
        for abs_idx in (earliest..first_cp_idx).rev() {
            step_backward_gate_gpu(
                &mut phi,
                &mut lambda,
                &circuit.instructions[abs_idx],
                &links_by_inst[abs_idx],
                abs_idx > earliest,
                &mut gradient,
            )?;
        }
    }

    Ok(SpectralDmGradient {
        value,
        gradient,
        report,
    })
}
