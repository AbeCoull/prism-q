//! [`Backend`] and [`Sealed`] trait implementations for [`MpoBackend`].

use std::f64::consts::{FRAC_1_SQRT_2, SQRT_2};

use num_complex::Complex64;
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::backend::{
    Backend, BasisSamples, NORM_CLAMP_MIN, dense_probability_len, reduced_density,
    reserve_dense_output, schmidt,
};
use crate::circuit::Instruction;
use crate::error::{PrismError, Result};
use crate::limits::ResolvedLimits;
use crate::metadata::{BondReport, Exactness, ResolvedBackend};
use crate::pauli::PauliTerm;

use ptm::RESET_PTM_1Q;

use super::*;

impl crate::backend::sealed::Sealed for MpoBackend {
    fn limits(&self) -> ResolvedLimits {
        self.limits
    }

    fn capabilities(&self) -> crate::backend::BackendCapabilities {
        crate::backend::BackendCapabilities {
            native_sampling: true,
            pauli_expectation: true,
            ..crate::backend::BackendCapabilities::DEFAULT
        }
    }
}

impl Backend for MpoBackend {
    fn name(&self) -> &'static str {
        "mpo"
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn resolved(&self) -> ResolvedBackend {
        ResolvedBackend::Mpo
    }

    fn exactness(&self) -> Exactness {
        if self.truncation_discarded <= EXACT_DISCARD_BOUND {
            Exactness::Exact
        } else {
            Exactness::Approximate {
                fidelity_lower_bound: None,
            }
        }
    }

    fn bond_report(&self) -> Option<BondReport> {
        Some(BondReport {
            peak: self.bond_high_water,
            cap: self.max_bond_dim,
        })
    }

    fn init(&mut self, num_qubits: usize, num_classical_bits: usize) -> Result<()> {
        self.limits.validate()?;
        self.num_qubits = num_qubits;
        self.truncation_discarded = 0.0;
        self.center_range = (num_qubits > 0).then_some((0, 0));
        self.bond_high_water = 1;
        #[cfg(test)]
        {
            self.svd_count = 0;
            self.center_steps = 0;
        }
        crate::backend::init_classical_bits(&mut self.classical_bits, num_classical_bits);
        self.sites = (0..num_qubits).map(|_| MpoSite::new_zero_state()).collect();
        self.logical_to_site = (0..num_qubits).collect();
        self.site_to_logical = (0..num_qubits).collect();
        self.fresh_zero = true;
        Ok(())
    }

    fn apply(&mut self, instruction: &Instruction) -> Result<()> {
        self.fresh_zero = false;
        match instruction {
            Instruction::Gate { gate, targets } => self.dispatch_gate(gate, targets),
            Instruction::Reset { qubit } => self.reset(*qubit),
            Instruction::Barrier { .. } => Ok(()),
            Instruction::Measure {
                qubit,
                classical_bit,
            } => self.apply_measure(*qubit, *classical_bit),
            Instruction::Conditional {
                condition,
                gate,
                targets,
            } => {
                if condition.evaluate(&self.classical_bits) {
                    self.dispatch_gate(gate, targets)?;
                }
                Ok(())
            }
            Instruction::Save { label, .. } => Err(crate::backend::save_not_applied("Mpo", label)),
            Instruction::Region(_) => Err(PrismError::IncompatibleBackend {
                backend: "Mpo".into(),
                reason: "guarded dynamic regions are not supported on the MPO mixture".into(),
            }),
        }
    }

    fn apply_instructions(&mut self, instructions: &[Instruction]) -> Result<()> {
        if self.fresh_zero
            && let Some(order) =
                crate::circuit::reorder::recover_1d_order(self.num_qubits, instructions, None)
        {
            self.logical_to_site = order.old_to_new;
            self.site_to_logical = order.new_to_old;
        }
        self.fresh_zero = false;
        with_narrow_pool(|| {
            for inst in instructions {
                self.apply(inst)?;
            }
            Ok(())
        })
    }

    fn reset(&mut self, qubit: usize) -> Result<()> {
        let site = self.site_for_logical(qubit);
        self.mark_site_dirty(site);
        self.apply_1q_ptm(site, &RESET_PTM_1Q);
        Ok(())
    }

    fn classical_results(&self) -> &[bool] {
        &self.classical_bits
    }

    fn set_classical_bit(&mut self, bit: usize, value: bool) -> Result<()> {
        self.classical_bits[bit] = value;
        Ok(())
    }

    fn probabilities(&self) -> Result<Vec<f64>> {
        let dim = dense_probability_len(self.name(), self.num_qubits, &self.limits)?;
        let mut probs = Vec::new();
        reserve_dense_output(&mut probs, dim, self.name(), "probabilities")?;
        probs.resize(dim, 0.0);
        if self.num_qubits == 0 {
            probs[0] = 1.0;
            return Ok(probs);
        }
        self.expand_probabilities_rec(0, &[1.0], 0, &mut probs);
        let sum: f64 = probs.iter().map(|&p| p.max(0.0)).sum();
        if sum > NORM_CLAMP_MIN {
            let inv = 1.0 / sum;
            for p in &mut probs {
                *p = p.max(0.0) * inv;
            }
        }
        Ok(probs)
    }

    fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    fn pauli_expectations(&self, observables: &[Vec<PauliTerm>]) -> Result<Vec<f64>> {
        for obs in observables {
            crate::observable::validate_observable(obs, self.num_qubits)?;
        }
        if observables.is_empty() {
            return Ok(Vec::new());
        }
        if self.num_qubits == 0 {
            return Ok(vec![1.0; observables.len()]);
        }
        let (left, right) = self.trace_environments();
        let tr = self.trace_from_right(&right);
        let inv_tr = if tr.abs() > NORM_CLAMP_MIN {
            1.0 / tr
        } else {
            0.0
        };

        let mut site_paulis = vec![0usize; self.num_qubits];
        let mut cur = Vec::new();
        let mut next = Vec::new();
        let mut out = Vec::with_capacity(observables.len());

        for obs in observables {
            if obs.is_empty() {
                out.push(tr * inv_tr);
                continue;
            }
            if obs.len() == 1 {
                let site_idx = self.site_for_logical(obs[0].qubit);
                let p = pauli_axis_index(obs[0].axis);
                let site = &self.sites[site_idx];
                let bl = site.bond_left;
                let br = site.bond_right;
                let l = &left[site_idx];
                let r = &right[site_idx];
                let mut val = 0.0;
                for (alpha, &lv) in l.iter().enumerate().take(bl) {
                    let row =
                        &site.data[alpha * (4 * br) + p * br..alpha * (4 * br) + (p + 1) * br];
                    let dot: f64 = row.iter().zip(r).map(|(&w, &rv)| w * rv).sum();
                    val += lv * dot;
                }
                out.push(val * SQRT_2 * inv_tr);
                continue;
            }

            let mut lo = usize::MAX;
            let mut hi = 0usize;
            for term in obs {
                let site_idx = self.site_for_logical(term.qubit);
                site_paulis[site_idx] = pauli_axis_index(term.axis);
                lo = lo.min(site_idx);
                hi = hi.max(site_idx);
            }

            cur.clear();
            cur.extend_from_slice(&left[lo]);
            for (k, &p) in site_paulis.iter().enumerate().take(hi).skip(lo) {
                let site = &self.sites[k];
                let bl = site.bond_left;
                let br = site.bond_right;
                next.clear();
                next.resize(br, 0.0);
                for (alpha, &va) in cur.iter().enumerate().take(bl) {
                    let row =
                        &site.data[alpha * (4 * br) + p * br..alpha * (4 * br) + (p + 1) * br];
                    let scaled = va * SQRT_2;
                    for (dst, &w) in next.iter_mut().zip(row) {
                        *dst += scaled * w;
                    }
                }
                std::mem::swap(&mut cur, &mut next);
            }

            let hi_site = &self.sites[hi];
            let bl = hi_site.bond_left;
            let br = hi_site.bond_right;
            let p_hi = site_paulis[hi];
            let r = &right[hi];
            let mut val = 0.0;
            for (alpha, &va) in cur.iter().enumerate().take(bl) {
                let row =
                    &hi_site.data[alpha * (4 * br) + p_hi * br..alpha * (4 * br) + (p_hi + 1) * br];
                let dot: f64 = row.iter().zip(r).map(|(&w, &rv)| w * rv).sum();
                val += va * dot;
            }
            out.push(val * SQRT_2 * inv_tr);

            for term in obs {
                site_paulis[self.site_for_logical(term.qubit)] = 0;
            }
        }
        Ok(out)
    }

    fn reduced_density_matrix(&mut self, subsystem: &[usize]) -> Result<Vec<Complex64>> {
        schmidt::validate_qubit_set(subsystem, self.num_qubits)?;
        let k = subsystem.len();
        let dim = reduced_density::reduced_density_side(self.name(), k, &self.limits)?;
        let (left, right) = self.trace_environments();
        let tr = self.trace_from_right(&right);
        let inv_tr = if tr.abs() > NORM_CLAMP_MIN {
            1.0 / tr
        } else {
            0.0
        };
        let scale = inv_tr / (dim as f64);

        let mut ordered: Vec<(usize, usize)> = subsystem
            .iter()
            .enumerate()
            .map(|(sub_pos, &q)| (self.site_for_logical(q), sub_pos))
            .collect();
        ordered.sort_unstable_by_key(|&(site, _)| site);

        let lo = ordered[0].0;
        let hi = ordered[k - 1].0;
        let total_strings = 1usize << (2 * k);

        let mut cur = left[lo].clone();
        let mut next = Vec::new();
        let mut num_vecs = 1usize;
        let mut sub_idx = 0usize;

        for s in lo..hi {
            let site = &self.sites[s];
            let bl = site.bond_left;
            let br = site.bond_right;
            if ordered[sub_idx].0 == s {
                let next_vecs = num_vecs * 4;
                next.clear();
                next.resize(next_vecs * br, 0.0);
                for v_idx in 0..num_vecs {
                    let src = &cur[v_idx * bl..(v_idx + 1) * bl];
                    for p in 0..4 {
                        let dst = &mut next[(v_idx * 4 + p) * br..(v_idx * 4 + p + 1) * br];
                        for (alpha, &va) in src.iter().enumerate() {
                            let scaled = va * SQRT_2;
                            let row = &site.data
                                [alpha * (4 * br) + p * br..alpha * (4 * br) + (p + 1) * br];
                            for (d, &w) in dst.iter_mut().zip(row) {
                                *d += scaled * w;
                            }
                        }
                    }
                }
                num_vecs = next_vecs;
                sub_idx += 1;
            } else {
                next.clear();
                next.resize(num_vecs * br, 0.0);
                for v_idx in 0..num_vecs {
                    let src = &cur[v_idx * bl..(v_idx + 1) * bl];
                    let dst = &mut next[v_idx * br..(v_idx + 1) * br];
                    for (alpha, &va) in src.iter().enumerate() {
                        let scaled = va * SQRT_2;
                        let row = &site.data[alpha * (4 * br)..alpha * (4 * br) + br];
                        for (d, &w) in dst.iter_mut().zip(row) {
                            *d += scaled * w;
                        }
                    }
                }
            }
            std::mem::swap(&mut cur, &mut next);
        }

        let hi_site = &self.sites[hi];
        let bl = hi_site.bond_left;
        let br = hi_site.bond_right;
        let r_env = &right[hi];
        let mut tail = vec![0.0f64; 4 * bl];
        for alpha in 0..bl {
            let base = alpha * (4 * br);
            for p in 0..4 {
                let row = &hi_site.data[base + p * br..base + (p + 1) * br];
                let dot: f64 = row.iter().zip(r_env).map(|(&w, &r)| w * r).sum();
                tail[p * bl + alpha] = dot * SQRT_2 * scale;
            }
        }

        // Fast Pauli-to-computational transform in O(4^k * k):
        // first axis (stride 1) reads real coefficients directly into complex entries.
        let mut buf = vec![Complex64::new(0.0, 0.0); total_strings];
        for v_idx in 0..num_vecs {
            let src = &cur[v_idx * bl..(v_idx + 1) * bl];
            let mut c = [0.0f64; 4];
            for (p, cp) in c.iter_mut().enumerate() {
                let t = &tail[p * bl..(p + 1) * bl];
                *cp = src.iter().zip(t).map(|(&a, &b)| a * b).sum();
            }
            let out = &mut buf[v_idx * 4..(v_idx + 1) * 4];
            out[0] = Complex64::new(c[0] + c[3], 0.0);
            out[1] = Complex64::new(c[1], -c[2]);
            out[2] = Complex64::new(c[1], c[2]);
            out[3] = Complex64::new(c[0] - c[3], 0.0);
        }

        let mut stride = 4usize;
        for _ in 1..k {
            let step = stride * 4;
            for block in buf.chunks_exact_mut(step) {
                for offset in 0..stride {
                    let a0 = block[offset];
                    let a1 = block[stride + offset];
                    let a2 = block[2 * stride + offset];
                    let a3 = block[3 * stride + offset];
                    block[offset] = a0 + a3;
                    block[stride + offset] = Complex64::new(a1.re + a2.im, a1.im - a2.re);
                    block[2 * stride + offset] = Complex64::new(a1.re - a2.im, a1.im + a2.re);
                    block[3 * stride + offset] = a0 - a3;
                }
            }
            stride = step;
        }

        let mut rho = vec![Complex64::new(0.0, 0.0); dim * dim];
        for (idx, &val) in buf.iter().enumerate() {
            let mut r = 0usize;
            let mut c = 0usize;
            for (m, &(_, sub_pos)) in ordered.iter().enumerate() {
                let digit = (idx >> (2 * (k - 1 - m))) & 3;
                let bit = 1usize << sub_pos;
                if (digit & 2) != 0 {
                    r |= bit;
                }
                if (digit & 1) != 0 {
                    c |= bit;
                }
            }
            rho[r * dim + c] = val;
        }

        reduced_density::normalize_trace(&mut rho, dim);
        Ok(rho)
    }

    /// Conditional Born sampling over the MPO diagonal using site-outer, shot-batch
    /// inner BLAS-3 `gemm_nn_f64_seq` over contiguous `[B, bl]` state matrices,
    /// parallelized across batches while preserving bit-exact per-shot `(seed, shot)`
    /// ChaCha8 substream determinism.
    fn sample_basis_states(&mut self, num_shots: usize, seed: u64) -> Result<BasisSamples> {
        let n = self.num_qubits;
        let mut samples = BasisSamples::new(num_shots, n);
        if n == 0 || num_shots == 0 {
            return Ok(samples);
        }
        let (_, right) = self.trace_environments();
        let max_bond = self.current_max_bond_dim();

        // Precompute compact [bl, 2 * br] diagonal transfer matrices per site once:
        // columns 0..br hold (A_I + A_Z)/sqrt(2), columns br..2*br hold (A_I - A_Z)/sqrt(2).
        let diag_sites: Vec<(usize, usize, Vec<f64>)> = self
            .sites
            .iter()
            .map(|site| {
                let bl = site.bond_left;
                let br = site.bond_right;
                let width = 2 * br;
                let mut mat = vec![0.0f64; bl * width];
                for alpha in 0..bl {
                    let src_base = alpha * (4 * br);
                    let r0 = &site.data[src_base..src_base + br];
                    let r3 = &site.data[src_base + 3 * br..src_base + 4 * br];
                    let dst_base = alpha * width;
                    let (d0, d1) = mat[dst_base..dst_base + width].split_at_mut(br);
                    for beta in 0..br {
                        let a0 = r0[beta];
                        let a3 = r3[beta];
                        d0[beta] = FRAC_1_SQRT_2 * (a0 + a3);
                        d1[beta] = FRAC_1_SQRT_2 * (a0 - a3);
                    }
                }
                (bl, br, mat)
            })
            .collect();

        let batch_size = crate::backend::mps::sampling_batch_size(num_shots, max_bond);
        let words_per_shot = samples.words_per_shot();
        let batch_words_len = batch_size * words_per_shot;

        let sample_batch = |batch_idx: usize,
                            batch_words: &mut [u64],
                            left: &mut Vec<f64>,
                            next_left: &mut Vec<f64>,
                            w: &mut Vec<f64>,
                            rngs: &mut Vec<ChaCha8Rng>| {
            let b_len = batch_words.len() / words_per_shot;
            let batch_start = batch_idx * batch_size;
            rngs.clear();
            for r in 0..b_len {
                let mut rng = ChaCha8Rng::seed_from_u64(seed);
                rng.set_stream((batch_start + r) as u64 + 2);
                rngs.push(rng);
            }
            left.resize(b_len, 1.0);
            left[..b_len].fill(1.0);

            for (site_idx, (bl, br, diag_mat)) in diag_sites.iter().enumerate() {
                let bl = *bl;
                let br = *br;
                let width = 2 * br;
                w.resize(b_len * width, 0.0);
                crate::backend::gemm::gemm_nn_f64_seq(
                    &mut w[..b_len * width],
                    &left[..b_len * bl],
                    diag_mat,
                    b_len,
                    bl,
                    width,
                );
                next_left.resize(b_len * br, 0.0);
                let r_env = &right[site_idx];
                let qubit = self.logical_for_site(site_idx);
                let q_word = qubit / 64;
                let q_mask = 1u64 << (qubit % 64);

                for (r, rng) in rngs.iter_mut().enumerate().take(b_len) {
                    let w_row = &w[r * width..(r + 1) * width];
                    let w0 = &w_row[..br];
                    let w1 = &w_row[br..width];
                    let p0 = w0
                        .iter()
                        .zip(r_env)
                        .map(|(&a, &b)| a * b)
                        .sum::<f64>()
                        .max(0.0);
                    let p1 = w1
                        .iter()
                        .zip(r_env)
                        .map(|(&a, &b)| a * b)
                        .sum::<f64>()
                        .max(0.0);
                    let total = p0 + p1;
                    let prob_one = if total > 0.0 {
                        (p1 / total).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let outcome = usize::from(rng.random::<f64>() < prob_one);
                    if outcome == 1 {
                        batch_words[r * words_per_shot + q_word] |= q_mask;
                    }
                    let chosen_p = if outcome == 0 { p0 } else { p1 };
                    let inv_p = 1.0 / chosen_p.max(NORM_CLAMP_MIN);
                    let src = if outcome == 0 { w0 } else { w1 };
                    let dst = &mut next_left[r * br..(r + 1) * br];
                    for (d, &val) in dst.iter_mut().zip(src) {
                        *d = val * inv_p;
                    }
                }
                std::mem::swap(left, next_left);
            }
        };

        #[cfg(feature = "parallel")]
        if num_shots >= MIN_SHOTS_FOR_PAR && num_shots > batch_size {
            samples
                .words_mut()
                .par_chunks_mut(batch_words_len)
                .enumerate()
                .for_each_init(
                    || {
                        (
                            Vec::with_capacity(batch_size * max_bond),
                            Vec::with_capacity(batch_size * max_bond),
                            Vec::with_capacity(batch_size * 2 * max_bond),
                            Vec::with_capacity(batch_size),
                        )
                    },
                    |(left, next_left, w, rngs), (batch_idx, batch_words)| {
                        sample_batch(batch_idx, batch_words, left, next_left, w, rngs);
                    },
                );
            return Ok(samples);
        }

        let mut left = Vec::with_capacity(batch_size * max_bond);
        let mut next_left = Vec::with_capacity(batch_size * max_bond);
        let mut w = Vec::with_capacity(batch_size * 2 * max_bond);
        let mut rngs = Vec::with_capacity(batch_size);
        for (batch_idx, batch_words) in samples.words_mut().chunks_mut(batch_words_len).enumerate()
        {
            sample_batch(
                batch_idx,
                batch_words,
                &mut left,
                &mut next_left,
                &mut w,
                &mut rngs,
            );
        }
        Ok(samples)
    }

    fn export_statevector(&self) -> Result<Vec<Complex64>> {
        Err(PrismError::BackendUnsupported {
            backend: self.name().into(),
            operation: "statevector export of a mixed state".into(),
        })
    }

    fn schmidt_values(&mut self, _subsystem: &[usize]) -> Result<Vec<f64>> {
        Err(PrismError::BackendUnsupported {
            backend: self.name().into(),
            operation: "Schmidt values of a mixed state".into(),
        })
    }
}
