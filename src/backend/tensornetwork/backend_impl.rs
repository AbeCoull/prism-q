//! [`Backend`] and [`Sealed`] trait implementations for [`TensorNetworkBackend`].

use num_complex::Complex64;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use smallvec::SmallVec;

use crate::backend::{Backend, BasisSamples, dense_statevector_len, simd, tensor_probability_len};
use crate::circuit::Instruction;
use crate::error::Result;
use crate::pauli::{PauliAxis, PauliTerm};

#[cfg(feature = "parallel")]
use crate::backend::MIN_PAR_ELEMS;

use super::expectation::{observable_axes, pauli_matrix_data, pauli_tensor, sorted_support};
use super::fuse::{compact_tensors, double_ket_owned, plan_compacted_doubled};
use super::plan::{ContractionPlan, greedy_contract};
use super::slice::contract_within_with_pool;
use super::tensor::{BufferPool, Tensor, transpose};
use crate::hash::FxHashMap;

use super::*;

impl crate::backend::sealed::Sealed for TensorNetworkBackend {
    fn limits(&self) -> crate::limits::ResolvedLimits {
        self.limits
    }

    fn capabilities(&self) -> crate::backend::BackendCapabilities {
        crate::backend::BackendCapabilities {
            fused_gates: true,
            two_qubit_kraus: true,
            native_sampling: true,
            pauli_expectation: true,
            ..crate::backend::BackendCapabilities::DEFAULT
        }
    }

    fn backend_ref(&self) -> crate::backend::BackendRef<'_> {
        crate::backend::BackendRef::TensorNetwork(self)
    }

    fn uses_statevector_batching(&self) -> bool {
        false
    }
}

impl Backend for TensorNetworkBackend {
    fn name(&self) -> &'static str {
        "tensornetwork"
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn resolved(&self) -> crate::metadata::ResolvedBackend {
        crate::metadata::ResolvedBackend::TensorNetwork
    }

    /// `Exact` without a tolerance, whatever the contraction did, since every
    /// other route to the cap preserves the value. A tolerance reports
    /// `Approximate` whether or not this run cut anything, since the route
    /// could have.
    ///
    /// The bound is 1 minus [`TensorNetworkBackend::truncation_discarded`]: the
    /// relative discarded weights summed over the cuts of the worst single
    /// query, one shot, one observable or one export, rather than over every
    /// query the run answered. It is a first-order truncation estimate, not a
    /// certificate. Errors compound across cuts, and summing the weights
    /// understates the compounded error, since the strict bound on the
    /// infidelity is the square of the summed square roots. The two agree only
    /// when a single cut truncates. A doubled contraction, which
    /// `pauli_expectations` and both reduced density matrix methods run, cuts
    /// in the doubled space, so what the bound describes there is the
    /// quadratic form rather than the state. A truncated
    /// `reduced_density_matrix` is made Hermitian again by averaging it with
    /// its conjugate transpose; positivity is not restored.
    fn exactness(&self) -> crate::metadata::Exactness {
        if self.tci.is_some() {
            return crate::metadata::Exactness::Approximate {
                fidelity_lower_bound: self
                    .tci_fidelity_bound
                    .get()
                    .or_else(|| Some((1.0 - self.truncation_discarded()).max(0.0))),
            };
        }
        match self.tolerance {
            Some(tolerance) if tolerance > 0.0 => crate::metadata::Exactness::Approximate {
                fidelity_lower_bound: Some((1.0 - self.truncation_discarded()).max(0.0)),
            },
            _ => crate::metadata::Exactness::Exact,
        }
    }

    fn init(&mut self, num_qubits: usize, num_classical_bits: usize) -> Result<()> {
        self.num_qubits = num_qubits;
        self.tensors = Vec::new();
        self.next_leg = 0;
        self.is_unitary = vec![true; num_qubits];
        self.run_discarded = 0.0;
        self.query_discarded.set(0.0);
        self.worst_query_discarded.set(0.0);
        self.tci_fidelity_bound.set(None);
        crate::backend::init_classical_bits(&mut self.classical_bits, num_classical_bits);

        self.output_legs = Vec::with_capacity(num_qubits);
        for _ in 0..num_qubits {
            let leg = self.fresh_leg();
            self.output_legs.push(leg);
            self.tensors.push(Tensor {
                data: vec![Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
                shape: SmallVec::from_buf_and_len([2, 0, 0, 0, 0, 0], 1),
                legs: SmallVec::from_buf_and_len([leg, 0, 0, 0, 0, 0], 1),
            });
        }

        Ok(())
    }

    fn apply(&mut self, instruction: &Instruction) -> Result<()> {
        match instruction {
            Instruction::Gate { gate, targets } => self.dispatch_gate(gate, targets)?,
            Instruction::Measure {
                qubit,
                classical_bit,
            } => {
                let outcome = self.collapse_qubit(*qubit, false)?;
                self.classical_bits[*classical_bit] = outcome;
            }
            Instruction::Reset { qubit } => {
                self.apply_reset(*qubit)?;
            }
            Instruction::Barrier { .. } => {}
            Instruction::Save { label, .. } => {
                return Err(crate::backend::save_not_applied("TensorNetwork", label));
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

    fn reset(&mut self, qubit: usize) -> Result<()> {
        self.apply_reset(qubit)
    }

    fn apply_1q_matrix(&mut self, qubit: usize, matrix: &[[Complex64; 2]; 2]) -> Result<()> {
        self.append_matrix(&[qubit], matrix.as_flattened().to_vec());
        self.is_unitary[qubit] = false;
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
        tensor_probability_len(self.name(), self.num_qubits, &self.limits)?;
        let amplitudes = self.contract_to_statevector()?;
        let norm_sq = crate::backend::state_norm_sqr(&amplitudes);
        let scale = if norm_sq > crate::backend::NORM_CLAMP_MIN && norm_sq.is_finite() {
            1.0 / norm_sq
        } else {
            1.0
        };
        let mut probs = vec![0.0_f64; amplitudes.len()];
        #[cfg(feature = "parallel")]
        if amplitudes.len() >= MIN_PAR_ELEMS {
            if scale == 1.0 {
                amplitudes
                    .par_chunks(MIN_PAR_ELEMS)
                    .zip(probs.par_chunks_mut(MIN_PAR_ELEMS))
                    .for_each(|(src, dst)| simd::norm_sqr_to_slice(src, dst));
            } else {
                amplitudes
                    .par_chunks(MIN_PAR_ELEMS)
                    .zip(probs.par_chunks_mut(MIN_PAR_ELEMS))
                    .for_each(|(src, dst)| simd::norm_sqr_to_slice_scaled(src, dst, scale));
            }
            return Ok(probs);
        }
        if scale == 1.0 {
            simd::norm_sqr_to_slice(&amplitudes, &mut probs);
        } else {
            simd::norm_sqr_to_slice_scaled(&amplitudes, &mut probs, scale);
        }
        Ok(probs)
    }

    /// Draw shots from the dense distribution below the ceiling and from the
    /// qubit-by-qubit conditional sweep past it.
    ///
    /// One full-distribution contraction plus a draw per shot undercuts the
    /// per-shot sweep by a measured 66x at 16 qubits and 32 shots on the
    /// chain shape, so the dense arm answers wherever `probabilities()` can;
    /// the sweep is the route that exists past that ceiling.
    fn sample_basis_states(&mut self, num_shots: usize, seed: u64) -> Result<BasisSamples> {
        let n = self.num_qubits;
        if n == 0 || num_shots == 0 {
            return Ok(BasisSamples::new(num_shots, n));
        }

        if tensor_probability_len(self.name(), n, &self.limits).is_ok()
            && dense_statevector_len(self.name(), "contraction", n, &self.limits).is_ok()
        {
            use rand::RngExt;

            let mut samples = BasisSamples::new(num_shots, n);
            let cdf = crate::backend::sampling::build_cdf(&self.probabilities()?);
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            for shot in 0..num_shots {
                let r = rng.random::<f64>();
                samples.set_index(shot, crate::backend::sampling::sample_from_cdf(&cdf, r));
            }
            return Ok(samples);
        }

        if let Some(tci) = self.tci
            && num_shots >= super::tci::TCI_MIN_SHOTS
        {
            let (samples, report) = super::tci::sample_tci(self, tci, num_shots, seed)?;
            self.tci_fidelity_bound
                .set(Some(report.fidelity_lower_bound));
            return Ok(samples);
        }

        self.sample_native(num_shots, seed)
    }

    fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// Contracts the network against its conjugate with every other qubit's
    /// output leg closed, so the cost is set by the doubled network's treewidth
    /// rather than by `2^n`.
    ///
    /// # Panics
    ///
    /// If `qubit` is outside the register.
    fn reduced_density_matrix_1q(&self, qubit: usize) -> Result<[[Complex64; 2]; 2]> {
        let rho = self.marginal_1q_compacted(qubit);
        self.close_query();
        rho
    }

    /// One doubled contraction with the subsystem's ket and bra legs open, so
    /// the cost follows the doubled network's treewidth, widened by those open
    /// legs, rather than `2^n`.
    fn reduced_density_matrix(&mut self, subsystem: &[usize]) -> Result<Vec<Complex64>> {
        crate::backend::schmidt::validate_qubit_set(subsystem, self.num_qubits)?;
        let k = subsystem.len();
        let dim =
            crate::backend::reduced_density::reduced_density_side(self.name(), k, &self.limits)?;

        let rho = self.contract_compacted_partial_trace(subsystem, "reduced density matrix")?;
        self.book_truncation();
        self.close_query();
        debug_assert_eq!(rho.rank(), 2 * k);

        // Row major with the last axis lowest, so `subsystem[0]` takes the last
        // ket axis and the last bra axis: ket legs carry the row index.
        let kets = subsystem.iter().rev().map(|&q| self.output_legs[q]);
        let bras = kets.clone().map(|leg| leg + self.next_leg);
        let perm: SmallVec<[usize; 6]> = kets
            .chain(bras)
            .map(|target| {
                rho.legs
                    .iter()
                    .position(|&leg| leg == target)
                    .expect("partial trace leaves every kept leg open on the result")
            })
            .collect();
        let mut data = if perm.iter().enumerate().any(|(i, &p)| i != p) {
            transpose(&rho, &perm).data
        } else {
            rho.data
        };

        if self.tolerance.is_some_and(|tolerance| tolerance > 0.0) {
            for t in 0..dim {
                data[t * dim + t].im = 0.0;
                for tp in t + 1..dim {
                    let mean = 0.5 * (data[t * dim + tp] + data[tp * dim + t].conj());
                    data[t * dim + tp] = mean;
                    data[tp * dim + t] = mean.conj();
                }
            }
        }
        crate::backend::reduced_density::normalize_trace(&mut data, dim);
        Ok(data)
    }

    /// Contracts `<psi|P|psi>` directly, so no `2^n` vector is built and the
    /// dense query ceiling does not apply.
    ///
    /// # Errors
    ///
    /// [`PrismError::InvalidQubit`](crate::PrismError::InvalidQubit) for a factor
    /// outside the register, and
    /// [`PrismError::InvalidParameter`](crate::PrismError::InvalidParameter) for two
    /// factors on one qubit.
    fn pauli_expectations(&self, observables: &[Vec<PauliTerm>]) -> Result<Vec<f64>> {
        if observables.is_empty() {
            return Ok(Vec::new());
        }
        let mut axes: Vec<Option<PauliAxis>> = vec![None; self.num_qubits];
        let mut supports: Vec<SmallVec<[usize; 8]>> = Vec::with_capacity(observables.len());
        for observable in observables {
            observable_axes(observable, &mut axes, "tensor-network")?;
            supports.push(sorted_support(observable));
        }

        axes.fill(None);
        let (norm_sq, norm_discarded) = if self.is_unitary.iter().all(|&u| u) {
            (1.0, 0.0)
        } else {
            let norm_sq = self.contract_pauli_sandwich(&axes)?;
            (norm_sq, self.query_discarded.replace(0.0))
        };

        struct SupportTemplate {
            network: Vec<Tensor>,
            support: SmallVec<[usize; 8]>,
            pauli_start: usize,
            plan: Option<ContractionPlan>,
        }

        let limits = self.contraction_limits();
        let mut templates: Vec<SupportTemplate> = Vec::new();
        let mut support_index: FxHashMap<SmallVec<[usize; 8]>, usize> = FxHashMap::default();
        let mut obs_template: Vec<usize> = Vec::with_capacity(observables.len());

        for support in supports {
            if let Some(&idx) = support_index.get(&support) {
                obs_template.push(idx);
                continue;
            }
            let (mut ket, bra_legs) =
                self.extract_ket_cone(|q| support.binary_search(&q).is_ok(), false);
            let (network, pauli_start, plan) = if ket.is_empty() {
                (Vec::new(), 0, None)
            } else {
                let append_paulis = |net: &mut Vec<Tensor>| {
                    for &q in &support {
                        let ket_leg = self.output_legs[q];
                        net.push(pauli_tensor(None, ket_leg + self.next_leg, ket_leg));
                    }
                };
                if self.tolerance.is_none() {
                    let (net, start, plan) =
                        plan_compacted_doubled(ket, &bra_legs, append_paulis, None);
                    (net, start, Some(plan))
                } else {
                    compact_tensors(&mut ket, true);
                    let mut net = double_ket_owned(ket, &bra_legs);
                    let start = net.len();
                    append_paulis(&mut net);
                    (net, start, None)
                }
            };
            let idx = templates.len();
            templates.push(SupportTemplate {
                network,
                support: support.clone(),
                pauli_start,
                plan,
            });
            support_index.insert(support, idx);
            obs_template.push(idx);
        }

        let build_network = |tpl: &SupportTemplate, observable: &[PauliTerm]| -> Vec<Tensor> {
            let mut net = tpl.network.clone();
            if !net.is_empty() {
                for term in observable {
                    let pos = tpl
                        .support
                        .binary_search(&term.qubit)
                        .expect("observable qubit is in its support");
                    net[tpl.pauli_start + pos].data = pauli_matrix_data(Some(term.axis));
                }
            }
            net
        };

        #[cfg(feature = "parallel")]
        if observables.len() >= 2
            && self.tolerance.is_none()
            && templates.iter().all(|tpl| {
                tpl.plan.as_ref().is_none_or(|p| {
                    p.peak <= limits.peak_cap && p.peak < crate::backend::gemm::MIN_FAER_GEMM_WORK
                })
            })
        {
            let max_peak = templates
                .iter()
                .filter_map(|tpl| tpl.plan.as_ref().map(|p| p.peak))
                .max()
                .unwrap_or(0);
            let workers = rayon::current_num_threads().min(observables.len());
            if max_peak.saturating_mul(workers) <= limits.peak_cap {
                let backend_name = self.name();
                let values: Result<Vec<f64>> = observables
                    .par_iter()
                    .zip(obs_template.par_iter())
                    .map_init(BufferPool::default, |pool, (observable, &tpl_idx)| {
                        crate::backend::with_serial_kernels(|| {
                            let tpl = &templates[tpl_idx];
                            if tpl.network.is_empty() {
                                return Ok(1.0 / norm_sq);
                            }
                            let mut net = build_network(tpl, observable);
                            let plan = tpl.plan.as_ref().expect("exact template has plan");
                            let result = contract_within_with_pool(
                                &mut net,
                                plan,
                                limits,
                                backend_name,
                                "pauli expectation",
                                pool,
                            )?;
                            debug_assert!(
                                result.legs.is_empty(),
                                "sandwich leaves every leg paired"
                            );
                            Ok(result.data[0].re / norm_sq)
                        })
                    })
                    .collect();
                let values = values?;
                if norm_discarded > 0.0 {
                    self.query_discarded.set(norm_discarded);
                    self.close_query();
                }
                return Ok(values);
            }
        }

        let mut expectations = Vec::with_capacity(observables.len());
        let mut pool = BufferPool::default();
        for (observable, &tpl_idx) in observables.iter().zip(&obs_template) {
            let tpl = &templates[tpl_idx];
            let val = if tpl.network.is_empty() {
                1.0
            } else {
                let mut net = build_network(tpl, observable);
                let result = match tpl.plan.as_ref() {
                    Some(plan) => contract_within_with_pool(
                        &mut net,
                        plan,
                        limits,
                        self.name(),
                        "pauli expectation",
                        &mut pool,
                    )?,
                    None => greedy_contract(&mut net, limits, self.name(), "pauli expectation")?,
                };
                self.book_truncation();
                debug_assert!(result.legs.is_empty(), "sandwich leaves every leg paired");
                result.data[0].re
            };
            expectations.push(val / norm_sq);
            self.query_discarded
                .set(self.query_discarded.get() + norm_discarded);
            self.close_query();
        }

        Ok(expectations)
    }

    fn export_statevector(&self) -> Result<Vec<Complex64>> {
        self.contract_to_statevector()
    }

    /// Contracts `<self|other>` directly when both sides are tensor networks,
    /// avoiding the `2^n` export cap.
    fn overlap_sq(&self, other: &dyn Backend) -> Result<f64> {
        if let crate::backend::BackendRef::TensorNetwork(rhs) = other.backend_ref() {
            return self.overlap_sq_native(rhs);
        }
        crate::backend::overlap::export_overlap_sq(
            self.name(),
            self.num_qubits(),
            || self.export_statevector(),
            other,
            &self.limits,
        )
    }

    fn schmidt_values(&mut self, subsystem: &[usize]) -> Result<Vec<f64>> {
        crate::backend::schmidt::validate_subsystem(subsystem, self.num_qubits)?;
        let side = crate::backend::schmidt::smaller_side(subsystem, self.num_qubits);
        crate::backend::schmidt::check_schmidt_side(
            self.name(),
            "Schmidt values",
            side.len(),
            &self.limits,
        )?;
        let rho = self.reduced_density_matrix(&side)?;
        Ok(crate::backend::schmidt::schmidt_values_from_density(
            &rho,
            1usize << side.len(),
        ))
    }
}
