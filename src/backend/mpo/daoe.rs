//! Opt-in Dissipation-Assisted Operator Evolution (DAOE) for infinite-temperature
//! autocorrelators `C_{BA}(t) = 2^{-n} Tr(B(t) A(0))` on [`MpoBackend`].
//!
//! Uses a single-sweep exact zip-up weight automaton of bond dimension `l_star + 1` to
//! damp Pauli strings of Hamming weight `w > l_star` by `exp(-gamma * (w - l_star))`
//! while leaving all operators of weight `w <= l_star` untouched.
//!
//! Valid strictly for infinite-temperature / hydrodynamic autocorrelators of low-weight
//! observables; do not apply DAOE to pure-state quench expectations `<0^n|O(t)|0^n>`,
//! where `|0^n><0^n|` directly overlaps damped high-weight `Z` strings.

use crate::circuit::{Circuit, Instruction};
use crate::error::{PrismError, Result};
use crate::sim::observable::validate_observable;
use crate::sim::unified_pauli::{PauliAxis, PauliTerm};

use super::{
    DEFAULT_SVD_EPSILON, MpoBackend, MpoSite, fill_isometry_left, svd_real_into, truncated_svd_rank,
};

/// Settings for [`MpoBackend::infinite_temp_autocorrelator_daoe`].
#[derive(Clone, Copy, Debug)]
pub struct DaoeOptions {
    /// Maximum virtual bond dimension kept at each two-site and zip-up SVD cut (default `64`).
    pub max_bond_dim: usize,
    /// Pauli Hamming-weight cutoff `l*`: strings with `w <= l*` are undamped (default `3`).
    pub l_star: usize,
    /// Damping rate per excess Pauli weight above `l*` (default `0.05`).
    pub gamma: f64,
    /// Apply the zip-up weight dissipator once every `damping_stride` layers (default `2`).
    pub damping_stride: usize,
    /// Relative SVD truncation tolerance (default `1e-12`).
    pub svd_epsilon: f64,
    /// Run a companion `l_star + 1` pass to flag unconverged or echo regimes (default `true`).
    pub check_convergence: bool,
    /// Relative final-step discrepancy threshold that sets `echo_warning` (default `0.10`).
    pub convergence_warn_threshold: f64,
}

impl Default for DaoeOptions {
    fn default() -> Self {
        Self {
            max_bond_dim: 64,
            l_star: 3,
            gamma: 0.05,
            damping_stride: 2,
            svd_epsilon: DEFAULT_SVD_EPSILON,
            check_convergence: true,
            convergence_warn_threshold: 0.10,
        }
    }
}

/// Infinite-temperature autocorrelator time series and convergence diagnostic returned by
/// [`MpoBackend::infinite_temp_autocorrelator_daoe`].
#[derive(Clone, Debug)]
pub struct DaoeAutocorrelatorReport {
    /// `C_{BA}(t) = 2^{-n} Tr(B(t) A(0))` for `t = 0..=layers.len()`.
    pub values: Vec<f64>,
    /// Companion `l_star + 1` series when [`DaoeOptions::check_convergence`] is enabled.
    pub reference_values: Option<Vec<f64>>,
    /// Final-step relative difference `|v(l*+1) - v(l*)| / max(|v(l*+1)|, 1e-3)`.
    pub final_relative_diff: Option<f64>,
    /// True when `final_relative_diff` exceeds [`DaoeOptions::convergence_warn_threshold`],
    /// indicating an unconverged or Loschmidt-echo regime where DAOE is invalid.
    pub echo_warning: bool,
    /// Peak virtual bond dimension reached across the primary evolution.
    pub max_bond_dim_reached: usize,
}

fn axis_index(axis: PauliAxis) -> usize {
    match axis {
        PauliAxis::X => 1,
        PauliAxis::Y => 2,
        PauliAxis::Z => 3,
    }
}

fn validate_options(options: &DaoeOptions) -> Result<()> {
    if options.max_bond_dim == 0 {
        return Err(PrismError::InvalidParameter {
            message: "max_bond_dim must be at least 1".into(),
        });
    }
    if options.l_star == 0 {
        return Err(PrismError::InvalidParameter {
            message: "l_star must be at least 1".into(),
        });
    }
    if !options.gamma.is_finite() || options.gamma < 0.0 {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "gamma must be finite and non-negative, got {}",
                options.gamma
            ),
        });
    }
    if options.damping_stride == 0 {
        return Err(PrismError::InvalidParameter {
            message: "damping_stride must be at least 1".into(),
        });
    }
    if !options.svd_epsilon.is_finite() || options.svd_epsilon < 0.0 {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "svd_epsilon must be finite and non-negative, got {}",
                options.svd_epsilon
            ),
        });
    }
    if !options.convergence_warn_threshold.is_finite() || options.convergence_warn_threshold <= 0.0
    {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "convergence_warn_threshold must be finite and positive, got {}",
                options.convergence_warn_threshold
            ),
        });
    }
    Ok(())
}

#[inline]
fn daoe_automaton_step(wl: usize, p: usize, l_star: usize) -> (usize, bool) {
    if p == 0 {
        (wl, false)
    } else if wl < l_star {
        (wl + 1, false)
    } else {
        (l_star, true)
    }
}

impl MpoBackend {
    /// Compute infinite-temperature autocorrelators `C_{BA}(t) = 2^{-n} Tr(B(t) A(0))`
    /// across `layers = [U_1, ..., U_T]` using single-sweep zip-up DAOE weight damping.
    ///
    /// Evolves `initial_obs` (`A`) forward as `A_t = U_t A_{t-1} U_t^dag` (which yields
    /// `2^{-n} Tr(B A_t) = 2^{-n} Tr(B(t) A(0))` for both Floquet and time-dependent
    /// layer sequences) and applies the weight-automaton dissipator every `damping_stride`
    /// layers. Valid strictly for infinite-temperature / hydrodynamic autocorrelators of
    /// low-weight observables, never for pure-state quenches.
    pub fn infinite_temp_autocorrelator_daoe(
        layers: &[Circuit],
        evolved_obs: &[PauliTerm],
        initial_obs: &[PauliTerm],
        options: DaoeOptions,
    ) -> Result<DaoeAutocorrelatorReport> {
        validate_options(&options)?;
        if layers.is_empty() {
            return Err(PrismError::InvalidParameter {
                message: "layers must contain at least one circuit layer".into(),
            });
        }
        let n = layers[0].num_qubits;
        if n == 0 {
            return Err(PrismError::InvalidParameter {
                message: "circuit layers must have at least one qubit".into(),
            });
        }
        for (idx, layer) in layers.iter().enumerate() {
            if layer.num_qubits != n {
                return Err(PrismError::InvalidParameter {
                    message: format!("layer {idx} has {} qubits, expected {n}", layer.num_qubits),
                });
            }
            for inst in &layer.instructions {
                match inst {
                    Instruction::Gate { .. } | Instruction::Barrier { .. } => {}
                    _ => {
                        return Err(PrismError::BackendUnsupported {
                            backend: "mpo-daoe".into(),
                            operation: "DAOE autocorrelators require unitary gate layers".into(),
                        });
                    }
                }
            }
        }
        validate_observable(evolved_obs, n)?;
        validate_observable(initial_obs, n)?;

        let (values, max_bond_dim_reached) = run_daoe_series(
            n,
            layers,
            evolved_obs,
            initial_obs,
            options.max_bond_dim,
            options.l_star,
            options.gamma,
            options.damping_stride,
            options.svd_epsilon,
        )?;

        let (reference_values, final_relative_diff, echo_warning) =
            if options.check_convergence && options.gamma > 0.0 {
                let (ref_vals, _) = run_daoe_series(
                    n,
                    layers,
                    evolved_obs,
                    initial_obs,
                    options.max_bond_dim,
                    options.l_star + 1,
                    options.gamma,
                    options.damping_stride,
                    options.svd_epsilon,
                )?;
                let v_pri = *values.last().unwrap_or(&0.0);
                let v_ref = *ref_vals.last().unwrap_or(&0.0);
                let rel = (v_ref - v_pri).abs() / v_ref.abs().max(1e-3);
                let warn = rel > options.convergence_warn_threshold;
                (Some(ref_vals), Some(rel), warn)
            } else {
                (None, None, false)
            };

        Ok(DaoeAutocorrelatorReport {
            values,
            reference_values,
            final_relative_diff,
            echo_warning,
            max_bond_dim_reached,
        })
    }

    pub(super) fn init_pauli_operator(&mut self, n: usize, terms: &[PauliTerm]) {
        self.num_qubits = n;
        self.truncation_discarded = 0.0;
        self.center = Some(0);
        self.bond_high_water = 1;
        self.classical_bits.clear();
        let mut paulis = vec![0usize; n];
        for term in terms {
            paulis[term.qubit] = axis_index(term.axis);
        }
        self.sites = paulis
            .into_iter()
            .map(|p| {
                let mut data = vec![0.0; 4];
                data[p] = 1.0;
                MpoSite {
                    bond_left: 1,
                    bond_right: 1,
                    data,
                }
            })
            .collect();
        self.logical_to_site = (0..n).collect();
        self.site_to_logical = (0..n).collect();
    }

    pub(super) fn pauli_operator_coeff(&self, terms: &[PauliTerm]) -> f64 {
        let mut target = vec![0usize; self.num_qubits];
        for term in terms {
            let site = self.logical_to_site[term.qubit];
            target[site] = axis_index(term.axis);
        }
        let mut vec_l = vec![1.0_f64];
        for (site_idx, site) in self.sites.iter().enumerate() {
            let p = target[site_idx];
            let mut next = vec![0.0_f64; site.bond_right];
            for (a, &va) in vec_l.iter().enumerate() {
                if va == 0.0 {
                    continue;
                }
                let off = (a * 4 + p) * site.bond_right;
                for (dst, &sv) in next.iter_mut().zip(&site.data[off..off + site.bond_right]) {
                    *dst += va * sv;
                }
            }
            vec_l = next;
        }
        vec_l[0]
    }

    /// Single-sweep exact zip-up weight-automaton dissipator (`O(n * (l* + 1) * chi^3)`).
    pub(super) fn apply_daoe_zipup(&mut self, l_star: usize, gamma: f64) {
        if gamma <= 0.0 || self.sites.is_empty() {
            return;
        }
        let decay = (-gamma).exp();
        if self.sites.len() == 1 {
            if l_star == 0 {
                for p in 1..4 {
                    self.sites[0].data[p] *= decay;
                }
            }
            return;
        }
        if self.center.is_some() {
            self.move_center(0);
        } else {
            self.establish_center(0);
        }

        let dw = l_star + 1;
        let mut chi_l_new = 1usize;
        let mut l_mat = vec![0.0_f64; dw];
        let mut next_l = Vec::new();
        l_mat[0] = 1.0;

        let n = self.sites.len();
        for i in 0..(n - 1) {
            let bl = self.sites[i].bond_left;
            let br = self.sites[i].bond_right;
            let rows = chi_l_new * 4;
            let cols = br * dw;

            self.scratch_mat.clear();
            self.scratch_mat.resize(rows * cols, 0.0);
            let t_mat = &mut self.scratch_mat;
            let site_data = &self.sites[i].data;

            for p in 0..4 {
                for wl in 0..dw {
                    let (wr, damped) = daoe_automaton_step(wl, p, l_star);
                    let wt = if damped { decay } else { 1.0 };
                    for a_new in 0..chi_l_new {
                        let row = a_new * 4 + p;
                        let l_row = a_new * (bl * dw);
                        for a_old in 0..bl {
                            let lv = l_mat[l_row + a_old * dw + wl];
                            if lv == 0.0 {
                                continue;
                            }
                            let lv_w = lv * wt;
                            let a_off = (a_old * 4 + p) * br;
                            for b_old in 0..br {
                                let col = b_old * dw + wr;
                                t_mat[col * rows + row] += lv_w * site_data[a_off + b_old];
                            }
                        }
                    }
                }
            }

            svd_real_into(&mut self.svd, &self.scratch_mat[..rows * cols], rows, cols);
            let keep = truncated_svd_rank(&self.svd.result.s, self.svd_epsilon, self.max_bond_dim);
            self.record_truncation(keep);

            let mut u_data = std::mem::take(&mut self.sites[i].data);
            fill_isometry_left(
                &mut u_data,
                &self.svd.result.u,
                self.svd.result.u_rows,
                chi_l_new,
                keep,
            );
            self.sites[i] = MpoSite {
                bond_left: chi_l_new,
                bond_right: keep,
                data: u_data,
            };

            next_l.clear();
            next_l.resize(keep * cols, 0.0);
            for k in 0..keep {
                let sv = self.svd.result.s[k];
                let src = &self.svd.result.vt[k * cols..(k + 1) * cols];
                let dst = &mut next_l[k * cols..(k + 1) * cols];
                for (d, &v) in dst.iter_mut().zip(src) {
                    *d = sv * v;
                }
            }
            std::mem::swap(&mut l_mat, &mut next_l);
            chi_l_new = keep;
        }

        let last = &self.sites[n - 1];
        let bl = last.bond_left;
        let mut last_data = vec![0.0_f64; chi_l_new * 4];
        for p in 0..4 {
            for wl in 0..dw {
                let (_, damped) = daoe_automaton_step(wl, p, l_star);
                let wt = if damped { decay } else { 1.0 };
                for a_new in 0..chi_l_new {
                    let l_row = a_new * (bl * dw);
                    let mut sum = 0.0;
                    for a_old in 0..bl {
                        let lv = l_mat[l_row + a_old * dw + wl];
                        if lv != 0.0 {
                            sum += lv * wt * last.data[a_old * 4 + p];
                        }
                    }
                    last_data[a_new * 4 + p] += sum;
                }
            }
        }
        self.sites[n - 1] = MpoSite {
            bond_left: chi_l_new,
            bond_right: 1,
            data: last_data,
        };
        self.center = Some(n - 1);
    }
}

#[allow(clippy::too_many_arguments)]
fn run_daoe_series(
    n: usize,
    layers: &[Circuit],
    evolved_obs: &[PauliTerm],
    initial_obs: &[PauliTerm],
    max_bond_dim: usize,
    l_star: usize,
    gamma: f64,
    damping_stride: usize,
    svd_epsilon: f64,
) -> Result<(Vec<f64>, usize)> {
    let mut mpo = MpoBackend::new(0, max_bond_dim);
    mpo.set_svd_epsilon(svd_epsilon);
    mpo.init_pauli_operator(n, initial_obs);

    let mut values = Vec::with_capacity(layers.len() + 1);
    values.push(mpo.pauli_operator_coeff(evolved_obs));

    for (step_idx, layer) in layers.iter().enumerate() {
        for inst in &layer.instructions {
            if let Instruction::Gate { gate, targets } = inst {
                mpo.dispatch_gate(gate, targets)?;
            }
        }
        if gamma > 0.0 && (step_idx + 1).is_multiple_of(damping_stride) {
            mpo.apply_daoe_zipup(l_star, gamma);
        }
        values.push(mpo.pauli_operator_coeff(evolved_obs));
    }

    Ok((values, mpo.bond_high_water))
}

#[cfg(kani)]
mod kani_proofs {
    use super::daoe_automaton_step;

    #[kani::proof]
    #[kani::unwind(10)]
    fn daoe_weight_automaton_bounds_and_excess() {
        let l_star: usize = kani::any();
        kani::assume((1..=6).contains(&l_star));

        let mut state = 0usize;
        let mut weight = 0usize;
        let mut damped_steps = 0usize;
        for _ in 0..8 {
            let p: usize = kani::any();
            kani::assume(p < 4);
            if p != 0 {
                weight += 1;
            }
            let (next, damped) = daoe_automaton_step(state, p, l_star);
            assert!(next <= l_star);
            state = next;
            if damped {
                damped_steps += 1;
            }
        }
        assert_eq!(state, weight.min(l_star));
        assert_eq!(damped_steps, weight.saturating_sub(l_star));
    }
}
