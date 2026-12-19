//! Primal-dual defect calculus and Dual Guided Martingale Compression (DGMC).
//!
//! Couples a forward approximate state trajectory (`MpsBackend` for unitary circuits,
//! `MpoBackend` for noisy circuits) with a backward Pauli space trajectory (`WeightedPauliSum`).
//! Exact telescoping cancels all first-order truncation error from both sides:
//!
//! ```text
//! <O, rho_L> = <E_hat_0, rho_0> - sum_{t=1}^{L-1} <Delta_t, rho_tilde_t> + R
//! ```
//!
//! where `Delta_t = E_hat_t - U_{t+1}^dagger(E_hat_{t+1})` is the single step backward defect
//! at checkpoint `t`. In deterministic mode, `R` is bounded by CPTP trace norm contractivity
//! tightened with anticommuting Clifford clique spectral bounds. In martingale mode (DGMC),
//! unbiased randomized tail compression enforces `E[Delta_t | F_{t+1}] = 0`, removing bias
//! identically with orthogonal variance `sum_t E[|<Delta_t, rho_t - rho_tilde_t>|^2]`.

mod forward;
mod solver;
#[cfg(test)]
mod tests;

use super::sum::{InlinePauli, with_spd_key};
use super::{PauliTerm, SPD_MAX_TERMS_CEILING};
use crate::circuit::Circuit;
use crate::circuit::noise::NoiseModel;
use crate::error::{PrismError, Result};
use crate::observable::validate_observable;

use forward::build_layers;
use solver::{run_differential_typed, run_primal_dual_typed};

/// Maximum cliques tracked by the greedy anticommuting spectral bound before spilling to L1.
pub(super) const MAX_SPECTRAL_CLIQUES: usize = 64;

/// Maximum branching (non-Clifford or noisy) operations packed into one primal-dual checkpoint.
pub(super) const MAX_BRANCHING_PER_LAYER: usize = 8;

/// Pilot trajectories used by [`PrimalDualMode::Adaptive`] to detect exponential norm inflation.
pub(super) const ADAPTIVE_PILOT_TRAJECTORIES: usize = 4;

/// Forward state representation used as the primal guide.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ForwardGuideKind {
    /// Select `Mps` for unitary circuits and `Mpo` when noise channels or resets are present.
    #[default]
    Auto,
    /// Pure state Matrix Product State (`MpsBackend`).
    Mps,
    /// Pure state Clifford-Augmented MPS (`CampsBackend`) for Clifford heavy circuits.
    Camps,
    /// Mixed state Matrix Product Operator (`MpoBackend`).
    Mpo,
}

/// Execution policy for primal-dual defect simulation.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PrimalDualMode {
    /// Deterministic forward and backward pass with first-order defect cancellation
    /// and a certified CPTP residual bound on pure state guides.
    Deterministic,
    /// Unbiased Dual Guided Martingale Compression over `num_trajectories` randomized
    /// backward passes paired with one shared deterministic forward guide.
    Martingale {
        num_trajectories: usize,
        core_fraction: f64,
        seed: u64,
    },
    /// Run the deterministic fast path first and escalate to DGMC only when the
    /// certified residual bound exceeds `target_error` (or is unavailable).
    Adaptive {
        target_error: f64,
        num_trajectories: usize,
        core_fraction: f64,
        seed: u64,
    },
}

/// Configuration for [`run_primal_dual_observable`], [`run_primal_dual_noisy_observable`],
/// and [`run_primal_dual_differential`].
#[derive(Debug, Clone, Copy)]
pub struct PrimalDualOptions {
    /// Forward guide backend (`Auto` picks `Mps` for unitary and `Mpo` for noisy circuits).
    pub forward_guide: ForwardGuideKind,
    /// Bond dimension cap for the forward MPS, CAMPS, or MPO guide (default `32`).
    pub forward_max_bond_dim: usize,
    /// Relative SVD cutoff for the forward MPS, CAMPS, or MPO guide (default `1e-12`).
    pub forward_svd_epsilon: f64,
    /// Pauli term cap at backward checkpoints (default `4_096`).
    pub backward_max_terms: usize,
    /// Number of depth layers between primal-dual checkpoints (default `1`).
    pub checkpoint_stride: usize,
    /// Deterministic, martingale, or adaptive escalation policy.
    pub mode: PrimalDualMode,
    /// Maximum pilot norm inflation `E[prod_t (1 + eta_t)]` tolerated by `Adaptive` mode
    /// before refusing DGMC escalation and keeping the deterministic estimate (default `1e3`).
    pub max_norm_inflation: f64,
    /// Deterministic PRNG seed for the forward guide backend (default `42`).
    pub seed: u64,
}

impl Default for PrimalDualOptions {
    fn default() -> Self {
        Self {
            forward_guide: ForwardGuideKind::Auto,
            forward_max_bond_dim: 32,
            forward_svd_epsilon: 1e-12,
            backward_max_terms: 4_096,
            checkpoint_stride: 1,
            mode: PrimalDualMode::Deterministic,
            max_norm_inflation: 1e3,
            seed: 42,
        }
    }
}

/// Expectation value, baseline comparisons, defect certificate, and martingale diagnostics.
#[derive(Debug, Clone)]
pub struct PrimalDualResult {
    /// Final primal-dual expectation estimate (`deterministic_value` or DGMC mean).
    pub value: f64,
    /// Deterministic first-order defect-corrected value `Y_det`.
    pub deterministic_value: f64,
    /// Standalone forward MPS/MPO expectation when the forward pass reached layer `L`
    /// (`None` when the streaming deterministic pass stopped early at `forward_layers_run < L`).
    pub standalone_forward_value: Option<f64>,
    /// Standalone backward truncated SPD/Pauli path expectation without defect correction.
    pub standalone_backward_value: f64,
    /// Total first-order defect correction `-sum_t <Delta_t, rho_tilde_t>`.
    pub defect_correction: f64,
    /// Sound CPTP residual bound using anticommuting Clifford clique spectral norms
    /// (present for pure state MPS guides).
    pub certified_error_bound: Option<f64>,
    /// Same residual bound using raw Pauli L1 norms instead of Clifford cliques.
    pub naive_l1_error_bound: Option<f64>,
    /// Empirical Monte Carlo standard error when DGMC ran.
    pub std_error: Option<f64>,
    /// Approximate 95% confidence half width `1.96 * std_error` when DGMC ran.
    pub ci_95: Option<f64>,
    /// Mean multiplicative L2 norm inflation `E[prod_t (1 + eta_t)]` when DGMC ran.
    pub mean_norm_inflation: Option<f64>,
    pub used_martingale: bool,
    pub num_layers: usize,
    /// Number of leading layers where the forward guide remained strictly exact (`t_floor`).
    pub exact_prefix_layers: usize,
    /// Number of forward layers actually evolved (`<= num_layers`; stops early at the
    /// highest backward truncation checkpoint in streaming deterministic mode).
    pub forward_layers_run: usize,
    pub num_checkpoints: usize,
    pub peak_forward_bond: usize,
    pub peak_backward_terms: usize,
    pub forward_secs: f64,
    pub backward_secs: f64,
    pub contraction_secs: f64,
}

/// Differential expectation `<O>_perturbed - <O>_base` with coupled common random numbers.
#[derive(Debug, Clone)]
pub struct DifferentialResult {
    /// Estimated difference `<O>_perturbed - <O>_base`.
    pub diff: f64,
    pub base_value: f64,
    pub perturbed_value: f64,
    /// Coupled CRN standard error when DGMC ran.
    pub diff_std_error: Option<f64>,
    /// Uncoupled standard error `sqrt(se_base^2 + se_perturbed^2)` when DGMC ran.
    pub uncoupled_std_error: Option<f64>,
    /// Ratio `Var_uncoupled / Var_crn` measuring variance collapse from CRN coupling.
    pub crn_variance_reduction: Option<f64>,
    /// Deterministic certified bound `bound_base + bound_perturbed` when available.
    pub certified_diff_bound: Option<f64>,
    pub used_martingale: bool,
}

fn validate_options(options: &PrimalDualOptions) -> Result<()> {
    if options.forward_max_bond_dim == 0 {
        return Err(PrismError::InvalidParameter {
            message: "primal_dual forward_max_bond_dim must be at least 1".to_string(),
        });
    }
    if !(0.0..1.0).contains(&options.forward_svd_epsilon)
        || !options.forward_svd_epsilon.is_finite()
    {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "primal_dual forward_svd_epsilon must lie in [0, 1), got {}",
                options.forward_svd_epsilon
            ),
        });
    }
    if options.backward_max_terms == 0 || options.backward_max_terms > SPD_MAX_TERMS_CEILING {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "primal_dual backward_max_terms must lie in 1..={SPD_MAX_TERMS_CEILING}, got {}",
                options.backward_max_terms
            ),
        });
    }
    if options.checkpoint_stride == 0 {
        return Err(PrismError::InvalidParameter {
            message: "primal_dual checkpoint_stride must be at least 1".to_string(),
        });
    }
    if !options.max_norm_inflation.is_finite() || options.max_norm_inflation < 1.0 {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "primal_dual max_norm_inflation must be finite and >= 1.0, got {}",
                options.max_norm_inflation
            ),
        });
    }
    match options.mode {
        PrimalDualMode::Deterministic => {}
        PrimalDualMode::Martingale {
            num_trajectories,
            core_fraction,
            ..
        } => {
            validate_martingale_params(num_trajectories, core_fraction)?;
        }
        PrimalDualMode::Adaptive {
            target_error,
            num_trajectories,
            core_fraction,
            ..
        } => {
            if !target_error.is_finite() || target_error < 0.0 {
                return Err(PrismError::InvalidParameter {
                    message: format!(
                        "primal_dual target_error must be finite and non-negative, got {target_error}"
                    ),
                });
            }
            validate_martingale_params(num_trajectories, core_fraction)?;
        }
    }
    Ok(())
}

fn validate_martingale_params(num_trajectories: usize, core_fraction: f64) -> Result<()> {
    if num_trajectories == 0 {
        return Err(PrismError::InvalidParameter {
            message: "primal_dual num_trajectories must be at least 1".to_string(),
        });
    }
    if !core_fraction.is_finite() || !(0.0..1.0).contains(&core_fraction) {
        return Err(PrismError::InvalidParameter {
            message: format!("primal_dual core_fraction must lie in [0, 1), got {core_fraction}"),
        });
    }
    Ok(())
}

/// Evaluate `<0^n| U^dagger P U |0^n>` with primal-dual defect cancellation and optional
/// Dual Guided Martingale Compression.
pub fn run_primal_dual_observable(
    circuit: &Circuit,
    observable: &[PauliTerm],
    options: PrimalDualOptions,
) -> Result<PrimalDualResult> {
    validate_options(&options)?;
    validate_observable(observable, circuit.num_qubits)?;
    let (layers, needs_mpo) = build_layers(circuit, None, "primal_dual")?;
    let n = circuit.num_qubits;

    with_spd_key!(n, K => {
        run_primal_dual_typed::<K>(n, &layers, needs_mpo, observable, options)
    })
}

/// Evaluate `Tr(P rho_L)` under a CPTP [`NoiseModel`] using an MPO forward guide and
/// Pauli path backward defect cancellation or DGMC.
pub fn run_primal_dual_noisy_observable(
    circuit: &Circuit,
    noise: &NoiseModel,
    observable: &[PauliTerm],
    options: PrimalDualOptions,
) -> Result<PrimalDualResult> {
    validate_options(&options)?;
    validate_observable(observable, circuit.num_qubits)?;
    let (layers, needs_mpo) = build_layers(circuit, Some(noise), "primal_dual")?;
    let n = circuit.num_qubits;

    with_spd_key!(n, K => {
        run_primal_dual_typed::<K>(n, &layers, needs_mpo, observable, options)
    })
}

/// Evaluate `<O>_perturbed - <O>_base` using primal-dual defect cancellation or
/// keyed by hash Common-Random-Number (CRN) coupled DGMC.
pub fn run_primal_dual_differential(
    base_circuit: &Circuit,
    base_noise: Option<&NoiseModel>,
    perturbed_circuit: &Circuit,
    perturbed_noise: Option<&NoiseModel>,
    observable: &[PauliTerm],
    options: PrimalDualOptions,
) -> Result<DifferentialResult> {
    validate_options(&options)?;
    if base_circuit.num_qubits != perturbed_circuit.num_qubits {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "primal_dual differential circuits must have equal width ({} vs {})",
                base_circuit.num_qubits, perturbed_circuit.num_qubits
            ),
        });
    }
    let n = base_circuit.num_qubits;
    validate_observable(observable, n)?;
    let (base_layers, base_needs_mpo) = build_layers(base_circuit, base_noise, "primal_dual")?;
    let (pert_layers, pert_needs_mpo) =
        build_layers(perturbed_circuit, perturbed_noise, "primal_dual")?;

    with_spd_key!(n, K => {
        run_differential_typed::<K>(
            n,
            &base_layers,
            base_needs_mpo,
            &pert_layers,
            pert_needs_mpo,
            observable,
            options,
        )
    })
}
