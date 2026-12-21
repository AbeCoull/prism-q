//! Online diagnostics and summary report types for multi-walker Born MCMC runs.

use num_complex::Complex64;

use super::logical_kraus::reduced_density_qubit0;
use super::mcmc::BornMcmcConfig;

/// Online convergence, resurgence, and breakdown diagnostics for a Born MCMC run.
#[derive(Debug, Clone)]
pub struct DlogHpkDiagnostics {
    pub kappa_kp: f64,
    pub tw_core_peak: usize,
    pub active_core_frac: f64,
    pub max_leak_cluster: usize,
    pub delta_pade: f64,
    pub d_ly: f64,
    pub eps_log2_rel: f64,
    pub delta_pos: f64,
    pub accept_rate: f64,
    pub tau_int: f64,
    pub kish_ess: f64,
    pub gelman_rubin_rhat: f64,
    pub certified_breakdown: bool,
    pub breakdown_reasons: Vec<String>,
}

/// Summary report from a multi-walker Born MCMC memory or logical-`T` run.
#[derive(Debug, Clone)]
pub struct BornMcmcReport {
    pub num_shots: usize,
    pub total_sweeps: usize,
    pub wall_ms: f64,
    pub ms_per_walker_sweep: f64,
    /// Mean coherent logical infidelity after final decoding.
    pub logical_error_rate: f64,
    pub standard_error: f64,
    /// Mean `<Z_0>` expectation value on logical qubit 0.
    pub mean_logical_obs: f64,
    /// Mean final-round `2x2` reduced density matrix on logical qubit 0.
    pub mean_rho_q0: [[Complex64; 2]; 2],
    pub diagnostics: DlogHpkDiagnostics,
}

/// Positivity defect `max(0, -lambda_min(rho)) / Tr(rho)` for a `2x2` Hermitian matrix.
pub(crate) fn compute_rho2_positivity_defect(rho: &[[Complex64; 2]; 2]) -> f64 {
    let tr = (rho[0][0] + rho[1][1]).re;
    if tr <= 0.0 || !tr.is_finite() {
        return 1.0;
    }
    let diff = (rho[0][0] - rho[1][1]).re;
    let off = 2.0 * rho[0][1].norm();
    let lam_min = 0.5 * (tr - (diff * diff + off * off).sqrt());
    (-lam_min).max(0.0) / tr
}

/// Sokal automatic-window integrated autocorrelation time `tau_int >= 1.0` across chains.
pub(crate) fn compute_sokal_tau_int(chains: &[&[f64]]) -> f64 {
    if chains.is_empty() || chains[0].len() < 4 {
        return 1.0;
    }
    let m = chains.len();
    let n = chains[0].len();
    let total_mean: f64 =
        chains.iter().flat_map(|c| c.iter().copied()).sum::<f64>() / ((m * n) as f64);
    let mut c0 = 0.0f64;
    for ch in chains {
        for &x in *ch {
            c0 += (x - total_mean).powi(2);
        }
    }
    c0 /= (m * n) as f64;
    if c0 <= 1e-18 {
        return 1.0;
    }
    let max_lag = (n / 2).min(64);
    let mut tau = 1.0f64;
    for lag in 1..=max_lag {
        let mut ck = 0.0f64;
        let count = m * (n - lag);
        for ch in chains {
            for i in 0..(n - lag) {
                ck += (ch[i] - total_mean) * (ch[i + lag] - total_mean);
            }
        }
        let rho_k = (ck / (count as f64)) / c0;
        if rho_k <= 0.0 {
            break;
        }
        tau += 2.0 * rho_k;
        if (lag as f64) >= 6.0 * tau {
            break;
        }
    }
    tau.max(1.0)
}

/// Multi-walker Gelman-Rubin potential scale reduction factor `R_hat`.
pub(crate) fn compute_gelman_rubin_rhat(chains: &[&[f64]]) -> f64 {
    let m = chains.len();
    if m < 2 || chains[0].len() < 2 {
        return 1.0;
    }
    let n = chains[0].len() as f64;
    let means: Vec<f64> = chains.iter().map(|c| c.iter().sum::<f64>() / n).collect();
    let grand_mean = means.iter().sum::<f64>() / (m as f64);
    let b_var = n * means
        .iter()
        .map(|&mu| (mu - grand_mean).powi(2))
        .sum::<f64>()
        / ((m - 1) as f64);
    let w_var = chains
        .iter()
        .zip(&means)
        .map(|(ch, &mu)| ch.iter().map(|&x| (x - mu).powi(2)).sum::<f64>() / (n - 1.0))
        .sum::<f64>()
        / (m as f64);
    if w_var <= 1e-18 {
        return 1.0;
    }
    let var_hat = ((n - 1.0) / n) * w_var + b_var / n;
    (var_hat / w_var).sqrt().max(1.0)
}

pub(crate) fn trivial_noiseless_report(
    initial_ket: &[(usize, Complex64)],
    config: &BornMcmcConfig,
) -> BornMcmcReport {
    let rho0 = reduced_density_qubit0(initial_ket);
    let num_shots = config.num_walkers * config.sample_sweeps.div_ceil(config.thin);
    BornMcmcReport {
        num_shots,
        total_sweeps: config.num_walkers * (config.burn_sweeps + config.sample_sweeps),
        wall_ms: 0.0,
        ms_per_walker_sweep: 0.0,
        logical_error_rate: 0.0,
        standard_error: 0.0,
        mean_logical_obs: (rho0[0][0] - rho0[1][1]).re,
        mean_rho_q0: rho0,
        diagnostics: DlogHpkDiagnostics {
            kappa_kp: 0.0,
            tw_core_peak: 0,
            active_core_frac: 0.0,
            max_leak_cluster: 0,
            delta_pade: 0.0,
            d_ly: f64::INFINITY,
            eps_log2_rel: 0.0,
            delta_pos: 0.0,
            accept_rate: 1.0,
            tau_int: 1.0,
            kish_ess: num_shots as f64,
            gelman_rubin_rhat: 1.0,
            certified_breakdown: false,
            breakdown_reasons: Vec::new(),
        },
    }
}
