//! Simulation orchestration helpers for the fermionic Gaussian engine (AS-SFGS).

use std::collections::HashMap;

use super::*;
use crate::engines::fermionic_gaussian::lower::{
    LoweredOp, lower_circuit_allowing_terminal_measures, validate_circuit_for_sim,
};
use crate::engines::fermionic_gaussian::{AsSfgsState, probe_circuit};

/// Default superposition rank cap used by explicit plan alternatives and automatic
/// approximate routing.
pub(in crate::sim) const DEFAULT_FERMIONIC_MAX_RANK: usize = 32;

/// Maximum quartic `Rzz` count for provably exact automatic routing (`2^5 = 32`).
const AUTO_FERMIONIC_EXACT_MAX_QUARTIC: usize = 5;

/// Maximum quartic `Rzz` count for approximate automatic routing above the statevector cap.
const AUTO_FERMIONIC_APPROX_MAX_QUARTIC: usize = 64;

/// Estimated kept weight at which `Auto` runs a compressed superposition without
/// weighing the MPS. Measured fidelity was at least this wherever the estimate was.
const AUTO_FERMIONIC_MIN_KEPT_WEIGHT: f64 = 0.99;

/// Factor by which a chain's bond bound may pass the bond cap while the MPS still
/// loses little. At a cap of 256 it admits 12 layers of maximally entangling hopping,
/// where the MPS kept a fidelity of 0.998 on 80 qubits; 18 layers lost the state.
const AUTO_MPS_BOND_BOUND_HEADROOM: usize = 64;

/// Maximum qubit width for dense `2^n` probability export from `run()`.
const MAX_DENSE_EXPORT_QUBITS: usize = 20;

/// Validate `circuit` for fermionic Gaussian execution.
pub(in crate::sim) fn validate_circuit(circuit: &Circuit) -> Result<()> {
    validate_circuit_for_sim(circuit).map(|_| ())
}

/// Select the superposition rank for `BackendKind::Auto` above the statevector cap,
/// or `None` when the circuit is not a qualifying non-diagonal fermionic circuit.
pub(in crate::sim) fn auto_fermionic_rank(circuit: &Circuit) -> Option<usize> {
    if circuit.num_qubits < 2 || circuit.save_points().next().is_some() {
        return None;
    }
    let probe = probe_circuit(circuit)?;
    if !probe.has_non_diagonal_2q {
        return None;
    }
    if probe.num_quartic_ops == 0 {
        Some(1)
    } else if probe.num_quartic_ops <= AUTO_FERMIONIC_EXACT_MAX_QUARTIC {
        Some(1usize << probe.num_quartic_ops)
    } else if probe.num_quartic_ops <= AUTO_FERMIONIC_APPROX_MAX_QUARTIC {
        Some(DEFAULT_FERMIONIC_MAX_RANK)
    } else {
        None
    }
}

/// Estimate the state weight a superposition of `max_rank` branches keeps: the heaviest
/// `max_rank` products of the two terms each quartic `Rzz` splits into.
fn estimated_kept_weight(circuit: &Circuit, max_rank: usize) -> f64 {
    let Ok(ops) = lower_circuit_allowing_terminal_measures(circuit) else {
        return 0.0;
    };
    let mut weights = vec![1.0f64];
    for op in &ops {
        let LoweredOp::QuarticRzz { theta, .. } = op else {
            continue;
        };
        let split = (theta / 2.0).sin().powi(2);
        weights = weights
            .iter()
            .flat_map(|w| [w * (1.0 - split), w * split])
            .collect();
        weights.sort_unstable_by(|a, b| b.total_cmp(a));
        weights.truncate(max_rank);
    }
    weights.iter().sum()
}

/// True when compressing to `max_rank` would lose more than an MPS at `bond_cap`, which
/// holds a chain whose bond bound is not far past the cap.
pub(in crate::sim) fn auto_prefers_mps(
    circuit: &Circuit,
    max_rank: usize,
    bond_cap: usize,
) -> bool {
    let reach = bond_cap.saturating_mul(AUTO_MPS_BOND_BOUND_HEADROOM);
    estimated_kept_weight(circuit, max_rank) < AUTO_FERMIONIC_MIN_KEPT_WEIGHT
        && fingerprint::CircuitFingerprint::analyze(circuit, reach)
            .exact_1d_mps_bond
            .is_some()
}

/// Planned exactness of a fermionic Gaussian run under `max_rank`.
///
/// Exact whenever `M_int == 0` or `2^{M_int} <= max_rank` guarantees zero compressions.
pub(in crate::sim) fn planned_exactness(circuit: &Circuit, max_rank: usize) -> PlannedExactness {
    let Some(probe) = probe_circuit(circuit) else {
        return PlannedExactness::Exact;
    };
    let guaranteed_exact = probe.num_quartic_ops == 0
        || (probe.num_quartic_ops < usize::BITS as usize
            && (1usize << probe.num_quartic_ops) <= max_rank);
    if guaranteed_exact {
        PlannedExactness::Exact
    } else {
        PlannedExactness::Approximate {
            bound_reported: true,
        }
    }
}

/// Build [`RunMetadata`] from a completed [`AsSfgsState`].
pub(in crate::sim) fn state_metadata(state: &AsSfgsState, rule: RouteRule) -> RunMetadata {
    let exactness = if state.is_exact() {
        Exactness::Exact
    } else {
        Exactness::Approximate {
            fidelity_lower_bound: Some(state.fidelity_lower_bound()),
        }
    };
    RunMetadata::new(
        ResolvedBackend::FermionicGaussian,
        exactness,
        Placement::Host,
    )
    .with_reason(rule)
}

/// Execute `circuit` on the fermionic Gaussian engine for `Simulate::run`.
pub(in crate::sim) fn run_fermionic_gaussian(
    circuit: &Circuit,
    max_rank: usize,
    seed: u64,
    opts: &SimOptions,
    rule: RouteRule,
    limits: &ResolvedLimits,
) -> Result<RunOutcome> {
    let state = AsSfgsState::simulate_for_sim(circuit, max_rank, limits.min_fidelity_estimate)?;
    let metadata = state_metadata(&state, rule);
    let probabilities = if opts.probabilities
        && circuit.num_qubits <= limits.probability_qubits.value
        && circuit.num_qubits <= MAX_DENSE_EXPORT_QUBITS
    {
        Some(Probabilities::Dense(state.probabilities()))
    } else {
        None
    };

    let meas_map = circuit.measurement_map();
    let classical_bits = if meas_map.is_empty() {
        vec![false; circuit.num_classical_bits]
    } else {
        let mut bits = vec![false; circuit.num_classical_bits];
        let samples = state.sample_bitstrings(1, seed);
        if let Some(sample) = samples.first() {
            for &(q, c) in &meas_map {
                if c < bits.len() {
                    bits[c] = sample.get(q);
                }
            }
        }
        bits
    };

    Ok(RunOutcome {
        classical_bits,
        probabilities,
        metadata,
        saves: Vec::new(),
    })
}

/// Sample classical shot rows from an evolved [`AsSfgsState`].
pub(in crate::sim) fn sample_shots(
    state: &AsSfgsState,
    meas_map: &[(usize, usize)],
    num_classical_bits: usize,
    num_shots: usize,
    seed: u64,
) -> Vec<Vec<bool>> {
    if num_shots == 0 {
        return Vec::new();
    }
    let samples = state.sample_bitstrings(num_shots, seed);
    samples
        .iter()
        .map(|bs| {
            let mut row = vec![false; num_classical_bits];
            for &(q, c) in meas_map {
                if c < num_classical_bits {
                    row[c] = bs.get(q);
                }
            }
            row
        })
        .collect()
}

/// Sample packed classical bitstring counts from an evolved [`AsSfgsState`].
pub(in crate::sim) fn sample_counts(
    state: &AsSfgsState,
    meas_map: &[(usize, usize)],
    num_classical_bits: usize,
    num_shots: usize,
    seed: u64,
) -> HashMap<Vec<u64>, u64> {
    if num_shots == 0 {
        return HashMap::new();
    }
    let samples = state.sample_bitstrings(num_shots, seed);
    let words = num_classical_bits.div_ceil(64).max(1);
    let mut counts: HashMap<Vec<u64>, u64> = HashMap::new();
    for bs in &samples {
        let mut key = vec![0u64; words];
        for &(q, c) in meas_map {
            if c < num_classical_bits && bs.get(q) {
                key[c / 64] |= 1u64 << (c % 64);
            }
        }
        *counts.entry(key).or_insert(0) += 1;
    }
    counts
}

/// Evaluate all single-qubit Z marginals natively on an evolved [`AsSfgsState`].
pub(in crate::sim) fn execute_marginals(
    circuit: &Circuit,
    max_rank: usize,
    rule: RouteRule,
    limits: &ResolvedLimits,
) -> Result<MarginalsResult> {
    let mut state = AsSfgsState::simulate_for_sim(circuit, max_rank, limits.min_fidelity_estimate)?;
    let mut ez = Vec::with_capacity(circuit.num_qubits);
    for q in 0..circuit.num_qubits {
        ez.push(state.expectation_z(q));
    }
    Ok(MarginalsResult {
        marginals: expectations_to_marginals(&ez),
        metadata: state_metadata(&state, rule),
    })
}

/// Evaluate joint Pauli expectations natively on an evolved [`AsSfgsState`].
pub(in crate::sim) fn execute_expectations(
    circuit: &Circuit,
    observables: &[Vec<PauliTerm>],
    max_rank: usize,
    rule: RouteRule,
    limits: &ResolvedLimits,
) -> Result<ExpectationResult> {
    let mut state = AsSfgsState::simulate_for_sim(circuit, max_rank, limits.min_fidelity_estimate)?;
    let mut values = Vec::with_capacity(observables.len());
    for obs in observables {
        values.push(state.expectation_pauli(obs));
    }
    Ok(analytic_expectations(values, state_metadata(&state, rule)))
}

/// Evolve `circuit` and export its dense `2^n` statevector within `export_cap`.
pub(in crate::sim) fn execute_state_vector(
    circuit: &Circuit,
    max_rank: usize,
    rule: RouteRule,
    limits: &ResolvedLimits,
    require_exact: bool,
) -> Result<Vec<Complex64>> {
    check_diagnostic_width(
        "fermionic_gaussian",
        Diagnostic::StateVector,
        circuit.num_qubits,
        limits,
    )?;
    if circuit.num_qubits > MAX_DENSE_EXPORT_QUBITS {
        return Err(crate::backend::schmidt::export_cap_exceeded(
            "fermionic_gaussian",
            "a dense statevector".to_string(),
            circuit.num_qubits,
            limits,
        ));
    }
    let state = AsSfgsState::simulate_for_sim(circuit, max_rank, limits.min_fidelity_estimate)?;
    let metadata = state_metadata(&state, rule);
    ensure_exact_result(require_exact, &metadata)?;
    Ok(state.to_statevector())
}

/// Compute normalized `|<a|b>|^2` between two dense statevectors.
pub(in crate::sim) fn dense_overlap_sq(a: &[Complex64], b: &[Complex64]) -> f64 {
    let na: f64 = a.iter().map(Complex64::norm_sqr).sum();
    let nb: f64 = b.iter().map(Complex64::norm_sqr).sum();
    if na <= 1e-30 || nb <= 1e-30 {
        return 0.0;
    }
    let ip: Complex64 = a.iter().zip(b).map(|(x, y)| x.conj() * y).sum();
    (ip.norm_sqr() / (na * nb)).clamp(0.0, 1.0)
}
