//! Huang-Kueng-Preskill derandomized local Pauli measurement schedules.
//!
//! Implements the greedy derandomization algorithm of Huang, Kueng, and Preskill
//! (PRL 127, 030503, 2021), deterministically selecting local Pauli bases
//! `B[m, q] in {X, Y, Z}` to minimize the pessimistic confidence bound over a
//! target [`PauliObservable`].

use crate::error::{PrismError, Result};
use crate::observable::PauliObservable;
use crate::pauli::PauliAxis;

/// Default confidence parameter `eta` in `(0, 1)` for HKP derandomization.
pub(crate) const DEFAULT_DERANDOMIZE_ETA: f64 = 0.9;

#[inline(always)]
fn axis_index(axis: PauliAxis) -> usize {
    match axis {
        PauliAxis::X => 0,
        PauliAxis::Y => 1,
        PauliAxis::Z => 2,
    }
}

/// Generate a deterministic `num_snapshots x num_qubits` local Pauli basis
/// schedule `(basis_x, basis_z)` tailored to `observable`.
pub(crate) fn derandomize_local_pauli_bases(
    num_qubits: usize,
    observable: &PauliObservable,
    num_snapshots: usize,
    eta: f64,
) -> Result<(Vec<u64>, Vec<u64>)> {
    if !eta.is_finite() || eta <= 0.0 || eta >= 1.0 {
        return Err(PrismError::InvalidParameter {
            message: format!("derandomization eta must be finite and in (0, 1), got {eta}"),
        });
    }
    let (_, non_id) = observable.split_identity();
    if non_id.num_terms() == 0 {
        return Err(PrismError::InvalidParameter {
            message: "DerandomizedPauli requires an observable with at least one non-identity term"
                .to_string(),
        });
    }
    for (_, factors) in non_id.terms() {
        crate::observable::validate_observable(factors, num_qubits)?;
    }

    let n_words = num_qubits.div_ceil(64);
    let mut basis_x = vec![0u64; num_snapshots * n_words];
    let mut basis_z = vec![0u64; num_snapshots * n_words];
    if num_qubits == 0 || num_snapshots == 0 {
        return Ok((basis_x, basis_z));
    }

    let num_obs = non_id.num_terms();
    let weights: Vec<usize> = non_id.terms().iter().map(|(_, f)| f.len()).collect();
    // Weight confidence terms proportionally to |coeff| so larger Hamiltonian terms
    // receive proportionally more covering snapshots.
    let coeff_weights: Vec<f64> = non_id
        .terms()
        .iter()
        .map(|(c, _)| c.abs().max(1e-6))
        .collect();

    // Precompute inverted adjacency list: for each qubit q, list (obs_idx, required_axis_idx).
    let mut qubit_to_obs: Vec<Vec<(usize, usize)>> = vec![Vec::new(); num_qubits];
    for (l, (_, factors)) in non_id.terms().iter().enumerate() {
        for f in factors {
            qubit_to_obs[f.qubit].push((l, axis_index(f.axis)));
        }
    }

    let nu = 1.0 - (-0.5 * eta).exp();
    let half_eta = 0.5 * eta;

    // Precompute future-snapshot factor `1 - nu * 3^{-w}` per observable.
    let future_base: Vec<f64> = weights
        .iter()
        .map(|&w| 1.0 - nu * 3.0_f64.powi(-(w as i32)))
        .collect();

    let mut num_hits = vec![0usize; num_obs];
    let mut rem_weight = vec![0usize; num_obs];
    let mut mismatched = vec![false; num_obs];

    for m in 0..num_snapshots {
        let rem_future = (num_snapshots - 1 - m) as i32;
        rem_weight.copy_from_slice(&weights);
        mismatched.fill(false);

        // Precompute base multiplier `coeff_w * exp(-eta/2 * hits) * (1 - nu 3^{-w})^{M - 1 - m}`
        // for each observable during snapshot `m`.
        let base_cost: Vec<f64> = (0..num_obs)
            .map(|l| {
                coeff_weights[l]
                    * (-half_eta * num_hits[l] as f64).exp()
                    * future_base[l].powi(rem_future)
            })
            .collect();

        let row_off = m * n_words;
        for (q, affected) in qubit_to_obs.iter().enumerate().take(num_qubits) {
            let chosen = if affected.is_empty() {
                // Qubit not touched by any term; default to Z.
                2usize
            } else {
                let mut scores = [0.0f64; 3];
                for &(l, req_axis) in affected {
                    if mismatched[l] {
                        continue;
                    }
                    let bc = base_cost[l];
                    let rw = rem_weight[l];
                    // If chosen == req_axis: remaining weight drops by 1 -> factor (1 - nu * 3^{-(rw-1)}).
                    // If chosen != req_axis: observable mismatches this snapshot -> factor 1.0.
                    let match_factor = 1.0 - nu * 3.0_f64.powi(-((rw - 1) as i32));
                    for (a, score) in scores.iter_mut().enumerate() {
                        *score += if a == req_axis { bc * match_factor } else { bc };
                    }
                }
                // Deterministic tie-breaking: X (0) < Y (1) < Z (2).
                let mut best = 0usize;
                if scores[1] < scores[best] - 1e-15 {
                    best = 1;
                }
                if scores[2] < scores[best] - 1e-15 {
                    best = 2;
                }
                best
            };

            let w = row_off + (q >> 6);
            let mask = 1u64 << (q & 63);
            match chosen {
                0 => basis_x[w] |= mask,
                1 => {
                    basis_x[w] |= mask;
                    basis_z[w] |= mask;
                }
                _ => basis_z[w] |= mask,
            }

            for &(l, req_axis) in affected {
                if mismatched[l] {
                    continue;
                }
                if chosen == req_axis {
                    rem_weight[l] -= 1;
                } else {
                    mismatched[l] = true;
                }
            }
        }

        for l in 0..num_obs {
            if !mismatched[l] {
                num_hits[l] += 1;
            }
        }
    }

    Ok((basis_x, basis_z))
}
