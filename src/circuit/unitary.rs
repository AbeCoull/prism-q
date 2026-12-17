//! Arbitrary-width and controlled unitary builders for [`Circuit`].

use num_complex::Complex64;

use super::{Circuit, SmallVec};
use crate::error::{PrismError, Result};
use crate::gates::{Gate, MAX_UNITARY_QUBITS};

/// Validate `controls`, `control_values`, and `targets` against `num_qubits`,
/// returning the combined `[controls..., targets...]` qubit list on success.
pub(crate) fn validate_controlled_targets(
    controls: &[usize],
    control_values: &[bool],
    targets: &[usize],
    num_qubits: usize,
) -> Result<SmallVec<[usize; 8]>> {
    if controls.len() != control_values.len() {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "control_values length ({}) must match controls length ({})",
                control_values.len(),
                controls.len()
            ),
        });
    }
    if targets.is_empty() {
        return Err(PrismError::InvalidParameter {
            message: "controlled unitary requires at least one target qubit".into(),
        });
    }
    let all: SmallVec<[usize; 8]> = controls.iter().chain(targets.iter()).copied().collect();
    for (i, &q) in all.iter().enumerate() {
        if q >= num_qubits {
            return Err(PrismError::InvalidQubit {
                index: q,
                register_size: num_qubits,
            });
        }
        if all[..i].contains(&q) {
            return Err(PrismError::InvalidParameter {
                message: format!("qubit {q} named twice across controls and targets"),
            });
        }
    }
    Ok(all)
}

impl Circuit {
    fn flip_negative_controls(&mut self, controls: &[usize], control_values: &[bool]) {
        for (&ctrl, &val) in controls.iter().zip(control_values.iter()) {
            if !val {
                self.add_gate(Gate::X, &[ctrl]);
            }
        }
    }

    /// Append a `2^k x 2^k` unitary on `targets`, controlled on `controls` taking
    /// the matching `control_values` (`true` for `|1>`, `false` for `|0>`).
    ///
    /// Negative controls are wrapped with `X` gates before and after the positive
    /// controlled operation. Single-target operations lower to `Cu`/`Mcu` for any
    /// control count without building a `2^(c+k)` matrix; multi-target controlled
    /// unitaries build the `2^(c+k)` controlled unitary when `c + k <= MAX_UNITARY_QUBITS`.
    ///
    /// # Errors
    /// Returns `InvalidParameter` when `controls.len() != control_values.len()`,
    /// when any qubit is repeated across controls and targets, when `mat` fails
    /// unitary validation, or when a multi-target controlled matrix exceeds
    /// [`crate::gates::MAX_UNITARY_QUBITS`].
    /// Returns `InvalidQubit` when any control or target is out of range.
    pub fn add_controlled_unitary(
        &mut self,
        mat: Vec<Complex64>,
        controls: &[usize],
        control_values: &[bool],
        targets: &[usize],
    ) -> Result<()> {
        let all = validate_controlled_targets(controls, control_values, targets, self.num_qubits)?;
        let base_gate = Gate::unitary(mat, targets.len())?;

        if controls.is_empty() {
            let gate = match base_gate {
                Gate::Fused2q(m) => {
                    let flat: Vec<Complex64> =
                        m.iter().flat_map(|row| row.iter().copied()).collect();
                    crate::gates::diagonal_batch(&flat, targets).unwrap_or(Gate::Fused2q(m))
                }
                Gate::Unitary(data) => crate::gates::diagonal_batch(data.matrix(), targets)
                    .unwrap_or(Gate::Unitary(data)),
                other => other,
            };
            self.add_gate(gate, targets);
            return Ok(());
        }

        if targets.len() == 1 {
            let num_controls =
                u8::try_from(controls.len()).map_err(|_| PrismError::InvalidParameter {
                    message: "controlled unitary supports at most 255 controls".into(),
                })?;
            let m2 = base_gate.matrix_2x2();
            self.flip_negative_controls(controls, control_values);
            self.add_gate(Gate::mcu(m2, num_controls), &all);
            self.flip_negative_controls(controls, control_values);
            return Ok(());
        }

        let total = controls.len() + targets.len();
        if total > MAX_UNITARY_QUBITS {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "controlled multi-target unitary spans {total} qubits, above MAX_UNITARY_QUBITS ({MAX_UNITARY_QUBITS})"
                ),
            });
        }
        let target_dim = 1usize << targets.len();
        let full_dim = 1usize << total;
        let base_mat = base_gate
            .dense_matrix()
            .expect("base_gate from Gate::unitary always has a dense matrix");
        let mut full_mat = vec![Complex64::new(0.0, 0.0); full_dim * full_dim];
        for i in 0..full_dim {
            full_mat[i * full_dim + i] = Complex64::new(1.0, 0.0);
        }
        let block_start = full_dim - target_dim;
        for r in 0..target_dim {
            for c in 0..target_dim {
                full_mat[(block_start + r) * full_dim + (block_start + c)] =
                    base_mat[r * target_dim + c];
            }
        }
        let full_gate = Gate::unitary(full_mat, total)?;
        self.flip_negative_controls(controls, control_values);
        self.add_gate(full_gate, &all);
        self.flip_negative_controls(controls, control_values);
        Ok(())
    }
}
