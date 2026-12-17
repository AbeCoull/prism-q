//! Native projection, measurement, and session helpers for [`StabilizerBackend`].

use rand_chacha::ChaCha8Rng;

use super::StabilizerBackend;
use crate::error::{PrismError, Result};

impl StabilizerBackend {
    /// Project `qubit` onto computational basis `outcome` (`false` for `|0>`,
    /// `true` for `|1>`), returning the exact Born-rule probability (`0.5` or `1.0`).
    ///
    /// # Errors
    /// Returns `InvalidQubit` if `qubit >= self.n`.
    /// Returns `InvalidParameter` if the outcome has probability 0 (state unchanged).
    /// Returns `BackendUnsupported` if `normalize == false` on a random (0.5) outcome.
    pub(crate) fn project_qubit(
        &mut self,
        qubit: usize,
        outcome: bool,
        normalize: bool,
    ) -> Result<f64> {
        if qubit >= self.n {
            return Err(PrismError::InvalidQubit {
                index: qubit,
                register_size: self.n,
            });
        }
        self.ensure_destabilizers();
        let n = self.n;
        let word = qubit / 64;
        let bit_mask = 1u64 << (qubit % 64);
        let stride = self.stride();

        let mut pivot: Option<usize> = None;
        for i in n..2 * n {
            if self.xz[i * stride + word] & bit_mask != 0 {
                pivot = Some(i);
                break;
            }
        }

        if let Some(p_row) = pivot {
            if !normalize {
                return Err(PrismError::BackendUnsupported {
                    backend: "Stabilizer".into(),
                    operation: "unnormalized projection onto a 50/50 outcome".into(),
                });
            }
            self.sgi_stale = true;
            let prev_len = self.classical_bits.len();
            self.classical_bits.push(false);
            let prev_forced = self.forced_outcome;
            self.forced_outcome = Some(outcome);
            self.measure_random(p_row, word, bit_mask, prev_len);
            self.forced_outcome = prev_forced;
            self.classical_bits.truncate(prev_len);
            Ok(0.5)
        } else {
            let scratch = 2 * n;
            self.zero_row(scratch);
            for i in 0..n {
                if self.xz[i * stride + word] & bit_mask != 0 {
                    self.rowmul(scratch, i + n);
                }
            }
            let det = self.phase[scratch];
            if det != outcome {
                return Err(PrismError::InvalidParameter {
                    message: format!(
                        "impossible postselection: qubit {qubit} has probability 0.000e0 for outcome {}",
                        usize::from(outcome)
                    ),
                });
            }
            Ok(1.0)
        }
    }

    pub(crate) fn measure_qubit_native(&mut self, qubit: usize) -> Result<bool> {
        if qubit >= self.n {
            return Err(PrismError::InvalidQubit {
                index: qubit,
                register_size: self.n,
            });
        }
        self.ensure_destabilizers();
        let prev_len = self.classical_bits.len();
        self.classical_bits.push(false);
        self.measure_qubit(qubit, prev_len);
        let outcome = self.classical_bits[prev_len];
        self.classical_bits.truncate(prev_len);
        Ok(outcome)
    }

    pub(crate) fn memory_usage_bytes(&self) -> usize {
        self.xz.capacity() * std::mem::size_of::<u64>()
            + self.phase.capacity() * std::mem::size_of::<bool>()
            + self.classical_bits.capacity() * std::mem::size_of::<bool>()
    }

    pub(crate) fn rng(&self) -> &ChaCha8Rng {
        &self.rng
    }

    pub(crate) fn rng_mut(&mut self) -> &mut ChaCha8Rng {
        &mut self.rng
    }

    pub(crate) fn set_rng(&mut self, rng: ChaCha8Rng) {
        self.rng = rng;
    }
}
