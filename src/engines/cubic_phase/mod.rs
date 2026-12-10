//! Third-order phase-polynomial (`C_3`) state evolution and hypergraph Arf-Gauss
//! observable evaluation.
//!
//! Lifts GF(2) stabilizer arithmetic natively to the third level of the Clifford
//! hierarchy (`CCZ`, `Toffoli`, `CS`, `T`, `CZ`, `S`, `Z`, `CNOT`, `X`, `H`) without
//! expanding `CCZ` or `Toffoli` into `T` gates.

mod branch;
mod hypergraph;
mod state;
#[cfg(test)]
mod tests;

pub use hypergraph::HypergraphC3;
pub use state::CubicPhaseState;

#[cfg(test)]
use crate::circuit::{Circuit, Instruction};
#[cfg(test)]
use crate::error::PrismError;
#[cfg(test)]
use crate::gates::Gate;
#[cfg(test)]
use crate::observable::PauliObservable;
#[cfg(test)]
use crate::pauli::PauliTerm;

const MAX_EXPORT_QUBITS: usize = 24;
const PHASE_ANGLE_EPS: f64 = 1e-11;
const MATRIX_MATCH_EPS: f64 = 1e-11;
const MAX_QUANTIZE_STEPS: f64 = 35_184_372_088_832.0;

/// Resource caps for [`CubicPhaseState`].
#[derive(Clone, Copy, Debug)]
pub struct CubicPhaseOptions {
    /// Maximum number of active `P_3` branches before declining with [`crate::error::PrismError::BackendUnsupported`].
    pub max_rank: usize,
    /// Maximum number of sparse cubic triples per branch before declining.
    pub max_cubic_terms: usize,
}

impl Default for CubicPhaseOptions {
    fn default() -> Self {
        Self {
            max_rank: 1024,
            max_cubic_terms: 16_384,
        }
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::hypergraph::{
        bit_words_clear, bit_words_first_one, bit_words_flip, bit_words_get, bit_words_is_zero,
        bit_words_len, bit_words_set, bit_words_xor,
    };

    #[kani::proof]
    #[kani::unwind(4)]
    fn cubic_phase_bit_row_ops_in_bounds() {
        let n: usize = kani::any();
        kani::assume((1..=128).contains(&n));
        let i: usize = kani::any();
        let j: usize = kani::any();
        kani::assume(i < n && j < n);

        let word_len = bit_words_len(n);
        assert!(word_len == 1 || word_len == 2);
        let mut buf = [0u64; 2];
        let row = &mut buf[..word_len];

        assert!(bit_words_is_zero(row));
        assert_eq!(bit_words_first_one(row), None);

        bit_words_set(row, i);
        assert!(bit_words_get(row, i));
        assert!(!bit_words_is_zero(row));
        assert_eq!(bit_words_first_one(row), Some(i));

        bit_words_set(row, j);
        assert!(bit_words_get(row, j));
        assert_eq!(bit_words_first_one(row), Some(i.min(j)));

        let saved = [row[0], if word_len == 2 { row[1] } else { 0 }];
        bit_words_xor(row, &saved[..word_len]);
        assert!(bit_words_is_zero(row));

        bit_words_flip(row, i);
        assert!(bit_words_get(row, i));
        bit_words_clear(row, i);
        assert!(!bit_words_get(row, i));
    }
}
