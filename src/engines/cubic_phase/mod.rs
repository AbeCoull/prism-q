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
    use super::hypergraph::BitRow;

    #[kani::proof]
    #[kani::unwind(4)]
    fn cubic_phase_bit_row_ops_in_bounds() {
        let n: usize = kani::any();
        kani::assume((1..=128).contains(&n));
        let i: usize = kani::any();
        let j: usize = kani::any();
        kani::assume(i < n && j < n);

        let mut row = BitRow::zeros(n);
        assert!(row.is_zero());
        assert_eq!(row.first_one(), None);

        row.set(i);
        assert!(row.get(i));
        assert!(!row.is_zero());
        assert_eq!(row.first_one(), Some(i));

        row.set(j);
        assert!(row.get(j));
        assert_eq!(row.first_one(), Some(i.min(j)));

        let saved = row.clone();
        row.xor_with(&saved);
        assert!(row.is_zero());

        row.flip(i);
        assert!(row.get(i));
        row.clear(i);
        assert!(!row.get(i));
    }
}
