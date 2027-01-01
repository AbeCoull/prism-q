//! Unitary-tableau Heisenberg conjugation and symplectic inversion for
//! [`StabilizerBackend`].

use std::borrow::Cow;

use super::{StabilizerBackend, kernels};
use crate::backend::Backend;
use crate::error::{PrismError, Result};
use crate::pauli::PauliTerm;

impl StabilizerBackend {
    /// Forward symplectic Heisenberg conjugation `U P U^dagger` of a Pauli string
    /// using this tableau's generators, returning `(conjugated_terms, sign)` with
    /// `sign in {-1, +1}`.
    ///
    /// # Errors
    /// Returns `BackendUnsupported` if this backend was created or evolved in
    /// lazy destabilizer mode, `InvalidQubit` if a factor index is out of range,
    /// or `InvalidParameter` if a qubit appears more than once in `pauli`.
    pub fn conjugate_pauli(&self, pauli: &[PauliTerm]) -> Result<(Vec<PauliTerm>, i8)> {
        let (xz, phase) = self.unitary_tableau_rows("conjugate_pauli")?;
        let nw = self.num_words;
        let mut term = vec![0u64; 2 * nw];
        kernels::rowops::pack_pauli_string(pauli, self.n, nw, &mut term)?;
        let mut out = vec![0u64; 2 * nw];
        let neg = kernels::rowops::conjugate_pauli_packed(
            &xz,
            &phase,
            self.n,
            nw,
            &term[..nw],
            &term[nw..],
            &mut out,
        );
        let terms = kernels::rowops::unpack_pauli_string(&out[..nw], &out[nw..], self.n);
        Ok((terms, if neg { -1 } else { 1 }))
    }

    /// Inverse symplectic Heisenberg conjugation `U^dagger P U` of a Pauli string.
    ///
    /// # Errors
    /// Returns `BackendUnsupported` if this backend was created or evolved in
    /// lazy destabilizer mode, `InvalidQubit` if a factor index is out of range,
    /// or `InvalidParameter` if a qubit appears more than once in `pauli`.
    pub fn conjugate_pauli_inverse(&self, pauli: &[PauliTerm]) -> Result<(Vec<PauliTerm>, i8)> {
        let inv = self.invert_tableau_for("conjugate_pauli_inverse")?;
        inv.conjugate_pauli(pauli)
    }

    /// Invert this Clifford unitary tableau `T(U)` into `T(U^dagger)` via exact
    /// symplectic inversion `S^{-1} = Omega S^T Omega` and phase resolution.
    ///
    /// # Errors
    /// Returns `BackendUnsupported` if this backend was created or evolved in
    /// lazy destabilizer mode.
    pub fn invert_tableau(&self) -> Result<Self> {
        self.invert_tableau_for("invert_tableau")
    }

    fn invert_tableau_for(&self, operation: &str) -> Result<Self> {
        let (xz, phase) = self.unitary_tableau_rows(operation)?;
        let (inv_xz, inv_phase) =
            kernels::rowops::invert_unitary_tableau(&xz, &phase, self.n, self.num_words);
        let mut out = Self::with_limits(0, &self.limits);
        out.n = self.n;
        out.num_words = self.num_words;
        out.xz = inv_xz;
        out.phase = inv_phase;
        out.classical_bits = vec![false; self.classical_bits.len()];
        out.lazy_destab = false;
        out.unitary_tracked = true;
        out.gate_row_start = 0;
        out.sgi_stale = true;
        Ok(out)
    }

    /// Construct the inverted stabilizer state `U^dagger |b>` directly from this
    /// unitary tableau `T(U)` and bit-packed outcome `outcome_bits`.
    ///
    /// # Errors
    /// Returns `BackendUnsupported` if this backend was created or evolved in
    /// lazy destabilizer mode.
    pub fn inverted_basis_state(&self, outcome_bits: &[u64]) -> Result<Self> {
        let mut inv = self.invert_tableau_for("inverted_basis_state")?;
        for q in 0..self.n {
            let w = q >> 6;
            if w < outcome_bits.len() && ((outcome_bits[w] >> (q & 63)) & 1) == 1 {
                inv.phase[self.n + q] ^= true;
            }
        }
        Ok(inv)
    }

    /// Tableau rows for a unitary-tableau query (`conjugate_pauli`,
    /// `conjugate_pauli_inverse`, `invert_tableau`, `inverted_basis_state`).
    ///
    /// Requires eager destabilizer tracking so rows `0..n` hold `U X_q U^dagger`
    /// and rows `n..2n` hold `U Z_q U^dagger`. Rejects tableaux created or
    /// evolved in lazy destabilizer mode because materialization rebuilds a
    /// state-equivalent basis rather than the unitary `U`.
    pub(super) fn unitary_tableau_rows(
        &self,
        operation: &str,
    ) -> Result<kernels::rowops::TableauRows<'_>> {
        if self.lazy_destab || !self.unitary_tracked {
            return Err(PrismError::BackendUnsupported {
                backend: self.name().to_string(),
                operation: format!(
                    "{operation} requires eager destabilizers to track the full Clifford unitary; \
                     construct with StabilizerBackend::new instead of StabilizerBackend::new_lazy"
                ),
            });
        }
        #[cfg(feature = "gpu")]
        if self.gpu_tableau.is_some() {
            let (xz, phase) = self.copy_device_tableau_with_pending()?;
            return Ok((Cow::Owned(xz), Cow::Owned(phase)));
        }
        Ok((Cow::Borrowed(&self.xz), Cow::Borrowed(&self.phase)))
    }
}
