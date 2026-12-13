//! Signed-Clifford prefix tracker for the CAMPS path.
//!
//! Holds a Clifford `C` as its inverse tableau `inv_x[q] = C† X_q C` and
//! `inv_z[q] = C† Z_q C`, each a Pauli row times `i^phase4`. Settled rows of Hermitian
//! images have `phase4` of `0` or `2`; `1` or `3` occurs only inside a `rowmul` and clears
//! by the end of the gate.
//!
//! The OFD disentangler reads `C† Z_q C` directly from the inverse-tableau row, and
//! final-observable evaluation `⟨ψ| O |ψ⟩ = ⟨ψ'| C† O C |ψ'⟩` factors `O` into
//! single-qubit `X`/`Z` components read from the same rows.
//!
//! Per-gate updates use `new inv_x[q] = C† (U X_q U†) C` (and likewise for Z), expanded
//! by linearity over the existing rows, which composes sequential state gates as
//! `C ← U·C`.

use crate::backend::stabilizer::kernels::rowmul_words_cached;
use crate::gates::Gate;

/// Packed signed Pauli row. `(x, z)` bits give the letter directly ((0,0)=I, (1,0)=X,
/// (0,1)=Z, (1,1)=Y) and `phase4` the `i^{phase4}` factor, the same conventions as
/// `SignedPauli` in [`crate::sim::stabilizer_rank`]; keep the two in sync. This one packs
/// rows into `Vec<u64>` and composes full tableaus with `rowmul`; that one stores dense
/// `Vec<bool>` and forward-conjugates a single string.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SignedPauli {
    pub x: Vec<u64>,
    pub z: Vec<u64>,
    pub phase4: u8,
}

impl SignedPauli {
    fn zero(num_words: usize) -> Self {
        Self {
            x: vec![0u64; num_words],
            z: vec![0u64; num_words],
            phase4: 0,
        }
    }

    /// Overwrite bit words and phase from `src`, reusing existing word buffers.
    pub(crate) fn copy_from(&mut self, src: &Self) {
        self.x.clone_from(&src.x);
        self.z.clone_from(&src.z);
        self.phase4 = src.phase4;
    }

    #[inline(always)]
    fn get_x(&self, q: usize) -> bool {
        (self.x[q >> 6] >> (q & 63)) & 1 == 1
    }

    #[inline(always)]
    fn get_z(&self, q: usize) -> bool {
        (self.z[q >> 6] >> (q & 63)) & 1 == 1
    }

    #[inline(always)]
    fn set_x(&mut self, q: usize, b: bool) {
        let m = 1u64 << (q & 63);
        if b {
            self.x[q >> 6] |= m;
        } else {
            self.x[q >> 6] &= !m;
        }
    }

    #[inline(always)]
    fn set_z(&mut self, q: usize, b: bool) {
        let m = 1u64 << (q & 63);
        if b {
            self.z[q >> 6] |= m;
        } else {
            self.z[q >> 6] &= !m;
        }
    }

    pub fn pauli_at(&self, q: usize) -> PauliKind {
        match (self.get_x(q), self.get_z(q)) {
            (false, false) => PauliKind::I,
            (true, false) => PauliKind::X,
            (true, true) => PauliKind::Y,
            (false, true) => PauliKind::Z,
        }
    }

    /// Collect the non-identity letters as MPS Pauli-axis factors, ready
    /// for [`crate::backend::mps::MpsBackend::pauli_expectation`].
    pub(crate) fn mps_factors(&self, n: usize) -> Vec<(usize, crate::backend::mps::MpsPauliAxis)> {
        (0..n)
            .filter_map(|q| self.pauli_at(q).to_mps_axis().map(|axis| (q, axis)))
            .collect()
    }

    #[inline]
    pub(crate) fn is_identity(&self) -> bool {
        self.x.iter().all(|&w| w == 0) && self.z.iter().all(|&w| w == 0)
    }

    #[inline]
    pub(crate) fn is_z_only(&self) -> bool {
        self.x.iter().all(|&w| w == 0)
    }

    #[inline]
    pub(crate) fn anticommutes_with(&self, other: &SignedPauli) -> bool {
        let mut parity = 0u64;
        for w in 0..self.x.len() {
            parity ^= (self.x[w] & other.z[w]) ^ (self.z[w] & other.x[w]);
        }
        (parity.count_ones() & 1) == 1
    }

    /// Conjugate this row in place as `U† R U` for a supported Clifford gate.
    pub(crate) fn fold_right_state_gate(
        &mut self,
        gate: &Gate,
        targets: &[usize],
    ) -> Result<(), &'static str> {
        match gate {
            Gate::Id => Ok(()),
            Gate::H => {
                self.fold_right_h(targets[0]);
                Ok(())
            }
            Gate::S => {
                self.fold_right_s(targets[0]);
                Ok(())
            }
            Gate::Sdg => {
                self.fold_right_sdg(targets[0]);
                Ok(())
            }
            Gate::X => {
                self.fold_right_x(targets[0]);
                Ok(())
            }
            Gate::Y => {
                self.fold_right_y(targets[0]);
                Ok(())
            }
            Gate::Z => {
                self.fold_right_z(targets[0]);
                Ok(())
            }
            Gate::Cx => {
                self.fold_right_cx(targets[0], targets[1]);
                Ok(())
            }
            Gate::Cz => {
                self.fold_right_cz(targets[0], targets[1]);
                Ok(())
            }
            Gate::T
            | Gate::Tdg
            | Gate::SX
            | Gate::SXdg
            | Gate::Rx(_)
            | Gate::Ry(_)
            | Gate::Rz(_)
            | Gate::P(_)
            | Gate::Rzz(_)
            | Gate::Swap
            | Gate::Cu(_)
            | Gate::Mcu(_)
            | Gate::Fused(_)
            | Gate::BatchPhase(_)
            | Gate::BatchRzz(_)
            | Gate::DiagonalBatch(_)
            | Gate::MultiFused(_)
            | Gate::Fused2q(_)
            | Gate::Multi2q(_)
            | Gate::QftBlock { .. }
            | Gate::PauliRot(_)
            | Gate::MultiPauliRot(_)
            | Gate::Unitary(_) => Err("gate not supported in fold_right_state_gate"),
        }
    }

    #[inline]
    pub(crate) fn fold_right_h(&mut self, p: usize) {
        let xp = self.get_x(p);
        let zp = self.get_z(p);
        self.set_x(p, zp);
        self.set_z(p, xp);
        if xp && zp {
            self.phase4 = (self.phase4 + 2) & 3;
        }
    }

    #[inline]
    pub(crate) fn fold_right_s(&mut self, p: usize) {
        if self.get_x(p) {
            let had_z = self.get_z(p);
            self.set_z(p, !had_z);
            if !had_z {
                self.phase4 = (self.phase4 + 2) & 3;
            }
        }
    }

    #[inline]
    pub(crate) fn fold_right_sdg(&mut self, p: usize) {
        if self.get_x(p) {
            let had_z = self.get_z(p);
            self.set_z(p, !had_z);
            if had_z {
                self.phase4 = (self.phase4 + 2) & 3;
            }
        }
    }

    #[inline]
    pub(crate) fn fold_right_x(&mut self, p: usize) {
        if self.get_z(p) {
            self.phase4 = (self.phase4 + 2) & 3;
        }
    }

    #[inline]
    pub(crate) fn fold_right_y(&mut self, p: usize) {
        if self.get_x(p) ^ self.get_z(p) {
            self.phase4 = (self.phase4 + 2) & 3;
        }
    }

    #[inline]
    pub(crate) fn fold_right_z(&mut self, p: usize) {
        if self.get_x(p) {
            self.phase4 = (self.phase4 + 2) & 3;
        }
    }

    #[inline]
    pub(crate) fn fold_right_cx(&mut self, c: usize, t: usize) {
        let xc = self.get_x(c);
        let zc = self.get_z(c);
        let xt = self.get_x(t);
        let zt = self.get_z(t);
        if xc && zt && (xt ^ zc ^ true) {
            self.phase4 = (self.phase4 + 2) & 3;
        }
        if xc {
            self.set_x(t, !xt);
        }
        if zt {
            self.set_z(c, !zc);
        }
    }

    #[inline]
    pub(crate) fn fold_right_cz(&mut self, a: usize, b: usize) {
        self.fold_right_h(b);
        self.fold_right_cx(a, b);
        self.fold_right_h(b);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PauliKind {
    I,
    X,
    Y,
    Z,
}

impl PauliKind {
    /// Map a Pauli letter to its MPS axis, or `None` for identity.
    pub(crate) fn to_mps_axis(self) -> Option<crate::backend::mps::MpsPauliAxis> {
        use crate::backend::mps::MpsPauliAxis;
        match self {
            PauliKind::I => None,
            PauliKind::X => Some(MpsPauliAxis::X),
            PauliKind::Y => Some(MpsPauliAxis::Y),
            PauliKind::Z => Some(MpsPauliAxis::Z),
        }
    }
}

/// `dst ← (i^extra_phase4) · dst · src`. The word kernel returns the `i` exponent of
/// `src · dst`, the negation of the exponent of `dst · src`.
fn rowmul_into(dst: &mut SignedPauli, src: &SignedPauli, extra_phase4: u8) {
    let src_dst = rowmul_words_cached(&mut dst.x, &mut dst.z, &src.x, &src.z, 0);
    let total = u64::from(dst.phase4) + u64::from(src.phase4) + u64::from(extra_phase4);
    dst.phase4 = (total.wrapping_sub(src_dst) & 3) as u8;
}

/// `rows[dst] ← (i^extra_phase4) · rows[dst] · rows[src]` for distinct `dst` and `src`,
/// without cloning either row.
fn rowmul_within(rows: &mut [SignedPauli], dst: usize, src: usize, extra_phase4: u8) {
    debug_assert_ne!(dst, src, "rowmul_within requires distinct rows");
    let hi = dst.max(src);
    let (left, right) = rows.split_at_mut(hi);
    if dst < src {
        rowmul_into(&mut left[dst], &right[0], extra_phase4);
    } else {
        rowmul_into(&mut right[0], &left[src], extra_phase4);
    }
}

#[derive(Clone, Debug)]
pub(crate) struct SignedCliffordPrefix {
    num_qubits: usize,
    pub(crate) inv_x: Vec<SignedPauli>,
    pub(crate) inv_z: Vec<SignedPauli>,
}

impl SignedCliffordPrefix {
    pub fn identity(num_qubits: usize) -> Self {
        let num_words = num_qubits.div_ceil(64).max(1);
        let mut inv_x = Vec::with_capacity(num_qubits);
        let mut inv_z = Vec::with_capacity(num_qubits);
        for q in 0..num_qubits {
            let mut x = SignedPauli::zero(num_words);
            x.set_x(q, true);
            inv_x.push(x);
            let mut z = SignedPauli::zero(num_words);
            z.set_z(q, true);
            inv_z.push(z);
        }
        Self {
            num_qubits,
            inv_x,
            inv_z,
        }
    }

    pub fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    pub fn conjugate_z(&self, q: usize) -> SignedPauli {
        self.inv_z[q].clone()
    }

    #[cfg(test)]
    pub fn conjugate_x(&self, q: usize) -> SignedPauli {
        self.inv_x[q].clone()
    }

    /// Return `C† Y_q C = i · (C† X_q C)(C† Z_q C)`.
    pub(crate) fn conjugate_y(&self, q: usize) -> SignedPauli {
        let mut row = self.inv_x[q].clone();
        rowmul_into(&mut row, &self.inv_z[q], 1);
        row
    }

    /// Conjugate a tensor product of single-qubit Paulis `C† (⊗_k P_k) C`.
    pub(crate) fn conjugate_pauli_axes(
        &self,
        targets: &[usize],
        axes: &[crate::pauli::PauliAxis],
    ) -> SignedPauli {
        use crate::pauli::PauliAxis;
        let num_words = self.num_qubits.div_ceil(64).max(1);
        let mut combined = SignedPauli::zero(num_words);
        for (&q, &axis) in targets.iter().zip(axes) {
            match axis {
                PauliAxis::Z => rowmul_into(&mut combined, &self.inv_z[q], 0),
                PauliAxis::X => rowmul_into(&mut combined, &self.inv_x[q], 0),
                PauliAxis::Y => {
                    rowmul_into(&mut combined, &self.inv_x[q], 1);
                    rowmul_into(&mut combined, &self.inv_z[q], 0);
                }
            }
        }
        combined
    }

    /// Return `C† (Π_k P_k) C` for a product of single-qubit Pauli terms.
    pub(crate) fn conjugate_pauli(&self, terms: &[crate::pauli::PauliTerm]) -> SignedPauli {
        use crate::pauli::PauliAxis;
        let num_words = self.num_qubits.div_ceil(64).max(1);
        let mut combined = SignedPauli::zero(num_words);
        for term in terms {
            match term.axis {
                PauliAxis::Z => rowmul_into(&mut combined, &self.inv_z[term.qubit], 0),
                PauliAxis::X => rowmul_into(&mut combined, &self.inv_x[term.qubit], 0),
                PauliAxis::Y => {
                    let row = self.conjugate_y(term.qubit);
                    rowmul_into(&mut combined, &row, 0);
                }
            }
        }
        combined
    }

    /// Right-compose `C <- C * V` for the Clifford rotation `V = exp(-i * (k * pi/4) * P)`
    /// with unsigned Hermitian Pauli `p` (`p.phase4 == 0`) and `quarter_turns` in `1..=3`.
    pub(crate) fn fold_right_pauli_clifford(&mut self, p: &SignedPauli, quarter_turns: u8) {
        debug_assert_eq!(
            p.phase4, 0,
            "Pauli axis for Clifford absorption must be unsigned"
        );
        debug_assert!(matches!(quarter_turns, 1..=3));
        for row in self.inv_x.iter_mut().chain(self.inv_z.iter_mut()) {
            if !row.anticommutes_with(p) {
                continue;
            }
            match quarter_turns {
                1 => rowmul_into(row, p, 3),
                2 => row.phase4 = (row.phase4 + 2) & 3,
                3 => rowmul_into(row, p, 1),
                _ => unreachable!(),
            }
        }
    }

    /// Return true when `inv_x[q] = +X_q` and `inv_z[q] = +Z_q` for every qubit.
    pub(crate) fn is_identity(&self) -> bool {
        let num_words = self.num_qubits.div_ceil(64).max(1);
        for q in 0..self.num_qubits {
            let rx = &self.inv_x[q];
            let rz = &self.inv_z[q];
            if rx.phase4 != 0 || rz.phase4 != 0 {
                return false;
            }
            let target_word = q >> 6;
            let target_mask = 1u64 << (q & 63);
            for w in 0..num_words {
                let want = if w == target_word { target_mask } else { 0 };
                if rx.x[w] != want || rx.z[w] != 0 || rz.x[w] != 0 || rz.z[w] != want {
                    return false;
                }
            }
        }
        true
    }

    pub fn apply_state_gate(&mut self, gate: &Gate, targets: &[usize]) -> Result<(), &'static str> {
        match gate {
            Gate::Id => Ok(()),
            Gate::H => {
                self.apply_h(targets[0]);
                Ok(())
            }
            Gate::S => {
                self.apply_s(targets[0]);
                Ok(())
            }
            Gate::Sdg => {
                self.apply_sdg(targets[0]);
                Ok(())
            }
            Gate::SX => {
                self.apply_sx(targets[0]);
                Ok(())
            }
            Gate::SXdg => {
                self.apply_sxdg(targets[0]);
                Ok(())
            }
            Gate::X => {
                self.apply_x(targets[0]);
                Ok(())
            }
            Gate::Y => {
                self.apply_y(targets[0]);
                Ok(())
            }
            Gate::Z => {
                self.apply_z(targets[0]);
                Ok(())
            }
            Gate::Cx => {
                self.apply_cx(targets[0], targets[1]);
                Ok(())
            }
            Gate::Cz => {
                self.apply_cz(targets[0], targets[1]);
                Ok(())
            }
            Gate::Swap => {
                self.apply_swap(targets[0], targets[1]);
                Ok(())
            }
            _ => Err("non-Clifford gate cannot be absorbed into the SignedCliffordPrefix"),
        }
    }

    fn apply_h(&mut self, p: usize) {
        std::mem::swap(&mut self.inv_x[p], &mut self.inv_z[p]);
    }

    fn apply_s(&mut self, p: usize) {
        // State-gate S: new inv_x[p] = C† (S† X S) C = C† (-Y) C = -i X Z propagated.
        rowmul_into(&mut self.inv_x[p], &self.inv_z[p], 3);
    }

    fn apply_sdg(&mut self, p: usize) {
        // State-gate Sdg: new inv_x[p] = C† (S X S†) C = C† Y C = i X Z propagated.
        rowmul_into(&mut self.inv_x[p], &self.inv_z[p], 1);
    }

    fn apply_sx(&mut self, p: usize) {
        // State-gate SX: new inv_z[p] = C† (SX† Z SX) C = C† Y C.
        // Rowmul order here is inv_z[p] · inv_x[p] = Z·X = iY, so landing on
        // +Y needs an extra `i^3 = -i` factor: (-i)·iY = Y.
        rowmul_into(&mut self.inv_z[p], &self.inv_x[p], 3);
    }

    fn apply_sxdg(&mut self, p: usize) {
        // State-gate SXdg: new inv_z[p] = C† (-Y) C. With Z·X = iY order and
        // an extra factor `i`: i · iY = -Y.
        rowmul_into(&mut self.inv_z[p], &self.inv_x[p], 1);
    }

    fn apply_x(&mut self, p: usize) {
        // X X X = X, X Z X = -Z → flip inv_z[p] sign (phase4 += 2)
        self.inv_z[p].phase4 = (self.inv_z[p].phase4 + 2) & 3;
    }

    fn apply_y(&mut self, p: usize) {
        self.inv_x[p].phase4 = (self.inv_x[p].phase4 + 2) & 3;
        self.inv_z[p].phase4 = (self.inv_z[p].phase4 + 2) & 3;
    }

    fn apply_z(&mut self, p: usize) {
        self.inv_x[p].phase4 = (self.inv_x[p].phase4 + 2) & 3;
    }

    fn apply_cx(&mut self, ctrl: usize, tgt: usize) {
        // CX X_c CX = X_c X_t → new inv_x[c] = inv_x[c] · inv_x[t]
        // CX X_t CX = X_t → unchanged
        // CX Z_c CX = Z_c → unchanged
        // CX Z_t CX = Z_c Z_t → new inv_z[t] = inv_z[c] · inv_z[t]
        rowmul_within(&mut self.inv_x, ctrl, tgt, 0);
        rowmul_within(&mut self.inv_z, tgt, ctrl, 0);
    }

    fn apply_cz(&mut self, a: usize, b: usize) {
        // CZ X_a CZ = X_a Z_b → new inv_x[a] = inv_x[a] · inv_z[b]
        // CZ X_b CZ = Z_a X_b → new inv_x[b] = inv_z[a] · inv_x[b]
        // Z_a, Z_b unchanged
        rowmul_into(&mut self.inv_x[a], &self.inv_z[b], 0);
        rowmul_into(&mut self.inv_x[b], &self.inv_z[a], 0);
    }

    fn apply_swap(&mut self, a: usize, b: usize) {
        self.inv_x.swap(a, b);
        self.inv_z.swap(a, b);
    }

    /// Right-compose `C ← C · U`, used to fold the disentangler inverse `D†` after a
    /// CAMPS T-gate. `apply_state_gate` composes on the other side (`U · C`), which
    /// agrees only when `C` and `U` commute or `D` is trivial.
    ///
    /// Each row `R = C† P C` becomes `U† R U` (Heisenberg conjugation by `U`), so the
    /// update touches only `U`'s columns and tracks any phase the conjugation introduces.
    pub(crate) fn fold_right_state_gate(
        &mut self,
        gate: &Gate,
        targets: &[usize],
    ) -> Result<(), &'static str> {
        match gate {
            Gate::Id => Ok(()),
            Gate::H => {
                self.fold_right_h(targets[0]);
                Ok(())
            }
            Gate::S => {
                self.fold_right_s(targets[0]);
                Ok(())
            }
            Gate::Sdg => {
                self.fold_right_sdg(targets[0]);
                Ok(())
            }
            Gate::SX => {
                self.fold_right_sx(targets[0]);
                Ok(())
            }
            Gate::SXdg => {
                self.fold_right_sxdg(targets[0]);
                Ok(())
            }
            Gate::X => {
                self.fold_right_x(targets[0]);
                Ok(())
            }
            Gate::Y => {
                self.fold_right_y(targets[0]);
                Ok(())
            }
            Gate::Z => {
                self.fold_right_z(targets[0]);
                Ok(())
            }
            Gate::Cx => {
                self.fold_right_cx(targets[0], targets[1]);
                Ok(())
            }
            Gate::Cz => {
                self.fold_right_cz(targets[0], targets[1]);
                Ok(())
            }
            Gate::Swap => {
                self.fold_right_swap(targets[0], targets[1]);
                Ok(())
            }
            Gate::T
            | Gate::Tdg
            | Gate::Rx(_)
            | Gate::Ry(_)
            | Gate::Rz(_)
            | Gate::P(_)
            | Gate::Rzz(_)
            | Gate::Cu(_)
            | Gate::Mcu(_)
            | Gate::Fused(_)
            | Gate::BatchPhase(_)
            | Gate::BatchRzz(_)
            | Gate::DiagonalBatch(_)
            | Gate::MultiFused(_)
            | Gate::Fused2q(_)
            | Gate::Multi2q(_)
            | Gate::QftBlock { .. }
            | Gate::PauliRot(_)
            | Gate::MultiPauliRot(_)
            | Gate::Unitary(_) => Err("gate not supported in fold_right_state_gate"),
        }
    }

    fn fold_right_h(&mut self, p: usize) {
        for row in self.inv_x.iter_mut().chain(self.inv_z.iter_mut()) {
            row.fold_right_h(p);
        }
    }

    fn fold_right_s(&mut self, p: usize) {
        for row in self.inv_x.iter_mut().chain(self.inv_z.iter_mut()) {
            row.fold_right_s(p);
        }
    }

    fn fold_right_sdg(&mut self, p: usize) {
        for row in self.inv_x.iter_mut().chain(self.inv_z.iter_mut()) {
            row.fold_right_sdg(p);
        }
    }

    fn fold_right_x(&mut self, p: usize) {
        for row in self.inv_x.iter_mut().chain(self.inv_z.iter_mut()) {
            row.fold_right_x(p);
        }
    }

    fn fold_right_y(&mut self, p: usize) {
        for row in self.inv_x.iter_mut().chain(self.inv_z.iter_mut()) {
            row.fold_right_y(p);
        }
    }

    fn fold_right_z(&mut self, p: usize) {
        for row in self.inv_x.iter_mut().chain(self.inv_z.iter_mut()) {
            row.fold_right_z(p);
        }
    }

    fn fold_right_cx(&mut self, c: usize, t: usize) {
        for row in self.inv_x.iter_mut().chain(self.inv_z.iter_mut()) {
            row.fold_right_cx(c, t);
        }
    }

    fn fold_right_cz(&mut self, a: usize, b: usize) {
        for row in self.inv_x.iter_mut().chain(self.inv_z.iter_mut()) {
            row.fold_right_cz(a, b);
        }
    }

    fn fold_right_sx(&mut self, p: usize) {
        // SX† · P · SX at position p: Z -> Y, Y -> -Z, X/I unchanged.
        for row in self.inv_x.iter_mut().chain(self.inv_z.iter_mut()) {
            if row.get_z(p) {
                let had_x = row.get_x(p);
                row.set_x(p, !had_x);
                if had_x {
                    row.phase4 = (row.phase4 + 2) & 3;
                }
            }
        }
    }

    fn fold_right_sxdg(&mut self, p: usize) {
        // SX · P · SX† at position p: Z -> -Y, Y -> Z, X/I unchanged.
        for row in self.inv_x.iter_mut().chain(self.inv_z.iter_mut()) {
            if row.get_z(p) {
                let had_x = row.get_x(p);
                row.set_x(p, !had_x);
                if !had_x {
                    row.phase4 = (row.phase4 + 2) & 3;
                }
            }
        }
    }

    fn fold_right_swap(&mut self, a: usize, b: usize) {
        if a == b {
            return;
        }
        for row in self.inv_x.iter_mut().chain(self.inv_z.iter_mut()) {
            let xa = row.get_x(a);
            let za = row.get_z(a);
            let xb = row.get_x(b);
            let zb = row.get_z(b);
            row.set_x(a, xb);
            row.set_z(a, zb);
            row.set_x(b, xa);
            row.set_z(b, za);
        }
    }

    /// Transform `self` as `C <- C · L†` so `inv_z[q] = +Z_q` and `inv_x[q] = +X_q` for
    /// every `q` in `qubits`, returning the gate sequence for `L` in circuit order.
    ///
    /// Applying the returned gates to `|phi>` and keeping the updated `self` preserves
    /// `C |phi>` up to global phase while mapping every operator on `qubits` identically
    /// onto `qubits` in the MPS frame.
    pub(crate) fn localize_qubits(
        &mut self,
        qubits: &[usize],
    ) -> Vec<(Gate, crate::circuit::SmallVec<[usize; 4]>)> {
        use crate::circuit::SmallVec;
        let n = self.num_qubits;
        let mut locked = vec![false; n];
        let mut ops: Vec<(Gate, SmallVec<[usize; 4]>)> = Vec::new();

        let mut emit = |tab: &mut Self, fold_gate: Gate, targets: &[usize]| {
            tab.fold_right_state_gate(&fold_gate, targets)
                .expect("Clifford gate in localize_qubits");
            let mps_gate = match fold_gate {
                Gate::S => Gate::Sdg,
                Gate::Sdg => Gate::S,
                Gate::SX => Gate::SXdg,
                Gate::SXdg => Gate::SX,
                other => other,
            };
            ops.push((mps_gate, SmallVec::from_slice(targets)));
        };

        for &q in qubits {
            // 1. Reduce inv_z[q] to +-Z_q without touching locked columns.
            if matches!(self.inv_z[q].pauli_at(q), PauliKind::I) {
                let pivot = (0..n)
                    .find(|&j| !locked[j] && !matches!(self.inv_z[q].pauli_at(j), PauliKind::I))
                    .expect("symplectic row inv_z[q] has non-identity support");
                emit(self, Gate::Swap, &[q, pivot]);
            }
            for (j, &is_locked) in locked.iter().enumerate() {
                if is_locked {
                    continue;
                }
                match self.inv_z[q].pauli_at(j) {
                    PauliKind::X => emit(self, Gate::H, &[j]),
                    PauliKind::Y => {
                        emit(self, Gate::S, &[j]);
                        emit(self, Gate::H, &[j]);
                    }
                    PauliKind::Z | PauliKind::I => {}
                }
            }
            for (j, &is_locked) in locked.iter().enumerate() {
                if j == q || is_locked {
                    continue;
                }
                if matches!(self.inv_z[q].pauli_at(j), PauliKind::Z) {
                    emit(self, Gate::Cx, &[j, q]);
                }
            }

            // 2. Reduce inv_x[q] to +-X_q while keeping inv_z[q] = +-Z_q.
            if matches!(self.inv_x[q].pauli_at(q), PauliKind::Y) {
                emit(self, Gate::S, &[q]);
            }
            debug_assert_eq!(self.inv_x[q].pauli_at(q), PauliKind::X);
            for (j, &is_locked) in locked.iter().enumerate() {
                if j == q || is_locked {
                    continue;
                }
                match self.inv_x[q].pauli_at(j) {
                    PauliKind::X => emit(self, Gate::Cx, &[q, j]),
                    PauliKind::Z => emit(self, Gate::Cz, &[q, j]),
                    PauliKind::Y => {
                        emit(self, Gate::S, &[j]);
                        emit(self, Gate::Cx, &[q, j]);
                    }
                    PauliKind::I => {}
                }
            }

            // 3. Clear signs on inv_z[q] and inv_x[q].
            let neg_z = (self.inv_z[q].phase4 & 3) == 2;
            let neg_x = (self.inv_x[q].phase4 & 3) == 2;
            match (neg_z, neg_x) {
                (true, true) => emit(self, Gate::Y, &[q]),
                (true, false) => emit(self, Gate::X, &[q]),
                (false, true) => emit(self, Gate::Z, &[q]),
                (false, false) => {}
            }
            locked[q] = true;
        }
        ops
    }

    /// Synthesize a Clifford gate sequence applying `C` (up to global phase) in circuit
    /// order.
    pub(crate) fn synthesize_gates(&self) -> Vec<(Gate, crate::circuit::SmallVec<[usize; 4]>)> {
        let mut copy = self.clone();
        let all: Vec<usize> = (0..self.num_qubits).collect();
        copy.localize_qubits(&all)
    }
}

/// One disentangler gate with its targets.
///
/// The Optimization-Free Disentangler (Algorithm 1 of Liu & Clark, arXiv:2412.17209)
/// builds, for an MPS state `|ψ'⟩` and Pauli string `P`, a Clifford `D` that leaves at
/// least one qubit disentangled in `|0⟩` and rotates `P` to act trivially on it. The
/// cascade anchors on a qubit `n` in `|0⟩` with `P[n] ∈ {X, Y}` and emits, for each other
/// support qubit `m`, `CX(n, m)` for X, `Sdg(m) CX(n, m) S(m)` for Y (the CY
/// decomposition), and `CZ(n, m)` for Z. Its inverse `D†` is folded into the Clifford
/// prefix.
pub(crate) type OfdGate = (Gate, Vec<usize>);

pub(crate) fn build_xy_anchor_cascade(
    p: &SignedPauli,
    n: usize,
    num_qubits: usize,
) -> Vec<OfdGate> {
    let mut cascade: Vec<OfdGate> = Vec::new();
    for m in 0..num_qubits {
        if m == n {
            continue;
        }
        match p.pauli_at(m) {
            PauliKind::I => continue,
            PauliKind::X => cascade.push((Gate::Cx, vec![n, m])),
            PauliKind::Y => {
                cascade.push((Gate::Sdg, vec![m]));
                cascade.push((Gate::Cx, vec![n, m]));
                cascade.push((Gate::S, vec![m]));
            }
            PauliKind::Z => cascade.push((Gate::Cz, vec![n, m])),
        }
    }
    cascade
}

fn support_qubits(p: &SignedPauli, num_qubits: usize) -> Vec<usize> {
    (0..num_qubits)
        .filter(|&q| !matches!(p.pauli_at(q), PauliKind::I))
        .collect()
}

/// Sum of MPS-site distances over a cascade's two-qubit gates: the
/// [`anchor_routing_cost`] proxy evaluated on the assembled cascade, so OFD and OFDS
/// cascades with different anchors compare directly. Single-qubit gates route across no
/// sites and contribute 0.
pub(crate) fn cascade_routing_cost(
    mps: &crate::backend::mps::MpsBackend,
    cascade: &[OfdGate],
) -> usize {
    cascade
        .iter()
        .filter(|(_, targets)| targets.len() == 2)
        .map(|(_, targets)| {
            mps.site_for_qubit(targets[0])
                .abs_diff(mps.site_for_qubit(targets[1]))
        })
        .sum()
}

/// Which disentangler tier produced a chosen cascade.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DisentanglerKind {
    /// OFD (Algorithm 1), bond-dimension preserving when applied to
    /// the chosen `|0⟩` anchor.
    Ofd,
    /// OFDS (Algorithm 2), works without the `|0⟩` precondition; may
    /// grow bond dimension on the MPS.
    Ofds,
}

/// Return the cheaper of the OFD and OFDS cascades by routing cost, OFD on ties since it
/// preserves bond dimension. Callers handle empty and single-qubit support first, so
/// `Ok(None)` signals an invariant violation.
pub(crate) fn choose_disentangler(
    mps: &crate::backend::mps::MpsBackend,
    p: &SignedPauli,
    num_qubits: usize,
    tol: f64,
) -> crate::error::Result<Option<(usize, Vec<OfdGate>, DisentanglerKind)>> {
    let ofd = build_ofd_disentangler(mps, p, num_qubits, tol)?;
    let ofds = build_ofds_disentangler(mps, p, num_qubits);
    Ok(match (ofd, ofds) {
        (Some((n, c_ofd)), Some((m, c_ofds))) => {
            if cascade_routing_cost(mps, &c_ofds) < cascade_routing_cost(mps, &c_ofd) {
                Some((m, c_ofds, DisentanglerKind::Ofds))
            } else {
                Some((n, c_ofd, DisentanglerKind::Ofd))
            }
        }
        (Some((n, c)), None) => Some((n, c, DisentanglerKind::Ofd)),
        (None, Some((m, c))) => Some((m, c, DisentanglerKind::Ofds)),
        (None, None) => None,
    })
}

/// Sum of MPS-site distances from `anchor` to every other qubit in
/// `support`. Proxy for the SWAP-routing cost of the resulting CX/CZ
/// cascade and therefore for bond-dimension growth on the MPS.
fn anchor_routing_cost(
    mps: &crate::backend::mps::MpsBackend,
    anchor: usize,
    support: &[usize],
) -> usize {
    let anchor_site = mps.site_for_qubit(anchor);
    support
        .iter()
        .filter(|&&q| q != anchor)
        .map(|&q| mps.site_for_qubit(q).abs_diff(anchor_site))
        .sum()
}

pub(crate) fn build_ofd_disentangler(
    mps: &crate::backend::mps::MpsBackend,
    p: &SignedPauli,
    num_qubits: usize,
    tol: f64,
) -> crate::error::Result<Option<(usize, Vec<OfdGate>)>> {
    let support = support_qubits(p, num_qubits);
    let mut best: Option<(usize, usize)> = None;
    for &n in &support {
        if !matches!(p.pauli_at(n), PauliKind::X | PauliKind::Y) {
            continue;
        }
        if !mps.is_qubit_in_zero_state(n, tol)? {
            continue;
        }
        let cost = anchor_routing_cost(mps, n, &support);
        if best.is_none_or(|(_, c)| cost < c) {
            best = Some((n, cost));
        }
    }
    Ok(best.map(|(n, _)| (n, build_xy_anchor_cascade(p, n, num_qubits))))
}

/// Optimization-Free Disentangler with State support (Algorithm 2 of Liu & Clark,
/// arXiv:2412.17209): the [`build_ofd_disentangler`] cascade without the `|0⟩`
/// precondition on the anchor. That precondition only preserves bond dimension; OFDS is
/// correct for any MPS state but may grow bond dimension.
///
/// The anchor is the X/Y qubit with the lowest routing cost, giving the OFD cascade. A
/// Z-only `P` of weight two or more anchors on its lowest-cost Z qubit and runs a CX
/// ladder toward it from both ends in site order, each rung mapping `Z_a Z_b → Z_b`.
/// Returns `None` for a Z-only `P` of weight below two.
pub(crate) fn build_ofds_disentangler(
    mps: &crate::backend::mps::MpsBackend,
    p: &SignedPauli,
    num_qubits: usize,
) -> Option<(usize, Vec<OfdGate>)> {
    let support = support_qubits(p, num_qubits);
    let xy_candidates: Vec<usize> = support
        .iter()
        .copied()
        .filter(|&n| matches!(p.pauli_at(n), PauliKind::X | PauliKind::Y))
        .collect();
    if let Some(&anchor) = xy_candidates
        .iter()
        .min_by_key(|&&n| anchor_routing_cost(mps, n, &support))
    {
        return Some((anchor, build_xy_anchor_cascade(p, anchor, num_qubits)));
    }
    let z_support: Vec<usize> = support
        .iter()
        .copied()
        .filter(|&q| matches!(p.pauli_at(q), PauliKind::Z))
        .collect();
    if z_support.len() < 2 {
        return None;
    }
    let anchor = *z_support
        .iter()
        .min_by_key(|&&q| anchor_routing_cost(mps, q, &z_support))
        .unwrap();
    let mut z_sites: Vec<(usize, usize)> = z_support
        .iter()
        .map(|&q| (mps.site_for_qubit(q), q))
        .collect();
    z_sites.sort_by_key(|&(s, _)| s);
    let ordered: Vec<usize> = z_sites.into_iter().map(|(_, q)| q).collect();
    let anchor_pos = ordered.iter().position(|&q| q == anchor).unwrap();
    let mut cascade: Vec<OfdGate> = Vec::with_capacity(ordered.len() - 1);
    for i in 0..anchor_pos {
        cascade.push((Gate::Cx, vec![ordered[i], ordered[i + 1]]));
    }
    for i in (anchor_pos + 1..ordered.len()).rev() {
        cascade.push((Gate::Cx, vec![ordered[i], ordered[i - 1]]));
    }
    Some((anchor, cascade))
}

/// Evaluate `⟨ψ|Π_k P_k|ψ⟩` for a general Pauli product over X/Y/Z terms
/// on a CAMPS state `|ψ⟩ = C|ϕ⟩` where the Clifford prefix `C` is tracked
/// by `prefix` and the MPS holds `|ϕ⟩`.
///
/// Rewrites the observable as `⟨ϕ| C† (Π P_k) C |ϕ⟩` by composing the
/// conjugated rows via signed-Pauli multiplication: `C† Z_q C` and
/// `C† X_q C` come straight from the inverse tableau, and a Y term is
/// `C† Y_q C = i · (C† X_q C)(C† Z_q C)`, with the `i` supplied as
/// `extra_phase4 = 1` on that product. The result is evaluated on the MPS
/// via [`crate::backend::mps::MpsBackend::pauli_expectation`].
///
/// Rows are letter-level, so `i^phase4` is the whole coefficient. `C† O C` is Hermitian
/// whenever `O` is Hermitian and `C` unitary, so the coefficient lands at `±1`.
pub(crate) fn evaluate_pauli_observable_camps(
    prefix: &SignedCliffordPrefix,
    mps: &crate::backend::mps::MpsBackend,
    terms: &[crate::pauli::PauliTerm],
) -> crate::error::Result<f64> {
    let n = prefix.num_qubits();
    let combined = prefix.conjugate_pauli(terms);
    let factors = combined.mps_factors(n);
    let p = u32::from(combined.phase4);
    let coef_re = match p {
        0 => 1.0,
        2 => -1.0,
        _ => {
            return Err(crate::error::PrismError::InvalidParameter {
                message: format!(
                    "CAMPS observable: expected Hermitian (real ±1) twisted coefficient, \
                     got i^{p}"
                ),
            });
        }
    };
    let val = mps.pauli_expectation(&factors)?;
    Ok(coef_re * val.re)
}

/// Maximum relative state weight a CAMPS T-gate may discard to SVD truncation
/// before its result is rejected as inexact. Epsilon-threshold truncation
/// contributes `~svd_epsilon²` (negligible); a value above this means the MPS
/// bond-dim cap discarded real weight and the observable would be wrong.
const CAMPS_TRUNCATION_TOL: f64 = 1e-12;

/// Reject a CAMPS operation that silently truncated state weight.
///
/// The MPS clamps bond dimension inside `apply` without signalling, and the final bond
/// dimension misses transient peaks, so this reads the cumulative discarded weight since
/// the last tracker reset. Erroring lets the auto dispatcher fall back.
fn check_camps_truncation(
    mps: &crate::backend::mps::MpsBackend,
    op_label: &str,
    target: usize,
) -> crate::error::Result<()> {
    let discarded = mps.truncation_discarded();
    if discarded > CAMPS_TRUNCATION_TOL {
        return Err(crate::error::PrismError::InvalidParameter {
            message: format!(
                "CAMPS {op_label} on qubit {target}: disentangler cascade exceeded the MPS \
                 bond-dim cap and SVD truncation discarded {discarded:.3e} of the state weight. \
                 Raise `max_bond_dim` or use a less-entangling disentangler."
            ),
        });
    }
    Ok(())
}

/// Apply a T or Tdg gate to a CAMPS state `|ψ⟩ = C |ϕ⟩`.
///
/// The twisted Pauli `C† Z_target C` is reduced to single-qubit support with
/// a chosen disentangler, then absorbed as a one-qubit MPS rotation. Identity
/// support is a global phase, single-qubit support uses the direct rotation
/// when OFD cannot apply, and multi-qubit support chooses the cheaper OFD or
/// OFDS cascade. The truncation tracker is reset around each cascade so any
/// discarded weight becomes a hard error.
pub(crate) fn apply_t_via_camps(
    prefix: &mut SignedCliffordPrefix,
    mps: &mut crate::backend::mps::MpsBackend,
    target: usize,
    is_dagger: bool,
    tol: f64,
) -> crate::error::Result<()> {
    let z_bar = prefix.conjugate_z(target);
    let n_qubits = prefix.num_qubits();

    let support: Vec<usize> = (0..n_qubits)
        .filter(|&q| !matches!(z_bar.pauli_at(q), PauliKind::I))
        .collect();
    if support.is_empty() {
        return Ok(());
    }

    if support.len() == 1 {
        mps.reset_truncation_tracking();
        match build_ofd_disentangler(mps, &z_bar, n_qubits, tol)? {
            Some((n, cascade)) => {
                apply_cascade_and_rotate(prefix, mps, &cascade, n, target, is_dagger)?;
            }
            _ => {
                apply_single_qubit_rotation_to_mps(mps, &z_bar, support[0], is_dagger)?;
            }
        }
        return check_camps_truncation(mps, "T-gate", target);
    }

    match choose_disentangler(mps, &z_bar, n_qubits, tol)? {
        Some((n, cascade, _kind)) => {
            mps.reset_truncation_tracking();
            apply_cascade_and_rotate(prefix, mps, &cascade, n, target, is_dagger)?;
            check_camps_truncation(mps, "T-gate", target)
        }
        None => {
            let letters: String = (0..n_qubits)
                .map(|q| match z_bar.pauli_at(q) {
                    PauliKind::I => '.',
                    PauliKind::X => 'X',
                    PauliKind::Y => 'Y',
                    PauliKind::Z => 'Z',
                })
                .collect();
            Err(crate::error::PrismError::InvalidParameter {
                message: format!(
                    "CAMPS T-gate on qubit {target}: invariant violation in disentangler dispatch. \
                     Twisted Pauli has support size {sz} (>=2 expected) at qubits {support:?} with letters \
                     `{letters}`, phase4={phase}. Both OFD and OFDS declined a multi-qubit support. \
                     Add an explicit fallback for this support pattern in `apply_t_via_camps`.",
                    sz = support.len(),
                    phase = z_bar.phase4,
                ),
            })
        }
    }
}

fn apply_cascade_and_rotate(
    prefix: &mut SignedCliffordPrefix,
    mps: &mut crate::backend::mps::MpsBackend,
    cascade: &[OfdGate],
    anchor_n: usize,
    target: usize,
    is_dagger: bool,
) -> crate::error::Result<()> {
    use crate::backend::Backend;
    use crate::circuit::{Instruction, SmallVec};

    for (gate, targets) in cascade {
        mps.apply(&Instruction::Gate {
            gate: gate.clone(),
            targets: SmallVec::from_slice(targets),
        })?;
    }

    for (gate, targets) in cascade.iter() {
        let inv = match gate {
            Gate::S => Gate::Sdg,
            Gate::Sdg => Gate::S,
            Gate::Cx | Gate::Cz => gate.clone(),
            other => {
                return Err(crate::error::PrismError::InvalidParameter {
                    message: format!(
                        "CAMPS T-gate: cascade emitted unexpected gate {other:?} (no inverse rule)"
                    ),
                });
            }
        };
        prefix.fold_right_state_gate(&inv, targets).map_err(|e| {
            crate::error::PrismError::InvalidParameter {
                message: format!("CAMPS T-gate: prefix update failed: {e}"),
            }
        })?;
    }

    let new_z_bar = prefix.conjugate_z(target);
    let n_qubits = prefix.num_qubits();
    let stray: Vec<usize> = (0..n_qubits)
        .filter(|&q| q != anchor_n && !matches!(new_z_bar.pauli_at(q), PauliKind::I))
        .collect();
    if !stray.is_empty() {
        return Err(crate::error::PrismError::InvalidParameter {
            message: format!(
                "CAMPS T-gate on qubit {target}: disentangler did not concentrate the twisted \
                 Pauli onto anchor qubit {anchor_n}; residual support remains on qubits {stray:?}. \
                 The single-qubit rotation would silently drop those factors and corrupt the state."
            ),
        });
    }
    apply_single_qubit_rotation_to_mps(mps, &new_z_bar, anchor_n, is_dagger)
}

fn apply_single_qubit_rotation_to_mps(
    mps: &mut crate::backend::mps::MpsBackend,
    pauli: &SignedPauli,
    q: usize,
    is_dagger: bool,
) -> crate::error::Result<()> {
    use crate::backend::Backend;
    use crate::circuit::{Instruction, SmallVec};
    use num_complex::Complex64;

    let phase = match pauli.phase4 & 3 {
        0 => Complex64::new(1.0, 0.0),
        1 => Complex64::new(0.0, 1.0),
        2 => Complex64::new(-1.0, 0.0),
        3 => Complex64::new(0.0, -1.0),
        _ => unreachable!(),
    };
    let bx = pauli.get_x(q);
    let bz = pauli.get_z(q);
    let zc = Complex64::new(0.0, 0.0);
    let i = Complex64::new(0.0, 1.0);
    let op_at_q: [[Complex64; 2]; 2] = match (bx, bz) {
        (true, false) => [[zc, phase], [phase, zc]],
        (true, true) => [[zc, -i * phase], [i * phase, zc]],
        (false, true) => [[phase, zc], [zc, -phase]],
        _ => {
            return Err(crate::error::PrismError::InvalidParameter {
                message: format!("CAMPS rotation: Pauli at qubit {q} is identity; expected X/Y/Z"),
            });
        }
    };

    let alpha = (std::f64::consts::FRAC_PI_8).cos();
    let sin_pi8 = (std::f64::consts::FRAC_PI_8).sin();
    let beta = if is_dagger {
        Complex64::new(0.0, sin_pi8)
    } else {
        Complex64::new(0.0, -sin_pi8)
    };

    let alpha_c = Complex64::new(alpha, 0.0);
    let mat: [[Complex64; 2]; 2] = [
        [alpha_c + beta * op_at_q[0][0], beta * op_at_q[0][1]],
        [beta * op_at_q[1][0], alpha_c + beta * op_at_q[1][1]],
    ];

    mps.apply(&Instruction::Gate {
        gate: Gate::Fused(Box::new(mat)),
        targets: SmallVec::from_slice(&[q]),
    })?;

    Ok(())
}

fn conjugate_z_product(prefix: &SignedCliffordPrefix, qubits: &[usize]) -> SignedPauli {
    let num_words = prefix.num_qubits().div_ceil(64).max(1);
    let mut combined = SignedPauli::zero(num_words);
    for &q in qubits {
        rowmul_into(&mut combined, &prefix.inv_z[q], 0);
    }
    combined
}

/// Project a CAMPS state `|ψ⟩ = C |ϕ⟩` onto the eigenspace `Z(qubits) = expected_sign`
/// (`+1.0` or `-1.0`), returning the conditional Born probability `⟨ψ|Π|ψ⟩`.
///
/// Concentrates the twisted Pauli `C† Z(qubits) C` onto a single MPS site using a
/// local Clifford + CNOT cascade folded back into `prefix`, then applies an exact
/// single-qubit Z projection on the MPS. Cost is linear in the support rather than
/// exponential in the number of postselection rows.
pub(crate) fn apply_z_projector_via_camps(
    prefix: &mut SignedCliffordPrefix,
    mps: &mut crate::backend::mps::MpsBackend,
    qubits: &[usize],
    expected_sign: f64,
) -> crate::error::Result<f64> {
    use crate::backend::Backend;
    use crate::circuit::{Instruction, SmallVec};

    let n = prefix.num_qubits();
    let twisted = conjugate_z_product(prefix, qubits);
    let support: Vec<usize> = (0..n)
        .filter(|&q| !matches!(twisted.pauli_at(q), PauliKind::I))
        .collect();
    if support.is_empty() {
        let sign = match twisted.phase4 & 3 {
            0 => 1.0,
            2 => -1.0,
            p => {
                return Err(crate::error::PrismError::InvalidParameter {
                    message: format!("CAMPS projector: expected real ±1 twisted sign, got i^{p}"),
                });
            }
        };
        return Ok(if (sign * expected_sign) > 0.0 {
            1.0
        } else {
            0.0
        });
    }

    let anchor = support[support.len() / 2];
    let mut cascade: Vec<(Gate, SmallVec<[usize; 4]>)> = Vec::with_capacity(support.len() * 2);
    for &q in &support {
        match twisted.pauli_at(q) {
            PauliKind::X => cascade.push((Gate::H, SmallVec::from_slice(&[q]))),
            PauliKind::Y => {
                cascade.push((Gate::Sdg, SmallVec::from_slice(&[q])));
                cascade.push((Gate::H, SmallVec::from_slice(&[q])));
            }
            PauliKind::Z | PauliKind::I => {}
        }
    }
    for &q in &support {
        if q != anchor {
            cascade.push((Gate::Cx, SmallVec::from_slice(&[q, anchor])));
        }
    }

    mps.reset_truncation_tracking();
    for (gate, targets) in &cascade {
        mps.apply(&Instruction::Gate {
            gate: gate.clone(),
            targets: targets.clone(),
        })?;
    }
    for (gate, targets) in &cascade {
        let inv = match gate {
            Gate::H => Gate::H,
            Gate::Sdg => Gate::S,
            Gate::Cx => Gate::Cx,
            other => {
                return Err(crate::error::PrismError::InvalidParameter {
                    message: format!("CAMPS projector: unexpected cascade gate {other:?}"),
                });
            }
        };
        prefix.fold_right_state_gate(&inv, targets).map_err(|e| {
            crate::error::PrismError::InvalidParameter {
                message: format!("CAMPS projector: prefix update failed: {e}"),
            }
        })?;
    }
    check_camps_truncation(mps, "projector", anchor)?;

    let reduced = conjugate_z_product(prefix, qubits);
    debug_assert_eq!(reduced.pauli_at(anchor), PauliKind::Z);
    debug_assert!(
        (0..n).all(|q| q == anchor || matches!(reduced.pauli_at(q), PauliKind::I)),
        "CAMPS projector cascade left stray Pauli support"
    );
    let conj_sign = match reduced.phase4 & 3 {
        0 => 1.0,
        2 => -1.0,
        p => {
            return Err(crate::error::PrismError::InvalidParameter {
                message: format!("CAMPS projector: expected real ±1 reduced sign, got i^{p}"),
            });
        }
    };
    let outcome = (expected_sign * conj_sign) < 0.0;
    let prob = mps.project_z_outcome(anchor, outcome)?;
    check_camps_truncation(mps, "projector", anchor)?;
    Ok(prob)
}

#[cfg(test)]
mod tests;
