//! Sparse state-vector simulation backend.
//!
//! Stores only non-zero amplitudes in a map keyed by basis-state index, giving
//! O(k) memory where k is the number of non-zero basis states. Entries whose
//! squared amplitude is at or below 1e-28 (magnitude 1e-14, cancellation
//! roundoff) are dropped after gates that can shrink or cancel amplitudes, and
//! the kept entries are rescaled so the state keeps its norm.
//!
//! Every gate walks the map, so the map hashes basis-state indices with the
//! crate's multiply-xor hasher rather than the stdlib default.
//!
//! # Memory layout
//!
//! - `FxHashMap<u64, Complex64>` for circuits up to 64 qubits,
//!   `FxHashMap<u128, Complex64>` for 65 to 128 qubits, and a multi-word bitset
//!   map (`WideKey`, 4 inline `u64` words up to 256 qubits, spilling to the heap
//!   beyond) for circuits wider than 128 qubits.
//! - A retained swap-buffer map lets amplitude-moving gates rebuild the state
//!   without reallocating.
//!
//! # Gate support
//!
//! The full gate set, including native single-pass [`Gate::PauliRot`],
//! [`Gate::MultiPauliRot`], MCU, dense k-qubit [`Gate::Unitary`], and every
//! fused or batched variant. Diagonal gates scale amplitudes in place without
//! moving keys. Shot sampling and Pauli expectations run natively on the map.
//!
//! # When to prefer this backend
//!
//! - States with few non-zero amplitudes: basis states, classical-like
//!   circuits, limited branching.
//! - Large qubit counts (including above 128 qubits) where the state stays
//!   sparse throughout the circuit.
//!
//! # When NOT to use this backend
//!
//! - After a layer of Hadamard gates (state becomes maximally dense).
//! - Small qubit counts where dense statevector is faster due to HashMap overhead.

mod key;
mod session_ops;
mod state;
use std::f64::consts::FRAC_PI_4;

use num_complex::Complex64;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use self::key::WideKey;
use self::state::SparseState;
use crate::backend::{
    Backend, BasisSamples, dense_probability_len, dense_statevector_len, overlap, reduced_density,
    reserve_dense_output, schmidt,
};
use crate::circuit::{Instruction, QftTextbookStep, qft_textbook_steps};
use crate::error::Result;
use crate::gates::Gate;
use crate::hash::FxHashMap;
use crate::limits::ResolvedLimits;
use crate::pauli::PauliTerm;

const MIN_STATES_FOR_PAR_SAMPLE: usize = 4_096;
#[cfg(any(feature = "parallel", test))]
const MIN_STATES_FOR_PAR_QUERY: usize = 8_192;
#[cfg(any(feature = "parallel", test))]
const MIN_STATES_FOR_PAR_INPLACE: usize = 16_384;
#[cfg(any(feature = "parallel", test))]
const MIN_STATES_FOR_PAR_BRANCH: usize = 65_536;

/// Squared magnitude at or below which an entry is roundoff dust: a unit amplitude
/// carries about 1e-16 of error per gate, so this keeps every amplitude a gate
/// could legitimately produce while still clearing exact cancellations.
const DEFAULT_EPSILON: f64 = 1e-28;

/// Check whether `num_qubits` is addressable by the sparse basis index.
///
/// The multi-word `WideKey` representation addresses arbitrary qubit counts.
pub(crate) fn check_index_width(_num_qubits: usize) -> Result<()> {
    Ok(())
}

enum SparseStorage {
    U64(SparseState<u64>),
    U128(SparseState<u128>),
    Wide(SparseState<WideKey>),
}

macro_rules! with_storage {
    ($storage:expr, $s:ident => $body:expr) => {
        match $storage {
            SparseStorage::U64($s) => $body,
            SparseStorage::U128($s) => $body,
            SparseStorage::Wide($s) => $body,
        }
    };
}

/// Sparse state-vector backend, O(k) where k is the number of non-zero amplitudes.
pub struct SparseBackend {
    num_qubits: usize,
    storage: SparseStorage,
    classical_bits: Vec<bool>,
    rng: ChaCha8Rng,
    epsilon: f64,
    pruned_weight: f64,
    /// Whether the threshold has exceeded the default since the last `init`,
    /// so lowering it mid-run cannot hide weight already discarded.
    raised: bool,
    /// `limits.sparse_entries()` read once at construction, so the per-gate
    /// growth check is a field compare.
    entry_cap: usize,
    limits: ResolvedLimits,
}

impl SparseBackend {
    /// Backend under the process default [`Limits`](crate::Limits).
    pub fn new(seed: u64) -> Self {
        Self::with_limits(seed, &ResolvedLimits::process_default())
    }

    pub(crate) fn with_limits(seed: u64, limits: &ResolvedLimits) -> Self {
        Self {
            num_qubits: 0,
            storage: SparseStorage::U64(SparseState::default()),
            classical_bits: Vec::new(),
            rng: ChaCha8Rng::seed_from_u64(seed),
            epsilon: DEFAULT_EPSILON,
            pruned_weight: 0.0,
            raised: false,
            entry_cap: limits.sparse_entries(),
            limits: *limits,
        }
    }

    pub(crate) fn from_u64_entries(
        num_qubits: usize,
        num_classical_bits: usize,
        seed: u64,
        limits: &ResolvedLimits,
        entries: &[(u64, Complex64)],
    ) -> Result<Self> {
        debug_assert!(num_qubits <= 64);
        limits.validate()?;
        let mut backend = Self::with_limits(seed, limits);
        backend.num_qubits = num_qubits;
        crate::backend::init_classical_bits(&mut backend.classical_bits, num_classical_bits);
        let mut state = FxHashMap::with_capacity_and_hasher(entries.len(), Default::default());
        for &(k, v) in entries {
            state.insert(k, v);
        }
        backend.storage = SparseStorage::U64(SparseState::from_map(num_qubits, state));
        Ok(backend)
    }

    pub(crate) fn from_u128_entries(
        num_qubits: usize,
        num_classical_bits: usize,
        seed: u64,
        limits: &ResolvedLimits,
        entries: &[(u128, Complex64)],
    ) -> Result<Self> {
        debug_assert!(num_qubits <= 128);
        limits.validate()?;
        let mut backend = Self::with_limits(seed, limits);
        backend.num_qubits = num_qubits;
        crate::backend::init_classical_bits(&mut backend.classical_bits, num_classical_bits);
        let mut state = FxHashMap::with_capacity_and_hasher(entries.len(), Default::default());
        for &(k, v) in entries {
            state.insert(k, v);
        }
        backend.storage = SparseStorage::U128(SparseState::from_map(num_qubits, state));
        Ok(backend)
    }

    /// Complete terminal measurements on a probe state whose gates have already run.
    pub(crate) fn finish_probe_measurements(
        &mut self,
        circuit: &crate::Circuit,
        seed: u64,
    ) -> Result<()> {
        crate::backend::init_classical_bits(&mut self.classical_bits, circuit.num_classical_bits);
        self.rng = ChaCha8Rng::seed_from_u64(seed);
        for inst in &circuit.instructions {
            if matches!(inst, Instruction::Measure { .. }) {
                self.apply(inst)?;
            }
        }
        Ok(())
    }

    /// Number of nonzero amplitudes currently stored, the `k` in the O(k) cost
    /// of every gate walk.
    pub fn entry_count(&self) -> usize {
        with_storage!(&self.storage, s => s.state.len())
    }

    #[cfg(test)]
    pub(crate) fn set_prune_epsilon(&mut self, epsilon: f64) {
        assert!(
            (0.0..1.0).contains(&epsilon),
            "prune epsilon must lie in [0, 1)"
        );
        self.epsilon = epsilon;
        self.raised = self.raised || epsilon > DEFAULT_EPSILON;
    }

    #[cfg(test)]
    fn state_u64(&self) -> &FxHashMap<u64, Complex64> {
        match &self.storage {
            SparseStorage::U64(s) => &s.state,
            SparseStorage::U128(_) | SparseStorage::Wide(_) => panic!("expected u64 storage"),
        }
    }

    #[cfg(test)]
    fn state_u64_mut(&mut self) -> &mut FxHashMap<u64, Complex64> {
        match &mut self.storage {
            SparseStorage::U64(s) => &mut s.state,
            SparseStorage::U128(_) | SparseStorage::Wide(_) => panic!("expected u64 storage"),
        }
    }

    #[cfg(test)]
    fn state_u128(&self) -> &FxHashMap<u128, Complex64> {
        match &self.storage {
            SparseStorage::U128(s) => &s.state,
            SparseStorage::U64(_) | SparseStorage::Wide(_) => panic!("expected u128 storage"),
        }
    }

    #[cfg(test)]
    fn state_wide(&self) -> &FxHashMap<WideKey, Complex64> {
        match &self.storage {
            SparseStorage::Wide(s) => &s.state,
            SparseStorage::U64(_) | SparseStorage::U128(_) => panic!("expected wide storage"),
        }
    }

    #[cfg(test)]
    fn prune(&mut self) {
        let eps = self.epsilon;
        let pw = &mut self.pruned_weight;
        with_storage!(&mut self.storage, s => s.prune(eps, pw));
    }

    fn dispatch_gate(&mut self, gate: &Gate, targets: &[usize]) -> Result<()> {
        let eps = self.epsilon;
        let pw = &mut self.pruned_weight;
        let cap = self.entry_cap;
        let limits = &self.limits;
        match gate {
            Gate::Id => {}
            Gate::X => {
                with_storage!(&mut self.storage, s => s.apply_x(targets[0]));
            }
            Gate::Y => {
                with_storage!(&mut self.storage, s => s.apply_y(targets[0]));
            }
            Gate::Z => {
                with_storage!(&mut self.storage, s => s.apply_z(targets[0]));
            }
            Gate::S => {
                let phase = Complex64::new(0.0, 1.0);
                with_storage!(&mut self.storage, s => s.apply_phase_1q(targets[0], phase));
            }
            Gate::Sdg => {
                let phase = Complex64::new(0.0, -1.0);
                with_storage!(&mut self.storage, s => s.apply_phase_1q(targets[0], phase));
            }
            Gate::T => {
                let phase = Complex64::from_polar(1.0, FRAC_PI_4);
                with_storage!(&mut self.storage, s => s.apply_phase_1q(targets[0], phase));
            }
            Gate::Tdg => {
                let phase = Complex64::from_polar(1.0, -FRAC_PI_4);
                with_storage!(&mut self.storage, s => s.apply_phase_1q(targets[0], phase));
            }
            Gate::P(theta) => {
                let phase = Complex64::from_polar(1.0, *theta);
                with_storage!(&mut self.storage, s => s.apply_phase_1q(targets[0], phase));
            }
            Gate::Rz(theta) => {
                let half = 0.5 * *theta;
                let (s, c) = half.sin_cos();
                let d0 = Complex64::new(c, -s);
                let d1 = Complex64::new(c, s);
                with_storage!(&mut self.storage, st => st.apply_diagonal_1q(targets[0], d0, d1, eps, pw));
            }
            Gate::H | Gate::SX | Gate::SXdg | Gate::Rx(_) | Gate::Ry(_) => {
                let mat = gate.matrix_2x2();
                with_storage!(&mut self.storage, s => s.apply_single_qubit(targets[0], mat, eps, pw, cap, limits)?);
            }
            Gate::Fused(mat) => {
                with_storage!(&mut self.storage, s => s.apply_single_qubit(targets[0], **mat, eps, pw, cap, limits)?);
            }
            Gate::Rzz(theta) => {
                with_storage!(&mut self.storage, s => s.apply_rzz(targets[0], targets[1], *theta));
            }
            Gate::Cx => {
                with_storage!(&mut self.storage, s => s.apply_cx(targets[0], targets[1]));
            }
            Gate::Cz => {
                with_storage!(&mut self.storage, s => s.apply_cz(targets[0], targets[1]));
            }
            Gate::Swap => {
                with_storage!(&mut self.storage, s => s.apply_swap(targets[0], targets[1]));
            }
            Gate::Cu(mat) => {
                if let Some(phase) = gate.controlled_phase() {
                    with_storage!(&mut self.storage, s => s.apply_cu_phase(targets[0], targets[1], phase));
                } else {
                    with_storage!(&mut self.storage, s => s.apply_cu(targets[0], targets[1], **mat, eps, pw, cap, limits)?);
                }
            }
            Gate::Mcu(data) => {
                let num_ctrl = data.num_controls as usize;
                if let Some(phase) = gate.controlled_phase() {
                    with_storage!(&mut self.storage, s => s.apply_mcu_phase(&targets[..num_ctrl], targets[num_ctrl], phase));
                } else {
                    with_storage!(&mut self.storage, s => s.apply_mcu(&targets[..num_ctrl], targets[num_ctrl], data.mat, eps, pw, cap, limits)?);
                }
            }
            Gate::BatchPhase(data) => {
                with_storage!(&mut self.storage, s => s.apply_batch_phase(targets[0], &data.phases));
            }
            Gate::BatchRzz(data) => {
                with_storage!(&mut self.storage, s => s.apply_batch_rzz(&data.edges));
            }
            Gate::DiagonalBatch(data) => {
                with_storage!(&mut self.storage, s => s.apply_diagonal_batch(&data.entries));
            }
            Gate::MultiFused(data) => {
                with_storage!(&mut self.storage, s => {
                    for &(target, mat) in &data.gates {
                        s.apply_single_qubit(target, mat, eps, pw, cap, limits)?;
                    }
                });
            }
            Gate::Fused2q(mat) => {
                with_storage!(&mut self.storage, s => s.apply_fused_2q(targets[0], targets[1], mat, eps, pw, cap, limits)?);
            }
            Gate::Multi2q(data) => {
                with_storage!(&mut self.storage, s => {
                    for &(q0, q1, ref mat) in &data.gates {
                        s.apply_fused_2q(q0, q1, mat, eps, pw, cap, limits)?;
                    }
                });
            }
            Gate::QftBlock {
                start,
                num,
                inverse,
                swaps,
                big_endian,
            } => {
                let h_mat = Gate::H.matrix_2x2();
                with_storage!(&mut self.storage, s => {
                    for step in qft_textbook_steps(
                        *start as usize,
                        *num as usize,
                        *inverse,
                        *swaps,
                        *big_endian,
                    ) {
                        match step {
                            QftTextbookStep::Hadamard(q) => {
                                s.apply_single_qubit(q, h_mat, eps, pw, cap, limits)?;
                            }
                            QftTextbookStep::CPhase {
                                control,
                                target,
                                theta,
                            } => {
                                s.apply_cu_phase(control, target, Complex64::from_polar(1.0, theta));
                            }
                            QftTextbookStep::Swap(a, b) => {
                                s.apply_swap(a, b);
                            }
                        }
                    }
                });
            }
            Gate::PauliRot(data) => {
                with_storage!(&mut self.storage, s => s.apply_pauli_rot(targets, data.axes(), data.theta(), eps, pw, cap, limits)?);
            }
            Gate::MultiPauliRot(data) => {
                with_storage!(&mut self.storage, s => s.apply_multi_pauli_rot(data, eps, pw, cap, limits)?);
            }
            Gate::Unitary(data) => {
                with_storage!(&mut self.storage, s => s.apply_unitary(targets, data.matrix(), eps, pw, cap, limits)?);
            }
        }
        Ok(())
    }
}

impl crate::backend::sealed::Sealed for SparseBackend {
    fn limits(&self) -> ResolvedLimits {
        self.limits
    }

    fn capabilities(&self) -> crate::backend::BackendCapabilities {
        crate::backend::BackendCapabilities {
            pauli_rotation: true,
            two_qubit_kraus: true,
            native_sampling: true,
            pauli_expectation: true,
            ..crate::backend::BackendCapabilities::DEFAULT
        }
    }

    fn backend_ref(&self) -> crate::backend::BackendRef<'_> {
        crate::backend::BackendRef::Sparse(self)
    }
}

impl Backend for SparseBackend {
    fn name(&self) -> &'static str {
        "sparse"
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn resolved(&self) -> crate::metadata::ResolvedBackend {
        crate::metadata::ResolvedBackend::Sparse
    }

    /// At the default threshold pruning removes only numerical dust and the
    /// route is exact; a raised threshold can discard real weight, so the
    /// route reports `Approximate` whether or not this run pruned anything,
    /// the same convention the MPS backend uses for its bond cap.
    fn exactness(&self) -> crate::metadata::Exactness {
        if self.raised {
            crate::metadata::Exactness::Approximate {
                fidelity_lower_bound: Some((1.0 - self.pruned_weight).max(0.0)),
            }
        } else {
            crate::metadata::Exactness::Exact
        }
    }

    fn init(&mut self, num_qubits: usize, num_classical_bits: usize) -> Result<()> {
        self.num_qubits = num_qubits;
        if num_qubits <= 64 {
            if !matches!(self.storage, SparseStorage::U64(_)) {
                self.storage = SparseStorage::U64(SparseState::default());
            }
        } else if num_qubits <= 128 {
            if !matches!(self.storage, SparseStorage::U128(_)) {
                self.storage = SparseStorage::U128(SparseState::default());
            }
        } else if !matches!(self.storage, SparseStorage::Wide(_)) {
            self.storage = SparseStorage::Wide(SparseState::default());
        }
        with_storage!(&mut self.storage, s => s.reset_to_zero(num_qubits));
        self.pruned_weight = 0.0;
        self.raised = self.epsilon > DEFAULT_EPSILON;
        crate::backend::init_classical_bits(&mut self.classical_bits, num_classical_bits);
        Ok(())
    }

    fn apply(&mut self, instruction: &Instruction) -> Result<()> {
        match instruction {
            Instruction::Gate { gate, targets } => self.dispatch_gate(gate, targets)?,
            Instruction::Measure {
                qubit,
                classical_bit,
            } => {
                let cbits = &mut self.classical_bits;
                let rng = &mut self.rng;
                with_storage!(&mut self.storage, s => s.apply_measure(*qubit, *classical_bit, cbits, rng));
            }
            Instruction::Reset { qubit } => {
                let rng = &mut self.rng;
                with_storage!(&mut self.storage, s => s.apply_reset(*qubit, rng));
            }
            Instruction::Barrier { .. } => {}
            Instruction::Save { label, .. } => {
                return Err(crate::backend::save_not_applied("Sparse", label));
            }
            Instruction::Conditional {
                condition,
                gate,
                targets,
            } => {
                if condition.evaluate(&self.classical_bits) {
                    self.dispatch_gate(gate, targets)?;
                }
            }
            Instruction::Region(region) => self.apply_region(region)?,
        }
        Ok(())
    }

    fn reset(&mut self, qubit: usize) -> Result<()> {
        let rng = &mut self.rng;
        with_storage!(&mut self.storage, s => s.apply_reset(qubit, rng));
        Ok(())
    }

    fn apply_1q_matrix(&mut self, qubit: usize, matrix: &[[Complex64; 2]; 2]) -> Result<()> {
        let eps = self.epsilon;
        let pw = &mut self.pruned_weight;
        let cap = self.entry_cap;
        let limits = &self.limits;
        with_storage!(&mut self.storage, s => s.apply_single_qubit(qubit, *matrix, eps, pw, cap, limits))
    }

    fn reduced_density_matrix_1q(&self, qubit: usize) -> Result<[[Complex64; 2]; 2]> {
        Ok(with_storage!(&self.storage, s => s.reduced_density_matrix_1q(qubit)))
    }

    /// Nonzeros sorted by their traced index, then an outer product within
    /// each run: `O(nnz log nnz)` for the sort plus `O(nnz * g)` products,
    /// `g` the largest run. The sort fixes the summation order, so the answer
    /// does not depend on map iteration order. Scaled to trace one.
    fn reduced_density_matrix(&mut self, subsystem: &[usize]) -> Result<Vec<Complex64>> {
        schmidt::validate_qubit_set(subsystem, self.num_qubits)?;
        let dim =
            reduced_density::reduced_density_side(self.name(), subsystem.len(), &self.limits)?;
        Ok(with_storage!(&self.storage, s => s.reduced_density_matrix(subsystem, dim)))
    }

    /// One pass over the smaller map with a lookup in the other, `O(nnz)` and no
    /// width cap: only the basis states both hold carry weight into the inner
    /// product.
    fn overlap_sq(&self, other: &dyn Backend) -> Result<f64> {
        if let crate::backend::BackendRef::Sparse(sparse) = other.backend_ref()
            && sparse.num_qubits == self.num_qubits
        {
            return Ok(match (&self.storage, &sparse.storage) {
                (SparseStorage::U64(a), SparseStorage::U64(b)) => a.overlap_sq(b),
                (SparseStorage::U128(a), SparseStorage::U128(b)) => a.overlap_sq(b),
                (SparseStorage::Wide(a), SparseStorage::Wide(b)) => a.overlap_sq(b),
                _ => unreachable!("matching qubit counts select the same sparse key width"),
            });
        }
        overlap::export_overlap_sq(
            self.name(),
            self.num_qubits(),
            || self.export_statevector(),
            other,
            &self.limits,
        )
    }

    fn classical_results(&self) -> &[bool] {
        &self.classical_bits
    }

    fn set_classical_bit(&mut self, bit: usize, value: bool) -> Result<()> {
        self.classical_bits[bit] = value;
        Ok(())
    }

    fn probabilities(&self) -> Result<Vec<f64>> {
        let dim = dense_probability_len(self.name(), self.num_qubits, &self.limits)?;
        let mut probs = Vec::new();
        reserve_dense_output(&mut probs, dim, self.name(), "probabilities")?;
        probs.resize(dim, 0.0f64);
        with_storage!(&self.storage, s => s.fill_probabilities(&mut probs));
        Ok(probs)
    }

    fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// Samples from a CDF over the `k` stored amplitudes instead of `2^n`.
    ///
    /// Entries are sorted by basis index so the draw is a deterministic
    /// function of the state, not of map iteration order. Each block of
    /// `SHOTS_PER_STREAM` shots draws from its own ChaCha8 substream keyed on
    /// the seed and the block index (streams 2 and up). Blocks fill in parallel
    /// only when the CDF holds `MIN_STATES_FOR_PAR_SAMPLE` entries; below that,
    /// fork-join dispatch costs more than the whole sequential pass. Either path
    /// walks the same partition, so the words are identical at any thread
    /// count. The bitstrings differ from the dense route's single-stream draws.
    fn sample_basis_states(&mut self, num_shots: usize, seed: u64) -> Result<BasisSamples> {
        with_storage!(&self.storage, s => s.sample_basis_states(self.num_qubits, num_shots, seed))
    }

    /// Every observable is accumulated in one walk of the stored amplitudes.
    /// A Z-only observable has `xmask == 0`, so its partner is the entry
    /// itself and it costs a popcount instead of a hash lookup; the two
    /// families are accumulated separately for that reason.
    fn pauli_expectations(&self, observables: &[Vec<PauliTerm>]) -> Result<Vec<f64>> {
        with_storage!(&self.storage, s => s.pauli_expectations(observables, self.num_qubits))
    }

    fn export_statevector(&self) -> Result<Vec<Complex64>> {
        let dim = dense_statevector_len(
            self.name(),
            "statevector export",
            self.num_qubits,
            &self.limits,
        )?;
        let mut sv = Vec::new();
        reserve_dense_output(&mut sv, dim, self.name(), "statevector export")?;
        sv.resize(dim, Complex64::new(0.0, 0.0));
        with_storage!(&self.storage, s => s.fill_statevector(&mut sv));
        Ok(sv)
    }

    fn schmidt_values(&mut self, subsystem: &[usize]) -> Result<Vec<f64>> {
        schmidt::validate_subsystem(subsystem, self.num_qubits)?;
        let side = schmidt::smaller_side(subsystem, self.num_qubits);
        schmidt::check_schmidt_side(self.name(), "Schmidt values", side.len(), &self.limits)?;
        let rho = self.reduced_density_matrix(&side)?;
        Ok(schmidt::schmidt_values_from_density(
            &rho,
            1usize << side.len(),
        ))
    }
}

#[cfg(test)]
mod tests;
