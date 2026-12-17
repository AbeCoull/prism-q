//! Simulation backend trait and implementations.
//!
//! Each backend owns its state representation and applies instructions to it.
//!
//! # Backend contract
//!
//! 1. Call [`Backend::init`] before any [`Backend::apply`] calls.
//! 2. Call [`Backend::apply`] for each instruction in circuit order.
//! 3. Measurement is destructive, it collapses the state.
//! 4. Given the same circuit and RNG seed, results must be deterministic.
//!
//! # Performance requirements for implementors
//!
//! - Gate application must avoid heap allocation in the hot path.
//! - Prefer direct indexing over iterator chains for state access.
//! - Use `#[inline]` and `#[inline(always)]` on gate kernels.
//! - Document all `unsafe` blocks with safety invariants.
//!
//! # Optional methods and what declines them
//!
//! Several trait methods carry a default that reports the operation unsupported.
//! Which representations decline, and why they cannot answer:
//!
//! | Method | Declined by | Reason |
//! | --- | --- | --- |
//! | `apply_1q_matrix` | Stabilizer, FactoredStabilizer | A tableau stores a state by its stabilizer group, closed under Clifford conjugation. A general 2x2 has no image in that group, and a Kraus branch is not even unitary. |
//! | `reduced_density_matrix_1q` | Stabilizer, FactoredStabilizer | Derivable from a tableau, but the operator it feeds cannot be applied (row above), so the branch would be sampled and never used. |
//! | `export_statevector` | DensityMatrix | A mixture of pure states has no statevector. Read `DensityMatrixBackend::purity` or reduce the state instead. |
//! | `export_statevector` | FactoredStabilizer | Exports while one tableau covers every qubit; past that there is no joint tableau to expand. |
//! | `init_from_density_matrix` | Everything except DensityMatrix | The input is a dense `4^n` mixture, and every other representation holds a pure state. The density matrix takes the buffer as its own, uploading it when the mixture is device resident. |
//! | `init_from_amplitudes` | Everything except Statevector, DistributedStatevector, and DensityMatrix | The input is a dense `2^n` amplitude vector, and a tableau, a product state, or a factored register holds only the states its structure can express. MPS could decode one by sequential SVD, but the bond cap would truncate the state the caller supplied. The distributed statevector takes the full vector on every rank and keeps its own slice. |
//! | `schmidt_values` | DensityMatrix | A mixture has no Schmidt decomposition. Statevector, MPS, ProductState, Factored, Stabilizer, and FactoredStabilizer answer natively; Sparse, TensorNetwork, and DistributedStatevector answer from the smaller side's reduced density matrix, and `entanglement_entropy` follows wherever its default reads the spectrum. A stabilizer cut's spectrum is flat, so the two tableau backends build it from a rank and decline only past the dense export cap, where the `2^r` equal values no longer fit while the rank behind them still does. The factored backend declines there too: its list is the product of the spectra of the blocks the cut splits, while the entropy is their sum. |
//! | `overlap_sq` | DensityMatrix | The fidelity of two mixtures is not an inner product, and the dense route the default takes needs a statevector a mixture has none of. |
//!
//! [`Backend::reduced_density_matrix_1q`] and [`Backend::apply_1q_matrix`] are
//! two halves of one capability, sampling a non-Pauli branch and applying the
//! operator it selects, so their coverage is one set by construction. That set is
//! `BackendKind::supports_general_noise`. On the distributed statevector both are
//! collective, so its trajectories run one shot at a time, in shot order, on every
//! rank.

#[cfg(all(target_arch = "x86_64", any(kani, test)))]
pub(crate) mod avx2_model;
pub mod camps;
pub mod density_matrix;
#[cfg(feature = "distributed")]
pub mod distributed_statevector;
pub mod factored;
pub mod factored_stabilizer;
mod gemm;
#[cfg(feature = "parallel")]
pub(crate) mod hybrid;
pub(crate) use crate::limits::memory;
pub mod mpo;
pub mod mps;
#[cfg(all(target_arch = "aarch64", any(kani, test)))]
pub(crate) mod neon_model;
pub(crate) mod overlap;
mod parallel;
pub(crate) mod pauli_eval;
pub(crate) mod probability;
pub mod product;
#[cfg(any(kani, test))]
mod proofs;
pub(crate) mod ptm_density_matrix;
pub mod real_statevector;
pub(crate) mod reduced_density;
pub(crate) mod sampling;
pub(crate) mod schmidt;
pub(crate) mod simd;
pub mod sparse;
pub mod stabilizer;
pub mod statevector;
pub(crate) mod tensor_linalg;
pub mod tensornetwork;
pub(crate) mod tiled_pauli;
pub mod tn_bp;
mod validate;
pub(crate) mod word_ops;

use num_complex::Complex64;

use crate::circuit::Instruction;
use crate::error::Result;
use crate::metadata::{BondReport, Exactness, Placement, ResolvedBackend};
use crate::pauli::PauliTerm;
pub(crate) use crate::platform::NORM_CLAMP_MIN;
#[cfg(feature = "parallel")]
pub(crate) use crate::platform::{
    MIN_ANTI_ROWS_FOR_PAR, MIN_PAR_ELEMS, MIN_PAR_ITERS, MIN_PAR_REDUCE_ELEMS,
    MIN_QUBITS_FOR_PAR_GATES, PARALLEL_THRESHOLD_QUBITS,
};
pub(crate) use memory::{
    check_state_allocation, dense_probability_len, dense_statevector_len, reserve_dense_output,
    stabilizer_cluster_error, statevector_probability_len, tensor_peak_error,
    tensor_probability_len, workspace_allocation_error,
};
pub(crate) use parallel::state_norm_sqr;
#[cfg(feature = "parallel")]
pub(crate) use parallel::{
    SendMutPtr, SendPtr, chunk_min_len, init_thread_pool, kernel_parallel_qubits, serial_kernels,
    state_splits_across_workers, with_serial_kernels,
};
pub(crate) use sealed::{BackendCapabilities, BackendRef};
pub use validate::BasisSamples;
pub(crate) use validate::{
    MCU_QUBIT_BUF, init_classical_bits, insert_zero_bit, is_phase_one, measurement_inv_norm,
    save_not_applied, sorted_mcu_qubits, validate_initial_amplitudes,
    validate_initial_density_matrix,
};

/// Expand the gate forms `backend` has no native kernel for, `QftBlock` and
/// `PauliRot`, or on a backend with the `QftBlock` kernel fold expanded QFTs into
/// blocks. The stream stays borrowed when nothing changes.
pub(crate) fn expand_for_backend<'c>(
    backend: &dyn Backend,
    circuit: &'c crate::circuit::Circuit,
) -> std::borrow::Cow<'c, crate::circuit::Circuit> {
    use std::borrow::Cow;
    let caps = backend.capabilities();
    let expanded = if caps.qft_block {
        crate::circuit::recognize_qft_blocks(circuit)
    } else {
        crate::circuit::expand_qft_blocks(circuit)
    };
    if caps.pauli_rotation {
        return expanded;
    }
    match expanded {
        Cow::Borrowed(borrowed) => crate::circuit::expand_pauli_rotations(borrowed),
        Cow::Owned(owned) => {
            let rotations = crate::circuit::expand_pauli_rotations(&owned);
            if let Cow::Owned(expanded_rotations) = rotations {
                return Cow::Owned(expanded_rotations);
            }
            Cow::Owned(owned)
        }
    }
}

/// Fuse `circuit` against what `backend` accepts and how wide a buffer it
/// sweeps, the backend facts the pass pipeline is gated on.
pub(crate) fn fuse_for_backend<'a>(
    backend: &dyn Backend,
    circuit: &'a crate::circuit::Circuit,
) -> std::borrow::Cow<'a, crate::circuit::Circuit> {
    crate::circuit::fusion::fuse_circuit_for_backend(
        circuit,
        backend.capabilities().fused_gates,
        backend.fusion_state_qubits(circuit.num_qubits),
        backend.fusion_profile(circuit.num_qubits),
        backend.uses_statevector_batching(),
    )
}

pub(crate) fn backend_metadata(backend: &dyn Backend) -> crate::metadata::RunMetadata {
    let mut metadata = crate::metadata::RunMetadata::new(
        backend.resolved(),
        backend.exactness(),
        backend.placement(),
    );
    metadata.bond = backend.bond_report();
    metadata
}

pub(crate) mod sealed {
    use super::{
        factored, factored_stabilizer, mps, product, real_statevector, sparse, stabilizer,
        statevector, tensornetwork,
    };

    /// Capability flags declared by each backend through [`Sealed::capabilities`].
    ///
    /// The public `Backend::supports_*` probe methods forward directly to these fields so
    /// every backend specifies its capability set in one place.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct BackendCapabilities {
        pub(crate) initial_state: bool,
        pub(crate) initial_density_matrix: bool,
        pub(crate) fused_gates: bool,
        pub(crate) qft_block: bool,
        pub(crate) pauli_rotation: bool,
        pub(crate) two_qubit_kraus: bool,
        pub(crate) native_sampling: bool,
        pub(crate) pauli_expectation: bool,
    }

    impl BackendCapabilities {
        pub(crate) const DEFAULT: Self = Self {
            initial_state: false,
            initial_density_matrix: false,
            fused_gates: true,
            qft_block: false,
            pauli_rotation: false,
            two_qubit_kraus: false,
            native_sampling: false,
            pauli_expectation: false,
        };
    }

    /// Typed shared reference to a concrete backend, replacing `Any` downcasting on internal paths.
    pub enum BackendRef<'a> {
        Statevector(&'a statevector::StatevectorBackend),
        RealStatevector(&'a real_statevector::RealStatevectorBackend),
        Factored(&'a factored::FactoredBackend),
        FactoredStabilizer(&'a factored_stabilizer::FactoredStabilizerBackend),
        Mps(&'a mps::MpsBackend),
        Product(&'a product::ProductStateBackend),
        Sparse(&'a sparse::SparseBackend),
        Stabilizer(&'a stabilizer::StabilizerBackend),
        TensorNetwork(&'a tensornetwork::TensorNetworkBackend),
        Other,
    }

    pub trait Sealed {
        /// Caps the backend was built under.
        fn limits(&self) -> crate::limits::ResolvedLimits;

        /// Declarative capability flags backing `Backend::supports_*`.
        fn capabilities(&self) -> BackendCapabilities {
            BackendCapabilities::DEFAULT
        }

        /// Typed reference to the concrete backend for internal fast paths and overlap dispatch.
        fn backend_ref(&self) -> BackendRef<'_> {
            BackendRef::Other
        }

        /// Verify that all ranks agree on the circuit and fused stream before execution.
        fn check_stream_agreement(
            &self,
            _raw: &[crate::circuit::Instruction],
            _fused: &[crate::circuit::Instruction],
            _num_qubits: usize,
        ) -> crate::error::Result<()> {
            Ok(())
        }

        /// Apply the no-jump branch of amplitude or phase damping at rate `gamma`,
        /// `diag(1, keep) / sqrt(1 - gamma p1)` with `keep = sqrt(1 - gamma) > 0`, to
        /// `qubit` in the pass that reads its `p1`, and return that `p1`. A branch norm
        /// `1 - gamma p1` at or below the trajectory's `JUMP_EPSILON` leaves the state
        /// as it was. `None`, with the state untouched, where no deferred norm can take
        /// the normalization.
        fn damp_no_jump(&mut self, _qubit: usize, _gamma: f64, _keep: f64) -> Option<f64> {
            None
        }

        /// Read P(1) while preparing the site for the damping branch's matrix.
        fn damping_probability(&mut self, _qubit: usize) -> Option<crate::error::Result<f64>> {
            None
        }

        /// Delimit a lookahead window starting at `start` in `instructions`,
        /// preparing layout relabeling upfront, and return its exclusive end
        /// index. Default returns `instructions.len()`.
        fn prepare_window(
            &mut self,
            instructions: &[crate::circuit::Instruction],
            _start: usize,
        ) -> crate::error::Result<usize> {
            Ok(instructions.len())
        }

        /// Move `qubit` into a local position before a one-qubit Kraus read so
        /// the reduced density matrix read and branch apply share one exchange.
        fn prepare_kraus_1q(&mut self, _qubit: usize) -> crate::error::Result<()> {
            Ok(())
        }

        /// Apply amplitude damping (`jump_moves_population`) or phase damping from the
        /// draw `r` with the branch chosen on the device, bit for bit as the trajectory
        /// chooses it on the host from the same reduction, so nothing is read back.
        /// `None`, with the state untouched, where the backend cannot.
        fn damp_on_device(
            &mut self,
            _qubit: usize,
            _gamma: f64,
            _keep: f64,
            _jump_moves_population: bool,
            _r: f64,
        ) -> Option<crate::error::Result<()>> {
            None
        }

        /// [`Self::damp_on_device`] for thermal relaxation's five branches.
        fn thermal_on_device(
            &mut self,
            _qubit: usize,
            _branches: &crate::circuit::noise::ThermalBranches,
            _r: f64,
        ) -> Option<crate::error::Result<()>> {
            None
        }

        /// [`Self::damp_on_device`] for a one-qubit Kraus channel, drawing the branch
        /// from `rng` only once accepted.
        fn kraus_on_device(
            &mut self,
            _qubit: usize,
            _kraus: &[crate::circuit::noise::Kraus1q],
            _rng: &mut rand_chacha::ChaCha8Rng,
        ) -> Option<crate::error::Result<()>> {
            None
        }

        /// Leave the outcomes of measurements and resets on the device until the next
        /// [`Self::sync_deferred_measurements`], at most `capacity` of them between two
        /// syncs. Classical bits and the norm go stale meanwhile, so every read of either
        /// syncs first. A no-op where the backend decides each measurement on the host,
        /// or with a deferral already open.
        fn begin_deferred_measurements(&mut self, _capacity: usize) -> crate::error::Result<()> {
            Ok(())
        }

        /// Read back the deferred outcomes, leaving the deferral open.
        fn sync_deferred_measurements(&mut self) -> crate::error::Result<()> {
            Ok(())
        }

        /// Read back the deferred outcomes and close the deferral.
        fn end_deferred_measurements(&mut self) -> crate::error::Result<()> {
            Ok(())
        }

        /// Concrete MPS handle for trajectory loops that batch single-qubit
        /// layers and center-local projective jumps.
        fn as_mps_mut(&mut self) -> Option<&mut crate::backend::mps::MpsBackend> {
            None
        }

        /// Unravel a single-qubit Pauli channel with per-axis rates `(px, py, pz)`
        /// using a backend-specific Kraus decomposition, or return `None` for the
        /// standard unitary Pauli draw.
        fn depolarizing_1q_trajectory(
            &mut self,
            _qubit: usize,
            _px: f64,
            _py: f64,
            _pz: f64,
            _rng: &mut rand_chacha::ChaCha8Rng,
        ) -> Option<crate::error::Result<()>> {
            None
        }

        /// Unravel a symmetric two-qubit depolarizing channel of total rate `p`
        /// using a backend-specific Kraus decomposition, or return `None` for the
        /// standard unitary 15-Pauli draw.
        fn depolarizing_2q_trajectory(
            &mut self,
            _q0: usize,
            _q1: usize,
            _p: f64,
            _rng: &mut rand_chacha::ChaCha8Rng,
        ) -> Option<crate::error::Result<()>> {
            None
        }

        /// Whether host statevector batching and cache staging run after gate
        /// fusion. Backends that unpack batched payloads into individual
        /// operations disable this so their fused stream stays independent of
        /// host cache geometry and core count.
        fn uses_statevector_batching(&self) -> bool {
            true
        }

        /// Reset this backend's shot RNG to `seed` for buffer reuse across trajectory shots.
        ///
        /// Returns `true` when in-place reuse is supported; `false` instructs the caller to
        /// construct a fresh backend for the shot.
        fn reseed_for_shot(&mut self, _seed: u64) -> bool {
            false
        }
    }
}

/// Trait that all simulation backends must implement.
///
/// Sealed: only the crate's own backends implement it, so a method can be added
/// without a breaking release. Every method stays callable from outside.
pub trait Backend: sealed::Sealed {
    /// Backend name used in error messages and benchmark labels.
    fn name(&self) -> &'static str;

    /// Which engine this is, for the provenance attached to every result. The
    /// default names the backend by its [`Backend::name`].
    fn resolved(&self) -> ResolvedBackend {
        ResolvedBackend::Other(self.name())
    }

    /// Whether this representation can discard state weight, and how much it
    /// discarded on the run just executed. Called once per run, after the
    /// circuit has been applied; the default reports an exact representation.
    fn exactness(&self) -> Exactness {
        Exactness::Exact
    }

    /// Where the state lived during the run. The default reports the host; the
    /// statevector and the density matrix report a device when their buffer sits
    /// on one under the `gpu` feature.
    fn placement(&self) -> Placement {
        Placement::Host
    }

    /// Peak bond dimension the run kept against its cap, for a representation
    /// that has one. Called once per run, after the circuit has been applied;
    /// the default reports none.
    fn bond_report(&self) -> Option<BondReport> {
        None
    }

    /// Reset to |0...0⟩ with all classical bits cleared.
    fn init(&mut self, num_qubits: usize, num_classical_bits: usize) -> Result<()>;

    /// Whether [`Backend::init_from_amplitudes`] can start this backend from a
    /// caller-supplied state.
    fn supports_initial_state(&self) -> bool {
        self.capabilities().initial_state
    }

    /// Initialize from a dense amplitude vector instead of |0...0⟩.
    ///
    /// `amplitudes` is indexed like [`Backend::export_statevector`] output, qubit
    /// 0 in the least significant bit, and its length sets the register width.
    /// Implementors validate it through `validate_initial_amplitudes`, so a
    /// length that is not a power of two, a non-finite amplitude, or a squared
    /// norm off unity returns `InvalidParameter` rather than starting a run on a
    /// state that is not a state. The default reports that the representation
    /// cannot hold an arbitrary one; see the module docs for what declines it.
    fn init_from_amplitudes(
        &mut self,
        amplitudes: Vec<Complex64>,
        num_classical_bits: usize,
    ) -> Result<()> {
        let _ = (amplitudes, num_classical_bits);
        Err(crate::error::PrismError::BackendUnsupported {
            backend: self.name().to_string(),
            operation: "initialization from a caller-supplied state".to_string(),
        })
    }

    /// Whether [`Backend::init_from_density_matrix`] can start this backend
    /// from a caller-supplied mixture.
    fn supports_initial_density_matrix(&self) -> bool {
        self.capabilities().initial_density_matrix
    }

    /// Initialize from a dense density matrix instead of |0...0⟩.
    ///
    /// `rho` is laid out like
    /// [`DensityMatrixBackend::density_matrix`](density_matrix::DensityMatrixBackend::density_matrix)
    /// output, row-major `2^n x 2^n` with qubit 0 in the least significant bit
    /// of both indices, and its length sets the register width. Implementors
    /// validate it through `validate_initial_density_matrix`, so a length that
    /// is not `4^n`, a non-finite entry, an entry pair off Hermitian by more
    /// than 1e-12, or a trace off unity by more than 1e-9 returns
    /// `InvalidParameter` naming the check. Positive semidefiniteness is not
    /// checked. The default reports that the representation holds only pure
    /// states; see the module docs for what declines it.
    fn init_from_density_matrix(
        &mut self,
        rho: Vec<Complex64>,
        num_classical_bits: usize,
    ) -> Result<()> {
        let _ = (rho, num_classical_bits);
        Err(crate::error::PrismError::BackendUnsupported {
            backend: self.name().to_string(),
            operation: "initialization from a caller-supplied density matrix".to_string(),
        })
    }

    /// Apply a single instruction to the current state.
    ///
    /// Instructions arrive in circuit order. Backends may assume:
    /// - Qubit indices are valid (checked during circuit construction).
    /// - Gate arity matches target count.
    fn apply(&mut self, instruction: &Instruction) -> Result<()>;

    /// Classical bits by index, `true` for a measured |1⟩.
    fn classical_results(&self) -> &[bool];

    /// Set classical bit `bit`, as a dynamic program's classical write does.
    /// `bit` is in range, checked when the program was built.
    fn set_classical_bit(&mut self, bit: usize, value: bool) -> Result<()>;

    /// Probability of each basis state, length `2^n`. A backend that cannot
    /// expand its state returns `BackendUnsupported`.
    fn probabilities(&self) -> Result<Vec<f64>>;

    /// Per-block probabilities for a backend holding a product of independent
    /// sub-states, skipping the `2^n` Kronecker expansion
    /// [`Backend::probabilities`] would materialize.
    ///
    /// `None` means the caller takes [`Backend::probabilities`] instead, which
    /// is the right answer for a single block or a monolithic state. Each
    /// block's `probs` is indexed by its own qubits in ascending global order,
    /// matching the `mask` convention of [`crate::backend::probability::FactoredBlock`].
    fn block_probabilities(&self) -> Option<crate::backend::probability::Probabilities> {
        None
    }

    fn num_qubits(&self) -> usize;

    /// Apply instructions in order. The default loops over
    /// [`apply`](Backend::apply); the stabilizer backend overrides it to group
    /// gates by target word.
    fn apply_instructions(&mut self, instructions: &[Instruction]) -> Result<()> {
        for instruction in instructions {
            self.apply(instruction)?;
        }
        Ok(())
    }

    /// Execute a guarded region's body iff its condition holds.
    ///
    /// Every backend routes [`Instruction::Region`] here, so the branch
    /// semantics live in one place. The body reaches
    /// [`apply_instructions`](Backend::apply_instructions), which keeps any
    /// batching a backend overrides it with.
    fn apply_region(&mut self, region: &crate::circuit::GuardedRegion) -> Result<()> {
        let taken = region.condition().evaluate(self.classical_results());
        if taken {
            self.apply_instructions(region.body())
        } else {
            Ok(())
        }
    }

    /// Whether this backend accepts `Gate::Fused`; `sim` skips fusion when it
    /// returns `false`, as a tableau cannot decode a fused matrix.
    ///
    /// Returning `true` also accepts `MultiFused` and `Multi2q`, whose payload
    /// gate lists must be applied in the order they are stored. Fusion emits
    /// each list within one cache tier so the tiled kernels preserve that
    /// order; a backend that rewrites the payload's qubit indices can push
    /// gates across a tier boundary and get them silently reordered.
    fn supports_fused_gates(&self) -> bool {
        self.capabilities().fused_gates
    }

    /// Width in qubits of the buffer this backend sweeps for an `n`-qubit
    /// circuit.
    ///
    /// The fusion floors are calibrated against the cost of one statevector
    /// pass, so `sim` gates them on this rather than on the circuit width. The
    /// two coincide everywhere except the density matrix, which holds an
    /// `n`-qubit mixture as a `2n`-qubit statevector.
    fn fusion_state_qubits(&self, num_qubits: usize) -> usize {
        num_qubits
    }

    /// Fusion pipeline for an `n`-qubit circuit on this backend. The statevector picks
    /// [`FusionProfile::Device`](crate::circuit::fusion::FusionProfile::Device) on a GPU
    /// that schedules its own tiles; every other backend keeps the host pipeline. Hidden
    /// with `circuit::fusion`.
    #[doc(hidden)]
    fn fusion_profile(&self, num_qubits: usize) -> crate::circuit::fusion::FusionProfile {
        let _ = num_qubits;
        crate::circuit::fusion::FusionProfile::Host
    }

    /// Whether this backend has a native `Gate::QftBlock` kernel, on which `sim` folds
    /// expanded QFTs into blocks. Only the statevector does, on the host or the device;
    /// others receive the textbook gates.
    fn supports_qft_block(&self) -> bool {
        self.capabilities().qft_block
    }

    /// Whether this backend has a native `Gate::PauliRot` kernel. Only the host
    /// CPU statevector does; others receive the CNOT-ladder lowering from
    /// `circuit::expand_pauli_rotations`.
    fn supports_pauli_rotation(&self) -> bool {
        self.capabilities().pauli_rotation
    }

    /// Export the state as a dense `2^n` amplitude vector, used for backend
    /// handoffs such as the temporal Clifford split. See the module docs for
    /// what declines it.
    fn export_statevector(&self) -> Result<Vec<Complex64>> {
        Err(crate::error::PrismError::BackendUnsupported {
            backend: self.name().to_string(),
            operation: "statevector export".to_string(),
        })
    }

    /// P(qubit = |1⟩) without collapsing the state, for state-dependent noise
    /// channels. The default reads [`Backend::reduced_density_matrix_1q`].
    fn qubit_probability(&self, qubit: usize) -> Result<f64> {
        let rho = self.reduced_density_matrix_1q(qubit)?;
        Ok(rho[1][1].re.clamp(0.0, 1.0))
    }

    /// One-qubit reduced density matrix `[[p0, r*], [r, p1]]` with
    /// `r = <1|rho|0>`, without collapsing the state. Feeds Kraus channels whose
    /// branch weights depend on coherence; see the module docs for what
    /// declines it.
    fn reduced_density_matrix_1q(&self, _qubit: usize) -> Result<[[Complex64; 2]; 2]> {
        Err(crate::error::PrismError::BackendUnsupported {
            backend: self.name().to_string(),
            operation: "reduced_density_matrix_1q".to_string(),
        })
    }

    /// Whether this backend can run a [`NoiseChannel::Kraus2q`](crate::circuit::noise::NoiseChannel)
    /// branch, which needs both [`Backend::reduced_density_matrix_2q`] and a
    /// `Gate::Fused2q` kernel for the branch operator, a general operator on the
    /// pair. The missing kernel is what holds the two tableau backends and the
    /// product state out. Checked before a shot starts, so an incapable backend
    /// is named at dispatch rather than part way through a trajectory.
    fn supports_two_qubit_kraus(&self) -> bool {
        self.capabilities().two_qubit_kraus
    }

    /// Two-qubit reduced density matrix, without collapsing the state.
    ///
    /// Indexed `rho[t][t']` with `t = 2 * bit(q0) + bit(q1)`, the packing
    /// [`crate::gates::Gate::matrix_4x4`] uses, so `q0` is the high bit.
    ///
    /// # Panics
    ///
    /// Implementations index the two qubits as distinct bit positions, so
    /// `q0 == q1` panics rather than returning a block read from overlapping
    /// amplitudes.
    /// The default reads the pair out of [`Backend::reduced_density_matrix`],
    /// so a representation with a partial trace answers without writing a
    /// second kernel, and one without it declines here as it does there.
    fn reduced_density_matrix_2q(&mut self, q0: usize, q1: usize) -> Result<[[Complex64; 4]; 4]> {
        assert_ne!(q0, q1, "reduced_density_matrix_2q needs distinct qubits");
        let rho = self.reduced_density_matrix(&[q1, q0])?;
        let mut out = [[Complex64::new(0.0, 0.0); 4]; 4];
        for (t, row) in out.iter_mut().enumerate() {
            for (tp, entry) in row.iter_mut().enumerate() {
                *entry = rho[t * 4 + tp];
            }
        }
        Ok(out)
    }

    /// Reset a qubit to |0⟩.
    ///
    /// The contract is the reset channel `rho -> |0><0| (x) tr_q rho`: the
    /// qubit is traced out and replaced by |0⟩, leaving the rest of the
    /// register in the mixture the trace produces. Projecting onto |0⟩ and
    /// renormalizing is not equivalent. The two agree only when the qubit is
    /// unentangled; when it is entangled, projection also collapses its
    /// partners into the branch correlated with the |0⟩ outcome. On a Bell
    /// pair, resetting qubit 1 leaves ⟨Z0⟩ = 0 under the channel and
    /// ⟨Z0⟩ = 1 under projection.
    ///
    /// A backend holding a single pure state cannot represent the mixture, so
    /// it implements one trajectory of the channel: sample the measurement
    /// outcome, collapse onto it, and apply X when the outcome is 1. Averaged
    /// over shots that reproduces the channel. Backends holding a mixed state
    /// (density matrix) apply the channel directly.
    fn reset(&mut self, _qubit: usize) -> Result<()> {
        Err(crate::error::PrismError::BackendUnsupported {
            backend: self.name().to_string(),
            operation: "reset".to_string(),
        })
    }

    /// Whether [`Backend::sample_basis_states`] draws from this backend's own
    /// representation.
    ///
    /// `false` routes shot and count queries through the dense probability
    /// vector, which caps them at the machine's dense-output budget. Backends
    /// holding a polynomial-size representation override both this and
    /// [`Backend::sample_basis_states`].
    fn supports_native_sampling(&self) -> bool {
        self.capabilities().native_sampling
    }

    /// Draw `num_shots` computational-basis outcomes from the current state.
    ///
    /// Seeded from `seed` alone rather than from the backend's own RNG, so a
    /// shot request replays exactly. Does not collapse the state. The default
    /// reports that the backend has no native sampler.
    ///
    /// Takes `&mut self` because a backend may have to reorganize its own
    /// storage before it can draw: the distributed backend restores its qubit
    /// map, which is a collective. The represented state is unchanged either
    /// way.
    fn sample_basis_states(&mut self, _num_shots: usize, _seed: u64) -> Result<BasisSamples> {
        Err(crate::error::PrismError::BackendUnsupported {
            backend: self.name().to_string(),
            operation: "native basis-state sampling".to_string(),
        })
    }

    /// Whether [`Backend::pauli_expectations`] evaluates observables on this
    /// backend's own representation.
    fn supports_pauli_expectation(&self) -> bool {
        self.capabilities().pauli_expectation
    }

    /// Exact `⟨ψ|P_k|ψ⟩` for each joint Pauli observable `P_k`.
    ///
    /// Each observable lists one factor per non-identity qubit; omitted qubits
    /// carry identity. Normalization independent, so implementors divide by
    /// `⟨ψ|ψ⟩` rather than assuming a unit-norm state. Duplicate factors on one
    /// qubit are rejected.
    fn pauli_expectations(&self, _observables: &[Vec<PauliTerm>]) -> Result<Vec<f64>> {
        Err(crate::error::PrismError::BackendUnsupported {
            backend: self.name().to_string(),
            operation: "Pauli expectation values".to_string(),
        })
    }

    /// Schmidt values of the state across the cut between `subsystem` and its
    /// complement: descending, numerically zero values dropped, squares summing
    /// to 1 whatever norm the representation carries.
    ///
    /// `subsystem` must be non-empty, leave its complement non-empty, and name
    /// no qubit twice (`schmidt::validate_subsystem`); its order is irrelevant.
    /// Takes `&mut self` because the MPS answer walks its orthogonality center
    /// to the cut. The represented state is unchanged. The one-SVD and
    /// statevector routes resolve values down to the `1e-14` floor; the
    /// reduced-density route, which an MPS takes for a subsystem that is not
    /// contiguous in chain order, works from the squared spectrum and resolves
    /// them down to about `1e-7` of the largest. The default reports that the
    /// representation offers no spectrum; see the module docs for what
    /// declines it.
    fn schmidt_values(&mut self, _subsystem: &[usize]) -> Result<Vec<f64>> {
        Err(crate::error::PrismError::BackendUnsupported {
            backend: self.name().to_string(),
            operation: "Schmidt values".to_string(),
        })
    }

    /// Entanglement entropy of `subsystem` in nats: `-sum p ln p` over
    /// `p = s^2 / sum s^2` for the [`Backend::schmidt_values`] `s`, which is
    /// where the default reads it from.
    fn entanglement_entropy(&mut self, subsystem: &[usize]) -> Result<f64> {
        let values = self.schmidt_values(subsystem)?;
        Ok(schmidt::entropy_of_schmidt_values(&values))
    }

    /// Reduced density matrix of `subsystem`, row major with side `2^k` for
    /// `k` qubits: `rho[t * 2^k + t']` is `<t|rho|t'>`, where bit `i` of `t`
    /// is the state of `subsystem[i]`, so `subsystem[0]` is the lowest bit as
    /// `q[0]` is in a basis index. Trace one whatever norm the representation
    /// carries; Hermitian to rounding.
    ///
    /// `subsystem` must be non-empty and name no qubit twice
    /// (`schmidt::validate_qubit_set`); the whole register is allowed, and on a
    /// mixture returns the state itself. The `4^k` entries are priced as a
    /// `2k`-qubit statevector against the dense export cap
    /// (`reduced_density::reduced_density_side`). Takes `&mut self` as
    /// [`Backend::schmidt_values`] does. The default reports that the
    /// representation offers no partial trace; see the module docs for what
    /// declines it.
    fn reduced_density_matrix(&mut self, _subsystem: &[usize]) -> Result<Vec<Complex64>> {
        Err(crate::error::PrismError::BackendUnsupported {
            backend: self.name().to_string(),
            operation: "reduced density matrix".to_string(),
        })
    }

    /// The concrete backend behind a `&dyn Backend`, so external callers can
    /// downcast when needed. Internal dispatch and overlap fast paths use
    /// sealed typed references.
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        None
    }

    /// `|<self|other>|^2` over the two normalized states: 1 for the same state
    /// up to phase, 0 for orthogonal ones.
    ///
    /// The modulus squared rather than the amplitude, since a tableau keeps no
    /// global phase and every MPS truncation moves one, so this is the only
    /// number all the representations agree on. Widths that disagree report
    /// `InvalidParameter`. Normalization divides by `<self|self><other|other>`
    /// on every route, so an unnormalized chain or a pruned sparse map answers
    /// the same as a unit-norm state.
    ///
    /// The default exports both states under the dense export cap, which is
    /// how far a pair of unlike representations is served; matching
    /// representations take a native fast path at any width.
    /// See the module docs for what declines it.
    fn overlap_sq(&self, other: &dyn Backend) -> Result<f64> {
        overlap::export_overlap_sq(
            self.name(),
            self.num_qubits(),
            || self.export_statevector(),
            other,
            &self.limits(),
        )
    }

    /// Apply a 2×2 Kraus branch to one qubit. The matrix need not be unitary: a
    /// jump branch is a projector scaled by `1/sqrt(p_jump)`, and the no-jump
    /// branch renormalizes.
    ///
    /// The default builds a `Gate::Fused` and dispatches via `apply`, which
    /// heap-allocates once per call inside a gate-application path, so every
    /// backend that can reach this method overrides it. See the module docs for
    /// what declines it.
    fn apply_1q_matrix(&mut self, qubit: usize, matrix: &[[Complex64; 2]; 2]) -> Result<()> {
        use crate::circuit::smallvec;
        self.apply(&crate::circuit::Instruction::Gate {
            gate: crate::gates::Gate::Fused(Box::new(*matrix)),
            targets: smallvec![qubit],
        })
    }
}
