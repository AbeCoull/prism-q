//! Graph-native tensor-network belief propagation (TN-BP) simulation backend.
//!
//! Represents an `n`-qubit pure state directly on the circuit's interaction graph without
//! mapping two-dimensional or heavy-hex topologies onto a 1D chain. Each qubit holds a
//! local tensor of shape `[2, d_0, ..., d_{deg-1}]`, and each edge carries normalized
//! Hermitian positive-semidefinite belief-propagation messages in both directions.
//!
//! # Memory layout
//!
//! - Each site tensor: contiguous `Vec<Complex64>` of length `2 * prod(dims)`, physical
//!   index outermost (`data[s * bond_prod + flat_bond]`).
//! - Each undirected edge: two `chi x chi` row-major `Complex64` message buffers.
//! - Total state memory scales as `O(n * 2 * chi^deg)` (linear in qubit count on bounded
//!   degree graphs such as heavy-hex `deg <= 3` and 2D grids `deg <= 4`).
//!
//! # Gate support
//!
//! All single-qubit and two-qubit gates, 3-qubit `Gate::Mcu` (via 5-gate Barenco
//! decomposition), fused and batched 1q/2q payloads, `Gate::QftBlock`, `Gate::PauliRot`,
//! measurement, reset, conditionals, and guarded regions. Dense 3+ qubit `Gate::Unitary`
//! and 4+ qubit `Gate::Mcu` decline with `BackendUnsupported`.
//!
//! # When to prefer this backend
//!
//! - High-girth sparse graphs (such as 25 to 127+ qubit heavy-hex processors) and 2D
//!   circuits at moderate depth where 1D MPS requires long SWAP chains and exponential bond
//!   dimension.
//! - Local Pauli expectations, marginals, and approximate Born sampling past the dense
//!   statevector width ceiling.
//!
//! # When NOT to use this backend
//!
//! - Exact Clifford circuits, where `StabilizerBackend` is exact and orders of magnitude
//!   faster.
//! - Small circuits (`<= 20` qubits) where `StatevectorBackend` is exact and faster.
//! - Deep girth-4 2D square grids (`d >= 5`) requiring `< 1e-3` accuracy, where length-6
//!   and length-8 loops create a readout error floor beyond 2x2 plaquette correction.

use std::cell::RefCell;

use num_complex::Complex64;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use smallvec::SmallVec;

use crate::backend::mps::{SvdWorkspace, ThinQr};
use crate::backend::{
    Backend, BasisSamples, NORM_CLAMP_MIN, dense_probability_len, reduced_density,
    reserve_dense_output, schmidt,
};
use crate::circuit::Instruction;
use crate::error::{PrismError, Result};
use crate::hash::FxHashMap;
use crate::limits::ResolvedLimits;
use crate::metadata::{BondReport, Exactness, ResolvedBackend};
use crate::pauli::PauliTerm;

mod bp;
mod evolve;
mod linalg;
mod readout;

use bp::{BpScratch, BpState, has_entangled_cycles, run_bp_pass};
use linalg::{ONE, ZERO};
use readout::{MAX_DENSE_CONTRACTION_QUBITS, find_plaquettes};

const DEFAULT_SVD_EPSILON: f64 = 1e-12;
const EXACT_DISCARD_BOUND: f64 = DEFAULT_SVD_EPSILON * DEFAULT_SVD_EPSILON;
const DEFAULT_BP_TOLERANCE: f64 = 1e-10;
const DEFAULT_BP_MAX_ITERS: usize = 100;

#[derive(Clone, Copy, Debug)]
pub(super) struct NeighborLeg {
    pub(super) edge: usize,
    pub(super) side: usize,
}

#[derive(Clone)]
pub(super) struct SiteTensor {
    pub(super) neighbors: SmallVec<[NeighborLeg; 6]>,
    pub(super) dims: SmallVec<[usize; 6]>,
    pub(super) data: Vec<Complex64>,
}

impl SiteTensor {
    fn new_zero_state() -> Self {
        Self {
            neighbors: SmallVec::new(),
            dims: SmallVec::new(),
            data: vec![ONE, ZERO],
        }
    }

    #[inline(always)]
    pub(super) fn bond_prod(&self) -> usize {
        self.dims.iter().product()
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct BondEdge {
    pub(super) endpoints: [usize; 2],
    pub(super) slots: [usize; 2],
    pub(super) dim: usize,
}

/// Graph-native tensor-network belief propagation backend with bounded bond dimension.
pub struct TensorNetworkBpBackend {
    num_qubits: usize,
    max_bond_dim: usize,
    svd_epsilon: f64,
    bp_tolerance: f64,
    bp_max_iters: usize,
    plaquette_readout: bool,
    sites: Vec<SiteTensor>,
    edges: Vec<BondEdge>,
    edge_map: FxHashMap<(usize, usize), usize>,
    bp: RefCell<BpState>,
    classical_bits: Vec<bool>,
    rng: ChaCha8Rng,
    total_discarded: f64,
    bond_high_water: usize,
    workspace_cap: u128,
    limits: ResolvedLimits,
    layer_touched: Vec<bool>,
    layer_2q_count: usize,
    bp_swept_for_truncation: bool,
    scratch_u: Vec<Complex64>,
    scratch_v: Vec<Complex64>,
    scratch_tmp: Vec<Complex64>,
    scratch_perm_u: Vec<Complex64>,
    scratch_perm_v: Vec<Complex64>,
    scratch_a_u: Vec<Complex64>,
    scratch_a_v: Vec<Complex64>,
    scratch_theta: Vec<Complex64>,
    scratch_m_u: Vec<Complex64>,
    scratch_m_v: Vec<Complex64>,
    qr_u: ThinQr,
    qr_v: ThinQr,
    svd: SvdWorkspace,
    bp_scratch: BpScratch,
}

impl Clone for TensorNetworkBpBackend {
    fn clone(&self) -> Self {
        Self {
            num_qubits: self.num_qubits,
            max_bond_dim: self.max_bond_dim,
            svd_epsilon: self.svd_epsilon,
            bp_tolerance: self.bp_tolerance,
            bp_max_iters: self.bp_max_iters,
            plaquette_readout: self.plaquette_readout,
            sites: self.sites.clone(),
            edges: self.edges.clone(),
            edge_map: self.edge_map.clone(),
            bp: RefCell::new(self.bp.borrow().clone()),
            classical_bits: self.classical_bits.clone(),
            rng: self.rng.clone(),
            total_discarded: self.total_discarded,
            bond_high_water: self.bond_high_water,
            workspace_cap: self.workspace_cap,
            limits: self.limits,
            layer_touched: self.layer_touched.clone(),
            layer_2q_count: self.layer_2q_count,
            bp_swept_for_truncation: self.bp_swept_for_truncation,
            scratch_u: Vec::new(),
            scratch_v: Vec::new(),
            scratch_tmp: Vec::new(),
            scratch_perm_u: Vec::new(),
            scratch_perm_v: Vec::new(),
            scratch_a_u: Vec::new(),
            scratch_a_v: Vec::new(),
            scratch_theta: Vec::new(),
            scratch_m_u: Vec::new(),
            scratch_m_v: Vec::new(),
            qr_u: ThinQr::default(),
            qr_v: ThinQr::default(),
            svd: SvdWorkspace::default(),
            bp_scratch: BpScratch::default(),
        }
    }
}

impl TensorNetworkBpBackend {
    /// Backend under the process default [`Limits`](crate::Limits).
    ///
    /// # Panics
    ///
    /// Panics if `max_bond_dim` is 0.
    pub fn new(seed: u64, max_bond_dim: usize) -> Self {
        assert!(
            max_bond_dim >= 1,
            "TN-BP max_bond_dim must be at least 1, got 0"
        );
        Self::with_limits(seed, max_bond_dim, &ResolvedLimits::process_default())
    }

    pub(crate) fn with_limits(seed: u64, max_bond_dim: usize, limits: &ResolvedLimits) -> Self {
        Self {
            num_qubits: 0,
            max_bond_dim,
            svd_epsilon: DEFAULT_SVD_EPSILON,
            bp_tolerance: DEFAULT_BP_TOLERANCE,
            bp_max_iters: DEFAULT_BP_MAX_ITERS,
            plaquette_readout: true,
            sites: Vec::new(),
            edges: Vec::new(),
            edge_map: FxHashMap::default(),
            bp: RefCell::new(BpState::default()),
            classical_bits: Vec::new(),
            rng: ChaCha8Rng::seed_from_u64(seed),
            total_discarded: 0.0,
            bond_high_water: 1,
            workspace_cap: limits.mps_workspace_elements(),
            limits: *limits,
            layer_touched: Vec::new(),
            layer_2q_count: 0,
            bp_swept_for_truncation: false,
            scratch_u: Vec::new(),
            scratch_v: Vec::new(),
            scratch_tmp: Vec::new(),
            scratch_perm_u: Vec::new(),
            scratch_perm_v: Vec::new(),
            scratch_a_u: Vec::new(),
            scratch_a_v: Vec::new(),
            scratch_theta: Vec::new(),
            scratch_m_u: Vec::new(),
            scratch_m_v: Vec::new(),
            qr_u: ThinQr::default(),
            qr_v: ThinQr::default(),
            svd: SvdWorkspace::default(),
            bp_scratch: BpScratch::default(),
        }
    }

    /// Set the relative singular-value truncation threshold in `[0, 1)`.
    ///
    /// # Panics
    ///
    /// Panics unless `0.0 <= epsilon < 1.0`.
    pub fn set_svd_epsilon(&mut self, epsilon: f64) {
        assert!(
            (0.0..1.0).contains(&epsilon),
            "svd epsilon must lie in [0, 1)"
        );
        self.svd_epsilon = epsilon;
    }

    /// Set the Frobenius convergence tolerance for belief-propagation message sweeps.
    ///
    /// # Panics
    ///
    /// Panics unless `tol` is finite and strictly positive.
    pub fn set_bp_tolerance(&mut self, tol: f64) {
        assert!(
            tol.is_finite() && tol > 0.0,
            "BP tolerance must be finite and > 0, got {tol}"
        );
        self.bp_tolerance = tol;
    }

    /// Set the maximum iteration count per global belief-propagation sweep.
    ///
    /// # Panics
    ///
    /// Panics if `max_iters` is 0.
    pub fn set_bp_max_iters(&mut self, max_iters: usize) {
        assert!(max_iters >= 1, "BP max_iters must be at least 1");
        self.bp_max_iters = max_iters;
    }

    /// Enable or disable 2x2 plaquette 1-loop readout correction on girth-4 cycles.
    pub fn set_plaquette_readout(&mut self, enabled: bool) {
        self.plaquette_readout = enabled;
    }

    /// Converge belief-propagation messages if stale and return the final Frobenius residual.
    pub fn bp_residual(&self) -> f64 {
        self.ensure_bp_const();
        self.bp.borrow().residual
    }

    /// Iteration count taken by the most recent global belief-propagation sweep.
    pub fn bp_iterations(&self) -> usize {
        self.ensure_bp_const();
        self.bp.borrow().iterations
    }

    /// Cumulative relative squared singular weight discarded across all two-site truncations.
    pub fn total_discarded(&self) -> f64 {
        self.total_discarded
    }

    /// Configured bond dimension ceiling.
    pub fn max_bond_dim(&self) -> usize {
        self.max_bond_dim
    }

    /// Largest bond dimension currently held on any edge in the graph.
    pub fn current_max_bond_dim(&self) -> usize {
        self.edges.iter().map(|e| e.dim).max().unwrap_or(1)
    }

    /// Number of interaction edges currently active in the graph.
    pub fn num_edges(&self) -> usize {
        self.edges.len()
    }

    /// Largest absolute 4-cycle loop weight `|w_P|` across all 2x2 plaquettes in the graph.
    pub fn max_plaquette_loop_weight(&self) -> f64 {
        self.max_plaquette_loop_weight_inner()
    }

    pub(super) fn run_bp_inner(&mut self) {
        let mut bp = self.bp.borrow_mut();
        run_bp_pass(
            &self.sites,
            &self.edges,
            &mut bp,
            self.bp_tolerance,
            self.bp_max_iters,
            &mut self.bp_scratch,
        );
    }

    pub(super) fn ensure_bp_const(&self) {
        if !self.bp.borrow().dirty {
            return;
        }
        let mut scratch = BpScratch::default();
        let mut bp = self.bp.borrow_mut();
        run_bp_pass(
            &self.sites,
            &self.edges,
            &mut bp,
            self.bp_tolerance,
            self.bp_max_iters,
            &mut scratch,
        );
    }

    fn has_cycles(&self) -> bool {
        has_entangled_cycles(&self.sites, &self.edges)
    }
}

impl crate::backend::sealed::Sealed for TensorNetworkBpBackend {
    fn limits(&self) -> ResolvedLimits {
        self.limits
    }

    fn capabilities(&self) -> crate::backend::BackendCapabilities {
        crate::backend::BackendCapabilities {
            two_qubit_kraus: true,
            native_sampling: true,
            pauli_expectation: true,
            ..crate::backend::BackendCapabilities::DEFAULT
        }
    }
}

impl Backend for TensorNetworkBpBackend {
    fn name(&self) -> &'static str {
        "tn_bp"
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn resolved(&self) -> ResolvedBackend {
        ResolvedBackend::TensorNetworkBp
    }

    fn exactness(&self) -> Exactness {
        if !self.has_cycles() && self.total_discarded <= EXACT_DISCARD_BOUND {
            Exactness::Exact
        } else if !self.has_cycles() {
            Exactness::Approximate {
                fidelity_lower_bound: Some((1.0 - self.total_discarded).max(0.0)),
            }
        } else {
            Exactness::Approximate {
                fidelity_lower_bound: None,
            }
        }
    }

    fn bond_report(&self) -> Option<BondReport> {
        Some(BondReport {
            peak: self.bond_high_water,
            cap: self.max_bond_dim,
        })
    }

    fn init(&mut self, num_qubits: usize, num_classical_bits: usize) -> Result<()> {
        self.limits.validate()?;
        self.num_qubits = num_qubits;
        self.total_discarded = 0.0;
        self.bond_high_water = 1;
        self.layer_2q_count = 0;
        self.bp_swept_for_truncation = false;
        self.layer_touched.clear();
        self.layer_touched.resize(num_qubits, false);
        crate::backend::init_classical_bits(&mut self.classical_bits, num_classical_bits);
        self.sites = (0..num_qubits)
            .map(|_| SiteTensor::new_zero_state())
            .collect();
        self.edges.clear();
        self.edge_map.clear();
        {
            let mut bp = self.bp.borrow_mut();
            bp.msgs.clear();
            bp.dirty = false;
            bp.residual = 0.0;
            bp.iterations = 0;
        }
        Ok(())
    }

    fn apply(&mut self, instruction: &Instruction) -> Result<()> {
        match instruction {
            Instruction::Gate { gate, targets } => self.dispatch_gate(gate, targets),
            Instruction::Measure {
                qubit,
                classical_bit,
            } => self.apply_measure(*qubit, *classical_bit),
            Instruction::Reset { qubit } => self.apply_reset(*qubit),
            Instruction::Barrier { .. } => Ok(()),
            Instruction::Conditional {
                condition,
                gate,
                targets,
            } => {
                if condition.evaluate(&self.classical_bits) {
                    self.dispatch_gate(gate, targets)?;
                }
                Ok(())
            }
            Instruction::Region(region) => self.apply_region(region),
            Instruction::Save { label, .. } => {
                Err(crate::backend::save_not_applied("TensorNetworkBp", label))
            }
        }
    }

    fn apply_instructions(&mut self, instructions: &[Instruction]) -> Result<()> {
        for inst in instructions {
            self.apply(inst)?;
        }
        if self.bp.borrow().dirty && !self.edges.is_empty() {
            self.run_bp_inner();
        }
        Ok(())
    }

    fn reset(&mut self, qubit: usize) -> Result<()> {
        self.apply_reset(qubit)
    }

    fn classical_results(&self) -> &[bool] {
        &self.classical_bits
    }

    fn set_classical_bit(&mut self, bit: usize, value: bool) -> Result<()> {
        self.classical_bits[bit] = value;
        Ok(())
    }

    fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    fn apply_1q_matrix(&mut self, qubit: usize, matrix: &[[Complex64; 2]; 2]) -> Result<()> {
        self.apply_1q_inner(qubit, matrix, false);
        Ok(())
    }

    fn reduced_density_matrix_1q(&self, qubit: usize) -> Result<[[Complex64; 2]; 2]> {
        self.ensure_bp_const();
        let rho = self.site_rdm_1q_converged(qubit);
        if self.plaquette_readout && self.sites[qubit].neighbors.len() >= 2 {
            let plaquettes = find_plaquettes(&self.sites, &self.edges);
            if !plaquettes.is_empty() {
                let ex = self.pauli_expectation_1q_with_plaquettes(
                    qubit,
                    crate::pauli::PauliAxis::X,
                    &plaquettes,
                );
                let ey = self.pauli_expectation_1q_with_plaquettes(
                    qubit,
                    crate::pauli::PauliAxis::Y,
                    &plaquettes,
                );
                let ez = self.pauli_expectation_1q_with_plaquettes(
                    qubit,
                    crate::pauli::PauliAxis::Z,
                    &plaquettes,
                );
                let p0 = ((1.0 + ez) * 0.5).clamp(0.0, 1.0);
                let p1 = (1.0 - p0).clamp(0.0, 1.0);
                let off = Complex64::new(ex * 0.5, -ey * 0.5);
                return Ok([
                    [Complex64::new(p0, 0.0), off],
                    [off.conj(), Complex64::new(p1, 0.0)],
                ]);
            }
        }
        Ok(rho)
    }

    fn reduced_density_matrix(&mut self, subsystem: &[usize]) -> Result<Vec<Complex64>> {
        schmidt::validate_qubit_set(subsystem, self.num_qubits)?;
        let k = subsystem.len();
        let _dim = reduced_density::reduced_density_side(self.name(), k, &self.limits)?;
        if self.bp.borrow().dirty {
            self.run_bp_inner();
        }
        if k == 1 {
            let rho = self.reduced_density_matrix_1q(subsystem[0])?;
            return Ok(vec![rho[0][0], rho[0][1], rho[1][0], rho[1][1]]);
        }
        if k <= 2 {
            return Ok(self.rdm_from_paulis(subsystem));
        }
        if self.num_qubits <= MAX_DENSE_CONTRACTION_QUBITS {
            let state = self.contract_dense_statevector()?;
            let mut rho =
                reduced_density::dense_reduced_density(&state, self.num_qubits, subsystem);
            reduced_density::normalize_trace(&mut rho, 1usize << k);
            return Ok(rho);
        }
        Err(PrismError::BackendUnsupported {
            backend: self.name().into(),
            operation: format!(
                "reduced density matrix on {k} qubits for {}-qubit TN-BP state",
                self.num_qubits
            ),
        })
    }

    fn pauli_expectations(&self, observables: &[Vec<PauliTerm>]) -> Result<Vec<f64>> {
        for obs in observables {
            crate::observable::validate_observable(obs, self.num_qubits)?;
        }
        if self.num_qubits == 0 {
            return Ok(vec![1.0; observables.len()]);
        }
        self.ensure_bp_const();
        let plaquettes = if self.plaquette_readout {
            find_plaquettes(&self.sites, &self.edges)
        } else {
            Vec::new()
        };
        let mut out = Vec::with_capacity(observables.len());
        for obs in observables {
            out.push(self.pauli_expectation_terms_with_plaquettes(obs, &plaquettes));
        }
        Ok(out)
    }

    fn probabilities(&self) -> Result<Vec<f64>> {
        if self.num_qubits > MAX_DENSE_CONTRACTION_QUBITS {
            return Err(PrismError::BackendUnsupported {
                backend: self.name().into(),
                operation: format!(
                    "dense probabilities for {} qubits (supported up to {MAX_DENSE_CONTRACTION_QUBITS} qubits)",
                    self.num_qubits
                ),
            });
        }
        let dim = dense_probability_len(self.name(), self.num_qubits, &self.limits)?;
        let mut probs = Vec::new();
        reserve_dense_output(&mut probs, dim, self.name(), "probabilities")?;
        let state = self.contract_dense_statevector_with_dim(dim)?;
        probs.extend(state.iter().map(Complex64::norm_sqr));
        let sum: f64 = probs.iter().sum();
        if sum > NORM_CLAMP_MIN {
            let inv = 1.0 / sum;
            for p in &mut probs {
                *p *= inv;
            }
        }
        Ok(probs)
    }

    fn export_statevector(&self) -> Result<Vec<Complex64>> {
        self.contract_dense_statevector()
    }

    fn sample_basis_states(&mut self, num_shots: usize, seed: u64) -> Result<BasisSamples> {
        if self.bp.borrow().dirty {
            self.run_bp_inner();
        }
        self.sample_basis_states_bp(num_shots, seed)
    }

    fn schmidt_values(&mut self, subsystem: &[usize]) -> Result<Vec<f64>> {
        schmidt::validate_subsystem(subsystem, self.num_qubits)?;
        if self.num_qubits <= MAX_DENSE_CONTRACTION_QUBITS {
            let state = self.contract_dense_statevector()?;
            return schmidt::dense_schmidt_values(
                self.name(),
                &state,
                self.num_qubits,
                subsystem,
                &self.limits,
            );
        }
        Err(PrismError::BackendUnsupported {
            backend: self.name().into(),
            operation: format!(
                "Schmidt values for {}-qubit TN-BP state (supported up to {MAX_DENSE_CONTRACTION_QUBITS} qubits)",
                self.num_qubits
            ),
        })
    }
}

#[cfg(test)]
mod tests;
