//! Exact, resource-checked backend migrations for [`Session`].

use num_complex::Complex64;

use super::{Session, SessionState};
use crate::backend::Backend;
use crate::backend::density_matrix::DensityMatrixBackend;
use crate::backend::product::ProductStateBackend;
use crate::backend::stabilizer::StabilizerBackend;
use crate::backend::statevector::StatevectorBackend;
use crate::circuit::Instruction;
use crate::error::{PrismError, Result};
use crate::gates::Gate;
use crate::limits::LimitKnob;
use crate::sim::BackendKind;

const STAB_MATCH_EPS: f64 = 1e-11;

/// Classify a single-qubit state `[a, b]` into the Clifford gates that prepare it
/// from `|0>` up to global phase, or `None` if it is not a stabilizer eigenstate.
fn clifford_prep_1q(state: [Complex64; 2]) -> Option<&'static [Gate]> {
    let [a, b] = state;
    let na2 = a.norm_sqr();
    let nb2 = b.norm_sqr();
    let total = na2 + nb2;
    if total <= 1e-24 {
        return None;
    }
    if nb2 <= STAB_MATCH_EPS * total {
        return Some(&[]);
    }
    if na2 <= STAB_MATCH_EPS * total {
        return Some(&[Gate::X]);
    }
    if (na2 - nb2).abs() > STAB_MATCH_EPS * total {
        return None;
    }
    let ratio = b / a;
    if (ratio - Complex64::new(1.0, 0.0)).norm() < STAB_MATCH_EPS {
        Some(&[Gate::H])
    } else if (ratio - Complex64::new(-1.0, 0.0)).norm() < STAB_MATCH_EPS {
        Some(&[Gate::X, Gate::H])
    } else if (ratio - Complex64::new(0.0, 1.0)).norm() < STAB_MATCH_EPS {
        Some(&[Gate::H, Gate::S])
    } else if (ratio - Complex64::new(0.0, -1.0)).norm() < STAB_MATCH_EPS {
        Some(&[Gate::H, Gate::Sdg])
    } else {
        None
    }
}

/// Expand a product state into `dst` (length `2^n`), preserving exact global
/// phase and normalization (including unnormalized states).
pub(super) fn expand_product_amplitudes(product: &ProductStateBackend, dst: &mut [Complex64]) {
    dst.fill(Complex64::new(0.0, 0.0));
    dst[0] = Complex64::new(1.0, 0.0);
    let mut span = 1usize;
    for &[alpha, beta] in product.qubit_amplitudes() {
        for idx in 0..span {
            let v = dst[idx];
            dst[idx] = v * alpha;
            dst[idx + span] = v * beta;
        }
        span <<= 1;
    }
}

/// Expand a product state into a `2^n` statevector backend, preserving exact
/// global phase, normalization, and RNG state.
fn expand_product_to_statevector(
    product: &ProductStateBackend,
    num_qubits: usize,
    limits: &crate::limits::ResolvedLimits,
) -> Result<StatevectorBackend> {
    crate::backend::check_state_allocation(
        "statevector",
        num_qubits,
        limits.statevector_qubits,
        LimitKnob::StatevectorQubits,
    )?;
    let mut sv = StatevectorBackend::with_limits(0, limits);
    let dst = sv.ensure_host_state_mut(num_qubits, 0)?;
    expand_product_amplitudes(product, dst);
    sv.set_rng(product.rng().clone());
    Ok(sv)
}

impl Session {
    pub(super) fn is_auto(&self) -> bool {
        matches!(self.requested_kind, BackendKind::Auto)
    }

    /// Attempt exact `Product -> Stabilizer` migration when every qubit is a
    /// stabilizer eigenstate and the session is normalized.
    pub(super) fn try_migrate_product_to_stabilizer(&mut self) -> Result<bool> {
        if !self.is_auto() || !self.normalized || !self.product_clifford_only {
            return Ok(false);
        }
        let SessionState::Product(ref prod) = self.state else {
            return Ok(false);
        };
        let mut prep: Vec<&'static [Gate]> = Vec::with_capacity(self.num_qubits);
        for &amp in prod.qubit_amplitudes() {
            let Some(seq) = clifford_prep_1q(amp) else {
                self.product_clifford_only = false;
                return Ok(false);
            };
            prep.push(seq);
        }
        let mut stab = StabilizerBackend::with_limits(0, &self.limits);
        stab.init(self.num_qubits, 0)?;
        for (q, gates) in prep.into_iter().enumerate() {
            for gate in gates {
                stab.apply(&Instruction::Gate {
                    gate: gate.clone(),
                    targets: smallvec::smallvec![q],
                })?;
            }
        }
        stab.set_rng(prod.rng().clone());
        self.state = SessionState::Stabilizer(Box::new(stab));
        Ok(true)
    }

    /// Migrate any pure-state backend to `StatevectorBackend` after checking
    /// resource limits. Leaves `self.state` untouched if migration fails.
    pub(super) fn migrate_to_statevector(&mut self) -> Result<()> {
        if matches!(self.state, SessionState::Statevector(_)) {
            return Ok(());
        }
        if matches!(self.state, SessionState::DensityMatrix(_)) {
            return Err(PrismError::BackendUnsupported {
                backend: "DensityMatrix".into(),
                operation: "migration to pure Statevector (mixed state cannot be demoted)".into(),
            });
        }
        crate::backend::check_state_allocation(
            "statevector",
            self.num_qubits,
            self.limits.statevector_qubits,
            LimitKnob::StatevectorQubits,
        )?;

        let sv = match &mut self.state {
            SessionState::Product(prod) => {
                expand_product_to_statevector(prod, self.num_qubits, &self.limits)?
            }
            SessionState::Statevector(_) | SessionState::DensityMatrix(_) => unreachable!(),
            other => {
                let rng = other.rng().clone();
                let amps = other.as_backend_mut().export_statevector()?;
                let mut sv = StatevectorBackend::with_limits(0, &self.limits);
                sv.load_host_state_in_place(&amps, self.num_qubits, 0)?;
                sv.set_rng(rng);
                sv
            }
        };
        self.state = SessionState::Statevector(Box::new(sv));
        Ok(())
    }

    /// Migrate any pure-state backend to `DensityMatrixBackend` (`rho = |psi><psi|`)
    /// after checking density-matrix resource limits. Leaves `self.state` untouched
    /// on failure.
    pub(super) fn migrate_to_density_matrix(&mut self) -> Result<()> {
        if matches!(self.state, SessionState::DensityMatrix(_)) {
            return Ok(());
        }
        crate::backend::check_state_allocation(
            "density_matrix",
            self.num_qubits,
            self.limits.density_matrix_qubits,
            LimitKnob::DensityMatrixQubits,
        )?;

        let rng = self.state.rng().clone();
        self.materialize_pending_restore()?;
        let mut dm = DensityMatrixBackend::with_limits(0, &self.limits);
        match &mut self.state {
            SessionState::Statevector(sv) => {
                let psi = sv.ensure_folded_state();
                dm.init_from_pure_state(psi, self.num_qubits, 0)?;
            }
            SessionState::Product(prod) => {
                let mut sv = expand_product_to_statevector(prod, self.num_qubits, &self.limits)?;
                let psi = sv.ensure_folded_state();
                dm.init_from_pure_state(psi, self.num_qubits, 0)?;
            }
            SessionState::DensityMatrix(_) => unreachable!(),
            other => {
                let psi = other.as_backend_mut().export_statevector()?;
                dm.init_from_pure_state(&psi, self.num_qubits, 0)?;
            }
        }
        dm.set_rng(rng);
        self.state = SessionState::DensityMatrix(Box::new(dm));
        Ok(())
    }

    fn ensure_compatible(
        &mut self,
        is_entangling: bool,
        is_clifford: bool,
        product_op: &str,
        stab_op: &str,
    ) -> Result<()> {
        match &self.state {
            SessionState::Product(_) => {
                if !is_entangling {
                    if !is_clifford {
                        self.product_clifford_only = false;
                    }
                    return Ok(());
                }
                if !self.is_auto() {
                    return Err(PrismError::BackendUnsupported {
                        backend: "ProductState".into(),
                        operation: format!("{product_op} on explicit ProductState session"),
                    });
                }
                if is_clifford && self.try_migrate_product_to_stabilizer()? {
                    return Ok(());
                }
                self.migrate_to_statevector()
            }
            SessionState::Stabilizer(_) => {
                if is_clifford {
                    return Ok(());
                }
                if !self.is_auto() {
                    return Err(PrismError::BackendUnsupported {
                        backend: "Stabilizer".into(),
                        operation: format!("{stab_op} on explicit Stabilizer session"),
                    });
                }
                self.migrate_to_statevector()
            }
            SessionState::Statevector(_)
            | SessionState::DensityMatrix(_)
            | SessionState::Sparse(_)
            | SessionState::Mps(_) => Ok(()),
        }
    }

    /// Ensure the active backend can execute `circuit`; under `Auto`, perform an
    /// exact state-preserving migration when needed and within resource limits.
    pub(super) fn ensure_compatible_for_circuit(
        &mut self,
        circuit: &crate::circuit::Circuit,
    ) -> Result<()> {
        self.ensure_compatible(
            circuit.has_entangling_gates(),
            circuit.is_clifford_only(),
            "entangling circuit",
            "non-Clifford circuit",
        )
    }

    /// Ensure the active backend can execute a single gate.
    pub(super) fn ensure_compatible_for_gate(&mut self, gate: &Gate) -> Result<()> {
        let name = gate.name();
        self.ensure_compatible(
            gate.num_qubits() > 1,
            gate.is_clifford(),
            &format!("entangling gate `{name}`"),
            &format!("non-Clifford gate `{name}`"),
        )
    }
}
