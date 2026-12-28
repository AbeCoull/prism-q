//! Pauli propagation engines for circuits of Clifford gates and Pauli
//! rotations: SPP samples backward Heisenberg propagation stochastically, SPD
//! carries the full weighted Pauli sum with optional truncation, and the Pauli
//! path engine carries the same sum through a noise model. None materializes a
//! state vector.
//!
//! Z-axis rotations (`T`, `Tdg`, `Rz`, `P`), the two-qubit `Rzz` and multi-qubit
//! `PauliRot` strings branch natively, as do `Rx` and `Ry` in SPD and the Pauli
//! path engine; SPP lowers those two to Clifford conjugation around one `Rz`
//! before the run, a `Fused` matrix lowers to the named gate it equals up to
//! phase or to its ZYZ Euler triple, and a `Cu` with a diagonal or Pauli target
//! lowers to Z rotations and Cliffords.

use num_complex::Complex64;

use std::borrow::Cow;

use crate::circuit::clifford_t::is_pauli_native;
use crate::circuit::{Circuit, Instruction, SmallVec};
use crate::engines::compiled::PauliVec;
use crate::error::{PrismError, Result};
use crate::gates::Gate;

mod astar;
mod dag_ad;
#[cfg(feature = "gpu")]
mod gpu;
mod lower;
mod mitm;
mod pauli_path;
pub mod primal_dual;
pub mod quotient;
mod spd;
mod spp;
mod sum;

pub(crate) use dag_ad::{CompiledPauliGradient, gates_reaching};
pub use dag_ad::{PauliDagAd, PauliDagGradient, PauliDagOptions, run_noisy_expectation_gradient};
#[cfg(feature = "gpu")]
pub use gpu::{
    GPU_PAULI_PATH_MAX_QUBITS, run_pauli_path_marginals_gpu,
    run_pauli_path_observable_budgeted_gpu, run_pauli_path_observable_gpu,
    run_pauli_path_observable_with_gpu, run_pauli_path_observables_budgeted_gpu,
    run_pauli_path_observables_gpu, run_spd_observable_budgeted_gpu,
};
pub use mitm::{
    MitmOptions, MitmResult, MitmScheduleMode, run_mitm_hamiltonian_parallel, run_mitm_observable,
    run_mitm_weighted_observable,
};
pub use pauli_path::{
    PauliPathMarginalsResult, PauliPathResult, PauliPathSubsetResult, run_pauli_path_marginals,
    run_pauli_path_observable, run_pauli_path_observable_budgeted,
    run_pauli_path_observable_from_state, run_pauli_path_observable_with,
    run_pauli_path_subset_probabilities,
};
pub(crate) use pauli_path::{
    run_pauli_path_observables_certified, run_pauli_path_observables_with,
    run_pauli_path_weighted_certified, run_pauli_path_weighted_observable,
    validate_pauli_path_noise,
};
pub(crate) use spd::{
    PreparedSpd, run_spd_exact_within, run_spd_observables_with, run_spd_weighted_observable_with,
};
pub use spd::{
    SpdObservableResult, SpdResult, SpdTruncation, inverse_light_cone, run_spd, run_spd_observable,
    run_spd_observable_budgeted, run_spd_observable_from_state, run_spd_observable_light_cone,
    run_spd_with,
};
pub use spp::{
    SppObservableResult, SppResult, run_spp, run_spp_observable, run_spp_observable_from_state,
};
pub(crate) use spp::{Welford, run_spp_observables};
pub(super) use sum::propagate_register_rotations;

/// Absolute ceiling on the weighted-Pauli term count, enforced even in exact
/// mode (`max_terms == 0`). Without a per-step truncation budget the term set
/// grows as `2^(in-cone branching rotations)`; this caps transient memory the
/// same way the stabilizer-rank backend does. Exceeding it is an error, not a
/// silent truncation: callers wanting bounded approximate evaluation pass a
/// nonzero `max_terms` instead.
const SPD_MAX_TERMS_CEILING: usize = 1 << 20;

#[inline]
fn check_spd_term_ceiling(len: usize, backend: &str) -> Result<()> {
    if len > SPD_MAX_TERMS_CEILING {
        return Err(spd_term_ceiling_error(backend));
    }
    Ok(())
}

fn spd_term_ceiling_error(backend: &str) -> PrismError {
    PrismError::BackendUnsupported {
        backend: backend.into(),
        operation: format!(
            "weighted-Pauli sum exceeded {SPD_MAX_TERMS_CEILING} terms; pass a nonzero \
             max_terms for bounded approximate truncation"
        ),
    }
}

/// Rotation angle of the Z-axis rotation a gate lowers to, if any.
///
/// `P(λ)` and `Rz(λ)` differ by the global phase `e^{-iλ/2}`, which conjugation
/// discards, so both report `λ`. Clifford Z rotations (`Z`, `S`, `Sdg`) are
/// deliberately absent: they conjugate exactly through the Clifford path and
/// would otherwise branch into a term with a rounding-noise coefficient.
#[inline]
fn z_rotation_angle(gate: &Gate) -> Option<f64> {
    match gate {
        Gate::T => Some(std::f64::consts::FRAC_PI_4),
        Gate::Tdg => Some(-std::f64::consts::FRAC_PI_4),
        Gate::Rz(theta) | Gate::P(theta) => Some(*theta),
        _ => None,
    }
}

#[inline]
fn zz_rotation_angle(gate: &Gate) -> Option<f64> {
    match gate {
        Gate::Rzz(theta) => Some(*theta),
        _ => None,
    }
}

#[inline(always)]
pub(super) fn snap_trig_pair(sin: f64, cos: f64) -> (f64, f64) {
    if sin.abs() <= crate::gates::IDENTITY_EPS {
        (0.0, cos.signum())
    } else if cos.abs() <= crate::gates::IDENTITY_EPS {
        (sin.signum(), 0.0)
    } else {
        (sin, cos)
    }
}

#[inline(always)]
pub(super) fn snapped_sin_cos(theta: f64) -> (f64, f64) {
    let (sin, cos) = theta.sin_cos();
    snap_trig_pair(sin, cos)
}

/// Validate the circuit and lower every gate `native` rejects in one walk.
///
/// Multi-qubit `PauliRot` strings, `Rx` and `Ry`, unless `native` keeps them,
/// expand through the shared CNOT-ladder lowering into Clifford conjugation
/// around one `Rz`, and `Fused` matrices, `Cu`, and `Mcu` gates lower into
/// Clifford and Pauli-rotation primitives; `Rzz` stays native and branches
/// directly on the `Z⊗Z` anticommutation test. The lowering tests sit on the
/// walk's rejection path, so a circuit needing none pays no second scan and
/// borrows through unchanged.
fn validate_and_lower<'c>(
    circuit: &'c Circuit,
    backend: &'static str,
    native: fn(&Gate) -> bool,
) -> Result<Cow<'c, Circuit>> {
    let reject = |operation: String| PrismError::BackendUnsupported {
        backend: backend.to_string(),
        operation,
    };
    let mut needs_lowering = false;
    for inst in &circuit.instructions {
        match inst {
            Instruction::Gate { gate, targets } => {
                if native(gate) {
                    continue;
                }
                lower::lower_gate_for_pauli(gate, targets, native, &mut |_, _| {})
                    .map_err(reject)?;
                needs_lowering = true;
            }
            Instruction::Barrier { .. } => {}
            Instruction::Save { .. }
            | Instruction::Measure { .. }
            | Instruction::Reset { .. }
            | Instruction::Conditional { .. }
            | Instruction::Region(_) => {
                return Err(PrismError::IncompatibleBackend {
                    backend: backend.to_string(),
                    reason: "Pauli propagation requires a unitary circuit without measurements, \
                         resets, or conditionals"
                        .to_string(),
                });
            }
        }
    }
    if !needs_lowering {
        return Ok(Cow::Borrowed(circuit));
    }

    let mut out: Vec<Instruction> = Vec::with_capacity(circuit.instructions.len() * 2);
    for inst in &circuit.instructions {
        let Instruction::Gate { gate, targets } = inst else {
            out.push(inst.clone());
            continue;
        };
        if native(gate) {
            out.push(inst.clone());
            continue;
        }
        lower::lower_gate_for_pauli(gate, targets, native, &mut |gate, tgts| {
            out.push(Instruction::Gate {
                gate,
                targets: SmallVec::from_slice(tgts),
            });
        })
        .map_err(reject)?;
    }
    Ok(Cow::Owned(circuit.with_instructions(out)))
}

/// Validate that `circuit` lowers to the Pauli gate set without allocating a lowered copy.
pub(crate) fn validate_pauli_circuit(
    circuit: &Circuit,
    backend: &'static str,
    allow_rx_ry_pauli_rot: bool,
) -> Result<()> {
    let native: fn(&Gate) -> bool = if allow_rx_ry_pauli_rot {
        is_spd_native
    } else {
        is_pauli_native
    };
    let allow_resets = backend == "PauliPath";
    let reject = |operation: String| PrismError::BackendUnsupported {
        backend: backend.to_string(),
        operation,
    };
    for inst in &circuit.instructions {
        match inst {
            Instruction::Gate { gate, targets } => {
                if !native(gate) {
                    lower::lower_gate_for_pauli(gate, targets, native, &mut |_, _| {})
                        .map_err(reject)?;
                }
            }
            Instruction::Barrier { .. } => {}
            Instruction::Reset { qubit } if allow_resets => {
                if *qubit >= circuit.num_qubits {
                    return Err(PrismError::InvalidQubit {
                        index: *qubit,
                        register_size: circuit.num_qubits,
                    });
                }
            }
            Instruction::Save { .. }
            | Instruction::Measure { .. }
            | Instruction::Reset { .. }
            | Instruction::Conditional { .. }
            | Instruction::Region(_) => {
                return Err(PrismError::IncompatibleBackend {
                    backend: backend.to_string(),
                    reason: if allow_resets {
                        "Pauli path propagation requires a circuit without measurements or \
                         conditionals"
                            .to_string()
                    } else {
                        "Pauli propagation requires a unitary circuit without measurements, \
                         resets, or conditionals"
                            .to_string()
                    },
                });
            }
        }
    }
    Ok(())
}

/// Product initial state for Heisenberg Pauli propagation.
#[derive(Debug, Clone, PartialEq)]
pub enum PauliInitialState {
    /// Computational `|0...0⟩` state (`⟨Z_q⟩ = +1`, `⟨X_q⟩ = ⟨Y_q⟩ = 0`).
    Zero,
    /// Computational basis state `|b⟩`, with qubit `q` in word `q / 64`, bit `q % 64`.
    ComputationalBasis(Vec<u64>),
    /// Arbitrary single-qubit product state `⊗_q ρ_q`, specified by per-qubit Bloch vectors
    /// `[⟨X_q⟩, ⟨Y_q⟩, ⟨Z_q⟩]`.
    ProductBloch(Vec<[f64; 3]>),
}

impl PauliInitialState {
    /// Computational basis state `|index⟩` for up to 64 qubits (qubit 0 in bit 0).
    pub fn from_basis_index(num_qubits: usize, index: u64) -> Self {
        let mut words = vec![0u64; num_qubits.div_ceil(64)];
        if let Some(first) = words.first_mut() {
            let mask = if num_qubits >= 64 {
                u64::MAX
            } else {
                (1u64 << num_qubits) - 1
            };
            *first = index & mask;
        }
        Self::ComputationalBasis(words)
    }

    /// Computational basis state from one boolean per qubit (`false` = `|0⟩`, `true` = `|1⟩`).
    pub fn from_basis_bits(bits: &[bool]) -> Self {
        let mut words = vec![0u64; bits.len().div_ceil(64)];
        for (q, &bit) in bits.iter().enumerate() {
            if bit {
                words[q / 64] |= 1u64 << (q % 64);
            }
        }
        Self::ComputationalBasis(words)
    }

    /// Product state from per-qubit Bloch vectors `[⟨X_q⟩, ⟨Y_q⟩, ⟨Z_q⟩]`.
    pub fn from_bloch_vectors(bloch: Vec<[f64; 3]>) -> Self {
        Self::ProductBloch(bloch)
    }

    /// Pure product state `⊗_q (a_q |0⟩ + b_q |1⟩)` from normalized 1-qubit state pairs.
    pub fn from_product_qubits(states: &[[Complex64; 2]]) -> Result<Self> {
        let mut bloch = Vec::with_capacity(states.len());
        for (q, &[a, b]) in states.iter().enumerate() {
            let norm_sq = a.norm_sqr() + b.norm_sqr();
            if !norm_sq.is_finite() || (norm_sq - 1.0).abs() > 1e-6 {
                return Err(PrismError::InvalidParameter {
                    message: format!(
                        "initial product qubit {q} is not normalized (|a|^2 + |b|^2 = {norm_sq})"
                    ),
                });
            }
            let ab = a.conj() * b;
            bloch.push([2.0 * ab.re, 2.0 * ab.im, a.norm_sqr() - b.norm_sqr()]);
        }
        Ok(Self::ProductBloch(bloch))
    }

    /// Validate that the state dimensions and Bloch vectors match `num_qubits`.
    pub(crate) fn validate(&self, num_qubits: usize) -> Result<()> {
        match self {
            Self::Zero => Ok(()),
            Self::ComputationalBasis(words) => {
                let needed = num_qubits.div_ceil(64);
                if words.len() < needed {
                    return Err(PrismError::InvalidParameter {
                        message: format!(
                            "computational basis state has {} word(s), expected at least {needed} \
                             for {num_qubits} qubits",
                            words.len()
                        ),
                    });
                }
                Ok(())
            }
            Self::ProductBloch(bloch) => {
                if bloch.len() != num_qubits {
                    return Err(PrismError::InvalidParameter {
                        message: format!(
                            "product Bloch state has {} qubit(s), expected {num_qubits}",
                            bloch.len()
                        ),
                    });
                }
                for (q, &[bx, by, bz]) in bloch.iter().enumerate() {
                    let r2 = bx * bx + by * by + bz * bz;
                    if !r2.is_finite() || r2 > 1.0 + 1e-6 {
                        return Err(PrismError::InvalidParameter {
                            message: format!("Bloch vector on qubit {q} has squared norm {r2} > 1"),
                        });
                    }
                }
                Ok(())
            }
        }
    }

    /// Evaluate `Tr(rho_0 P(x, z))` for a Hermitian Pauli string `P(x, z)`.
    #[inline(always)]
    pub(super) fn eval_hermitian(&self, x: &[u64], z: &[u64]) -> f64 {
        match self {
            Self::Zero => {
                if x.iter().all(|&w| w == 0) {
                    1.0
                } else {
                    0.0
                }
            }
            Self::ComputationalBasis(bits) => {
                if !x.iter().all(|&w| w == 0) {
                    return 0.0;
                }
                let mut parity = 0u32;
                for (&zw, &bw) in z.iter().zip(bits) {
                    parity ^= (zw & bw).count_ones();
                }
                if parity & 1 == 0 { 1.0 } else { -1.0 }
            }
            Self::ProductBloch(bloch) => {
                let mut val = 1.0;
                for (w, (&xw, &zw)) in x.iter().zip(z).enumerate() {
                    let mut active = xw | zw;
                    let base = w * 64;
                    while active != 0 {
                        let bit = active.trailing_zeros() as usize;
                        active &= active - 1;
                        let q = base + bit;
                        let xb = (xw >> bit) & 1;
                        let zb = (zw >> bit) & 1;
                        let axis = match (xb, zb) {
                            (1, 0) => 0,
                            (1, 1) => 1,
                            _ => 2,
                        };
                        let factor = bloch[q][axis];
                        if factor == 0.0 {
                            return 0.0;
                        }
                        val *= factor;
                    }
                }
                val
            }
        }
    }
}

/// Gates the deterministic engines take without lowering: the shared native set
/// plus `Rx`, `Ry` and `PauliRot`, which branch on their own Pauli string.
fn is_spd_native(gate: &Gate) -> bool {
    is_pauli_native(gate) || matches!(gate, Gate::Rx(_) | Gate::Ry(_) | Gate::PauliRot(_))
}

fn count_branching_gates(circuit: &Circuit) -> usize {
    circuit
        .instructions
        .iter()
        .filter(|inst| match inst {
            Instruction::Gate { gate, .. } => {
                z_rotation_angle(gate).is_some()
                    || zz_rotation_angle(gate).is_some()
                    || matches!(gate, Gate::Rx(_) | Gate::Ry(_) | Gate::PauliRot(_))
            }
            _ => false,
        })
        .count()
}

pub use crate::pauli::{PauliAxis, PauliTerm};

fn pauli_vec_from_terms(
    num_qubits: usize,
    terms: &[PauliTerm],
) -> std::result::Result<(PauliVec, Complex64), crate::error::PrismError> {
    let num_words = num_qubits.div_ceil(64);
    let mut pv = PauliVec::new(num_words);
    let mut coeff = Complex64::new(1.0, 0.0);
    let mut seen = vec![false; num_qubits];
    for term in terms {
        if term.qubit >= num_qubits {
            return Err(crate::error::PrismError::InvalidQubit {
                index: term.qubit,
                register_size: num_qubits,
            });
        }
        if seen[term.qubit] {
            return Err(crate::error::PrismError::InvalidParameter {
                message: format!(
                    "joint Pauli observable has duplicate factor on qubit {}",
                    term.qubit
                ),
            });
        }
        seen[term.qubit] = true;
        match term.axis {
            PauliAxis::X => {
                pv.x[term.qubit / 64] |= 1u64 << (term.qubit % 64);
            }
            PauliAxis::Z => {
                pv.z[term.qubit / 64] |= 1u64 << (term.qubit % 64);
            }
            PauliAxis::Y => {
                pv.x[term.qubit / 64] |= 1u64 << (term.qubit % 64);
                pv.z[term.qubit / 64] |= 1u64 << (term.qubit % 64);
                coeff *= Complex64::new(0.0, 1.0);
            }
        }
    }
    Ok((pv, coeff))
}

fn pauli_vec_hermitian_from_terms(num_qubits: usize, terms: &[PauliTerm]) -> Result<PauliVec> {
    let (pv, _) = pauli_vec_from_terms(num_qubits, terms)?;
    Ok(pv)
}

#[inline(always)]
fn pv_get_bit(words: &[u64], qubit: usize) -> bool {
    (words[qubit / 64] >> (qubit % 64)) & 1 != 0
}

#[inline(always)]
fn clifford_conjugation_phase(gate: &Gate, targets: &[usize], x: &[u64], z: &[u64]) -> Complex64 {
    match gate {
        Gate::H => {
            let q = targets[0];
            if pv_get_bit(x, q) && pv_get_bit(z, q) {
                Complex64::new(-1.0, 0.0)
            } else {
                Complex64::new(1.0, 0.0)
            }
        }
        Gate::S => {
            let q = targets[0];
            if pv_get_bit(x, q) {
                Complex64::new(0.0, -1.0)
            } else {
                Complex64::new(1.0, 0.0)
            }
        }
        Gate::Sdg => {
            let q = targets[0];
            if pv_get_bit(x, q) {
                Complex64::new(0.0, 1.0)
            } else {
                Complex64::new(1.0, 0.0)
            }
        }
        Gate::X => {
            let q = targets[0];
            if pv_get_bit(z, q) {
                Complex64::new(-1.0, 0.0)
            } else {
                Complex64::new(1.0, 0.0)
            }
        }
        Gate::Y => {
            let q = targets[0];
            let xq = pv_get_bit(x, q);
            let zq = pv_get_bit(z, q);
            if xq ^ zq {
                Complex64::new(-1.0, 0.0)
            } else {
                Complex64::new(1.0, 0.0)
            }
        }
        Gate::Z => {
            let q = targets[0];
            if pv_get_bit(x, q) {
                Complex64::new(-1.0, 0.0)
            } else {
                Complex64::new(1.0, 0.0)
            }
        }
        Gate::SX => {
            let q = targets[0];
            if pv_get_bit(z, q) {
                Complex64::new(0.0, 1.0)
            } else {
                Complex64::new(1.0, 0.0)
            }
        }
        Gate::SXdg => {
            let q = targets[0];
            if pv_get_bit(z, q) {
                Complex64::new(0.0, -1.0)
            } else {
                Complex64::new(1.0, 0.0)
            }
        }
        Gate::Cz => {
            let q0 = targets[0];
            let q1 = targets[1];
            if pv_get_bit(x, q0) && pv_get_bit(x, q1) {
                Complex64::new(-1.0, 0.0)
            } else {
                Complex64::new(1.0, 0.0)
            }
        }
        _ => Complex64::new(1.0, 0.0),
    }
}

#[cfg(test)]
mod tests;
