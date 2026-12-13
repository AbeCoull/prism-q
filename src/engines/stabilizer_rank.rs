//! Stabilizer rank simulation for Clifford+T circuits.
//!
//! Pauli-offset representation: every branch of the T = αI + βZ expansion is
//! written as `branch_k = w_k · P_k · |ψ_0⟩`, where `|ψ_0⟩` is the result of
//! running every Clifford in the circuit on `|0…0⟩` with no Z insertions, and
//! `P_k` is a signed Pauli string accumulating the Zs that earlier T-positions
//! chose, each conjugated through the Cliffords that followed it
//! (Heisenberg picture: `U Z_q U†` is a signed Pauli for any Clifford `U`).
//!
//! A single shared [`StabilizerBackend`] evolves `|ψ_0⟩`; each branch is a
//! `(weight, SignedPauli)` pair. Accumulation reconstructs the statevector once
//! and routes amplitudes through each branch's Pauli, sidestepping the global
//! phase ambiguity inherent in per-branch tableau export.
//!
//! Two modes:
//! - **Exact probabilities** (n ≤ 25): read off the Clifford register, which sums
//!   the branches that land on one basis state of the qubits the T gates reach.
//!   A register wider than 20 qubits falls back to reconstructing `|ψ_0⟩` and
//!   summing weighted Pauli-shifted amplitudes.
//!   The approximate route cuts the same register back to a coefficient budget
//!   after each T gate and reports the exact norm each cut drops.
//! - **Measurement sampling** (any n): terminal measurements go through a
//!   Clifford tableau over a dense register of the qubits the T gates reach;
//!   otherwise keep coherent weighted MPS branches,
//!   project requested measurement outcomes, and contract pairwise branch
//!   overlaps without materializing a dense statevector.

use num_complex::Complex64;
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use std::borrow::Cow;
use std::f64::consts::FRAC_PI_4;

use crate::backend::Backend;
use crate::backend::camps::prefix::{PauliKind, SignedCliffordPrefix, apply_t_via_camps};
use crate::backend::mps::{MpsBackend, MpsPauliAxis};
use crate::backend::stabilizer::StabilizerBackend;
use crate::circuit::clifford_t::lower_to_clifford_t;
use crate::circuit::{Circuit, GuardedRegion, Instruction, SmallVec, any_gate};
use crate::engines::pauli_folding::lower_mcu_to_pauli_forms;
use crate::error::{PrismError, Result};
use crate::gates::Gate;
use crate::rng::{Xoshiro256PlusPlus, binomial_sample, splitmix64};

use crate::engines::shots::ShotsResult;
use crate::metadata::{ResolvedBackend, RunMetadata};

use super::clifford_register::{
    MAX_REGISTER_QUBITS, Pruning, RegisterExpectations, SplitPlan, SplitSampler, TerminalSampler,
    register_price,
};

const PHASE_LUT: [Complex64; 4] = [
    Complex64::new(1.0, 0.0),
    Complex64::new(0.0, 1.0),
    Complex64::new(-1.0, 0.0),
    Complex64::new(0.0, -1.0),
];

#[derive(Clone, Copy, Debug)]
struct BasisAction {
    x_mask: usize,
    z_mask: usize,
    base_phase4: u8,
}

impl BasisAction {
    #[inline(always)]
    fn act_on_basis(self, input: usize) -> (Complex64, usize) {
        let z_parity = (((input & self.z_mask).count_ones() & 1) as u8) << 1;
        let phase4 = (self.base_phase4 ^ z_parity) & 3;
        (PHASE_LUT[phase4 as usize], input ^ self.x_mask)
    }
}

/// Letter-level signed Pauli string. Each qubit's `(x, z)` bit pair encodes
/// the Pauli letter directly: (0,0)=I, (1,0)=X, (0,1)=Z, (1,1)=Y. `phase4` is
/// the extra `i^{phase4}` global factor multiplying the product, so `Y_q` is
/// stored as `x=1,z=1,phase4=0` (the `i` in `Y=iXZ` is baked into the letter
/// convention, not the global phase).
///
/// This shares its letter and `phase4` convention with
/// [`crate::backend::camps::prefix`]'s `SignedPauli`, but the two are kept
/// separate on purpose: this type tracks a single observable string with
/// dense `Vec<bool>` storage and forward `G·P·G†` conjugation, while the
/// CAMPS variant maintains a full inverse Clifford tableau with packed
/// `Vec<u64>` rows and `rowmul`. Any change to the (x,z)->letter or
/// `phase4` convention must be mirrored in both.
#[derive(Clone, Debug)]
struct SignedPauli {
    x: Vec<bool>,
    z: Vec<bool>,
    phase4: u8,
}

impl SignedPauli {
    fn identity(n: usize) -> Self {
        Self {
            x: vec![false; n],
            z: vec![false; n],
            phase4: 0,
        }
    }

    /// `P ← Z_q · P`. Letter table for (Z) · (letter): Z·I=Z, Z·X=iY,
    /// Z·Y=-iX, Z·Z=I.
    fn mul_z_on_left(&mut self, q: usize) {
        let xb = self.x[q];
        let zb = self.z[q];
        match (xb, zb) {
            (false, false) => {
                self.z[q] = true;
            }
            (true, false) => {
                self.z[q] = true;
                self.phase4 = (self.phase4 + 1) & 3;
            }
            (true, true) => {
                self.z[q] = false;
                self.phase4 = (self.phase4 + 3) & 3;
            }
            (false, true) => {
                self.z[q] = false;
            }
        }
    }

    /// `P ← G · P · G†` for supported Clifford gates.
    fn conjugate_by(&mut self, gate: &Gate, targets: &[usize]) -> Result<()> {
        match gate {
            Gate::Id => Ok(()),
            Gate::H => {
                let q = targets[0];
                let (xb, zb) = (self.x[q], self.z[q]);
                self.x[q] = zb;
                self.z[q] = xb;
                if xb && zb {
                    self.phase4 = (self.phase4 + 2) & 3;
                }
                Ok(())
            }
            Gate::S => {
                let q = targets[0];
                let (xb, zb) = (self.x[q], self.z[q]);
                match (xb, zb) {
                    (true, false) => {
                        self.z[q] = true;
                    }
                    (true, true) => {
                        self.z[q] = false;
                        self.phase4 = (self.phase4 + 2) & 3;
                    }
                    _ => {}
                }
                Ok(())
            }
            Gate::Sdg => {
                let q = targets[0];
                let (xb, zb) = (self.x[q], self.z[q]);
                match (xb, zb) {
                    (true, false) => {
                        self.z[q] = true;
                        self.phase4 = (self.phase4 + 2) & 3;
                    }
                    (true, true) => {
                        self.z[q] = false;
                    }
                    _ => {}
                }
                Ok(())
            }
            Gate::SX => {
                let q = targets[0];
                let (xb, zb) = (self.x[q], self.z[q]);
                match (xb, zb) {
                    (true, true) => {
                        self.x[q] = false;
                    }
                    (false, true) => {
                        self.x[q] = true;
                        self.phase4 = (self.phase4 + 2) & 3;
                    }
                    _ => {}
                }
                Ok(())
            }
            Gate::SXdg => {
                let q = targets[0];
                let (xb, zb) = (self.x[q], self.z[q]);
                match (xb, zb) {
                    (true, true) => {
                        self.x[q] = false;
                        self.phase4 = (self.phase4 + 2) & 3;
                    }
                    (false, true) => {
                        self.x[q] = true;
                    }
                    _ => {}
                }
                Ok(())
            }
            Gate::X => {
                let q = targets[0];
                if self.z[q] {
                    self.phase4 = (self.phase4 + 2) & 3;
                }
                Ok(())
            }
            Gate::Y => {
                let q = targets[0];
                let (xb, zb) = (self.x[q], self.z[q]);
                if xb != zb {
                    self.phase4 = (self.phase4 + 2) & 3;
                }
                Ok(())
            }
            Gate::Z => {
                let q = targets[0];
                if self.x[q] {
                    self.phase4 = (self.phase4 + 2) & 3;
                }
                Ok(())
            }
            Gate::Cx => {
                let c = targets[0];
                let t = targets[1];
                let (xc, zc, xt, zt) = (self.x[c], self.z[c], self.x[t], self.z[t]);
                self.x[t] = xt ^ xc;
                self.z[c] = zc ^ zt;
                if xc && zt && (xt == zc) {
                    self.phase4 = (self.phase4 + 2) & 3;
                }
                Ok(())
            }
            Gate::Cz => {
                let a = targets[0];
                let b = targets[1];
                let (xa, za, xb_, zb_) = (self.x[a], self.z[a], self.x[b], self.z[b]);
                self.z[a] = za ^ xb_;
                self.z[b] = zb_ ^ xa;
                if xa && xb_ && (za != zb_) {
                    self.phase4 = (self.phase4 + 2) & 3;
                }
                Ok(())
            }
            Gate::Swap => {
                let a = targets[0];
                let b = targets[1];
                self.x.swap(a, b);
                self.z.swap(a, b);
                Ok(())
            }
            _ => Err(PrismError::BackendUnsupported {
                backend: "stabilizer_rank".into(),
                operation: format!("Pauli conjugation by non-Clifford gate `{}`", gate.name()),
            }),
        }
    }

    fn basis_action(&self) -> BasisAction {
        debug_assert!(self.x.len() <= usize::BITS as usize);
        let mut x_mask = 0usize;
        let mut z_mask = 0usize;
        for q in 0..self.x.len() {
            if self.x[q] {
                x_mask |= 1usize << q;
            }
            if self.z[q] {
                z_mask |= 1usize << q;
            }
        }
        let y_count = (x_mask & z_mask).count_ones();
        let base_phase4 = ((self.phase4 as u32 + y_count) & 3) as u8;
        BasisAction {
            x_mask,
            z_mask,
            base_phase4,
        }
    }

    /// `P|input⟩ = phase · |x_out⟩`. Returns `(phase, x_out)`.
    #[cfg(test)]
    fn act_on_basis(&self, input: usize) -> (Complex64, usize) {
        if self.x.len() <= usize::BITS as usize {
            return self.basis_action().act_on_basis(input);
        }
        let mut x_out = input;
        let mut phase4 = self.phase4 as u32;
        let active_bits = self.x.len().min(usize::BITS as usize);
        for q in 0..active_bits {
            let xq = self.x[q];
            let zq = self.z[q];
            let bit = (input >> q) & 1 == 1;
            match (xq, zq) {
                (false, false) => {}
                (true, false) => {
                    x_out ^= 1 << q;
                }
                (false, true) => {
                    if bit {
                        phase4 += 2;
                    }
                }
                (true, true) => {
                    // Y|0⟩ = i|1⟩, Y|1⟩ = -i|0⟩.
                    x_out ^= 1 << q;
                    phase4 += if bit { 3 } else { 1 };
                }
            }
        }
        let phase = match (phase4 & 3) as u8 {
            0 => Complex64::new(1.0, 0.0),
            1 => Complex64::new(0.0, 1.0),
            2 => Complex64::new(-1.0, 0.0),
            3 => Complex64::new(0.0, -1.0),
            _ => unreachable!(),
        };
        (phase, x_out)
    }
}

const MAX_STATEVECTOR_QUBITS: usize = 25;
const MAX_TERMS: usize = 1 << 20; // 1M terms safety limit

/// Reject the instruction kinds the probability path cannot take, then lower
/// the gates to Clifford plus `T`/`Tdg`.
pub(crate) fn validate_probability_circuit(circuit: &Circuit) -> Result<()> {
    lower_probability_circuit(circuit)?;
    require_dense_width(circuit.num_qubits)
}

pub(crate) fn validate_shots_circuit(circuit: &Circuit) -> Result<()> {
    lower_clifford_t_circuit(circuit).map(|_| ())
}

fn lower_probability_circuit(circuit: &Circuit) -> Result<Cow<'_, Circuit>> {
    for inst in &circuit.instructions {
        match inst {
            Instruction::Gate { .. } | Instruction::Barrier { .. } => {}
            Instruction::Save { label, .. } => {
                return Err(PrismError::IncompatibleBackend {
                    backend: "stabilizer_rank".into(),
                    reason: format!(
                        "save point `{label}` has no single state to read: the route                          carries a weighted sum of stabilizer branches"
                    ),
                });
            }
            Instruction::Measure { .. } | Instruction::Reset { .. } => {
                return Err(PrismError::IncompatibleBackend {
                    backend: "stabilizer_rank".into(),
                    reason:
                        "stabilizer-rank probabilities require a unitary circuit without measurements or resets"
                            .to_string(),
                });
            }
            Instruction::Conditional { .. } | Instruction::Region(_) => {
                return Err(PrismError::IncompatibleBackend {
                    backend: "stabilizer_rank".into(),
                    reason:
                        "stabilizer-rank probabilities require a unitary circuit without conditionals"
                            .to_string(),
                });
            }
        }
    }
    lower_clifford_t_circuit(circuit)
}

fn is_clifford_t_literal(gate: &Gate) -> bool {
    gate.is_clifford() || matches!(gate, Gate::T | Gate::Tdg)
}

/// Lower every gate, guarded gates and region bodies included, to Clifford
/// plus `T`/`Tdg`; borrows through when the circuit already is one. `Rz`, `P`,
/// and `Rzz` must sit on the pi/4 grid, `Fused` and `Cu` take the forms
/// `lower_to_clifford_t` documents, and anything else is rejected by name.
pub(crate) fn lower_clifford_t_circuit(circuit: &Circuit) -> Result<Cow<'_, Circuit>> {
    if !any_gate(&circuit.instructions, &mut |gate| {
        !is_clifford_t_literal(gate)
    }) {
        return Ok(Cow::Borrowed(circuit));
    }
    let mut out = Vec::with_capacity(circuit.instructions.len() * 2);
    lower_instructions(&circuit.instructions, &mut out)?;
    Ok(Cow::Owned(circuit.with_instructions(out)))
}

fn lower_gate_to_clifford_t(
    gate: &Gate,
    targets: &[usize],
    emit: &mut impl FnMut(Gate, &[usize]),
) -> std::result::Result<(), String> {
    if let Gate::Mcu(data) = gate {
        let mut pauli_gates = Vec::new();
        lower_mcu_to_pauli_forms(data, targets, &mut |g, tgts| {
            pauli_gates.push((g, SmallVec::<[usize; 4]>::from_slice(tgts)));
        })?;
        for (g, tgts) in &pauli_gates {
            if is_clifford_t_literal(g) {
                emit(g.clone(), tgts);
            } else {
                lower_to_clifford_t(g, tgts, emit)?;
            }
        }
        return Ok(());
    }
    lower_to_clifford_t(gate, targets, emit).map(|_| ())
}

fn lower_instructions(instructions: &[Instruction], out: &mut Vec<Instruction>) -> Result<()> {
    let reject = |operation: String| PrismError::BackendUnsupported {
        backend: "stabilizer_rank".into(),
        operation,
    };
    for inst in instructions {
        match inst {
            Instruction::Gate { gate, targets } if !is_clifford_t_literal(gate) => {
                lower_gate_to_clifford_t(gate, targets, &mut |gate, tgts| {
                    out.push(Instruction::Gate {
                        gate,
                        targets: SmallVec::from_slice(tgts),
                    });
                })
                .map_err(reject)?;
            }
            Instruction::Conditional {
                condition,
                gate,
                targets,
            } if !is_clifford_t_literal(gate) => {
                lower_gate_to_clifford_t(gate, targets, &mut |gate, tgts| {
                    out.push(Instruction::Conditional {
                        condition: condition.clone(),
                        gate,
                        targets: SmallVec::from_slice(tgts),
                    });
                })
                .map_err(reject)?;
            }
            Instruction::Region(region) => {
                let mut body = Vec::with_capacity(region.body().len());
                lower_instructions(region.body(), &mut body)?;
                out.push(Instruction::Region(Box::new(GuardedRegion::new(
                    region.condition().clone(),
                    body,
                ))));
            }
            other => out.push(other.clone()),
        }
    }
    Ok(())
}

fn t_coefficients() -> (Complex64, Complex64) {
    let exp_i_pi_4 = Complex64::new(FRAC_PI_4.cos(), FRAC_PI_4.sin());
    let alpha = (Complex64::new(1.0, 0.0) + exp_i_pi_4) / 2.0;
    let beta = (Complex64::new(1.0, 0.0) - exp_i_pi_4) / 2.0;
    (alpha, beta)
}

fn tdg_coefficients() -> (Complex64, Complex64) {
    let (alpha, beta) = t_coefficients();
    (alpha.conj(), beta.conj())
}

/// A weighted Pauli-offset branch: `weight · offset · |ψ_0⟩`.
struct WeightedBranch {
    weight: Complex64,
    offset: SignedPauli,
}

/// Result of stabilizer rank probability computation.
#[derive(Debug, Clone)]
pub struct StabRankResult {
    pub probabilities: Vec<f64>,
    /// Terms held at the end: `2^k` merged coefficients for a Clifford register of
    /// width `k` on the exact route, the branch count on the branch fallback, and the
    /// nonzero register coefficients, at most the budget, on the pruned route.
    pub num_terms: usize,
    pub t_count: usize,
    /// Nonzero register coefficients pruning zeroed, summed over the cuts (0 for exact).
    pub pruned_count: usize,
    /// Sum over the cuts of the exact 2-norm each one dropped, 0 for an exact run. It
    /// bounds the distance from the exact state to the kept one; see
    /// [`run_stabilizer_rank_approx`].
    pub discarded_weight: f64,
    /// Squared norm of the kept state before renormalization, 1.0 for an exact run.
    /// Equals `1 - sum of squared cut norms`.
    pub kept_norm_sqr: f64,
}

impl StabRankResult {
    /// Certified lower bound on the fidelity with the exact state.
    ///
    /// `((1 + N^2 - D^2) / (2 N))^2` with `N^2` = [`Self::kept_norm_sqr`] and `D` =
    /// [`Self::discarded_weight`], 0 when `1 + N^2 <= D^2`, and never below `1 - D^2`.
    /// Returns 1.0 for a run that pruned nothing. Twice `sqrt(1 - bound)` bounds the
    /// summed absolute difference from the exact distribution.
    pub fn fidelity_bound(&self) -> f64 {
        let (n2, d) = (self.kept_norm_sqr, self.discarded_weight);
        let numerator = 1.0 + n2 - d * d;
        if numerator <= 0.0 || n2 <= 0.0 {
            return 0.0;
        }
        (numerator * numerator / (4.0 * n2)).min(1.0)
    }
}

#[cfg(feature = "parallel")]
const MIN_TERMS_FOR_PAR: usize = 16;

/// Run stabilizer rank simulation for exact probabilities.
///
/// Probabilities come from the Clifford register: the branches of the
/// `T = α·I + β·Z` expansion that land on one basis state of the `k` qubits the
/// T gates reach are summed into one coefficient, so the cost follows `2^k`
/// with `k <= min(n, t)` and no T-count limit applies. A register wider than
/// 24 qubits falls back to one branch per T choice, at most `2^20` of them.
/// `n <= 25`.
pub fn run_stabilizer_rank(circuit: &Circuit, seed: u64) -> Result<StabRankResult> {
    crate::limits::ResolvedLimits::process_default().validate()?;
    exact_probabilities(circuit, seed, MAX_PROBABILITY_REGISTER_QUBITS)
}

/// Widest register an exact probability run builds. Wider than [`MAX_REGISTER_QUBITS`],
/// which also bounds the route shortcut and the pruned route, because the call already
/// returns all `2^n` probabilities.
#[cfg(not(prism_lowered_thresholds))]
pub(crate) const MAX_PROBABILITY_REGISTER_QUBITS: usize = 24;
#[cfg(prism_lowered_thresholds)]
pub(crate) const MAX_PROBABILITY_REGISTER_QUBITS: usize = 2;

fn exact_probabilities(
    circuit: &Circuit,
    seed: u64,
    max_register_width: usize,
) -> Result<StabRankResult> {
    let n = circuit.num_qubits;
    let circuit = lower_probability_circuit(circuit)?;
    require_dense_width(n)?;
    if let Some(sampler) = TerminalSampler::compile_every_qubit(&circuit, max_register_width)? {
        return Ok(StabRankResult {
            probabilities: sampler.distribution(),
            num_terms: 1 << sampler.register_width(),
            t_count: circuit.t_count(),
            pruned_count: 0,
            discarded_weight: 0.0,
            kept_norm_sqr: 1.0,
        });
    }
    let (mut backend, mut branches) = stabilizer_rank_setup(&circuit, seed)?;

    let mut t_count = 0usize;

    for inst in &circuit.instructions {
        match inst {
            Instruction::Gate { gate, targets } => match gate {
                Gate::T => {
                    t_count += 1;
                    expand_t(&mut branches, targets[0], false)?;
                }
                Gate::Tdg => {
                    t_count += 1;
                    expand_t(&mut branches, targets[0], true)?;
                }
                _ => {
                    backend.apply(inst)?;
                    conjugate_all(&mut branches, gate, targets)?;
                }
            },
            _ => {
                backend.apply(inst)?;
            }
        }
    }

    accumulate_probabilities(&backend, &branches, n).map(|probabilities| StabRankResult {
        probabilities,
        num_terms: branches.len(),
        t_count,
        pruned_count: 0,
        discarded_weight: 0.0,
        kept_norm_sqr: 1.0,
    })
}

fn require_dense_width(n: usize) -> Result<()> {
    if n > MAX_STATEVECTOR_QUBITS {
        return Err(PrismError::BackendUnsupported {
            backend: "stabilizer_rank".into(),
            operation: format!(
                "exact probabilities for {} qubits (max {})",
                n, MAX_STATEVECTOR_QUBITS
            ),
        });
    }
    Ok(())
}

/// Initial state for the branch runners, on a circuit `lower_probability_circuit`
/// and `require_dense_width` have already taken.
fn stabilizer_rank_setup(
    circuit: &Circuit,
    seed: u64,
) -> Result<(StabilizerBackend, Vec<WeightedBranch>)> {
    let n = circuit.num_qubits;
    let mut backend = StabilizerBackend::new(seed);
    backend.init(n, circuit.num_classical_bits)?;

    let branches = vec![WeightedBranch {
        weight: Complex64::new(1.0, 0.0),
        offset: SignedPauli::identity(n),
    }];
    Ok((backend, branches))
}

fn conjugate_all(branches: &mut [WeightedBranch], gate: &Gate, targets: &[usize]) -> Result<()> {
    #[cfg(feature = "parallel")]
    if branches.len() >= MIN_TERMS_FOR_PAR {
        use rayon::prelude::*;
        branches
            .par_iter_mut()
            .with_min_len(crate::backend::MIN_PAR_ITERS)
            .try_for_each(|b| b.offset.conjugate_by(gate, targets))?;
        return Ok(());
    }
    for b in branches.iter_mut() {
        b.offset.conjugate_by(gate, targets)?;
    }
    Ok(())
}

/// Reconstruct `|ψ_0⟩` once, then route each branch's contribution through
/// its Pauli offset. The global phase of `|ψ_0⟩` is a common factor across
/// every branch and cancels in `|·|²`.
fn accumulate_probabilities(
    backend: &StabilizerBackend,
    branches: &[WeightedBranch],
    n: usize,
) -> Result<Vec<f64>> {
    let dim = 1usize << n;
    let zero = Complex64::new(0.0, 0.0);
    let psi0 = backend.export_statevector()?;

    #[cfg(feature = "parallel")]
    if branches.len() >= MIN_TERMS_FOR_PAR {
        use rayon::prelude::*;
        let chunk_size = branches
            .len()
            .div_ceil(rayon::current_num_threads().max(1))
            .max(1);
        let total_amps = branches
            .par_chunks(chunk_size)
            .map(|chunk| {
                let mut partial = vec![zero; dim];
                for b in chunk {
                    let action = b.offset.basis_action();
                    for (y, amp) in psi0.iter().enumerate() {
                        let (phase, x_out) = action.act_on_basis(y);
                        partial[x_out] += b.weight * phase * amp;
                    }
                }
                partial
            })
            .reduce_with(|mut a, b| {
                for (ai, bi) in a.iter_mut().zip(b.iter()) {
                    *ai += bi;
                }
                a
            })
            .unwrap_or_else(|| vec![zero; dim]);
        return Ok(total_amps.iter().map(|a| a.norm_sqr()).collect());
    }

    let mut total_amps = vec![zero; dim];
    for b in branches {
        let action = b.offset.basis_action();
        for (y, amp) in psi0.iter().enumerate() {
            let (phase, x_out) = action.act_on_basis(y);
            total_amps[x_out] += b.weight * phase * amp;
        }
    }
    Ok(total_amps.iter().map(|a| a.norm_sqr()).collect())
}

/// Split each branch by T = α·I + β·Z on `qubit`. The β branch left-multiplies
/// the offset by `Z_qubit` (since the T expansion inserts Z to the left of the
/// existing accumulated Pauli, in the order the gates have been processed).
fn expand_t(branches: &mut Vec<WeightedBranch>, qubit: usize, is_dagger: bool) -> Result<()> {
    let new_count =
        branches
            .len()
            .checked_mul(2)
            .ok_or_else(|| PrismError::BackendUnsupported {
                backend: "stabilizer_rank".into(),
                operation: "term count overflow".into(),
            })?;
    if new_count > MAX_TERMS {
        return Err(PrismError::BackendUnsupported {
            backend: "stabilizer_rank".into(),
            operation: format!("too many terms ({} > {})", new_count, MAX_TERMS),
        });
    }

    expand_t_unbounded(branches, qubit, is_dagger);
    Ok(())
}

/// Approximate stabilizer rank simulation with bounded term count.
///
/// Runs the Clifford register of [`run_stabilizer_rank`] and, after each T gate, zeroes
/// all but the `max_terms` largest register coefficients (at least 2), ties kept in
/// index order. Cut `j` drops a vector of exact norm `d_j`, orthogonal to what it keeps;
/// `discarded_weight` reports `D = sum d_j` and `kept_norm_sqr` the kept norm `N^2 = 1 -
/// sum d_j^2`. The rotations are unitary, so the exact state lies within `D` of the kept
/// one, and [`StabRankResult::fidelity_bound`] turns `(N, D)` into a fidelity floor `F`.
/// The returned probabilities are renormalized; their summed absolute difference from
/// the exact distribution is at most `2 sqrt(1 - F) <= 2 min(1, D)`. One cut gives `F =
/// N^2` exactly. A run that prunes nothing is exact.
///
/// `n <= 25`, and a register wider than 20 qubits returns `BackendUnsupported`. The
/// route is deterministic and ignores `seed`.
pub fn run_stabilizer_rank_approx(
    circuit: &Circuit,
    max_terms: usize,
    seed: u64,
) -> Result<StabRankResult> {
    crate::limits::ResolvedLimits::process_default().validate()?;
    let _ = seed;
    let n = circuit.num_qubits;
    let circuit = lower_probability_circuit(circuit)?;
    require_dense_width(n)?;
    let too_wide = || PrismError::BackendUnsupported {
        backend: "stabilizer_rank".into(),
        operation: format!(
            "pruned probabilities with a Clifford register wider than {MAX_REGISTER_QUBITS} qubits"
        ),
    };
    let t_count = circuit.t_count();
    if n.min(t_count) > MAX_REGISTER_QUBITS
        && register_price(&circuit, MAX_REGISTER_QUBITS)?.is_none()
    {
        return Err(too_wide());
    }
    let mut prune = Pruning::new(max_terms.max(2));
    let sampler =
        TerminalSampler::compile_every_qubit_pruned(&circuit, MAX_REGISTER_QUBITS, &mut prune)?
            .ok_or_else(too_wide)?;
    let mut probabilities = sampler.distribution();
    for p in &mut probabilities {
        *p /= prune.kept_norm_sqr;
    }
    Ok(StabRankResult {
        probabilities,
        num_terms: prune.held,
        t_count,
        pruned_count: prune.pruned,
        discarded_weight: prune.discarded,
        kept_norm_sqr: prune.kept_norm_sqr,
    })
}

fn expand_t_unbounded(branches: &mut Vec<WeightedBranch>, qubit: usize, is_dagger: bool) {
    let (alpha, beta) = if is_dagger {
        tdg_coefficients()
    } else {
        t_coefficients()
    };

    let orig_len = branches.len();
    let mut new_branches = Vec::with_capacity(orig_len);

    for b in branches.iter_mut() {
        let mut z_offset = b.offset.clone();
        z_offset.mul_z_on_left(qubit);
        new_branches.push(WeightedBranch {
            weight: b.weight * beta,
            offset: z_offset,
        });
        b.weight *= alpha;
    }

    branches.extend(new_branches);
}

/// Stabilizer inner product |⟨φ₁|φ₂⟩|² via combined stabilizer group method.
///
/// Merges the two generator sets into 2n rows, eliminates over GF(2) to find
/// the rank r of the merged strings, and reads |⟨φ₁|φ₂⟩|² = 2^{n-r}. A row
/// that eliminates to the identity string names a Pauli both groups hold; if
/// either group holds it with the opposite sign the states are orthogonal.
///
/// Each row keeps its two group factors apart rather than as one merged Pauli.
/// Rows of different groups can anticommute, so a merged product would depend
/// on the order the elimination happened to multiply them in, and a leftover
/// row would carry reordering signs that say nothing about the two groups. A
/// factor stays inside its own group, whose elements all commute, so it stays
/// a signed Pauli and the two signs compare directly.
pub fn stabilizer_overlap_sq(s1: &StabilizerBackend, s2: &StabilizerBackend, n: usize) -> f64 {
    let (xz1, phase1) = s1.raw_tableau();
    let (xz2, phase2) = s2.raw_tableau();
    stabilizer_overlap_sq_rows(xz1, phase1, xz2, phase2, n)
}

pub(crate) use crate::backend::stabilizer::overlap::stabilizer_overlap_sq_rows;

/// Phase-sensitive stabilizer inner product for small validation fixtures,
/// through a dense export capped at the probability-extraction width.
/// Large-qubit shot sampling uses MPS branch contraction instead.
pub fn stabilizer_inner_product(
    s1: &StabilizerBackend,
    s2: &StabilizerBackend,
    n: usize,
) -> Result<Complex64> {
    if n > MAX_STATEVECTOR_QUBITS {
        return Err(PrismError::BackendUnsupported {
            backend: "stabilizer_rank".into(),
            operation: format!(
                "dense stabilizer inner product validation for {} qubits (max {})",
                n, MAX_STATEVECTOR_QUBITS
            ),
        });
    }
    let v1 = s1.export_statevector()?;
    let v2 = s2.export_statevector()?;
    Ok(v1.iter().zip(v2.iter()).map(|(a, b)| a.conj() * b).sum())
}

fn validate_stabilizer_rank_shot_circuit(circuit: &Circuit) -> Result<()> {
    validate_shot_instructions(&circuit.instructions)
}

fn validate_shot_instructions(instructions: &[Instruction]) -> Result<()> {
    for inst in instructions {
        let gate = match inst {
            Instruction::Gate { gate, .. } | Instruction::Conditional { gate, .. } => gate,
            Instruction::Region(region) => {
                validate_shot_instructions(region.body())?;
                continue;
            }
            Instruction::Measure { .. }
            | Instruction::Reset { .. }
            | Instruction::Barrier { .. }
            | Instruction::Save { .. } => {
                continue;
            }
        };
        if !(gate.is_clifford() || matches!(gate, Gate::T | Gate::Tdg)) {
            return Err(PrismError::BackendUnsupported {
                backend: "stabilizer_rank".into(),
                operation: format!("non-Clifford+T gate `{}`", gate.name()),
            });
        }
    }
    Ok(())
}

/// Stream of the run seed used to shuffle expanded binomial outcome leaves.
const ONLINE_SHUFFLE_STREAM: u64 = u64::MAX - 1;

/// Maximum binomial split depth handed to `rayon::join` in [`sample_mps_branches_online`].
#[cfg(feature = "parallel")]
const MAX_ONLINE_PARALLEL_SPLIT_DEPTH: usize = 10;

/// Zero-state tolerance passed to CAMPS OFD disentangling during online branching.
const ONLINE_CAMPS_ZERO_TOL: f64 = 1e-12;

/// Position in the instruction stream, including any entered guarded region bodies.
#[derive(Clone)]
struct BranchCursor<'a> {
    frames: SmallVec<[(&'a [Instruction], usize); 2]>,
}

impl<'a> BranchCursor<'a> {
    fn new(body: &'a [Instruction]) -> Self {
        let mut frames = SmallVec::new();
        frames.push((body, 0));
        Self { frames }
    }

    fn enter(&mut self, body: &'a [Instruction]) {
        self.frames.push((body, 0));
    }

    fn next(&mut self) -> Option<&'a Instruction> {
        while let Some((body, idx)) = self.frames.last_mut() {
            let body: &'a [Instruction] = body;
            if let Some(inst) = body.get(*idx) {
                *idx += 1;
                return Some(inst);
            }
            self.frames.pop();
        }
        None
    }
}

/// Outcome of concentrating `C† Z_q C` onto the MPS core of a CAMPS state.
enum ConcentratedZ {
    /// `C† Z_q C = ±I`; the measurement outcome is deterministic (`true` for `-I`).
    Fixed(bool),
    /// `C† Z_q C = ±Z_anchor`; `invert_sign` is `true` for `-Z_anchor`.
    Site { anchor: usize, invert_sign: bool },
}

/// Exact CAMPS state (`|psi> = prefix |mps>`) shared by `shots` shots on one outcome branch.
#[derive(Clone)]
struct OnlineBranch<'a> {
    prefix: SignedCliffordPrefix,
    mps: MpsBackend,
    classical_bits: Vec<bool>,
    cursor: BranchCursor<'a>,
    shots: usize,
    branch_seed: u64,
}

fn apply_camps_online_gate(
    prefix: &mut SignedCliffordPrefix,
    mps: &mut MpsBackend,
    gate: &Gate,
    targets: &[usize],
) -> Result<()> {
    match gate {
        Gate::T => apply_t_via_camps(prefix, mps, targets[0], false, ONLINE_CAMPS_ZERO_TOL),
        Gate::Tdg => apply_t_via_camps(prefix, mps, targets[0], true, ONLINE_CAMPS_ZERO_TOL),
        _ if gate.is_clifford() => prefix.apply_state_gate(gate, targets).map_err(|operation| {
            PrismError::BackendUnsupported {
                backend: "stabilizer_rank".into(),
                operation: operation.to_string(),
            }
        }),
        _ => Err(PrismError::BackendUnsupported {
            backend: "stabilizer_rank".into(),
            operation: format!("non-Clifford+T gate `{}`", gate.name()),
        }),
    }
}

/// Concentrate `C† Z_qubit C` onto a single MPS qubit using a site-ordered local-Clifford
/// and nearest-neighbor CNOT ladder, folding the inverse cascade right into `prefix`.
fn concentrate_z_on_mps(
    prefix: &mut SignedCliffordPrefix,
    mps: &mut MpsBackend,
    qubit: usize,
) -> Result<ConcentratedZ> {
    let n = prefix.num_qubits();
    let twisted = prefix.conjugate_z(qubit);
    let mut support: Vec<usize> = (0..n)
        .filter(|&q| !matches!(twisted.pauli_at(q), PauliKind::I))
        .collect();
    if support.is_empty() {
        let phase = twisted.phase4 & 3;
        if phase != 0 && phase != 2 {
            return Err(PrismError::InvalidParameter {
                message: format!("expected real ±1 twisted Z sign, got i^{phase}"),
            });
        }
        return Ok(ConcentratedZ::Fixed(phase == 2));
    }

    support.sort_unstable_by_key(|&q| mps.site_for_qubit(q));
    let anchor_pos = support.len() / 2;
    let anchor = support[anchor_pos];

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
    for i in 0..anchor_pos {
        cascade.push((
            Gate::Cx,
            SmallVec::from_slice(&[support[i], support[i + 1]]),
        ));
    }
    for i in (anchor_pos + 1..support.len()).rev() {
        cascade.push((
            Gate::Cx,
            SmallVec::from_slice(&[support[i], support[i - 1]]),
        ));
    }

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
                return Err(PrismError::InvalidParameter {
                    message: format!("unexpected cascade gate {other:?}"),
                });
            }
        };
        prefix.fold_right_state_gate(&inv, targets).map_err(|msg| {
            PrismError::InvalidParameter {
                message: msg.to_string(),
            }
        })?;
    }

    let reduced = prefix.conjugate_z(qubit);
    debug_assert_eq!(reduced.pauli_at(anchor), PauliKind::Z);
    let phase = reduced.phase4 & 3;
    if phase != 0 && phase != 2 {
        return Err(PrismError::InvalidParameter {
            message: format!("expected real ±1 reduced Z sign, got i^{phase}"),
        });
    }
    Ok(ConcentratedZ::Site {
        anchor,
        invert_sign: phase == 2,
    })
}

/// Apply the post-measurement classical write or qubit reset for `logical_outcome`.
fn finish_measurement_action(
    prefix: &mut SignedCliffordPrefix,
    classical_bits: &mut [bool],
    qubit: usize,
    classical_bit: Option<usize>,
    logical_outcome: bool,
) -> Result<()> {
    match classical_bit {
        Some(cb) => {
            classical_bits[cb] = logical_outcome;
            Ok(())
        }
        None => {
            if logical_outcome {
                prefix.apply_state_gate(&Gate::X, &[qubit]).map_err(|msg| {
                    PrismError::InvalidParameter {
                        message: msg.to_string(),
                    }
                })?;
            }
            Ok(())
        }
    }
}

/// Project `anchor` onto the MPS outcome corresponding to `logical_outcome`, returning the
/// site back to `|0>` by folding `X` into `prefix` when projected onto `|1>`. Returns
/// `false` if numerical drift left the requested outcome with zero probability.
#[allow(clippy::too_many_arguments)]
fn project_and_finish_outcome(
    prefix: &mut SignedCliffordPrefix,
    mps: &mut MpsBackend,
    classical_bits: &mut [bool],
    anchor: usize,
    invert_sign: bool,
    qubit: usize,
    classical_bit: Option<usize>,
    logical_outcome: bool,
) -> Result<bool> {
    let mps_outcome = logical_outcome ^ invert_sign;
    let prob = mps.project_z_outcome(anchor, mps_outcome)?;
    if prob <= crate::backend::NORM_CLAMP_MIN {
        return Ok(false);
    }
    if mps_outcome {
        mps.apply(&Instruction::Gate {
            gate: Gate::X,
            targets: SmallVec::from_slice(&[anchor]),
        })?;
        prefix
            .fold_right_state_gate(&Gate::X, &[anchor])
            .expect("X folds into the prefix");
    }
    finish_measurement_action(
        prefix,
        classical_bits,
        qubit,
        classical_bit,
        logical_outcome,
    )?;
    Ok(true)
}

#[cfg_attr(not(feature = "parallel"), allow(clippy::only_used_in_recursion))]
fn run_online_branch(
    mut branch: OnlineBranch<'_>,
    depth: usize,
) -> Result<Vec<(Vec<bool>, usize)>> {
    while let Some(inst) = branch.cursor.next() {
        match inst {
            Instruction::Gate { gate, targets } => {
                apply_camps_online_gate(&mut branch.prefix, &mut branch.mps, gate, targets)?;
            }
            Instruction::Barrier { .. } => {}
            Instruction::Save { label, .. } => {
                return Err(PrismError::IncompatibleBackend {
                    backend: "stabilizer_rank".into(),
                    reason: format!(
                        "save point `{label}` has no single state to read: the route carries a \
                         weighted sum of stabilizer branches"
                    ),
                });
            }
            Instruction::Conditional {
                condition,
                gate,
                targets,
            } => {
                if condition.evaluate(&branch.classical_bits) {
                    apply_camps_online_gate(&mut branch.prefix, &mut branch.mps, gate, targets)?;
                }
            }
            Instruction::Region(region) => {
                if region.condition().evaluate(&branch.classical_bits) {
                    branch.cursor.enter(region.body());
                }
            }
            Instruction::Measure { qubit, .. } | Instruction::Reset { qubit } => {
                let qubit = *qubit;
                let classical_bit = match inst {
                    Instruction::Measure { classical_bit, .. } => Some(*classical_bit),
                    Instruction::Reset { .. } => None,
                    _ => unreachable!(),
                };
                match concentrate_z_on_mps(&mut branch.prefix, &mut branch.mps, qubit)? {
                    ConcentratedZ::Fixed(outcome) => {
                        finish_measurement_action(
                            &mut branch.prefix,
                            &mut branch.classical_bits,
                            qubit,
                            classical_bit,
                            outcome,
                        )?;
                    }
                    ConcentratedZ::Site {
                        anchor,
                        invert_sign,
                    } => {
                        if branch.shots == 1 {
                            let mut rng = ChaCha8Rng::seed_from_u64(branch.branch_seed);
                            branch.branch_seed =
                                splitmix64(branch.branch_seed.wrapping_add(0x9E37_79B9_7F4A_7C15));
                            let (outcome, mps_was_one) = branch.mps.sample_and_collapse_to_zero(
                                anchor,
                                &mut rng,
                                invert_sign,
                            )?;
                            if mps_was_one {
                                branch
                                    .prefix
                                    .fold_right_state_gate(&Gate::X, &[anchor])
                                    .expect("X folds into the prefix");
                            }
                            finish_measurement_action(
                                &mut branch.prefix,
                                &mut branch.classical_bits,
                                qubit,
                                classical_bit,
                                outcome,
                            )?;
                            continue;
                        }

                        let p_anchor_one = if branch.mps.is_site_strictly_zero(anchor, 1e-24) {
                            0.0
                        } else {
                            let z_exp = branch
                                .mps
                                .pauli_expectation(&[(anchor, MpsPauliAxis::Z)])?
                                .re;
                            (0.5 * (1.0 - z_exp)).clamp(0.0, 1.0)
                        };
                        let prob_one = if invert_sign {
                            1.0 - p_anchor_one
                        } else {
                            p_anchor_one
                        };
                        let ones = if prob_one <= crate::backend::NORM_CLAMP_MIN {
                            0
                        } else if 1.0 - prob_one <= crate::backend::NORM_CLAMP_MIN {
                            branch.shots
                        } else {
                            let mut rng = ChaCha8Rng::seed_from_u64(branch.branch_seed);
                            let mut fast = Xoshiro256PlusPlus::from_chacha(&mut rng);
                            binomial_sample(&mut fast, branch.shots, prob_one)
                        };
                        let zeros = branch.shots - ones;

                        if zeros == 0 || ones == 0 {
                            let outcome = ones > 0;
                            if !project_and_finish_outcome(
                                &mut branch.prefix,
                                &mut branch.mps,
                                &mut branch.classical_bits,
                                anchor,
                                invert_sign,
                                qubit,
                                classical_bit,
                                outcome,
                            )? && !project_and_finish_outcome(
                                &mut branch.prefix,
                                &mut branch.mps,
                                &mut branch.classical_bits,
                                anchor,
                                invert_sign,
                                qubit,
                                classical_bit,
                                !outcome,
                            )? {
                                return Err(PrismError::InvalidParameter {
                                    message:
                                        "stabilizer-rank measurement has zero total probability"
                                            .to_string(),
                                });
                            }
                            branch.branch_seed =
                                splitmix64(branch.branch_seed.wrapping_add(0x9E37_79B9_7F4A_7C15));
                            continue;
                        }

                        let seed_0 = splitmix64(branch.branch_seed ^ 0x9E37_79B9_7F4A_7C15);
                        let seed_1 = splitmix64(branch.branch_seed ^ 0xBF58_476D_1CE4_E5B9);
                        let mut one_branch = branch.clone();
                        branch.shots = zeros;
                        branch.branch_seed = seed_0;
                        one_branch.shots = ones;
                        one_branch.branch_seed = seed_1;

                        let ok_zero = project_and_finish_outcome(
                            &mut branch.prefix,
                            &mut branch.mps,
                            &mut branch.classical_bits,
                            anchor,
                            invert_sign,
                            qubit,
                            classical_bit,
                            false,
                        )?;
                        let ok_one = project_and_finish_outcome(
                            &mut one_branch.prefix,
                            &mut one_branch.mps,
                            &mut one_branch.classical_bits,
                            anchor,
                            invert_sign,
                            qubit,
                            classical_bit,
                            true,
                        )?;

                        match (ok_zero, ok_one) {
                            (false, false) => {
                                return Err(PrismError::InvalidParameter {
                                    message:
                                        "stabilizer-rank measurement has zero total probability"
                                            .to_string(),
                                });
                            }
                            (true, false) => {
                                branch.shots = zeros + ones;
                                continue;
                            }
                            (false, true) => {
                                one_branch.shots = zeros + ones;
                                branch = one_branch;
                                continue;
                            }
                            (true, true) => {}
                        }

                        #[cfg(feature = "parallel")]
                        if depth < MAX_ONLINE_PARALLEL_SPLIT_DEPTH {
                            let (res_zero, res_one) = rayon::join(
                                || {
                                    crate::backend::with_serial_kernels(|| {
                                        run_online_branch(branch, depth + 1)
                                    })
                                },
                                || {
                                    crate::backend::with_serial_kernels(|| {
                                        run_online_branch(one_branch, depth + 1)
                                    })
                                },
                            );
                            let mut leaves = res_zero?;
                            leaves.extend(res_one?);
                            return Ok(leaves);
                        }

                        // Recurse into the smaller branch first so stack depth stays
                        // O(log2(shots)), while preserving 0-before-1 leaf order.
                        let (mut leaves_zero, leaves_one) = if branch.shots <= one_branch.shots {
                            let lz = run_online_branch(branch, depth + 1)?;
                            let lo = run_online_branch(one_branch, depth + 1)?;
                            (lz, lo)
                        } else {
                            let lo = run_online_branch(one_branch, depth + 1)?;
                            let lz = run_online_branch(branch, depth + 1)?;
                            (lz, lo)
                        };
                        leaves_zero.extend(leaves_one);
                        return Ok(leaves_zero);
                    }
                }
            }
        }
    }
    Ok(vec![(branch.classical_bits, branch.shots)])
}

/// Sample shots of a lowered Clifford+T circuit (terminal or mid-circuit measurements,
/// resets, conditionals, and guarded regions) by binomial outcome branching over a single
/// exact CAMPS state (`SignedCliffordPrefix` + untruncated `MpsBackend`), split in
/// parallel across Rayon workers with thread-count-independent deterministic seeds.
pub(crate) fn sample_mps_branches_online(
    circuit: &Circuit,
    num_shots: usize,
    seed: u64,
) -> Result<ShotsResult> {
    validate_stabilizer_rank_shot_circuit(circuit)?;
    if num_shots == 0 {
        return Ok(
            ShotsResult::from_shots(Vec::new(), circuit.num_classical_bits)
                .with_metadata(RunMetadata::exact(ResolvedBackend::StabilizerRank)),
        );
    }
    let mut mps = MpsBackend::new_exact(seed);
    mps.set_svd_epsilon(1e-12);
    mps.init(circuit.num_qubits, 0)?;
    let root = OnlineBranch {
        prefix: SignedCliffordPrefix::identity(circuit.num_qubits),
        mps,
        classical_bits: vec![false; circuit.num_classical_bits],
        cursor: BranchCursor::new(&circuit.instructions),
        shots: num_shots,
        branch_seed: splitmix64(seed ^ 0xA076_1D64_78BD_642F),
    };
    let leaves = run_online_branch(root, 0)?;

    let mut shots = Vec::with_capacity(num_shots);
    for (record, count) in leaves {
        for _ in 0..count {
            shots.push(record.clone());
        }
    }
    let mut shuffle_rng = ChaCha8Rng::seed_from_u64(seed);
    shuffle_rng.set_stream(ONLINE_SHUFFLE_STREAM);
    for i in (1..shots.len()).rev() {
        let j = shuffle_rng.random_range(0..=i);
        shots.swap(i, j);
    }

    Ok(ShotsResult::from_shots(shots, circuit.num_classical_bits)
        .with_metadata(RunMetadata::exact(ResolvedBackend::StabilizerRank)))
}

/// Core Clifford+T shot sampling for an already-lowered circuit that contains at
/// least one T gate. Callers handle the 0-T Clifford fast path before entering.
pub(crate) fn run_stabilizer_rank_shots_t_circuit(
    circuit: &Circuit,
    num_shots: usize,
    seed: u64,
    limits: &crate::limits::ResolvedLimits,
) -> Result<ShotsResult> {
    if circuit.has_terminal_measurements_only() && !circuit.has_resets() {
        if let Some(sampler) = SplitSampler::compile(circuit)? {
            return Ok(ShotsResult::from_shots(
                sampler.sample(num_shots, seed),
                circuit.num_classical_bits,
            )
            .with_metadata(RunMetadata::exact(ResolvedBackend::StabilizerRank)));
        }
        if let Some(sampler) = super::fastnorm::FastNormSampler::compile(circuit, limits)? {
            return Ok(ShotsResult::from_shots(
                sampler.sample(num_shots, seed),
                circuit.num_classical_bits,
            )
            .with_metadata(RunMetadata::approximate(ResolvedBackend::StabilizerRank)));
        }
        return Err(PrismError::BackendUnsupported {
            backend: "stabilizer_rank".into(),
            operation: format!(
                "terminal sampling with a Clifford register that does not split into parts of \
                 at most 26 qubits or cuts of at most 20 a side, and exceeds the Chained-Cat \
                 FastNorm fallback budget (max {} active T gates, {} terms)",
                super::fastnorm::MAX_FASTNORM_T,
                super::fastnorm::MAX_FASTNORM_TERMS,
            ),
        });
    }

    if let Some(sampler) = deferred_sampler(circuit)? {
        return Ok(ShotsResult::from_shots(
            sampler.sample(num_shots, seed),
            circuit.num_classical_bits,
        )
        .with_metadata(RunMetadata::exact(ResolvedBackend::StabilizerRank)));
    }
    reject_branch_overflow(circuit)?;
    sample_mps_branches_online(circuit, num_shots, seed)
}

/// The register sampler of the lowered `circuit` with its measurements deferred to the
/// end, `None` when the deferral or the split declines. The split is planned on the
/// tableau before any amplitude is built.
fn deferred_sampler(circuit: &Circuit) -> Result<Option<SplitSampler>> {
    let Ok(deferred) = super::compiled::defer_clifford_t_circuit(circuit) else {
        return Ok(None);
    };
    SplitSampler::compile(&deferred)
}

/// Whether `circuit` would decline the exact split register and fall back to the
/// Chained-Cat FastNorm sampler under `limits`.
pub(crate) fn would_use_fastnorm(
    circuit: &Circuit,
    limits: &crate::limits::ResolvedLimits,
) -> bool {
    let Ok(lowered) = lower_clifford_t_circuit(circuit) else {
        return false;
    };
    lowered.has_t_gates()
        && lowered.has_terminal_measurements_only()
        && !lowered.has_resets()
        && SplitPlan::new(&lowered).ok().flatten().is_none()
        && super::fastnorm::FastNormSampler::can_compile(&lowered, limits)
}

/// Refuse a circuit whose branches would pass [`MAX_TERMS`] before the first shot: every
/// T gate, guarded ones included, may double them.
fn reject_branch_overflow(circuit: &Circuit) -> Result<()> {
    let t = circuit.t_count();
    if 1usize
        .checked_shl(t as u32)
        .is_some_and(|terms| terms <= MAX_TERMS)
    {
        return Ok(());
    }
    Err(PrismError::BackendUnsupported {
        backend: "stabilizer_rank".into(),
        operation: format!(
            "mid-circuit sampling of {t} T gates: the measurements do not defer to a \
             Clifford register that splits, and the branches would pass {MAX_TERMS} terms"
        ),
    })
}

/// The lowered `circuit` with its measurements deferred to the end, `None` when it does
/// not lower to Clifford+T or a guard or measured qubit keeps a measurement in place.
pub(crate) fn deferred_register_circuit(circuit: &Circuit) -> Option<Circuit> {
    let lowered = lower_clifford_t_circuit(circuit).ok()?;
    super::compiled::defer_clifford_t_circuit(&lowered).ok()
}

/// Register amplitude updates [`crate::sim::stabilizer_rank::run_stabilizer_rank_shots`] spends on
/// the tables it draws terminal shots of `circuit` from, planned on the tableau alone. `None` when
/// the split declines or the circuit does not lower to Clifford+T.
pub(crate) fn terminal_split_work(circuit: &Circuit) -> Option<f64> {
    split_work(&*lower_clifford_t_circuit(circuit).ok()?)
}

/// [`SplitPlan::units_per_shot`] of the register
/// [`crate::sim::stabilizer_rank::run_stabilizer_rank_shots`] samples `circuit` from, its
/// measurements deferred to the end when they are not terminal. `None` when no register takes it.
pub(crate) fn register_units_per_shot(circuit: &Circuit) -> Option<u64> {
    let lowered = lower_clifford_t_circuit(circuit).ok()?;
    let plan = if lowered.has_terminal_measurements_only() && !lowered.has_resets() {
        SplitPlan::new(&lowered)
    } else {
        SplitPlan::new(&super::compiled::defer_clifford_t_circuit(&lowered).ok()?)
    };
    Some(plan.ok()??.units_per_shot())
}

/// [`terminal_split_work`] of a circuit already lowered to Clifford+T.
pub(crate) fn split_work(circuit: &Circuit) -> Option<f64> {
    Some(SplitPlan::new(circuit).ok()??.work())
}

/// The product-gauge register plan of `observables` on the unitary `circuit`; `None` when
/// the circuit holds non-unitary operations or unsupported gates, or when
/// [`RegisterExpectations::plan`] declines. Accepts arbitrary-angle Pauli rotations and
/// decomposable two-control `Mcu` gates (CCX, CCZ, CCY, CCPhase).
pub(crate) fn register_expectations(
    circuit: &Circuit,
    observables: &[Vec<super::unified_pauli::PauliTerm>],
) -> Option<RegisterExpectations> {
    if circuit
        .instructions
        .iter()
        .any(|inst| !matches!(inst, Instruction::Gate { .. } | Instruction::Barrier { .. }))
    {
        return None;
    }
    RegisterExpectations::plan(circuit, observables)
}

#[cfg(feature = "bench-internal")]
pub use super::clifford_register::{
    CliffordRegisterCensus, RegisterCut, RegisterPart, RegisterSplit,
};

/// Counts of the register [`crate::sim::stabilizer_rank::run_stabilizer_rank_shots`] builds for
/// the terminal measurements of `circuit`, with the width cap lifted so a circuit past it still
/// reports its width and rotation work.
#[cfg(feature = "bench-internal")]
pub fn clifford_register_census(circuit: &Circuit) -> Result<CliffordRegisterCensus> {
    super::clifford_register::census(&*lower_clifford_t_circuit(circuit)?)
}

#[cfg(test)]
#[path = "stabilizer_rank_tests.rs"]
mod tests;
