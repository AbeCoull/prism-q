//! Structural detectors and execution helpers for automatic routing onto specialized
//! exact engines: `RealStatevector`, `HypergraphC3`, `OrbitState`, and bounded
//! `zx_phase_teleport`.

use crate::backend::real_statevector::gate_is_structurally_real;
use crate::circuit::zx_teleport::{ZxTeleportOptions, zx_phase_teleport_bounded};
use crate::circuit::{Circuit, Instruction, SaveSpec};
use crate::engines::cubic_phase::HypergraphC3;
use crate::engines::orbit::{
    OrbitOptions, OrbitProbe, OrbitState, OrbitSymmetryKind, probe_orbit_plan,
};
use crate::engines::subspace::{SubspaceEngine, SubspacePlan, detect_subspace_plan};
use crate::error::Result;
use crate::gates::Gate;
use crate::limits::ResolvedLimits;
use crate::metadata::{ResolvedBackend, RouteRule, RunMetadata};
use crate::observable::PauliObservable;
use crate::pauli::{PauliAxis, PauliTerm};

use super::expectation::{analytic_expectations, analytic_observable, expectations_to_marginals};
use super::{ExpectationResult, MarginalsResult, ObservableExpectation};

/// Minimum width for `HypergraphC3` routing below the statevector cap; below this the
/// dense statevector finishes in microseconds.
#[cfg(not(prism_lowered_thresholds))]
const MIN_BELOW_CAP_HYPERGRAPH_QUBITS: usize = 14;
#[cfg(prism_lowered_thresholds)]
const MIN_BELOW_CAP_HYPERGRAPH_QUBITS: usize = 4;

/// Minimum width for `DickeEngine` (`TwinBlocks`) orbit routing below the statevector cap.
#[cfg(not(prism_lowered_thresholds))]
const MIN_BELOW_CAP_ORBIT_QUBITS: usize = 18;
#[cfg(prism_lowered_thresholds)]
const MIN_BELOW_CAP_ORBIT_QUBITS: usize = 4;

/// Reduced dimension ceiling for `TwinBlocks` routing below the statevector cap.
const BELOW_CAP_ORBIT_MAX_DIM: usize = 16_384;

/// Minimum compression factor `2^n / reduced_dim` for `TwinBlocks` routing below the cap.
#[cfg(not(prism_lowered_thresholds))]
const BELOW_CAP_ORBIT_MIN_COMPRESSION: usize = 64;
#[cfg(prism_lowered_thresholds)]
const BELOW_CAP_ORBIT_MIN_COMPRESSION: usize = 2;

/// Deterministic budget caps for automatic ZX phase teleportation (`max_millis = 0` so
/// planning and execution always produce identical circuits).
const ZX_AUTO_MAX_OPS: usize = 2_000;
const ZX_AUTO_MAX_EDGE_OPS: usize = 50_000;
const ZX_AUTO_MAX_VERTS: usize = 4_000;
const ZX_AUTO_MAX_INSTRUCTIONS: usize = 2_000;
const ZX_AUTO_ANGLE_TOL: f64 = 1e-12;

fn instructions_real_eligible(instructions: &[Instruction]) -> bool {
    for inst in instructions {
        match inst {
            Instruction::Gate { gate, .. } | Instruction::Conditional { gate, .. } => {
                if !gate_is_structurally_real(gate) {
                    return false;
                }
            }
            Instruction::Save {
                spec: SaveSpec::DensityMatrix,
                ..
            } => return false,
            Instruction::Region(region) => {
                if !instructions_real_eligible(region.body()) {
                    return false;
                }
            }
            Instruction::Measure { .. }
            | Instruction::Reset { .. }
            | Instruction::Barrier { .. }
            | Instruction::Save { .. } => {}
        }
    }
    true
}

/// Minimum qubit count for CPU `Auto` promotion to `RealStatevectorBackend` below the
/// statevector cap.
/// Bracketed by `auto/real_below_cap` (promoted side only).
#[cfg(not(prism_lowered_thresholds))]
pub(super) const MIN_BELOW_CAP_CPU_REAL_QUBITS: usize = 20;
#[cfg(prism_lowered_thresholds)]
pub(super) const MIN_BELOW_CAP_CPU_REAL_QUBITS: usize = 4;

/// True when `Auto` should promote a dense circuit below the cap to CPU
/// `RealStatevectorBackend`. Requires at least [`MIN_BELOW_CAP_CPU_REAL_QUBITS`], an
/// entangling gate, a non-Clifford gate, strictly real gates with parallel CPU real
/// kernels (excluding dense unitaries of 3 or more qubits and Pauli rotations whose CPU
/// real path is serial), and no measurement, reset, conditional, region, or density matrix
/// save instructions.
pub(super) fn auto_below_cap_cpu_real_eligible(circuit: &Circuit) -> bool {
    let n = circuit.num_qubits;
    if n < MIN_BELOW_CAP_CPU_REAL_QUBITS || n >= usize::BITS as usize {
        return false;
    }
    let mut has_entangling = false;
    let mut has_non_clifford = false;
    for inst in &circuit.instructions {
        match inst {
            Instruction::Gate { gate, targets } => {
                if !gate_is_structurally_real(gate) {
                    return false;
                }
                match gate {
                    Gate::Unitary(data) if data.num_qubits() >= 3 => return false,
                    Gate::PauliRot(_) | Gate::MultiPauliRot(_) => return false,
                    Gate::Id
                    | Gate::H
                    | Gate::X
                    | Gate::Y
                    | Gate::Z
                    | Gate::S
                    | Gate::Sdg
                    | Gate::T
                    | Gate::Tdg
                    | Gate::SX
                    | Gate::SXdg
                    | Gate::Rx(_)
                    | Gate::Ry(_)
                    | Gate::Rz(_)
                    | Gate::P(_)
                    | Gate::Cx
                    | Gate::Cz
                    | Gate::Swap
                    | Gate::Rzz(_)
                    | Gate::Cu(_)
                    | Gate::Mcu(_)
                    | Gate::Fused(_)
                    | Gate::Fused2q(_)
                    | Gate::MultiFused(_)
                    | Gate::Multi2q(_)
                    | Gate::BatchPhase(_)
                    | Gate::BatchRzz(_)
                    | Gate::DiagonalBatch(_)
                    | Gate::QftBlock { .. }
                    | Gate::Unitary(_) => {}
                }
                if targets.len() >= 2 {
                    has_entangling = true;
                }
                if !gate.is_clifford() {
                    has_non_clifford = true;
                }
            }
            Instruction::Barrier { .. } => {}
            Instruction::Save {
                spec: SaveSpec::DensityMatrix,
                ..
            } => return false,
            Instruction::Save { .. } => {}
            Instruction::Measure { .. }
            | Instruction::Reset { .. }
            | Instruction::Conditional { .. }
            | Instruction::Region(_) => return false,
        }
    }
    has_entangling && has_non_clifford
}

/// True when `Auto` should route a `cap + 1` circuit onto `RealStatevectorBackend` on CPU,
/// winning exact simulation over approximate MPS by halving the amplitude footprint.
/// Circuits with an exact low-bond 1D MPS bound keep MPS.
pub(super) fn auto_real_statevector_eligible(circuit: &Circuit, limits: &ResolvedLimits) -> bool {
    let n = circuit.num_qubits;
    if n == 0 || n >= usize::BITS as usize {
        return false;
    }
    let mps_cap = super::fingerprint::AUTO_EXACT_MPS_MAX_BOND.min(limits.auto_mps_bond_dim.value);
    if super::fingerprint::CircuitFingerprint::analyze(circuit, mps_cap)
        .exact_1d_mps_bond
        .is_some()
    {
        return false;
    }
    instructions_real_eligible(&circuit.instructions)
}

/// True when `AutoGpu` may promote `circuit` onto GPU `RealStatevectorBackend` in place of
/// complex GPU `StatevectorBackend`.
#[cfg(feature = "gpu")]
pub(super) fn auto_gpu_real_statevector_eligible(circuit: &Circuit) -> bool {
    let n = circuit.num_qubits;
    if n == 0 || n >= usize::BITS as usize {
        return false;
    }
    instructions_real_eligible(&circuit.instructions)
}

/// Linear filter for `HypergraphC3`: requires `n >= 3`, leading `H`, at least one
/// two-control `Mcu`, and only gates in the hypergraph Clifford plus CCZ subset.
fn fast_hypergraph_candidate(circuit: &Circuit) -> bool {
    if circuit.num_qubits < 3 || circuit.instructions.len() < circuit.num_qubits + 1 {
        return false;
    }
    let first_non_id = circuit
        .instructions
        .iter()
        .find(|inst| !matches!(inst, Instruction::Gate { gate: Gate::Id, .. }));
    if !matches!(first_non_id, Some(Instruction::Gate { gate: Gate::H, .. })) {
        return false;
    }
    let mut has_cc_mcu = false;
    for inst in &circuit.instructions {
        match inst {
            Instruction::Gate { gate, .. } => match gate {
                Gate::Id
                | Gate::H
                | Gate::X
                | Gate::Y
                | Gate::Z
                | Gate::S
                | Gate::Sdg
                | Gate::SX
                | Gate::SXdg
                | Gate::Cx
                | Gate::Cz
                | Gate::Swap => {}
                Gate::Mcu(data) if data.num_controls == 2 => {
                    has_cc_mcu = true;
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
                | Gate::Unitary(_) => return false,
            },
            _ => return false,
        }
    }
    has_cc_mcu
}

/// Decide whether `Auto` should answer `observables` on `HypergraphC3`.
pub(super) fn decide_hypergraph_expectations(
    circuit: &Circuit,
    num_observables: usize,
    limits: &ResolvedLimits,
) -> Option<HypergraphC3> {
    let n = circuit.num_qubits;
    let above_cap = n > limits.statevector_qubits.value;
    if !above_cap {
        if n < MIN_BELOW_CAP_HYPERGRAPH_QUBITS || num_observables == 0 {
            return None;
        }
        #[cfg(not(prism_lowered_thresholds))]
        {
            let obs_cap = 1usize << (n.saturating_sub(10)).min(20);
            if num_observables > obs_cap {
                return None;
            }
        }
    }
    if !fast_hypergraph_candidate(circuit) {
        return None;
    }
    HypergraphC3::from_circuit(circuit)
}

pub(super) fn execute_hypergraph_expectations(
    hg: &HypergraphC3,
    observables: &[Vec<PauliTerm>],
) -> Result<ExpectationResult> {
    let mut values = Vec::with_capacity(observables.len());
    for obs in observables {
        values.push(hg.expect_pauli(obs)?);
    }
    Ok(analytic_expectations(
        values,
        RunMetadata::exact(ResolvedBackend::CubicPhase)
            .with_reason(RouteRule::CubicPhaseHypergraph),
    ))
}

pub(super) fn execute_hypergraph_marginals(hg: &HypergraphC3) -> Result<MarginalsResult> {
    let mut z_vals = Vec::with_capacity(hg.num_qubits());
    for q in 0..hg.num_qubits() {
        z_vals.push(hg.expect_pauli(&[PauliTerm::z(q)])?);
    }
    Ok(MarginalsResult {
        marginals: expectations_to_marginals(&z_vals),
        metadata: RunMetadata::exact(ResolvedBackend::CubicPhase)
            .with_reason(RouteRule::CubicPhaseHypergraph),
    })
}

/// Linear filter for `OrbitState`: rejects circuits with unsupported gates (such as `Cx`,
/// `Swap`, `Mcu` on 3+ qubits, fused blocks, or non-unitary ops) on the first incompatible
/// instruction.
fn fast_orbit_candidate(circuit: &Circuit) -> bool {
    if circuit.num_qubits < 4 || circuit.instructions.is_empty() {
        return false;
    }
    let mut has_entangling = false;
    let mut has_non_clifford = false;
    for inst in &circuit.instructions {
        match inst {
            Instruction::Barrier { .. } => {}
            Instruction::Gate { gate, targets } => match gate {
                Gate::Id
                | Gate::H
                | Gate::X
                | Gate::Y
                | Gate::Z
                | Gate::S
                | Gate::Sdg
                | Gate::SX
                | Gate::SXdg => {}
                Gate::T | Gate::Tdg | Gate::Rx(_) | Gate::Ry(_) | Gate::Rz(_) | Gate::P(_) => {
                    has_non_clifford = true;
                }
                Gate::Rzz(_) => {
                    has_entangling = true;
                    has_non_clifford = true;
                }
                Gate::Cz => {
                    has_entangling = true;
                }
                Gate::Cu(_) | Gate::Mcu(_) => {
                    if targets.len() == 2 && gate.controlled_phase().is_some() {
                        has_entangling = true;
                        has_non_clifford = true;
                    } else {
                        return false;
                    }
                }
                Gate::Cx
                | Gate::Swap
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
                | Gate::Unitary(_) => return false,
            },
            _ => return false,
        }
    }
    has_entangling && has_non_clifford
}

/// True when every observable is `I`, `Z_q`, or `Z_q0 Z_q1` supported directly by `OrbitState`.
pub(super) fn observables_are_orbit_supported(observables: &[Vec<PauliTerm>]) -> bool {
    observables
        .iter()
        .all(|obs| obs.len() <= 2 && obs.iter().all(|term| matches!(term.axis, PauliAxis::Z)))
}

/// Probe whether `Auto` should route `circuit` to `OrbitState` without constructing the
/// reduced statevector.
pub(super) fn probe_auto_orbit(circuit: &Circuit, limits: &ResolvedLimits) -> Option<OrbitProbe> {
    let n = circuit.num_qubits;
    let above_cap = n > limits.statevector_qubits.value;
    if !above_cap && n < MIN_BELOW_CAP_ORBIT_QUBITS {
        return None;
    }
    if !fast_orbit_candidate(circuit) {
        return None;
    }
    let opts = OrbitOptions::default();
    let probe = probe_orbit_plan(circuit, &opts)?;
    if !above_cap {
        // Below the statevector cap, QuotientEngine (Ring/Torus) is slower than dense SV;
        // admit DickeEngine (TwinBlocks) only under the reduced dimension and compression bounds.
        if !matches!(probe.symmetry, OrbitSymmetryKind::TwinBlocks { .. }) {
            return None;
        }
        if probe.reduced_dim > BELOW_CAP_ORBIT_MAX_DIM {
            return None;
        }
        if n < 60 {
            let full = 1usize << n;
            if probe
                .reduced_dim
                .saturating_mul(BELOW_CAP_ORBIT_MIN_COMPRESSION)
                > full
            {
                return None;
            }
        }
    }
    Some(probe)
}

pub(super) fn execute_orbit_expectations(
    probe: OrbitProbe,
    observables: &[Vec<PauliTerm>],
) -> Result<ExpectationResult> {
    let state = OrbitState::simulate_from_probe(probe, &OrbitOptions::default())?;
    let mut values = Vec::with_capacity(observables.len());
    for obs in observables {
        let v = match obs.as_slice() {
            [] => 1.0,
            [t] => state.expect_z(t.qubit)?,
            [t0, t1] => state.expect_zz(t0.qubit, t1.qubit)?,
            _ => unreachable!("orbit observables validated to at most two Z terms"),
        };
        values.push(v);
    }
    Ok(analytic_expectations(
        values,
        RunMetadata::exact(ResolvedBackend::OrbitQuotient).with_reason(RouteRule::OrbitSymmetry),
    ))
}

pub(super) fn execute_orbit_marginals(probe: OrbitProbe) -> Result<MarginalsResult> {
    let state = OrbitState::simulate_from_probe(probe, &OrbitOptions::default())?;
    let mut z_vals = Vec::with_capacity(state.num_qubits());
    for q in 0..state.num_qubits() {
        z_vals.push(state.expect_z(q)?);
    }
    Ok(MarginalsResult {
        marginals: expectations_to_marginals(&z_vals),
        metadata: RunMetadata::exact(ResolvedBackend::OrbitQuotient)
            .with_reason(RouteRule::OrbitSymmetry),
    })
}

/// Linear check that every gate in `circuit` belongs to the discrete Clifford+T gate set
/// (including `pi/4` multiples of `Rx`/`Ry`/`Rz`/`P`/`Rzz`), measurements are terminal
/// only, and at least two odd `pi/4` rotations appear.
fn is_strict_clifford_plus_t_for_zx(circuit: &Circuit) -> bool {
    if circuit.num_qubits < 2
        || circuit.instructions.is_empty()
        || circuit.instructions.len() > ZX_AUTO_MAX_INSTRUCTIONS
    {
        return false;
    }
    let eighth = std::f64::consts::FRAC_PI_4;
    let mut t_count = 0usize;
    let mut seen_measure = false;
    for inst in &circuit.instructions {
        match inst {
            Instruction::Measure { .. } => {
                seen_measure = true;
            }
            Instruction::Barrier { .. } => {}
            Instruction::Gate { gate, .. } => {
                if seen_measure {
                    return false;
                }
                match *gate {
                    Gate::Id
                    | Gate::H
                    | Gate::X
                    | Gate::Y
                    | Gate::Z
                    | Gate::S
                    | Gate::Sdg
                    | Gate::SX
                    | Gate::SXdg
                    | Gate::Cx
                    | Gate::Cz
                    | Gate::Swap => {}
                    Gate::T | Gate::Tdg => {
                        t_count += 1;
                    }
                    Gate::Rz(a) | Gate::P(a) | Gate::Rx(a) | Gate::Ry(a) | Gate::Rzz(a) => {
                        if !a.is_finite() {
                            return false;
                        }
                        let steps = (a / eighth).round();
                        if !steps.is_finite()
                            || steps.abs() > 1e12
                            || (a - steps * eighth).abs() > ZX_AUTO_ANGLE_TOL
                        {
                            return false;
                        }
                        if (steps as i64).rem_euclid(2) != 0 {
                            t_count += 1;
                        }
                    }
                    Gate::Cu(_)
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
                    | Gate::Unitary(_) => return false,
                }
            }
            _ => return false,
        }
    }
    t_count >= 2
}

/// Run deterministic ZX phase teleportation bounded by an operation budget on a discrete
/// Clifford+T circuit after the direct Clifford register declines. Returns the rewritten
/// circuit only when T-count strictly decreases.
pub(super) fn try_auto_zx_teleport(circuit: &Circuit) -> Option<Circuit> {
    if !is_strict_clifford_plus_t_for_zx(circuit) {
        return None;
    }
    let opts = ZxTeleportOptions::default()
        .with_max_millis(0)
        .with_max_ops(ZX_AUTO_MAX_OPS)
        .with_angle_tolerance(ZX_AUTO_ANGLE_TOL);
    let (rewritten, report) =
        zx_phase_teleport_bounded(circuit, &opts, ZX_AUTO_MAX_EDGE_OPS, ZX_AUTO_MAX_VERTS).ok()?;
    (report.t_count_after < report.t_count_before).then_some(rewritten)
}

/// Probe whether `Auto` should evaluate `circuit` in a factorized `U(1)` subspace.
pub(super) fn probe_auto_subspace(
    circuit: &Circuit,
    limits: &ResolvedLimits,
) -> Option<SubspacePlan> {
    detect_subspace_plan(circuit, limits, false)
}

pub(super) fn execute_subspace_expectations(
    plan: &SubspacePlan,
    observables: &[Vec<PauliTerm>],
) -> Result<ExpectationResult> {
    let state = SubspaceEngine::simulate(plan)?;
    let values = state.expect_paulis(observables)?;
    Ok(analytic_expectations(
        values,
        RunMetadata::exact(ResolvedBackend::Statevector).with_reason(RouteRule::Default),
    ))
}

pub(super) fn execute_subspace_observable(
    plan: &SubspacePlan,
    observable: &PauliObservable,
) -> Result<ObservableExpectation> {
    let state = SubspaceEngine::simulate(plan)?;
    let mean = state.expect_weighted_observable(observable)?;
    Ok(analytic_observable(
        mean,
        RunMetadata::exact(ResolvedBackend::Statevector).with_reason(RouteRule::Default),
    ))
}

pub(super) fn execute_subspace_marginals(plan: &SubspacePlan) -> Result<MarginalsResult> {
    let state = SubspaceEngine::simulate(plan)?;
    Ok(MarginalsResult {
        marginals: state.marginals(),
        metadata: RunMetadata::exact(ResolvedBackend::Statevector).with_reason(RouteRule::Default),
    })
}
