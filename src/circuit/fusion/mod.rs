//! Gate fusion pipeline: self-inverse cancellation, 1q and 2q matrix fusion, and batching
//! into the tiled and diagonal gate families, each pass gated on a qubit-count floor; past
//! the last-level cache a stage planner schedules the batches instead.
//! Fused matrices multiply on the left, so gates G1, G2, G3 fuse to G3 · G2 · G1.

pub(crate) mod phase;
pub(crate) mod rzz;
pub(crate) mod stage;

use std::borrow::Cow;
#[cfg(any(kani, test))]
mod fusion_proofs;
mod passes_1q;
mod passes_2q;
mod passes_batch;

use super::{Circuit, GuardedRegion, Instruction, SmallVec};
use crate::gates::Gate;

use phase::{batch_post_phase_1q, fuse_controlled_phases, split_batch_phases};
use rzz::{fuse_batch_rzz, fuse_rzz};
use stage::{plan_stages, stages_at};

use super::replay::Tracer;

// Under miri the fusion floors drop to the reduced parallel threshold (see
// `PARALLEL_THRESHOLD_QUBITS` in `backend/mod.rs`), and the `prism_lowered_thresholds`
// test cfg drops them to the same value, so the fused kernel forms appear at small
// widths. Native values are unchanged.

/// Floor for the 1q fusion, reorder, and batching passes. Below it gate execution takes
/// nanoseconds and cloning the instruction stream costs more than fusion saves.
/// Bracketed by `auto/random_d10` and `auto/hea_l5` (`8` and `10` rows).
#[cfg(not(any(miri, prism_lowered_thresholds)))]
pub(crate) const MIN_QUBITS_FOR_FUSION: usize = 10;
#[cfg(any(miri, prism_lowered_thresholds))]
pub(crate) const MIN_QUBITS_FOR_FUSION: usize = 8;

/// Bracketed by `auto/random_d10` and `statevector/qft_like` (`12` and `14` rows).
#[cfg(not(any(miri, prism_lowered_thresholds)))]
pub(super) const MIN_QUBITS_FOR_MULTI_FUSION: usize = 14;
#[cfg(any(miri, prism_lowered_thresholds))]
pub(super) const MIN_QUBITS_FOR_MULTI_FUSION: usize = 8;

/// Floor for the diagonal batch passes (BatchRzz, BatchPhase, DiagonalBatch), whose LUT
/// setup needs a large state to amortize, and for re-batching 1q runs on a buffer as wide
/// as the circuit.
/// Bracketed by `statevector/qaoa_l3` (`12` to `17` rows) and `statevector/qpe_t_gate` (`12q` to `16q`).
#[cfg(not(any(miri, prism_lowered_thresholds)))]
pub(super) const MIN_QUBITS_FOR_DIAG_BATCH: usize = 14;
#[cfg(any(miri, prism_lowered_thresholds))]
pub(super) const MIN_QUBITS_FOR_DIAG_BATCH: usize = 8;

/// Floor for re-batching 1q runs on buffers wider than the circuit register.
/// Bracketed by `density_matrix/fused_layers` (`8`, `10`) and `density_matrix/prepared` (`qaoa/8`, `qaoa/10`).
#[cfg(not(any(miri, prism_lowered_thresholds)))]
pub(super) const MIN_QUBITS_FOR_POST_PHASE_BATCH: usize = 18;
#[cfg(any(miri, prism_lowered_thresholds))]
pub(super) const MIN_QUBITS_FOR_POST_PHASE_BATCH: usize = 8;

/// Floor for absorbing 1q gates into a 2q gate. The generic 4×4 kernel does ~4x the
/// FLOPs of CX/CZ plus SIMD 1q kernels; the saved memory passes win from 12q on QV and
/// random sweeps.
/// Bracketed by `auto/random_d10` and `auto/hea_l5` (`10` and `12` rows).
#[cfg(not(any(miri, prism_lowered_thresholds)))]
pub(super) const MIN_QUBITS_FOR_2Q_FUSION: usize = 12;
#[cfg(any(miri, prism_lowered_thresholds))]
pub(super) const MIN_QUBITS_FOR_2Q_FUSION: usize = 8;

/// A/B kill switch: setting `PRISM_NO_REORDER=1` (or `true`) disables
/// `reorder_fused2q_into_tiles`. Read once per process.
#[inline]
pub(super) fn reorder_2q_enabled() -> bool {
    use std::sync::OnceLock;
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| !crate::env_knobs::bool_knob("PRISM_NO_REORDER", false))
}

/// Equal to the 2q floor because `Multi2q` batches form only from `Fused2q` gates.
pub(super) const MIN_QUBITS_FOR_MULTI_2Q_FUSION: usize = MIN_QUBITS_FOR_2Q_FUSION;

pub(super) const MIN_MULTI_2Q_BATCH: usize = 2;

/// Floor for batching Pauli rotations into `MultiPauliRot`. A parallel subcube pass
/// splits the state into `2^(n - 13)` tiles at the widths just past the parallel
/// threshold, so at 15 qubits it would feed half of an eight-thread pool where the
/// per-rotation pass feeds all of it.
/// Bracketed by `vqe` (`*/12` against `*/16` rows).
#[cfg(not(any(miri, prism_lowered_thresholds)))]
pub(super) const MIN_QUBITS_FOR_PAULI_ROT_BATCH: usize = 16;
#[cfg(any(miri, prism_lowered_thresholds))]
pub(super) const MIN_QUBITS_FOR_PAULI_ROT_BATCH: usize = 8;

#[inline]
pub(super) fn push_unique(qubits: &mut SmallVec<[usize; 4]>, q: usize) {
    if !qubits.contains(&q) {
        qubits.push(q);
    }
}

use passes_1q::*;
pub(crate) use passes_1q::{cancel_self_inverse_pairs, is_identity};
#[cfg(test)]
pub(crate) use passes_1q::{fuse_multi_1q_gates, fuse_single_qubit_gates};
#[cfg(any(test, feature = "bench-internal"))]
pub(crate) use passes_2q::fuse_2q_gates;
use passes_2q::*;
#[cfg(test)]
pub(crate) use passes_batch::fuse_diagonal_batch;
use passes_batch::*;

/// Threads a `&Circuit -> Cow<Circuit>` pass over a `Cow<Circuit>` while
/// preserving zero-copy when both input and output are borrowed.
#[inline]
fn apply_pass<'a, F>(input: Cow<'a, Circuit>, t: &mut Tracer, pass: F) -> Cow<'a, Circuit>
where
    F: for<'b> Fn(&'b Circuit, &mut Tracer) -> Cow<'b, Circuit>,
{
    match input {
        Cow::Borrowed(c) => pass(c, t),
        Cow::Owned(c) => Cow::Owned(pass(&c, t).into_owned()),
    }
}

#[inline]
fn gated<'a, F>(
    input: Cow<'a, Circuit>,
    num_qubits: usize,
    threshold: usize,
    pass: F,
) -> Cow<'a, Circuit>
where
    F: FnOnce(Cow<'a, Circuit>) -> Cow<'a, Circuit>,
{
    if num_qubits >= threshold {
        pass(input)
    } else {
        input
    }
}

/// Fuse each guarded region's body in isolation.
///
/// Every other pass treats a region as one opaque instruction, so a body would otherwise
/// run unfused. Nothing moves across the boundary, and the recursive call handles nesting.
/// The tracer is untouched: regions carry no provenance, so the input mapping still
/// describes the output.
fn fuse_region_bodies<'a>(
    circuit: &'a Circuit,
    n: usize,
    profile: FusionProfile,
    batching: bool,
) -> Cow<'a, Circuit> {
    let insts = &circuit.instructions;
    let mut out: Option<Vec<Instruction>> = None;

    for (i, inst) in insts.iter().enumerate() {
        let fused_region = match inst {
            Instruction::Region(region) => {
                let body = circuit.with_instructions(region.body().to_vec());
                match fuse_at_width(&body, n, profile, batching, &mut Tracer::off()) {
                    Cow::Owned(fused) => Some(Instruction::Region(Box::new(GuardedRegion::new(
                        region.condition().clone(),
                        fused.instructions,
                    )))),
                    Cow::Borrowed(_) => None,
                }
            }
            _ => None,
        };

        match fused_region {
            Some(region) => out.get_or_insert_with(|| insts[..i].to_vec()).push(region),
            None => {
                if let Some(buf) = out.as_mut() {
                    buf.push(inst.clone());
                }
            }
        }
    }

    match out {
        Some(buf) => Cow::Owned(circuit.with_instructions(buf)),
        None => Cow::Borrowed(circuit),
    }
}

/// Run the fusion pipeline with every floor gated at the circuit's own width.
///
/// Returns the input borrowed when nothing fuses. Pass `supports_fused = false` for
/// backends that cannot run fused gates (the stabilizer). A backend whose buffer is wider
/// than a `num_qubits` statevector takes [`fuse_circuit_for_width`] instead.
pub fn fuse_circuit<'a>(circuit: &'a Circuit, supports_fused: bool) -> Cow<'a, Circuit> {
    fuse_circuit_for_width(circuit, supports_fused, circuit.num_qubits)
}

/// Fuse for a backend that sweeps a `state_qubits`-wide buffer.
///
/// The floors are calibrated against one statevector pass, so they gate on buffer width.
/// A density matrix holds an `n`-qubit mixture as a `2n`-qubit statevector and reaches
/// each floor at half the circuit width.
pub fn fuse_circuit_for_width<'a>(
    circuit: &'a Circuit,
    supports_fused: bool,
    state_qubits: usize,
) -> Cow<'a, Circuit> {
    fuse_circuit_for_profile(circuit, supports_fused, state_qubits, FusionProfile::Host)
}

/// Which pass pipeline fusion runs, chosen per backend by
/// [`Backend::fusion_profile`](crate::backend::Backend::fusion_profile).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FusionProfile {
    /// The full pipeline, batching into the tiled and diagonal gate families.
    #[default]
    Host,
    /// Cancellation, `Rzz` recognition, 1q fusion, and 2q fusion of same-pair runs only,
    /// leaving every other gate for a device lowering that schedules its own tiles.
    Device,
}

/// [`fuse_circuit_for_width`] under `profile`.
pub fn fuse_circuit_for_profile<'a>(
    circuit: &'a Circuit,
    supports_fused: bool,
    state_qubits: usize,
    profile: FusionProfile,
) -> Cow<'a, Circuit> {
    fuse_circuit_for_backend(circuit, supports_fused, state_qubits, profile, true)
}

/// [`fuse_circuit_for_profile`], skipping statevector batching and cache staging when
/// `batching` is `false`.
pub(crate) fn fuse_circuit_for_backend<'a>(
    circuit: &'a Circuit,
    supports_fused: bool,
    state_qubits: usize,
    profile: FusionProfile,
    batching: bool,
) -> Cow<'a, Circuit> {
    if !supports_fused {
        return Cow::Borrowed(circuit);
    }
    fuse_at_width(circuit, state_qubits, profile, batching, &mut Tracer::off())
}

/// The pass pipeline with every floor gated at `n` qubits, recording provenance into `t`.
pub(super) fn fuse_at_width<'a>(
    circuit: &'a Circuit,
    n: usize,
    profile: FusionProfile,
    batching: bool,
    t: &mut Tracer,
) -> Cow<'a, Circuit> {
    let pass0r = front_passes(circuit, n, profile, batching, t);
    if profile == FusionProfile::Device
        && (n >= DEVICE_DIAGONAL_BATCH_CEILING || has_non_diagonal_2q(&pass0r))
    {
        return device_passes(pass0r, n, t);
    }
    let pass0b = if batching {
        gated(pass0r, n, MIN_QUBITS_FOR_DIAG_BATCH, |c| {
            apply_pass(c, t, fuse_batch_rzz)
        })
    } else {
        pass0r
    };

    if n < MIN_QUBITS_FOR_FUSION {
        return pass0b;
    }

    let pass1f = single_qubit_passes(pass0b, t);

    let pass_2q = gated(pass1f, n, MIN_QUBITS_FOR_2Q_FUSION, |c| {
        fuse_2q_gates_for(c, t, n, batching)
    });
    let pass_2qb = gated(pass_2q, n, MIN_QUBITS_FOR_2Q_FUSION, |c| {
        fuse_same_pair_2q_blocks(c, t)
    });
    if !batching {
        return pass_2qb;
    }
    if stages_at(n, circuit.num_qubits) {
        return plan_stages(pass_2qb, t);
    }
    batch_passes(pass_2qb, n, t)
}

/// The passes every profile opens with: `BatchPhase` split, region bodies, self-inverse
/// cancellation, and `Rzz` recognition.
#[inline]
fn front_passes<'a>(
    circuit: &'a Circuit,
    n: usize,
    profile: FusionProfile,
    batching: bool,
    t: &mut Tracer,
) -> Cow<'a, Circuit> {
    let pass_s = split_batch_phases(circuit, t);
    let pass_r = apply_pass(pass_s, t, |c, _| {
        fuse_region_bodies(c, n, profile, batching)
    });
    let pass0 = apply_pass(pass_r, t, cancel_self_inverse_pairs);
    apply_pass(pass0, t, fuse_rzz)
}

/// 1q fusion, reordering, the cancellation the reorder exposes, and 1q fusion again.
#[inline]
fn single_qubit_passes<'a>(stream: Cow<'a, Circuit>, t: &mut Tracer) -> Cow<'a, Circuit> {
    let pass1 = apply_pass(stream, t, fuse_single_qubit_gates);
    let pass1r = reorder_1q_gates(pass1, t);
    let pass1c = apply_pass(pass1r, t, cancel_self_inverse_pairs);
    apply_pass(pass1c, t, fuse_single_qubit_gates)
}

/// Width below which [`FusionProfile::Device`] keeps host batching for circuits
/// without non-diagonal two-qubit gates (matches `gpu::tiles::MIN_QUBITS`).
const DEVICE_DIAGONAL_BATCH_CEILING: usize = 18;

fn has_non_diagonal_2q(circuit: &Circuit) -> bool {
    circuit.instructions.iter().any(|inst| match inst {
        Instruction::Gate { gate, targets } if targets.len() >= 2 => {
            !matches!(
                gate,
                Gate::Cz
                    | Gate::Rzz(_)
                    | Gate::BatchRzz(_)
                    | Gate::BatchPhase(_)
                    | Gate::DiagonalBatch(_)
                    | Gate::QftBlock { .. }
            ) && !matches!(gate, Gate::Cu(m) if crate::gates::is_diagonal_2x2(m))
        }
        _ => false,
    })
}

/// The [`FusionProfile::Device`] passes after `fuse_rzz`. A 1q gate joins a 2q gate only
/// inside a same-pair run that fuses to a dense 4x4 anyway, so a lone CX stays a
/// permutation and its neighbours stay 1q gates the device can tile.
fn device_passes<'a>(stream: Cow<'a, Circuit>, n: usize, t: &mut Tracer) -> Cow<'a, Circuit> {
    if n < MIN_QUBITS_FOR_FUSION {
        return stream;
    }
    let pass1f = single_qubit_passes(stream, t);
    let pass_2q = gated(pass1f, n, MIN_QUBITS_FOR_2Q_FUSION, |c| {
        let runs = same_pair_run_members(&c);
        fuse_2q_gates_where(c, t, false, |i| runs[i])
    });
    gated(pass_2q, n, MIN_QUBITS_FOR_2Q_FUSION, |c| {
        fuse_same_pair_2q_blocks(c, t)
    })
}

/// The batching passes that group a fused stream into tiled and diagonal batches, each
/// gated on its own floor. [`plan_stages`] replaces them past the last-level cache.
fn batch_passes<'a>(pass_2qb: Cow<'a, Circuit>, n: usize, t: &mut Tracer) -> Cow<'a, Circuit> {
    let pass2 = gated(pass_2qb, n, MIN_QUBITS_FOR_MULTI_FUSION, |c| {
        fuse_multi_1q_gates(c, t)
    });
    let pass_2qr = if n >= MIN_QUBITS_FOR_MULTI_2Q_FUSION && reorder_2q_enabled() {
        reorder_fused2q_into_tiles(pass2, t)
    } else {
        pass2
    };
    let pass_m2q = gated(pass_2qr, n, MIN_QUBITS_FOR_MULTI_2Q_FUSION, |c| {
        fuse_multi_2q_gates(c, t)
    });
    let pass_pr = gated(pass_m2q, n, MIN_QUBITS_FOR_PAULI_ROT_BATCH, |c| {
        fuse_pauli_rot_batches(c, t)
    });
    let pass_cp = gated(pass_pr, n, MIN_QUBITS_FOR_DIAG_BATCH, |c| {
        fuse_controlled_phases(c, t)
    });
    let pass_db = gated(pass_cp, n, MIN_QUBITS_FOR_DIAG_BATCH, |c| {
        fuse_diagonal_batch(c, t)
    });
    let rebatch_host = n == pass_db.num_qubits;
    let floor = if rebatch_host {
        MIN_QUBITS_FOR_DIAG_BATCH
    } else {
        MIN_QUBITS_FOR_POST_PHASE_BATCH
    };
    gated(pass_db, n, floor, |c| batch_post_phase_1q(c, t))
}

/// [`fuse_at_width`] with the batching passes at every width, never the stage planner:
/// the stream the planner replaces.
#[cfg(any(test, feature = "bench-internal"))]
pub(crate) fn fuse_unstaged(circuit: &Circuit, n: usize) -> Cow<'_, Circuit> {
    let stream = fuse_before_batching(circuit, n);
    if n < MIN_QUBITS_FOR_FUSION {
        return stream;
    }
    batch_passes(stream, n, &mut Tracer::off())
}

/// [`plan_stages`] on `stream`, a [`fuse_before_batching`] output, at any width.
#[cfg(feature = "bench-internal")]
pub(crate) fn plan_stages_for(stream: &Circuit) -> Cow<'_, Circuit> {
    plan_stages(Cow::Borrowed(stream), &mut Tracer::off())
}

/// [`fuse_at_width`] with the stage planner at every width from the fusion floor, on
/// tiles of `geometry`.
#[cfg(test)]
pub(crate) fn fuse_staged(circuit: &Circuit, geometry: stage::TileGeometry) -> Cow<'_, Circuit> {
    let n = circuit.num_qubits;
    let stream = fuse_before_batching(circuit, n);
    if n < MIN_QUBITS_FOR_FUSION {
        return stream;
    }
    stage::plan_with(stream, geometry, &mut Tracer::off())
}

/// The [`fuse_at_width`] stream as it leaves `fuse_same_pair_2q_blocks`, before the
/// batching passes group it into tiles: the input the stage planner schedules.
#[cfg(any(test, feature = "bench-internal"))]
pub(crate) fn fuse_before_batching(circuit: &Circuit, n: usize) -> Cow<'_, Circuit> {
    let t = &mut Tracer::off();
    let pass0r = front_passes(circuit, n, FusionProfile::Host, true, t);
    let pass0b = gated(pass0r, n, MIN_QUBITS_FOR_DIAG_BATCH, |c| {
        apply_pass(c, t, fuse_batch_rzz)
    });
    if n < MIN_QUBITS_FOR_FUSION {
        return pass0b;
    }
    let pass1f = single_qubit_passes(pass0b, t);
    let pass_2q = gated(pass1f, n, MIN_QUBITS_FOR_2Q_FUSION, |c| {
        fuse_2q_gates(c, t, n)
    });
    gated(pass_2q, n, MIN_QUBITS_FOR_2Q_FUSION, |c| {
        fuse_same_pair_2q_blocks(c, t)
    })
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod atlas_tests;
