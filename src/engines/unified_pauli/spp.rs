//! Stochastic Pauli propagation (SPP): each sample carries one Pauli string backward
//! and branches at a Pauli rotation with a recorded complex weight.

#[cfg(test)]
use num_complex::Complex64;
use rand::SeedableRng;
use rand::{Rng, RngExt};
use rand_chacha::ChaCha8Rng;

use std::borrow::Cow;

use super::spd::inverse_light_cone;
use super::{
    PauliAxis, PauliInitialState, PauliTerm, count_branching_gates, pauli_vec_from_terms,
    snapped_sin_cos, validate_and_lower, z_rotation_angle, zz_rotation_angle,
};
use crate::circuit::clifford_t::is_pauli_native;
use crate::circuit::{Circuit, Instruction, SmallVec, smallvec};
use crate::engines::compiled::{PauliVec, flip_bit, get_bit, set_bit};
use crate::error::Result;
use crate::gates::Gate;

/// Marks a [`CoalescedOp::ZRot`] with no second qubit.
pub(super) const ZROT_SINGLE: u32 = u32::MAX;

#[derive(Clone, Copy)]
#[repr(u8)]
enum CliffKind {
    H = 0,
    S = 1,
    Sdg = 2,
    X = 3,
    Y = 4,
    Z = 5,
    Sx = 6,
    Sxdg = 7,
    Cx = 8,
    Cz = 9,
    Swap = 10,
}

#[inline]
fn cliff_kind(gate: &Gate) -> Option<CliffKind> {
    match gate {
        Gate::H => Some(CliffKind::H),
        Gate::S => Some(CliffKind::S),
        Gate::Sdg => Some(CliffKind::Sdg),
        Gate::X => Some(CliffKind::X),
        Gate::Y => Some(CliffKind::Y),
        Gate::Z => Some(CliffKind::Z),
        Gate::SX => Some(CliffKind::Sx),
        Gate::SXdg => Some(CliffKind::Sxdg),
        Gate::Cx => Some(CliffKind::Cx),
        Gate::Cz => Some(CliffKind::Cz),
        Gate::Swap => Some(CliffKind::Swap),
        _ => None,
    }
}

/// Compact 4-byte Clifford instruction for registers up to 64 qubits.
#[derive(Clone, Copy)]
struct CliffOp1w {
    kind: CliffKind,
    q0: u8,
    q1: u8,
}

/// Compact 12-byte Clifford instruction for registers wider than 64 qubits.
#[derive(Clone, Copy)]
struct CliffOpWide {
    kind: CliffKind,
    q0: u32,
    q1: u32,
}

enum CliffStore {
    OneWord(Vec<CliffOp1w>),
    Wide(Vec<CliffOpWide>),
}

/// Flattened backward-order SPP program holding all Clifford runs in one
/// contiguous buffer so the per-sample loop walks memory forward with no
/// per-segment heap indirection.
pub(super) struct SppProgram {
    ops: Vec<CoalescedOp>,
    cliffs: CliffStore,
}

#[cfg(test)]
impl SppProgram {
    pub(super) fn ops_len_for_test(&self) -> usize {
        self.ops.len()
    }
}

/// The ops slice streams through the SPP per-sample loop, so the layout is
/// deliberate on two counts, both measured on op-heavy rows: the qubits pack
/// as `u32` to hold the enum at 40 bytes (48 cost +2.6% to +5.8%), and `Rzz`
/// shares the `ZRot` variant via the `ZROT_SINGLE` sentinel instead of adding
/// a third variant, which kept an outlined call in the sample loop's match
/// and cost about the same again. A `PauliRot` string is boxed for the same
/// size bound.
pub(super) enum CoalescedOp {
    SmallCliff {
        start: u32,
        len: u32,
    },
    ZRot {
        qubit: u32,
        pair: u32,
        branch: RotBranch,
    },
    String(Box<StringRot>),
}

/// Gates SPP takes without lowering: the shared native set plus `PauliRot`.
fn is_spp_native(gate: &Gate) -> bool {
    is_pauli_native(gate) || matches!(gate, Gate::PauliRot(_))
}

pub(super) fn coalesce_cliffords(circuit: &Circuit) -> SppProgram {
    coalesce_cliffords_filtered(circuit, None)
}

pub(super) fn coalesce_cliffords_filtered(circuit: &Circuit, keep: Option<&[bool]>) -> SppProgram {
    let one_word = circuit.num_qubits <= 64;
    let mut ops = Vec::new();
    let mut cliffs_1w: Vec<CliffOp1w> = Vec::new();
    let mut cliffs_wide: Vec<CliffOpWide> = Vec::new();
    let mut run_start: u32 = 0;

    let flush = |ops: &mut Vec<CoalescedOp>, run_start: &mut u32, total_len: usize| {
        let len = total_len as u32 - *run_start;
        if len > 0 {
            ops.push(CoalescedOp::SmallCliff {
                start: *run_start,
                len,
            });
            *run_start = total_len as u32;
        }
    };

    // Walk in reverse circuit order so both `ops` and each Clifford run sit in
    // backward execution order for linear forward traversal per sample.
    for (idx, inst) in circuit.instructions.iter().enumerate().rev() {
        if keep.is_some_and(|k| !k[idx]) {
            continue;
        }
        let cur_len = if one_word {
            cliffs_1w.len()
        } else {
            cliffs_wide.len()
        };
        if let Instruction::Gate { gate, targets } = inst {
            if let Some(theta) = z_rotation_angle(gate) {
                flush(&mut ops, &mut run_start, cur_len);
                ops.push(CoalescedOp::ZRot {
                    qubit: targets[0] as u32,
                    pair: ZROT_SINGLE,
                    branch: RotBranch::new(theta),
                });
            } else if let Some(theta) = zz_rotation_angle(gate) {
                flush(&mut ops, &mut run_start, cur_len);
                ops.push(CoalescedOp::ZRot {
                    qubit: targets[0] as u32,
                    pair: targets[1] as u32,
                    branch: RotBranch::new(theta),
                });
            } else if let Gate::PauliRot(data) = gate {
                flush(&mut ops, &mut run_start, cur_len);
                ops.push(CoalescedOp::String(Box::new(StringRot::new(
                    data.theta(),
                    targets,
                    data.axes(),
                ))));
            } else if let Some(kind) = cliff_kind(gate) {
                let q0 = targets[0];
                let q1 = targets.get(1).copied().unwrap_or(0);
                if one_word {
                    cliffs_1w.push(CliffOp1w {
                        kind,
                        q0: q0 as u8,
                        q1: q1 as u8,
                    });
                } else {
                    cliffs_wide.push(CliffOpWide {
                        kind,
                        q0: q0 as u32,
                        q1: q1 as u32,
                    });
                }
            }
        } else {
            flush(&mut ops, &mut run_start, cur_len);
        }
    }

    let final_len = if one_word {
        cliffs_1w.len()
    } else {
        cliffs_wide.len()
    };
    flush(&mut ops, &mut run_start, final_len);

    SppProgram {
        ops,
        cliffs: if one_word {
            CliffStore::OneWord(cliffs_1w)
        } else {
            CliffStore::Wide(cliffs_wide)
        },
    }
}

/// Sampling data for one Z-axis rotation, built once per gate so the per-sample
/// loop stays free of trigonometry.
#[derive(Clone, Copy)]
pub(super) struct RotBranch {
    pub(super) p_keep: f64,
    pub(super) keep_weight: f64,
    pub(super) flip_weight_im: f64,
}

impl RotBranch {
    /// Branch probability and importance weights for `Rz(theta)`; `Rzz`
    /// shares them, since its expansion carries the same coefficients.
    ///
    /// Backward conjugation sends an in-support Pauli `P` to
    /// `cos(theta) P + (-i sin(theta)) P Z_q`. PauliVec stores the Y letter as
    /// the ordered product XZ and actual `Y = i XZ`, which is where the flip
    /// branch picks up its imaginary unit. Branch selection is proportional to
    /// coefficient magnitude, so the per-sample weight magnitude is
    /// `|cos| + |sin|`: 1 at the Clifford angles, `sqrt(2)` at `theta = pi/4`.
    pub(super) fn new(theta: f64) -> Self {
        let (sin, cos) = snapped_sin_cos(theta);
        let norm1 = cos.abs() + sin.abs();
        Self {
            p_keep: cos.abs() / norm1,
            keep_weight: norm1 * cos.signum(),
            flip_weight_im: -norm1 * sin.signum(),
        }
    }
}

/// Stochastic branch for a `Z` or `Z⊗Z` rotation. The branch fires only when
/// the propagated Pauli anticommutes with the generator: an X or Y letter on
/// the qubit for `Rz`, exactly one such letter on the pair for `Rzz`. The
/// flip right-multiplies by the generator, a pure z-bit flip on its support
/// in the ordered `X^x Z^z` letter convention.
#[cfg(test)]
#[inline(always)]
pub(super) fn branch_z_rotation(
    pauli: &mut PauliVec,
    qubit: u32,
    pair: u32,
    branch: &RotBranch,
    rng: &mut impl Rng,
) -> Complex64 {
    let q = qubit as usize;
    let anticommutes = if pair == ZROT_SINGLE {
        pauli.has_x_or_y(q)
    } else {
        pauli.has_x_or_y(q) != pauli.has_x_or_y(pair as usize)
    };
    if !anticommutes {
        return Complex64::new(1.0, 0.0);
    }

    if branch.p_keep == 1.0
        || (branch.p_keep > 0.0 && branch.p_keep < 1.0 && rng.random_bool(branch.p_keep))
    {
        return Complex64::new(branch.keep_weight, 0.0);
    }

    flip_bit(&mut pauli.z, q);
    if pair != ZROT_SINGLE {
        flip_bit(&mut pauli.z, pair as usize);
    }
    Complex64::new(0.0, branch.flip_weight_im)
}

/// Sampling data for one `PauliRot` string `exp(-i θ P / 2)`, with the bits of `P`
/// stored over the words its support spans, starting at `first_word`.
pub(super) struct StringRot {
    first_word: usize,
    x: SmallVec<[u64; 2]>,
    z: SmallVec<[u64; 2]>,
    branch: RotBranch,
    /// Power of `i` mod 4 multiplying `branch.flip_weight_im` on the flip branch.
    flip_phase: u8,
}

impl StringRot {
    /// `branch` carries the `Rz(θ)` probabilities, since the string conjugates to
    /// `Rz(θ)` on one qubit. With `P = i^num_y X^px Z^pz` in the ordered letter
    /// convention, the flip `Q -> Q P` scales the `Rz` flip weight by `i^num_y`, and
    /// by `-1` when an odd number of the source's z bits pass the string's x bits.
    fn new(theta: f64, targets: &[usize], axes: &[PauliAxis]) -> Self {
        let first_word = targets.iter().min().map_or(0, |&q| q / 64);
        let last_word = targets.iter().max().map_or(0, |&q| q / 64);
        let span = last_word - first_word + 1;
        let mut x: SmallVec<[u64; 2]> = smallvec![0; span];
        let mut z: SmallVec<[u64; 2]> = smallvec![0; span];
        let mut num_y = 0u32;
        for (&q, axis) in targets.iter().zip(axes) {
            let bit = q - first_word * 64;
            match axis {
                PauliAxis::X => flip_bit(&mut x, bit),
                PauliAxis::Z => flip_bit(&mut z, bit),
                PauliAxis::Y => {
                    flip_bit(&mut x, bit);
                    flip_bit(&mut z, bit);
                    num_y += 1;
                }
            }
        }
        let branch = RotBranch::new(theta);
        let flip_phase = (num_y.wrapping_add(1) & 3) as u8;
        Self {
            first_word,
            x,
            z,
            branch,
            flip_phase,
        }
    }
}

#[cfg(test)]
#[inline(always)]
fn phase_to_complex(mag: f64, phase: u8) -> Complex64 {
    match phase & 3 {
        0 => Complex64::new(mag, 0.0),
        1 => Complex64::new(0.0, mag),
        2 => Complex64::new(-mag, 0.0),
        _ => Complex64::new(0.0, -mag),
    }
}

#[inline(always)]
fn apply_clifford_1w(op: CliffOp1w, x: &mut u64, z: &mut u64, phase: &mut u8) {
    let q0 = op.q0;
    match op.kind {
        CliffKind::H => {
            let m = 1u64 << q0;
            let xq = (*x & m) != 0;
            let zq = (*z & m) != 0;
            *phase = phase.wrapping_add(((xq & zq) as u8) << 1);
            let diff = (*x ^ *z) & m;
            *x ^= diff;
            *z ^= diff;
        }
        CliffKind::S => {
            let m = 1u64 << q0;
            let xq = (*x >> q0) & 1;
            *phase = phase.wrapping_add((xq as u8).wrapping_mul(3));
            *z ^= *x & m;
        }
        CliffKind::Sdg => {
            let m = 1u64 << q0;
            let xq = (*x >> q0) & 1;
            *phase = phase.wrapping_add(xq as u8);
            *z ^= *x & m;
        }
        CliffKind::X => {
            *phase = phase.wrapping_add((((*z >> q0) & 1) as u8) << 1);
        }
        CliffKind::Y => {
            *phase = phase.wrapping_add(((((*x ^ *z) >> q0) & 1) as u8) << 1);
        }
        CliffKind::Z => {
            *phase = phase.wrapping_add((((*x >> q0) & 1) as u8) << 1);
        }
        CliffKind::Sx => {
            let m = 1u64 << q0;
            let zq = (*z >> q0) & 1;
            *phase = phase.wrapping_add(zq as u8);
            *x ^= *z & m;
        }
        CliffKind::Sxdg => {
            let m = 1u64 << q0;
            let zq = (*z >> q0) & 1;
            *phase = phase.wrapping_add((zq as u8).wrapping_mul(3));
            *x ^= *z & m;
        }
        CliffKind::Cx => {
            let q1 = op.q1;
            *x ^= ((*x >> q0) & 1) << q1;
            *z ^= ((*z >> q1) & 1) << q0;
        }
        CliffKind::Cz => {
            let q1 = op.q1;
            let x0 = (*x >> q0) & 1;
            let x1 = (*x >> q1) & 1;
            *phase = phase.wrapping_add(((x0 & x1) as u8) << 1);
            *z ^= (x1 << q0) | (x0 << q1);
        }
        CliffKind::Swap => {
            let q1 = op.q1;
            let dx = ((*x >> q0) ^ (*x >> q1)) & 1;
            *x ^= (dx << q0) | (dx << q1);
            let dz = ((*z >> q0) ^ (*z >> q1)) & 1;
            *z ^= (dz << q0) | (dz << q1);
        }
    }
}

#[inline(always)]
fn apply_clifford_wide(op: CliffOpWide, x: &mut [u64], z: &mut [u64], phase: &mut u8) {
    let q0 = op.q0 as usize;
    match op.kind {
        CliffKind::H => {
            let xb = get_bit(x, q0);
            let zb = get_bit(z, q0);
            if xb && zb {
                *phase = phase.wrapping_add(2);
            }
            set_bit(x, q0, zb);
            set_bit(z, q0, xb);
        }
        CliffKind::S => {
            if get_bit(x, q0) {
                *phase = phase.wrapping_add(3);
                flip_bit(z, q0);
            }
        }
        CliffKind::Sdg => {
            if get_bit(x, q0) {
                *phase = phase.wrapping_add(1);
                flip_bit(z, q0);
            }
        }
        CliffKind::X => {
            if get_bit(z, q0) {
                *phase = phase.wrapping_add(2);
            }
        }
        CliffKind::Y => {
            if get_bit(x, q0) ^ get_bit(z, q0) {
                *phase = phase.wrapping_add(2);
            }
        }
        CliffKind::Z => {
            if get_bit(x, q0) {
                *phase = phase.wrapping_add(2);
            }
        }
        CliffKind::Sx => {
            if get_bit(z, q0) {
                *phase = phase.wrapping_add(1);
                flip_bit(x, q0);
            }
        }
        CliffKind::Sxdg => {
            if get_bit(z, q0) {
                *phase = phase.wrapping_add(3);
                flip_bit(x, q0);
            }
        }
        CliffKind::Cx => {
            let q1 = op.q1 as usize;
            if get_bit(x, q0) {
                flip_bit(x, q1);
            }
            if get_bit(z, q1) {
                flip_bit(z, q0);
            }
        }
        CliffKind::Cz => {
            let q1 = op.q1 as usize;
            let x0 = get_bit(x, q0);
            let x1 = get_bit(x, q1);
            if x0 && x1 {
                *phase = phase.wrapping_add(2);
            }
            if x1 {
                flip_bit(z, q0);
            }
            if x0 {
                flip_bit(z, q1);
            }
        }
        CliffKind::Swap => {
            let q1 = op.q1 as usize;
            let x0 = get_bit(x, q0);
            let x1 = get_bit(x, q1);
            set_bit(x, q0, x1);
            set_bit(x, q1, x0);
            let z0 = get_bit(z, q0);
            let z1 = get_bit(z, q1);
            set_bit(z, q0, z1);
            set_bit(z, q1, z0);
        }
    }
}

#[inline(always)]
fn backward_propagate_1w(
    ops: &[CoalescedOp],
    cliffs: &[CliffOp1w],
    mut x: u64,
    mut z: u64,
    rng: &mut impl Rng,
) -> (u64, u64, f64, u8) {
    let mut mag = 1.0f64;
    let mut phase = 0u8;

    for op in ops {
        match op {
            CoalescedOp::SmallCliff { start, len } => {
                let s = *start as usize;
                let e = s + *len as usize;
                for &c in &cliffs[s..e] {
                    apply_clifford_1w(c, &mut x, &mut z, &mut phase);
                }
            }
            CoalescedOp::ZRot {
                qubit,
                pair,
                branch,
            } => {
                let q = *qubit;
                let anticommutes = if *pair == ZROT_SINGLE {
                    ((x >> q) & 1) != 0
                } else {
                    (((x >> q) ^ (x >> *pair)) & 1) != 0
                };
                if anticommutes {
                    if branch.p_keep == 1.0
                        || (branch.p_keep > 0.0
                            && branch.p_keep < 1.0
                            && rng.random_bool(branch.p_keep))
                    {
                        mag *= branch.keep_weight;
                    } else {
                        z ^= 1u64 << q;
                        if *pair != ZROT_SINGLE {
                            z ^= 1u64 << *pair;
                        }
                        mag *= branch.flip_weight_im;
                        phase = phase.wrapping_add(1);
                    }
                }
            }
            CoalescedOp::String(rot) => {
                let px = rot.x[0];
                let pz = rot.z[0];
                let overlap = (x & pz) ^ (z & px);
                if overlap.count_ones() & 1 != 0 {
                    if rot.branch.p_keep == 1.0
                        || (rot.branch.p_keep > 0.0
                            && rot.branch.p_keep < 1.0
                            && rng.random_bool(rot.branch.p_keep))
                    {
                        mag *= rot.branch.keep_weight;
                    } else {
                        let passed = z & px;
                        x ^= px;
                        z ^= pz;
                        mag *= rot.branch.flip_weight_im;
                        phase = phase.wrapping_add(
                            rot.flip_phase + (((passed.count_ones() & 1) as u8) << 1),
                        );
                    }
                }
            }
        }
    }

    (x, z, mag, phase)
}

#[inline]
fn backward_propagate_wide(
    ops: &[CoalescedOp],
    cliffs: &[CliffOpWide],
    pauli: &mut PauliVec,
    rng: &mut impl Rng,
) -> (f64, u8) {
    let mut mag = 1.0f64;
    let mut phase = 0u8;

    for op in ops {
        match op {
            CoalescedOp::SmallCliff { start, len } => {
                let s = *start as usize;
                let e = s + *len as usize;
                for &c in &cliffs[s..e] {
                    apply_clifford_wide(c, &mut pauli.x, &mut pauli.z, &mut phase);
                }
            }
            CoalescedOp::ZRot {
                qubit,
                pair,
                branch,
            } => {
                let q = *qubit as usize;
                let anticommutes = if *pair == ZROT_SINGLE {
                    pauli.has_x_or_y(q)
                } else {
                    pauli.has_x_or_y(q) != pauli.has_x_or_y(*pair as usize)
                };
                if anticommutes {
                    if branch.p_keep == 1.0
                        || (branch.p_keep > 0.0
                            && branch.p_keep < 1.0
                            && rng.random_bool(branch.p_keep))
                    {
                        mag *= branch.keep_weight;
                    } else {
                        flip_bit(&mut pauli.z, q);
                        if *pair != ZROT_SINGLE {
                            flip_bit(&mut pauli.z, *pair as usize);
                        }
                        mag *= branch.flip_weight_im;
                        phase = phase.wrapping_add(1);
                    }
                }
            }
            CoalescedOp::String(rot) => {
                let words = rot.first_word..rot.first_word + rot.x.len();
                let (qx, qz) = (&pauli.x[words.clone()], &pauli.z[words.clone()]);
                let overlap = (qx.iter().zip(qz))
                    .zip(rot.x.iter().zip(&rot.z))
                    .fold(0, |acc, ((qx, qz), (px, pz))| acc ^ (qx & pz) ^ (qz & px));
                if overlap.count_ones() & 1 != 0 {
                    if rot.branch.p_keep == 1.0
                        || (rot.branch.p_keep > 0.0
                            && rot.branch.p_keep < 1.0
                            && rng.random_bool(rot.branch.p_keep))
                    {
                        mag *= rot.branch.keep_weight;
                    } else {
                        let passed =
                            (qz.iter().zip(&rot.x)).fold(0, |acc, (qz, px)| acc ^ (qz & px));
                        for (w, p) in pauli.x[words.clone()].iter_mut().zip(&rot.x) {
                            *w ^= p;
                        }
                        for (w, p) in pauli.z[words].iter_mut().zip(&rot.z) {
                            *w ^= p;
                        }
                        mag *= rot.branch.flip_weight_im;
                        phase = phase.wrapping_add(
                            rot.flip_phase + (((passed.count_ones() & 1) as u8) << 1),
                        );
                    }
                }
            }
        }
    }

    (mag, phase)
}

#[cfg(test)]
#[inline]
fn backward_propagate_in_place(
    program: &SppProgram,
    pauli: &mut PauliVec,
    rng: &mut impl Rng,
) -> Complex64 {
    match &program.cliffs {
        CliffStore::OneWord(cliffs) => {
            if pauli.x.is_empty() {
                return Complex64::new(1.0, 0.0);
            }
            let (x, z, mag, phase) =
                backward_propagate_1w(&program.ops, cliffs, pauli.x[0], pauli.z[0], rng);
            pauli.x[0] = x;
            pauli.z[0] = z;
            phase_to_complex(mag, phase)
        }
        CliffStore::Wide(cliffs) => {
            let (mag, phase) = backward_propagate_wide(&program.ops, cliffs, pauli, rng);
            phase_to_complex(mag, phase)
        }
    }
}

#[cfg(test)]
pub(super) fn backward_propagate_coalesced_into(
    program: &SppProgram,
    observable: &PauliVec,
    pauli: &mut PauliVec,
    rng: &mut impl Rng,
) -> Complex64 {
    pauli.x.copy_from_slice(&observable.x);
    pauli.z.copy_from_slice(&observable.z);
    backward_propagate_in_place(program, pauli, rng)
}

#[cfg(test)]
pub(super) fn backward_propagate_coalesced(
    program: &SppProgram,
    observable: &PauliVec,
    rng: &mut impl Rng,
) -> (PauliVec, Complex64) {
    let mut pauli = observable.clone();
    let weight = backward_propagate_in_place(program, &mut pauli, rng);
    (pauli, weight)
}

/// Per-qubit `⟨Z_q⟩` estimates from a stochastic Pauli propagation run.
pub struct SppResult {
    pub expectations: Vec<f64>,
    pub std_errors: Vec<f64>,
    /// Samples drawn per qubit, not in total.
    pub num_samples: usize,
    /// Branching gates in the circuit: `T`, `Tdg`, `Rz`, `P`, `Rzz`, `Rx`, `Ry`
    /// and `PauliRot`.
    pub t_count: usize,
    /// Fraction of samples whose propagated Pauli was diagonal (contributed a
    /// nonzero value).
    pub nonzero_fraction: f64,
}

/// Running mean and unbiased sample variance by Welford's update, so the variance
/// does not cancel catastrophically when the mean sits near the sample values.
#[derive(Clone, Copy, Default)]
pub(crate) struct Welford {
    mean: f64,
    m2: f64,
    count: usize,
}

impl Welford {
    #[inline]
    pub(crate) fn push(&mut self, val: f64) {
        self.count += 1;
        let delta = val - self.mean;
        self.mean += delta / self.count as f64;
        self.m2 += delta * (val - self.mean);
    }

    pub(crate) fn mean(&self) -> f64 {
        self.mean
    }

    /// Sample variance with the `n - 1` denominator; zero below two samples.
    pub(crate) fn variance(&self) -> f64 {
        if self.count > 1 {
            self.m2 / (self.count - 1) as f64
        } else {
            0.0
        }
    }

    pub(crate) fn std_error(&self) -> f64 {
        (self.variance() / self.count.max(1) as f64).sqrt()
    }
}

#[inline(always)]
fn sample_value(mag: f64, phase: u8, diagonal: bool, nonzero: &mut usize) -> f64 {
    if mag.is_nan() {
        f64::NAN
    } else if diagonal {
        *nonzero += 1;
        match phase & 3 {
            0 => mag,
            2 => -mag,
            _ => 0.0,
        }
    } else {
        0.0
    }
}

#[inline(always)]
fn sample_value_from_state(
    x: &[u64],
    z: &[u64],
    mag: f64,
    phase: u8,
    state: &PauliInitialState,
    nonzero: &mut usize,
) -> f64 {
    if mag.is_nan() {
        return f64::NAN;
    }
    match state {
        PauliInitialState::Zero => sample_value(mag, phase, x.iter().all(|&w| w == 0), nonzero),
        PauliInitialState::ComputationalBasis(bits) => {
            if !x.iter().all(|&w| w == 0) {
                return 0.0;
            }
            *nonzero += 1;
            let mut parity = 0u32;
            for (&zw, &bw) in z.iter().zip(bits) {
                parity ^= (zw & bw).count_ones();
            }
            let effective_phase = phase.wrapping_add(((parity & 1) as u8) << 1);
            match effective_phase & 3 {
                0 => mag,
                2 => -mag,
                _ => 0.0,
            }
        }
        PauliInitialState::ProductBloch(_) => {
            let val = state.eval_hermitian(x, z);
            if val == 0.0 {
                return 0.0;
            }
            *nonzero += 1;
            let mut num_y = 0u32;
            for (&xw, &zw) in x.iter().zip(z) {
                num_y += (xw & zw).count_ones();
            }
            let herm_phase = phase.wrapping_sub((num_y & 3) as u8);
            match herm_phase & 3 {
                0 => mag * val,
                2 => -mag * val,
                _ => 0.0,
            }
        }
    }
}

/// Circuit validated and lowered once for repeated SPP observable queries.
struct PreparedSpp<'c> {
    circuit: Cow<'c, Circuit>,
    t_count: usize,
}

impl<'c> PreparedSpp<'c> {
    fn new(circuit: &'c Circuit, backend: &'static str) -> Result<Self> {
        let lowered = validate_and_lower(circuit, backend, is_spp_native)?;
        let t_count = count_branching_gates(lowered.as_ref());
        Ok(Self {
            circuit: lowered,
            t_count,
        })
    }

    fn eval_observable_from_state(
        &self,
        observable: &[PauliTerm],
        initial_state: &PauliInitialState,
        num_samples: usize,
        seed: u64,
    ) -> Result<SppObservableResult> {
        let circuit = self.circuit.as_ref();
        let n = circuit.num_qubits;
        initial_state.validate(n)?;
        let (obs, obs_coeff) = pauli_vec_from_terms(n, observable)?;
        let keep = inverse_light_cone(circuit, observable);
        let program = coalesce_cliffords_filtered(circuit, Some(&keep));
        let obs_phase: u8 = if obs_coeff.re == 1.0 {
            0
        } else if obs_coeff.im == 1.0 {
            1
        } else if obs_coeff.re == -1.0 {
            2
        } else {
            3
        };

        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut stats = Welford::default();
        let mut nonzero = 0usize;

        match &program.cliffs {
            CliffStore::OneWord(cliffs) => {
                let x0 = obs.x.first().copied().unwrap_or(0);
                let z0 = obs.z.first().copied().unwrap_or(0);
                if matches!(initial_state, PauliInitialState::Zero) {
                    for _ in 0..num_samples {
                        let (x, _, mag, phase) =
                            backward_propagate_1w(&program.ops, cliffs, x0, z0, &mut rng);
                        stats.push(sample_value(
                            mag,
                            phase.wrapping_add(obs_phase),
                            x == 0,
                            &mut nonzero,
                        ));
                    }
                } else {
                    for _ in 0..num_samples {
                        let (x, z, mag, phase) =
                            backward_propagate_1w(&program.ops, cliffs, x0, z0, &mut rng);
                        stats.push(sample_value_from_state(
                            &[x],
                            &[z],
                            mag,
                            phase.wrapping_add(obs_phase),
                            initial_state,
                            &mut nonzero,
                        ));
                    }
                }
            }
            CliffStore::Wide(cliffs) => {
                let mut pauli = PauliVec::new(obs.x.len());
                if matches!(initial_state, PauliInitialState::Zero) {
                    for _ in 0..num_samples {
                        pauli.x.copy_from_slice(&obs.x);
                        pauli.z.copy_from_slice(&obs.z);
                        let (mag, phase) =
                            backward_propagate_wide(&program.ops, cliffs, &mut pauli, &mut rng);
                        stats.push(sample_value(
                            mag,
                            phase.wrapping_add(obs_phase),
                            pauli.is_diagonal(),
                            &mut nonzero,
                        ));
                    }
                } else {
                    for _ in 0..num_samples {
                        pauli.x.copy_from_slice(&obs.x);
                        pauli.z.copy_from_slice(&obs.z);
                        let (mag, phase) =
                            backward_propagate_wide(&program.ops, cliffs, &mut pauli, &mut rng);
                        stats.push(sample_value_from_state(
                            &pauli.x,
                            &pauli.z,
                            mag,
                            phase.wrapping_add(obs_phase),
                            initial_state,
                            &mut nonzero,
                        ));
                    }
                }
            }
        }

        let nonzero_fraction = nonzero as f64 / num_samples.max(1) as f64;
        Ok(SppObservableResult {
            mean: stats.mean(),
            std_error: stats.std_error(),
            variance: stats.variance(),
            num_samples,
            nonzero_fraction,
            t_count: self.t_count,
        })
    }
}

fn estimate_qubit_expectation(
    program: &SppProgram,
    qubit: usize,
    num_samples: usize,
    seed: u64,
    pauli: &mut PauliVec,
) -> (f64, f64, usize) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut stats = Welford::default();
    let mut nonzero = 0usize;

    match &program.cliffs {
        CliffStore::OneWord(cliffs) => {
            let z0 = 1u64 << qubit;
            for _ in 0..num_samples {
                let (x, _, mag, phase) =
                    backward_propagate_1w(&program.ops, cliffs, 0, z0, &mut rng);
                stats.push(sample_value(mag, phase, x == 0, &mut nonzero));
            }
        }
        CliffStore::Wide(cliffs) => {
            let word = qubit / 64;
            let bit = 1u64 << (qubit % 64);
            for _ in 0..num_samples {
                pauli.x.fill(0);
                pauli.z.fill(0);
                pauli.z[word] = bit;
                let (mag, phase) = backward_propagate_wide(&program.ops, cliffs, pauli, &mut rng);
                stats.push(sample_value(mag, phase, pauli.is_diagonal(), &mut nonzero));
            }
        }
    }

    (stats.mean(), stats.std_error(), nonzero)
}

/// Result of running SPP on a joint Pauli observable.
#[derive(Debug, Clone)]
pub struct SppObservableResult {
    pub mean: f64,
    pub std_error: f64,
    /// Sample variance of the per-sample contributions, not of the mean.
    pub variance: f64,
    pub num_samples: usize,
    /// Fraction of samples whose propagated Pauli was diagonal.
    pub nonzero_fraction: f64,
    pub t_count: usize,
}

/// Estimate `⟨0^n| U† P U |0^n⟩` for joint Pauli observable `P` on a circuit
/// `U` of Clifford gates and Pauli rotations, via stochastic Pauli
/// propagation restricted to the observable's inverse light cone.
///
/// Each sample backward-propagates the observable through the in-cone circuit
/// (Clifford segments as coalesced gate runs, `Rz(theta)`, the two-qubit
/// `Rzz(theta)` and multi-qubit `PauliRot` strings via a stochastic Pauli branch
/// that records a complex weight; `Rx` and `Ry` lower to Clifford conjugation
/// around one `Rz` first). The contribution is `Re(weight)` when
/// the final Pauli is diagonal in `{I, Z}` (i.e. evaluates trivially on
/// `|0^n⟩`), else zero.
///
/// Sample variance grows with the product of `|cos θ| + |sin θ|` over the
/// in-support rotations, so it is largest at `θ = π/4` and vanishes as the
/// angles approach a Clifford multiple of `π/2`.
pub fn run_spp_observable(
    circuit: &Circuit,
    observable: &[PauliTerm],
    num_samples: usize,
    seed: u64,
) -> Result<SppObservableResult> {
    PreparedSpp::new(circuit, "SPP observable")?.eval_observable_from_state(
        observable,
        &PauliInitialState::Zero,
        num_samples,
        seed,
    )
}

/// Estimate `Tr(rho_0 U† P U)` via stochastic Pauli propagation from an arbitrary
/// product initial state.
pub fn run_spp_observable_from_state(
    circuit: &Circuit,
    observable: &[PauliTerm],
    initial_state: &PauliInitialState,
    num_samples: usize,
    seed: u64,
) -> Result<SppObservableResult> {
    PreparedSpp::new(circuit, "SPP observable")?.eval_observable_from_state(
        observable,
        initial_state,
        num_samples,
        seed,
    )
}

/// Evaluate multiple observables via SPP, hoisting circuit validation and lowering once
/// and parallelizing across observables with deterministic per-observable seeds.
pub(crate) fn run_spp_observables(
    circuit: &Circuit,
    observables: &[Vec<PauliTerm>],
    num_samples: usize,
    seed: u64,
) -> Result<Vec<SppObservableResult>> {
    let prepared = PreparedSpp::new(circuit, "SPP observable")?;
    #[cfg(feature = "parallel")]
    if observables.len() > 1 {
        use rayon::prelude::*;
        return observables
            .par_iter()
            .enumerate()
            .map(|(i, obs)| {
                prepared.eval_observable_from_state(
                    obs,
                    &PauliInitialState::Zero,
                    num_samples,
                    crate::rng::mix_seed(seed, i),
                )
            })
            .collect();
    }
    observables
        .iter()
        .enumerate()
        .map(|(i, obs)| {
            prepared.eval_observable_from_state(
                obs,
                &PauliInitialState::Zero,
                num_samples,
                crate::rng::mix_seed(seed, i),
            )
        })
        .collect()
}

/// Estimate `⟨Z_q⟩` for every qubit of a unitary circuit of Clifford gates and
/// Pauli rotations, via stochastic Pauli propagation.
///
/// Draws `num_samples` backward propagations per qubit; the cost scales with
/// samples and gate count, not `2^n`. See [`run_spp_observable`] for a single
/// joint observable.
///
/// # Examples
///
/// ```
/// use prism_q::{Circuit, Gate, run_spp};
///
/// let mut circuit = Circuit::new(2, 0);
/// circuit.add_gate(Gate::H, &[0]);
/// circuit.add_gate(Gate::T, &[0]);
/// circuit.add_gate(Gate::H, &[0]);
///
/// let result = run_spp(&circuit, 20_000, 42)?;
/// assert_eq!(result.t_count, 1);
/// // <Z0> = cos(pi/4); qubit 1 is untouched, so <Z1> = 1 exactly.
/// assert!((result.expectations[0] - std::f64::consts::FRAC_1_SQRT_2).abs() < 0.05);
/// assert!((result.expectations[1] - 1.0).abs() < 1e-12);
/// # Ok::<(), prism_q::PrismError>(())
/// ```
pub fn run_spp(circuit: &Circuit, num_samples: usize, seed: u64) -> Result<SppResult> {
    let lowered = validate_and_lower(circuit, "SPP", is_spp_native)?;
    let circuit = lowered.as_ref();
    let n = circuit.num_qubits;
    let num_words = n.div_ceil(64);
    let t_count = count_branching_gates(circuit);
    let use_per_qubit_cone = n > 1 && num_samples >= 64;
    let shared_ops = (!use_per_qubit_cone).then(|| coalesce_cliffords(circuit));

    let eval_qubit = |q: usize, pauli: &mut PauliVec| -> (f64, f64, usize) {
        if let Some(ref ops) = shared_ops {
            estimate_qubit_expectation(ops, q, num_samples, crate::rng::mix_seed(seed, q), pauli)
        } else {
            let keep = inverse_light_cone(circuit, &[PauliTerm::z(q)]);
            let ops = coalesce_cliffords_filtered(circuit, Some(&keep));
            estimate_qubit_expectation(&ops, q, num_samples, crate::rng::mix_seed(seed, q), pauli)
        }
    };

    #[cfg(feature = "parallel")]
    let results: Vec<(f64, f64, usize)> = {
        use rayon::prelude::*;
        (0..n)
            .into_par_iter()
            .map_init(|| PauliVec::new(num_words), |pauli, q| eval_qubit(q, pauli))
            .collect()
    };

    #[cfg(not(feature = "parallel"))]
    let results: Vec<(f64, f64, usize)> = {
        let mut pauli = PauliVec::new(num_words);
        (0..n).map(|q| eval_qubit(q, &mut pauli)).collect()
    };

    let mut expectations = Vec::with_capacity(n);
    let mut std_errors = Vec::with_capacity(n);
    let mut total_nonzero = 0usize;

    for (mean, std_error, nonzero) in &results {
        expectations.push(*mean);
        std_errors.push(*std_error);
        total_nonzero += nonzero;
    }

    let nonzero_fraction = total_nonzero as f64 / (n * num_samples).max(1) as f64;

    Ok(SppResult {
        expectations,
        std_errors,
        num_samples,
        t_count,
        nonzero_fraction,
    })
}
