//! Commutation-aware Clifford-frame Pauli-gadget folding for Clifford+T and
//! Clifford+Pauli-rotation circuits.

use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};

use crate::backend::camps::prefix::{SignedCliffordPrefix, SignedPauli};
use crate::circuit::{Circuit, Instruction};
use crate::error::{PrismError, Result};
use crate::gates::Gate;
use crate::sim::unified_pauli::PauliAxis;

/// Tolerance in radians for snapping a merged rotation angle to a Clifford multiple of pi/2.
const CLIFFORD_ANGLE_TOL: f64 = 1e-12;

/// One Pauli rotation `exp(-i * (angle / 2) * pauli)` in the Clifford frame.
///
/// `pauli` is unsigned (`phase4 == 0`) immediately after folding; downstream
/// disentanglers may flip `phase4` to `2`. `angle` is the full rotation angle in
/// radians (`T` carries `pi/4`, half-angle `pi/8`), normalized into `(-pi/2, pi/2)`.
#[derive(Clone, Debug)]
pub(crate) struct PauliGadget {
    pub(crate) pauli: SignedPauli,
    pub(crate) angle: f64,
}

impl PauliGadget {
    #[inline]
    pub(crate) fn half_angle(&self) -> f64 {
        0.5 * self.angle
    }
}

/// Circuit compiled into a trailing Clifford tableau over a reduced sequence of Pauli
/// gadgets: `prefix * (prod_{j=M-1..=0} exp(-i * (angle_j / 2) * P_j)) |0...0>`.
#[derive(Clone, Debug)]
pub(crate) struct FoldedCliffordFrame {
    pub(crate) prefix: SignedCliffordPrefix,
    pub(crate) gadgets: Vec<PauliGadget>,
    pub(crate) measures: Vec<(usize, usize)>,
    #[cfg(test)]
    pub(crate) original_rotations: usize,
    #[cfg(test)]
    pub(crate) merged_count: usize,
    #[cfg(test)]
    pub(crate) clifford_absorbed_count: usize,
    #[cfg(test)]
    pub(crate) zero_eliminated_count: usize,
}

enum AngleClass {
    Identity,
    Clifford(u8),
    NonClifford { angle: f64, absorb_pauli: bool },
}

/// Classify a full rotation angle modulo `2*pi`, snapping multiples of `pi/2` within
/// [`CLIFFORD_ANGLE_TOL`] and folding angles past `pi/2` by a Pauli `pi` factor into
/// `(-pi/2, pi/2)`.
#[inline]
fn classify_angle(angle: f64) -> AngleClass {
    let mut a = angle.rem_euclid(TAU);
    if a > PI {
        a -= TAU;
    }
    let q = (a / FRAC_PI_2).round();
    if (a - q * FRAC_PI_2).abs() <= CLIFFORD_ANGLE_TOL {
        return match (q as i64).rem_euclid(4) as u8 {
            0 => AngleClass::Identity,
            k @ (1..=3) => AngleClass::Clifford(k),
            _ => unreachable!(),
        };
    }
    if a > FRAC_PI_2 {
        AngleClass::NonClifford {
            angle: a - PI,
            absorb_pauli: true,
        }
    } else if a < -FRAC_PI_2 {
        AngleClass::NonClifford {
            angle: a + PI,
            absorb_pauli: true,
        }
    } else {
        AngleClass::NonClifford {
            angle: a,
            absorb_pauli: false,
        }
    }
}

/// Contiguous storage for Pauli gadgets during the folding scan, avoiding per-gadget
/// heap allocations in the backward commutation search.
struct GadgetTable {
    num_words: usize,
    x: Vec<u64>,
    z: Vec<u64>,
    angles: Vec<f64>,
}

enum ScanOutcome {
    Matched(usize),
    Blocked,
    ReachedZeroBoundary,
}

impl GadgetTable {
    fn new(num_words: usize) -> Self {
        Self {
            num_words,
            x: Vec::new(),
            z: Vec::new(),
            angles: Vec::new(),
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.angles.len()
    }

    #[inline]
    fn push(&mut self, p: &SignedPauli, angle: f64) {
        self.x.extend_from_slice(&p.x);
        self.z.extend_from_slice(&p.z);
        self.angles.push(angle);
    }

    #[inline]
    fn remove(&mut self, idx: usize) {
        if self.num_words == 1 {
            self.x.remove(idx);
            self.z.remove(idx);
        } else {
            let start = idx * self.num_words;
            let end = start + self.num_words;
            self.x.drain(start..end);
            self.z.drain(start..end);
        }
        self.angles.remove(idx);
    }

    /// Walk backward from the most recent gadget, stopping on an identical Pauli axis
    /// (mergeable) or on the first anticommuting gadget (barrier).
    #[inline]
    fn scan_backward(&self, p: &SignedPauli) -> ScanOutcome {
        let len = self.len();
        if self.num_words == 1 {
            let (px, pz) = (p.x[0], p.z[0]);
            for idx in (0..len).rev() {
                let (gx, gz) = (self.x[idx], self.z[idx]);
                if gx == px && gz == pz {
                    return ScanOutcome::Matched(idx);
                }
                if ((gx & pz) ^ (gz & px)).count_ones() & 1 == 1 {
                    return ScanOutcome::Blocked;
                }
            }
            return ScanOutcome::ReachedZeroBoundary;
        }
        let nw = self.num_words;
        for idx in (0..len).rev() {
            let base = idx * nw;
            let gx = &self.x[base..base + nw];
            let gz = &self.z[base..base + nw];
            if gx == p.x.as_slice() && gz == p.z.as_slice() {
                return ScanOutcome::Matched(idx);
            }
            let mut parity = 0u64;
            for w in 0..nw {
                parity ^= (gx[w] & p.z[w]) ^ (gz[w] & p.x[w]);
            }
            if (parity.count_ones() & 1) == 1 {
                return ScanOutcome::Blocked;
            }
        }
        ScanOutcome::ReachedZeroBoundary
    }

    fn into_gadgets(self) -> Vec<PauliGadget> {
        let nw = self.num_words;
        let len = self.angles.len();
        let mut out = Vec::with_capacity(len);
        for (idx, angle) in self.angles.into_iter().enumerate() {
            let base = idx * nw;
            out.push(PauliGadget {
                pauli: SignedPauli {
                    x: self.x[base..base + nw].to_vec(),
                    z: self.z[base..base + nw].to_vec(),
                    phase4: 0,
                },
                angle,
            });
        }
        out
    }
}

impl FoldedCliffordFrame {
    /// Compile a Clifford+Pauli-rotation `circuit` into a Clifford frame and apply
    /// commutation-aware Pauli-gadget merging, Clifford quarter-turn absorption, and
    /// right-boundary `|0>` Z-only elimination.
    #[cfg(test)]
    pub(crate) fn fold(circuit: &Circuit) -> Result<Self> {
        Self::fold_inner(circuit, true)
    }

    /// Like [`Self::fold`], restricted to lowered Clifford+T (`T`/`Tdg`) circuits so
    /// every surviving gadget stays on the `±pi/4` grid required by `WalshReadout`.
    pub(crate) fn fold_clifford_t(circuit: &Circuit) -> Result<Self> {
        Self::fold_inner(circuit, false)
    }

    fn fold_inner(circuit: &Circuit, allow_general_rotations: bool) -> Result<Self> {
        let num_words = circuit.num_qubits.div_ceil(64).max(1);
        let mut prefix = SignedCliffordPrefix::identity(circuit.num_qubits);
        let mut table = GadgetTable::new(num_words);
        let mut measures = Vec::new();
        let mut scratch = SignedPauli {
            x: vec![0u64; num_words],
            z: vec![0u64; num_words],
            phase4: 0,
        };
        #[cfg(test)]
        let mut stats = FoldStats::default();

        for inst in &circuit.instructions {
            match inst {
                Instruction::Gate { gate, targets } => {
                    let rot_angle = match gate {
                        Gate::T => {
                            copy_row(&mut scratch, &prefix.inv_z[targets[0]]);
                            Some(FRAC_PI_4)
                        }
                        Gate::Tdg => {
                            copy_row(&mut scratch, &prefix.inv_z[targets[0]]);
                            Some(-FRAC_PI_4)
                        }
                        Gate::Rz(theta) | Gate::P(theta) if allow_general_rotations => {
                            copy_row(&mut scratch, &prefix.inv_z[targets[0]]);
                            Some(*theta)
                        }
                        Gate::Rx(theta) if allow_general_rotations => {
                            copy_row(&mut scratch, &prefix.inv_x[targets[0]]);
                            Some(*theta)
                        }
                        Gate::Ry(theta) if allow_general_rotations => {
                            scratch = prefix.conjugate_y(targets[0]);
                            Some(*theta)
                        }
                        Gate::Rzz(theta) if allow_general_rotations => {
                            scratch =
                                prefix.conjugate_pauli_axes(targets, &[PauliAxis::Z, PauliAxis::Z]);
                            Some(*theta)
                        }
                        Gate::PauliRot(data) if allow_general_rotations => {
                            scratch = prefix.conjugate_pauli_axes(targets, data.axes());
                            Some(data.theta())
                        }
                        Gate::Id
                        | Gate::X
                        | Gate::Y
                        | Gate::Z
                        | Gate::H
                        | Gate::S
                        | Gate::Sdg
                        | Gate::SX
                        | Gate::SXdg
                        | Gate::Rx(_)
                        | Gate::Ry(_)
                        | Gate::Rz(_)
                        | Gate::P(_)
                        | Gate::Rzz(_)
                        | Gate::Cx
                        | Gate::Cz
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
                        | Gate::Unitary(_) => None,
                    };
                    if let Some(angle) = rot_angle {
                        #[cfg(test)]
                        {
                            stats.original_rotations += 1;
                        }
                        insert_rotation(
                            &mut prefix,
                            &mut table,
                            &mut scratch,
                            angle,
                            #[cfg(test)]
                            &mut stats,
                        );
                    } else {
                        prefix.apply_state_gate(gate, targets).map_err(|_| {
                            PrismError::BackendUnsupported {
                                backend: "stabilizer_rank".into(),
                                operation: format!(
                                    "gate `{}` in the Clifford register",
                                    gate.name()
                                ),
                            }
                        })?;
                    }
                }
                Instruction::Measure {
                    qubit,
                    classical_bit,
                } => measures.push((*qubit, *classical_bit)),
                Instruction::Barrier { .. } => {}
                _ => {
                    return Err(PrismError::IncompatibleBackend {
                        backend: "stabilizer_rank".into(),
                        reason: "the Clifford register samples terminal measurements of a unitary \
                                 circuit"
                            .into(),
                    });
                }
            }
        }

        Ok(Self {
            prefix,
            gadgets: table.into_gadgets(),
            measures,
            #[cfg(test)]
            original_rotations: stats.original_rotations,
            #[cfg(test)]
            merged_count: stats.merged_count,
            #[cfg(test)]
            clifford_absorbed_count: stats.clifford_absorbed_count,
            #[cfg(test)]
            zero_eliminated_count: stats.zero_eliminated_count,
        })
    }
}

#[cfg(test)]
#[derive(Default)]
struct FoldStats {
    original_rotations: usize,
    merged_count: usize,
    clifford_absorbed_count: usize,
    zero_eliminated_count: usize,
}

#[inline]
fn copy_row(dst: &mut SignedPauli, src: &SignedPauli) {
    dst.x.copy_from_slice(&src.x);
    dst.z.copy_from_slice(&src.z);
    dst.phase4 = src.phase4;
}

fn insert_rotation(
    prefix: &mut SignedCliffordPrefix,
    table: &mut GadgetTable,
    pauli: &mut SignedPauli,
    mut angle: f64,
    #[cfg(test)] stats: &mut FoldStats,
) {
    debug_assert_eq!(pauli.phase4 & 1, 0, "Hermitian Pauli keeps a real sign");
    if pauli.phase4 == 2 {
        angle = -angle;
        pauli.phase4 = 0;
    }
    if pauli.is_identity() {
        return;
    }
    match classify_angle(angle) {
        AngleClass::Identity => return,
        AngleClass::Clifford(k) => {
            prefix.fold_right_pauli_clifford(pauli, k);
            #[cfg(test)]
            {
                stats.clifford_absorbed_count += 1;
            }
            return;
        }
        AngleClass::NonClifford {
            angle: norm_angle,
            absorb_pauli,
        } => {
            if absorb_pauli {
                prefix.fold_right_pauli_clifford(pauli, 2);
            }
            angle = norm_angle;
        }
    }

    match table.scan_backward(pauli) {
        ScanOutcome::Matched(idx) => {
            #[cfg(test)]
            {
                stats.merged_count += 1;
            }
            let combined = table.angles[idx] + angle;
            match classify_angle(combined) {
                AngleClass::Identity => {
                    table.remove(idx);
                }
                AngleClass::Clifford(k) => {
                    prefix.fold_right_pauli_clifford(pauli, k);
                    table.remove(idx);
                    #[cfg(test)]
                    {
                        stats.clifford_absorbed_count += 1;
                    }
                }
                AngleClass::NonClifford {
                    angle: norm_angle,
                    absorb_pauli,
                } => {
                    if absorb_pauli {
                        prefix.fold_right_pauli_clifford(pauli, 2);
                    }
                    table.angles[idx] = norm_angle;
                }
            }
        }
        ScanOutcome::ReachedZeroBoundary => {
            if pauli.is_z_only() {
                #[cfg(test)]
                {
                    stats.zero_eliminated_count += 1;
                }
                return;
            }
            table.push(pauli, angle);
        }
        ScanOutcome::Blocked => {
            table.push(pauli, angle);
        }
    }
}

#[cfg(test)]
mod tests;
