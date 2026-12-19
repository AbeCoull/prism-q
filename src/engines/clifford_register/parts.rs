//! Exact Pauli expectation values of a unitary Clifford+T circuit as a product over the
//! parts of its register in the product gauge, the sets of qubits excess rotations link.

use num_complex::Complex64;

use super::{
    CliffordRegister, MAX_REGISTER_QUBITS, RegisterPauli, apply_rotation, bit, dense_value, find,
    fold_anchor_rest, groups, join, kron_anchors, mul_rows,
};
use crate::backend::camps::prefix::SignedPauli;
use crate::circuit::Circuit;
use crate::engines::pauli_folding::FoldedCliffordFrame;
use crate::engines::unified_pauli::propagate_register_rotations;
use crate::error::Result;
use crate::pauli::{PauliAxis, PauliTerm};

/// Most register qubits the gauge holds, one bit of a word each.
const MAX_GAUGE_QUBITS: usize = 64;

/// Most excess rotations a part propagates an observable through: at most `2^20` terms,
/// the SPD term ceiling.
const MAX_PROPAGATED_EXCESS: usize = 20;

/// Register amplitude updates one propagated term costs per rotation it passes.
/// No bench row brackets this yet.
const PROPAGATED_TERM_AMPLITUDES: f64 = 16.0;

/// The state `C (|0> ⊗ E (⊗_b α_b))` of a unitary Clifford+T circuit. A T gate whose axis
/// flips a qubit in `|0>` anchors it as register bit `b` in the one-qubit state `α_b`, with
/// the rest of the axis on register qubits folded into `C`; every other T gate is an excess rotation in `E`,
/// applied in circuit order.
pub(crate) struct ProductGauge {
    pub(crate) register: CliffordRegister,
    /// `[<0|α_b>, <1|α_b>]` per register bit.
    pub(crate) anchors: Vec<[Complex64; 2]>,
    /// `(R, θ)` for each excess rotation `exp(-i θ R)`, `R` over register bits.
    pub(crate) excess: Vec<(RegisterPauli, f64)>,
}

impl ProductGauge {
    /// `None` past 64 register qubits or on a gate the prefix does not hold. Measurements
    /// and barriers are skipped. Accepts arbitrary-angle Pauli rotations and decomposable
    /// two-control `Mcu` gates (CCX, CCZ, CCY, CCPhase).
    pub(super) fn build(circuit: &Circuit) -> Option<Self> {
        Self::walk_general(circuit, MAX_GAUGE_QUBITS, MAX_GAUGE_QUBITS, &mut Vec::new())
            .ok()
            .flatten()
    }

    /// Walk a lowered Clifford+T `circuit` into the gauge, pushing its measurements onto
    /// `measures`. `None` at the anchor past `max_anchors`, at most 64, or at the T gate
    /// whose excess rotation links a unit of register qubits wider than `max_unit`; units
    /// only grow.
    pub(crate) fn walk(
        circuit: &Circuit,
        max_anchors: usize,
        max_unit: usize,
        measures: &mut Vec<(usize, usize)>,
    ) -> Result<Option<Self>> {
        let folded = FoldedCliffordFrame::fold_clifford_t(circuit)?;
        Ok(Self::from_folded(folded, max_anchors, max_unit, measures))
    }

    /// Like [`Self::walk`], accepting arbitrary-angle Pauli rotations and decomposable
    /// two-control `Mcu` gates (CCX, CCZ, CCY, CCPhase) where `WalshReadout` is not
    /// required.
    pub(crate) fn walk_general(
        circuit: &Circuit,
        max_anchors: usize,
        max_unit: usize,
        measures: &mut Vec<(usize, usize)>,
    ) -> Result<Option<Self>> {
        let folded = FoldedCliffordFrame::fold(circuit)?;
        Ok(Self::from_folded(folded, max_anchors, max_unit, measures))
    }

    fn from_folded(
        mut folded: FoldedCliffordFrame,
        max_anchors: usize,
        max_unit: usize,
        measures: &mut Vec<(usize, usize)>,
    ) -> Option<Self> {
        debug_assert!(max_anchors <= MAX_GAUGE_QUBITS);
        let num_qubits = folded.prefix.num_qubits();
        measures.extend(folded.measures);
        let mut register = CliffordRegister::from_prefix(folded.prefix);
        let mut anchors = Vec::new();
        let mut excess = Vec::new();
        let mut unit_parent: Vec<usize> = Vec::new();
        let mut unit_width: Vec<usize> = Vec::new();
        for m in 0..folded.gadgets.len() {
            let slice = &mut folded.gadgets[m..];
            let theta = slice[0].half_angle();
            let admitted = register.admit_gadget(slice, max_anchors)?;
            let Some(anchor) = admitted else {
                let axis = register.restrict(&slice[0].pauli);
                let mask = axis.x | axis.z;
                if mask == 0 {
                    continue;
                }
                let first = find(&mut unit_parent, mask.trailing_zeros() as usize);
                let mut rest = mask & (mask - 1);
                while rest != 0 {
                    let root = find(&mut unit_parent, rest.trailing_zeros() as usize);
                    rest &= rest - 1;
                    if root != first {
                        unit_parent[root] = first;
                        unit_width[first] += unit_width[root];
                    }
                }
                if unit_width[first] > max_unit {
                    return None;
                }
                excess.push((axis, theta));
                continue;
            };
            let width = register.width - 1;
            unit_parent.push(width);
            unit_width.push(1);
            fold_anchor_rest(&mut register.prefix, slice, &register.slot, anchor);
            let axis = &slice[0].pauli;
            debug_assert!((0..num_qubits).all(|j| {
                j == anchor || !bit(&axis.x, j) && (register.slot[j].is_none() || !bit(&axis.z, j))
            }));
            let angle = if axis.phase4 == 2 { -theta } else { theta };
            let (sin, cos) = angle.sin_cos();
            let one = if bit(&axis.z, anchor) {
                Complex64::new(sin, 0.0)
            } else {
                Complex64::new(0.0, -sin)
            };
            anchors.push([Complex64::new(cos, 0.0), one]);
        }
        Some(Self {
            register,
            anchors,
            excess,
        })
    }

    /// `C† P C` restricted to the register, or `None` when it flips a qubit held in `|0>`,
    /// where `<P>` is zero.
    fn pull(&self, observable: &[PauliTerm]) -> Option<RegisterPauli> {
        let prefix = &self.register.prefix;
        let words = prefix.num_qubits().div_ceil(64).max(1);
        let mut pulled = SignedPauli {
            x: vec![0; words],
            z: vec![0; words],
            phase4: 0,
        };
        for term in observable {
            let (x, z) = (&prefix.inv_x[term.qubit], &prefix.inv_z[term.qubit]);
            match term.axis {
                PauliAxis::X => mul_rows(&mut pulled, x),
                PauliAxis::Z => mul_rows(&mut pulled, z),
                PauliAxis::Y => {
                    mul_rows(&mut pulled, x);
                    mul_rows(&mut pulled, z);
                    pulled.phase4 = (pulled.phase4 + 1) & 3;
                }
            }
        }
        let slot = &self.register.slot;
        if (0..slot.len()).any(|q| slot[q].is_none() && bit(&pulled.x, q)) {
            return None;
        }
        Some(self.register.restrict(&pulled))
    }

    /// Amplitudes of the part on the register bits of `mask`, lowest bit first.
    pub(super) fn part_state(&self, mask: u64, excess: &[usize]) -> Vec<Complex64> {
        let mut selected = Vec::with_capacity(mask.count_ones() as usize);
        let mut rest = mask;
        while rest != 0 {
            selected.push(self.anchors[rest.trailing_zeros() as usize]);
            rest &= rest - 1;
        }
        let mut amps = kron_anchors(&selected);
        for &i in excess {
            let (p, theta) = self.excess[i];
            let local = RegisterPauli {
                x: compress(p.x, mask),
                z: compress(p.z, mask),
                phase4: p.phase4,
            };
            apply_rotation(&mut amps, local, theta);
        }
        amps
    }
}

/// Bits of `word` at the set bits of `mask`, packed from bit 0 up.
pub(super) fn compress(word: u64, mask: u64) -> u64 {
    let mut packed = 0;
    let mut rest = mask;
    let mut i = 0;
    while rest != 0 {
        packed |= ((word >> rest.trailing_zeros()) & 1) << i;
        rest &= rest - 1;
        i += 1;
    }
    packed
}

enum Engine {
    /// No excess rotation: one qubit, read off its Bloch vector.
    Product,
    /// Amplitudes on the part's bits, built once before the first read.
    Dense(Vec<Complex64>),
    /// Each observable propagated backward through the part's excess rotations, then
    /// read off the Bloch vectors.
    Propagate,
}

struct Part {
    mask: u64,
    /// Indices into [`ProductGauge::excess`], in circuit order.
    excess: Vec<usize>,
    engine: Engine,
}

/// Pauli expectation values on a Clifford+T circuit, planned on its product-gauge
/// register. Each observable pulled through the Clifford is a sign times a product over
/// the parts it touches, and each part takes its cheaper exact engine.
pub(crate) struct RegisterExpectations {
    gauge: ProductGauge,
    /// `[<X>, <Y>, <Z>]` per register bit.
    bloch: Vec<[f64; 3]>,
    parts: Vec<Part>,
    pulled: Vec<Option<RegisterPauli>>,
    work: f64,
}

impl RegisterExpectations {
    /// `None` past 64 register qubits, or when a part an observable touches is both wider
    /// than [`MAX_REGISTER_QUBITS`] and holds more than [`MAX_PROPAGATED_EXCESS`] excess
    /// rotations. `circuit` must be unitary and lowered to Clifford+T.
    pub(crate) fn plan(circuit: &Circuit, observables: &[Vec<PauliTerm>]) -> Option<Self> {
        Self::plan_with(
            circuit,
            observables,
            MAX_REGISTER_QUBITS,
            MAX_PROPAGATED_EXCESS,
        )
    }

    fn plan_with(
        circuit: &Circuit,
        observables: &[Vec<PauliTerm>],
        max_dense_width: usize,
        max_excess: usize,
    ) -> Option<Self> {
        let gauge = ProductGauge::build(circuit)?;
        let mut parent: Vec<usize> = (0..gauge.register.width).collect();
        for (p, _) in &gauge.excess {
            join(&mut parent, p.x | p.z);
        }
        let mut parts: Vec<Part> = groups(&mut parent)
            .into_iter()
            .map(|mask| Part {
                mask,
                excess: Vec::new(),
                engine: Engine::Product,
            })
            .collect();
        for (i, (p, _)) in gauge.excess.iter().enumerate() {
            parts
                .iter_mut()
                .find(|part| part.mask & (p.x | p.z) != 0)
                .expect("an excess rotation lies inside one part")
                .excess
                .push(i);
        }
        let pulled: Vec<Option<RegisterPauli>> =
            observables.iter().map(|o| gauge.pull(o)).collect();

        let mut work = 0.0;
        for part in parts.iter_mut().filter(|part| !part.excess.is_empty()) {
            let uses = pulled
                .iter()
                .flatten()
                .filter(|q| (q.x | q.z) & part.mask != 0)
                .count();
            if uses == 0 {
                continue;
            }
            let width = part.mask.count_ones() as usize;
            let excess = part.excess.len();
            let dense = (width <= max_dense_width)
                .then(|| (excess + 1 + uses) as f64 * (1u64 << width) as f64);
            let propagate = (excess <= max_excess)
                .then(|| uses as f64 * PROPAGATED_TERM_AMPLITUDES * (1u64 << excess) as f64);
            let (engine, cost) = match (dense, propagate) {
                (Some(d), Some(p)) if p < d => (Engine::Propagate, p),
                (Some(d), _) => (Engine::Dense(Vec::new()), d),
                (None, Some(p)) => (Engine::Propagate, p),
                (None, None) => return None,
            };
            part.engine = engine;
            work += cost;
        }
        let bloch = gauge
            .anchors
            .iter()
            .map(|&[a, b]| {
                let ab = a.conj() * b;
                [2.0 * ab.re, 2.0 * ab.im, a.norm_sqr() - b.norm_sqr()]
            })
            .collect();
        Some(Self {
            gauge,
            bloch,
            parts,
            pulled,
            work,
        })
    }

    /// Register amplitude updates the evaluation costs, the tableau excluded.
    pub(crate) fn work(&self) -> f64 {
        self.work
    }

    pub(crate) fn values(mut self) -> Vec<f64> {
        for part in &mut self.parts {
            if let Engine::Dense(amps) = &mut part.engine {
                *amps = self.gauge.part_state(part.mask, &part.excess);
            }
        }
        self.pulled
            .iter()
            .map(|pulled| {
                let Some(q) = pulled else {
                    return 0.0;
                };
                debug_assert!(
                    q.phase4 & 1 == 0,
                    "a Hermitian observable keeps a real sign"
                );
                let support = q.x | q.z;
                let sign = if q.phase4 == 2 { -1.0 } else { 1.0 };
                self.parts
                    .iter()
                    .filter(|part| part.mask & support != 0)
                    .fold(sign, |value, part| value * self.factor(part, q))
            })
            .collect()
    }

    /// `<φ_c| Q_c |φ_c>` for the letters of `q` on `part`.
    fn factor(&self, part: &Part, q: &RegisterPauli) -> f64 {
        let (x, z) = (q.x & part.mask, q.z & part.mask);
        match &part.engine {
            Engine::Product => bloch_value(&self.bloch, x, z),
            Engine::Dense(amps) => dense_value(
                amps,
                compress(x, part.mask) as usize,
                compress(z, part.mask) as usize,
            ),
            Engine::Propagate => {
                let rotations = part.excess.iter().map(|&i| {
                    let (p, theta) = self.gauge.excess[i];
                    (p.x, p.z, p.phase4, theta)
                });
                propagate_register_rotations(x, z, rotations)
                    .into_iter()
                    .map(|(tx, tz, coeff)| coeff.re * bloch_value(&self.bloch, tx, tz))
                    .sum()
            }
        }
    }
}

/// `<⊗_b α_b| (x, z) |⊗_b α_b>` for a letter string with no phase.
fn bloch_value(bloch: &[[f64; 3]], x: u64, z: u64) -> f64 {
    let mut value = 1.0;
    let mut rest = x | z;
    while rest != 0 {
        let b = rest.trailing_zeros() as usize;
        rest &= rest - 1;
        let letter = match ((x >> b) & 1, (z >> b) & 1) {
            (1, 0) => 0,
            (1, _) => 1,
            _ => 2,
        };
        value *= bloch[b][letter];
    }
    value
}

#[cfg(test)]
#[path = "parts_tests.rs"]
mod tests;

#[cfg(any(kani, test))]
#[path = "algebra_proofs.rs"]
mod algebra_proofs;
