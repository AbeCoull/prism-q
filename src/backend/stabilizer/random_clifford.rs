//! Exact O(n^2) Haar-uniform random Clifford sampler (Bravyi-Maslov Bruhat form).
//!
//! Implements Theorem 1 and Algorithm 1 of Bravyi & Maslov (arXiv:2003.09412),
//! factoring every n-qubit Clifford unitary (up to global phase) uniquely as
//! `U = P * F_1(Gamma_1, Delta_1) * S(pi) * H(h) * F_2(Gamma_2, Delta_2)`.

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use smallvec::smallvec;

use super::StabilizerBackend;
use crate::backend::Backend;
use crate::circuit::Instruction;
pub(crate) use crate::circuits::CliffordSpec;
use crate::circuits::permutation_swaps;
pub use crate::circuits::random_clifford_circuit;
use crate::gates::Gate;
use crate::limits::ResolvedLimits;

impl CliffordSpec {
    /// Construct the inverted snapshot stabilizer state `U^dagger |b>` directly
    /// into `stab` (reusing its allocations), where `outcome_bits` holds the
    /// `n`-bit computational outcome `b`.
    pub(crate) fn build_inverted_snapshot_into(
        &self,
        outcome_bits: &[u64],
        stab: &mut StabilizerBackend,
        inst_scratch: &mut Vec<Instruction>,
    ) {
        let n = self.n;
        stab.init(n, 0).expect("stabilizer init");
        inst_scratch.clear();
        for q in 0..n {
            let word = q >> 6;
            let mask = 1u64 << (q & 63);
            let b = (outcome_bits[word] & mask) != 0;
            let px = (self.pauli_x[word] & mask) != 0;
            // Applying P to |b> flips bit q iff px == 1 (Z phase is global on |b>).
            if b ^ px {
                inst_scratch.push(Instruction::Gate {
                    gate: Gate::X,
                    targets: smallvec![q],
                });
            }
        }
        Self::push_f_layer_inverse(n, &self.gamma1, &self.delta1, inst_scratch);
        let swaps = permutation_swaps(&self.perm);
        for &(a, b) in swaps.iter().rev() {
            inst_scratch.push(Instruction::Gate {
                gate: Gate::Swap,
                targets: smallvec![a, b],
            });
        }
        for j in 0..n {
            if self.h[j] {
                inst_scratch.push(Instruction::Gate {
                    gate: Gate::H,
                    targets: smallvec![j],
                });
            }
        }
        Self::push_f_layer_inverse(n, &self.gamma2, &self.delta2, inst_scratch);
        stab.apply_instructions(inst_scratch)
            .expect("Clifford inverse apply");
    }
}

/// Sample an exact Haar-uniform `n`-qubit Clifford directly as a
/// [`StabilizerBackend`] tableau representing `U |0...0>` (with destabilizers
/// holding `U X_j U^dagger` and stabilizers holding `U Z_j U^dagger`).
pub fn random_clifford_tableau(num_qubits: usize, seed: u64) -> StabilizerBackend {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let spec = CliffordSpec::sample(num_qubits, &mut rng);
    let mut stab = StabilizerBackend::with_limits(seed, &ResolvedLimits::process_default());
    stab.init(num_qubits, 0).expect("stabilizer init");
    let mut insts = Vec::with_capacity(2 * num_qubits * num_qubits + 3 * num_qubits);
    spec.push_instructions(&mut insts);
    stab.apply_instructions(&insts)
        .expect("random Clifford tableau apply");
    stab
}
