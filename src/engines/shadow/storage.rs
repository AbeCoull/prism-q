//! Compact bit-packed storage for classical shadow snapshots.

use std::sync::OnceLock;

use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

#[cfg(feature = "parallel")]
use crate::backend::sampling::MIN_SHOTS_FOR_PAR;
use crate::backend::sampling::sample_in_shot_blocks;
use crate::backend::stabilizer::StabilizerBackend;
use crate::backend::stabilizer::random_clifford::CliffordSpec;
use crate::engines::compiled::PackedShots;
use crate::limits::ResolvedLimits;
use crate::pauli::PauliAxis;

/// Basis-selection schedule behind a local Pauli shadow.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PauliSchedule {
    Uniform,
    Derandomized,
}

/// Bit-packed local Pauli bases and measurement outcomes.
///
/// Each snapshot occupies `n_words = ceil(n / 64)` words in three `ShotMajor`
/// planes: `basis_x` and `basis_z` encode `X = (1, 0)`, `Y = (1, 1)`, `Z = (0, 1)`
/// (2 bits/qubit total), and `outcomes` stores 1 bit/qubit aligned with
/// [`PackedShots`].
#[derive(Debug, Clone)]
pub(crate) struct LocalPauliData {
    pub(crate) n_words: usize,
    pub(crate) basis_x: Vec<u64>,
    pub(crate) basis_z: Vec<u64>,
    pub(crate) outcomes: PackedShots,
    pub(crate) schedule: PauliSchedule,
}

impl LocalPauliData {
    #[inline(always)]
    pub(crate) fn basis_at(&self, snapshot: usize, qubit: usize) -> PauliAxis {
        let base = snapshot * self.n_words + (qubit >> 6);
        let mask = 1u64 << (qubit & 63);
        let x = (self.basis_x[base] & mask) != 0;
        let z = (self.basis_z[base] & mask) != 0;
        match (x, z) {
            (true, false) => PauliAxis::X,
            (true, true) => PauliAxis::Y,
            _ => PauliAxis::Z,
        }
    }

    #[inline(always)]
    pub(crate) fn outcome_at(&self, snapshot: usize, qubit: usize) -> bool {
        self.outcomes.get_bit(snapshot, qubit)
    }

    #[inline(always)]
    pub(crate) fn snapshot_words(&self, snapshot: usize) -> (&[u64], &[u64], &[u64]) {
        let start = snapshot * self.n_words;
        let end = start + self.n_words;
        (
            &self.basis_x[start..end],
            &self.basis_z[start..end],
            self.outcomes.shot_words(snapshot),
        )
    }
}

/// Compact bit-packed Aaronson-Gottesman tableau representing `U_i^dagger |b_i>`.
#[derive(Debug, Clone)]
pub(crate) struct CompactTableau {
    pub(crate) xz: Vec<u64>,
    pub(crate) phase: Vec<bool>,
}

/// Compact storage for global Clifford snapshots: deterministic per-snapshot
/// Clifford seed (`base_seed`), bit-packed `n`-bit outcomes, and lazily cached
/// inverted stabilizer tableaux `U_i^dagger |b_i>`.
#[derive(Debug)]
pub(crate) struct GlobalCliffordData {
    pub(crate) base_seed: u64,
    pub(crate) outcomes: PackedShots,
    cached: OnceLock<Vec<CompactTableau>>,
}

impl Clone for GlobalCliffordData {
    fn clone(&self) -> Self {
        let cached = OnceLock::new();
        if let Some(tabs) = self.cached.get() {
            let _ = cached.set(tabs.clone());
        }
        Self {
            base_seed: self.base_seed,
            outcomes: self.outcomes.clone(),
            cached,
        }
    }
}

impl GlobalCliffordData {
    pub(crate) fn new(base_seed: u64, outcomes: PackedShots) -> Self {
        Self {
            base_seed,
            outcomes,
            cached: OnceLock::new(),
        }
    }

    /// Deterministically reconstruct the Bravyi-Maslov `CliffordSpec` for snapshot `s`.
    pub(crate) fn clifford_spec(
        base_seed: u64,
        num_qubits: usize,
        snapshot: usize,
    ) -> CliffordSpec {
        let mut rng = ChaCha8Rng::seed_from_u64(crate::rng::mix_seed(base_seed, snapshot));
        CliffordSpec::sample(num_qubits, &mut rng)
    }

    /// Lazily build and cache all inverted stabilizer tableaux `U_i^dagger |b_i>`
    /// in parallel across Rayon workers.
    pub(crate) fn cached_tableaux(
        &self,
        num_qubits: usize,
        num_snapshots: usize,
    ) -> &[CompactTableau] {
        self.cached.get_or_init(|| {
            let build_one = |s: usize,
                             stab: &mut StabilizerBackend,
                             inst_scratch: &mut Vec<crate::circuit::Instruction>|
             -> CompactTableau {
                let spec = Self::clifford_spec(self.base_seed, num_qubits, s);
                spec.build_inverted_snapshot_into(self.outcomes.shot_words(s), stab, inst_scratch);
                let (xz, phase) = stab.raw_tableau();
                CompactTableau {
                    xz: xz.to_vec(),
                    phase: phase.to_vec(),
                }
            };

            #[cfg(feature = "parallel")]
            if num_snapshots >= MIN_SHOTS_FOR_PAR {
                return (0..num_snapshots)
                    .into_par_iter()
                    .map_init(
                        || {
                            (
                                StabilizerBackend::with_limits(
                                    0,
                                    &ResolvedLimits::process_default(),
                                ),
                                Vec::with_capacity(2 * num_qubits * num_qubits + 2 * num_qubits),
                            )
                        },
                        |(stab, scratch), s| {
                            crate::backend::with_serial_kernels(|| build_one(s, stab, scratch))
                        },
                    )
                    .collect();
            }

            let mut stab = StabilizerBackend::with_limits(0, &ResolvedLimits::process_default());
            let mut scratch = Vec::with_capacity(2 * num_qubits * num_qubits + 2 * num_qubits);
            (0..num_snapshots)
                .map(|s| build_one(s, &mut stab, &mut scratch))
                .collect()
        })
    }
}

/// Representation-specific snapshot payload held by [`super::ClassicalShadow`].
#[derive(Debug, Clone)]
pub(crate) enum ShadowData {
    LocalPauli(LocalPauliData),
    GlobalClifford(GlobalCliffordData),
}

/// Sample `num_snapshots * num_qubits` uniform random Pauli bases `{X, Y, Z}`
/// into two `ShotMajor` bitplanes `(basis_x, basis_z)`, invariant between
/// serial and Rayon execution.
pub(crate) fn sample_local_pauli_bases(
    num_qubits: usize,
    num_snapshots: usize,
    seed: u64,
) -> (Vec<u64>, Vec<u64>) {
    let n_words = num_qubits.div_ceil(64);
    let total_words = num_snapshots * n_words;
    if total_words == 0 {
        return (Vec::new(), Vec::new());
    }

    // Interleave [bx_0..bx_{nw-1}, bz_0..bz_{nw-1}] per snapshot while sampling
    // so `sample_in_shot_blocks` writes one contiguous slice per block, then
    // split into the two planes for cache-friendly bitplane scans.
    let stride = 2 * n_words;
    let mut interleaved = vec![0u64; num_snapshots * stride];

    #[cfg(feature = "parallel")]
    let parallel = num_snapshots >= MIN_SHOTS_FOR_PAR;
    #[cfg(not(feature = "parallel"))]
    let parallel = false;

    sample_in_shot_blocks(&mut interleaved, stride, seed, parallel, |rng, chunk| {
        for row in chunk.chunks_exact_mut(stride) {
            let (bx, bz) = row.split_at_mut(n_words);
            for q in 0..num_qubits {
                let r: u32 = rng.random_range(0..3);
                let word = q >> 6;
                let mask = 1u64 << (q & 63);
                match r {
                    0 => bx[word] |= mask, // X = (1, 0)
                    1 => {
                        bx[word] |= mask;
                        bz[word] |= mask; // Y = (1, 1)
                    }
                    _ => bz[word] |= mask, // Z = (0, 1)
                }
            }
        }
    });

    let mut basis_x = Vec::with_capacity(total_words);
    let mut basis_z = Vec::with_capacity(total_words);
    for row in interleaved.chunks_exact(stride) {
        let (bx, bz) = row.split_at(n_words);
        basis_x.extend_from_slice(bx);
        basis_z.extend_from_slice(bz);
    }
    (basis_x, basis_z)
}
