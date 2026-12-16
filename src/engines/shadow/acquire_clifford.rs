//! Prefix-reused global Clifford classical shadow acquisition drivers.

use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::ClassicalShadow;
use super::acquire::{BORN_SEED_SALT, write_outcome_index};
use super::storage::{GlobalCliffordData, ShadowData};
use crate::backend::Backend;
use crate::backend::density_matrix::DensityMatrixBackend;
use crate::backend::mps::MpsBackend;
use crate::backend::real_statevector::RealStatevectorBackend;
#[cfg(feature = "parallel")]
use crate::backend::sampling::MIN_SHOTS_FOR_PAR;
use crate::backend::sampling::sample_in_shot_blocks;
use crate::backend::stabilizer::StabilizerBackend;
use crate::backend::statevector::StatevectorBackend;
#[cfg(feature = "parallel")]
use crate::backend::with_serial_kernels;
use crate::engines::compiled::PackedShots;
#[cfg(feature = "parallel")]
use crate::engines::trajectory::SPLIT_STATEVECTOR_QUBITS;
use crate::error::Result;
use crate::limits::ResolvedLimits;
use crate::metadata::{Exactness, RunMetadata};

pub(crate) fn finish_global_clifford(
    num_qubits: usize,
    num_snapshots: usize,
    seed: u64,
    outcome_words: Vec<u64>,
    mut metadata: RunMetadata,
) -> Result<ClassicalShadow> {
    let outcomes = PackedShots::try_from_shot_major(outcome_words, num_snapshots, num_qubits)?;
    metadata.exactness = match metadata.exactness {
        Exactness::Exact => Exactness::Approximate {
            fidelity_lower_bound: None,
        },
        other => other,
    };
    Ok(ClassicalShadow {
        num_qubits,
        num_snapshots,
        seed,
        data: ShadowData::GlobalClifford(GlobalCliffordData::new(seed, outcomes)),
        metadata,
    })
}

#[inline(always)]
pub(crate) fn xor_outcome_with_pauli_x(words: &mut [u64], pauli_x: &[u64]) {
    for (dst, &px) in words.iter_mut().zip(pauli_x) {
        *dst ^= px;
    }
}

/// Acquire global Clifford shadows on a prepared `StatevectorBackend` (CPU or GPU).
pub(crate) fn acquire_global_clifford_statevector(
    prepared: &StatevectorBackend,
    num_snapshots: usize,
    seed: u64,
    limits: &ResolvedLimits,
    metadata: RunMetadata,
) -> Result<ClassicalShadow> {
    let n = prepared.num_qubits();
    let n_words = n.div_ceil(64);
    let mut outcomes = vec![0u64; num_snapshots * n_words];
    if n == 0 || num_snapshots == 0 {
        return finish_global_clifford(n, num_snapshots, seed, outcomes, metadata);
    }

    let mut uniforms = vec![0.0f64; num_snapshots];
    sample_in_shot_blocks(
        &mut uniforms,
        1,
        seed ^ BORN_SEED_SALT,
        false,
        |rng, chunk| {
            for u in chunk.iter_mut() {
                *u = rng.random::<f64>();
            }
        },
    );

    #[cfg(feature = "gpu")]
    if prepared.is_gpu_resident() {
        let mut scratch = StatevectorBackend::with_limits(0, limits);
        if scratch.copy_gpu_state_from(prepared).is_ok() {
            let mut insts = Vec::with_capacity(2 * n * n + 2 * n);
            for s in 0..num_snapshots {
                scratch.copy_gpu_state_from(prepared)?;
                let spec = GlobalCliffordData::clifford_spec(seed, n, s);
                insts.clear();
                spec.push_instructions_without_pauli(&mut insts);
                scratch.apply_instructions(&insts)?;
                let u = uniforms[s].clamp(0.0, 1.0 - f64::EPSILON);
                let idx = if let Some(sampled) = scratch.sample_sorted_on_device(&[u])? {
                    sampled[0] as usize
                } else {
                    let probs = scratch.probabilities()?;
                    let mut cum = 0.0;
                    let mut out = probs.len().saturating_sub(1);
                    for (k, &p) in probs.iter().enumerate() {
                        cum += p;
                        if cum >= u {
                            out = k;
                            break;
                        }
                    }
                    out
                };
                let dst = &mut outcomes[s * n_words..(s + 1) * n_words];
                write_outcome_index(dst, idx);
                xor_outcome_with_pauli_x(dst, &spec.pauli_x);
            }
            return finish_global_clifford(n, num_snapshots, seed, outcomes, metadata);
        }
        let host_amps = prepared.export_statevector()?;
        let mut host_sv = StatevectorBackend::with_limits(0, limits);
        host_sv.init_from_state(host_amps, 0)?;
        return acquire_global_clifford_statevector(
            &host_sv,
            num_snapshots,
            seed,
            limits,
            metadata,
        );
    }

    #[cfg(feature = "parallel")]
    if num_snapshots >= MIN_SHOTS_FOR_PAR && n < SPLIT_STATEVECTOR_QUBITS {
        let base_amps = prepared.state_vector();
        let base_norm = prepared.pending_norm();
        outcomes
            .par_chunks_mut(n_words)
            .enumerate()
            .try_for_each_init(
                || {
                    (
                        StatevectorBackend::with_limits(0, limits),
                        Vec::with_capacity(2 * n * n + 2 * n),
                    )
                },
                |(scratch, insts), (s, out_words)| -> Result<()> {
                    with_serial_kernels(|| {
                        scratch.copy_from_host_slice(base_amps, n, base_norm);
                        let spec = GlobalCliffordData::clifford_spec(seed, n, s);
                        insts.clear();
                        spec.push_instructions_without_pauli(insts);
                        scratch.apply_instructions(insts)?;
                        let idx = scratch.sample_born_single(uniforms[s]);
                        write_outcome_index(out_words, idx);
                        xor_outcome_with_pauli_x(out_words, &spec.pauli_x);
                        Ok(())
                    })
                },
            )?;
        return finish_global_clifford(n, num_snapshots, seed, outcomes, metadata);
    }

    let mut scratch = StatevectorBackend::with_limits(0, limits);
    let mut insts = Vec::with_capacity(2 * n * n + 2 * n);
    for s in 0..num_snapshots {
        scratch.copy_state_from(prepared);
        let spec = GlobalCliffordData::clifford_spec(seed, n, s);
        insts.clear();
        spec.push_instructions_without_pauli(&mut insts);
        scratch.apply_instructions(&insts)?;
        let idx = scratch.sample_born_single(uniforms[s]);
        let dst = &mut outcomes[s * n_words..(s + 1) * n_words];
        write_outcome_index(dst, idx);
        xor_outcome_with_pauli_x(dst, &spec.pauli_x);
    }

    finish_global_clifford(n, num_snapshots, seed, outcomes, metadata)
}

pub(crate) fn acquire_global_clifford_real_statevector(
    prepared: &RealStatevectorBackend,
    num_snapshots: usize,
    seed: u64,
    limits: &ResolvedLimits,
    metadata: RunMetadata,
) -> Result<ClassicalShadow> {
    let complex = prepared.promote_to_complex()?;
    acquire_global_clifford_statevector(&complex, num_snapshots, seed, limits, metadata)
}

/// Acquire global Clifford shadows on a prepared `StabilizerBackend` (copying
/// back once if GPU-resident) using per-worker reusable CPU scratch tableaux.
pub(crate) fn acquire_global_clifford_stabilizer(
    prepared: &StabilizerBackend,
    num_snapshots: usize,
    seed: u64,
    limits: &ResolvedLimits,
    metadata: RunMetadata,
) -> Result<ClassicalShadow> {
    let n = prepared.num_qubits();
    let n_words = n.div_ceil(64);
    let mut outcomes = vec![0u64; num_snapshots * n_words];
    if n == 0 || num_snapshots == 0 {
        return finish_global_clifford(n, num_snapshots, seed, outcomes, metadata);
    }

    let base = prepared.to_cpu_materialized()?;

    let run_one = |scratch: &mut StabilizerBackend,
                   insts: &mut Vec<crate::circuit::Instruction>,
                   snap: usize,
                   out_words: &mut [u64]|
     -> Result<()> {
        scratch.copy_from_cpu_tableau(&base);
        let spec = GlobalCliffordData::clifford_spec(seed, n, snap);
        insts.clear();
        spec.push_instructions_without_pauli(insts);
        scratch.apply_instructions(insts)?;
        let mut rng = ChaCha8Rng::seed_from_u64(crate::rng::mix_seed(seed ^ BORN_SEED_SALT, snap));
        scratch.measure_all_into_words(out_words, &mut rng);
        xor_outcome_with_pauli_x(out_words, &spec.pauli_x);
        Ok(())
    };

    #[cfg(feature = "parallel")]
    if num_snapshots >= MIN_SHOTS_FOR_PAR {
        outcomes
            .par_chunks_mut(n_words)
            .enumerate()
            .try_for_each_init(
                || {
                    (
                        StabilizerBackend::with_limits(0, limits),
                        Vec::with_capacity(2 * n * n + 2 * n),
                    )
                },
                |(scratch, insts), (snap, out_words)| {
                    with_serial_kernels(|| run_one(scratch, insts, snap, out_words))
                },
            )?;
        return finish_global_clifford(n, num_snapshots, seed, outcomes, metadata);
    }

    let mut scratch = StabilizerBackend::with_limits(0, limits);
    let mut insts = Vec::with_capacity(2 * n * n + 2 * n);
    for snap in 0..num_snapshots {
        run_one(
            &mut scratch,
            &mut insts,
            snap,
            &mut outcomes[snap * n_words..(snap + 1) * n_words],
        )?;
    }

    finish_global_clifford(n, num_snapshots, seed, outcomes, metadata)
}

/// Acquire global Clifford shadows on a prepared `MpsBackend` by cloning per
/// snapshot, applying the Clifford suffix within the bond cap, and sampling.
pub(crate) fn acquire_global_clifford_mps(
    prepared: &MpsBackend,
    num_snapshots: usize,
    seed: u64,
    mut metadata: RunMetadata,
) -> Result<ClassicalShadow> {
    let n = prepared.num_qubits();
    let n_words = n.div_ceil(64);
    let mut outcomes = vec![0u64; num_snapshots * n_words];
    if n == 0 || num_snapshots == 0 {
        return finish_global_clifford(n, num_snapshots, seed, outcomes, metadata);
    }

    let run_one = |snap: usize,
                   insts: &mut Vec<crate::circuit::Instruction>,
                   out_words: &mut [u64]|
     -> Result<Option<f64>> {
        let mut mps = prepared.clone();
        let spec = GlobalCliffordData::clifford_spec(seed, n, snap);
        insts.clear();
        spec.push_instructions_without_pauli(insts);
        mps.apply_instructions(insts)?;
        let shot_seed = crate::rng::mix_seed(seed ^ BORN_SEED_SALT, snap);
        let sample = mps.sample_basis_states(1, shot_seed)?;
        out_words.copy_from_slice(&sample.words()[..n_words]);
        xor_outcome_with_pauli_x(out_words, &spec.pauli_x);
        Ok(match mps.exactness() {
            Exactness::Exact => None,
            Exactness::Approximate {
                fidelity_lower_bound,
            } => fidelity_lower_bound.or(Some(0.0)),
        })
    };

    #[cfg(feature = "parallel")]
    let min_fid: Option<f64> = if num_snapshots >= MIN_SHOTS_FOR_PAR {
        let fids: Result<Vec<Option<f64>>> = outcomes
            .par_chunks_mut(n_words)
            .enumerate()
            .map_init(
                || Vec::with_capacity(2 * n * n + 2 * n),
                |insts, (snap, out_words)| with_serial_kernels(|| run_one(snap, insts, out_words)),
            )
            .collect();
        fids?
            .into_iter()
            .flatten()
            .fold(None, |acc: Option<f64>, f| {
                Some(acc.map_or(f, |a| a.min(f)))
            })
    } else {
        let mut insts = Vec::with_capacity(2 * n * n + 2 * n);
        let mut worst: Option<f64> = None;
        for snap in 0..num_snapshots {
            if let Some(f) = run_one(
                snap,
                &mut insts,
                &mut outcomes[snap * n_words..(snap + 1) * n_words],
            )? {
                worst = Some(worst.map_or(f, |a| a.min(f)));
            }
        }
        worst
    };
    #[cfg(not(feature = "parallel"))]
    let min_fid: Option<f64> = {
        let mut insts = Vec::with_capacity(2 * n * n + 2 * n);
        let mut worst: Option<f64> = None;
        for snap in 0..num_snapshots {
            if let Some(f) = run_one(
                snap,
                &mut insts,
                &mut outcomes[snap * n_words..(snap + 1) * n_words],
            )? {
                worst = Some(worst.map_or(f, |a| a.min(f)));
            }
        }
        worst
    };

    if let Some(f) = min_fid {
        metadata.exactness = Exactness::Approximate {
            fidelity_lower_bound: Some(f),
        };
    }

    finish_global_clifford(n, num_snapshots, seed, outcomes, metadata)
}

/// Acquire global Clifford shadows on a prepared `DensityMatrixBackend`.
pub(crate) fn acquire_global_clifford_density_matrix(
    prepared: &DensityMatrixBackend,
    num_snapshots: usize,
    seed: u64,
    limits: &ResolvedLimits,
    metadata: RunMetadata,
) -> Result<ClassicalShadow> {
    let n = prepared.num_qubits();
    let n_words = n.div_ceil(64);
    let mut outcomes = vec![0u64; num_snapshots * n_words];
    if n == 0 || num_snapshots == 0 {
        return finish_global_clifford(n, num_snapshots, seed, outcomes, metadata);
    }

    let mut uniforms = vec![0.0f64; num_snapshots];
    sample_in_shot_blocks(
        &mut uniforms,
        1,
        seed ^ BORN_SEED_SALT,
        false,
        |rng, chunk| {
            for u in chunk.iter_mut() {
                *u = rng.random::<f64>();
            }
        },
    );

    #[cfg(feature = "parallel")]
    let can_par = num_snapshots >= MIN_SHOTS_FOR_PAR && 2 * n < SPLIT_STATEVECTOR_QUBITS;
    #[cfg(feature = "parallel")]
    if can_par && !matches!(metadata.placement, crate::metadata::Placement::Device) {
        let base_rho = prepared.host_state_slice();
        outcomes
            .par_chunks_mut(n_words)
            .enumerate()
            .try_for_each_init(
                || {
                    (
                        DensityMatrixBackend::with_limits(0, limits),
                        Vec::with_capacity(2 * n * n + 2 * n),
                    )
                },
                |(scratch, insts), (s, out_words)| -> Result<()> {
                    with_serial_kernels(|| {
                        scratch.copy_from_host_slice(base_rho, n);
                        let spec = GlobalCliffordData::clifford_spec(seed, n, s);
                        insts.clear();
                        spec.push_instructions_without_pauli(insts);
                        scratch.apply_instructions(insts)?;
                        let idx = scratch.sample_diagonal_single(uniforms[s])?;
                        write_outcome_index(out_words, idx);
                        xor_outcome_with_pauli_x(out_words, &spec.pauli_x);
                        Ok(())
                    })
                },
            )?;
        return finish_global_clifford(n, num_snapshots, seed, outcomes, metadata);
    }

    let mut scratch = DensityMatrixBackend::with_limits(0, limits);
    let mut insts = Vec::with_capacity(2 * n * n + 2 * n);
    for s in 0..num_snapshots {
        scratch.copy_state_from(prepared)?;
        let spec = GlobalCliffordData::clifford_spec(seed, n, s);
        insts.clear();
        spec.push_instructions_without_pauli(&mut insts);
        scratch.apply_instructions(&insts)?;
        let idx = scratch.sample_diagonal_single(uniforms[s])?;
        let dst = &mut outcomes[s * n_words..(s + 1) * n_words];
        write_outcome_index(dst, idx);
        xor_outcome_with_pauli_x(dst, &spec.pauli_x);
    }

    finish_global_clifford(n, num_snapshots, seed, outcomes, metadata)
}
