//! Prefix-reused local Pauli classical shadow acquisition drivers across backends.

use num_complex::Complex64;
use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::ClassicalShadow;
use super::storage::{LocalPauliData, PauliSchedule, ShadowData, sample_local_pauli_bases};
use crate::backend::Backend;
use crate::backend::density_matrix::DensityMatrixBackend;
use crate::backend::mps::MpsBackend;
use crate::backend::product::ProductStateBackend;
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
use crate::pauli::PauliAxis;

/// Stream salt separating Born draws from basis draws on the same seed.
pub(crate) const BORN_SEED_SALT: u64 = 0x5A17_0001_u64;

#[inline(always)]
pub(crate) fn write_outcome_index(words: &mut [u64], idx: usize) {
    words[0] = idx as u64;
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn finish_local_pauli(
    num_qubits: usize,
    num_snapshots: usize,
    seed: u64,
    basis_x: Vec<u64>,
    basis_z: Vec<u64>,
    outcome_words: Vec<u64>,
    schedule: PauliSchedule,
    mut metadata: RunMetadata,
) -> Result<ClassicalShadow> {
    let n_words = num_qubits.div_ceil(64);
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
        data: ShadowData::LocalPauli(LocalPauliData {
            n_words,
            basis_x,
            basis_z,
            outcomes,
            schedule,
        }),
        metadata,
    })
}

/// Acquire local Pauli shadows from a prepared host or GPU `StatevectorBackend`.
pub(crate) fn acquire_local_pauli_statevector(
    prepared: &StatevectorBackend,
    num_snapshots: usize,
    seed: u64,
    limits: &ResolvedLimits,
    metadata: RunMetadata,
) -> Result<ClassicalShadow> {
    let n = prepared.num_qubits();
    let (basis_x, basis_z) = sample_local_pauli_bases(n, num_snapshots, seed);
    acquire_local_pauli_statevector_with_bases(
        prepared,
        basis_x,
        basis_z,
        num_snapshots,
        seed,
        PauliSchedule::Uniform,
        limits,
        metadata,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn acquire_local_pauli_statevector_with_bases(
    prepared: &StatevectorBackend,
    basis_x: Vec<u64>,
    basis_z: Vec<u64>,
    num_snapshots: usize,
    seed: u64,
    schedule: PauliSchedule,
    limits: &ResolvedLimits,
    metadata: RunMetadata,
) -> Result<ClassicalShadow> {
    let n = prepared.num_qubits();
    let n_words = n.div_ceil(64);
    let mut outcomes = vec![0u64; num_snapshots * n_words];

    if n == 0 || num_snapshots == 0 {
        return finish_local_pauli(
            n,
            num_snapshots,
            seed,
            basis_x,
            basis_z,
            outcomes,
            schedule,
            metadata,
        );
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
            for s in 0..num_snapshots {
                scratch.copy_gpu_state_from(prepared)?;
                let bx = &basis_x[s * n_words..(s + 1) * n_words];
                let bz = &basis_z[s * n_words..(s + 1) * n_words];
                scratch.apply_local_pauli_layer(bx, bz)?;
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
                write_outcome_index(&mut outcomes[s * n_words..(s + 1) * n_words], idx);
            }
            return finish_local_pauli(
                n,
                num_snapshots,
                seed,
                basis_x,
                basis_z,
                outcomes,
                schedule,
                metadata,
            );
        }
        let host_amps = prepared.export_statevector()?;
        let mut host_sv = StatevectorBackend::with_limits(0, limits);
        host_sv.init_from_state(host_amps, 0)?;
        return acquire_local_pauli_statevector_with_bases(
            &host_sv,
            basis_x,
            basis_z,
            num_snapshots,
            seed,
            schedule,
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
                || StatevectorBackend::with_limits(0, limits),
                |scratch, (s, out_words)| -> Result<()> {
                    with_serial_kernels(|| {
                        scratch.copy_from_host_slice(base_amps, n, base_norm);
                        let bx = &basis_x[s * n_words..(s + 1) * n_words];
                        let bz = &basis_z[s * n_words..(s + 1) * n_words];
                        scratch.apply_local_pauli_layer(bx, bz)?;
                        let idx = scratch.sample_born_single(uniforms[s]);
                        write_outcome_index(out_words, idx);
                        Ok(())
                    })
                },
            )?;
        return finish_local_pauli(
            n,
            num_snapshots,
            seed,
            basis_x,
            basis_z,
            outcomes,
            schedule,
            metadata,
        );
    }

    let mut scratch = StatevectorBackend::with_limits(0, limits);
    for s in 0..num_snapshots {
        scratch.copy_state_from(prepared);
        let bx = &basis_x[s * n_words..(s + 1) * n_words];
        let bz = &basis_z[s * n_words..(s + 1) * n_words];
        scratch.apply_local_pauli_layer(bx, bz)?;
        let idx = scratch.sample_born_single(uniforms[s]);
        write_outcome_index(&mut outcomes[s * n_words..(s + 1) * n_words], idx);
    }

    finish_local_pauli(
        n,
        num_snapshots,
        seed,
        basis_x,
        basis_z,
        outcomes,
        schedule,
        metadata,
    )
}

pub(crate) fn acquire_local_pauli_real_statevector(
    prepared: &RealStatevectorBackend,
    num_snapshots: usize,
    seed: u64,
    limits: &ResolvedLimits,
    metadata: RunMetadata,
) -> Result<ClassicalShadow> {
    let complex = prepared.promote_to_complex()?;
    acquire_local_pauli_statevector(&complex, num_snapshots, seed, limits, metadata)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn acquire_local_pauli_real_statevector_with_bases(
    prepared: &RealStatevectorBackend,
    basis_x: Vec<u64>,
    basis_z: Vec<u64>,
    num_snapshots: usize,
    seed: u64,
    schedule: PauliSchedule,
    limits: &ResolvedLimits,
    metadata: RunMetadata,
) -> Result<ClassicalShadow> {
    let complex = prepared.promote_to_complex()?;
    acquire_local_pauli_statevector_with_bases(
        &complex,
        basis_x,
        basis_z,
        num_snapshots,
        seed,
        schedule,
        limits,
        metadata,
    )
}

pub(crate) fn acquire_local_pauli_mps(
    prepared: &mut MpsBackend,
    num_snapshots: usize,
    seed: u64,
    metadata: RunMetadata,
) -> Result<ClassicalShadow> {
    let n = prepared.num_qubits();
    let (basis_x, basis_z) = sample_local_pauli_bases(n, num_snapshots, seed);
    acquire_local_pauli_mps_with_bases(
        prepared,
        basis_x,
        basis_z,
        num_snapshots,
        seed,
        PauliSchedule::Uniform,
        metadata,
    )
}

pub(crate) fn acquire_local_pauli_mps_with_bases(
    prepared: &mut MpsBackend,
    basis_x: Vec<u64>,
    basis_z: Vec<u64>,
    num_snapshots: usize,
    seed: u64,
    schedule: PauliSchedule,
    metadata: RunMetadata,
) -> Result<ClassicalShadow> {
    let n = prepared.num_qubits();
    let outcomes = prepared.sample_local_pauli_shadows(&basis_x, &basis_z, num_snapshots, seed)?;
    finish_local_pauli(
        n,
        num_snapshots,
        seed,
        basis_x,
        basis_z,
        outcomes,
        schedule,
        metadata,
    )
}

pub(crate) fn acquire_local_pauli_stabilizer(
    prepared: &StabilizerBackend,
    num_snapshots: usize,
    seed: u64,
    limits: &ResolvedLimits,
    metadata: RunMetadata,
) -> Result<ClassicalShadow> {
    let n = prepared.num_qubits();
    let (basis_x, basis_z) = sample_local_pauli_bases(n, num_snapshots, seed);
    acquire_local_pauli_stabilizer_with_bases(
        prepared,
        basis_x,
        basis_z,
        num_snapshots,
        seed,
        PauliSchedule::Uniform,
        limits,
        metadata,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn acquire_local_pauli_stabilizer_with_bases(
    prepared: &StabilizerBackend,
    basis_x: Vec<u64>,
    basis_z: Vec<u64>,
    num_snapshots: usize,
    seed: u64,
    schedule: PauliSchedule,
    limits: &ResolvedLimits,
    metadata: RunMetadata,
) -> Result<ClassicalShadow> {
    use crate::circuit::Instruction;
    use crate::gates::Gate;
    use smallvec::smallvec;

    let n = prepared.num_qubits();
    let n_words = n.div_ceil(64);
    let mut outcomes = vec![0u64; num_snapshots * n_words];
    if n == 0 || num_snapshots == 0 {
        return finish_local_pauli(
            n,
            num_snapshots,
            seed,
            basis_x,
            basis_z,
            outcomes,
            schedule,
            metadata,
        );
    }

    let base = prepared.to_cpu_materialized()?;

    let run_one =
        |scratch: &mut StabilizerBackend, snap: usize, out_words: &mut [u64]| -> Result<()> {
            scratch.copy_from_cpu_tableau(&base);
            let bx = &basis_x[snap * n_words..(snap + 1) * n_words];
            let bz = &basis_z[snap * n_words..(snap + 1) * n_words];
            for q in 0..n {
                let word = q >> 6;
                let mask = 1u64 << (q & 63);
                match ((bx[word] & mask) != 0, (bz[word] & mask) != 0) {
                    (true, false) => scratch.apply(&Instruction::Gate {
                        gate: Gate::H,
                        targets: smallvec![q],
                    })?,
                    (true, true) => {
                        scratch.apply(&Instruction::Gate {
                            gate: Gate::Sdg,
                            targets: smallvec![q],
                        })?;
                        scratch.apply(&Instruction::Gate {
                            gate: Gate::H,
                            targets: smallvec![q],
                        })?;
                    }
                    _ => {}
                }
            }
            let mut rng =
                ChaCha8Rng::seed_from_u64(crate::rng::mix_seed(seed ^ BORN_SEED_SALT, snap));
            scratch.measure_all_into_words(out_words, &mut rng);
            Ok(())
        };

    #[cfg(feature = "parallel")]
    if num_snapshots >= MIN_SHOTS_FOR_PAR {
        outcomes
            .par_chunks_mut(n_words)
            .enumerate()
            .try_for_each_init(
                || StabilizerBackend::with_limits(0, limits),
                |scratch, (snap, out_words)| {
                    with_serial_kernels(|| run_one(scratch, snap, out_words))
                },
            )?;
        return finish_local_pauli(
            n,
            num_snapshots,
            seed,
            basis_x,
            basis_z,
            outcomes,
            schedule,
            metadata,
        );
    }

    let mut scratch = StabilizerBackend::with_limits(0, limits);
    for snap in 0..num_snapshots {
        run_one(
            &mut scratch,
            snap,
            &mut outcomes[snap * n_words..(snap + 1) * n_words],
        )?;
    }

    finish_local_pauli(
        n,
        num_snapshots,
        seed,
        basis_x,
        basis_z,
        outcomes,
        schedule,
        metadata,
    )
}

pub(crate) fn acquire_local_pauli_density_matrix(
    prepared: &DensityMatrixBackend,
    num_snapshots: usize,
    seed: u64,
    limits: &ResolvedLimits,
    metadata: RunMetadata,
) -> Result<ClassicalShadow> {
    let n = prepared.num_qubits();
    let (basis_x, basis_z) = sample_local_pauli_bases(n, num_snapshots, seed);
    acquire_local_pauli_density_matrix_with_bases(
        prepared,
        basis_x,
        basis_z,
        num_snapshots,
        seed,
        PauliSchedule::Uniform,
        limits,
        metadata,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn acquire_local_pauli_density_matrix_with_bases(
    prepared: &DensityMatrixBackend,
    basis_x: Vec<u64>,
    basis_z: Vec<u64>,
    num_snapshots: usize,
    seed: u64,
    schedule: PauliSchedule,
    limits: &ResolvedLimits,
    metadata: RunMetadata,
) -> Result<ClassicalShadow> {
    let n = prepared.num_qubits();
    let n_words = n.div_ceil(64);
    let mut outcomes = vec![0u64; num_snapshots * n_words];
    if n == 0 || num_snapshots == 0 {
        return finish_local_pauli(
            n,
            num_snapshots,
            seed,
            basis_x,
            basis_z,
            outcomes,
            schedule,
            metadata,
        );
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
                || DensityMatrixBackend::with_limits(0, limits),
                |scratch, (s, out_words)| -> Result<()> {
                    with_serial_kernels(|| {
                        scratch.copy_from_host_slice(base_rho, n);
                        let bx = &basis_x[s * n_words..(s + 1) * n_words];
                        let bz = &basis_z[s * n_words..(s + 1) * n_words];
                        scratch.apply_local_pauli_layer(bx, bz)?;
                        let idx = scratch.sample_diagonal_single(uniforms[s])?;
                        write_outcome_index(out_words, idx);
                        Ok(())
                    })
                },
            )?;
        return finish_local_pauli(
            n,
            num_snapshots,
            seed,
            basis_x,
            basis_z,
            outcomes,
            schedule,
            metadata,
        );
    }

    let mut scratch = DensityMatrixBackend::with_limits(0, limits);
    for s in 0..num_snapshots {
        scratch.copy_state_from(prepared)?;
        let bx = &basis_x[s * n_words..(s + 1) * n_words];
        let bz = &basis_z[s * n_words..(s + 1) * n_words];
        scratch.apply_local_pauli_layer(bx, bz)?;
        let idx = scratch.sample_diagonal_single(uniforms[s])?;
        write_outcome_index(&mut outcomes[s * n_words..(s + 1) * n_words], idx);
    }

    finish_local_pauli(
        n,
        num_snapshots,
        seed,
        basis_x,
        basis_z,
        outcomes,
        schedule,
        metadata,
    )
}

pub(crate) fn acquire_local_pauli_product(
    prepared: &ProductStateBackend,
    num_snapshots: usize,
    seed: u64,
    metadata: RunMetadata,
) -> Result<ClassicalShadow> {
    let n = prepared.num_qubits();
    let (basis_x, basis_z) = sample_local_pauli_bases(n, num_snapshots, seed);
    acquire_local_pauli_product_with_bases(
        prepared,
        basis_x,
        basis_z,
        num_snapshots,
        seed,
        PauliSchedule::Uniform,
        metadata,
    )
}

pub(crate) fn acquire_local_pauli_product_with_bases(
    prepared: &ProductStateBackend,
    basis_x: Vec<u64>,
    basis_z: Vec<u64>,
    num_snapshots: usize,
    seed: u64,
    schedule: PauliSchedule,
    metadata: RunMetadata,
) -> Result<ClassicalShadow> {
    let n = prepared.num_qubits();
    let n_words = n.div_ceil(64);
    let mut outcomes = vec![0u64; num_snapshots * n_words];
    if n == 0 || num_snapshots == 0 {
        return finish_local_pauli(
            n,
            num_snapshots,
            seed,
            basis_x,
            basis_z,
            outcomes,
            schedule,
            metadata,
        );
    }

    let amps = prepared.qubit_amplitudes();
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;

    #[cfg(feature = "parallel")]
    let parallel = num_snapshots >= MIN_SHOTS_FOR_PAR;
    #[cfg(not(feature = "parallel"))]
    let parallel = false;

    let base_ptr = outcomes.as_ptr() as usize;
    sample_in_shot_blocks(
        &mut outcomes,
        n_words,
        seed ^ BORN_SEED_SALT,
        parallel,
        |rng, chunk| {
            let first_shot =
                ((chunk.as_ptr() as usize) - base_ptr) / (n_words * std::mem::size_of::<u64>());
            for (local_idx, shot_words) in chunk.chunks_exact_mut(n_words).enumerate() {
                let snap = first_shot + local_idx;
                let bx = &basis_x[snap * n_words..(snap + 1) * n_words];
                let bz = &basis_z[snap * n_words..(snap + 1) * n_words];
                for (q, &[a, b]) in amps.iter().enumerate().take(n) {
                    let word = q >> 6;
                    let mask = 1u64 << (q & 63);
                    let axis = match ((bx[word] & mask) != 0, (bz[word] & mask) != 0) {
                        (true, false) => PauliAxis::X,
                        (true, true) => PauliAxis::Y,
                        _ => PauliAxis::Z,
                    };
                    let prob_one = match axis {
                        PauliAxis::Z => b.norm_sqr(),
                        PauliAxis::X => ((a - b) * inv_sqrt2).norm_sqr(),
                        PauliAxis::Y => {
                            let neg_i_b = Complex64::new(b.im, -b.re);
                            ((a - neg_i_b) * inv_sqrt2).norm_sqr()
                        }
                    }
                    .clamp(0.0, 1.0);
                    if rng.random::<f64>() < prob_one {
                        shot_words[word] |= mask;
                    }
                }
            }
        },
    );

    finish_local_pauli(
        n,
        num_snapshots,
        seed,
        basis_x,
        basis_z,
        outcomes,
        schedule,
        metadata,
    )
}
