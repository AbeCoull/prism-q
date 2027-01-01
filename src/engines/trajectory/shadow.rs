//! Noisy trajectory classical shadow acquisition (past the density-matrix cap).
//!
//! Each snapshot runs one noisy state-preparation trajectory of `circuit` under
//! `prep_noise`, appends the per-snapshot random measurement unitary `V_i`
//! (with optional measurement-layer gate noise from `suffix_noise`), draws a
//! single computational-basis sample, applies readout error, and writes directly
//! into a bit-packed [`ClassicalShadow`].

use rand::RngExt;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use smallvec::smallvec;

use super::evolve::{evolve_noisy_with_clean, pre_fuse_clean};
use super::prepared::{PreparedNoise, noise_rng};
#[cfg(feature = "parallel")]
use super::trajectories_split;
use crate::backend::Backend;
#[cfg(feature = "parallel")]
use crate::backend::with_serial_kernels;
use crate::circuit::noise::{NoiseModel, ReadoutError};
use crate::circuit::{Circuit, Instruction};
use crate::engines::noise::NoiseBuilder;
use crate::engines::shadow::acquire::{BORN_SEED_SALT, finish_local_pauli, write_outcome_index};
use crate::engines::shadow::acquire_clifford::{finish_global_clifford, xor_outcome_with_pauli_x};
use crate::engines::shadow::derandomize::derandomize_local_pauli_bases;
use crate::engines::shadow::storage::{
    GlobalCliffordData, PauliSchedule, sample_local_pauli_bases,
};
use crate::engines::shadow::{ClassicalShadow, ShadowEnsemble};
use crate::error::Result;
use crate::gates::Gate;
use crate::metadata::{ResolvedBackend, RunMetadata};

/// Apply per-qubit classical readout flips `p01` (0 -> 1) and `p10` (1 -> 0)
/// to packed outcome `words` using `rng`.
pub(crate) fn apply_readout_flips(
    words: &mut [u64],
    num_qubits: usize,
    readout: &[Option<ReadoutError>],
    rng: &mut ChaCha8Rng,
) {
    if readout.is_empty() {
        return;
    }
    let limit = num_qubits.min(readout.len());
    for (q, ro) in readout.iter().enumerate().take(limit) {
        let Some(err) = ro else { continue };
        let w = q >> 6;
        let mask = 1u64 << (q & 63);
        let bit = (words[w] & mask) != 0;
        let flip_p = if bit { err.p10 } else { err.p01 };
        if flip_p > 0.0 && rng.random::<f64>() < flip_p {
            words[w] ^= mask;
        }
    }
}

/// Build local Pauli suffix instructions (`H` for X, `Sdg + H` for Y) for snapshot `snap`.
fn build_local_pauli_suffix(n: usize, bx: &[u64], bz: &[u64], insts: &mut Vec<Instruction>) {
    insts.clear();
    for q in 0..n {
        let w = q >> 6;
        let mask = 1u64 << (q & 63);
        match ((bx[w] & mask) != 0, (bz[w] & mask) != 0) {
            (true, false) => insts.push(Instruction::Gate {
                gate: Gate::H,
                targets: smallvec![q],
            }),
            (true, true) => {
                insts.push(Instruction::Gate {
                    gate: Gate::Sdg,
                    targets: smallvec![q],
                });
                insts.push(Instruction::Gate {
                    gate: Gate::H,
                    targets: smallvec![q],
                });
            }
            _ => {}
        }
    }
}

/// Draw a single computational-basis outcome from any prepared `Backend` using
/// `rng` without allocating a full shot list.
fn sample_single_outcome(
    backend: &mut dyn Backend,
    n: usize,
    out_words: &mut [u64],
    shot_seed: u64,
    rng: &mut ChaCha8Rng,
) -> Result<()> {
    match backend.backend_ref() {
        crate::backend::BackendRef::Statevector(sv) if !sv.is_gpu_resident() => {
            let idx = sv.sample_born_single(rng.random::<f64>());
            write_outcome_index(out_words, idx);
            return Ok(());
        }
        _ => {}
    }
    if matches!(
        backend.backend_ref(),
        crate::backend::BackendRef::Stabilizer(_)
    ) {
        for q in 0..n {
            backend.apply(&Instruction::Measure {
                qubit: q,
                classical_bit: 0,
            })?;
            if backend.classical_results()[0] {
                out_words[q >> 6] |= 1u64 << (q & 63);
            }
        }
        return Ok(());
    }
    if backend.capabilities().native_sampling {
        let sample = backend.sample_basis_states(1, shot_seed)?;
        let n_words = n.div_ceil(64);
        out_words[..n_words].copy_from_slice(&sample.words()[..n_words]);
        return Ok(());
    }
    let probs = backend.probabilities()?;
    let target = rng.random::<f64>().clamp(0.0, 1.0 - f64::EPSILON);
    let mut cum = 0.0;
    let mut idx = probs.len().saturating_sub(1);
    for (k, &p) in probs.iter().enumerate() {
        cum += p;
        if cum >= target {
            idx = k;
            break;
        }
    }
    write_outcome_index(out_words, idx);
    Ok(())
}

/// Run `num_snapshots` noisy shadow trajectories on pure-state backends (past
/// the density-matrix cap) for LocalPauli, DerandomizedPauli, or GlobalClifford.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_noisy_shadow_trajectories(
    backend_factory: impl Fn(u64) -> Box<dyn Backend> + Sync,
    circuit: &Circuit,
    prep_noise: Option<&NoiseModel>,
    suffix_noise: Option<&NoiseBuilder>,
    ensemble: &ShadowEnsemble,
    num_snapshots: usize,
    seed: u64,
    force_serial: bool,
    route: ResolvedBackend,
    metadata: RunMetadata,
) -> Result<ClassicalShadow> {
    let n = circuit.num_qubits;
    let n_words = n.div_ceil(64);

    // Precompute bases for LocalPauli / DerandomizedPauli.
    let local_bases: Option<(Vec<u64>, Vec<u64>, PauliSchedule)> = match ensemble {
        ShadowEnsemble::LocalPauli => {
            let (bx, bz) = sample_local_pauli_bases(n, num_snapshots, seed);
            Some((bx, bz, PauliSchedule::Uniform))
        }
        ShadowEnsemble::DerandomizedPauli { observable, eta } => {
            let (bx, bz) = derandomize_local_pauli_bases(n, observable, num_snapshots, *eta)?;
            Some((bx, bz, PauliSchedule::Derandomized))
        }
        ShadowEnsemble::GlobalClifford => None,
    };

    let empty_noise = NoiseModel {
        after_gate: vec![Vec::new(); circuit.noise_slot_count()],
        readout: Vec::new(),
    };
    let effective_prep = prep_noise.unwrap_or(&empty_noise);
    let prepared_prep = PreparedNoise::new(effective_prep);

    // Resolve readout error: suffix_noise readout (if any) layers after prep_noise readout.
    let probe_empty = Circuit::new(n, n);
    let suffix_ro: Vec<Option<ReadoutError>> = match suffix_noise {
        Some(builder) => builder.build(&probe_empty)?.readout,
        None => Vec::new(),
    };

    let fused_clean = if num_snapshots > 0 && !circuit.instructions.is_empty() {
        let probe = backend_factory(crate::rng::mix_seed(seed, 0));
        pre_fuse_clean(probe.as_ref(), circuit)
    } else {
        None
    };

    let mut outcomes = vec![0u64; num_snapshots * n_words];

    let run_one = |held: &mut Option<Box<dyn Backend>>,
                   suffix_circ: &mut Circuit,
                   snap: usize,
                   out_words: &mut [u64]|
     -> Result<()> {
        let shot_seed = crate::rng::mix_seed(seed, snap);
        let mut fresh_backend;
        let backend: &mut dyn Backend =
            if held.as_mut().is_some_and(|b| b.reseed_for_shot(shot_seed)) {
                held.as_mut().unwrap().as_mut()
            } else {
                *held = None;
                fresh_backend = backend_factory(shot_seed);
                fresh_backend.as_mut()
            };
        backend.init(n, circuit.num_classical_bits.max(1))?;
        let mut n_rng = noise_rng(shot_seed);

        // 1. State-preparation circuit U under prep_noise.
        if !circuit.instructions.is_empty() {
            evolve_noisy_with_clean(
                backend,
                circuit,
                &prepared_prep,
                0,
                &[],
                fused_clean.as_ref(),
                &mut n_rng,
            )?;
        }

        // 2. Random measurement unitary V_i (plus optional suffix_noise gate channels).
        let mut pauli_x_flip: Option<Vec<u64>> = None;
        if let Some((bx, bz, _)) = &local_bases {
            build_local_pauli_suffix(
                n,
                &bx[snap * n_words..(snap + 1) * n_words],
                &bz[snap * n_words..(snap + 1) * n_words],
                &mut suffix_circ.instructions,
            );
        } else {
            let spec = GlobalCliffordData::clifford_spec(seed, n, snap);
            suffix_circ.instructions.clear();
            if suffix_noise.is_some() {
                // Include Pauli layer explicitly when gate noise acts on suffix gates.
                spec.push_instructions(&mut suffix_circ.instructions);
            } else {
                spec.push_instructions_without_pauli(&mut suffix_circ.instructions);
                pauli_x_flip = Some(spec.pauli_x);
            }
        }

        if !suffix_circ.instructions.is_empty() {
            if let Some(builder) = suffix_noise {
                let s_model = builder.build(suffix_circ)?;
                let s_prep = PreparedNoise::new(&s_model);
                evolve_noisy_with_clean(backend, suffix_circ, &s_prep, 0, &[], None, &mut n_rng)?;
            } else {
                backend.apply_instructions(&suffix_circ.instructions)?;
            }
        }

        // 3. Draw Born sample on stream 0, apply trailing Pauli X flip & readout noise.
        let born_seed = crate::rng::mix_seed(seed ^ BORN_SEED_SALT, snap);
        let mut b_rng = ChaCha8Rng::seed_from_u64(born_seed);
        sample_single_outcome(backend, n, out_words, born_seed, &mut b_rng)?;
        if let Some(px) = pauli_x_flip {
            xor_outcome_with_pauli_x(out_words, &px);
        }
        apply_readout_flips(out_words, n, &effective_prep.readout, &mut n_rng);
        apply_readout_flips(out_words, n, &suffix_ro, &mut n_rng);
        Ok(())
    };

    #[cfg(not(feature = "parallel"))]
    let _ = (force_serial, route);

    #[cfg(feature = "parallel")]
    if !force_serial && num_snapshots >= 4 && trajectories_split(route, n) {
        outcomes
            .par_chunks_mut(n_words)
            .enumerate()
            .try_for_each_init(
                || {
                    (
                        Some(backend_factory(crate::rng::mix_seed(seed, 0))),
                        Circuit::new(n, 0),
                    )
                },
                |(held, suffix_circ), (snap, out_words)| {
                    with_serial_kernels(|| run_one(held, suffix_circ, snap, out_words))
                },
            )?;
    } else {
        let mut held = (num_snapshots > 0).then(|| backend_factory(crate::rng::mix_seed(seed, 0)));
        let mut suffix_circ = Circuit::new(n, 0);
        for snap in 0..num_snapshots {
            run_one(
                &mut held,
                &mut suffix_circ,
                snap,
                &mut outcomes[snap * n_words..(snap + 1) * n_words],
            )?;
        }
    }

    #[cfg(not(feature = "parallel"))]
    {
        let mut held = (num_snapshots > 0).then(|| backend_factory(crate::rng::mix_seed(seed, 0)));
        let mut suffix_circ = Circuit::new(n, 0);
        for snap in 0..num_snapshots {
            run_one(
                &mut held,
                &mut suffix_circ,
                snap,
                &mut outcomes[snap * n_words..(snap + 1) * n_words],
            )?;
        }
    }

    match local_bases {
        Some((bx, bz, schedule)) => {
            finish_local_pauli(n, num_snapshots, seed, bx, bz, outcomes, schedule, metadata)
        }
        None => finish_global_clifford(n, num_snapshots, seed, outcomes, metadata),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::stabilizer::StabilizerBackend;
    use crate::circuit::noise::{NoiseChannel, NoiseEvent};
    use crate::engines::shadow::storage::ShadowData;
    use crate::limits::ResolvedLimits;
    use crate::pauli::PauliTerm;

    fn noisy_clifford_circuit_and_model() -> (Circuit, NoiseModel) {
        let mut c = Circuit::new(4, 0);
        c.add_gate(Gate::H, &[0]);
        c.add_gate(Gate::Cx, &[0, 1]);
        c.add_gate(Gate::H, &[2]);
        c.add_gate(Gate::Cx, &[2, 3]);
        c.add_gate(Gate::Cx, &[1, 2]);

        let mut after_gate = vec![Vec::new(); c.noise_slot_count()];
        after_gate[0].push(NoiseEvent {
            qubits: smallvec![0],
            channel: NoiseChannel::Depolarizing { p: 0.05 },
        });
        after_gate[1].push(NoiseEvent {
            qubits: smallvec![0, 1],
            channel: NoiseChannel::TwoQubitDepolarizing { p: 0.04 },
        });
        after_gate[4].push(NoiseEvent {
            qubits: smallvec![1, 2],
            channel: NoiseChannel::TwoQubitDepolarizing { p: 0.04 },
        });
        let noise = NoiseModel {
            after_gate,
            readout: Vec::new(),
        };
        (c, noise)
    }

    fn run_stab_shadow(
        circuit: &Circuit,
        noise: &NoiseModel,
        ensemble: &ShadowEnsemble,
        num_snapshots: usize,
        seed: u64,
        force_serial: bool,
    ) -> ClassicalShadow {
        let limits = ResolvedLimits::process_default();
        let metadata =
            RunMetadata::approximate(ResolvedBackend::Stabilizer).with_shots(num_snapshots);
        run_noisy_shadow_trajectories(
            move |s| Box::new(StabilizerBackend::with_limits(s, &limits)),
            circuit,
            Some(noise),
            None,
            ensemble,
            num_snapshots,
            seed,
            force_serial,
            ResolvedBackend::Stabilizer,
            metadata,
        )
        .unwrap()
    }

    fn outcome_words(shadow: &ClassicalShadow) -> Vec<u64> {
        let packed = match &shadow.data {
            ShadowData::LocalPauli(d) => &d.outcomes,
            ShadowData::GlobalClifford(d) => &d.outcomes,
        };
        (0..shadow.num_snapshots())
            .flat_map(|s| packed.shot_words(s).iter().copied())
            .collect()
    }

    #[test]
    fn noisy_shadow_stabilizer_serial_matches_default_path() {
        let (c, noise) = noisy_clifford_circuit_and_model();
        let seed = 0x51A7_B112;
        let num_snapshots = 64;

        for ensemble in [ShadowEnsemble::LocalPauli, ShadowEnsemble::GlobalClifford] {
            let serial = run_stab_shadow(&c, &noise, &ensemble, num_snapshots, seed, true);
            let default = run_stab_shadow(&c, &noise, &ensemble, num_snapshots, seed, false);
            assert_eq!(outcome_words(&serial), outcome_words(&default));

            let zz = [PauliTerm::z(0), PauliTerm::z(1)];
            let est_serial = serial.estimate_pauli(&zz, 4).unwrap();
            let est_default = default.estimate_pauli(&zz, 4).unwrap();
            assert_eq!(est_serial, est_default);
        }
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn noisy_shadow_stabilizer_identical_across_single_and_multi_thread_pools() {
        let (c, noise) = noisy_clifford_circuit_and_model();
        let seed = 0xC0FF_EE42;
        let num_snapshots = 128;

        let pool_1 = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();
        let pool_4 = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();

        for ensemble in [ShadowEnsemble::LocalPauli, ShadowEnsemble::GlobalClifford] {
            let s1 = pool_1
                .install(|| run_stab_shadow(&c, &noise, &ensemble, num_snapshots, seed, false));
            let s4 = pool_4
                .install(|| run_stab_shadow(&c, &noise, &ensemble, num_snapshots, seed, false));

            assert_eq!(
                outcome_words(&s1),
                outcome_words(&s4),
                "1-thread and 4-thread pools produced different outcomes for {}",
                s1.ensemble_name()
            );

            for obs in [
                vec![PauliTerm::z(0), PauliTerm::z(1)],
                vec![
                    PauliTerm::x(0),
                    PauliTerm::x(1),
                    PauliTerm::x(2),
                    PauliTerm::x(3),
                ],
            ] {
                let e1 = s1.estimate_pauli(&obs, 8).unwrap();
                let e4 = s4.estimate_pauli(&obs, 8).unwrap();
                assert_eq!(e1, e4);
            }
        }
    }
}
