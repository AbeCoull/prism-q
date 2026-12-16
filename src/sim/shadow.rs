//! Classical shadows simulation orchestration and public API re-exports.

pub use crate::engines::shadow::{
    ClassicalShadow, RobustShadowCalibration, ShadowEnsemble, ShadowEstimate,
};

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::backend::Backend;
use crate::backend::density_matrix::DensityMatrixBackend;
use crate::backend::mps::MpsBackend;
use crate::backend::product::ProductStateBackend;
use crate::backend::real_statevector::RealStatevectorBackend;
use crate::backend::stabilizer::StabilizerBackend;
use crate::backend::statevector::StatevectorBackend;
use crate::circuit::noise::{NoiseModel, ReadoutError};
use crate::engines::compiled::PackedShots;
use crate::engines::shadow::acquire::{
    acquire_local_pauli_density_matrix, acquire_local_pauli_density_matrix_with_bases,
    acquire_local_pauli_mps, acquire_local_pauli_mps_with_bases, acquire_local_pauli_product,
    acquire_local_pauli_product_with_bases, acquire_local_pauli_real_statevector,
    acquire_local_pauli_real_statevector_with_bases, acquire_local_pauli_stabilizer,
    acquire_local_pauli_stabilizer_with_bases, acquire_local_pauli_statevector,
    acquire_local_pauli_statevector_with_bases,
};
use crate::engines::shadow::acquire_clifford::{
    acquire_global_clifford_density_matrix, acquire_global_clifford_mps,
    acquire_global_clifford_real_statevector, acquire_global_clifford_stabilizer,
    acquire_global_clifford_statevector,
};
use crate::engines::shadow::derandomize::derandomize_local_pauli_bases;
use crate::engines::shadow::storage::{PauliSchedule, ShadowData};
use crate::engines::trajectory::shadow::{apply_readout_flips, run_noisy_shadow_trajectories};
use crate::error::{PrismError, Result};
use crate::limits::ResolvedLimits;
#[cfg(feature = "gpu")]
use crate::metadata::Placement;
use crate::metadata::{Exactness, RouteRule, RunMetadata};
use crate::sim::dispatch::Accel;
use crate::sim::{RouteRequest, ShadowBackendChoice, ShadowDecision, StartState, backend_metadata};

fn apply_prepared_circuit(
    backend: &mut dyn Backend,
    circuit: &crate::circuit::Circuit,
    start: Option<StartState<'_>>,
) -> Result<()> {
    match start {
        Some(StartState::Amplitudes(amps)) => {
            backend.init_from_amplitudes(amps.to_vec(), circuit.num_classical_bits)?;
        }
        Some(StartState::DensityMatrix(rho)) => {
            backend.init_from_density_matrix(rho.to_vec(), circuit.num_classical_bits)?;
        }
        None => {
            backend.init(circuit.num_qubits, circuit.num_classical_bits)?;
        }
    }
    let expanded = crate::backend::expand_for_backend(backend, circuit);
    let effective = crate::backend::fuse_for_backend(backend, &expanded);
    backend.apply_instructions(&effective.instructions)
}

/// Apply readout flips in place to a completed `ClassicalShadow` (used by the
/// density-matrix exact-mixture route when the `NoiseModel` carries readout error).
fn apply_readout_to_shadow(
    shadow: &mut ClassicalShadow,
    readout: &[Option<ReadoutError>],
    seed: u64,
) -> Result<()> {
    if readout.is_empty() {
        return Ok(());
    }
    let n = shadow.num_qubits;
    let m = shadow.num_snapshots;
    let n_words = n.div_ceil(64);
    let flip_packed = |outcomes: &mut PackedShots| -> Result<()> {
        let mut words = Vec::with_capacity(m * n_words);
        for s in 0..m {
            words.extend_from_slice(outcomes.shot_words(s));
        }
        for s in 0..m {
            let mut rng = ChaCha8Rng::seed_from_u64(crate::rng::mix_seed(seed ^ 0xA0AD_0002, s));
            apply_readout_flips(
                &mut words[s * n_words..(s + 1) * n_words],
                n,
                readout,
                &mut rng,
            );
        }
        *outcomes = PackedShots::try_from_shot_major(words, m, n)?;
        Ok(())
    };
    match &mut shadow.data {
        ShadowData::LocalPauli(d) => flip_packed(&mut d.outcomes),
        ShadowData::GlobalClifford(gc) => flip_packed(&mut gc.outcomes),
    }
}

/// Execute a validated classical shadow decision using prefix-reused or
/// noisy-trajectory acquisition.
pub(super) fn execute_classical_shadows(
    decision: ShadowDecision,
    req: RouteRequest<'_>,
    ensemble: &ShadowEnsemble,
    num_snapshots: usize,
    seed: u64,
) -> Result<ClassicalShadow> {
    let limits: &ResolvedLimits = req.limits;
    let n = req.circuit.num_qubits;

    match decision {
        ShadowDecision::ExactMixture { accel: _, rule } => {
            let model = req
                .noise_model
                .expect("ExactMixture requires a noise model");
            // Evolve state-prep channels without rejecting readout (readout is
            // applied directly to snapshot outcome bits below).
            let prep_only = NoiseModel {
                after_gate: model.after_gate.clone(),
                readout: Vec::new(),
            };
            let dm = crate::sim::noise::evolve_density_matrix(
                req.kind,
                req.circuit,
                Some(&prep_only),
                req.initial_state,
                seed,
                limits,
            )?;
            let metadata = backend_metadata(&dm).with_reason(rule);
            let mut shadow = match ensemble {
                ShadowEnsemble::LocalPauli => {
                    acquire_local_pauli_density_matrix(&dm, num_snapshots, seed, limits, metadata)?
                }
                ShadowEnsemble::DerandomizedPauli { observable, eta } => {
                    let (bx, bz) =
                        derandomize_local_pauli_bases(n, observable, num_snapshots, *eta)?;
                    acquire_local_pauli_density_matrix_with_bases(
                        &dm,
                        bx,
                        bz,
                        num_snapshots,
                        seed,
                        PauliSchedule::Derandomized,
                        limits,
                        metadata,
                    )?
                }
                ShadowEnsemble::GlobalClifford => acquire_global_clifford_density_matrix(
                    &dm,
                    num_snapshots,
                    seed,
                    limits,
                    metadata,
                )?,
            };
            apply_readout_to_shadow(&mut shadow, &model.readout, seed)?;
            Ok(shadow)
        }
        ShadowDecision::NoisyTrajectory { choice, rule } => {
            let resolved = choice.resolved();
            let placement = choice.placement();
            let force_serial = matches!(placement, crate::metadata::Placement::Device);
            let metadata = RunMetadata::new(
                resolved,
                Exactness::Approximate {
                    fidelity_lower_bound: None,
                },
                placement,
            )
            .with_reason(rule)
            .with_shots(num_snapshots);
            let limits_copy = *limits;
            let factory = move |s: u64| -> Box<dyn Backend> {
                match &choice {
                    ShadowBackendChoice::Statevector { accel } => match accel {
                        Accel::Cpu => Box::new(StatevectorBackend::with_limits(s, &limits_copy)),
                        #[cfg(feature = "gpu")]
                        Accel::Gpu { context, soft } => {
                            let b = StatevectorBackend::with_limits(s, &limits_copy);
                            if *soft {
                                Box::new(b.with_gpu_auto(context.clone()))
                            } else {
                                Box::new(b.with_gpu(context.clone()))
                            }
                        }
                    },
                    ShadowBackendChoice::Stabilizer { .. } => {
                        Box::new(StabilizerBackend::with_limits(s, &limits_copy))
                    }
                    ShadowBackendChoice::Mps { max_bond_dim } => {
                        Box::new(MpsBackend::with_limits(s, *max_bond_dim, &limits_copy))
                    }
                    _ => unreachable!(
                        "noisy trajectory only routes to Statevector, Stabilizer, or Mps"
                    ),
                }
            };
            run_noisy_shadow_trajectories(
                factory,
                req.circuit,
                req.noise_model,
                req.shadow_noise,
                ensemble,
                num_snapshots,
                seed,
                force_serial,
                resolved,
                metadata,
            )
        }
        ShadowDecision::Backend { choice, rule } => match choice {
            ShadowBackendChoice::Statevector { accel } => {
                let mut sv = match accel {
                    Accel::Cpu => StatevectorBackend::with_limits(seed, limits),
                    #[cfg(feature = "gpu")]
                    Accel::Gpu { context, soft } => {
                        let b = StatevectorBackend::with_limits(seed, limits);
                        if soft {
                            b.with_gpu_auto(context)
                        } else {
                            b.with_gpu(context)
                        }
                    }
                };
                apply_prepared_circuit(&mut sv, req.circuit, req.initial_state)?;
                let metadata = backend_metadata(&sv).with_reason(rule);
                match ensemble {
                    ShadowEnsemble::LocalPauli => {
                        acquire_local_pauli_statevector(&sv, num_snapshots, seed, limits, metadata)
                    }
                    ShadowEnsemble::DerandomizedPauli { observable, eta } => {
                        let (bx, bz) =
                            derandomize_local_pauli_bases(n, observable, num_snapshots, *eta)?;
                        acquire_local_pauli_statevector_with_bases(
                            &sv,
                            bx,
                            bz,
                            num_snapshots,
                            seed,
                            PauliSchedule::Derandomized,
                            limits,
                            metadata,
                        )
                    }
                    ShadowEnsemble::GlobalClifford => acquire_global_clifford_statevector(
                        &sv,
                        num_snapshots,
                        seed,
                        limits,
                        metadata,
                    ),
                }
            }
            ShadowBackendChoice::RealStatevector => {
                let mut rsv = RealStatevectorBackend::with_limits(seed, limits);
                apply_prepared_circuit(&mut rsv, req.circuit, req.initial_state)?;
                let metadata = backend_metadata(&rsv).with_reason(rule);
                match ensemble {
                    ShadowEnsemble::LocalPauli => acquire_local_pauli_real_statevector(
                        &rsv,
                        num_snapshots,
                        seed,
                        limits,
                        metadata,
                    ),
                    ShadowEnsemble::DerandomizedPauli { observable, eta } => {
                        let (bx, bz) =
                            derandomize_local_pauli_bases(n, observable, num_snapshots, *eta)?;
                        acquire_local_pauli_real_statevector_with_bases(
                            &rsv,
                            bx,
                            bz,
                            num_snapshots,
                            seed,
                            PauliSchedule::Derandomized,
                            limits,
                            metadata,
                        )
                    }
                    ShadowEnsemble::GlobalClifford => acquire_global_clifford_real_statevector(
                        &rsv,
                        num_snapshots,
                        seed,
                        limits,
                        metadata,
                    ),
                }
            }
            ShadowBackendChoice::Mps { max_bond_dim } => {
                let mut mps = MpsBackend::with_limits(seed, max_bond_dim, limits);
                apply_prepared_circuit(&mut mps, req.circuit, req.initial_state)?;
                let metadata = backend_metadata(&mps).with_reason(rule);
                match ensemble {
                    ShadowEnsemble::LocalPauli => {
                        acquire_local_pauli_mps(&mut mps, num_snapshots, seed, metadata)
                    }
                    ShadowEnsemble::DerandomizedPauli { observable, eta } => {
                        let (bx, bz) =
                            derandomize_local_pauli_bases(n, observable, num_snapshots, *eta)?;
                        acquire_local_pauli_mps_with_bases(
                            &mut mps,
                            bx,
                            bz,
                            num_snapshots,
                            seed,
                            PauliSchedule::Derandomized,
                            metadata,
                        )
                    }
                    ShadowEnsemble::GlobalClifford => {
                        acquire_global_clifford_mps(&mps, num_snapshots, seed, metadata)
                    }
                }
            }
            ShadowBackendChoice::Stabilizer { accel } => {
                let mut stab = match accel {
                    Accel::Cpu => StabilizerBackend::with_limits(seed, limits),
                    #[cfg(feature = "gpu")]
                    Accel::Gpu { context, soft } => {
                        let b = StabilizerBackend::with_limits(seed, limits);
                        if soft {
                            b.with_gpu_auto(context)
                        } else {
                            b.with_gpu(context)
                        }
                    }
                };
                apply_prepared_circuit(&mut stab, req.circuit, req.initial_state)?;
                let metadata = backend_metadata(&stab).with_reason(rule);
                match ensemble {
                    ShadowEnsemble::LocalPauli => {
                        acquire_local_pauli_stabilizer(&stab, num_snapshots, seed, limits, metadata)
                    }
                    ShadowEnsemble::DerandomizedPauli { observable, eta } => {
                        let (bx, bz) =
                            derandomize_local_pauli_bases(n, observable, num_snapshots, *eta)?;
                        acquire_local_pauli_stabilizer_with_bases(
                            &stab,
                            bx,
                            bz,
                            num_snapshots,
                            seed,
                            PauliSchedule::Derandomized,
                            limits,
                            metadata,
                        )
                    }
                    ShadowEnsemble::GlobalClifford => acquire_global_clifford_stabilizer(
                        &stab,
                        num_snapshots,
                        seed,
                        limits,
                        metadata,
                    ),
                }
            }
            ShadowBackendChoice::DensityMatrix { accel } => {
                #[cfg(feature = "gpu")]
                let on_gpu = matches!(accel, Accel::Gpu { .. });
                let mut dm = match accel {
                    Accel::Cpu => DensityMatrixBackend::with_limits(seed, limits),
                    #[cfg(feature = "gpu")]
                    Accel::Gpu { context, .. } => {
                        DensityMatrixBackend::with_limits(seed, limits).with_gpu(context)
                    }
                };
                apply_prepared_circuit(&mut dm, req.circuit, req.initial_state)?;
                #[cfg(feature = "gpu")]
                let mut metadata = backend_metadata(&dm).with_reason(rule);
                #[cfg(not(feature = "gpu"))]
                let metadata = backend_metadata(&dm).with_reason(rule);
                #[cfg(feature = "gpu")]
                if on_gpu {
                    metadata.placement = Placement::Device;
                }
                match ensemble {
                    ShadowEnsemble::LocalPauli => acquire_local_pauli_density_matrix(
                        &dm,
                        num_snapshots,
                        seed,
                        limits,
                        metadata,
                    ),
                    ShadowEnsemble::DerandomizedPauli { observable, eta } => {
                        let (bx, bz) =
                            derandomize_local_pauli_bases(n, observable, num_snapshots, *eta)?;
                        acquire_local_pauli_density_matrix_with_bases(
                            &dm,
                            bx,
                            bz,
                            num_snapshots,
                            seed,
                            PauliSchedule::Derandomized,
                            limits,
                            metadata,
                        )
                    }
                    ShadowEnsemble::GlobalClifford => acquire_global_clifford_density_matrix(
                        &dm,
                        num_snapshots,
                        seed,
                        limits,
                        metadata,
                    ),
                }
            }
            ShadowBackendChoice::ProductState => {
                let mut prod = ProductStateBackend::with_limits(seed, limits);
                apply_prepared_circuit(&mut prod, req.circuit, req.initial_state)?;
                let metadata = backend_metadata(&prod).with_reason(rule);
                match ensemble {
                    ShadowEnsemble::LocalPauli => {
                        acquire_local_pauli_product(&prod, num_snapshots, seed, metadata)
                    }
                    ShadowEnsemble::DerandomizedPauli { observable, eta } => {
                        let (bx, bz) =
                            derandomize_local_pauli_bases(n, observable, num_snapshots, *eta)?;
                        acquire_local_pauli_product_with_bases(
                            &prod,
                            bx,
                            bz,
                            num_snapshots,
                            seed,
                            PauliSchedule::Derandomized,
                            metadata,
                        )
                    }
                    ShadowEnsemble::GlobalClifford => unreachable!(
                        "decide_shadow_request restricts ProductState to LocalPauli/DerandomizedPauli"
                    ),
                }
            }
        },
    }
}

/// Memory estimate (bytes) for classical shadow storage + prepared state + scratch.
pub(super) fn shadow_memory_estimate(
    decision: &ShadowDecision,
    n: usize,
    num_snapshots: usize,
) -> (Option<u128>, crate::sim::MemoryEstimateKind) {
    use crate::sim::MemoryEstimateKind;
    let n_words = n.div_ceil(64) as u128;
    let shadow_bytes = (num_snapshots as u128)
        .saturating_mul(n_words)
        .saturating_mul(24);
    let state_bytes: Option<u128> = match decision {
        ShadowDecision::ExactMixture { .. }
        | ShadowDecision::Backend {
            choice: ShadowBackendChoice::DensityMatrix { .. },
            ..
        } => {
            if n <= 30 {
                Some((1u128 << (2 * n)) * 16 * 2)
            } else {
                None
            }
        }
        ShadowDecision::Backend {
            choice: ShadowBackendChoice::Statevector { .. } | ShadowBackendChoice::RealStatevector,
            ..
        }
        | ShadowDecision::NoisyTrajectory {
            choice: ShadowBackendChoice::Statevector { .. },
            ..
        } => {
            if n <= 60 {
                Some((1u128 << n) * 16 * 2)
            } else {
                None
            }
        }
        ShadowDecision::Backend {
            choice: ShadowBackendChoice::Stabilizer { .. },
            ..
        }
        | ShadowDecision::NoisyTrajectory {
            choice: ShadowBackendChoice::Stabilizer { .. },
            ..
        } => {
            let tab = ((2 * n + 1) as u128) * (2 * n_words) * 8;
            Some(tab.saturating_mul(2))
        }
        ShadowDecision::Backend {
            choice: ShadowBackendChoice::ProductState,
            ..
        } => Some((n as u128) * 32),
        ShadowDecision::Backend {
            choice: ShadowBackendChoice::Mps { .. },
            ..
        }
        | ShadowDecision::NoisyTrajectory {
            choice: ShadowBackendChoice::Mps { .. },
            ..
        }
        | ShadowDecision::NoisyTrajectory { .. } => None,
    };
    match state_bytes {
        Some(sb) => (
            Some(sb.saturating_add(shadow_bytes)),
            MemoryEstimateKind::UpperBound,
        ),
        None => (None, MemoryEstimateKind::Unknown),
    }
}

/// Reject circuit instructions unsupported by classical shadows.
pub(super) fn validate_shadow_circuit(
    kind: &crate::sim::BackendKind,
    circuit: &crate::circuit::Circuit,
    allow_reset: bool,
) -> Result<()> {
    for inst in &circuit.instructions {
        match inst {
            crate::circuit::Instruction::Gate { .. }
            | crate::circuit::Instruction::Barrier { .. } => {}
            crate::circuit::Instruction::Reset { .. } if allow_reset => {}
            crate::circuit::Instruction::Reset { .. } => {
                return Err(PrismError::IncompatibleBackend {
                    backend: format!("{kind:?}"),
                    reason: "classical_shadows with mid-circuit resets requires DensityMatrix or a noisy trajectory backend".to_string(),
                });
            }
            crate::circuit::Instruction::Measure { .. }
            | crate::circuit::Instruction::Conditional { .. }
            | crate::circuit::Instruction::Region(_) => {
                return Err(PrismError::IncompatibleBackend {
                    backend: format!("{kind:?}"),
                    reason: "classical_shadows requires a state-preparation circuit without mid-circuit measurements or conditionals".to_string(),
                });
            }
            crate::circuit::Instruction::Save { label, .. } => {
                return Err(PrismError::IncompatibleBackend {
                    backend: format!("{kind:?}"),
                    reason: format!("classical_shadows does not support save point `{label}`"),
                });
            }
        }
    }
    Ok(())
}

pub(super) fn validate_num_snapshots(num_snapshots: usize) -> Result<()> {
    let _ = RouteRule::Default;
    if num_snapshots == 0 {
        return Err(PrismError::InvalidParameter {
            message: "num_snapshots must be at least 1".to_string(),
        });
    }
    Ok(())
}

impl ClassicalShadow {
    /// Reconstruct the `2^k x 2^k` reduced density matrix on `qubits`
    /// (`qubits[0]` is LSB, matching [`ReducedDensityMatrix`](crate::sim::ReducedDensityMatrix)).
    pub fn estimate_reduced_density_matrix(
        &self,
        qubits: &[usize],
    ) -> Result<crate::sim::ReducedDensityMatrix> {
        let (data, metadata) = self.estimate_reduced_density_matrix_raw(qubits)?;
        Ok(crate::sim::ReducedDensityMatrix {
            qubits: qubits.to_vec(),
            data,
            metadata,
        })
    }
}

impl RobustShadowCalibration {
    /// Run a `|0>^n` calibration experiment under measurement-layer gate and
    /// readout noise specified by `noise_builder`.
    pub fn calibrate(
        num_qubits: usize,
        ensemble: ShadowEnsemble,
        noise_builder: &crate::engines::noise::NoiseBuilder,
        num_snapshots: usize,
        seed: u64,
        max_weight: usize,
    ) -> Result<Self> {
        let empty = crate::circuit::Circuit::new(num_qubits, 0);
        let cal_shadow = crate::sim::simulate(&empty)
            .shadow_noise(noise_builder)
            .seed(seed)
            .classical_shadows(ensemble, num_snapshots)?;
        Self::from_calibration_shadow(&cal_shadow, max_weight)
    }

    /// Run a `|0>^n` calibration experiment under per-qubit readout error alone.
    pub fn calibrate_with_readout(
        num_qubits: usize,
        ensemble: ShadowEnsemble,
        readout: Vec<Option<ReadoutError>>,
        num_snapshots: usize,
        seed: u64,
        max_weight: usize,
    ) -> Result<Self> {
        let empty = crate::circuit::Circuit::new(num_qubits, 0);
        let model = NoiseModel {
            after_gate: Vec::new(),
            readout,
        };
        let cal_shadow = crate::sim::simulate(&empty)
            .noise(&model)
            .seed(seed)
            .classical_shadows(ensemble, num_snapshots)?;
        Self::from_calibration_shadow(&cal_shadow, max_weight)
    }
}
