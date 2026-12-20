//! Execution paths for native QEC programs: the packed compiled Clifford
//! runner and the routing between it and the reference runner for `EXP_VAL`
//! and noisy programs.

#[cfg(feature = "bench-internal")]
use super::noise::{QecCompiledNoiseSampler, compile_qec_noisy_sampler};
use super::noise::{QecParityNoise, feedforward_body_letter, feedforward_body_rejection};
use super::reference::QecReference;
use super::reference_runner::run_qec_program_reference;
use super::{
    QecObservableEstimate, QecOp, QecOptions, QecProgram, QecSampleResult,
    append_basis_to_z_rotation, append_mpp_parity_rotations, append_z_to_basis_rotation,
    ensure_lowered_record_count, qec_lowered_num_qubits, qec_non_clifford_error,
};
use crate::circuit::Circuit;
use crate::error::{PrismError, Result};
use crate::gates::Gate;
#[cfg(feature = "bench-internal")]
use crate::sim::compiled::CompiledDetectorSampler;
#[cfg(any(test, feature = "bench-internal"))]
use crate::sim::compiled::compile_detector_sampler;
use crate::sim::compiled::{PackedShots, ShotLayout};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Run a native QEC program through the scalable compiled Clifford path.
///
/// Lowers the program into the packed compiled sampler, so sampling cost grows with the
/// number of measurement records rather than `2^n`. Supports Clifford gates, basis resets
/// and measurements, `MPP`, detectors, observables, and postselection. Active Pauli noise
/// compiles into packed sensitivity rows XORed onto the noiseless records.
///
/// A `FEEDFORWARD` whose body holds only Pauli gates (`X`, `Y`, `Z`, `I`) samples here
/// too. Its Pauli flips a fixed set of later records, so once noise lands, each
/// correction in op order XORs that set into the shots where its predicate holds; a
/// predicate reads records that earlier corrections flipped. Detectors, observables,
/// and postselection read the corrected records. A body with any other gate or a
/// reset is rejected, and [`run_qec_program_reference`] runs it; a feed-forward in a
/// program with leakage annotations is rejected outright.
///
/// Programs with `EXP_VAL` ops are routed instead, with estimates in
/// [`QecSampleResult::expectation_values`]:
/// - With active noise, a program with no measurement records or postselection that fits
///   the density-matrix cap is estimated exactly as `Tr(rho P)` with `variance` `0.0`;
///   every other noisy program runs through [`run_qec_program_reference`]. A program
///   with leakage annotations is rejected, since no runner estimates under leakage.
/// - A noiseless program with detectors splits into a packed sampling run and an
///   analytical estimator run, falling back to the reference runner when either half
///   cannot lower.
/// - Otherwise the analytical Auto T-strategy ladder evaluates it. A program its lowering
///   refuses, such as one with a `FEEDFORWARD`, a measured qubit reused without a reset,
///   or a gate on three or more qubits, runs through [`run_qec_program_reference`] when
///   it is no wider than [`Limits::max_qec_reference_qubits`](crate::Limits), resolved
///   from the process default and the environment.
///
/// Limitations:
/// - Non-Clifford gates are rejected on the packed path; the `EXP_VAL` route accepts them.
/// - With noise, a measured qubit must be `Reset` before a later gate reuses it, since
///   the noisy lowering defers measurements to terminal records; a noiseless program may
///   reuse it. Reuse after a non-Z basis measurement is rejected, because it also leaves
///   the qubit in the Z frame.
/// - [`QecOptions::chunk_size`] bounds the per-batch shot count; with
///   `keep_measurements: false` peak memory stays at one chunk of records, plus the
///   record flips of one 8192-shot noise unit while chunks split it.
/// - With `keep_measurements: false`, no postselection or feed-forward, and detectors
///   and observables fixed in the noiseless circuit, detector and observable bits are
///   sampled without measurement records, matching the record path bit for bit at the
///   same seed.
///
/// Noise draws in fixed units of 8192 shots, each from its own stream of the seed, so
/// seeded noise depends on neither `chunk_size` nor the thread count. Noiseless records
/// that are random in the circuit still draw per chunk.
///
/// Detector and observable bits, and the logical errors counted from them, are measured
/// against [`QecOptions::detector_reference`], by default the noiseless reference run.
/// Each call compiles the program; [`QecProgram::compile_sampler`] compiles once for
/// repeated sampling and draws the same shots at the same seed.
///
/// # Examples
///
/// One noiseless round of a three-qubit repetition-code memory. Every
/// measurement is deterministic, so no accepted shot flips the observable.
///
/// ```
/// use prism_q::{QecOptions, QecProgram, run_qec_program};
///
/// let mut program = QecProgram::from_text(
///     "R 0 1 2
///      CX 0 1 2 1
///      MR 1
///      DETECTOR rec[-1]
///      M 0 2
///      OBSERVABLE_INCLUDE(0) rec[-1] rec[-2]",
/// )?;
/// program.set_options(QecOptions {
///     shots: 64,
///     seed: 42,
///     ..QecOptions::default()
/// });
/// let result = run_qec_program(&program)?;
/// assert_eq!(result.accepted_shots, 64);
/// assert_eq!(result.logical_errors, vec![0]);
/// # Ok::<(), prism_q::PrismError>(())
/// ```
pub fn run_qec_program(program: &QecProgram) -> Result<QecSampleResult> {
    crate::limits::ResolvedLimits::process_default().validate()?;
    super::validate_measured_qubit_reuse(program)?;
    if program.num_expectation_values() > 0 {
        super::validate_qec_exp_val_placement(program)?;
        let has_active_noise = program.ops().iter().any(QecOp::is_active_noise);
        if has_active_noise {
            return run_qec_program_noisy_exp_val(program);
        }
        if program.num_detectors() > 0 {
            return run_qec_program_detectors_and_exp_val(program);
        }
        return super::t_sampler::run_qec_program_auto_or_reference(program);
    }
    program
        .compile_validated_sampler()?
        .sample(program.options().shots, None)
}

/// Execution for `EXP_VAL` programs carrying active noise.
///
/// Eligible programs are estimated exactly on the density-matrix backend as `Tr(rho P)`,
/// the value the reference runner approximates by averaging per-shot expectations, with
/// variance `0.0`. A program is eligible when it produces no measurement records (`M`
/// and `MPP` collapse the state per shot, and the mixed state holds no record stream),
/// has no postselection (which conditions on an accepted subensemble, while `Tr(rho P)`
/// is unconditioned), and fits `PRISM_MAX_DM_QUBITS` (the backend stores `4^n`
/// amplitudes).
///
/// Resets are eligible: both paths implement `rho -> |0><0| (x) tr_q rho` per the
/// [`Backend::reset`](crate::backend::Backend::reset) contract, the reference runner as one
/// sampled trajectory per shot, so its shot mean still converges to `Tr(rho P)`. Anything
/// else, including a lowering or oracle error, falls back to [`run_qec_program_reference`].
fn run_qec_program_noisy_exp_val(program: &QecProgram) -> Result<QecSampleResult> {
    qec_runner_chunk_size(program.options())?;
    if program.has_leakage() {
        return Err(PrismError::IncompatibleBackend {
            backend: "QEC EXP_VAL estimator".to_string(),
            reason: "no QEC runner estimates `EXP_VAL` under leakage annotations (`LEAK`, \
                     `SEEP`, `LEAK_TRANSPORT`); drop the `EXP_VAL` ops to sample the leakage \
                     through `run_qec_program`, or drop the annotations to estimate"
                .to_string(),
        });
    }
    if program.num_measurements() > 0
        || !program.postselection_rows()?.is_empty()
        || program.num_qubits()
            > crate::limits::ResolvedLimits::process_default()
                .density_matrix_qubits
                .value
    {
        return run_qec_program_reference(program);
    }
    let Ok((circuit, noise)) = super::noise::lower_qec_program_to_density_matrix(program) else {
        return run_qec_program_reference(program);
    };
    let exp_val_ops = program.expectation_value_ops();
    let observables: Vec<_> = exp_val_ops
        .iter()
        .map(|(terms, _)| super::qec_terms_to_pauli(terms))
        .collect();
    let Ok(values) = crate::sim::noise::density_matrix_expectation_values(
        &circuit,
        &observables,
        Some(&noise),
        program.options().seed,
    ) else {
        return run_qec_program_reference(program);
    };

    let shots = program.options().shots;
    let measurements = PackedShots::from_shot_major(Vec::new(), shots, 0);
    let result = qec_result_from_measurements(program, measurements)?;
    let estimates = exp_val_ops
        .iter()
        .zip(&values)
        .map(|(&(_, coefficient), value)| QecObservableEstimate {
            mean: coefficient * value,
            variance: 0.0,
            num_shots: shots,
        })
        .collect();
    Ok(result.with_expectation_values(estimates))
}

/// Split execution for noiseless `EXP_VAL` programs with detectors.
///
/// Detectors are record metadata and do not affect the state, so the two
/// halves compose: the packed compiled sampler runs the program without its
/// `EXP_VAL` ops (real sampled measurement, detector, and observable
/// records), and the analytical ladder runs the program without its
/// detectors (exact estimates). When either half cannot run, for example
/// non-Clifford gates on the packed half, the whole program falls back to
/// [`run_qec_program_reference`].
fn run_qec_program_detectors_and_exp_val(program: &QecProgram) -> Result<QecSampleResult> {
    let sampling_ops = program
        .ops()
        .iter()
        .filter(|op| !matches!(op, QecOp::ExpectationValue { .. }))
        .cloned()
        .collect();
    let estimator_ops = program
        .ops()
        .iter()
        .filter(|op| !matches!(op, QecOp::Detector { .. }))
        .cloned()
        .collect();
    let sampling_program =
        QecProgram::from_ops(program.num_qubits(), program.options(), sampling_ops)?;
    let estimator_program =
        QecProgram::from_ops(program.num_qubits(), program.options(), estimator_ops)?;
    let Ok(sampled) = run_qec_program(&sampling_program) else {
        return run_qec_program_reference(program);
    };
    let Ok(estimated) = super::t_sampler::run_qec_program_with_strategy(
        &estimator_program,
        super::t_sampler::QecTStrategy::Auto,
    ) else {
        return run_qec_program_reference(program);
    };
    let estimates = estimated
        .expectation_values
        .expect("analytical ladder attaches estimates for EXP_VAL programs");
    Ok(sampled.with_expectation_values(estimates))
}

/// The [`run_qec_program`] packed path in stages, so benchmarks can time compile,
/// sampling, noise, projection, and counting separately. `bench-internal` only.
#[cfg(feature = "bench-internal")]
pub(crate) struct QecProfiledSampler {
    sampler: QecProfiledMeasurementSampler,
    num_measurements: usize,
    detector_rows: Vec<Vec<usize>>,
    observable_rows: Vec<Vec<usize>>,
    postselection_rows: Vec<(Vec<usize>, bool)>,
    keep_measurements: bool,
}

#[cfg(feature = "bench-internal")]
#[allow(clippy::large_enum_variant)]
enum QecProfiledMeasurementSampler {
    Empty,
    Clean(CompiledDetectorSampler),
    Noisy(QecCompiledNoiseSampler),
}

/// Postselection and logical-error counts; public only under `bench-internal`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QecProfiledCounts {
    /// Shots accepted after postselection.
    pub accepted_shots: usize,
    /// Shots discarded by postselection.
    pub discarded_shots: usize,
    /// Per-observable logical error counts among accepted shots.
    pub logical_errors: Vec<u64>,
}

/// Compile a native QEC program into a staged sampler for benchmarks.
#[cfg(feature = "bench-internal")]
pub(crate) fn compile_qec_profiled_sampler(program: &QecProgram) -> Result<QecProfiledSampler> {
    crate::limits::ResolvedLimits::process_default().validate()?;
    let (has_noise, has_feedforward) = validate_qec_compiled_program(program)?;
    qec_runner_chunk_size(program.options())?;

    let detector_rows = program.detector_rows()?;
    let observable_rows = program.observable_rows()?;
    let postselection_rows = program.postselection_rows()?;
    let num_measurements = program.num_measurements();
    let sampler = if num_measurements == 0 {
        QecProfiledMeasurementSampler::Empty
    } else if has_noise || has_feedforward {
        QecProfiledMeasurementSampler::Noisy(compile_qec_noisy_sampler(program)?)
    } else {
        let circuit = lower_qec_program_to_clifford_circuit(program)?;
        QecProfiledMeasurementSampler::Clean(compile_detector_sampler(
            &circuit,
            detector_rows.clone(),
            observable_rows.clone(),
            program.options().seed,
        )?)
    };

    Ok(QecProfiledSampler {
        sampler,
        num_measurements,
        detector_rows,
        observable_rows,
        postselection_rows,
        keep_measurements: program.options().keep_measurements,
    })
}

#[cfg(feature = "bench-internal")]
impl QecProfiledSampler {
    pub(crate) fn num_measurements(&self) -> usize {
        self.num_measurements
    }

    pub(crate) fn num_detectors(&self) -> usize {
        self.detector_rows.len()
    }

    pub(crate) fn num_observables(&self) -> usize {
        self.observable_rows.len()
    }

    pub(crate) fn num_postselections(&self) -> usize {
        self.postselection_rows.len()
    }

    /// Whether active Pauli-noise or feed-forward rows were compiled.
    pub(crate) fn has_noise(&self) -> bool {
        matches!(self.sampler, QecProfiledMeasurementSampler::Noisy(_))
    }

    pub(crate) fn sample_noiseless_measurements_packed(
        &mut self,
        num_shots: usize,
    ) -> Result<PackedShots> {
        match &mut self.sampler {
            QecProfiledMeasurementSampler::Empty => Ok(PackedShots::from_shot_major(
                Vec::new(),
                num_shots,
                self.num_measurements,
            )),
            QecProfiledMeasurementSampler::Clean(sampler) => {
                sampler.sample_measurements_packed(num_shots)
            }
            QecProfiledMeasurementSampler::Noisy(sampler) => {
                sampler.sample_noiseless_measurements_packed(num_shots)
            }
        }
    }

    /// Apply compiled Pauli-noise and feed-forward rows; a sampler without either returns
    /// `measurements` as is.
    pub(crate) fn apply_noise_to_measurements(
        &mut self,
        measurements: PackedShots,
    ) -> Result<PackedShots> {
        match &mut self.sampler {
            QecProfiledMeasurementSampler::Noisy(sampler) => {
                let shots = measurements.num_shots();
                sampler.apply_noise_to_measurements(measurements, 0, shots)
            }
            QecProfiledMeasurementSampler::Empty | QecProfiledMeasurementSampler::Clean(_) => {
                Ok(measurements)
            }
        }
    }

    /// Sample measurement records with compiled noise applied.
    pub(crate) fn sample_measurements_packed(&mut self, num_shots: usize) -> Result<PackedShots> {
        let measurements = self.sample_noiseless_measurements_packed(num_shots)?;
        self.apply_noise_to_measurements(measurements)
    }

    /// Project detector parity rows from measurement records.
    pub(crate) fn detector_records(&self, measurements: &PackedShots) -> Result<PackedShots> {
        validate_qec_measurement_shape(
            "QEC detector projection input",
            measurements,
            measurements.num_shots(),
            self.num_measurements,
        )?;
        parity_rows_or_empty(measurements, &self.detector_rows)
    }

    /// Project observable parity rows from measurement records.
    pub(crate) fn observable_records(&self, measurements: &PackedShots) -> Result<PackedShots> {
        validate_qec_measurement_shape(
            "QEC observable projection input",
            measurements,
            measurements.num_shots(),
            self.num_measurements,
        )?;
        parity_rows_or_empty(measurements, &self.observable_rows)
    }

    /// Count postselection survivors and logical errors from packed records.
    pub(crate) fn postselection_and_logical_counts(
        &self,
        measurements: &PackedShots,
        observables: &PackedShots,
    ) -> Result<QecProfiledCounts> {
        validate_qec_measurement_shape(
            "QEC postselection input",
            measurements,
            observables.num_shots(),
            self.num_measurements,
        )?;
        validate_qec_measurement_shape(
            "QEC logical count observable input",
            observables,
            measurements.num_shots(),
            self.observable_rows.len(),
        )?;
        qec_count_postselection_and_logical(
            observables.num_shots(),
            &self.postselection_rows,
            measurements,
            observables,
        )
    }

    /// Build the regular QEC result from staged measurement records.
    pub(crate) fn result_from_measurements(
        &self,
        measurements: PackedShots,
    ) -> Result<QecSampleResult> {
        qec_result_from_measurement_rows(
            QecResultShape {
                num_measurements: self.num_measurements,
                keep_measurements: self.keep_measurements,
                detector_rows: &self.detector_rows,
                observable_rows: &self.observable_rows,
                postselection_rows: &self.postselection_rows,
                herald_records: &[],
                reference: None,
            },
            measurements.num_shots(),
            measurements,
        )
    }
}

/// Build the result of the shots in `all_measurements`, measured against the program's
/// reference run on the stabilizer tableau.
pub(super) fn qec_result_from_measurements(
    program: &QecProgram,
    all_measurements: PackedShots,
) -> Result<QecSampleResult> {
    let detector_rows = program.detector_rows()?;
    let observable_rows = program.observable_rows()?;
    let postselection_rows = program.postselection_rows()?;
    let herald_records = if program.has_leakage() {
        Vec::new()
    } else {
        program.herald_records()
    };
    let reference = super::reference::program_reference(program)?;
    qec_result_from_measurement_rows(
        QecResultShape {
            num_measurements: program.num_measurements(),
            keep_measurements: program.options().keep_measurements,
            detector_rows: &detector_rows,
            observable_rows: &observable_rows,
            postselection_rows: &postselection_rows,
            herald_records: &herald_records,
            reference: reference.as_ref(),
        },
        program.options().shots,
        all_measurements,
    )
}

/// What turns sampled measurement records into a [`QecSampleResult`].
#[derive(Clone, Copy)]
pub(super) struct QecResultShape<'a> {
    pub(super) num_measurements: usize,
    pub(super) keep_measurements: bool,
    pub(super) detector_rows: &'a [Vec<usize>],
    pub(super) observable_rows: &'a [Vec<usize>],
    pub(super) postselection_rows: &'a [(Vec<usize>, bool)],
    pub(super) herald_records: &'a [usize],
    /// XORed into detectors and observables before logical errors are counted.
    pub(super) reference: Option<&'a QecReference>,
}

pub(super) fn qec_result_from_measurement_rows(
    shape: QecResultShape<'_>,
    shots: usize,
    all_measurements: PackedShots,
) -> Result<QecSampleResult> {
    let QecResultShape {
        num_measurements,
        keep_measurements,
        detector_rows,
        observable_rows,
        postselection_rows,
        herald_records,
        reference,
    } = shape;
    validate_qec_measurement_shape(
        "QEC measurement sample",
        &all_measurements,
        shots,
        num_measurements,
    )?;
    let mut detectors = parity_rows_or_empty(&all_measurements, detector_rows)?;
    let mut observables = parity_rows_or_empty(&all_measurements, observable_rows)?;
    if let Some(reference) = reference {
        reference.apply(&mut detectors, &mut observables);
    }
    let counts = qec_count_postselection_and_logical(
        shots,
        postselection_rows,
        &all_measurements,
        &observables,
    )?;
    let heralds = if herald_records.is_empty() {
        None
    } else {
        Some(super::herald_dem::extract_record_columns(
            herald_records,
            &all_measurements,
        )?)
    };
    let measurements = if keep_measurements {
        all_measurements
    } else {
        PackedShots::from_meas_major(Vec::new(), 0, num_measurements)
    };

    let result = QecSampleResult::new_with_total_shots(
        shots,
        measurements,
        detectors,
        observables,
        counts.accepted_shots,
        counts.discarded_shots,
        counts.logical_errors,
    )?;
    match heralds {
        Some(heralds) => Ok(result.with_heralds(heralds)),
        None => Ok(result),
    }
}

fn validate_qec_measurement_shape(
    label: &str,
    measurements: &PackedShots,
    expected_shots: usize,
    expected_measurements: usize,
) -> Result<()> {
    if measurements.num_shots() == expected_shots
        && measurements.num_measurements() == expected_measurements
    {
        return Ok(());
    }
    Err(PrismError::InvalidParameter {
        message: format!(
            "{label} shape must be {expected_shots} shots by {expected_measurements} records, got {} by {}",
            measurements.num_shots(),
            measurements.num_measurements()
        ),
    })
}

fn qec_count_postselection_and_logical(
    shots: usize,
    postselection_rows: &[(Vec<usize>, bool)],
    all_measurements: &PackedShots,
    observables: &PackedShots,
) -> Result<QecProfiledCounts> {
    if observables.num_shots() != shots {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "QEC observable shot count {} does not match {shots}",
                observables.num_shots()
            ),
        });
    }

    let mut accepted_shots = shots;
    let mut logical_errors = vec![0u64; observables.num_measurements()];
    if postselection_rows.is_empty() {
        add_qec_logical_error_counts(observables, None, &mut logical_errors);
    } else {
        let postselection_only: Vec<Vec<usize>> = postselection_rows
            .iter()
            .map(|(row, _)| row.clone())
            .collect();
        let postselection = all_measurements.parity_rows(&postselection_only)?;
        let accepted = qec_postselection_accept_mask(&postselection, postselection_rows);
        accepted_shots = qec_count_ones(&accepted);
        add_qec_logical_error_counts(observables, Some(&accepted), &mut logical_errors);
    }

    Ok(QecProfiledCounts {
        accepted_shots,
        discarded_shots: shots - accepted_shots,
        logical_errors,
    })
}

/// Sample `shots` in chunks of `chunk_size` through `sample_chunk(first_shot, chunk)` and
/// build one result from them, so peak memory holds one chunk of records.
pub(super) fn qec_result_from_measurement_chunks<F>(
    shape: QecResultShape<'_>,
    shots: usize,
    chunk_size: usize,
    mut sample_chunk: F,
) -> Result<QecSampleResult>
where
    F: FnMut(usize, usize) -> Result<PackedShots>,
{
    let QecResultShape {
        num_measurements,
        keep_measurements,
        detector_rows,
        observable_rows,
        postselection_rows,
        herald_records,
        reference,
    } = shape;
    let postselection_only: Vec<Vec<usize>> = postselection_rows
        .iter()
        .map(|(row, _)| row.clone())
        .collect();

    let mut measurement_data = if keep_measurements {
        Vec::with_capacity(shots.saturating_mul(num_measurements.div_ceil(64)))
    } else {
        Vec::new()
    };
    let mut detector_data =
        Vec::with_capacity(shots.saturating_mul(detector_rows.len().div_ceil(64)));
    let mut observable_data =
        Vec::with_capacity(shots.saturating_mul(observable_rows.len().div_ceil(64)));
    let mut herald_data = if !herald_records.is_empty() {
        Vec::with_capacity(shots.saturating_mul(herald_records.len().div_ceil(64)))
    } else {
        Vec::new()
    };
    let mut accepted_shots = 0usize;
    let mut logical_errors = vec![0u64; observable_rows.len()];
    let mut sampled_shots = 0usize;

    while sampled_shots < shots {
        let this_chunk = (shots - sampled_shots).min(chunk_size);
        let measurements = sample_chunk(sampled_shots, this_chunk)?;
        if measurements.num_shots() != this_chunk
            || measurements.num_measurements() != num_measurements
        {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "QEC measurement chunk shape must be {this_chunk} shots by {num_measurements} records, got {} by {}",
                    measurements.num_shots(),
                    measurements.num_measurements()
                ),
            });
        }

        let mut detectors = parity_rows_or_empty(&measurements, detector_rows)?;
        let mut observables = parity_rows_or_empty(&measurements, observable_rows)?;
        if let Some(reference) = reference {
            reference.apply(&mut detectors, &mut observables);
        }

        if postselection_rows.is_empty() {
            accepted_shots += this_chunk;
            add_qec_logical_error_counts(&observables, None, &mut logical_errors);
        } else {
            let postselection = measurements.parity_rows(&postselection_only)?;
            let accepted = qec_postselection_accept_mask(&postselection, postselection_rows);
            accepted_shots += qec_count_ones(&accepted);
            add_qec_logical_error_counts(&observables, Some(&accepted), &mut logical_errors);
        }

        if !herald_records.is_empty() {
            let chunk_heralds =
                super::herald_dem::extract_record_columns(herald_records, &measurements)?;
            chunk_heralds.append_shot_major_to(&mut herald_data);
        }
        if keep_measurements {
            measurements.append_shot_major_to(&mut measurement_data);
        }
        detectors.append_shot_major_to(&mut detector_data);
        observables.append_shot_major_to(&mut observable_data);
        sampled_shots += this_chunk;
    }

    let measurements = if keep_measurements {
        PackedShots::from_shot_major(measurement_data, shots, num_measurements)
    } else {
        PackedShots::from_meas_major(Vec::new(), 0, num_measurements)
    };
    let detectors = PackedShots::from_shot_major(detector_data, shots, detector_rows.len());
    let observables = PackedShots::from_shot_major(observable_data, shots, observable_rows.len());
    let discarded_shots = shots - accepted_shots;

    let result = QecSampleResult::new_with_total_shots(
        shots,
        measurements,
        detectors,
        observables,
        accepted_shots,
        discarded_shots,
        logical_errors,
    )?;
    if herald_records.is_empty() {
        Ok(result)
    } else {
        Ok(result.with_heralds(PackedShots::from_shot_major(
            herald_data,
            shots,
            herald_records.len(),
        )))
    }
}

/// Whether no returned field or postselection reads the measurement records.
pub(super) fn qec_records_unobserved(program: &QecProgram) -> bool {
    !program.options().keep_measurements
        && !program
            .ops()
            .iter()
            .any(|op| matches!(op, QecOp::Postselect { .. }))
}

/// Detector, herald, and observable rows as one parity space: detector `i` is output
/// `i`, herald `h` is output `num_detectors + h` (recycled locally during the backward
/// walk just like detectors), and observable `j` is output `num_detectors + num_heralds + j`.
/// Held as the outputs each measurement record feeds, so projecting a record vector visits
/// only its set bits.
pub(super) struct QecParityProjection {
    record_offsets: Vec<usize>,
    record_outputs: Vec<usize>,
    num_detectors: usize,
    num_heralds: usize,
    num_observables: usize,
    pub(super) words: usize,
}

impl QecParityProjection {
    pub(super) fn new(
        num_measurements: usize,
        detector_rows: &[Vec<usize>],
        observable_rows: &[Vec<usize>],
    ) -> Self {
        Self::with_heralds(num_measurements, detector_rows, observable_rows, &[])
    }

    pub(super) fn with_heralds(
        num_measurements: usize,
        detector_rows: &[Vec<usize>],
        observable_rows: &[Vec<usize>],
        herald_records: &[usize],
    ) -> Self {
        let num_detectors = detector_rows.len();
        let num_heralds = herald_records.len();
        let num_observables = observable_rows.len();
        let num_outputs = num_detectors + num_heralds + num_observables;

        let mut record_offsets = vec![0usize; num_measurements + 1];
        for row in detector_rows {
            for &record in row {
                record_offsets[record + 1] += 1;
            }
        }
        for &record in herald_records {
            record_offsets[record + 1] += 1;
        }
        for row in observable_rows {
            for &record in row {
                record_offsets[record + 1] += 1;
            }
        }
        for record in 0..num_measurements {
            record_offsets[record + 1] += record_offsets[record];
        }
        let mut fill = record_offsets.clone();
        let mut record_outputs = vec![0usize; record_offsets[num_measurements]];
        for (output, row) in detector_rows.iter().enumerate() {
            for &record in row {
                record_outputs[fill[record]] = output;
                fill[record] += 1;
            }
        }
        for (h, &record) in herald_records.iter().enumerate() {
            record_outputs[fill[record]] = num_detectors + h;
            fill[record] += 1;
        }
        for (o, row) in observable_rows.iter().enumerate() {
            let output = num_detectors + num_heralds + o;
            for &record in row {
                record_outputs[fill[record]] = output;
                fill[record] += 1;
            }
        }

        Self {
            record_offsets,
            record_outputs,
            num_detectors,
            num_heralds,
            num_observables,
            words: num_outputs.div_ceil(64),
        }
    }

    pub(super) fn num_outputs(&self) -> usize {
        self.num_detectors + self.num_heralds + self.num_observables
    }

    pub(super) fn num_detectors(&self) -> usize {
        self.num_detectors
    }

    pub(super) fn num_heralds(&self) -> usize {
        self.num_heralds
    }

    /// Outputs owned locally by a walk window and recycled when settled: detectors and heralds.
    pub(super) fn num_local_outputs(&self) -> usize {
        self.num_detectors + self.num_heralds
    }

    /// Outputs that `record` feeds.
    pub(super) fn outputs(&self, record: usize) -> &[usize] {
        &self.record_outputs[self.record_offsets[record]..self.record_offsets[record + 1]]
    }
}

/// Words of rows with a set pattern bit from which their inversion runs on the pool.
#[cfg(feature = "parallel")]
const QEC_PARALLEL_INVERT_WORDS: usize = 1 << 18;

/// Sample measurement-major detector, herald, and observable bits without measurement
/// records, from projected noise plus, for raw parity, the projected noiseless `pattern`.
/// Noise lands on zeroed rows and the rows whose noiseless parity is one are inverted
/// after, so rows that neither a fault nor a set parity reaches are never written. The
/// pattern is the reference run's parity of every output, so a referenced result skips it.
pub(super) fn qec_result_from_parity_projection(
    shots: usize,
    num_measurements: usize,
    projection: &QecParityProjection,
    pattern: Option<&[u64]>,
    noise: Option<&QecParityNoise>,
) -> Result<QecSampleResult> {
    let num_detectors = projection.num_detectors;
    let num_heralds = projection.num_heralds();
    let num_observables = projection.num_observables;
    let row_words = shots.div_ceil(64);
    let tail_mask = match shots % 64 {
        0 => u64::MAX,
        bits => (1u64 << bits) - 1,
    };

    let num_rows = num_detectors + num_heralds + num_observables;
    let mut rows = match noise {
        Some(noise) => noise.sample_rows(num_rows, row_words, shots),
        None => vec![0u64; num_rows * row_words],
    };
    if let Some(pattern) = pattern.filter(|_| row_words > 0) {
        let invert_row = |(output, row): (usize, &mut [u64])| {
            if (pattern[output / 64] >> (output % 64)) & 1 == 1 {
                for word in row.iter_mut() {
                    *word = !*word;
                }
                row[row_words - 1] &= tail_mask;
            }
        };
        #[cfg(feature = "parallel")]
        if pattern
            .iter()
            .map(|word| word.count_ones() as usize)
            .sum::<usize>()
            * row_words
            >= QEC_PARALLEL_INVERT_WORDS
        {
            rows.par_chunks_exact_mut(row_words)
                .enumerate()
                .for_each(invert_row);
        } else {
            rows.chunks_exact_mut(row_words)
                .enumerate()
                .for_each(invert_row);
        }
        #[cfg(not(feature = "parallel"))]
        rows.chunks_exact_mut(row_words)
            .enumerate()
            .for_each(invert_row);
    }

    let observable_data = rows.split_off((num_detectors + num_heralds) * row_words);
    let herald_data = (num_heralds > 0).then(|| rows.split_off(num_detectors * row_words));
    let detectors = PackedShots::from_meas_major_clear_padding(rows, shots, num_detectors);
    let observables =
        PackedShots::from_meas_major_clear_padding(observable_data, shots, num_observables);
    let mut logical_errors = vec![0u64; num_observables];
    add_qec_logical_error_counts(&observables, None, &mut logical_errors);
    let result = QecSampleResult::new_with_total_shots(
        shots,
        PackedShots::from_meas_major(Vec::new(), 0, num_measurements),
        detectors,
        observables,
        shots,
        0,
        logical_errors,
    )?;
    match herald_data {
        Some(data) => Ok(
            result.with_heralds(PackedShots::from_meas_major_clear_padding(
                data,
                shots,
                num_heralds,
            )),
        ),
        None => Ok(result),
    }
}

/// Run two independent steps of the parity route side by side when a pool is available.
#[cfg(feature = "parallel")]
pub(super) fn qec_join<A: Send, B: Send>(
    a: impl FnOnce() -> A + Send,
    b: impl FnOnce() -> B + Send,
) -> (A, B) {
    rayon::join(a, b)
}

#[cfg(not(feature = "parallel"))]
pub(super) fn qec_join<A, B>(a: impl FnOnce() -> A, b: impl FnOnce() -> B) -> (A, B) {
    (a(), b())
}

pub(super) fn qec_runner_chunk_size(options: QecOptions) -> Result<usize> {
    match options.chunk_size {
        Some(0) => Err(PrismError::InvalidParameter {
            message: "QEC chunk_size must be at least 1".to_string(),
        }),
        Some(chunk_size) => Ok(chunk_size),
        None => Ok(options.shots.max(1)),
    }
}

fn parity_rows_or_empty(measurements: &PackedShots, rows: &[Vec<usize>]) -> Result<PackedShots> {
    if rows.is_empty() {
        return Ok(PackedShots::from_shot_major(
            Vec::new(),
            measurements.num_shots(),
            0,
        ));
    }
    if measurements.num_shots() == 0 {
        return Ok(PackedShots::from_shot_major(Vec::new(), 0, rows.len()));
    }
    if matches!(measurements.layout(), ShotLayout::ShotMajor) {
        if let Some(words) = repeated_shot_words(measurements) {
            return Ok(parity_rows_for_repeated_shot(
                words,
                measurements.num_shots(),
                rows,
            ));
        }
        return Ok(parity_rows_for_shot_major(measurements, rows));
    }
    measurements.parity_rows(rows)
}

fn repeated_shot_words(measurements: &PackedShots) -> Option<&[u64]> {
    debug_assert!(matches!(measurements.layout(), ShotLayout::ShotMajor));
    let m_words = measurements.m_words();
    let data = measurements.raw_data();
    let first = &data[..m_words];
    for shot in 1..measurements.num_shots() {
        let base = shot * m_words;
        if &data[base..base + m_words] != first {
            return None;
        }
    }
    Some(first)
}

fn parity_rows_for_repeated_shot(
    shot_words: &[u64],
    num_shots: usize,
    rows: &[Vec<usize>],
) -> PackedShots {
    let out_words = rows.len().div_ceil(64);
    let mut pattern = vec![0u64; out_words];
    let prepared_rows = prepare_qec_parity_rows(rows);
    for (out_idx, row) in prepared_rows.iter().enumerate() {
        pattern[out_idx / 64] |= row.parity(shot_words) << (out_idx % 64);
    }

    let mut data = vec![0u64; num_shots * out_words];
    if pattern.iter().any(|&word| word != 0) {
        for shot_words in data.chunks_exact_mut(out_words) {
            shot_words.copy_from_slice(&pattern);
        }
    }
    PackedShots::from_shot_major(data, num_shots, rows.len())
}

fn parity_rows_for_shot_major(measurements: &PackedShots, rows: &[Vec<usize>]) -> PackedShots {
    debug_assert!(matches!(measurements.layout(), ShotLayout::ShotMajor));
    let out_words = rows.len().div_ceil(64);
    let m_words = measurements.m_words();
    let mut data = vec![0u64; measurements.num_shots() * out_words];
    let measurement_data = measurements.raw_data();
    let prepared_rows = prepare_qec_parity_rows(rows);

    for shot in 0..measurements.num_shots() {
        let src_base = shot * m_words;
        let dst_base = shot * out_words;
        let shot_words = &measurement_data[src_base..src_base + m_words];
        let dst = &mut data[dst_base..dst_base + out_words];
        for (out_idx, row) in prepared_rows.iter().enumerate() {
            dst[out_idx / 64] |= row.parity(shot_words) << (out_idx % 64);
        }
    }

    PackedShots::from_shot_major(data, measurements.num_shots(), rows.len())
}

enum QecPreparedParityRow {
    Empty,
    Single(QecPreparedMeasurement),
    Pair(QecPreparedMeasurement, QecPreparedMeasurement),
    Triple(
        QecPreparedMeasurement,
        QecPreparedMeasurement,
        QecPreparedMeasurement,
    ),
    Many(Vec<QecPreparedMeasurement>),
}

#[derive(Clone, Copy)]
struct QecPreparedMeasurement {
    word: usize,
    bit: u32,
}

fn prepare_qec_parity_rows(rows: &[Vec<usize>]) -> Vec<QecPreparedParityRow> {
    rows.iter()
        .map(|row| {
            let prepared: Vec<_> = row
                .iter()
                .copied()
                .map(QecPreparedMeasurement::new)
                .collect();
            match prepared.as_slice() {
                [] => QecPreparedParityRow::Empty,
                [a] => QecPreparedParityRow::Single(*a),
                [a, b] => QecPreparedParityRow::Pair(*a, *b),
                [a, b, c] => QecPreparedParityRow::Triple(*a, *b, *c),
                _ => QecPreparedParityRow::Many(prepared),
            }
        })
        .collect()
}

impl QecPreparedMeasurement {
    #[inline(always)]
    fn new(measurement: usize) -> Self {
        Self {
            word: measurement / 64,
            bit: (measurement % 64) as u32,
        }
    }

    #[inline(always)]
    fn read(self, shot_words: &[u64]) -> u64 {
        (shot_words[self.word] >> self.bit) & 1
    }
}

impl QecPreparedParityRow {
    #[inline(always)]
    fn parity(&self, shot_words: &[u64]) -> u64 {
        match self {
            Self::Empty => 0,
            Self::Single(a) => a.read(shot_words),
            Self::Pair(a, b) => a.read(shot_words) ^ b.read(shot_words),
            Self::Triple(a, b, c) => a.read(shot_words) ^ b.read(shot_words) ^ c.read(shot_words),
            Self::Many(row) => {
                let mut parity = 0u64;
                for measurement in row {
                    parity ^= measurement.read(shot_words);
                }
                parity
            }
        }
    }
}

/// Shots whose postselection parity row `i` reads `postselection_rows[i].1`, one bit per
/// shot in `postselection.s_words()` words, padding clear.
fn qec_postselection_accept_mask(
    postselection: &PackedShots,
    postselection_rows: &[(Vec<usize>, bool)],
) -> Vec<u64> {
    let num_shots = postselection.num_shots();
    let s_words = num_shots.div_ceil(64);
    let mut accepted = vec![0u64; s_words];
    match postselection.layout() {
        ShotLayout::MeasMajor => {
            accepted.fill(u64::MAX);
            for (row, (_, expected)) in postselection_rows.iter().enumerate() {
                let invert = if *expected { 0 } else { u64::MAX };
                for (accept, &word) in accepted.iter_mut().zip(postselection.meas_words(row)) {
                    *accept &= word ^ invert;
                }
            }
            if !num_shots.is_multiple_of(64) {
                accepted[s_words - 1] &= (1u64 << (num_shots % 64)) - 1;
            }
        }
        ShotLayout::ShotMajor => {
            let mut expected_words = vec![0u64; postselection.m_words()];
            for (row, (_, expected)) in postselection_rows.iter().enumerate() {
                expected_words[row / 64] |= u64::from(*expected) << (row % 64);
            }
            let tail_mask = postselection.measurement_tail_mask();
            let last = expected_words.len() - 1;
            for shot in 0..num_shots {
                let words = postselection.shot_words(shot);
                let rejected =
                    words
                        .iter()
                        .zip(&expected_words)
                        .enumerate()
                        .any(|(i, (&word, &expected))| {
                            let valid = if i == last { tail_mask } else { u64::MAX };
                            (word ^ expected) & valid != 0
                        });
                accepted[shot / 64] |= u64::from(!rejected) << (shot % 64);
            }
        }
    }
    accepted
}

fn qec_count_ones(words: &[u64]) -> usize {
    words.iter().map(|word| word.count_ones() as usize).sum()
}

/// Add each observable's set bits to `counts`, over the shots set in `accepted` (one bit
/// per shot, padding clear) or over every shot when it is `None`.
fn add_qec_logical_error_counts(
    observables: &PackedShots,
    accepted: Option<&[u64]>,
    counts: &mut [u64],
) {
    debug_assert_eq!(observables.num_measurements(), counts.len());
    if counts.is_empty() || observables.num_shots() == 0 {
        return;
    }

    match observables.layout() {
        ShotLayout::MeasMajor => {
            let full_words = observables.num_shots() / 64;
            let tail_bits = observables.num_shots() % 64;
            let tail_mask = if tail_bits == 0 {
                u64::MAX
            } else {
                (1u64 << tail_bits) - 1
            };

            for (observable, count) in counts.iter_mut().enumerate() {
                let words = observables.meas_words(observable);
                let mut total = 0u64;
                if let Some(accepted) = accepted {
                    for (&word, &accept) in words.iter().zip(accepted) {
                        total += (word & accept).count_ones() as u64;
                    }
                } else {
                    for &word in &words[..full_words] {
                        total += word.count_ones() as u64;
                    }
                    if tail_bits != 0 {
                        total += (words[full_words] & tail_mask).count_ones() as u64;
                    }
                }
                *count += total;
            }
        }
        ShotLayout::ShotMajor => {
            let n_obs = observables.num_measurements();
            let tail_bits = n_obs % 64;
            let tail_mask = if tail_bits == 0 {
                u64::MAX
            } else {
                (1u64 << tail_bits) - 1
            };

            let mut add_shot = |shot: usize| {
                let words = observables.shot_words(shot);
                for (word_idx, &word) in words.iter().enumerate() {
                    let valid_word = if word_idx + 1 == words.len() {
                        word & tail_mask
                    } else {
                        word
                    };
                    let mut bits = valid_word;
                    while bits != 0 {
                        let bit = bits.trailing_zeros() as usize;
                        counts[word_idx * 64 + bit] += 1;
                        bits &= bits - 1;
                    }
                }
            };
            match accepted {
                Some(accepted) => {
                    for (word_idx, &accept) in accepted.iter().enumerate() {
                        let mut bits = accept;
                        while bits != 0 {
                            add_shot(word_idx * 64 + bits.trailing_zeros() as usize);
                            bits &= bits - 1;
                        }
                    }
                }
                None => (0..observables.num_shots()).for_each(add_shot),
            }
        }
    }
}

/// Whether the program carries active noise and Pauli feed-forward, rejecting what the
/// packed path cannot run.
pub(super) fn validate_qec_compiled_program(program: &QecProgram) -> Result<(bool, bool)> {
    let mut has_noise = false;
    let mut has_feedforward = false;
    for op in program.ops() {
        match op {
            QecOp::Gate { gate, .. } if !gate.is_clifford() => {
                return Err(qec_non_clifford_error(gate));
            }
            QecOp::ExpectationValue { .. } => {
                return Err(PrismError::IncompatibleBackend {
                    backend: "QEC compiled runner".to_string(),
                    reason: "compiled QEC sampler has no estimator stage for `EXP_VAL`; \
                             `run_qec_program` routes such programs to the analytical or \
                             reference runners"
                        .to_string(),
                });
            }
            QecOp::Noise { .. }
            | QecOp::CorrelatedError { .. }
            | QecOp::HeraldedErase { .. }
            | QecOp::HeraldedPauliChannel1 { .. }
            | QecOp::RecordFlip { .. } => {
                has_noise |= op.is_active_noise();
            }
            QecOp::Feedforward { body, .. } => {
                if let Some(inner) = body.iter().find(|op| feedforward_body_letter(op).is_none()) {
                    return Err(feedforward_body_rejection(inner));
                }
                has_feedforward = true;
            }
            _ => {}
        }
    }
    if has_feedforward && program.has_leakage() {
        return Err(PrismError::IncompatibleBackend {
            backend: "QEC compiled runner".to_string(),
            reason: "the leakage sampler has no feed-forward stage, and no runner executes \
                     `FEEDFORWARD` alongside leakage annotations"
                .to_string(),
        });
    }
    Ok((has_noise, has_feedforward))
}

pub(super) fn lower_qec_program_to_clifford_circuit(program: &QecProgram) -> Result<Circuit> {
    let scratch_qubit = program.num_qubits();
    let mut circuit = Circuit::new(qec_lowered_num_qubits(program), program.num_measurements());
    let mut next_record = 0usize;
    let mut scratch_needs_reset = false;

    for op in program.ops() {
        match op {
            QecOp::Gate { gate, targets } => {
                circuit.add_gate(gate.clone(), targets);
            }
            QecOp::Measure { basis, qubit } => {
                append_basis_to_z_rotation(&mut circuit, *basis, *qubit);
                circuit.add_measure(*qubit, next_record);
                next_record += 1;
            }
            QecOp::MeasurePauliProduct { terms } => {
                if scratch_needs_reset {
                    circuit.add_reset(scratch_qubit);
                }
                append_mpp_parity_rotations(&mut circuit, terms, scratch_qubit);
                circuit.add_measure(scratch_qubit, next_record);
                next_record += 1;
                scratch_needs_reset = true;
            }
            QecOp::Reset { basis, qubit } => {
                circuit.add_reset(*qubit);
                append_z_to_basis_rotation(&mut circuit, *basis, *qubit);
            }
            QecOp::HeraldedErase { .. }
            | QecOp::HeraldedPauliChannel1 { .. }
            | QecOp::Pad { .. } => {
                if scratch_needs_reset {
                    circuit.add_reset(scratch_qubit);
                }
                if matches!(op, QecOp::Pad { value: true }) {
                    circuit.add_gate(Gate::X, &[scratch_qubit]);
                }
                circuit.add_measure(scratch_qubit, next_record);
                next_record += 1;
                scratch_needs_reset = true;
            }
            QecOp::ExpectationValue { .. } | QecOp::Feedforward { .. } => {
                unreachable!(
                    "validate_qec_compiled_program rejects EXP_VAL, and feed-forward programs \
                     take the deferred record sampler"
                )
            }
            QecOp::Noise { .. }
            | QecOp::CorrelatedError { .. }
            | QecOp::RecordFlip { .. }
            | QecOp::Detector { .. }
            | QecOp::ObservableInclude { .. }
            | QecOp::Postselect { .. }
            | QecOp::Tick => {}
        }
    }

    ensure_lowered_record_count(program, next_record, "compiled")?;
    Ok(circuit)
}

#[cfg(test)]
#[path = "runner_tests.rs"]
mod tests;
