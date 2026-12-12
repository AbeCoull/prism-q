//! Real statevector measurement, probability, RDM, and deferred log launchers.

use num_complex::Complex64;

use crate::error::Result;
use crate::gpu::GpuContext;
use crate::gpu::real_state::GpuRealState;

pub(crate) use super::super::common::SampleWalkOutcome as RealSampleOutcome;
use super::super::common::{
    begin_measure_log_slot, launch_compute_probabilities_common, launch_measure_logged_core,
    measure_collapse_common, measure_prob_one_common, read_measure_log_slot,
    reduced_density_matrix_1q_common, sample_sorted_common,
};

/// Basis-state probabilities with `pending_norm^2` applied. With `parallel`, a
/// readback of `STAGED_READBACK_MIN_BYTES` or more squares chunk by chunk into pinned
/// staging memory without allocating a full device probability scratch buffer.
pub(crate) fn launch_compute_probabilities(
    ctx: &GpuContext,
    state: &GpuRealState,
) -> Result<Vec<f64>> {
    let mut scratch = state.probs_scratch();
    launch_compute_probabilities_common(
        ctx,
        state.num_qubits(),
        state.pending_norm(),
        state.buffer().raw(),
        &mut scratch,
        "real_compute_probabilities",
        "real_statevector",
    )
}

pub(crate) fn measure_prob_one(
    ctx: &GpuContext,
    state: &GpuRealState,
    qubit: usize,
) -> Result<f64> {
    measure_prob_one_common(
        ctx,
        state.num_qubits(),
        state.pending_norm(),
        state.buffer().raw(),
        qubit,
        "real_measure_prob_one",
    )
}

pub(crate) fn reduced_density_matrix_1q(
    ctx: &GpuContext,
    state: &GpuRealState,
    qubit: usize,
) -> Result<[[Complex64; 2]; 2]> {
    let host = reduced_density_matrix_1q_common(
        ctx,
        state.num_qubits(),
        state.pending_norm(),
        state.buffer().raw(),
        qubit,
        3,
        "real_rdm_qubit",
        "real_rdm_qubit_finalize",
        true,
    )?;
    let r = host[2];
    Ok([
        [Complex64::new(host[0], 0.0), Complex64::new(r, 0.0)],
        [Complex64::new(r, 0.0), Complex64::new(host[1], 0.0)],
    ])
}

pub(crate) fn measure_collapse(
    ctx: &GpuContext,
    state: &mut GpuRealState,
    qubit: usize,
    outcome: bool,
) -> Result<()> {
    measure_collapse_common(
        ctx,
        state.num_qubits(),
        state.buffer_mut().raw_mut(),
        qubit,
        outcome,
        "real_measure_collapse",
    )
}

pub(crate) fn begin_measure_log(
    ctx: &GpuContext,
    state: &mut GpuRealState,
    capacity: usize,
) -> Result<()> {
    state.fold_pending_norm_if_large()?;
    let norm_in_log = state.norm_in_log();
    begin_measure_log_slot(ctx, norm_in_log, state.measure_log_slot(), capacity)
}

pub(crate) fn measure_logged(
    ctx: &GpuContext,
    state: &mut GpuRealState,
    qubit: usize,
    slot: usize,
    u: f64,
    reset: bool,
) -> Result<()> {
    let n = state.num_qubits();
    let norm_in_log = state.norm_in_log();
    let pending_norm = if norm_in_log {
        0.0
    } else {
        state.pending_norm()
    };
    let (buf, log) = state.buffer_and_log_mut();
    let log = log.expect("measure_logged called before begin_measure_log");
    launch_measure_logged_core(
        ctx,
        n,
        pending_norm,
        norm_in_log,
        buf.raw_mut(),
        log,
        qubit,
        slot,
        u,
        reset,
        "real_measure_prob_one",
        "real_measure_collapse_logged",
        "real_reset_fold_logged",
    )?;
    if !norm_in_log {
        state.set_norm_in_log(true);
    }
    Ok(())
}

pub(crate) fn read_measure_log(
    ctx: &GpuContext,
    state: &mut GpuRealState,
    slots: usize,
) -> Result<Vec<bool>> {
    let log = state
        .measure_log()
        .expect("read_measure_log called before begin_measure_log");
    let (norm, outcomes) = read_measure_log_slot(ctx, log, slots)?;
    state.set_pending_norm(norm);
    state.set_norm_in_log(false);
    Ok(outcomes)
}

/// Draw basis state indices for ascending uniforms `sorted` on the device real statevector.
pub(crate) fn sample_sorted_real(
    ctx: &GpuContext,
    state: &GpuRealState,
    sorted: &[f64],
) -> Result<RealSampleOutcome> {
    sample_sorted_common(
        ctx,
        state.num_qubits(),
        state.buffer().raw(),
        sorted,
        "real_sample_block_sums",
        "real_sample_walk",
    )
}
