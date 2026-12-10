//! Real `f64` dense statevector CUDA C kernel template and launchers.

mod expect;
mod gates;
mod measure;
mod tiles;

pub(crate) use expect::pauli_sums;
pub(crate) use gates::{
    launch_apply_cx, launch_apply_cz, launch_apply_diagonal_1q, launch_apply_fused_2q,
    launch_apply_gate_1q, launch_apply_mcu, launch_apply_mcu_phase, launch_apply_pauli_rot,
    launch_apply_swap, launch_apply_unitary_nq, launch_scale_state, launch_set_initial_state,
};
pub(crate) use measure::{
    MEASURE_LOG_MAX_BATCH, RealSampleOutcome, begin_measure_log, launch_compute_probabilities,
    measure_collapse, measure_logged, measure_prob_one, read_measure_log,
    reduced_density_matrix_1q, sample_sorted_real,
};
pub(crate) use tiles::{RMIX_TILE_GEOMETRY, launch_apply_mixed_tile};

use tiles::{RMIX_BLOCK_LOG, RMIX_MAX_COEFS, RMIX_MAX_OPS, RMIX_TILE_Q};

use super::common::{BLOCK_SIZE, QubitListArg, UnitaryMetaArg};

/// Real 4x4 matrix by value, row-major; mirrors `struct RealFusedMat`.
#[repr(C)]
#[derive(Clone, Copy)]
struct RealFusedMatArg {
    v: [f64; 16],
}

// SAFETY: plain `repr(C)` f64 array matching `struct RealFusedMat` in `real_dense.cu`.
unsafe impl cudarc::driver::DeviceRepr for RealFusedMatArg {}

use super::dense::MAX_PARAM_QUBITS;

pub(crate) fn kernel_source() -> String {
    include_str!("../real_dense.cu")
        .replace("{{RMIX_TILE_Q}}", &RMIX_TILE_Q.to_string())
        .replace("{{RMIX_BLOCK_LOG}}", &RMIX_BLOCK_LOG.to_string())
        .replace("{{RMIX_MAX_OPS}}", &RMIX_MAX_OPS.to_string())
        .replace("{{RMIX_MAX_COEFS}}", &RMIX_MAX_COEFS.to_string())
}
