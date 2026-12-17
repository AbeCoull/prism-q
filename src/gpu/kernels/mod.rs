//! CUDA C kernel sources and launchers, one submodule per backend, plus the shared
//! scratch and staging helpers. `GpuDevice::new` compiles the concatenated source and
//! pre-resolves every name in `KERNEL_NAMES`.

pub(crate) mod adjoint;
pub(crate) mod bts;
pub(crate) mod common;
pub(crate) mod cyclotomic;
pub(crate) mod dense;
pub(crate) mod density;
pub(crate) mod pauli_path;
pub(crate) mod ptm;
pub(crate) mod real_dense;
pub(crate) mod spectral;
pub(crate) mod stabilizer;

use std::sync::Arc;

use cudarc::driver::{
    CudaFunction, CudaStream, DevicePtr, DeviceRepr, LaunchArgs, LaunchConfig, PushKernelArg,
    ValidAsZeroBits,
};
use num_complex::Complex64;

use crate::error::{PrismError, Result};
use crate::gpu::device::GpuDevice;
use crate::gpu::memory::GpuBuffer;
use crate::gpu::{GpuContext, driver_err};

pub(super) fn stream_and_fn<'a>(
    ctx: &'a GpuContext,
    name: &'static str,
) -> Result<(&'a Arc<CudaStream>, CudaFunction)> {
    let device = ctx.device();
    Ok((device.stream()?, device.function(name)?))
}

pub(super) fn linear_cfg(block_size: u32, grid_blocks: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (grid_blocks, 1, 1),
        block_dim: (block_size, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// Blocks of `block` threads covering `count` threads, at least one.
#[inline]
pub(super) fn grid_for(count: u64, block: u32) -> u32 {
    count.div_ceil(block as u64).max(1) as u32
}

/// Launch `builder` with `cfg`, naming the kernel `name` in a driver error, and count one
/// launch of `passes` state passes.
///
/// # Safety
///
/// The arguments pushed onto `builder` must match the kernel's parameters in order and
/// type, and `cfg` must keep every thread's accesses inside the buffers it is given.
#[inline(always)]
pub(super) unsafe fn launch_counted(
    mut builder: LaunchArgs<'_>,
    cfg: LaunchConfig,
    name: &str,
    device: &GpuDevice,
    passes: u64,
) -> Result<()> {
    // SAFETY: same contract as the enclosing unsafe fn.
    unsafe { builder.launch(cfg) }.map_err(|e| driver_err(name, e))?;
    device.count_launch(passes);
    Ok(())
}

pub(super) fn check_qubit(n: usize, qubit: usize) -> Result<()> {
    if qubit >= n {
        return Err(PrismError::InvalidQubit {
            index: qubit,
            register_size: n,
        });
    }
    Ok(())
}

/// Two distinct qubits below `n`; the error names the larger index.
pub(super) fn check_pair(n: usize, q0: usize, q1: usize) -> Result<()> {
    if q0 >= n || q1 >= n || q0 == q1 {
        return Err(PrismError::InvalidQubit {
            index: q0.max(q1),
            register_size: n,
        });
    }
    Ok(())
}

pub(super) fn launch_limit_err(op: &str, name: &str, value: usize, limit: &str) -> PrismError {
    PrismError::BackendUnsupported {
        backend: "gpu".to_string(),
        operation: format!("{op}: {name}={value} exceeds {limit} kernel limit"),
    }
}

pub(super) fn require_i32(op: &str, name: &str, value: usize) -> Result<i32> {
    i32::try_from(value).map_err(|_| launch_limit_err(op, name, value, "i32"))
}

pub(super) fn require_u32(op: &str, name: &str, value: usize) -> Result<u32> {
    u32::try_from(value).map_err(|_| launch_limit_err(op, name, value, "u32"))
}

pub(super) fn div_ceil_grid(op: &str, name: &str, value: usize, block: u32) -> Result<u32> {
    Ok(require_u32(op, name, value)?.div_ceil(block).max(1))
}

const MAX_GRID_Y: u32 = 65_535;

/// `(first, count)` launches covering `total` grid rows within the hardware limit on
/// `gridDim.y`; each kernel offsets `blockIdx.y` by `first`.
pub(super) fn grid_y_tiles(total: u32) -> impl Iterator<Item = (u32, u32)> {
    (0..total)
        .step_by(MAX_GRID_Y as usize)
        .map(move |first| (first, (total - first).min(MAX_GRID_Y)))
}

/// Grow-only device buffers reused across launches, so a small per-call upload fills a
/// resident allocation instead of allocating through `clone_htod`.
///
/// Tied to the `GpuContext` and serialized through a `Mutex`, since every launch shares
/// one CUDA stream anyway.
#[derive(Default)]
pub(crate) struct LauncherScratch {
    pub(crate) f64_a: Option<GpuBuffer<f64>>,
    pub(crate) u64_a: Option<GpuBuffer<u64>>,
    pub(crate) u64_b: Option<GpuBuffer<u64>>,
    /// Per-block partials for [`super::dense::measure_prob_one`],
    /// [`super::dense::pauli_sums`], and [`super::density::pauli_sums`]. Grow-only,
    /// with `dense::pauli_sums` bounded by `PAULI_MAX_BLOCKS` and
    /// `PAULI_MAX_PARTIAL_BYTES`.
    pub(crate) measure_partials: Option<GpuBuffer<f64>>,
    /// One-element output for the measure-prob finalize reduction.
    pub(crate) measure_result: Option<GpuBuffer<f64>>,
    /// Four-element output for the reduced-density-matrix finalize reduction.
    /// Separate from `measure_result`: readback length must match the buffer.
    pub(crate) rdm_result: Option<GpuBuffer<f64>>,
    /// Sixteen-element output for the two-qubit reduced-density-matrix finalize reduction.
    pub(crate) rdm2q_result: Option<GpuBuffer<f64>>,
    /// The kernel flag and 2x2 matrix a trajectory noise site decides on the device;
    /// see [`super::dense::noise_damping`].
    pub(crate) noise_decision: Option<GpuBuffer<f64>>,
    /// Blocks of a `noise_site_*` launch that have finished, zero between launches.
    pub(crate) noise_ticket: Option<GpuBuffer<u32>>,
    /// The `2^n` diagonal of a density matrix, sized to the mixture width.
    pub(crate) dm_diag: Option<GpuBuffer<f64>>,
    /// Two f64s per Pauli mask for the Pauli expectation finalize, pure or
    /// mixed state. Exact length: the readback covers the whole buffer.
    pub(crate) pauli_result: Option<GpuBuffer<f64>>,
    /// Three f64s per block for [`super::dense::group_moments`]. Exact length, like
    /// `pauli_result`.
    pub(crate) moment_partials: Option<GpuBuffer<f64>>,
    /// Terminal sampling buffers of [`super::dense::sample_sorted`]: block totals and
    /// the walk's state indices at exact length, the job list and offsets grow only.
    pub(crate) sample_sums: Option<GpuBuffer<f64>>,
    pub(crate) sample_jobs: Option<GpuBuffer<u32>>,
    pub(crate) sample_offsets: Option<GpuBuffer<f64>>,
    pub(crate) sample_out: Option<GpuBuffer<u32>>,
    /// One upload per gate for what does not fit parameter space; see [`stage_blob`].
    pub(crate) blob: BlobScratch,
    /// Packed 3M INT8 residue tables for `ozaki_apply_5q_3m`.
    pub(crate) ozaki_a: Option<GpuBuffer<u32>>,
    /// Per-row biased exponents for `ozaki_apply_5q_3m`.
    pub(crate) ozaki_exp: Option<GpuBuffer<i32>>,
    /// Packed Clifford op stream or wave op buffer for stabilizer kernels.
    pub(crate) stab_packed: Option<GpuBuffer<u32>>,
    /// Column-major X/Z scratch for GPU stabilizer waves.
    pub(crate) stab_cols: Option<GpuBuffer<u64>>,
    /// Bit-packed column-major phase scratch for GPU stabilizer waves.
    pub(crate) stab_col_phase: Option<GpuBuffer<u64>>,
    /// Pinned host/device ring buffer for async 2q density-matrix superoperators.
    pub(crate) dm_superop_ring: Option<density::DmSuperopRing>,
}

const BLOB_ALIGN: usize = 16;

/// Device addresses of one staged blob: the `int` list at the start and the `double`
/// block at a 16-byte-aligned offset behind it.
#[derive(Clone, Copy)]
pub(crate) struct Staged {
    pub(crate) ints: u64,
    pub(crate) f64s: u64,
}

/// Host and device halves of the per-gate upload behind [`stage_blob`].
#[derive(Default)]
pub(crate) struct BlobScratch {
    host: Vec<u64>,
    device: Option<GpuBuffer<u64>>,
}

/// Pack `ints` and `f64_len` doubles written through `fill` into one upload and return
/// the device addresses of both halves.
///
/// Everything a kernel can take by value goes in parameter space instead; this is for
/// the lookup tables and metadata of the batched diagonal gates and the density-matrix
/// tables, which exceed the 4 KB parameter limit. An upload from pageable memory is
/// staged before it returns, so the host buffer can be refilled at once, and it lands in
/// stream order, after any kernel queued earlier that still reads the device buffer.
pub(crate) fn stage_blob(
    scratch: &mut BlobScratch,
    device: &GpuDevice,
    ints: impl ExactSizeIterator<Item = i32>,
    f64_len: usize,
    fill: impl FnOnce(&mut [f64]),
) -> Result<Staged> {
    let int_len = ints.len();
    let f64_off = (int_len * size_of::<i32>()).next_multiple_of(BLOB_ALIGN);
    let words = (f64_off + f64_len * size_of::<f64>()) / size_of::<u64>();
    let host = &mut scratch.host;
    if host.len() < words {
        host.resize(words, 0);
    }
    // SAFETY: `host` holds at least `words` u64s, so both views lie inside it; the int
    // view ends at `f64_off`, where the f64 view starts, so they are disjoint; and a u64
    // buffer is aligned for both element types.
    unsafe {
        let base = host.as_mut_ptr().cast::<u8>();
        let int_dst = std::slice::from_raw_parts_mut(base.cast::<i32>(), int_len);
        for (d, v) in int_dst.iter_mut().zip(ints) {
            *d = v;
        }
        let f64_dst = std::slice::from_raw_parts_mut(base.add(f64_off).cast::<f64>(), f64_len);
        fill(f64_dst);
    }
    let buf = ensure_scratch(&mut scratch.device, device, &host[..words])?;
    let stream = device.stream()?;
    let (base, _sync) = buf.raw().device_ptr(stream);
    Ok(Staged {
        ints: base,
        f64s: base + f64_off as u64,
    })
}

/// Stage complex values as interleaved re/im f64 pairs.
pub(crate) fn stage_complex(
    scratch: &mut BlobScratch,
    device: &GpuDevice,
    values: &[num_complex::Complex64],
) -> Result<Staged> {
    stage_blob(
        scratch,
        device,
        std::iter::empty(),
        2 * values.len(),
        |dst| {
            for (pair, v) in dst.as_chunks_mut::<2>().0.iter_mut().zip(values) {
                pair[0] = v.re;
                pair[1] = v.im;
            }
        },
    )
}

/// Grow `slot` to at least `host.len()` elements and copy `host` into its start.
pub(crate) fn ensure_scratch<'a, T: DeviceRepr + ValidAsZeroBits>(
    slot: &'a mut Option<GpuBuffer<T>>,
    device: &GpuDevice,
    host: &[T],
) -> Result<&'a GpuBuffer<T>> {
    let needed = host.len().max(1);
    let realloc = match slot.as_ref() {
        Some(buf) => buf.len() < needed,
        None => true,
    };
    if realloc {
        *slot = Some(GpuBuffer::<T>::alloc_zeros(device, needed)?);
    }
    if !host.is_empty() {
        slot.as_mut().unwrap().copy_from_host(device, host)?;
    }
    Ok(slot.as_ref().unwrap())
}

/// Grow `slot` to at least `needed` elements without a host copy, for kernel outputs.
pub(crate) fn ensure_capacity<'a, T: DeviceRepr + ValidAsZeroBits>(
    slot: &'a mut Option<GpuBuffer<T>>,
    device: &GpuDevice,
    needed: usize,
) -> Result<&'a mut GpuBuffer<T>> {
    let needed = needed.max(1);
    let realloc = match slot.as_ref() {
        Some(buf) => buf.len() < needed,
        None => true,
    };
    if realloc {
        *slot = Some(GpuBuffer::<T>::alloc_zeros(device, needed)?);
    }
    Ok(slot.as_mut().unwrap())
}

/// A device buffer of exactly `len` elements in `slot`, reallocated on any size
/// change so a readback of its full length matches the request.
pub(crate) fn ensure_exact<'a, T: DeviceRepr + ValidAsZeroBits>(
    slot: &'a mut Option<GpuBuffer<T>>,
    device: &GpuDevice,
    len: usize,
) -> Result<&'a mut GpuBuffer<T>> {
    let len = len.max(1);
    if slot.as_ref().is_none_or(|buf| buf.len() != len) {
        *slot = Some(GpuBuffer::<T>::alloc_zeros(device, len)?);
    }
    Ok(slot.as_mut().unwrap())
}

/// Reduce the `[mask][block][re, im]` partials in `measure_partials` with
/// `dm_pauli_expect_finalize` and read back one complex sum per mask, times `scale`.
pub(super) fn finalize_pauli_sums(
    device: &GpuDevice,
    scratch: &mut LauncherScratch,
    num_masks: u32,
    blocks_per_mask: u32,
    block_size: u32,
    scale: f64,
) -> Result<Vec<Complex64>> {
    let stream = device.stream()?;
    let finalize = device.function("dm_pauli_expect_finalize")?;
    let result = ensure_exact(&mut scratch.pauli_result, device, 2 * num_masks as usize)?;
    let cfg = LaunchConfig {
        grid_dim: (num_masks, 1, 1),
        block_dim: (block_size, 1, 1),
        shared_mem_bytes: 2 * block_size * size_of::<f64>() as u32,
    };
    let mut builder = stream.launch_builder(&finalize);
    builder
        .arg(scratch.measure_partials.as_ref().unwrap().raw())
        .arg(&blocks_per_mask)
        .arg(result.raw_mut());
    // SAFETY: signature matches the kernel; one block per mask strides over that
    // mask's `blocks_per_mask` partial pairs, and `result` holds two f64s per mask.
    // Both buffers are held by the caller's scratch guard.
    unsafe { launch_counted(builder, cfg, "dm_pauli_expect_finalize", device, 0) }?;
    let mut host = vec![0.0_f64; 2 * num_masks as usize];
    result.copy_to_host(device, &mut host)?;
    Ok(host
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| Complex64::new(pair[0], pair[1]) * scale)
        .collect())
}

/// Combined CUDA C source for the PTX module. A kernel added to any part also needs
/// its name in [`KERNEL_NAMES`].
pub(crate) fn kernel_source() -> String {
    let mut src = dense::kernel_source();
    src.push('\n');
    src.push_str(&stabilizer::kernel_source());
    src.push('\n');
    src.push_str(&bts::kernel_source());
    src.push('\n');
    src.push_str(density::KERNEL_SOURCE);
    src.push('\n');
    src.push_str(include_str!("ozaki.cu"));
    src.push('\n');
    src.push_str(&real_dense::kernel_source());
    src.push('\n');
    src.push_str(spectral::KERNEL_SOURCE);
    src.push('\n');
    src.push_str(cyclotomic::KERNEL_SOURCE);
    src.push('\n');
    src.push_str(pauli_path::KERNEL_SOURCE);
    src.push('\n');
    src.push_str(adjoint::KERNEL_SOURCE);
    src.push('\n');
    src.push_str(ptm::KERNEL_SOURCE);
    src
}

/// Every kernel entry point that appears in the materialised PTX source.
///
/// `GpuDevice::new` pre-resolves each name once so gate dispatch does not pay the
/// driver lookup per launch.
pub(crate) const KERNEL_NAMES: &[&str] = &[
    // Dense statevector kernels.
    "set_initial_state",
    "apply_gate_1q",
    "apply_diagonal_1q",
    "combine_shard_c64",
    "apply_cx",
    "apply_cz",
    "apply_swap",
    "apply_pauli_rot",
    "apply_parity_phase",
    "apply_cu",
    "apply_cu_phase",
    "apply_mcu",
    "apply_mcu_phase",
    "apply_unitary_nq",
    "apply_fused_2q",
    "apply_monomial_2q",
    "qft_dif_pass",
    "qft_bit_reverse",
    "qft_bit_reverse_tiled",
    "measure_prob_one",
    "measure_prob_one_finalize",
    "measure_decide",
    "rdm_qubit",
    "rdm_qubit_finalize",
    "rdm_2q",
    "rdm_2q_finalize",
    "rdm_nq_tile",
    "rdm_nq_finalize",
    "noise_site_damping",
    "noise_site_thermal",
    "noise_site_kraus",
    "apply_gate_1q_from_buffer",
    "sv_pauli_expect",
    "sv_group_moments",
    "sv_operator_moments",
    "measure_collapse",
    "measure_collapse_logged",
    "reset_fold_logged",
    "compute_probabilities",
    "sample_block_sums",
    "sample_walk",
    "apply_multi_fused_diagonal",
    "apply_batch_phase",
    "apply_batch_rzz",
    "apply_diagonal_batch",
    "apply_multi_fused_tiled",
    "apply_mixed_tile",
    // Stabilizer tableau kernels.
    "stab_set_initial_tableau",
    "stab_apply_word_grouped",
    "stab_transpose_to_cols",
    "stab_apply_colmajor_wave",
    "stab_transpose_from_cols",
    "stab_apply_cx_chain",
    "stab_rowmul_words",
    "stab_measure_find_pivot",
    "stab_measure_cascade",
    "stab_measure_fixup",
    "stab_measure_deterministic",
    "stab_run_random_mask",
    "stab_run_find_pivot",
    "stab_run_cascade",
    "stab_run_fixup",
    "stab_run_deterministic_batch",
    "stab_run_deterministic",
    "stab_run_det_accumulate",
    "stab_run_det_outcomes",
    // Block-triangular sampling.
    "bts_sample_meas_major",
    "bts_fill_random",
    "bts_popcount_rows",
    "bts_count_meas_major_upto8",
    "bts_count_shot_major_upto8",
    "bts_count_used_slots",
    "bts_compact_counts_upto8",
    "bts_transpose_meas_to_shot",
    "bts_apply_noise_masks_meas_major",
    "bts_generate_noise_masks",
    "bts_apply_noise_row_major",
    "bts_apply_readout_meas_major",
    // Density-matrix sweeps over the embedded 2n-qubit buffer.
    "dm_diagonal",
    "dm_norm_sqr",
    "dm_project",
    "dm_reset",
    "dm_conjugate",
    "dm_diagonal_sandwich",
    "dm_kraus_2q_diagonal",
    "dm_kraus_2q_dense",
    "dm_kraus_2q_real",
    "dm_kraus_2q_csr_real",
    "dm_kraus_2q_csr_complex",
    "dm_depolarizing_2q",
    "dm_outer_product",
    "dm_pauli_expect",
    "dm_pauli_expect_finalize",
    "dm_partial_trace",
    "dm_partial_trace_wide",
    // Guarded 3M Ozaki-II 5-qubit kernels.
    "ozaki_pack_5q_3m",
    "ozaki_apply_5q_3m",
    // Real f64 dense statevector kernels.
    "real_set_initial_state",
    "real_scale_state",
    "real_apply_gate_1q",
    "real_apply_diagonal_1q",
    "real_apply_cx",
    "real_apply_cz",
    "real_apply_swap",
    "real_apply_fused_2q",
    "real_apply_mcu",
    "real_apply_mcu_phase",
    "real_apply_unitary_nq",
    "real_apply_pauli_rot",
    "real_apply_mixed_tile",
    "real_compute_probabilities",
    "real_measure_prob_one",
    "real_measure_collapse",
    "real_measure_collapse_logged",
    "real_reset_fold_logged",
    "real_reset_log_norm",
    "real_rdm_qubit",
    "real_rdm_qubit_finalize",
    "real_pauli_expect",
    "real_pauli_expect_finalize",
    "real_sample_block_sums",
    "real_sample_walk",
    // Spectral density-matrix kernels.
    "spectral_set_initial_state",
    "spectral_apply_1q",
    "spectral_apply_diag_1q",
    "spectral_apply_ry",
    "spectral_apply_cx",
    "spectral_apply_cz",
    "spectral_apply_swap",
    "spectral_apply_rzz",
    "spectral_apply_2q",
    "spectral_apply_mcu",
    "spectral_apply_pauli_rot",
    "spectral_apply_unitary_nq",
    "spectral_pack_1q",
    "spectral_unpack_1q",
    "spectral_pack_2q",
    "spectral_unpack_2q",
    "spectral_g16_col_exps",
    "spectral_g16_pack_ri",
    "spectral_g16_crt_herm",
    "spectral_oz15_pack_c_3m",
    "spectral_oz15_recomb_3m",
    "spectral_oz16_pack_c_3m",
    "spectral_oz16_pack_s_chunk_3m",
    "spectral_oz16_crt_recomb_chunk",
    "spectral_gram_fp64",
    "spectral_recomb_fp64",
    "spectral_trace_partials",
    "spectral_probabilities",
    "spectral_pauli_partials",
    "spectral_build_lambda_and_value",
    "spectral_accum_gen_grad",
    // Cyclotomic Clifford+T oracle kernels over F_p.
    "cyclotomic_set_basis_state",
    "cyclotomic_apply_tile_10q",
    "cyclotomic_apply_small",
    "cyclotomic_reduce_equivalence",
    "cyclotomic_reduce_support",
    "cyclotomic_gather_bases",
    // L2-resident Pauli propagation (PauliPath / SPD) kernels.
    "pp_fill_i32_neg1",
    "pp_clifford_noise_n64",
    "pp_clifford_noise_n128",
    "pp_hash_insert_n64",
    "pp_hash_insert_n128",
    "pp_rot_probe_emit_n64",
    "pp_rot_probe_emit_n128",
    "pp_nonunital_p1_n64",
    "pp_nonunital_p1_n128",
    "pp_nonunital_p2_n64",
    "pp_nonunital_p2_n128",
    "pp_astar_filter_n64",
    "pp_astar_filter_n128",
    "pp_hist_s1",
    "pp_find_cut_s1",
    "pp_hist_s2",
    "pp_find_cut_s2",
    "pp_prune_top_b_n64",
    "pp_prune_top_b_n128",
    "pp_prune_eps_n64",
    "pp_prune_eps_n128",
    "pp_expect_z_n64",
    "pp_expect_z_n128",
    // GPU adjoint gradient kernels.
    "adjoint_complex_build_lambda_and_value",
    "adjoint_complex_tiled_operator",
    "adjoint_real_build_lambda_and_value",
    "adjoint_complex_pauli_sandwiches_im",
    "adjoint_real_pauli_sandwiches_im",
    "real_adjoint_reverse_tile",
    "adjoint_reduce_partials_to_slots",
    // Real Pauli-transfer matrix (PTM) density-matrix kernels.
    "ptm_init_zero",
    "ptm_norm_sqr",
    "ptm_extract_iz",
    "ptm_gather_indices",
    "ptm_apply_tile_6q",
];

#[cfg(test)]
mod grid_tests {
    use super::{MAX_GRID_Y, grid_y_tiles};

    #[test]
    fn grid_y_tiles_cover_every_row_within_the_hardware_limit() {
        for total in [
            1,
            2,
            MAX_GRID_Y - 1,
            MAX_GRID_Y,
            MAX_GRID_Y + 1,
            200_000,
            u32::MAX,
        ] {
            let mut next = 0u64;
            for (first, count) in grid_y_tiles(total) {
                assert_eq!(u64::from(first), next, "total {total}: gap or overlap");
                assert!(
                    (1..=MAX_GRID_Y).contains(&count),
                    "total {total}: count {count}"
                );
                next += u64::from(count);
            }
            assert_eq!(next, u64::from(total), "total {total}: rows not covered");
        }
        assert_eq!(grid_y_tiles(MAX_GRID_Y).count(), 1);
        assert_eq!(grid_y_tiles(0).count(), 0);
    }
}

#[cfg(test)]
mod sync_tests {
    use super::{KERNEL_NAMES, kernel_source};
    use std::collections::BTreeSet;

    /// Names following each `__global__ void` marker in the PTX source.
    fn source_entry_points(src: &str) -> BTreeSet<String> {
        const MARKER: &str = "__global__ void ";
        let mut names = BTreeSet::new();
        let mut rest = src;
        while let Some(pos) = rest.find(MARKER) {
            rest = &rest[pos + MARKER.len()..];
            let name: String = rest
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect();
            if !name.is_empty() {
                names.insert(name);
            }
        }
        names
    }

    // `KERNEL_NAMES` must match the kernels in the CUDA source exactly: a missing
    // name is never pre-resolved by `GpuDevice::new`, an orphan name is dead drift.
    // Inspects the source string only, so it needs no GPU device.
    #[test]
    fn kernel_names_match_source_entry_points() {
        let src = kernel_source();
        let in_source = source_entry_points(&src);
        let declared: BTreeSet<String> = KERNEL_NAMES.iter().map(|s| s.to_string()).collect();

        let missing: Vec<&String> = in_source.difference(&declared).collect();
        let orphan: Vec<&String> = declared.difference(&in_source).collect();

        assert!(
            missing.is_empty(),
            "kernels defined in source but absent from KERNEL_NAMES \
             (GpuDevice::new would not pre-resolve them): {missing:?}"
        );
        assert!(
            orphan.is_empty(),
            "KERNEL_NAMES entries with no matching kernel in source: {orphan:?}"
        );
    }
}
