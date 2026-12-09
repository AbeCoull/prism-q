//! Compilation entry points from Clifford circuits into [`CompiledSampler`] and [`CompiledDetectorSampler`].

use crate::circuit::{Circuit, Instruction};
use crate::engines::shots::ShotsResult;
use crate::error::{PrismError, Result};

use super::defer::defer_measure_reset_circuit;
use super::forward::compile_forward_unchecked;
use super::packed::validate_parity_rows;
use super::parity::{SparseParity, build_parity_blocks_if_useful, minimize_flip_row_weight};
use super::pauli::{gaussian_eliminate, get_bit};
use super::propagation::{build_measurement_rows, compute_reference_bits};
use super::sampler::{
    build_filtered_parity_blocks, build_sparse_from_filtered_blocks, pack_bools,
    project_local_flip_row,
};
use super::{CompiledDetectorSampler, CompiledSampler};

pub(super) fn incompatible(reason: impl Into<String>) -> PrismError {
    PrismError::IncompatibleBackend {
        backend: "CompiledSampler".to_string(),
        reason: reason.into(),
    }
}

fn require_clifford(circuit: &Circuit) -> Result<()> {
    if circuit.is_clifford_only() {
        return Ok(());
    }
    Err(incompatible("circuit contains non-Clifford gates"))
}

/// True when `circuit` is Clifford and measures, only at the end, with no resets or
/// classical conditionals.
pub(crate) fn supports_compiled_measurement_sampling(circuit: &Circuit) -> bool {
    let mut measured = false;
    for inst in &circuit.instructions {
        match inst {
            Instruction::Gate { gate, .. } => {
                if measured || !gate.is_clifford() {
                    return false;
                }
            }
            Instruction::Measure { .. } => measured = true,
            Instruction::Reset { .. }
            | Instruction::Save { .. }
            | Instruction::Conditional { .. }
            | Instruction::Region(_) => {
                return false;
            }
            Instruction::Barrier { .. } => {}
        }
    }
    measured
}

/// [`require_clifford`], then, once the circuit measures, no resets and terminal
/// measurements with no classical conditionals.
pub(super) fn require_compilable(circuit: &Circuit) -> Result<()> {
    if supports_compiled_measurement_sampling(circuit) {
        return Ok(());
    }
    crate::circuit::decline_saves(circuit, "CompiledSampler", "compiled measurement sampling")?;
    require_clifford(circuit)?;

    let has_measurements = circuit
        .instructions
        .iter()
        .any(|inst| matches!(inst, Instruction::Measure { .. }));
    if has_measurements && circuit.has_resets() {
        return Err(incompatible(
            "compiled measurement sampling does not support reset instructions",
        ));
    }
    if has_measurements && !circuit.has_terminal_measurements_only() {
        return Err(incompatible(
            "compiled measurement sampling requires terminal measurements and does not support classical conditionals",
        ));
    }
    Ok(())
}

pub(super) fn finish_sampler(
    mut flip_rows: Vec<Vec<u64>>,
    rank: usize,
    num_measurements: usize,
    ref_bits: &[bool],
    seed: u64,
) -> CompiledSampler {
    minimize_flip_row_weight(&mut flip_rows);

    let sparse = SparseParity::from_flip_rows(&flip_rows, num_measurements);
    let ref_bits_packed = pack_bools(ref_bits);
    let parity_blocks = build_parity_blocks_if_useful(&sparse, rank, &ref_bits_packed);

    CompiledSampler::from_parts(
        flip_rows,
        ref_bits_packed,
        rank,
        num_measurements,
        Some(sparse),
        parity_blocks,
        seed,
    )
}

pub(super) fn compile_measurements_filtered(
    circuit: &Circuit,
    blocks: &[Vec<usize>],
    seed: u64,
) -> Result<CompiledSampler> {
    let num_global_measurements: usize = circuit
        .instructions
        .iter()
        .filter(|i| matches!(i, Instruction::Measure { .. }))
        .count();

    if num_global_measurements == 0 {
        return Ok(CompiledSampler::empty(seed));
    }

    let mut qubit_to_block: Vec<usize> = vec![0; circuit.num_qubits];
    for (bi, block) in blocks.iter().enumerate() {
        for &q in block {
            qubit_to_block[q] = bi;
        }
    }

    let mut block_samplers: Vec<CompiledSampler> = Vec::with_capacity(blocks.len());
    for (bi, (sub_circuit, _, _)) in circuit.partition_subcircuits(blocks).iter().enumerate() {
        let block_seed = seed.wrapping_add(bi as u64 * 0x1234_5678);
        block_samplers.push(compile_measurements(sub_circuit, block_seed)?);
    }

    let mut meas_map: Vec<(usize, usize)> = Vec::with_capacity(num_global_measurements);
    let mut block_meas_count: Vec<usize> = vec![0; blocks.len()];
    for inst in &circuit.instructions {
        if let Instruction::Measure { qubit, .. } = inst {
            let bi = qubit_to_block[*qubit];
            let local_idx = block_meas_count[bi];
            block_meas_count[bi] += 1;
            meas_map.push((bi, local_idx));
        }
    }

    let m_words = num_global_measurements.div_ceil(64);
    let total_rank: usize = block_samplers.iter().map(|s| s.rank).sum();
    let mut ref_bits_packed: Vec<u64> = vec![0u64; num_global_measurements.div_ceil(64)];

    for (gi, &(bi, li)) in meas_map.iter().enumerate() {
        let src = &block_samplers[bi].ref_bits_packed;
        let bit = (src[li / 64] >> (li % 64)) & 1;
        if bit != 0 {
            ref_bits_packed[gi / 64] |= 1u64 << (gi % 64);
        }
    }

    let mut local_to_global: Vec<Vec<usize>> = vec![Vec::new(); blocks.len()];
    for (gi, &(bi, _li)) in meas_map.iter().enumerate() {
        local_to_global[bi].push(gi);
    }

    let mut rank_offsets = Vec::with_capacity(block_samplers.len());
    let mut rank_prefix = 0usize;
    for sampler in &block_samplers {
        rank_offsets.push(rank_prefix);
        rank_prefix += sampler.rank;
    }
    debug_assert_eq!(rank_prefix, total_rank);

    let mut flip_rows: Vec<Vec<u64>> = Vec::with_capacity(total_rank);
    for (bi, sampler) in block_samplers.iter().enumerate() {
        let mapping = &local_to_global[bi];
        for local_row in &sampler.flip_rows {
            flip_rows.push(project_local_flip_row(local_row, mapping, m_words));
        }
    }

    let sparse = build_sparse_from_filtered_blocks(
        &block_samplers,
        &meas_map,
        &rank_offsets,
        num_global_measurements,
    );
    let parity_blocks =
        build_filtered_parity_blocks(block_samplers, local_to_global).map(|mut blocks| {
            blocks.direct_scatter = true;
            blocks
        });

    Ok(CompiledSampler::from_parts(
        flip_rows,
        ref_bits_packed,
        total_rank,
        num_global_measurements,
        Some(sparse),
        parity_blocks,
        seed,
    ))
}

/// Compile a Clifford measurement circuit plus detector parity metadata.
///
/// `detector_rows` and `observable_rows` contain measurement record indices
/// in circuit measurement order. Circuits that reuse a qubit after a reset, or
/// keep using a measured qubit without one, are rewritten to terminal
/// measurements before compiling.
pub fn compile_detector_sampler(
    circuit: &Circuit,
    detector_rows: Vec<Vec<usize>>,
    observable_rows: Vec<Vec<usize>>,
    seed: u64,
) -> Result<CompiledDetectorSampler> {
    crate::circuit::decline_saves(circuit, "CompiledSampler", "detector sampling")?;
    let measurement_circuit = if circuit.has_resets() || !circuit.has_terminal_measurements_only() {
        defer_measure_reset_circuit(circuit)?
    } else {
        circuit.clone()
    };

    let num_measurements = measurement_circuit
        .instructions
        .iter()
        .filter(|inst| matches!(inst, Instruction::Measure { .. }))
        .count();
    validate_parity_rows(&detector_rows, num_measurements)?;
    validate_parity_rows(&observable_rows, num_measurements)?;

    let measurement_sampler = compile_measurements(&measurement_circuit, seed)?;
    Ok(CompiledDetectorSampler {
        measurement_sampler,
        detector_rows,
        observable_rows,
        num_measurements,
    })
}

/// Compile a Clifford circuit's measurements into a [`CompiledSampler`].
///
/// Requires terminal measurements with no resets or classical conditionals.
pub fn compile_measurements(circuit: &Circuit, seed: u64) -> Result<CompiledSampler> {
    require_compilable(circuit)?;

    if circuit.num_qubits >= 4 {
        let blocks = circuit.independent_subsystems();
        if blocks.len() > 1 {
            let max_block = blocks.iter().map(|b| b.len()).max().unwrap_or(0);
            if max_block < circuit.num_qubits {
                return compile_measurements_filtered(circuit, &blocks, seed);
            }
        }
    }

    if circuit.num_qubits >= 64 {
        return compile_forward_unchecked(circuit, seed);
    }

    let measurement_rows = build_measurement_rows(circuit);
    let num_measurements = measurement_rows.len();

    if num_measurements == 0 {
        return Ok(CompiledSampler::empty(seed));
    }

    let n = circuit.num_qubits;

    let x_rows: Vec<Vec<u64>> = measurement_rows
        .iter()
        .map(|(p, _, _)| p.x.clone())
        .collect();
    let signs: Vec<bool> = measurement_rows.iter().map(|(_, _, s)| *s).collect();

    let mut x_copy = x_rows.clone();
    let (rank, pivot_cols) = gaussian_eliminate(&mut x_copy, n);

    let gate_count = circuit
        .instructions
        .iter()
        .filter(|i| {
            matches!(
                i,
                Instruction::Gate { .. } | Instruction::Conditional { .. }
            )
        })
        .count();

    let ref_bits: Vec<bool> = if gate_count > 2 * num_measurements {
        let mini_outcomes = compute_reference_bits(&measurement_rows, n);
        mini_outcomes
            .iter()
            .zip(signs.iter())
            .map(|(&outcome, &sign)| outcome ^ sign)
            .collect()
    } else {
        use crate::backend::Backend;
        use crate::backend::stabilizer::StabilizerBackend;
        // Two measurements may share a classical bit, so each reads into a
        // private bit numbered by its record index.
        let first_measure = circuit
            .instructions
            .iter()
            .position(|inst| matches!(inst, Instruction::Measure { .. }))
            .unwrap_or(circuit.instructions.len());
        let records: Vec<Instruction> = circuit.instructions[first_measure..]
            .iter()
            .filter_map(|inst| match inst {
                Instruction::Measure { qubit, .. } => Some(*qubit),
                _ => None,
            })
            .enumerate()
            .map(|(record, qubit)| Instruction::Measure {
                qubit,
                classical_bit: record,
            })
            .collect();
        let mut stab = StabilizerBackend::new(seed);
        stab.init(circuit.num_qubits, num_measurements)?;
        stab.apply_instructions(&circuit.instructions[..first_measure])?;
        stab.apply_instructions(&records)?;
        stab.classical_results().to_vec()
    };

    let num_meas_words = num_measurements.div_ceil(64);
    let mut flip_rows: Vec<Vec<u64>> = vec![vec![0u64; num_meas_words]; rank];

    for (j, &pcol) in pivot_cols.iter().enumerate() {
        for (i, x_row) in x_rows.iter().enumerate() {
            if get_bit(x_row, pcol) {
                flip_rows[j][i / 64] |= 1u64 << (i % 64);
            }
        }
    }

    Ok(finish_sampler(
        flip_rows,
        rank,
        num_measurements,
        &ref_bits,
        seed,
    ))
}

/// Sample shots via the compiled (Heisenberg-picture) path.
///
/// Returns `Vec<Vec<bool>>`, inherently O(num_shots) memory.
/// For bounded-memory streaming at large shot counts, use
/// `compile_measurements` + `sample_chunked` / `sample_counts` directly.
///
/// Requires the same circuit subset as [`compile_measurements`], namely
/// terminal measurements with no resets or classical conditionals.
///
/// # Examples
///
/// ```
/// use prism_q::{CircuitBuilder, run_shots_compiled};
///
/// let circuit = CircuitBuilder::new(2).h(0).cx(0, 1).measure_all().build();
/// let result = run_shots_compiled(&circuit, 100, 42).expect("sampling failed");
/// let counts = result.counts();
/// // Bell state: only 00 and 11 occur.
/// assert_eq!(counts.len(), 2);
/// assert_eq!(counts.get(&vec![0b00]).unwrap() + counts.get(&vec![0b11]).unwrap(), 100);
/// ```
pub fn run_shots_compiled(circuit: &Circuit, num_shots: usize, seed: u64) -> Result<ShotsResult> {
    let mut sampler = compile_measurements(circuit, seed)?;
    Ok(shots_result(&mut sampler, circuit, num_shots))
}

/// Like [`run_shots_compiled`] but routes BTS sampling through the GPU when the
/// circuit compiles to a flat sparse parity matrix and `num_shots` reaches the
/// GPU BTS threshold. The threshold defaults to
/// [`crate::gpu::BTS_MIN_SHOTS_DEFAULT`] and can be overridden with
/// `PRISM_GPU_BTS_MIN_SHOTS`. Requires the `gpu` feature and a working CUDA
/// context.
#[cfg(feature = "gpu")]
pub fn run_shots_compiled_with_gpu(
    circuit: &Circuit,
    num_shots: usize,
    seed: u64,
    context: std::sync::Arc<crate::gpu::GpuContext>,
) -> Result<ShotsResult> {
    let mut sampler = compile_measurements(circuit, seed)?.with_gpu(context);
    Ok(shots_result(&mut sampler, circuit, num_shots))
}

fn shots_result(sampler: &mut CompiledSampler, circuit: &Circuit, num_shots: usize) -> ShotsResult {
    let packed = sampler.sample_bulk_packed(num_shots);
    let shots = crate::engines::shots::packed_shots_to_classical_bits(
        &packed,
        &circuit.measurement_map(),
        circuit.num_classical_bits,
    );
    ShotsResult::from_shots(shots, circuit.num_classical_bits).with_metadata(
        crate::metadata::RunMetadata::exact(crate::metadata::ResolvedBackend::CompiledStabilizer)
            .with_engine(crate::metadata::Engine::CompiledSampler),
    )
}
