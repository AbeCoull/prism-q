//! Column-major mode for long Clifford runs on wide tableaus: the gate rows are transposed
//! once into per-qubit columns, each gate in the run updates whole columns, and the rows
//! are written back when the run ends.

use crate::circuit::Instruction;
use crate::gates::Gate;

use super::GateRows;

/// Narrowest register the column mode serves, the width at which the row-major flush
/// starts gathering cross-word gates into columns.
pub(crate) const MIN_QUBITS_FOR_COLS: usize = 256;

#[inline]
pub(crate) fn columns_enabled(n: usize) -> bool {
    n >= MIN_QUBITS_FOR_COLS
}

/// Whether a run with `cross` cross-word two-qubit gates moves to columns. Entry and exit
/// cost about as much as gathering and scattering two columns per tableau word through
/// the row-major cross-word flush, so the run needs about one cross-word gate per word.
#[inline]
pub(crate) fn run_takes_columns(cross: usize, num_words: usize) -> bool {
    cross >= num_words
}

/// Transpose a 64x64 bit block in place: bit `j` of word `i` moves to bit `i` of word `j`.
#[inline(always)]
fn transpose64(a: &mut [u64; 64]) {
    let mut j = 32usize;
    let mut m = 0x0000_0000_FFFF_FFFFu64;
    while j != 0 {
        let mut k = 0usize;
        while k < 64 {
            let t = ((a[k] >> j) ^ a[k + j]) & m;
            a[k] ^= t << j;
            a[k + j] ^= t;
            k = (k + j + 1) & !j;
        }
        j >>= 1;
        m ^= m << j;
    }
}

fn is_col_gate(gate: &Gate) -> bool {
    matches!(
        gate,
        Gate::Id
            | Gate::H
            | Gate::S
            | Gate::Sdg
            | Gate::X
            | Gate::Y
            | Gate::Z
            | Gate::SX
            | Gate::SXdg
            | Gate::Cx
            | Gate::Cz
            | Gate::Swap
    )
}

/// Length of the leading run the columns can carry, and how many of its two-qubit gates
/// cross a word boundary. Barriers stay inside a run; a conditional Clifford gate does only
/// when `conditionals` is set, since the gates-only batch skips conditionals.
pub(crate) fn col_run(instructions: &[Instruction], conditionals: bool) -> (usize, usize) {
    let mut cross = 0;
    for (i, instruction) in instructions.iter().enumerate() {
        let (gate, targets) = match instruction {
            Instruction::Gate { gate, targets } => (gate, targets),
            Instruction::Conditional { gate, targets, .. } if conditionals => (gate, targets),
            Instruction::Barrier { .. } => continue,
            _ => return (i, cross),
        };
        if !is_col_gate(gate) {
            return (i, cross);
        }
        if let [a, b] = targets.as_slice()
            && a / 64 != b / 64
        {
            cross += 1;
        }
    }
    (instructions.len(), cross)
}

/// One qubit's X and Z bits across a 256-row strip, sized and aligned to a single
/// 64-byte cache line so two-qubit gates touch two cache lines and Rayon strips never
/// share a line.
#[repr(C, align(64))]
#[derive(Clone, Copy, Default)]
struct QubitStrip {
    x: [u64; STRIP_CW],
    z: [u64; STRIP_CW],
}

/// Column buffer kept across runs on [`StabilizerBackend`](super::super::StabilizerBackend).
#[derive(Default)]
pub(crate) struct ColumnScratch {
    cols: Vec<QubitStrip>,
}

/// Row words per strip (4 * 64 = 256 rows = one 256-bit AVX2 vector per half).
const STRIP_CW: usize = 4;

/// Minimum strip count to fan strips across Rayon workers.
#[cfg(feature = "parallel")]
const MIN_PAR_STRIPS: usize = 3;

/// Minimum `cw * run.len()` word-ops to fan strips across Rayon workers. Below this
/// threshold, waking parked Rayon threads after a single-threaded SGI prefix costs more
/// than running the strips serially (`random_pairs/1000` sits at ~144k; `d50/1000` and
/// `d100/1000` sit at ~1.1M and ~2.3M).
#[cfg(feature = "parallel")]
const MIN_PAR_WORK: usize = 500_000;

/// Apply a run accepted by [`col_run`] to the gate rows through columns. A conditional
/// gate reads `classical_bits`, which no instruction in the run can change.
pub(crate) fn apply_run(
    rows: GateRows<'_>,
    scratch: &mut ColumnScratch,
    run: &[Instruction],
    classical_bits: &[bool],
) {
    let n = rows.n;
    let nw = rows.num_words;
    let stride = 2 * nw;
    let gate_rows = rows.phase.len() - rows.row_start;
    if gate_rows == 0 || run.is_empty() {
        return;
    }

    let cw = gate_rows.div_ceil(64);
    let num_strips = cw.div_ceil(STRIP_CW);
    scratch.cols.resize(num_strips * n, QubitStrip::default());

    let xz_gate = &mut rows.xz[rows.row_start * stride..];
    let phase_gate = &mut rows.phase[rows.row_start..];
    let rows_per_strip = STRIP_CW * 64;

    #[cfg(feature = "parallel")]
    if num_strips >= MIN_PAR_STRIPS && cw.saturating_mul(run.len()) >= MIN_PAR_WORK {
        use rayon::prelude::*;
        xz_gate
            .par_chunks_mut(rows_per_strip * stride)
            .zip(phase_gate.par_chunks_mut(rows_per_strip))
            .zip(scratch.cols.par_chunks_mut(n))
            .for_each(|((xz_strip, ph_strip), col_strip)| {
                process_strip(n, nw, xz_strip, ph_strip, col_strip, run, classical_bits);
            });
        return;
    }

    for ((xz_strip, ph_strip), col_strip) in xz_gate
        .chunks_mut(rows_per_strip * stride)
        .zip(phase_gate.chunks_mut(rows_per_strip))
        .zip(scratch.cols.chunks_mut(n))
    {
        process_strip(n, nw, xz_strip, ph_strip, col_strip, run, classical_bits);
    }
}

fn process_strip(
    n: usize,
    nw: usize,
    xz_strip: &mut [u64],
    ph_strip: &mut [bool],
    cols: &mut [QubitStrip],
    run: &[Instruction],
    classical_bits: &[bool],
) {
    let live_rows = ph_strip.len();
    let sw = live_rows.div_ceil(64);
    let mut phase = [0u64; STRIP_CW];
    gather(n, nw, xz_strip, ph_strip, live_rows, sw, cols, &mut phase);
    for instruction in run {
        match instruction {
            Instruction::Gate { gate, targets } => apply_gate(cols, &mut phase, gate, targets),
            Instruction::Conditional {
                condition,
                gate,
                targets,
            } if condition.evaluate(classical_bits) => apply_gate(cols, &mut phase, gate, targets),
            _ => {}
        }
    }
    scatter(n, nw, xz_strip, ph_strip, live_rows, sw, cols, &phase);
}

#[allow(clippy::too_many_arguments)]
fn gather(
    n: usize,
    nw: usize,
    src: &[u64],
    ph_src: &[bool],
    live_rows: usize,
    sw: usize,
    cols: &mut [QubitStrip],
    phase: &mut [u64; STRIP_CW],
) {
    let stride = 2 * nw;
    let mut block = [0u64; 64];
    for rb in 0..sw {
        let r0 = rb * 64;
        let live = (live_rows - r0).min(64);
        for w in 0..nw {
            for (i, slot) in block.iter_mut().enumerate() {
                *slot = if i < live {
                    src[(r0 + i) * stride + w]
                } else {
                    0
                };
            }
            transpose64(&mut block);
            let q_end = (n - w * 64).min(64);
            for (j, &word) in block[..q_end].iter().enumerate() {
                cols[w * 64 + j].x[rb] = word;
            }

            let z_off = nw + w;
            for (i, slot) in block.iter_mut().enumerate() {
                *slot = if i < live {
                    src[(r0 + i) * stride + z_off]
                } else {
                    0
                };
            }
            transpose64(&mut block);
            for (j, &word) in block[..q_end].iter().enumerate() {
                cols[w * 64 + j].z[rb] = word;
            }
        }
    }
    if sw < STRIP_CW {
        for q in cols.iter_mut() {
            for rb in sw..STRIP_CW {
                q.x[rb] = 0;
                q.z[rb] = 0;
            }
        }
    }
    for (i, &p) in ph_src.iter().enumerate() {
        phase[i / 64] |= (p as u64) << (i % 64);
    }
}

#[allow(clippy::too_many_arguments)]
fn scatter(
    n: usize,
    nw: usize,
    dst: &mut [u64],
    ph_dst: &mut [bool],
    live_rows: usize,
    sw: usize,
    cols: &[QubitStrip],
    phase: &[u64; STRIP_CW],
) {
    let stride = 2 * nw;
    let mut block = [0u64; 64];
    for rb in 0..sw {
        let r0 = rb * 64;
        let live = (live_rows - r0).min(64);
        for w in 0..nw {
            let q_end = (n - w * 64).min(64);
            for (j, slot) in block.iter_mut().enumerate() {
                *slot = if j < q_end { cols[w * 64 + j].x[rb] } else { 0 };
            }
            transpose64(&mut block);
            for (i, &word) in block[..live].iter().enumerate() {
                dst[(r0 + i) * stride + w] = word;
            }

            let z_off = nw + w;
            for (j, slot) in block.iter_mut().enumerate() {
                *slot = if j < q_end { cols[w * 64 + j].z[rb] } else { 0 };
            }
            transpose64(&mut block);
            for (i, &word) in block[..live].iter().enumerate() {
                dst[(r0 + i) * stride + z_off] = word;
            }
        }
    }
    for (i, p) in ph_dst.iter_mut().enumerate() {
        *p = (phase[i / 64] >> (i % 64)) & 1 == 1;
    }
}

#[inline(always)]
fn pair_mut(cols: &mut [QubitStrip], a: usize, b: usize) -> (&mut QubitStrip, &mut QubitStrip) {
    if a < b {
        let (head, tail) = cols.split_at_mut(b);
        (&mut head[a], &mut tail[0])
    } else {
        let (head, tail) = cols.split_at_mut(a);
        (&mut tail[0], &mut head[b])
    }
}

#[inline(always)]
#[allow(clippy::needless_range_loop)]
fn apply_gate(
    cols: &mut [QubitStrip],
    phase: &mut [u64; STRIP_CW],
    gate: &Gate,
    targets: &[usize],
) {
    match gate {
        Gate::Cx => {
            let (qa, qb) = pair_mut(cols, targets[0], targets[1]);
            for i in 0..STRIP_CW {
                phase[i] ^= qa.x[i] & qb.z[i] & !(qb.x[i] ^ qa.z[i]);
                qb.x[i] ^= qa.x[i];
                qa.z[i] ^= qb.z[i];
            }
        }
        Gate::Cz => {
            let (qa, qb) = pair_mut(cols, targets[0], targets[1]);
            for i in 0..STRIP_CW {
                phase[i] ^= qa.x[i] & qb.x[i] & (qa.z[i] ^ qb.z[i]);
                qa.z[i] ^= qb.x[i];
                qb.z[i] ^= qa.x[i];
            }
        }
        Gate::Swap => {
            let (qa, qb) = pair_mut(cols, targets[0], targets[1]);
            std::mem::swap(&mut qa.x, &mut qb.x);
            std::mem::swap(&mut qa.z, &mut qb.z);
        }
        Gate::H => {
            let qq = &mut cols[targets[0]];
            for i in 0..STRIP_CW {
                phase[i] ^= qq.x[i] & qq.z[i];
            }
            std::mem::swap(&mut qq.x, &mut qq.z);
        }
        Gate::S => {
            let qq = &mut cols[targets[0]];
            for i in 0..STRIP_CW {
                phase[i] ^= qq.x[i] & qq.z[i];
                qq.z[i] ^= qq.x[i];
            }
        }
        Gate::Sdg => {
            let qq = &mut cols[targets[0]];
            for i in 0..STRIP_CW {
                qq.z[i] ^= qq.x[i];
                phase[i] ^= qq.x[i] & qq.z[i];
            }
        }
        Gate::X => {
            let qq = &cols[targets[0]];
            for i in 0..STRIP_CW {
                phase[i] ^= qq.z[i];
            }
        }
        Gate::Y => {
            let qq = &cols[targets[0]];
            for i in 0..STRIP_CW {
                phase[i] ^= qq.x[i] ^ qq.z[i];
            }
        }
        Gate::Z => {
            let qq = &cols[targets[0]];
            for i in 0..STRIP_CW {
                phase[i] ^= qq.x[i];
            }
        }
        Gate::SX => {
            let qq = &mut cols[targets[0]];
            for i in 0..STRIP_CW {
                phase[i] ^= qq.z[i] & !qq.x[i];
                qq.x[i] ^= qq.z[i];
            }
        }
        Gate::SXdg => {
            let qq = &mut cols[targets[0]];
            for i in 0..STRIP_CW {
                phase[i] ^= qq.x[i] & qq.z[i];
                qq.x[i] ^= qq.z[i];
            }
        }
        Gate::Id => {}
        _ => unreachable!("col_run admits Clifford gates only"),
    }
}

#[cfg(test)]
#[path = "colmajor_tests.rs"]
mod tests;
