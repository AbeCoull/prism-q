//! Gate definitions and matrix representations.
//!
//! `Gate` is 16 bytes with large payloads boxed; matrices are returned as stack arrays.

use num_complex::Complex64;

pub(crate) mod batch_tables;
mod data;
mod diagonal;
mod matrix;
mod ops;
pub(crate) mod spectral;
mod tile;
mod validate;

#[cfg(test)]
use crate::pauli::PauliAxis;
pub use data::*;
pub(crate) use matrix::*;
#[cfg(test)]
use ops::format_angle;
#[cfg(test)]
use std::f64::consts::PI;
pub(crate) use tile::*;
pub(crate) use validate::accumulate_gram_upper;

/// Zero threshold on an entry's `norm_sqr` in `preserves_sparsity`.
const NEAR_ZERO_NORM_SQ: f64 = 1e-24;

/// Per-entry norm tolerance for identity, diagonal, and controlled-phase checks.
/// `RECOGNIZE_EPS` is held at this value so the matrix recognizers cannot accept a
/// gate the fusion pass's identity drop would reject.
pub(crate) const IDENTITY_EPS: f64 = 1e-12;

/// Quantum gate identifier.
///
/// Payloads larger than an `f64` are boxed to hold the enum at 16 bytes.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Gate {
    /// Identity.
    Id,
    /// Pauli-X (bit flip).
    X,
    /// Pauli-Y.
    Y,
    /// Pauli-Z (phase flip).
    Z,
    /// Hadamard.
    H,
    /// S gate (√Z).
    S,
    /// S† gate.
    Sdg,
    /// T gate (π/8).
    T,
    /// T† gate.
    Tdg,
    /// √X gate.
    SX,
    /// √X† gate.
    SXdg,

    /// Rotation about X-axis by angle (radians).
    Rx(f64),
    /// Rotation about Y-axis by angle (radians).
    Ry(f64),
    /// Rotation about Z-axis by angle (radians).
    Rz(f64),
    /// Phase gate `[[1,0],[0,e^{iθ}]]`.
    P(f64),

    /// ZZ rotation: diag(e^{-iθ/2}, e^{iθ/2}, e^{iθ/2}, e^{-iθ/2}).
    /// Qubit order: [q0, q1] (symmetric).
    Rzz(f64),

    /// Controlled-X (CNOT). Qubit order: [control, target].
    Cx,
    /// Controlled-Z. Qubit order: [q0, q1] (symmetric).
    Cz,
    /// SWAP. Qubit order: [q0, q1] (symmetric).
    Swap,

    /// Controlled-unitary on the target when the control is |1⟩. Qubit order:
    /// [control, target].
    Cu(Box<[[Complex64; 2]; 2]>),

    /// Multi-controlled unitary on the target when every control is |1⟩. Qubit
    /// order: `[ctrl_0, ctrl_1, ..., ctrl_{k-1}, target]`.
    Mcu(Box<McuData>),

    /// Pre-fused single-qubit unitary (product of consecutive gates on the same target).
    Fused(Box<[[Complex64; 2]; 2]>),

    /// Controlled phases sharing a control. Source instructions list the control first,
    /// followed by the phase qubits. Fusion stores just the control in its output.
    BatchPhase(Box<BatchPhaseData>),

    /// Rzz gates applied in one pass.
    BatchRzz(Box<BatchRzzData>),

    /// A run of diagonal 1q and 2q gates applied in one sweep through a phase LUT.
    DiagonalBatch(Box<DiagonalBatchData>),

    /// Single-qubit gates on distinct qubits, applied in one tiled pass.
    MultiFused(Box<MultiFusedData>),

    /// Pre-fused two-qubit unitary, with adjacent single-qubit gates absorbed.
    Fused2q(Box<[[Complex64; 4]; 4]>),

    /// Two-qubit gates applied in one tiled pass.
    Multi2q(Box<Multi2qData>),

    /// Quantum Fourier Transform on `start..start+num`, `q[start]` the least
    /// significant bit unless `big_endian`.
    ///
    /// The flags select the gate sequence [`crate::circuit::qft_textbook_steps`]
    /// expands to: `swaps` appends the bit-reversal swaps, `big_endian` mirrors
    /// the qubit labels so the first H lands on `q[start]`, and `inverse` is the
    /// exact adjoint of that sequence. The CPU statevector runs blocks starting at
    /// `q[0]` as an FFT over each `2^num` amplitude chunk. Other blocks and other
    /// backends expand to the textbook gates before execution.
    QftBlock {
        start: u8,
        num: u8,
        inverse: bool,
        swaps: bool,
        big_endian: bool,
    },

    /// Multi-qubit Pauli rotation `exp(-i θ P / 2)`. The `PauliRotData` letter
    /// at index `i` acts on the instruction's `targets[i]`.
    ///
    /// Built by [`crate::Circuit::add_pauli_rotation`], which lowers weight-1
    /// strings to `Rx`/`Ry`/`Rz` and two-qubit `ZZ` to `Rzz`, so only the
    /// residual multi-qubit strings construct this variant. The CPU
    /// statevector applies it in one pass; backends without the kernel receive
    /// the CNOT-ladder lowering from `circuit::expand_pauli_rotations`.
    PauliRot(Box<PauliRotData>),

    /// Pauli rotations applied in order in one cache-tiled pass. Targets list every
    /// qubit the strings touch, ascending.
    MultiPauliRot(Box<MultiPauliRotData>),

    /// Dense unitary on three or more qubits, a row-major `2^k x 2^k` matrix
    /// with `targets[0]` the most significant bit of both indices, the packing
    /// [`Gate::matrix_4x4`] uses.
    ///
    /// Built only by [`Gate::unitary`], which lowers one and two qubit matrices
    /// and the structured wider ones into the existing variants. The CPU and GPU
    /// statevector and density matrix backends apply it through dense kernels;
    /// factored, MPS, and tensor network backends apply it through their dense
    /// paths, and every other backend declines it by name.
    Unitary(Box<UnitaryData>),
}

const _: () = assert!(std::mem::size_of::<Gate>() == 16);

/// Widest matrix [`Gate::unitary`] accepts, in qubits.
///
/// Twelve qubits corresponds to a 4096 x 4096 complex128 matrix (256 MiB),
/// preventing accidental gigabyte allocations while supporting arbitrary
/// multi-qubit unitaries within memory limits.
pub const MAX_UNITARY_QUBITS: usize = 12;

/// Tolerance on `max |(U^dagger U - I)_ij|` for a matrix [`Gate::unitary`]
/// accepts, matching the norm tolerance on a caller-supplied start state.
const UNITARY_EPS: f64 = 1e-9;

pub(crate) use diagonal::{diag_entries_phase, diagonal_batch};
pub(crate) use ops::principal_angle;

#[cfg(test)]
mod tests;
