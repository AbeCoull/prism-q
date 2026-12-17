//! Factored statevector backend.
//!
//! Maintains separate sub-state vectors per entangled qubit group. When a
//! multi-qubit gate bridges two groups, they merge via tensor product. A
//! measurement or reset leaves its qubit product with the rest of the group, so
//! it splits back out into a group of its own once the group is wide enough to
//! pay for the split. For sparse-entanglement circuits this is exponentially
//! cheaper than a monolithic 2^n statevector.
//!
//! # Memory layout
//!
//! - One dense `Vec<Complex64>` per group, length 2^k for k group qubits;
//!   total cost is the sum over groups, dominated by the largest.
//! - Each group lists its global qubits sorted ascending; position = local
//!   qubit index. A global map resolves qubit to group.
//! - A split compacts its group in place and keeps the allocation, so a split
//!   qubit merging back in grows the group without allocating.
//!
//! # Gate support
//!
//! The full gate set, applied with the statevector kernels inside each group.
//! Rayon and SIMD paths engage per group at `PARALLEL_THRESHOLD_QUBITS`.
//! Shot sampling and Pauli expectations run natively per group, so both work
//! past 64 qubits.
//!
//! # When to prefer this backend
//!
//! - Entanglement confined to small qubit groups (parallel subcircuits,
//!   ancilla blocks, sparse couplings). Auto dispatch selects it on partial
//!   independence.
//!
//! # When NOT to use this backend
//!
//! - Circuits that entangle most qubits into one group; the largest group
//!   degenerates to a full statevector plus merge cost.

macro_rules! seq_or_par {
    ($cond:expr, $seq:expr, $par:expr) => {{
        #[cfg(feature = "parallel")]
        if $cond {
            $par
        } else {
            $seq
        }
        #[cfg(not(feature = "parallel"))]
        $seq
    }};
}

mod kernels;
#[cfg(test)]
mod tests;

mod backend_impl;
mod ops;

use num_complex::Complex64;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use smallvec::SmallVec;

use crate::limits::ResolvedLimits;

use crate::backend::statevector::kernels::BatchTableScratch;

type GateList = SmallVec<[(usize, [[Complex64; 2]; 2]); 4]>;

/// Narrowest sub-state a measurement or reset splits. Below it, the split and
/// the merge that usually follows cost more than the halved sweeps return.
const MIN_SPLIT_QUBITS: usize = 7;

/// Narrowest sub-state that amortizes building a 256-entry phase lookup table
/// over direct per-entry sweeps.
const MIN_LUT_QUBITS: usize = 9;

struct SubState {
    state: Vec<Complex64>,
    /// Global qubit indices, sorted ascending. Position = local qubit index.
    qubits: SmallVec<[usize; 8]>,
    /// Set when a narrow block collapsed or took a rank-1 jump in place so a
    /// later merge crossing `MIN_SPLIT_QUBITS` disconnects product pieces first.
    maybe_separable: bool,
}

/// Dynamic split-state backend that merges sub-states on demand.
pub struct FactoredBackend {
    num_qubits: usize,
    /// Maps global qubit index -> sub-state index in `substates`.
    qubit_to_substate: Vec<usize>,
    /// Active sub-states. Slots become `None` after merge (consumed into another).
    substates: Vec<Option<SubState>>,
    classical_bits: Vec<bool>,
    rng: ChaCha8Rng,
    limits: ResolvedLimits,
    batch_tables: BatchTableScratch,
}

use backend_impl::MaskGroup;

impl FactoredBackend {
    /// Backend under the process default [`Limits`](crate::Limits).
    pub fn new(seed: u64) -> Self {
        Self::with_limits(seed, &ResolvedLimits::process_default())
    }

    pub(crate) fn with_limits(seed: u64, limits: &ResolvedLimits) -> Self {
        Self {
            num_qubits: 0,
            qubit_to_substate: Vec::new(),
            substates: Vec::new(),
            classical_bits: Vec::new(),
            rng: ChaCha8Rng::seed_from_u64(seed),
            limits: *limits,
            batch_tables: BatchTableScratch::default(),
        }
    }
}
