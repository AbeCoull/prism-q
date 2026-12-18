//! Shared backend validators, index helpers, and packed basis-state samples.

use num_complex::Complex64;

use super::parallel::state_norm_sqr;
use crate::error::Result;
use crate::platform::{NORM_CLAMP_MIN, PHASE_IS_ONE_EPS};

/// Insert a zero bit at `bit_pos`, shifting all higher bits left by one.
///
/// Maps a compact iteration index to a state-vector index with a gap at
/// `bit_pos`. Chaining multiple calls (in ascending `bit_pos` order) creates
/// gaps at all controlled-gate qubit positions.
#[inline(always)]
pub(crate) fn insert_zero_bit(val: usize, bit_pos: usize) -> usize {
    let lo = val & ((1 << bit_pos) - 1);
    let hi = val >> bit_pos;
    (hi << (bit_pos + 1)) | lo
}

/// Insert zero bits at every position in `sorted` (ascending order).
#[inline(always)]
pub(crate) fn insert_zero_bits(mut val: usize, sorted: &[usize]) -> usize {
    for &q in sorted {
        val = insert_zero_bit(val, q);
    }
    val
}

/// Validate that every qubit index in `qubits` is within `0..num_qubits` and distinct.
pub(crate) fn validate_distinct_qubits(
    label: &str,
    qubits: &[usize],
    num_qubits: usize,
) -> Result<()> {
    for (i, &q) in qubits.iter().enumerate() {
        if q >= num_qubits {
            return Err(crate::error::PrismError::InvalidQubit {
                index: q,
                register_size: num_qubits,
            });
        }
        if qubits[..i].contains(&q) {
            return Err(crate::error::PrismError::InvalidParameter {
                message: format!("{label} targets must be distinct, got qubit {q} twice"),
            });
        }
    }
    Ok(())
}

/// Validate target indices and matrix dimensions for an arbitrary-width Kraus call,
/// returning `(dim, mat_len)` where `dim = 2^k` and `mat_len = 4^k`.
pub(crate) fn validate_kraus_call(
    label: &str,
    targets: &[usize],
    kraus: &[Vec<Complex64>],
    num_qubits: usize,
) -> Result<(usize, usize)> {
    use crate::error::PrismError;
    let k = targets.len();
    if k == 0 {
        return Err(PrismError::InvalidParameter {
            message: format!("{label} requires at least one target qubit"),
        });
    }
    if kraus.is_empty() {
        return Err(PrismError::InvalidParameter {
            message: format!("{label} must contain at least one operator"),
        });
    }
    validate_distinct_qubits(label, targets, num_qubits)?;
    let dim = 1usize
        .checked_shl(k as u32)
        .ok_or_else(|| PrismError::InvalidParameter {
            message: format!("{label} width {k} overflows dimension"),
        })?;
    let mat_len = dim
        .checked_mul(dim)
        .ok_or_else(|| PrismError::InvalidParameter {
            message: format!("{label} matrix dimension {dim}x{dim} overflows length"),
        })?;
    for (idx, op) in kraus.iter().enumerate() {
        if op.len() != mat_len {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "{label} operator {idx} needs {mat_len} entries ({dim}x{dim}), got {}",
                    op.len()
                ),
            });
        }
    }
    Ok((dim, mat_len))
}

/// Tolerance on `| ||psi||^2 - 1 |` for a caller-supplied start state.
pub(crate) const INITIAL_STATE_NORM_EPS: f64 = 1e-9;

/// Minimum probability accepted by postselection (`project_qubit`).
/// Outcomes at or below this floor are rejected as impossible without mutating state.
pub(crate) const PROJECT_ZERO_EPS: f64 = 1e-15;

/// Reject a start state that is not a normalized amplitude vector over a whole
/// number of qubits.
///
/// An unnormalized vector is rejected rather than rescaled: the dense backends
/// carry a deferred normalization factor that a start state resets to 1, so
/// rescaling here would hide the caller's error inside that factor. Finiteness
/// is checked first, since a NaN amplitude makes the norm comparison itself
/// false.
pub(crate) fn validate_initial_amplitudes(amplitudes: &[Complex64]) -> Result<()> {
    let dim = amplitudes.len();
    if !dim.is_power_of_two() || dim < 2 {
        return Err(crate::error::PrismError::InvalidParameter {
            message: format!("start state length must be a power of 2 and >= 2, got {dim}"),
        });
    }
    if amplitudes
        .iter()
        .any(|a| !a.re.is_finite() || !a.im.is_finite())
    {
        return Err(crate::error::PrismError::InvalidParameter {
            message: "start state has a non-finite amplitude".to_string(),
        });
    }
    let norm_sqr = state_norm_sqr(amplitudes);
    if (norm_sqr - 1.0).abs() > INITIAL_STATE_NORM_EPS {
        return Err(crate::error::PrismError::InvalidParameter {
            message: format!(
                "start state must be normalized, squared norm is {norm_sqr}; scale the \
                 amplitudes by 1/sqrt of it"
            ),
        });
    }
    Ok(())
}

/// Tolerance on `|rho[i][j] - conj(rho[j][i])|` for a caller-supplied mixture,
/// scaled by the larger of the two magnitudes when that exceeds 1.
pub(crate) const INITIAL_MIXTURE_HERMITIAN_EPS: f64 = 1e-12;

/// Reject a start mixture that is not a Hermitian, unit-trace `4^n` buffer in
/// the density-matrix layout, returning `n` otherwise.
///
/// Positive semidefiniteness is not checked: it needs an eigendecomposition
/// the backend does not carry, and a mixture with a negative eigenvalue
/// evolves without complaint, so that check stays with the caller.
pub(crate) fn validate_initial_density_matrix(rho: &[Complex64]) -> Result<usize> {
    let len = rho.len();
    let exponent = len.trailing_zeros();
    if !len.is_power_of_two() || len < 4 || !exponent.is_multiple_of(2) {
        return Err(crate::error::PrismError::InvalidParameter {
            message: format!(
                "start density matrix length must be 4^n for n >= 1 qubits, got {len}"
            ),
        });
    }
    if rho.iter().any(|a| !a.re.is_finite() || !a.im.is_finite()) {
        return Err(crate::error::PrismError::InvalidParameter {
            message: "start density matrix has a non-finite entry".to_string(),
        });
    }
    let num_qubits = (exponent / 2) as usize;
    let dim = 1usize << num_qubits;
    for r in 0..dim {
        for c in r..dim {
            let upper = rho[r * dim + c];
            let lower = rho[c * dim + r];
            let scale = upper.norm().max(lower.norm()).max(1.0);
            if (upper - lower.conj()).norm() > INITIAL_MIXTURE_HERMITIAN_EPS * scale {
                return Err(crate::error::PrismError::InvalidParameter {
                    message: format!(
                        "start density matrix is not Hermitian: entry ({r}, {c}) is {upper} \
                         but entry ({c}, {r}) conjugates to {}",
                        lower.conj()
                    ),
                });
            }
        }
    }
    let trace: f64 = (0..dim).map(|r| rho[r * dim + r].re).sum();
    if (trace - 1.0).abs() > INITIAL_STATE_NORM_EPS {
        return Err(crate::error::PrismError::InvalidParameter {
            message: format!(
                "start density matrix must have unit trace, trace is {trace}; scale the \
                 entries by 1/trace"
            ),
        });
    }
    Ok(num_qubits)
}

/// Whether `phase` equals `1+0i` within [`PHASE_IS_ONE_EPS`].
#[inline(always)]
pub(crate) fn is_phase_one(phase: Complex64) -> bool {
    (phase.re - 1.0).abs() < PHASE_IS_ONE_EPS && phase.im.abs() < PHASE_IS_ONE_EPS
}

/// Renormalization factor `1/sqrt(P(outcome))` after measurement collapse,
/// with the probability clamped to [`NORM_CLAMP_MIN`].
#[inline(always)]
pub(crate) fn measurement_inv_norm(outcome: bool, prob_one: f64) -> f64 {
    let prob_outcome = if outcome { prob_one } else { 1.0 - prob_one };
    1.0 / prob_outcome.clamp(NORM_CLAMP_MIN, 1.0).sqrt()
}

/// A save point reached a backend, which means the runner did not split the
/// instruction stream at it.
///
/// Saves are serviced between segments by `sim`, using the backend's own export
/// methods, so no backend implements one. A route that cannot split (a compiled
/// sampler, a Pauli-propagation engine) declines the circuit before it runs, and
/// this is the message if one ever slips past that check.
#[inline(always)]
pub(crate) fn save_not_applied(backend: &str, label: &str) -> crate::error::PrismError {
    crate::error::PrismError::IncompatibleBackend {
        backend: backend.to_string(),
        reason: format!(
            "save point `{label}` reached the backend; saves are recorded between              instruction segments, so this route does not support them"
        ),
    }
}

pub(crate) fn init_classical_bits(bits: &mut Vec<bool>, num: usize) {
    if bits.len() == num {
        bits.fill(false);
    } else {
        *bits = vec![false; num];
    }
}

/// Buffer width for [`sorted_mcu_qubits`]. A dense state indexes amplitudes with a
/// `usize` shift, so it never holds more than 63 qubits and an `Mcu` on one never
/// names more than that many.
pub(crate) const MCU_QUBIT_BUF: usize = 64;

/// Write `controls` plus `target` into `buf` sorted ascending, returning the count.
#[inline(always)]
pub(crate) fn sorted_mcu_qubits(
    controls: &[usize],
    target: usize,
    buf: &mut [usize; MCU_QUBIT_BUF],
) -> usize {
    let n = controls.len() + 1;
    buf[..controls.len()].copy_from_slice(controls);
    buf[controls.len()] = target;
    buf[..n].sort_unstable();
    n
}

/// Packed measurement outcomes produced by [`super::Backend::sample_basis_states`].
///
/// Holds `num_qubits.div_ceil(64)` words per shot; bit `q % 64` of word
/// `q / 64` carries the outcome for qubit `q`. Packed rather than one index
/// per shot because MPS and the factored backend run past 64 qubits, which is
/// the regime the native samplers exist for.
#[derive(Debug, Clone)]
pub struct BasisSamples {
    /// Outcome words for all shots, `words_per_shot` consecutive words each.
    words: Vec<u64>,
    /// Words per shot, `num_qubits.div_ceil(64)` with a minimum of 1.
    words_per_shot: usize,
}

impl BasisSamples {
    pub(crate) fn new(num_shots: usize, num_qubits: usize) -> Self {
        let words_per_shot = num_qubits.div_ceil(64).max(1);
        Self {
            words: vec![0u64; num_shots * words_per_shot],
            words_per_shot,
        }
    }

    #[inline(always)]
    pub(crate) fn set(&mut self, shot: usize, qubit: usize) {
        self.words[shot * self.words_per_shot + qubit / 64] |= 1u64 << (qubit % 64);
    }

    /// Record a whole shot from a basis-state index, for backends that key
    /// their state by one. A `usize` index never spans more than one word.
    #[inline(always)]
    pub(crate) fn set_index(&mut self, shot: usize, index: usize) {
        self.words[shot * self.words_per_shot] = index as u64;
    }

    pub fn num_shots(&self) -> usize {
        self.words.len() / self.words_per_shot
    }

    /// Word storage, [`Self::words_per_shot`] consecutive words per shot, so a
    /// sampler filling shots in parallel can split it into disjoint chunks.
    pub(crate) fn words_mut(&mut self) -> &mut [u64] {
        &mut self.words
    }

    pub(crate) fn words(&self) -> &[u64] {
        &self.words
    }

    pub(crate) fn words_per_shot(&self) -> usize {
        self.words_per_shot
    }

    /// Measured outcome for `qubit` in `shot`, `true` for |1⟩.
    #[inline(always)]
    pub fn bit(&self, shot: usize, qubit: usize) -> bool {
        let word = self.words[shot * self.words_per_shot + qubit / 64];
        (word >> (qubit % 64)) & 1 == 1
    }

    /// Unpack qubits `0..num_bits` of every shot, one set bit at a time rather
    /// than one [`Self::bit`] call per qubit. Only correct when classical bit
    /// `i` carries qubit `i`; callers test that before choosing this path.
    pub(crate) fn to_shots(&self, num_bits: usize) -> Vec<Vec<bool>> {
        let mut shots = vec![vec![false; num_bits]; self.num_shots()];
        let live_words = num_bits.div_ceil(64).min(self.words_per_shot);
        // Only the word straddling `num_bits` is masked, which is not
        // necessarily the last live one: a register narrower than the classical
        // register runs out of words first, and every word it does hold is
        // wholly in range.
        let straddling_word = num_bits / 64;
        let tail = num_bits % 64;
        for (s, shot) in shots.iter_mut().enumerate() {
            let row = &self.words[s * self.words_per_shot..(s + 1) * self.words_per_shot];
            for (w, &word) in row[..live_words].iter().enumerate() {
                let mut bits = word;
                if tail != 0 && w == straddling_word {
                    bits &= (1u64 << tail) - 1;
                }
                let base = w * 64;
                while bits != 0 {
                    shot[base + bits.trailing_zeros() as usize] = true;
                    bits &= bits - 1;
                }
            }
        }
        shots
    }
}
