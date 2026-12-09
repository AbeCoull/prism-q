//! Chained-Cat stabilizer decomposition and FastNorm sequential Born sampling for
//! terminal Clifford+T circuits past the split register cap.

mod cat;
mod equatorial;
mod qstate;
mod sampler;

use num_complex::Complex64;

#[cfg(test)]
use cat::chained_cat_magic_states;
#[cfg(test)]
use equatorial::{
    EquatorialState, equatorial_overlap_both, equatorial_overlap_single, eval_quad_sum_pair,
    eval_quad_sum_single,
};
#[cfg(test)]
use qstate::{QState, pow2_half};
pub(crate) use sampler::FastNormSampler;

/// Default equatorial samples `L` per sequential FastNorm step.
pub(crate) const DEFAULT_FASTNORM_SAMPLES: usize = 64;

/// Default remaining register width at which sampling switches to exact dense contraction.
pub(crate) const DEFAULT_FASTNORM_TAIL_QUBITS: usize = 8;

/// Maximum exact tail width supported by the stack contraction buffer (`2^10` amplitudes).
const MAX_TAIL_QUBITS: usize = 10;

/// Maximum active T count accepted by the Chained-Cat FastNorm fallback.
pub(crate) const MAX_FASTNORM_T: usize = 32;

/// Maximum stabilizer terms accepted by the Chained-Cat FastNorm fallback.
pub(crate) const MAX_FASTNORM_TERMS: usize = 16_384;

/// Maximum qubits held inside a compact Q-form stabilizer state (covers `t <= 32` plus
/// temporary ancillas during `cat_6` chaining).
const MAX_QFORM_QUBITS: usize = 40;

const PHASE4_LUT: [Complex64; 4] = [
    Complex64::new(1.0, 0.0),
    Complex64::new(0.0, 1.0),
    Complex64::new(-1.0, 0.0),
    Complex64::new(0.0, -1.0),
];

/// Configuration for [`FastNormSampler`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct FastNormConfig {
    /// Equatorial stabilizer samples `L` used to estimate each conditional norm.
    pub(crate) num_samples: usize,
    /// Remaining qubit count at or below which sampling switches to exact dense contraction.
    pub(crate) tail_qubits: usize,
}

impl Default for FastNormConfig {
    fn default() -> Self {
        Self {
            num_samples: DEFAULT_FASTNORM_SAMPLES,
            tail_qubits: DEFAULT_FASTNORM_TAIL_QUBITS,
        }
    }
}

/// Exact number of stabilizer terms in the Chained-Cat decomposition of `|T>^{\otimes t}`.
///
/// Uses `|cat_{4l+2}>` of rank `3^l` from chaining `l` copies of `|cat_6>`, giving
/// `2 * 3^l` terms for `t = 4l + 2` and `t = 4l + 1`, and `4 * 3^{l-1}` terms for
/// `t = 4l` and `t = 4l - 1`. Returns `None` on `usize` overflow.
pub(crate) fn chained_cat_term_count(t: usize) -> Option<usize> {
    if t == 0 {
        return Some(1);
    }
    if t <= 2 {
        return Some(2);
    }
    match t % 4 {
        1 => {
            let l = (t - 1) / 4;
            3usize.checked_pow(l as u32)?.checked_mul(2)
        }
        2 => {
            let l = (t - 2) / 4;
            3usize.checked_pow(l as u32)?.checked_mul(2)
        }
        3 => {
            let l = (t + 1) / 4;
            3usize.checked_pow((l - 1) as u32)?.checked_mul(4)
        }
        0 => {
            let l = t / 4;
            3usize.checked_pow((l - 1) as u32)?.checked_mul(4)
        }
        _ => unreachable!(),
    }
}

#[cfg(test)]
mod tests;
