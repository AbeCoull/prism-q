//! Exact amplitudes `<x|U|0^n>` by walking single bitstrings back through the circuit.
//!
//! A bitstring pulled back through a gate that permutes basis states or multiplies them
//! by phases stays one bitstring, a ray. Only a gate that superposes basis states splits
//! it, so the cost follows the number of such gates rather than the register width.
//! Rays that reach the same bitstring are summed. Gates on qubits that are still in a
//! product state, a leading Hadamard layer included, are folded into the state each ray
//! is read against and split nothing.
//!
//! # Memory layout
//!
//! Rays are bit-sliced, one word per wire for every 64 rays. The phases of Clifford+T
//! and Toffoli circuits are a three-bit counter per ray, so those amplitudes are integer
//! counts until the last step; other angles add one complex weight per ray.
//!
//! # Accuracy
//!
//! Nothing is pruned and results are exact to rounding. A gate matrix entry of modulus
//! below 1e-15 is read as the zero it rounds, such as `cos(pi / 2)`, so an amplitude that
//! rests on a rotation by a smaller angle comes out as zero.
//!
//! # Gate support
//!
//! Every [`Gate`](crate::Gate) variant. Measurement, reset, classical control and save
//! points are rejected.
//!
//! # When to prefer this engine
//!
//! Single amplitudes of circuits past the dense width that are mostly reversible or
//! diagonal: oracles, arithmetic and phase polynomials behind a layer of Hadamards.
//!
//! # When NOT to use this engine
//!
//! Circuits that keep mixing every qubit. The planner bounds the ray count before it
//! allocates any and refuses past [`Limits::max_amplitude_branches`]. The bound counts
//! rays and not time: a circuit that mixes no more qubits than the limit is admitted at
//! any depth, and the statevector answers it sooner.

mod lower;
mod plan;
mod rays;
mod schedule;
#[cfg(test)]
mod tests;

#[cfg(feature = "parallel")]
use std::sync::{Mutex, MutexGuard, PoisonError};

use num_complex::Complex64;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::circuit::Circuit;
use crate::error::{PrismError, Result};
use crate::limits::{Limits, ResolvedLimits};
use plan::Program;
use rays::Rays;

/// Lanes, as a power of two, past which bitstrings are walked one at a time so the walks
/// do not multiply the peak memory by the thread count.
#[cfg(feature = "parallel")]
const MAX_PAR_LOG2_LANES: usize = 18;

#[cfg(feature = "parallel")]
fn lock(scratch: &Mutex<Vec<Rays>>) -> MutexGuard<'_, Vec<Rays>> {
    scratch.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Exact amplitude evaluator for one circuit, compiled once and queried by bitstring.
///
/// # Examples
///
/// ```
/// use prism_q::CircuitBuilder;
/// use prism_q::engines::amplitude::AmplitudeEvaluator;
///
/// let mut builder = CircuitBuilder::new(80);
/// for q in 0..40 {
///     builder.h(q);
///     builder.cx(q, q + 40);
/// }
/// let evaluator = AmplitudeEvaluator::new(&builder.build())?;
/// let amplitude = evaluator.amplitude(&[true; 80])?;
/// assert!((amplitude.re - 2f64.powi(-20)).abs() < 1e-18);
/// # Ok::<(), prism_q::PrismError>(())
/// ```
#[derive(Debug, Clone)]
pub struct AmplitudeEvaluator {
    program: Program,
}

impl AmplitudeEvaluator {
    /// Compile `circuit` under the process default [`Limits`].
    ///
    /// # Errors
    ///
    /// `ResourceLimit` when the bound on the rays one bitstring spawns passes
    /// [`Limits::max_amplitude_branches`], raised before any ray is allocated, and
    /// `IncompatibleBackend` for measurement, reset, classical control or a save point.
    pub fn new(circuit: &Circuit) -> Result<Self> {
        Self::compile(circuit, &ResolvedLimits::process_default())
    }

    /// [`Self::new`] under `limits` for this evaluator only.
    pub fn with_limits(circuit: &Circuit, limits: &Limits) -> Result<Self> {
        Self::compile(circuit, &ResolvedLimits::resolve(Some(limits)))
    }

    fn compile(circuit: &Circuit, limits: &ResolvedLimits) -> Result<Self> {
        let program = plan::compile(circuit, limits.amplitude_branches)?;
        Ok(Self { program })
    }

    pub fn num_qubits(&self) -> usize {
        self.program.num_qubits
    }

    /// Smallest [`Limits::max_amplitude_branches`] that admits this circuit.
    pub fn log2_ray_bound(&self) -> usize {
        self.program.log2_rays
    }

    /// `<bits|U|0^n>`, with `bits[q]` the value of qubit `q`.
    pub fn amplitude(&self, bits: &[bool]) -> Result<Complex64> {
        self.check_width(bits)?;
        Ok(Rays::default().trace(&self.program, bits))
    }

    /// [`Self::amplitude`] for each bitstring, in order, walked in parallel.
    pub fn amplitudes<B: AsRef<[bool]> + Sync>(&self, states: &[B]) -> Result<Vec<Complex64>> {
        for bits in states {
            self.check_width(bits.as_ref())?;
        }
        #[cfg(feature = "parallel")]
        if self.program.log2_lanes <= MAX_PAR_LOG2_LANES {
            // Rayon splits the batch into many more jobs than threads, so scratch owned by
            // a job would be allocated again for almost every bitstring.
            let scratch = Mutex::new(Vec::new());
            let walk = |bits: &B| {
                let mut rays: Rays = lock(&scratch).pop().unwrap_or_default();
                let amplitude = rays.trace(&self.program, bits.as_ref());
                lock(&scratch).push(rays);
                amplitude
            };
            return Ok(states.par_iter().map(walk).collect());
        }
        let mut rays = Rays::default();
        let walk = |bits: &B| rays.trace(&self.program, bits.as_ref());
        Ok(states.iter().map(walk).collect())
    }

    fn check_width(&self, bits: &[bool]) -> Result<()> {
        if bits.len() == self.program.num_qubits {
            return Ok(());
        }
        Err(PrismError::InvalidParameter {
            message: format!(
                "a bitstring of {} bits does not match the {} qubits of the circuit",
                bits.len(),
                self.program.num_qubits
            ),
        })
    }
}
