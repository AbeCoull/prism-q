//! Pauli propagation that merges strings the rest of the circuit cannot tell apart.
//!
//! `<0^n| U^dag O U |0^n>` is propagated backward through a unitary circuit of Clifford
//! gates and Pauli rotations. Before each step the state lies in the span of the basis
//! states that the X masks of the remaining rotations reach from `|0^n>`. A Pauli string
//! that leaves that span contributes nothing, and strings with one X mask whose Z masks
//! agree on the span act as one, so each is dropped or merged exactly. No coefficient is
//! ever truncated: a run that outgrows its limits returns an error.
//!
//! [`run_pauli_quotient`] evaluates at the circuit's own angles.
//! [`CompiledPauliQuotient`] keeps the propagation as a graph over symbolic sines and
//! cosines and replays it, with gradients, at any parameter values. Both first look for
//! an order of the commuting rotations that keeps fewer strings apart.

mod compiled;
mod flag;
mod frame;
pub(crate) mod gf2;
mod numeric;
mod options;
mod order;
mod plan;
#[cfg(test)]
mod tests;

pub use compiled::{CompiledPauliQuotient, PauliQuotientWorkspace};
pub(super) use flag::{FlagStep, Flagged, flips};
pub(super) use frame::Angle;
pub use numeric::{PauliQuotientResult, run_pauli_quotient};
pub use options::{PauliQuotientOptions, PauliQuotientReport, QuotientOrdering};
