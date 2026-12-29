//! Standalone simulation engines and solvers decoupled from request routing.
//!
//! Each module implements a self-contained representation or solver on top of
//! `gates`, `circuit`, `gpu`, and `backend`. Specialized research engines live
//! under this namespace rather than at the crate root.

pub(crate) mod adjoint_cotile;
pub(crate) mod adjoint_gradient;
#[cfg(feature = "gpu")]
pub(crate) mod adjoint_gradient_gpu;
pub mod amplitude;
pub(crate) mod calibration;
pub mod causal_comb;
pub mod chronos;
pub(crate) mod clifford_register;
pub(crate) mod compiled;
pub mod cubic_phase;
pub mod cyclotomic;
pub(crate) mod fastnorm;
pub mod fermionic_gaussian;
pub mod homological;
pub(crate) mod hyper_tableau;
#[cfg(any(kani, test))]
mod hyper_tableau_proofs;
pub(crate) mod noise;
pub mod orbit;
pub(crate) mod pauli_folding;
pub(crate) mod prepared_adjoint;
pub(crate) mod shadow;
pub(crate) mod shots;
pub mod spectral_dm;
pub(crate) mod stabilizer_rank;
pub(crate) mod subspace;
pub mod supersite;
pub mod surrogate;
pub(crate) mod trajectory;
pub mod unified_pauli;
pub use unified_pauli::primal_dual;
