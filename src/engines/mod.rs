//! Standalone simulation engines and solvers decoupled from request routing.
//!
//! Each module here implements a self-contained representation or solver on top
//! of `gates`, `circuit`, `gpu`, and `backend`. Public paths remain re-exported
//! through `crate::sim` and the crate root.

pub(crate) mod adjoint_cotile;
pub(crate) mod adjoint_gradient;
#[cfg(feature = "gpu")]
pub(crate) mod adjoint_gradient_gpu;
pub mod calibration;
pub(crate) mod clifford_register;
pub mod compiled;
pub mod cubic_phase;
pub mod cyclotomic;
pub(crate) mod fastnorm;
pub mod homological;
pub(crate) mod hyper_tableau;
pub mod noise;
pub mod orbit;
pub(crate) mod pauli_folding;
pub(crate) mod prepared_adjoint;
pub mod shadow;
pub(crate) mod shots;
pub mod spectral_dm;
pub mod stabilizer_rank;
pub(crate) mod subspace;
pub mod supersite;
pub mod surrogate;
pub(crate) mod trajectory;
pub mod unified_pauli;
