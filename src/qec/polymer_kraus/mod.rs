//! Polymer-Kraus coherent QEC simulator for stabilizer codes (`k <= 4`) and exact
//! small-code coherent qutrit leakage (`n <= 9`).
//!
//! Combines exact local `Z_4`-factorized single-round Kraus amplitudes under 3-axis
//! single-qubit rotations and ordered two-qubit crosstalk, min-fill defect-core
//! elimination, bulk Ursell expansion filtered by homotopy degree with SVD Dlog-Pade
//! resurgence and certified Ursell fallback, exact Rank-1 Symplectic Defect qutrit
//! leakage, and local-diff Born MCMC with delayed-acceptance active `BpOsd` feedforward.

mod code;
mod core_elim;
mod diagnostics;
mod dlog_pade;
mod leakage;
mod leakage_basis;
mod leakage_union;
mod logical_kraus;
mod mcmc;
mod mcmc_helpers;
mod noise;
mod pauli;
mod qutrit_oracle;
mod topology;
mod ursell;
mod ursell_series;

#[cfg(test)]
mod tests;

pub use code::{CodeBpOsdDecoder, StabilizerCode};
pub use core_elim::ScaledComplex;
pub use diagnostics::{BornMcmcReport, DlogHpkDiagnostics};
pub use leakage::{
    LeakageTransitionMatrix, eval_dense_logical_kraus, eval_leakage_round_transition,
    eval_multi_round_leakage_kraus,
};
pub use leakage_basis::{LeakageSectorBasis, QutritRoundNoise, QutritUnitary};
pub use logical_kraus::{RoundEvalStats, SparseLogicalKraus, eval_round_sparse_kraus};
pub use mcmc::{
    BornMcmcConfig, FeedforwardMode, MAX_CERTIFIED_LEAKAGE_QUBITS, MAX_CERTIFIED_LOGICAL_QUBITS,
    run_born_mcmc,
};
pub use noise::{CoherentRoundNoise, CrosstalkBond, UrsellConfig};
pub use pauli::{LogicalPauli, PAULI_I, PAULI_X, PAULI_Y, PAULI_Z, PauliOp};
pub use qutrit_oracle::{QutritStatevectorOracle, build_code_logical_state, build_code_zero_state};
pub use topology::PolymerTopology;
pub use ursell::{CosetEvalOutput, UrsellScratch, eval_coset_amplitude};
