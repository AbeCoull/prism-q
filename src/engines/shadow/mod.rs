//! Classical shadows (shadow tomography) storage, acquisition, and estimators.

pub(crate) mod acquire;
pub(crate) mod acquire_clifford;
pub(crate) mod derandomize;
mod estimators;
mod nonlinear;
pub(crate) mod robust;
pub(crate) mod storage;

use crate::metadata::RunMetadata;
use crate::observable::PauliObservable;

pub use robust::RobustShadowCalibration;
pub(crate) use storage::{
    CompactTableau, GlobalCliffordData, LocalPauliData, PauliSchedule, ShadowData,
};

/// Measurement unitary ensemble for classical shadow acquisition.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum ShadowEnsemble {
    /// Uniform random single-qubit Pauli basis (`X`, `Y`, `Z`) per qubit.
    LocalPauli,
    /// Exact Haar-uniform `n`-qubit Clifford unitary per snapshot (Bravyi-Maslov).
    GlobalClifford,
    /// Huang-Kueng-Preskill greedy derandomized local Pauli schedule tailored to
    /// `observable` with confidence parameter `eta in (0, 1)`.
    DerandomizedPauli {
        observable: PauliObservable,
        eta: f64,
    },
}

impl ShadowEnsemble {
    /// Construct a `DerandomizedPauli` ensemble with the default confidence parameter (`0.9`).
    pub fn derandomized_pauli(observable: PauliObservable) -> Self {
        Self::DerandomizedPauli {
            observable,
            eta: derandomize::DEFAULT_DERANDOMIZE_ETA,
        }
    }
}

/// Statistical summary returned by a classical shadow estimator.
#[derive(Debug, Clone, PartialEq)]
pub struct ShadowEstimate {
    /// Sample mean over all snapshots (or all matching snapshots for derandomized schedules).
    pub mean: f64,
    /// Median of the `num_batches` independent batch means.
    pub median_of_means: f64,
    /// Standard error of `mean`.
    pub std_error: f64,
    /// Empirical standard deviation across the `num_batches` batch means.
    pub batch_spread: f64,
    /// Theoretical shadow-norm uncertainty bound `sqrt(shadow_norm_sq / M)`.
    pub shadow_norm_bound: f64,
    /// Number of batches used for median-of-means aggregation.
    pub num_batches: usize,
}

/// Compact bit-packed collection of classical shadow snapshots.
#[derive(Debug, Clone)]
pub struct ClassicalShadow {
    pub(crate) num_qubits: usize,
    pub(crate) num_snapshots: usize,
    pub(crate) seed: u64,
    pub(crate) data: ShadowData,
    pub metadata: RunMetadata,
}

impl ClassicalShadow {
    pub fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    pub fn num_snapshots(&self) -> usize {
        self.num_snapshots
    }

    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Ensemble that produced this shadow.
    pub fn ensemble_name(&self) -> &'static str {
        match &self.data {
            ShadowData::LocalPauli(d) => match d.schedule {
                PauliSchedule::Uniform => "local_pauli",
                PauliSchedule::Derandomized => "derandomized_pauli",
            },
            ShadowData::GlobalClifford(_) => "global_clifford",
        }
    }

    /// Precompute and cache inverted stabilizer tableaux `U_i^dagger |b_i>` for
    /// global Clifford shadows so repeated post-processing calls avoid
    /// rebuilding them. No-op for local Pauli shadows.
    pub fn prepare_tableaux(&self) {
        if let ShadowData::GlobalClifford(gc) = &self.data {
            let _ = gc.cached_tableaux(self.num_qubits, self.num_snapshots);
        }
    }
}
