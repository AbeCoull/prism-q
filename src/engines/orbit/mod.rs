//! Automatic orbit-space quotienting for symmetric quantum circuits.
//!
//! Discovers exact qubit permutation symmetries via 1-WL color refinement, then executes
//! either in a normalized Dicke tensor space (for wreath-product twin blocks) or in an
//! orbit quotient space (for cyclic/dihedral rings and 2D periodic tori).

mod dicke;
mod quotient;
mod symmetry;

use std::collections::HashMap;

use dicke::DickeEngine;
use quotient::{GroupAction, QuotientEngine};
use symmetry::{DetectedSymmetry, LayerOp, burnside_orbit_count, detect_symmetry, extract_layers};

use crate::circuit::Circuit;
use crate::error::{PrismError, Result};

const DEFAULT_MAX_DIMENSION: usize = 1 << 22;
const DEFAULT_MAX_CSR_BYTES: usize = 128 * 1024 * 1024;
const DEFAULT_ANGLE_TOL: f64 = 1e-11;

/// Configuration for [`OrbitState::simulate`] and [`simulate_orbit`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrbitOptions {
    /// Maximum reduced state dimension allowed before declining with a resource limit error.
    pub max_dimension: usize,
    /// Byte ceiling for caching the sparse orbit adjacency table in cyclic and torus mode.
    pub max_csr_bytes: usize,
    /// Angle quantization tolerance in radians used during symmetry discovery.
    pub angle_tolerance: f64,
}

impl Default for OrbitOptions {
    fn default() -> Self {
        Self {
            max_dimension: DEFAULT_MAX_DIMENSION,
            max_csr_bytes: DEFAULT_MAX_CSR_BYTES,
            angle_tolerance: DEFAULT_ANGLE_TOL,
        }
    }
}

impl OrbitOptions {
    pub fn with_max_dimension(mut self, max_dimension: usize) -> Self {
        self.max_dimension = max_dimension;
        self
    }

    pub fn with_max_csr_bytes(mut self, max_csr_bytes: usize) -> Self {
        self.max_csr_bytes = max_csr_bytes;
        self
    }

    pub fn with_angle_tolerance(mut self, angle_tolerance: f64) -> Self {
        self.angle_tolerance = angle_tolerance;
        self
    }
}

/// Exact symmetry family discovered on a circuit.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum OrbitSymmetryKind {
    /// Wreath-product twin blocks with identical intra-block and inter-block couplings.
    TwinBlocks { block_sizes: Vec<usize> },
    /// Periodic 1D ring with dihedral symmetry and optional global bit-flip `Z_2`.
    Ring { num_qubits: usize, z2_flip: bool },
    /// Periodic 2D torus with translation/reflection symmetry and optional global bit-flip `Z_2`.
    Torus { lx: usize, ly: usize, z2_flip: bool },
}

/// Diagnostic summary for a symmetry-reduced simulation.
#[derive(Debug, Clone, PartialEq)]
pub struct OrbitReport {
    pub symmetry: OrbitSymmetryKind,
    pub reduced_dim: usize,
    /// Ratio `2^num_qubits / reduced_dim`.
    pub compression_ratio: f64,
    /// True when the orbit engine cached the sparse mixer adjacency table.
    pub cached_csr: bool,
}

#[derive(Clone, Debug)]
enum OrbitEngine {
    Dicke(DickeEngine),
    Quotient(QuotientEngine),
}

#[cfg(test)]
thread_local! {
    pub(crate) static ORBIT_SYMMETRY_DETECTIONS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

/// Lightweight symmetry probe for planning without building the reduced state.
#[derive(Debug, Clone)]
pub(crate) struct OrbitProbe {
    pub(crate) symmetry: OrbitSymmetryKind,
    pub(crate) reduced_dim: usize,
    num_qubits: usize,
    layers: Vec<LayerOp>,
    sym: DetectedSymmetry,
}

/// Probe `circuit` for exact symmetry and exact reduced dimension via Burnside's lemma,
/// without enumerating `2^n` basis states or allocating the reduced statevector.
pub(crate) fn probe_orbit_plan(circuit: &Circuit, options: &OrbitOptions) -> Option<OrbitProbe> {
    if !options.angle_tolerance.is_finite()
        || options.angle_tolerance <= 0.0
        || options.max_dimension == 0
    {
        return None;
    }
    let n = circuit.num_qubits;
    let layers = extract_layers(circuit, options.angle_tolerance).ok()?;
    #[cfg(test)]
    ORBIT_SYMMETRY_DETECTIONS.with(|c| c.set(c.get() + 1));
    let sym = detect_symmetry(n, &layers, options.angle_tolerance)?;
    let reduced_dim = burnside_orbit_count(&sym, n)?;
    if reduced_dim == 0 || reduced_dim > options.max_dimension {
        return None;
    }
    let symmetry = match &sym {
        DetectedSymmetry::TwinBlocks(decomp) => OrbitSymmetryKind::TwinBlocks {
            block_sizes: decomp.blocks.iter().map(Vec::len).collect(),
        },
        DetectedSymmetry::Ring { z2_flip, .. } => OrbitSymmetryKind::Ring {
            num_qubits: n,
            z2_flip: *z2_flip,
        },
        DetectedSymmetry::Torus {
            lx, ly, z2_flip, ..
        } => OrbitSymmetryKind::Torus {
            lx: *lx,
            ly: *ly,
            z2_flip: *z2_flip,
        },
    };
    Some(OrbitProbe {
        symmetry,
        reduced_dim,
        num_qubits: n,
        layers,
        sym,
    })
}

/// Exact quantum state stored in a symmetry-reduced Dicke or orbit quotient basis.
#[derive(Clone, Debug)]
pub struct OrbitState {
    num_qubits: usize,
    report: OrbitReport,
    engine: OrbitEngine,
}

impl OrbitState {
    /// Discover exact circuit symmetries and evolve `|0...0>` in the reduced space.
    ///
    /// # Errors
    /// Returns [`PrismError::InvalidParameter`] for invalid options,
    /// [`PrismError::IncompatibleBackend`] when no non-trivial supported symmetry exists
    /// or the circuit contains unsupported operations, and [`PrismError::ResourceLimit`]
    /// when the reduced state dimension exceeds `options.max_dimension`.
    pub fn simulate(circuit: &Circuit, options: &OrbitOptions) -> Result<Self> {
        if !options.angle_tolerance.is_finite() || options.angle_tolerance <= 0.0 {
            return Err(PrismError::InvalidParameter {
                message: "angle_tolerance must be finite and positive".into(),
            });
        }
        if options.max_dimension == 0 {
            return Err(PrismError::InvalidParameter {
                message: "max_dimension must be positive".into(),
            });
        }
        let n = circuit.num_qubits;
        let layers = extract_layers(circuit, options.angle_tolerance)?;
        #[cfg(test)]
        ORBIT_SYMMETRY_DETECTIONS.with(|c| c.set(c.get() + 1));
        let Some(sym) = detect_symmetry(n, &layers, options.angle_tolerance) else {
            return Err(PrismError::IncompatibleBackend {
                backend: "OrbitQuotient".into(),
                reason: "no non-trivial supported symmetry discovered".into(),
            });
        };

        Self::simulate_detected(n, &layers, sym, options)
    }

    /// Evolve `|0...0>` using the layers and symmetry already discovered by
    /// [`probe_orbit_plan`], avoiding a second 1-WL symmetry pass.
    pub(crate) fn simulate_from_probe(probe: OrbitProbe, options: &OrbitOptions) -> Result<Self> {
        if !options.angle_tolerance.is_finite() || options.angle_tolerance <= 0.0 {
            return Err(PrismError::InvalidParameter {
                message: "angle_tolerance must be finite and positive".into(),
            });
        }
        if options.max_dimension == 0 {
            return Err(PrismError::InvalidParameter {
                message: "max_dimension must be positive".into(),
            });
        }
        Self::simulate_detected(probe.num_qubits, &probe.layers, probe.sym, options)
    }

    fn simulate_detected(
        n: usize,
        layers: &[LayerOp],
        sym: DetectedSymmetry,
        options: &OrbitOptions,
    ) -> Result<Self> {
        let full_dim = 2.0f64.powi(n.min(1020) as i32);
        match sym {
            DetectedSymmetry::TwinBlocks(decomp) => {
                let block_sizes: Vec<usize> = decomp.blocks.iter().map(Vec::len).collect();
                let eng = DickeEngine::run(n, decomp, layers, options.max_dimension)?;
                let reduced_dim = eng.dim();
                let report = OrbitReport {
                    symmetry: OrbitSymmetryKind::TwinBlocks { block_sizes },
                    reduced_dim,
                    compression_ratio: full_dim / reduced_dim as f64,
                    cached_csr: false,
                };
                Ok(Self {
                    num_qubits: n,
                    report,
                    engine: OrbitEngine::Dicke(eng),
                })
            }
            DetectedSymmetry::Ring {
                order,
                pos_of,
                z2_flip,
            } => {
                let action = GroupAction::Ring { n, z2_flip };
                let eng = QuotientEngine::run(
                    action,
                    order,
                    pos_of,
                    layers,
                    options.max_dimension,
                    options.max_csr_bytes,
                )?;
                let reduced_dim = eng.dim();
                let report = OrbitReport {
                    symmetry: OrbitSymmetryKind::Ring {
                        num_qubits: n,
                        z2_flip,
                    },
                    reduced_dim,
                    compression_ratio: full_dim / reduced_dim as f64,
                    cached_csr: eng.cached_csr(),
                };
                Ok(Self {
                    num_qubits: n,
                    report,
                    engine: OrbitEngine::Quotient(eng),
                })
            }
            DetectedSymmetry::Torus {
                lx,
                ly,
                order,
                pos_of,
                z2_flip,
            } => {
                let action = GroupAction::Torus { lx, ly, z2_flip };
                let eng = QuotientEngine::run(
                    action,
                    order,
                    pos_of,
                    layers,
                    options.max_dimension,
                    options.max_csr_bytes,
                )?;
                let reduced_dim = eng.dim();
                let report = OrbitReport {
                    symmetry: OrbitSymmetryKind::Torus { lx, ly, z2_flip },
                    reduced_dim,
                    compression_ratio: full_dim / reduced_dim as f64,
                    cached_csr: eng.cached_csr(),
                };
                Ok(Self {
                    num_qubits: n,
                    report,
                    engine: OrbitEngine::Quotient(eng),
                })
            }
        }
    }

    pub fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    pub fn report(&self) -> &OrbitReport {
        &self.report
    }

    pub fn norm_sqr(&self) -> f64 {
        match &self.engine {
            OrbitEngine::Dicke(e) => e.norm_sqr(),
            OrbitEngine::Quotient(e) => e.norm_sqr(),
        }
    }

    /// Exact expectation value `<Z_qubit>`.
    ///
    /// # Errors
    /// Returns [`PrismError::InvalidParameter`] when `qubit >= self.num_qubits()`.
    pub fn expect_z(&self, qubit: usize) -> Result<f64> {
        if qubit >= self.num_qubits {
            return Err(PrismError::InvalidParameter {
                message: format!("qubit {qubit} out of range for {} qubits", self.num_qubits),
            });
        }
        Ok(match &self.engine {
            OrbitEngine::Dicke(e) => e.expect_z(qubit),
            OrbitEngine::Quotient(e) => e.expect_z(qubit),
        })
    }

    /// Exact two-qubit correlator `<Z_q0 Z_q1>`.
    ///
    /// # Errors
    /// Returns [`PrismError::InvalidParameter`] when either qubit index is out of range.
    pub fn expect_zz(&self, q0: usize, q1: usize) -> Result<f64> {
        if q0 >= self.num_qubits || q1 >= self.num_qubits {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "qubits ({q0}, {q1}) out of range for {} qubits",
                    self.num_qubits
                ),
            });
        }
        Ok(match &self.engine {
            OrbitEngine::Dicke(e) => e.expect_zz(q0, q1),
            OrbitEngine::Quotient(e) => e.expect_zz(q0, q1),
        })
    }

    /// Draw computational basis bitstrings in packed [`BasisSamples`](crate::backend::BasisSamples) form.
    pub(crate) fn sample_basis_states(
        &self,
        shots: usize,
        seed: u64,
    ) -> crate::backend::BasisSamples {
        match &self.engine {
            OrbitEngine::Dicke(e) => e.sample_basis_states(shots, seed),
            OrbitEngine::Quotient(e) => e.sample_basis_states(shots, seed),
        }
    }

    /// Draw exact Born measurement counts using packed little-endian `Vec<u64>` keys
    /// matching [`crate::ShotsResult::counts`].
    pub fn sample_counts(&self, shots: usize, seed: u64) -> HashMap<Vec<u64>, u64> {
        match &self.engine {
            OrbitEngine::Dicke(e) => e.sample_counts(shots, seed),
            OrbitEngine::Quotient(e) => e.sample_counts(shots, seed),
        }
    }
}

/// Convenience entry point equivalent to [`OrbitState::simulate`].
pub fn simulate_orbit(circuit: &Circuit, options: &OrbitOptions) -> Result<OrbitState> {
    OrbitState::simulate(circuit, options)
}

#[cfg(test)]
mod tests;
