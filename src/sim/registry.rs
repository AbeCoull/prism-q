//! Declarative backend and engine metadata registry.
//!
//! Single source of truth for `Auto` eligibility policy, explicit-only rationale,
//! `Simulate::plan` alternative enumeration, and documentation sync.

use crate::engines::unified_pauli::SpdTruncation;
use crate::limits::ResolvedLimits;
use crate::metadata::ResolvedBackend;

use super::BackendKind;

/// Policy and capability metadata for one built-in [`ResolvedBackend`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct BackendMeta {
    pub(crate) backend: ResolvedBackend,
    /// Row label in `docs/guides/capabilities.md` (empty for composite labels like `Decomposed`).
    #[cfg(test)]
    pub(crate) doc_name: &'static str,
    /// Whether `BackendKind::Auto` / `AutoGpu` may select this backend automatically.
    pub(crate) auto_eligible: bool,
    /// Policy rationale when `auto_eligible` is `false`.
    pub(crate) explicit_only_reason: &'static str,
    /// Whether `Simulate::plan` evaluates this backend as an explicit alternative.
    pub(crate) plan_alternative: bool,
}

macro_rules! backend_meta {
    ($backend:expr, $doc_name:expr, $auto_eligible:expr, $reason:expr, $plan_alt:expr) => {
        BackendMeta {
            backend: $backend,
            #[cfg(test)]
            doc_name: $doc_name,
            auto_eligible: $auto_eligible,
            explicit_only_reason: $reason,
            plan_alternative: $plan_alt,
        }
    };
}

/// Authoritative registry of every built-in [`ResolvedBackend`].
pub(crate) const BACKEND_REGISTRY: &[BackendMeta] = &[
    backend_meta!(
        ResolvedBackend::ProductState,
        "Product State",
        true,
        "",
        true
    ),
    backend_meta!(ResolvedBackend::Stabilizer, "Stabilizer", true, "", true),
    backend_meta!(
        ResolvedBackend::DensityMatrix,
        "Density Matrix",
        false,
        "exact 4^n mixed-state evolution is an explicit memory and semantics choice",
        true
    ),
    backend_meta!(ResolvedBackend::Statevector, "Statevector", true, "", true),
    backend_meta!(
        ResolvedBackend::RealStatevector,
        "Real Statevector",
        true,
        "",
        false
    ),
    backend_meta!(ResolvedBackend::Sparse, "Sparse", true, "", true),
    backend_meta!(ResolvedBackend::Factored, "Factored", true, "", true),
    backend_meta!(
        ResolvedBackend::FactoredStabilizer,
        "Factored Stabilizer",
        true,
        "",
        true
    ),
    backend_meta!(ResolvedBackend::Mps, "MPS", true, "", true),
    backend_meta!(
        ResolvedBackend::Mpo,
        "MPO",
        false,
        "approximate mixed-state MPO requires explicit operator bond dimension selection",
        true
    ),
    backend_meta!(
        ResolvedBackend::Camps,
        "CAMPS",
        false,
        "approximate Clifford-augmented MPS requires explicit bond dimension selection",
        true
    ),
    backend_meta!(
        ResolvedBackend::TensorNetwork,
        "Tensor Network",
        true,
        "",
        true
    ),
    backend_meta!(
        ResolvedBackend::TensorNetworkBp,
        "TN-BP",
        false,
        "approximate belief-propagation readout depends on graph girth and explicit bond cap",
        true
    ),
    backend_meta!(
        ResolvedBackend::Distributed,
        "Distributed statevector",
        false,
        "requires a caller-supplied DistributedContext communicator",
        false
    ),
    backend_meta!(
        ResolvedBackend::StochasticPauli,
        "Stochastic Pauli (SPP)",
        false,
        "Monte Carlo Pauli sampling requires explicit sample budget",
        true
    ),
    backend_meta!(
        ResolvedBackend::DeterministicPauli,
        "Deterministic Pauli (SPD)",
        true,
        "",
        true
    ),
    backend_meta!(ResolvedBackend::PauliPath, "Pauli Path", true, "", true),
    backend_meta!(
        ResolvedBackend::StabilizerRank,
        "Stabilizer Rank",
        true,
        "",
        true
    ),
    backend_meta!(
        ResolvedBackend::FermionicGaussian,
        "Fermionic Gaussian",
        true,
        "",
        true
    ),
    backend_meta!(ResolvedBackend::CubicPhase, "CubicPhase", true, "", false),
    backend_meta!(ResolvedBackend::OrbitQuotient, "Orbit", true, "", false),
    backend_meta!(
        ResolvedBackend::CompiledStabilizer,
        "Stabilizer",
        true,
        "",
        false
    ),
    backend_meta!(ResolvedBackend::Decomposed, "", true, "", false),
];

/// Look up registry metadata for a built-in [`ResolvedBackend`].
pub(crate) fn metadata_for(backend: ResolvedBackend) -> Option<&'static BackendMeta> {
    BACKEND_REGISTRY.iter().find(|m| m.backend == backend)
}

/// Explicit backend alternatives probed by [`Simulate::plan`](super::Simulate::plan).
pub(super) fn explicit_plan_alternatives(
    limits: &ResolvedLimits,
) -> Vec<(BackendKind, ResolvedBackend)> {
    let mut out = Vec::with_capacity(16);
    for meta in BACKEND_REGISTRY {
        if !meta.plan_alternative {
            continue;
        }
        let kind = match meta.backend {
            ResolvedBackend::ProductState => BackendKind::ProductState,
            ResolvedBackend::Stabilizer => BackendKind::Stabilizer,
            ResolvedBackend::DensityMatrix => BackendKind::DensityMatrix,
            ResolvedBackend::Statevector => BackendKind::Statevector,
            ResolvedBackend::Sparse => BackendKind::Sparse,
            ResolvedBackend::Factored => BackendKind::Factored,
            ResolvedBackend::FactoredStabilizer => BackendKind::FactoredStabilizer,
            ResolvedBackend::Mps => BackendKind::Mps {
                max_bond_dim: limits.auto_mps_bond_dim.value,
            },
            ResolvedBackend::Mpo => BackendKind::Mpo {
                max_bond_dim: limits.auto_mps_bond_dim.value,
            },
            ResolvedBackend::Camps => BackendKind::Camps {
                max_bond_dim: limits.auto_mps_bond_dim.value,
            },
            ResolvedBackend::TensorNetwork => BackendKind::TensorNetwork,
            ResolvedBackend::TensorNetworkBp => BackendKind::TensorNetworkBp {
                max_bond_dim: limits.auto_mps_bond_dim.value,
            },
            ResolvedBackend::StochasticPauli => BackendKind::StochasticPauli { num_samples: 1000 },
            ResolvedBackend::DeterministicPauli => BackendKind::DeterministicPauli {
                truncation: SpdTruncation::Threshold {
                    epsilon: 0.0,
                    max_terms: 0,
                },
            },
            ResolvedBackend::PauliPath => BackendKind::PauliPath {
                epsilon: 0.0,
                max_terms: 0,
            },
            ResolvedBackend::StabilizerRank => BackendKind::StabilizerRank,
            ResolvedBackend::FermionicGaussian => BackendKind::FermionicGaussian {
                max_rank: super::fermionic::DEFAULT_FERMIONIC_MAX_RANK,
            },
            _ => continue,
        };
        out.push((kind, meta.backend));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exhaustive list of every built-in `ResolvedBackend` variant. Adding a new
    /// variant to `ResolvedBackend` requires adding it here and to `BACKEND_REGISTRY`.
    const ALL_BUILTIN_RESOLVED: &[ResolvedBackend] = &[
        ResolvedBackend::ProductState,
        ResolvedBackend::Stabilizer,
        ResolvedBackend::FactoredStabilizer,
        ResolvedBackend::Sparse,
        ResolvedBackend::Mps,
        ResolvedBackend::Mpo,
        ResolvedBackend::Camps,
        ResolvedBackend::Factored,
        ResolvedBackend::TensorNetwork,
        ResolvedBackend::TensorNetworkBp,
        ResolvedBackend::Statevector,
        ResolvedBackend::RealStatevector,
        ResolvedBackend::CubicPhase,
        ResolvedBackend::OrbitQuotient,
        ResolvedBackend::DensityMatrix,
        ResolvedBackend::Distributed,
        ResolvedBackend::StabilizerRank,
        ResolvedBackend::FermionicGaussian,
        ResolvedBackend::StochasticPauli,
        ResolvedBackend::DeterministicPauli,
        ResolvedBackend::PauliPath,
        ResolvedBackend::CompiledStabilizer,
        ResolvedBackend::Decomposed,
    ];

    #[test]
    fn registry_covers_every_builtin_resolved_backend_without_duplicates() {
        for &backend in ALL_BUILTIN_RESOLVED {
            // Compile-time guard: fails if a new variant is added without updating this match.
            match backend {
                ResolvedBackend::ProductState
                | ResolvedBackend::Stabilizer
                | ResolvedBackend::FactoredStabilizer
                | ResolvedBackend::Sparse
                | ResolvedBackend::Mps
                | ResolvedBackend::Mpo
                | ResolvedBackend::Camps
                | ResolvedBackend::Factored
                | ResolvedBackend::TensorNetwork
                | ResolvedBackend::TensorNetworkBp
                | ResolvedBackend::Statevector
                | ResolvedBackend::RealStatevector
                | ResolvedBackend::CubicPhase
                | ResolvedBackend::OrbitQuotient
                | ResolvedBackend::DensityMatrix
                | ResolvedBackend::Distributed
                | ResolvedBackend::StabilizerRank
                | ResolvedBackend::FermionicGaussian
                | ResolvedBackend::StochasticPauli
                | ResolvedBackend::DeterministicPauli
                | ResolvedBackend::PauliPath
                | ResolvedBackend::CompiledStabilizer
                | ResolvedBackend::Decomposed
                | ResolvedBackend::Other(_) => {}
            }
            let count = BACKEND_REGISTRY
                .iter()
                .filter(|m| m.backend == backend)
                .count();
            assert_eq!(count, 1, "registry must contain {backend:?} exactly once");
        }
        assert_eq!(BACKEND_REGISTRY.len(), ALL_BUILTIN_RESOLVED.len());
    }

    #[test]
    fn explicit_only_backends_declare_policy_rationale() {
        for &explicit_only in &[
            ResolvedBackend::Mpo,
            ResolvedBackend::Camps,
            ResolvedBackend::TensorNetworkBp,
            ResolvedBackend::DensityMatrix,
            ResolvedBackend::Distributed,
            ResolvedBackend::StochasticPauli,
        ] {
            let meta = metadata_for(explicit_only).expect("registered");
            assert!(
                !meta.auto_eligible,
                "{explicit_only:?} must stay explicit-only in registry"
            );
            assert!(
                !meta.explicit_only_reason.is_empty(),
                "{explicit_only:?} must record an explicit-only rationale"
            );
        }
    }

    #[test]
    fn capabilities_doc_mentions_every_registered_backend() {
        let caps = include_str!("../../docs/guides/capabilities.md");
        for meta in BACKEND_REGISTRY {
            if meta.doc_name.is_empty() {
                continue;
            }
            assert!(
                caps.contains(meta.doc_name),
                "docs/guides/capabilities.md is missing {:?} ({:?})",
                meta.doc_name,
                meta.backend
            );
        }
    }
}
