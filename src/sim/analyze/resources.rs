//! Checked byte sizing and resource estimation for each backend.

use std::fmt;

use crate::limits::{LimitSource, ResolvedLimits, SPARSE_ENTRY_BYTES, stabilizer_tableau_words};
use crate::metadata::{Placement, ResolvedBackend};
use crate::sim::{BackendKind, MemoryEstimate, MemoryEstimateKind, Plan, Query};

use super::structure::{CircuitStructure, IndependentPartition};

/// Memory footprint in bytes that stays symbolic instead of overflowing `u128`.
///
/// Exact counts that exceed `u128` (for example, a 1,000-qubit dense statevector at
/// `2^1004` bytes) stay symbolic as `PowerOfTwo` instead of saturating.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ByteSize {
    /// Exact byte count fitting in `u128`.
    Exact(u128),
    /// Symbolic byte count `multiplier * 2^exponent` for sizes that do not fit in `u128`.
    PowerOfTwo { multiplier: u64, exponent: u64 },
    /// Footprint cannot be bounded statically.
    Unknown,
}

impl ByteSize {
    /// Build `multiplier * 2^exponent` bytes, materializing `Exact` when it fits in `u128`
    /// and staying symbolic otherwise.
    pub fn scaled_pow2(multiplier: u64, exponent: u64) -> Self {
        if multiplier == 0 {
            return Self::Exact(0);
        }
        let tz = u64::from(multiplier.trailing_zeros());
        let reduced = multiplier >> tz;
        let Some(total_exp) = exponent.checked_add(tz) else {
            return Self::Unknown;
        };
        if let Ok(shift) = u32::try_from(total_exp)
            && let Some(val) = u128::from(reduced).checked_shl(shift)
        {
            return Self::Exact(val);
        }
        Self::PowerOfTwo {
            multiplier: reduced,
            exponent: total_exp,
        }
    }

    /// Build `2^exponent` bytes, staying symbolic above `u128`.
    pub fn pow2(exponent: u64) -> Self {
        Self::scaled_pow2(1, exponent)
    }

    /// Exact byte count when representable in `u128`.
    pub fn exact_bytes(self) -> Option<u128> {
        match self {
            Self::Exact(b) => Some(b),
            Self::PowerOfTwo { .. } | Self::Unknown => None,
        }
    }

    /// Base-2 logarithm of the byte count, or `None` when zero or `Unknown`.
    pub fn log2_bytes(self) -> Option<f64> {
        match self {
            Self::Exact(0) | Self::Unknown => None,
            Self::Exact(b) => Some((b as f64).log2()),
            Self::PowerOfTwo {
                multiplier,
                exponent,
            } => Some((multiplier as f64).log2() + exponent as f64),
        }
    }

    /// Add two byte sizes without silent saturation.
    pub fn checked_add(self, other: Self) -> Self {
        match (self, other) {
            (Self::Unknown, _) | (_, Self::Unknown) => Self::Unknown,
            (Self::Exact(a), Self::Exact(b)) => match a.checked_add(b) {
                Some(sum) => Self::Exact(sum),
                None => Self::Unknown,
            },
            (Self::Exact(0), x) | (x, Self::Exact(0)) => x,
            // When one term is astronomical (exceeds u128) and the other fits in u128,
            // only combine when both are symbolic powers of two at the same exponent.
            (
                Self::PowerOfTwo {
                    multiplier: m1,
                    exponent: e1,
                },
                Self::PowerOfTwo {
                    multiplier: m2,
                    exponent: e2,
                },
            ) => {
                let (m_hi, e_hi, m_lo, e_lo) = if e1 >= e2 {
                    (m1, e1, m2, e2)
                } else {
                    (m2, e2, m1, e1)
                };
                let diff = e_hi - e_lo;
                if let Ok(shift) = u32::try_from(diff) {
                    match m_hi.checked_shl(shift).and_then(|v| v.checked_add(m_lo)) {
                        Some(m) => Self::scaled_pow2(m, e_lo),
                        None => Self::Unknown,
                    }
                } else {
                    Self::Unknown
                }
            }
            // Exact small buffer plus symbolic >u128 state cannot be expressed exactly
            // as a single `m * 2^e`; return Unknown rather than silently truncating.
            (Self::Exact(_), Self::PowerOfTwo { .. })
            | (Self::PowerOfTwo { .. }, Self::Exact(_)) => Self::Unknown,
        }
    }

    /// Compare two known sizes; returns `None` if either is `Unknown`.
    pub fn exceeds_bytes(self, budget: u64) -> Option<bool> {
        match self {
            Self::Exact(b) => Some(b > u128::from(budget)),
            Self::PowerOfTwo { .. } => Some(true),
            Self::Unknown => None,
        }
    }
}

/// Format a byte count in human-readable binary units (`B`, `KiB`, `MiB`, `GiB`, `TiB`, `PiB`).
pub(super) fn format_exact_bytes(bytes: u128) -> String {
    const UNITS: [&str; 6] = ["B", "KiB", "MiB", "GiB", "TiB", "PiB"];
    if bytes < 1024 {
        return format!("{bytes} B");
    }
    let mut value = bytes as f64;
    let mut unit = 0usize;
    while value >= 1024.0 && unit + 1 < UNITS.len() {
        value /= 1024.0;
        unit += 1;
    }
    if value >= 100.0 {
        format!("{value:.1} {}", UNITS[unit])
    } else {
        format!("{value:.2} {}", UNITS[unit])
    }
}

impl fmt::Display for ByteSize {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Exact(b) => f.write_str(&format_exact_bytes(b)),
            Self::PowerOfTwo {
                multiplier: 1,
                exponent,
            } => write!(f, "2^{exponent} bytes"),
            Self::PowerOfTwo {
                multiplier,
                exponent,
            } => write!(f, "{multiplier} * 2^{exponent} bytes"),
            Self::Unknown => f.write_str("Unknown"),
        }
    }
}

/// Memory estimate combining [`ByteSize`] with [`MemoryEstimateKind`] semantics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SizedMemoryEstimate {
    pub size: ByteSize,
    pub kind: MemoryEstimateKind,
}

impl SizedMemoryEstimate {
    pub fn exact(size: ByteSize) -> Self {
        let kind = match size {
            ByteSize::Unknown => MemoryEstimateKind::Unknown,
            _ => MemoryEstimateKind::Exact,
        };
        Self { size, kind }
    }

    pub fn upper_bound(size: ByteSize) -> Self {
        let kind = match size {
            ByteSize::Unknown => MemoryEstimateKind::Unknown,
            _ => MemoryEstimateKind::UpperBound,
        };
        Self { size, kind }
    }

    pub fn unknown() -> Self {
        Self {
            size: ByteSize::Unknown,
            kind: MemoryEstimateKind::Unknown,
        }
    }

    pub fn from_planner(est: MemoryEstimate) -> Self {
        match est.bytes {
            Some(bytes) => Self {
                size: ByteSize::Exact(bytes),
                kind: est.kind,
            },
            None => Self::unknown(),
        }
    }
}

impl fmt::Display for SizedMemoryEstimate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.kind {
            MemoryEstimateKind::Exact => write!(f, "{} (exact)", self.size),
            MemoryEstimateKind::UpperBound => write!(f, "<= {} (upper bound)", self.size),
            MemoryEstimateKind::Unknown => f.write_str("Unknown"),
        }
    }
}

/// Resource breakdown for one execution backend and placement.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct BackendResourceEstimate {
    pub backend: ResolvedBackend,
    pub placement: Placement,
    pub state_storage: SizedMemoryEstimate,
    pub workspace: SizedMemoryEstimate,
    pub output_allocation: SizedMemoryEstimate,
    pub sampling_buffers: SizedMemoryEstimate,
    pub host_memory: SizedMemoryEstimate,
    pub device_memory: SizedMemoryEstimate,
    pub per_rank_memory: SizedMemoryEstimate,
    pub communication_buffers: SizedMemoryEstimate,
    pub total_estimated: SizedMemoryEstimate,
    pub runtime_dependent: bool,
    pub notes: Vec<String>,
}

/// Reference storage sizes for standard state representations on this circuit width.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ReferenceMemoryEstimates {
    pub complex_statevector: SizedMemoryEstimate,
    pub real_statevector: SizedMemoryEstimate,
    pub density_matrix: SizedMemoryEstimate,
    pub stabilizer_tableau: SizedMemoryEstimate,
    pub product_state: SizedMemoryEstimate,
}

/// Resolved resource cap and its precedence source.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResolvedCap {
    pub value: usize,
    pub source: LimitSource,
}

/// Summary of the effective [`Limits`](crate::Limits) caps applied to the analysis.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct LimitsSummary {
    /// Detected or configured memory budget in bytes (`None` if detection failed).
    pub memory_budget_bytes: Option<u64>,
    pub statevector_qubits: ResolvedCap,
    pub density_matrix_qubits: ResolvedCap,
    pub probability_qubits: ResolvedCap,
    pub export_qubits: ResolvedCap,
    pub sparse_qubits: ResolvedCap,
    pub mps_workspace_qubits: ResolvedCap,
    pub tn_peak_qubits: ResolvedCap,
    pub tn_slices: ResolvedCap,
    pub auto_mps_bond_dim: ResolvedCap,
}

/// Complete resource estimation report for an analyzed request.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ResourceReport {
    /// Unmodified `peak_memory` estimate produced by [`Plan`].
    pub planner_peak_memory: MemoryEstimate,
    pub selected_route: BackendResourceEstimate,
    pub reference: ReferenceMemoryEstimates,
    pub limits: LimitsSummary,
    /// Costs at the process level explicitly excluded from buffer estimates.
    pub exclusions: Vec<String>,
}

fn checked_exact_bytes(bytes: Option<u128>) -> ByteSize {
    match bytes {
        Some(b) => ByteSize::Exact(b),
        None => ByteSize::Unknown,
    }
}

pub(super) fn reference_estimates(num_qubits: usize) -> ReferenceMemoryEstimates {
    let n = num_qubits as u64;
    let complex_sv = ByteSize::scaled_pow2(16, n);
    let real_sv = ByteSize::scaled_pow2(8, n);
    let dm = match n.checked_mul(2) {
        Some(two_n) => ByteSize::scaled_pow2(16, two_n),
        None => ByteSize::Unknown,
    };
    let stab = stabilizer_tableau_bytes(num_qubits);
    let prod = checked_exact_bytes((num_qubits as u128).checked_mul(32));

    ReferenceMemoryEstimates {
        complex_statevector: SizedMemoryEstimate::exact(complex_sv),
        real_statevector: SizedMemoryEstimate::exact(real_sv),
        density_matrix: SizedMemoryEstimate::exact(dm),
        stabilizer_tableau: SizedMemoryEstimate::exact(stab),
        product_state: SizedMemoryEstimate::exact(prod),
    }
}

pub(super) fn stabilizer_tableau_bytes(num_qubits: usize) -> ByteSize {
    let words = stabilizer_tableau_words(num_qubits as u128);
    checked_exact_bytes(words.checked_mul(8))
}

fn dense_probability_output(num_qubits: usize) -> SizedMemoryEstimate {
    SizedMemoryEstimate::exact(ByteSize::scaled_pow2(8, num_qubits as u64))
}

fn query_output_and_sampling(
    backend: ResolvedBackend,
    num_qubits: usize,
    num_classical_bits: usize,
    query: Query<'_>,
    limits: &ResolvedLimits,
) -> (SizedMemoryEstimate, SizedMemoryEstimate) {
    let zero = SizedMemoryEstimate::exact(ByteSize::Exact(0));
    match query {
        Query::Run => {
            let output = match backend {
                ResolvedBackend::Statevector
                | ResolvedBackend::RealStatevector
                | ResolvedBackend::DensityMatrix
                | ResolvedBackend::TensorNetwork
                | ResolvedBackend::Distributed
                | ResolvedBackend::StabilizerRank => dense_probability_output(num_qubits),
                ResolvedBackend::ProductState
                | ResolvedBackend::Stabilizer
                | ResolvedBackend::FactoredStabilizer
                | ResolvedBackend::Sparse
                | ResolvedBackend::Mps
                | ResolvedBackend::Mpo
                | ResolvedBackend::Camps
                | ResolvedBackend::Factored
                | ResolvedBackend::Decomposed
                | ResolvedBackend::TensorNetworkBp
                | ResolvedBackend::FermionicGaussian => {
                    // These backends omit dense probabilities past max_probability_qubits.
                    if num_qubits > limits.probability_qubits.value {
                        zero
                    } else {
                        SizedMemoryEstimate::upper_bound(ByteSize::scaled_pow2(
                            8,
                            num_qubits as u64,
                        ))
                    }
                }
                _ => zero,
            };
            let classical = checked_exact_bytes((num_classical_bits as u128).checked_mul(2));
            (output, SizedMemoryEstimate::exact(classical))
        }
        Query::Shots(shots) => {
            let bits = checked_exact_bytes((shots as u128).checked_mul(num_classical_bits as u128));
            (zero, SizedMemoryEstimate::upper_bound(bits))
        }
        Query::Counts(shots) => {
            let words = num_classical_bits.div_ceil(64).max(1) as u128;
            let upper = checked_exact_bytes(
                words
                    .checked_mul(8)
                    .and_then(|v| v.checked_add(16))
                    .and_then(|row| (shots as u128).checked_mul(row)),
            );
            (zero, SizedMemoryEstimate::upper_bound(upper))
        }
        Query::Marginals => (
            SizedMemoryEstimate::exact(checked_exact_bytes((num_qubits as u128).checked_mul(16))),
            zero,
        ),
        Query::Expectation(obs) => (
            SizedMemoryEstimate::exact(checked_exact_bytes((obs.len() as u128).checked_mul(8))),
            zero,
        ),
        Query::ExpectationSampled { observables, .. } => (
            SizedMemoryEstimate::exact(checked_exact_bytes(
                (observables.len() as u128).checked_mul(16),
            )),
            zero,
        ),
        Query::Observable(_) => (SizedMemoryEstimate::exact(ByteSize::Exact(8)), zero),
        Query::StateVector => (
            SizedMemoryEstimate::exact(ByteSize::scaled_pow2(16, num_qubits as u64)),
            zero,
        ),
        Query::ReducedDensityMatrix(qubits) => {
            let k = qubits.len() as u64;
            let bytes = match k.checked_mul(2) {
                Some(two_k) => ByteSize::scaled_pow2(16, two_k),
                None => ByteSize::Unknown,
            };
            (SizedMemoryEstimate::exact(bytes), zero)
        }
        Query::Entropy(qubits) => {
            let side = qubits.len().min(num_qubits.saturating_sub(qubits.len())) as u64;
            let bytes = ByteSize::scaled_pow2(8, side);
            (SizedMemoryEstimate::upper_bound(bytes), zero)
        }
        Query::Gradient { parameters, .. } | Query::GradientShift { parameters, .. } => (
            SizedMemoryEstimate::exact(checked_exact_bytes(
                (parameters.num_slots() as u128)
                    .checked_mul(8)
                    .and_then(|v| v.checked_add(8)),
            )),
            zero,
        ),
        Query::ClassicalShadows { num_snapshots, .. } => {
            let n_words = num_qubits.div_ceil(64) as u128;
            let shadow_bytes = checked_exact_bytes(
                (num_snapshots as u128)
                    .checked_mul(n_words)
                    .and_then(|v| v.checked_mul(24)),
            );
            (zero, SizedMemoryEstimate::upper_bound(shadow_bytes))
        }
    }
}

fn combine_estimates(a: SizedMemoryEstimate, b: SizedMemoryEstimate) -> SizedMemoryEstimate {
    let size = a.size.checked_add(b.size);
    if matches!(size, ByteSize::Unknown) {
        return SizedMemoryEstimate::unknown();
    }
    let kind = match (a.kind, b.kind) {
        (MemoryEstimateKind::Exact, MemoryEstimateKind::Exact) => MemoryEstimateKind::Exact,
        (MemoryEstimateKind::Unknown, _) | (_, MemoryEstimateKind::Unknown) => {
            MemoryEstimateKind::Unknown
        }
        _ => MemoryEstimateKind::UpperBound,
    };
    SizedMemoryEstimate { size, kind }
}

fn bond_dim_for_kind(kind: &BackendKind, limits: &ResolvedLimits) -> usize {
    match kind {
        BackendKind::Mps { max_bond_dim }
        | BackendKind::Mpo { max_bond_dim }
        | BackendKind::Camps { max_bond_dim }
        | BackendKind::TensorNetworkBp { max_bond_dim } => *max_bond_dim,
        _ => limits.auto_mps_bond_dim.value,
    }
}

fn mps_tensor_upper_bound(
    num_qubits: usize,
    bond_dim: usize,
    bytes_per_entry: u128,
    phys: u128,
) -> ByteSize {
    let chi = bond_dim as u128;
    match chi
        .checked_mul(chi)
        .and_then(|c2| c2.checked_mul(phys))
        .and_then(|site| site.checked_mul(bytes_per_entry))
        .and_then(|site_b| site_b.checked_mul(num_qubits as u128))
    {
        Some(total) => ByteSize::Exact(total),
        None => ByteSize::Unknown,
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn estimate_backend_resources(
    backend: ResolvedBackend,
    placement: Placement,
    kind: &BackendKind,
    plan: &Plan,
    structure: &CircuitStructure,
    partition: &IndependentPartition,
    query: Query<'_>,
    limits: &ResolvedLimits,
) -> BackendResourceEstimate {
    let n = structure.num_qubits;
    let independent_components = &partition.components;
    let (output_allocation, sampling_buffers) =
        query_output_and_sampling(backend, n, structure.num_classical_bits, query, limits);
    let mut state_storage = SizedMemoryEstimate::unknown();
    let mut workspace = SizedMemoryEstimate::unknown();
    let mut device_memory = SizedMemoryEstimate::exact(ByteSize::Exact(0));
    #[allow(unused_mut)]
    let mut per_rank_memory = SizedMemoryEstimate::unknown();
    #[allow(unused_mut)]
    let mut communication_buffers = SizedMemoryEstimate::unknown();
    let mut runtime_dependent = false;
    let mut notes = Vec::new();

    match backend {
        ResolvedBackend::Statevector => {
            state_storage = SizedMemoryEstimate::exact(ByteSize::scaled_pow2(16, n as u64));
            if matches!(query, Query::Gradient { .. }) {
                workspace = SizedMemoryEstimate::exact(ByteSize::scaled_pow2(16, n as u64));
                notes.push(
                    "Adjoint gradients hold two statevector buffers (forward and adjoint).".into(),
                );
            } else if n < crate::circuit::fusion::MIN_QUBITS_FOR_FUSION
                && !structure.has_dynamic_ops
            {
                workspace = SizedMemoryEstimate::exact(ByteSize::Exact(0));
            }
            if placement == Placement::Device {
                #[cfg(feature = "gpu")]
                let per_amp = crate::gpu::STATEVECTOR_BYTES_PER_AMPLITUDE as u64;
                #[cfg(not(feature = "gpu"))]
                let per_amp = 17u64;
                let multiplier = if matches!(query, Query::Gradient { .. }) {
                    per_amp.saturating_mul(2)
                } else {
                    per_amp
                };
                device_memory =
                    SizedMemoryEstimate::upper_bound(ByteSize::scaled_pow2(multiplier, n as u64));
            }
        }
        ResolvedBackend::RealStatevector => {
            state_storage = SizedMemoryEstimate::exact(ByteSize::scaled_pow2(8, n as u64));
            if matches!(query, Query::Gradient { .. }) {
                workspace = SizedMemoryEstimate::exact(ByteSize::scaled_pow2(8, n as u64));
                notes.push("Real adjoint gradients hold two real f64 statevector buffers.".into());
            } else if n < crate::circuit::fusion::MIN_QUBITS_FOR_FUSION
                && !structure.has_dynamic_ops
            {
                workspace = SizedMemoryEstimate::exact(ByteSize::Exact(0));
            }
            if placement == Placement::Device {
                #[cfg(feature = "gpu")]
                let per_amp = crate::gpu::REAL_STATEVECTOR_BYTES_PER_AMPLITUDE as u64;
                #[cfg(not(feature = "gpu"))]
                let per_amp = 9u64;
                let multiplier = if matches!(query, Query::Gradient { .. }) {
                    per_amp.saturating_mul(2)
                } else {
                    per_amp
                };
                device_memory =
                    SizedMemoryEstimate::upper_bound(ByteSize::scaled_pow2(multiplier, n as u64));
            }
        }
        ResolvedBackend::DensityMatrix => {
            let dm_size = (n as u64)
                .checked_mul(2)
                .map_or(ByteSize::Unknown, |two_n| ByteSize::scaled_pow2(16, two_n));
            state_storage = SizedMemoryEstimate::exact(dm_size);
            if placement == Placement::Device {
                #[cfg(feature = "gpu")]
                let per_amp = crate::gpu::STATEVECTOR_BYTES_PER_AMPLITUDE as u64;
                #[cfg(not(feature = "gpu"))]
                let per_amp = 17u64;
                let dev = (n as u64)
                    .checked_mul(2)
                    .map_or(ByteSize::Unknown, |two_n| {
                        ByteSize::scaled_pow2(per_amp, two_n)
                    });
                device_memory = SizedMemoryEstimate::upper_bound(dev);
            }
        }
        ResolvedBackend::Stabilizer => {
            state_storage = SizedMemoryEstimate::exact(stabilizer_tableau_bytes(n));
            if placement == Placement::Device {
                device_memory = state_storage;
            }
        }
        ResolvedBackend::CompiledStabilizer => {
            state_storage = SizedMemoryEstimate::upper_bound(stabilizer_tableau_bytes(n));
            notes.push(
                "Compiled Clifford sampler builds a tableau once and samples from a parity map."
                    .into(),
            );
        }
        ResolvedBackend::FactoredStabilizer => {
            let mut sum = ByteSize::Exact(0);
            for comp in independent_components {
                sum = sum.checked_add(stabilizer_tableau_bytes(comp.len()));
            }
            state_storage = SizedMemoryEstimate::upper_bound(sum);
            notes.push(format!(
                "Holds {} independent stabilizer tableaux (largest block: {} qubits).",
                independent_components.len(),
                structure.independent_largest_component
            ));
        }
        ResolvedBackend::ProductState => {
            let prod = checked_exact_bytes((n as u128).checked_mul(32));
            state_storage = SizedMemoryEstimate::exact(prod);
            workspace = SizedMemoryEstimate::upper_bound(prod);
        }
        ResolvedBackend::Sparse => {
            if structure.is_sparse_friendly && !structure.has_initial_state {
                runtime_dependent = false;
                state_storage = SizedMemoryEstimate::upper_bound(ByteSize::Exact(u128::from(
                    SPARSE_ENTRY_BYTES,
                )));
                notes.push("All gates preserve computational-basis sparsity (single active basis state from |0...0>).".into());
            } else if let Some(b) = structure.log2_support_bound
                && b <= limits.sparse_qubits.value.min(60)
            {
                runtime_dependent = false;
                let bound = ByteSize::scaled_pow2(SPARSE_ENTRY_BYTES, b as u64);
                state_storage = SizedMemoryEstimate::upper_bound(bound);
                notes.push(format!(
                    "Structural branching bound guarantees active support <= 2^{b} entries (within max_sparse_qubits = {}; actual support may be smaller due to interference).",
                    limits.sparse_qubits.value
                ));
            } else {
                runtime_dependent = true;
                state_storage = SizedMemoryEstimate::unknown();
                notes.push("Sparse support size depends on runtime amplitude interference and cannot be bounded tightly from structure alone.".into());
            }
        }
        ResolvedBackend::Mps => {
            let chi = structure
                .exact_1d_mps_bond
                .unwrap_or_else(|| bond_dim_for_kind(kind, limits));
            state_storage = SizedMemoryEstimate::upper_bound(mps_tensor_upper_bound(n, chi, 16, 2));
            runtime_dependent = structure.exact_1d_mps_bond.is_none();
            if let Some(exact_chi) = structure.exact_1d_mps_bond {
                notes.push(format!(
                    "Site tensor upper bound uses structural 1D exact bond bound chi <= {exact_chi}."
                ));
            } else {
                notes.push(format!(
                    "Site tensor upper bound assumes saturated bond dimension chi = {chi}; SVD workspace depends on runtime bond growth."
                ));
            }
        }
        ResolvedBackend::Mpo => {
            let chi = bond_dim_for_kind(kind, limits);
            state_storage = SizedMemoryEstimate::upper_bound(mps_tensor_upper_bound(n, chi, 8, 4));
            runtime_dependent = true;
            notes.push(format!(
                "Real Pauli-basis MPO tensor upper bound assumes operator bond dimension chi = {chi}."
            ));
        }
        ResolvedBackend::Camps => {
            let chi = bond_dim_for_kind(kind, limits);
            let mps_part = mps_tensor_upper_bound(n, chi, 16, 2);
            let tab_part = stabilizer_tableau_bytes(n);
            state_storage = SizedMemoryEstimate::upper_bound(mps_part.checked_add(tab_part));
            runtime_dependent = true;
            notes.push(format!(
                "Combines an O(n^2) Clifford tableau with an MPS capped at chi = {chi}."
            ));
        }
        ResolvedBackend::Factored => {
            let mut sum = ByteSize::Exact(0);
            for comp in independent_components {
                sum = sum.checked_add(ByteSize::scaled_pow2(16, comp.len() as u64));
            }
            state_storage = SizedMemoryEstimate::upper_bound(sum);
            runtime_dependent = structure.has_dynamic_ops;
            notes.push(format!(
                "Factored blocks split {} qubits across {} component(s), largest {} qubits.",
                n,
                independent_components.len(),
                structure.independent_largest_component
            ));
        }
        ResolvedBackend::Decomposed => {
            let mut sum = ByteSize::Exact(0);
            for (comp, &is_clifford) in independent_components
                .iter()
                .zip(partition.component_clifford.iter())
            {
                let comp_size = if is_clifford {
                    stabilizer_tableau_bytes(comp.len())
                } else {
                    ByteSize::scaled_pow2(16, comp.len() as u64)
                };
                sum = sum.checked_add(comp_size);
            }
            state_storage = SizedMemoryEstimate::upper_bound(sum);
            notes.push(format!(
                "Decomposed execution runs {} independent block(s) separately (largest {} qubits).",
                independent_components.len(),
                structure.independent_largest_component
            ));
        }
        ResolvedBackend::Distributed => {
            state_storage = SizedMemoryEstimate::exact(ByteSize::scaled_pow2(16, n as u64));
            #[cfg(feature = "distributed")]
            if let Some(target) = kind.distributed_target() {
                let ranks = target.context.size();
                if ranks.is_power_of_two() {
                    let rank_bits = ranks.trailing_zeros() as usize;
                    let local_qubits = n.saturating_sub(rank_bits);
                    let shard = ByteSize::scaled_pow2(16, local_qubits as u64);
                    per_rank_memory = SizedMemoryEstimate::exact(shard);
                    // All-to-all exchange stages up to one local shard chunk across ranks.
                    let comm = if ranks > 1 {
                        ByteSize::scaled_pow2(16, local_qubits.saturating_sub(1) as u64)
                    } else {
                        ByteSize::Exact(0)
                    };
                    communication_buffers = SizedMemoryEstimate::upper_bound(comm);
                    #[cfg(feature = "gpu")]
                    if target.is_gpu() {
                        let dev_shard = ByteSize::scaled_pow2(
                            crate::gpu::STATEVECTOR_BYTES_PER_AMPLITUDE as u64,
                            local_qubits as u64,
                        );
                        device_memory = SizedMemoryEstimate::upper_bound(dev_shard);
                    }
                    notes.push(format!(
                        "Distributed across {ranks} rank(s): {local_qubits} local qubits per rank."
                    ));
                }
            }
        }
        ResolvedBackend::TensorNetwork => {
            runtime_dependent = true;
            let peak_cap = ByteSize::scaled_pow2(16, limits.tn_peak_qubits.value as u64);
            workspace = SizedMemoryEstimate::upper_bound(peak_cap);
            notes.push("Tensor-network contraction peak depends on contraction ordering and slicing (bounded by max_tn_peak_qubits).".into());
        }
        ResolvedBackend::TensorNetworkBp => {
            runtime_dependent = true;
            notes
                .push("TN-BP memory scales with interaction-graph degree and max_bond_dim.".into());
        }
        ResolvedBackend::FermionicGaussian => {
            let max_rank = match kind {
                BackendKind::FermionicGaussian { max_rank } => *max_rank,
                _ => crate::sim::fermionic::DEFAULT_FERMIONIC_MAX_RANK,
            };
            let branch_bytes = (n as u128)
                .checked_mul(n as u128)
                .and_then(|n2| n2.checked_mul(16))
                .and_then(|b| b.checked_mul(max_rank as u128));
            state_storage = SizedMemoryEstimate::upper_bound(checked_exact_bytes(branch_bytes));
            runtime_dependent = true;
            notes.push(format!(
                "Superposition of up to {max_rank} pivoted Thouless branches (O(max_rank * n^2)); free-fermion circuits stay at rank 1."
            ));
        }
        ResolvedBackend::StabilizerRank
        | ResolvedBackend::StochasticPauli
        | ResolvedBackend::DeterministicPauli
        | ResolvedBackend::PauliPath
        | ResolvedBackend::CubicPhase
        | ResolvedBackend::OrbitQuotient
        | ResolvedBackend::Other(_) => {
            runtime_dependent = true;
            if let Some(units) = plan.units_per_shot {
                notes.push(format!(
                    "Clifford register shot cost past table draws: {units} amplitude units per shot."
                ));
            }
            notes.push("Memory footprint depends on runtime branch, term, or orbit growth.".into());
        }
    }

    let host_memory = if placement == Placement::Device {
        combine_estimates(output_allocation, sampling_buffers)
    } else if backend == ResolvedBackend::Distributed {
        combine_estimates(per_rank_memory, output_allocation)
    } else {
        let base = combine_estimates(state_storage, output_allocation);
        let with_sampling = combine_estimates(base, sampling_buffers);
        if !matches!(workspace.size, ByteSize::Unknown) {
            combine_estimates(with_sampling, workspace)
        } else {
            with_sampling
        }
    };

    let total_estimated = if plan.peak_memory.bytes.is_some() {
        SizedMemoryEstimate::from_planner(plan.peak_memory)
    } else if placement == Placement::Device {
        combine_estimates(device_memory, host_memory)
    } else {
        host_memory
    };

    BackendResourceEstimate {
        backend,
        placement,
        state_storage,
        workspace,
        output_allocation,
        sampling_buffers,
        host_memory,
        device_memory,
        per_rank_memory,
        communication_buffers,
        total_estimated,
        runtime_dependent,
        notes,
    }
}

pub(super) fn build_limits_summary(
    request_budget: Option<u64>,
    limits: &ResolvedLimits,
) -> LimitsSummary {
    let memory_budget_bytes = request_budget.or_else(crate::limits::memory::detected_budget_bytes);
    let cap = |l: crate::limits::Limit| ResolvedCap {
        value: l.value,
        source: l.source,
    };
    LimitsSummary {
        memory_budget_bytes,
        statevector_qubits: cap(limits.statevector_qubits),
        density_matrix_qubits: cap(limits.density_matrix_qubits),
        probability_qubits: cap(limits.probability_qubits),
        export_qubits: cap(limits.export_qubits),
        sparse_qubits: cap(limits.sparse_qubits),
        mps_workspace_qubits: cap(limits.mps_workspace_qubits),
        tn_peak_qubits: cap(limits.tn_peak_qubits),
        tn_slices: cap(limits.tn_slices),
        auto_mps_bond_dim: cap(limits.auto_mps_bond_dim),
    }
}

pub(super) fn standard_exclusions() -> Vec<String> {
    vec![
        "Allocator metadata, fragmentation, and thread-local arenas are excluded.".into(),
        "Circuit IR storage, gate lowering buffers, and fusion pass temporaries are excluded."
            .into(),
        "Process baseline memory, OS page tables, and GPU/MPI driver contexts are excluded.".into(),
        "Estimates represent state and terminal payload buffers, not guaranteed process peak RSS."
            .into(),
    ]
}

pub(super) fn build_resource_report(
    kind: &BackendKind,
    plan: &Plan,
    structure: &CircuitStructure,
    partition: &IndependentPartition,
    query: Query<'_>,
    request_budget: Option<u64>,
    limits: &ResolvedLimits,
) -> ResourceReport {
    let selected_route = estimate_backend_resources(
        plan.backend,
        plan.placement,
        kind,
        plan,
        structure,
        partition,
        query,
        limits,
    );
    ResourceReport {
        planner_peak_memory: plan.peak_memory,
        selected_route,
        reference: reference_estimates(structure.num_qubits),
        limits: build_limits_summary(request_budget, limits),
        exclusions: standard_exclusions(),
    }
}
