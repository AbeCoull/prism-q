//! Provenance carried by every simulation result: which engine ran, whether the
//! answer is exact, and where the state lived.

/// Decision that selected a route, or a fallback actually taken during execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum RouteRule {
    ExplicitBackend,
    NoEntanglingGates,
    CliffordOnly,
    LargeCliffordBlocks,
    IndependentBlocks,
    PartialIndependence,
    OverStatevectorCapSparse,
    OverStatevectorCapMps,
    TemporalCliffordPrefix,
    CompiledCliffordSampler,
    CliffordRegister,
    TerminalStatevector,
    NativeSampling,
    PerShot,
    SpdExact,
    TensorExpectation,
    TensorOverMps,
    NoisyPauliPath,
    StartState,
    ExactMixture,
    DiagnosticReroute,
    SpdBudgetFallback,
    DeviceInitializationFallback,
    ParameterShift,
    PreparedBackend,
    RealStatevector,
    CubicPhaseHypergraph,
    OrbitSymmetry,
    ZxPhaseTeleport,
    FermionicGaussian,
    Default,
}

/// Expectation values with the uncertainty of the estimate that produced them.
///
/// Returned by [`Simulate::expectation_values_reported`]; the plain
/// [`Simulate::expectation_values`] returns the values alone.
///
/// [`Simulate::expectation_values`]: crate::sim::Simulate::expectation_values
/// [`Simulate::expectation_values_reported`]: crate::sim::Simulate::expectation_values_reported
#[derive(Debug, Clone)]
pub struct ExpectationResult {
    /// One value per observable, in the order they were supplied.
    pub values: Vec<f64>,
    /// One standard error per value, `None` when the route evaluates rather
    /// than samples. Such a route reports exactness through
    /// [`RunMetadata::exactness`] instead of an interval of width zero.
    pub std_errors: Option<Vec<f64>>,
    pub metadata: RunMetadata,
}

impl ExpectationResult {
    pub fn into_values(self) -> Vec<f64> {
        self.values
    }
}

/// Engine a run resolved to, after [`BackendKind::Auto`] dispatch.
///
/// [`BackendKind::Auto`]: crate::sim::BackendKind::Auto
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ResolvedBackend {
    ProductState,
    Stabilizer,
    FactoredStabilizer,
    Sparse,
    Mps,
    /// Matrix Product Operator mixed-state engine.
    Mpo,
    /// Clifford-Augmented Matrix Product State pure-state engine.
    Camps,
    Factored,
    TensorNetwork,
    /// Graph-native tensor-network belief propagation engine.
    TensorNetworkBp,
    Statevector,
    /// Real IEEE-754 `f64` statevector engine for strictly real circuits.
    RealStatevector,
    /// Third-order phase polynomial (`C_3`) hypergraph engine.
    CubicPhase,
    /// Dicke or orbit quotient engine on exact circuit symmetries.
    OrbitQuotient,
    DensityMatrix,
    Distributed,
    StabilizerRank,
    /// Superposition of pivoted-Thouless fermionic Gaussian states.
    FermionicGaussian,
    StochasticPauli,
    DeterministicPauli,
    /// Heisenberg Pauli propagation through a noise model.
    PauliPath,
    /// The compiled Clifford sampler, which answers from a propagated parity
    /// map rather than from a `Backend`.
    CompiledStabilizer,
    /// One engine per independent block, merged. The decomposed route holds no
    /// joint state, so no single engine names the result; [`RunMetadata::blocks`]
    /// names each block's.
    Decomposed,
    /// A backend outside the built-in set, named by [`Backend::name`].
    ///
    /// [`Backend::name`]: crate::backend::Backend::name
    Other(&'static str),
}

/// Sampler behind a result whose [`ResolvedBackend`] covers more than one.
///
/// [`ResolvedBackend::CompiledStabilizer`] is stamped by four samplers: the
/// noiseless compiled sampler, and three that the noisy shot entry point picks
/// between at run time on the shot count and the depth ratio. The backend alone
/// does not say which ran; each variant names the sampler that did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Engine {
    /// `CompiledSampler`: the noiseless parity map.
    CompiledSampler,
    /// `NoisyCompiledSampler`: the parity map with the flip tables folded in.
    NoisyCompiledSampler,
    /// The Pauli frame sampler, which replays a reference record per batch.
    FrameSampler,
}

/// Whether a result is exact for the circuit as given.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Exactness {
    Exact,
    /// The engine that ran can discard state weight or estimate by sampling.
    ///
    /// The MPS reports the run: a chain whose cuts discarded no more than
    /// rounding reports [`Exactness::Exact`] at any bond cap, so this variant
    /// means its cuts dropped real weight. The sparse backend at a raised
    /// threshold and the bounded tensor network report the route, and a run of
    /// theirs that dropped nothing still lands here with `fidelity_lower_bound`
    /// of 1.0. `None` means the engine reports no bound.
    Approximate {
        fidelity_lower_bound: Option<f64>,
    },
}

/// Where the state lived during the run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Placement {
    Host,
    Device,
}

/// Peak bond dimension an MPS run kept, beside the cap it ran under.
///
/// `peak` is the widest bond any cut wrote over the whole run, after
/// truncation, so it never exceeds `cap`. A run that reached the cap was bound
/// by it; one that stayed under it truncated nothing on the cap's account.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BondReport {
    pub peak: usize,
    pub cap: usize,
}

impl BondReport {
    /// Whether any cut reached the cap, the signal that the cap bound the run.
    pub fn saturated(&self) -> bool {
        self.peak >= self.cap
    }
}

/// How a result was produced, attached to every [`Simulate`] result type.
///
/// A GPU-attached run below the device crossover reports [`Placement::Host`],
/// and automatic dispatch onto an approximate backend reports
/// [`Exactness::Approximate`], unless that backend is an MPS whose run
/// discarded nothing.
///
/// [`Simulate`]: crate::sim::Simulate
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct RunMetadata {
    pub reason: RouteRule,
    pub backend: ResolvedBackend,
    /// Which sampler ran, when `backend` is a label several share. `None`
    /// when the backend is the whole answer, which is every backend other than
    /// [`ResolvedBackend::CompiledStabilizer`].
    pub engine: Option<Engine>,
    pub exactness: Exactness,
    pub placement: Placement,
    /// Shots drawn, for a result estimated by sampling. `None` for an analytic
    /// result.
    pub shots: Option<usize>,
    /// Peak bond dimension against the cap, `Some` when the route resolved to
    /// the MPS and `None` on every other backend. Its
    /// [`BondReport::saturated`] says whether any cut reached the cap;
    /// [`Exactness`] says whether the cuts discarded weight.
    pub bond: Option<BondReport>,
    /// Engine each independent block ran on, ordered by the lowest qubit each
    /// block holds, when `backend` is [`ResolvedBackend::Decomposed`]. Empty on
    /// every other route.
    pub blocks: Vec<ResolvedBackend>,
}

impl RunMetadata {
    /// Metadata with the [`RouteRule::Default`] rule and no engine, shots, bond or
    /// blocks; set the public fields for the rest.
    pub fn new(backend: ResolvedBackend, exactness: Exactness, placement: Placement) -> Self {
        Self {
            backend,
            reason: RouteRule::Default,
            engine: None,
            exactness,
            placement,
            shots: None,
            bond: None,
            blocks: Vec::new(),
        }
    }

    pub(crate) fn exact(backend: ResolvedBackend) -> Self {
        Self::new(backend, Exactness::Exact, Placement::Host)
    }

    pub(crate) fn approximate(backend: ResolvedBackend) -> Self {
        Self::new(
            backend,
            Exactness::Approximate {
                fidelity_lower_bound: None,
            },
            Placement::Host,
        )
    }

    pub(crate) fn with_reason(mut self, reason: RouteRule) -> Self {
        self.reason = reason;
        self
    }

    pub(crate) fn with_shots(mut self, shots: usize) -> Self {
        self.shots = Some(shots);
        self
    }

    pub(crate) fn with_engine(mut self, engine: Engine) -> Self {
        self.engine = Some(engine);
        self
    }

    pub fn is_exact(&self) -> bool {
        matches!(self.exactness, Exactness::Exact)
    }

    /// Reported fidelity floor for the produced state, `None` when the result
    /// is exact or the engine reports none.
    ///
    /// For the MPS backend this is the certified Fubini-Study lower bound
    /// `cos^2(min(Theta, pi/2))`, where `Theta = sum_i arcsin(sqrt(d_i))`
    /// accumulates the angle moved by each truncating SVD on an orthogonalized
    /// cut. When `Theta` reaches `pi/2` the bound clamps to zero. The sparse
    /// backend at a raised pruning threshold reports 1 minus the absolute
    /// squared weight it dropped, a first-order estimate; it renormalizes what
    /// it keeps, so the dropped weight is the whole of the error it reports.
    /// The budgeted Pauli engines leave this `None` and report their additive
    /// observable bound on the result types instead.
    pub fn fidelity_lower_bound(&self) -> Option<f64> {
        match self.exactness {
            Exactness::Exact => None,
            Exactness::Approximate {
                fidelity_lower_bound,
            } => fidelity_lower_bound,
        }
    }

    /// Fold in one more run of the same route, keeping the weaker claim. Shots
    /// on a per-shot route each evolve their own state, so the ensemble is only
    /// as exact as its worst member and the bound is a minimum, not a product.
    pub(crate) fn weaken_with(&mut self, other: &RunMetadata) {
        if other.placement != self.placement {
            self.placement = Placement::Host;
        }
        self.bond = match (self.bond, other.bond) {
            (Some(a), Some(b)) => Some(BondReport {
                peak: a.peak.max(b.peak),
                cap: a.cap,
            }),
            (a, b) => a.or(b),
        };
        match (self.exactness, other.exactness) {
            (_, Exactness::Exact) => {}
            (Exactness::Exact, approx) => self.exactness = approx,
            (
                Exactness::Approximate {
                    fidelity_lower_bound: a,
                },
                Exactness::Approximate {
                    fidelity_lower_bound: b,
                },
            ) => {
                self.exactness = Exactness::Approximate {
                    fidelity_lower_bound: match (a, b) {
                        (Some(a), Some(b)) => Some(a.min(b)),
                        _ => None,
                    },
                };
            }
        }
    }

    /// Fold in the metadata of shot `index`: shot 0 replaces the starting value, so an
    /// empty run keeps it, and every later shot goes through [`Self::weaken_with`].
    #[inline]
    pub(crate) fn fold(&mut self, index: usize, shot: RunMetadata) {
        if index == 0 {
            *self = shot;
        } else {
            self.weaken_with(&shot);
        }
    }

    /// Metadata for a run whose blocks were evolved separately. Each block holds
    /// part of one state, so the bound is the product; exactness is the weakest
    /// of the parts and placement is `Device` only when every part was, so the
    /// merged result never claims more than the block that claimed least. A part
    /// that reports no bound poisons the product, since an unquantified
    /// truncation bounds nothing. Every block runs under one backend kind and one
    /// set of limits, so the bond report is the peak over blocks against their
    /// shared cap.
    pub(crate) fn decomposed(parts: impl IntoIterator<Item = RunMetadata>) -> Self {
        let mut exact = true;
        let mut bound = Some(1.0f64);
        let mut all_device = true;
        let mut bond: Option<BondReport> = None;
        let mut blocks = Vec::new();
        for part in parts {
            blocks.push(part.backend);
            all_device &= part.placement == Placement::Device;
            bond = match (bond, part.bond) {
                (Some(a), Some(b)) => Some(BondReport {
                    peak: a.peak.max(b.peak),
                    cap: a.cap,
                }),
                (a, b) => a.or(b),
            };
            if let Exactness::Approximate {
                fidelity_lower_bound,
            } = part.exactness
            {
                exact = false;
                bound = match (bound, fidelity_lower_bound) {
                    (Some(acc), Some(b)) => Some(acc * b),
                    _ => None,
                };
            }
        }
        let exactness = if exact {
            Exactness::Exact
        } else {
            Exactness::Approximate {
                fidelity_lower_bound: bound,
            }
        };
        let placement = if all_device {
            Placement::Device
        } else {
            Placement::Host
        };
        let mut metadata = Self::new(ResolvedBackend::Decomposed, exactness, placement);
        metadata.bond = bond;
        metadata.blocks = blocks;
        metadata
    }
}

/// Layer a resolved cap came from, lowest precedence first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum LimitSource {
    /// Derived from detected physical memory, or the built-in default of a count that
    /// is not a memory cap.
    Detected,
    /// A `PRISM_MAX_*` environment variable.
    Env,
    /// [`set_default_limits`](crate::set_default_limits).
    ProcessDefault,
    /// The request's own [`Simulate::limits`](crate::Simulate::limits).
    Request,
}

/// Cap a [`ResourceLimit`](crate::ResourceLimit) error ran into.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum LimitKnob {
    StatevectorQubits,
    DensityMatrixQubits,
    ProbabilityQubits,
    ExportQubits,
    SparseQubits,
    FactoredMergeQubits,
    StabilizerClusterQubits,
    MpsWorkspaceQubits,
    TnPeakQubits,
    QecReferenceQubits,
    AmplitudeBranches,
}

impl LimitKnob {
    /// Name of the [`Limits`](crate::Limits) field and setter that moves this cap.
    pub fn name(self) -> &'static str {
        match self {
            LimitKnob::StatevectorQubits => "max_statevector_qubits",
            LimitKnob::DensityMatrixQubits => "max_density_matrix_qubits",
            LimitKnob::ProbabilityQubits => "max_probability_qubits",
            LimitKnob::ExportQubits => "max_export_qubits",
            LimitKnob::SparseQubits => "max_sparse_qubits",
            LimitKnob::FactoredMergeQubits => "max_factored_merge_qubits",
            LimitKnob::StabilizerClusterQubits => "max_stabilizer_cluster_qubits",
            LimitKnob::MpsWorkspaceQubits => "max_mps_workspace_qubits",
            LimitKnob::TnPeakQubits => "max_tn_peak_qubits",
            LimitKnob::QecReferenceQubits => "max_qec_reference_qubits",
            LimitKnob::AmplitudeBranches => "max_amplitude_branches",
        }
    }

    /// Environment advice for the cap. Both density-matrix variables bind, since that
    /// cap is held to half the statevector cap.
    pub(crate) fn env_var(self) -> &'static str {
        match self {
            LimitKnob::StatevectorQubits => "PRISM_MAX_SV_QUBITS",
            LimitKnob::DensityMatrixQubits => "PRISM_MAX_DM_QUBITS and PRISM_MAX_SV_QUBITS",
            LimitKnob::ProbabilityQubits => "PRISM_MAX_PROB_QUBITS",
            LimitKnob::ExportQubits => "PRISM_MAX_EXPORT_QUBITS",
            LimitKnob::SparseQubits => "PRISM_MAX_SPARSE_QUBITS",
            LimitKnob::FactoredMergeQubits => "PRISM_MAX_FACTORED_MERGE_QUBITS",
            LimitKnob::StabilizerClusterQubits => "PRISM_MAX_STABILIZER_CLUSTER_QUBITS",
            LimitKnob::MpsWorkspaceQubits => "PRISM_MAX_MPS_WORKSPACE_QUBITS",
            LimitKnob::TnPeakQubits => "PRISM_MAX_TN_PEAK_QUBITS",
            LimitKnob::QecReferenceQubits => "PRISM_MAX_QEC_REFERENCE_QUBITS",
            LimitKnob::AmplitudeBranches => "PRISM_MAX_AMPLITUDE_BRANCHES",
        }
    }
}
