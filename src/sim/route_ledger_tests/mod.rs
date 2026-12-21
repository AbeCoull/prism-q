// Route ledger: every route dispatch can produce, paired with a test that drives it
// against an oracle independent of the route. Routes gated on a performance
// crossover that small widths do not reach run under `--cfg prism_lowered_thresholds`
// (the `LoweredHere` rows); the default build ignores those tests rather than
// asserting a route the native constant keeps out of reach.

use super::*;
pub(super) use crate::circuit::{ClassicalCondition, Parameters, SmallVec};
pub(super) use crate::sim::noise::{NoiseChannel, NoiseEvent};
pub(super) use crate::test_support::assert_close;
pub(super) use crate::{PreparedCircuit, gates::Gate};

const SEED: u64 = 42;
const EPS: f64 = 1e-10;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Oracle {
    UnfusedStatevector,
    DensityMatrix,
    Tableau,
    ClosedForm,
    UntruncatedMps,
    /// The route exists to decline the terminal; the test asserts a clean error.
    CleanError,
}

#[derive(Clone, Copy, Debug)]
enum Covered {
    Here(&'static str),
    LoweredHere(&'static str),
    Elsewhere {
        file: &'static str,
        test: &'static str,
    },
}

struct Entry {
    terminal: &'static str,
    route: &'static str,
    oracle: Oracle,
    covered: Covered,
}

const fn here(
    terminal: &'static str,
    route: &'static str,
    oracle: Oracle,
    test: &'static str,
) -> Entry {
    Entry {
        terminal,
        route,
        oracle,
        covered: Covered::Here(test),
    }
}

const fn lowered(
    terminal: &'static str,
    route: &'static str,
    oracle: Oracle,
    test: &'static str,
) -> Entry {
    Entry {
        terminal,
        route,
        oracle,
        covered: Covered::LoweredHere(test),
    }
}

const fn elsewhere(
    terminal: &'static str,
    route: &'static str,
    oracle: Oracle,
    file: &'static str,
    test: &'static str,
) -> Entry {
    Entry {
        terminal,
        route,
        oracle,
        covered: Covered::Elsewhere { file, test },
    }
}

use Oracle::{
    CleanError, ClosedForm, DensityMatrix as DmOracle, Tableau, UnfusedStatevector as Sv,
    UntruncatedMps,
};

#[rustfmt::skip]
const LEDGER: &[Entry] = &[
    here("run", "ProbabilityRoute::Direct", Sv, "run_direct_families_match_the_unfused_statevector"),
    here("run", "ExecutionPlan::Backend", Sv, "run_direct_families_match_the_unfused_statevector"),
    here("run", "ResolvedBackend::Statevector", Sv, "run_direct_families_match_the_unfused_statevector"),
    here("run", "ResolvedBackend::RealStatevector", Sv, "auto_real_statevector_matches_the_unfused_statevector"),
    here("run", "ResolvedBackend::ProductState", Sv, "run_direct_families_match_the_unfused_statevector"),
    here("run", "ResolvedBackend::Stabilizer", Sv, "run_direct_families_match_the_unfused_statevector"),
    here("run", "ResolvedBackend::Factored", Sv, "run_direct_families_match_the_unfused_statevector"),
    here("run", "ResolvedBackend::Sparse", Sv, "run_explicit_backends_match_the_unfused_statevector"),
    here("run", "ResolvedBackend::Mps", Sv, "run_explicit_backends_match_the_unfused_statevector"),
    here("run", "ResolvedBackend::Mpo", Sv, "run_explicit_backends_match_the_unfused_statevector"),
    here("run", "ResolvedBackend::Camps", Sv, "run_explicit_backends_match_the_unfused_statevector"),
    here("run", "ResolvedBackend::TensorNetwork", Sv, "run_explicit_backends_match_the_unfused_statevector"),
    here("run", "ResolvedBackend::TensorNetworkBp", Sv, "run_explicit_backends_match_the_unfused_statevector"),
    here("run", "ResolvedBackend::DensityMatrix", Sv, "run_explicit_backends_match_the_unfused_statevector"),
    here("run", "ProbabilityRoute::Decomposed", Sv, "run_decomposed_matches_the_unfused_statevector"),
    here("run", "ResolvedBackend::Decomposed", Sv, "run_decomposed_matches_the_unfused_statevector"),
    lowered("run", "ProbabilityRoute::FactoredStabilizer", Sv, "run_factored_stabilizer_matches_the_unfused_statevector"),
    lowered("run", "ResolvedBackend::FactoredStabilizer", Sv, "run_factored_stabilizer_matches_the_unfused_statevector"),
    here("run", "ProbabilityRoute::TemporalClifford", Sv, "run_temporal_clifford_matches_the_unfused_statevector"),
    here("run", "ExecutionPlan::StabilizerRank", Sv, "run_stabilizer_rank_matches_the_unfused_statevector"),
    here("run", "ResolvedBackend::StabilizerRank", Sv, "run_stabilizer_rank_matches_the_unfused_statevector"),
    here("run", "ExecutionPlan::FermionicGaussian", Sv, "run_fermionic_gaussian_matches_the_unfused_statevector"),
    here("run", "ResolvedBackend::FermionicGaussian", Sv, "run_fermionic_gaussian_matches_the_unfused_statevector"),
    here("run", "ExecutionPlan::StochasticPauli", CleanError, "run_declines_the_pauli_engines_cleanly"),
    here("run", "ExecutionPlan::DeterministicPauli", CleanError, "run_declines_the_pauli_engines_cleanly"),
    here("run", "ExecutionPlan::PauliPath", CleanError, "run_declines_the_pauli_engines_cleanly"),
    here("run", "exact_mixture", ClosedForm, "noisy_run_reads_the_exact_mixture"),
    here("run", "initial_state", Sv, "initial_state_terminals_match_the_unfused_statevector"),
    elsewhere("run", "ResolvedBackend::Distributed", Sv,
        "src/backend/distributed_statevector/tests/rdm_observables.rs",
        "loopback_simulate_starts_the_distributed_backend_from_a_state"),
    elsewhere("run", "ResolvedBackend::Other", CleanError,
        "tests/integration/result_metadata.rs", "every_terminal_stamps_metadata"),
    elsewhere("run", "auto_over_statevector_cap", ClosedForm,
        "tests/integration/statevector_cap.rs", "require_exact_accepts_a_wide_basis_preserving_circuit"),
    here("run_batch", "run_batch_split", Sv, "run_batch_split_matches_the_unfused_statevector"),
    here("probabilities_of", "probabilities_of", Sv, "probabilities_of_matches_the_unfused_statevector"),

    here("shots", "ShotSource::Compiled", Sv, "compiled_clifford_shots_follow_the_statevector"),
    here("shots", "ResolvedBackend::CompiledStabilizer", Sv, "compiled_clifford_shots_follow_the_statevector"),
    here("shots", "Engine::CompiledSampler", Sv, "compiled_clifford_shots_follow_the_statevector"),
    here("shots", "ShotSource::CompiledDeferred", ClosedForm, "deferred_clifford_shots_follow_the_closed_form"),
    here("shots", "ShotSource::Guarded", ClosedForm, "guarded_clifford_shots_follow_the_closed_form"),
    here("shots", "ShotSource::TeleportedCompiled", Sv, "auto_zx_teleport_compiled_shots_follow_the_statevector"),
    here("shots", "ShotSource::OrbitQuotient", Sv, "auto_orbit_quotient_shots_follow_the_statevector"),
    here("shots", "ShotSource::Subspace", Sv, "auto_subspace_shots_follow_the_statevector"),
    here("shots", "ShotSource::FermionicGaussian", Sv, "explicit_fermionic_gaussian_shots_follow_the_statevector"),
    here("shots", "ShotSource::TerminalStatevector", Sv, "terminal_statevector_shots_follow_the_statevector"),
    here("sample_counts", "ShotSource::Native", Sv, "native_sampler_counts_follow_the_statevector"),
    here("sample_counts", "ShotSource::TerminalProbabilities", Sv, "terminal_probability_counts_follow_the_statevector"),
    here("shots", "ShotSource::StabilizerRank", Sv, "explicit_stabilizer_rank_shots_follow_the_statevector"),
    lowered("shots", "clifford_register", Sv, "auto_clifford_register_shots_follow_the_statevector"),
    lowered("shots", "deferred_clifford_register", Sv, "auto_deferred_register_shots_follow_the_statevector"),
    here("shots", "mid_circuit_branches", Sv, "mid_circuit_branches_take_a_declined_circuit_past_the_cap"),
    here("shots", "ShotSource::PerShot", ClosedForm, "per_shot_route_follows_the_closed_form"),
    here("shots", "parity_ancilla_rewrite", Sv, "parity_ancilla_rewrite_matches_the_unrewritten_walk"),
    here("shots", "initial_state", Sv, "initial_state_terminals_match_the_unfused_statevector"),
    here("sample_counts", "compiled_counts_multinomial", Sv, "compiled_count_regimes_follow_the_statevector"),
    here("sample_counts", "compiled_counts_rank_space", Sv, "compiled_count_regimes_follow_the_statevector"),
    here("sample_counts", "compiled_counts_chunked", Sv, "compiled_count_regimes_follow_the_statevector"),
    here("sample_counts", "terminal_counts_merged_cdf", Sv, "terminal_count_regimes_follow_the_statevector"),
    here("sample_counts", "terminal_counts_searched_dense", Sv, "terminal_count_regimes_follow_the_statevector"),
    lowered("sample_counts", "terminal_counts_searched_sparse", Sv, "terminal_counts_past_the_dense_bin_cap_follow_the_statevector"),
    here("shots", "Engine::FrameSampler", DmOracle, "noisy_clifford_samplers_follow_the_density_matrix"),
    here("shots", "Engine::NoisyCompiledSampler", DmOracle, "noisy_clifford_samplers_follow_the_density_matrix"),
    lowered("shots", "frame_sampler_wide", DmOracle, "wide_frame_sampler_follows_the_density_matrix"),
    here("shots", "trajectory_pauli_groups", DmOracle, "pauli_group_trajectories_follow_the_density_matrix"),
    here("shots", "trajectory_replayed_groups", ClosedForm, "replayed_group_trajectories_follow_the_closed_form"),
    here("shots", "trajectory_per_shot", DmOracle, "general_noise_trajectories_follow_the_density_matrix"),
    here("shots", "exact_mixture", ClosedForm, "noisy_run_reads_the_exact_mixture"),

    here("marginals", "native_marginals", Sv, "marginal_routes_match_the_unfused_statevector"),
    here("marginals", "probability_marginals", Sv, "marginal_routes_match_the_unfused_statevector"),
    here("marginals", "ResolvedBackend::StochasticPauli", Sv, "pauli_engine_marginals_match_the_unfused_statevector"),
    here("marginals", "ResolvedBackend::DeterministicPauli", Sv, "pauli_engine_marginals_match_the_unfused_statevector"),
    here("marginals", "auto_spd_marginals", Sv, "auto_spd_marginals_match_the_unfused_statevector"),
    here("marginals", "register_parts", Sv, "auto_register_parts_match_the_unfused_statevector"),
    lowered("marginals", "tensor_route", Sv, "auto_tensor_route_matches_the_unfused_statevector"),
    here("marginals", "exact_mixture", ClosedForm, "noisy_run_reads_the_exact_mixture"),
    here("marginals", "initial_state", Sv, "initial_state_terminals_match_the_unfused_statevector"),

    here("expectation_values", "clifford_pauli_propagation", Sv, "expectation_routes_match_the_unfused_statevector"),
    here("expectation_values", "ResolvedBackend::CubicPhase", Sv, "auto_hypergraph_cubic_phase_matches_the_unfused_statevector"),
    here("expectation_values", "ResolvedBackend::OrbitQuotient", Sv, "auto_orbit_quotient_matches_the_unfused_statevector"),
    here("expectation_values", "statevector_expectations", Sv, "expectation_routes_match_the_unfused_statevector"),
    here("expectation_values", "tensor_zero_state", Sv, "expectation_routes_match_the_unfused_statevector"),
    here("expectation_values", "register_parts", Sv, "auto_register_parts_match_the_unfused_statevector"),
    here("probabilities_of", "register_parts", Sv, "auto_register_parts_match_the_unfused_statevector"),
    here("expectation_values", "native_expectations", Sv, "expectation_routes_match_the_unfused_statevector"),
    lowered("expectation_values", "tensor_route", Sv, "auto_tensor_route_matches_the_unfused_statevector"),
    here("expectation_values_reported", "ResolvedBackend::StochasticPauli", Sv, "sampled_expectations_carry_errors_that_cover_the_statevector"),
    elsewhere("expectation_values_sampled", "trajectory_expectations", DmOracle,
        "tests/integration/expectation_values.rs", "sampled_noisy_expectations_match_density_matrix"),
    here("expectation_values", "ResolvedBackend::PauliPath", DmOracle, "pauli_path_matches_the_density_matrix"),
    here("expectation_values", "exact_mixture", ClosedForm, "noisy_run_reads_the_exact_mixture"),
    here("expectation_values", "initial_state", Sv, "initial_state_terminals_match_the_unfused_statevector"),
    elsewhere("expectation_values", "tensor_route_over_mps", UntruncatedMps,
        "tests/integration/tensor_route.rs", "above_the_cap_a_bond_heavy_chain_takes_the_tensor_path"),

    here("observable_expectation", "grouped_pair_masks", Sv, "grouped_observable_routes_match_the_unfused_statevector"),
    here("observable_expectation", "grouped_dedicated_pass", Sv, "grouped_observable_routes_match_the_unfused_statevector"),
    here("observable_expectation", "term_by_term", Sv, "grouped_observable_routes_match_the_unfused_statevector"),
    here("observable_variance", "observable_variance", Sv, "observable_variance_matches_the_unfused_statevector"),

    here("state_vector", "state_export", Sv, "state_diagnostics_match_the_unfused_statevector"),
    here("reduced_density_matrix", "reduced_density_matrix", Sv, "state_diagnostics_match_the_unfused_statevector"),
    here("reduced_density_matrix", "exact_mixture", ClosedForm, "noisy_run_reads_the_exact_mixture"),
    here("entanglement_entropy", "entanglement_entropy", ClosedForm, "entanglement_entropy_matches_the_closed_form"),
    here("overlap", "overlap_native", Tableau, "overlap_matches_the_unfused_statevector"),
    here("overlap", "overlap_dense_export", Sv, "overlap_matches_the_unfused_statevector"),
    elsewhere("classical_shadows", "classical_shadows_local_pauli", Sv,
        "tests/shadow_local_pauli.rs", "local_pauli_convergence_across_backends"),
    elsewhere("classical_shadows", "classical_shadows_global_clifford", Sv,
        "tests/shadow_global_clifford.rs", "global_clifford_shadow_fidelity_paulis_and_purity"),
    elsewhere("classical_shadows", "classical_shadows_trajectory", DmOracle,
        "tests/shadow_noisy_and_robust.rs", "noisy_trajectory_shadows_match_exact_density_matrix"),
    here("expectation_gradient", "adjoint_gradient", Sv, "gradients_match_finite_differences"),
    here("expectation_vjp", "adjoint_gradient", Sv, "gradients_match_finite_differences"),
    here("expectation_jacobian", "adjoint_gradient", Sv, "gradients_match_finite_differences"),
    here("expectation_gradient_shift", "shift_gradient", Sv, "gradients_match_finite_differences"),

    here("PreparedCircuit", "PreparedValues::Held", Sv, "prepared_routes_match_the_unfused_statevector"),
    here("PreparedCircuit", "PreparedValues::Simulate", Sv, "prepared_routes_match_the_unfused_statevector"),
    lowered("PreparedCircuit", "PreparedValues::TensorFirst", Sv, "prepared_tensor_first_matches_the_unfused_statevector"),
    here("PreparedCircuit", "PreparedObservable::Held", Sv, "prepared_routes_match_the_unfused_statevector"),
    here("PreparedCircuit", "PreparedObservable::Grouped", Sv, "prepared_routes_match_the_unfused_statevector"),
    here("PreparedCircuit", "PreparedObservable::Simulate", Sv, "prepared_routes_match_the_unfused_statevector"),
];

/// Routes picked by a predicate or a size test rather than an enum variant. A new one
/// is added here by hand together with its ledger row.
const PREDICATE_ROUTES: &[&str] = &[
    "exact_mixture",
    "initial_state",
    "auto_over_statevector_cap",
    "run_batch_split",
    "probabilities_of",
    "clifford_register",
    "deferred_clifford_register",
    "mid_circuit_branches",
    "parity_ancilla_rewrite",
    "compiled_counts_multinomial",
    "compiled_counts_rank_space",
    "compiled_counts_chunked",
    "terminal_counts_merged_cdf",
    "terminal_counts_searched_dense",
    "terminal_counts_searched_sparse",
    "frame_sampler_wide",
    "trajectory_pauli_groups",
    "trajectory_replayed_groups",
    "trajectory_per_shot",
    "trajectory_expectations",
    "native_marginals",
    "probability_marginals",
    "auto_spd_marginals",
    "register_parts",
    "tensor_route",
    "tensor_route_over_mps",
    "clifford_pauli_propagation",
    "statevector_expectations",
    "tensor_zero_state",
    "native_expectations",
    "grouped_pair_masks",
    "grouped_dedicated_pass",
    "term_by_term",
    "observable_variance",
    "state_export",
    "reduced_density_matrix",
    "entanglement_entropy",
    "overlap_native",
    "overlap_dense_export",
    "classical_shadows_local_pauli",
    "classical_shadows_global_clifford",
    "classical_shadows_trajectory",
    "adjoint_gradient",
    "shift_gradient",
];

/// Entry points outside `Simulate` that carry their own route choice.
const EXTRA_TERMINALS: &[&str] = &["run_batch", "PreparedCircuit"];

/// One function and one key list per route enum, from a single list of match arms:
/// the match is exhaustive, so a new variant fails to compile until it has an arm,
/// and the arm's key then needs a ledger row before the coverage test passes.
macro_rules! route_keys {
    ($key_of:ident, $all:ident, $ty:ty, { $($(#[$attr:meta])* $pat:pat => $key:literal,)+ }) => {
        fn $key_of(value: &$ty) -> &'static str {
            match value {
                $($(#[$attr])* $pat => $key,)+
            }
        }

        fn $all() -> Vec<&'static str> {
            let mut keys = Vec::new();
            $($(#[$attr])* keys.push($key);)+
            keys
        }
    };
}

route_keys!(shot_source_key, shot_source_keys, ShotSource, {
    ShotSource::Compiled { deferred: false, .. } => "ShotSource::Compiled",
    ShotSource::Compiled { deferred: true, .. } => "ShotSource::CompiledDeferred",
    ShotSource::Guarded(_) => "ShotSource::Guarded",
    ShotSource::TeleportedCompiled { .. } => "ShotSource::TeleportedCompiled",
    ShotSource::OrbitQuotient { .. } => "ShotSource::OrbitQuotient",
    ShotSource::Subspace { .. } => "ShotSource::Subspace",
    ShotSource::FermionicGaussian { .. } => "ShotSource::FermionicGaussian",
    ShotSource::TerminalStatevector { .. } => "ShotSource::TerminalStatevector",
    ShotSource::Native { .. } => "ShotSource::Native",
    ShotSource::TerminalProbabilities { .. } => "ShotSource::TerminalProbabilities",
    ShotSource::StabilizerRank(_) => "ShotSource::StabilizerRank",
    ShotSource::PerShot => "ShotSource::PerShot",
});

route_keys!(probability_route_key, probability_route_keys, ProbabilityRoute, {
    ProbabilityRoute::FactoredStabilizer => "ProbabilityRoute::FactoredStabilizer",
    ProbabilityRoute::Decomposed(_) => "ProbabilityRoute::Decomposed",
    ProbabilityRoute::TemporalClifford { .. } => "ProbabilityRoute::TemporalClifford",
    ProbabilityRoute::Direct { .. } => "ProbabilityRoute::Direct",
});

route_keys!(execution_plan_key, execution_plan_keys, ExecutionPlan, {
    ExecutionPlan::Backend(_) => "ExecutionPlan::Backend",
    ExecutionPlan::StabilizerRank => "ExecutionPlan::StabilizerRank",
    ExecutionPlan::FermionicGaussian { .. } => "ExecutionPlan::FermionicGaussian",
    ExecutionPlan::StochasticPauli { .. } => "ExecutionPlan::StochasticPauli",
    ExecutionPlan::DeterministicPauli { .. } => "ExecutionPlan::DeterministicPauli",
    ExecutionPlan::PauliPath => "ExecutionPlan::PauliPath",
});

route_keys!(resolved_key, resolved_keys, ResolvedBackend, {
    ResolvedBackend::ProductState => "ResolvedBackend::ProductState",
    ResolvedBackend::Stabilizer => "ResolvedBackend::Stabilizer",
    ResolvedBackend::FactoredStabilizer => "ResolvedBackend::FactoredStabilizer",
    ResolvedBackend::Sparse => "ResolvedBackend::Sparse",
    ResolvedBackend::Mps => "ResolvedBackend::Mps",
    ResolvedBackend::Mpo => "ResolvedBackend::Mpo",
    ResolvedBackend::Camps => "ResolvedBackend::Camps",
    ResolvedBackend::Factored => "ResolvedBackend::Factored",
    ResolvedBackend::TensorNetwork => "ResolvedBackend::TensorNetwork",
    ResolvedBackend::TensorNetworkBp => "ResolvedBackend::TensorNetworkBp",
    ResolvedBackend::Statevector => "ResolvedBackend::Statevector",
    ResolvedBackend::RealStatevector => "ResolvedBackend::RealStatevector",
    ResolvedBackend::CubicPhase => "ResolvedBackend::CubicPhase",
    ResolvedBackend::OrbitQuotient => "ResolvedBackend::OrbitQuotient",
    ResolvedBackend::DensityMatrix => "ResolvedBackend::DensityMatrix",
    ResolvedBackend::Distributed => "ResolvedBackend::Distributed",
    ResolvedBackend::StabilizerRank => "ResolvedBackend::StabilizerRank",
    ResolvedBackend::FermionicGaussian => "ResolvedBackend::FermionicGaussian",
    ResolvedBackend::StochasticPauli => "ResolvedBackend::StochasticPauli",
    ResolvedBackend::DeterministicPauli => "ResolvedBackend::DeterministicPauli",
    ResolvedBackend::PauliPath => "ResolvedBackend::PauliPath",
    ResolvedBackend::CompiledStabilizer => "ResolvedBackend::CompiledStabilizer",
    ResolvedBackend::Decomposed => "ResolvedBackend::Decomposed",
    ResolvedBackend::Other(_) => "ResolvedBackend::Other",
});

route_keys!(engine_key, engine_keys, Engine, {
    Engine::CompiledSampler => "Engine::CompiledSampler",
    Engine::NoisyCompiledSampler => "Engine::NoisyCompiledSampler",
    Engine::FrameSampler => "Engine::FrameSampler",
});

route_keys!(prepared_values_key, prepared_values_keys, PreparedValues, {
    PreparedValues::Held => "PreparedValues::Held",
    PreparedValues::TensorFirst => "PreparedValues::TensorFirst",
    PreparedValues::Simulate => "PreparedValues::Simulate",
});

route_keys!(prepared_observable_key, prepared_observable_keys, PreparedObservable, {
    PreparedObservable::Held => "PreparedObservable::Held",
    PreparedObservable::Grouped => "PreparedObservable::Grouped",
    PreparedObservable::Simulate => "PreparedObservable::Simulate",
});

const LEDGER_FILES: &[&str] = &[
    include_str!("mod.rs"),
    include_str!("run.rs"),
    include_str!("shots.rs"),
    include_str!("observables.rs"),
    include_str!("rewrites.rs"),
];

/// Sources an `Elsewhere` row may name.
const OTHER_SOURCES: &[(&str, &str)] = &[
    (
        "src/backend/distributed_statevector/tests/rdm_observables.rs",
        include_str!("../../backend/distributed_statevector/tests/rdm_observables.rs"),
    ),
    (
        "tests/integration/result_metadata.rs",
        include_str!("../../../tests/integration/result_metadata.rs"),
    ),
    (
        "tests/integration/statevector_cap.rs",
        include_str!("../../../tests/integration/statevector_cap.rs"),
    ),
    (
        "tests/integration/tensor_route.rs",
        include_str!("../../../tests/integration/tensor_route.rs"),
    ),
    (
        "tests/integration/expectation_values.rs",
        include_str!("../../../tests/integration/expectation_values.rs"),
    ),
    (
        "tests/shadow_local_pauli.rs",
        include_str!("../../../tests/shadow_local_pauli.rs"),
    ),
    (
        "tests/shadow_global_clifford.rs",
        include_str!("../../../tests/shadow_global_clifford.rs"),
    ),
    (
        "tests/shadow_noisy_and_robust.rs",
        include_str!("../../../tests/shadow_noisy_and_robust.rs"),
    ),
];

/// Public method names of the seeded `Simulate` builder, read from its source so a new
/// terminal shows up without a ledger edit.
fn simulate_terminals() -> Vec<&'static str> {
    let sources = [
        include_str!("../simulate/mod.rs"),
        include_str!("../simulate/terminals.rs"),
        include_str!("../simulate/observables.rs"),
        include_str!("../simulate/diagnostics.rs"),
        include_str!("../simulate/gradients.rs"),
    ];
    let mut names = Vec::new();
    for source in sources {
        let Some(start) = source.find("impl<'c> Simulate<'c, Seeded> {") else {
            continue;
        };
        names.extend(
            source[start..]
                .lines()
                .take_while(|line| *line != "}")
                .filter_map(|line| line.strip_prefix("    pub fn "))
                .map(|rest| &rest[..rest.find('(').expect("method signature")]),
        );
    }
    assert!(!names.is_empty(), "seeded Simulate impl");
    names
}

fn sorted_unique(mut keys: Vec<&'static str>) -> Vec<&'static str> {
    keys.sort_unstable();
    keys.dedup();
    keys
}

#[test]
fn route_ledger_covers_every_route() {
    let mut expected = shot_source_keys();
    expected.extend(probability_route_keys());
    expected.extend(execution_plan_keys());
    expected.extend(resolved_keys());
    expected.extend(engine_keys());
    expected.extend(prepared_values_keys());
    expected.extend(prepared_observable_keys());
    expected.extend(PREDICATE_ROUTES);
    let expected = sorted_unique(expected);
    let actual = sorted_unique(LEDGER.iter().map(|entry| entry.route).collect());
    assert_eq!(actual, expected, "route ledger coverage");
}

#[test]
fn route_ledger_covers_every_terminal() {
    let mut expected = simulate_terminals();
    assert!(expected.contains(&"run") && expected.contains(&"overlap"));
    expected.extend(EXTRA_TERMINALS);
    let expected = sorted_unique(expected);
    let actual = sorted_unique(LEDGER.iter().map(|entry| entry.terminal).collect());
    assert_eq!(actual, expected, "route ledger terminals");
}

#[test]
fn route_ledger_names_existing_tests() {
    for entry in LEDGER {
        let (source, test, at) = match entry.covered {
            Covered::Here(test) | Covered::LoweredHere(test) => {
                let needle = format!("fn {test}()");
                let (source, at) = LEDGER_FILES
                    .iter()
                    .find_map(|&src| src.find(&needle).map(|pos| (src, pos)))
                    .unwrap_or_else(|| {
                        panic!(
                            "{} / {} ({:?} oracle): no test named {test}",
                            entry.terminal, entry.route, entry.oracle
                        )
                    });
                (source, test, at)
            }
            Covered::Elsewhere { file, test } => {
                let source = OTHER_SOURCES
                    .iter()
                    .find(|(path, _)| *path == file)
                    .unwrap_or_else(|| panic!("{file} is not in OTHER_SOURCES"))
                    .1;
                let at = source.find(&format!("fn {test}()")).unwrap_or_else(|| {
                    panic!(
                        "{} / {} ({:?} oracle): no test named {test}",
                        entry.terminal, entry.route, entry.oracle
                    )
                });
                (source, test, at)
            }
        };
        let attributes = &source[source[..at].rfind("#[test]").expect("a #[test] attribute")..at];
        let ignored_by_default = attributes.contains("not(prism_lowered_thresholds)");
        assert_eq!(
            ignored_by_default,
            matches!(entry.covered, Covered::LoweredHere(_)),
            "{test}: a lowered row and only a lowered row is ignored outside the lowered build"
        );
    }
}

mod fixtures;
mod observables;
mod rewrites;
mod run;
mod shots;

use fixtures::{
    assert_counts_follow, clifford, clifford_t, count_index, dense, dm_probs, flatten,
    marginals_of, measure_all, noise_on_every_gate, observables, pauli_value, run_probs,
    shot_counts, single_qubit_rotations, unfused_probs, unfused_state,
};

use observables::{many_term_observable, observable_value};
use shots::{
    assert_plan_matches_run, assert_same_frequencies, decomposable, source_key, statevector_cap,
};
