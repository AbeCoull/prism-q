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

// ---------------------------------------------------------------------------
// Oracles and fixtures.
// ---------------------------------------------------------------------------

fn unfused_state(circuit: &Circuit) -> Vec<Complex64> {
    let stripped = circuit.without_measurements();
    let mut backend = StatevectorBackend::new(SEED);
    backend
        .init(stripped.num_qubits, stripped.num_classical_bits)
        .unwrap();
    for instruction in &stripped.instructions {
        backend.apply(instruction).unwrap();
    }
    backend.export_statevector().unwrap()
}

fn unfused_probs(circuit: &Circuit) -> Vec<f64> {
    unfused_state(circuit)
        .iter()
        .map(|a| a.norm_sqr())
        .collect()
}

fn pauli_value(state: &[Complex64], observable: &[PauliTerm]) -> f64 {
    let (mut flip, mut sign, mut num_y) = (0usize, 0usize, 0u32);
    for term in observable {
        let bit = 1usize << term.qubit;
        match term.axis {
            crate::sim::unified_pauli::PauliAxis::X => flip |= bit,
            crate::sim::unified_pauli::PauliAxis::Y => {
                flip |= bit;
                sign |= bit;
                num_y += 1;
            }
            crate::sim::unified_pauli::PauliAxis::Z => sign |= bit,
        }
    }
    let phase = Complex64::i().powu(num_y);
    let mut acc = Complex64::new(0.0, 0.0);
    for (j, amp) in state.iter().enumerate() {
        let parity = if (j & sign).count_ones() % 2 == 1 {
            -1.0
        } else {
            1.0
        };
        acc += state[j ^ flip].conj() * phase * parity * amp;
    }
    acc.re
}

fn marginals_of(probs: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0; 2 * n];
    for (j, p) in probs.iter().enumerate() {
        for q in 0..n {
            out[2 * q + ((j >> q) & 1)] += p;
        }
    }
    out
}

fn flatten(pairs: &[(f64, f64)]) -> Vec<f64> {
    pairs.iter().flat_map(|&(a, b)| [a, b]).collect()
}

fn count_index(key: &[u64]) -> usize {
    key.first().copied().unwrap_or(0) as usize
}

/// Counts against an exact distribution over the classical register: no outcome
/// of probability zero, and every bin within six standard deviations.
fn assert_counts_follow(label: &str, counts: &HashMap<Vec<u64>, u64>, probs: &[f64], shots: usize) {
    let mut binned = vec![0u64; probs.len()];
    for (key, &count) in counts {
        let index = count_index(key);
        assert!(
            index < probs.len(),
            "{label}: outcome {index} outside the register"
        );
        assert!(
            probs[index] > 1e-12,
            "{label}: drew outcome {index} of probability zero"
        );
        binned[index] += count;
    }
    assert_eq!(
        binned.iter().sum::<u64>(),
        shots as u64,
        "{label}: shot total"
    );
    for (index, (&count, &p)) in binned.iter().zip(probs).enumerate() {
        let mean = shots as f64 * p;
        let bound = 6.0 * (mean * (1.0 - p)).sqrt() + 2.0;
        assert!(
            (count as f64 - mean).abs() <= bound,
            "{label}: outcome {index} drawn {count} times, expected {mean:.1}"
        );
    }
}

fn shot_counts(shots: &ShotsResult) -> HashMap<Vec<u64>, u64> {
    shots.counts()
}

fn measure_all(circuit: &Circuit) -> Circuit {
    let mut measured = circuit.clone();
    measured.num_classical_bits = circuit.num_qubits;
    for q in 0..circuit.num_qubits {
        measured.add_measure(q, q);
    }
    measured
}

/// Two brick layers of rotations and CX on a connected register.
fn dense(n: usize) -> Circuit {
    let mut circuit = Circuit::new(n, 0);
    for layer in 0..2 {
        for q in 0..n {
            circuit.add_gate(Gate::Ry(0.31 + 0.17 * (q + layer) as f64), &[q]);
            circuit.add_gate(Gate::Rz(0.23 + 0.11 * q as f64), &[q]);
        }
        for q in (layer % 2..n - 1).step_by(2) {
            circuit.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    circuit
}

fn clifford(n: usize) -> Circuit {
    let mut circuit = Circuit::new(n, 0);
    circuit.add_gate(Gate::H, &[0]);
    for q in 0..n - 1 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    circuit.add_gate(Gate::S, &[1]);
    circuit.add_gate(Gate::H, &[n - 1]);
    circuit.add_gate(Gate::Cz, &[0, n - 1]);
    circuit
}

/// `H T H` on the first `t` qubits, then a CX chain over all `n`.
fn clifford_t(n: usize, t: usize) -> Circuit {
    let mut circuit = Circuit::new(n, 0);
    for q in 0..t {
        circuit.add_gate(Gate::H, &[q]);
        circuit.add_gate(Gate::T, &[q]);
        circuit.add_gate(Gate::H, &[q]);
    }
    for q in 0..n - 1 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    circuit
}

fn single_qubit_rotations(n: usize) -> Circuit {
    let mut circuit = Circuit::new(n, 0);
    for q in 0..n {
        circuit.add_gate(Gate::Ry(0.4 + 0.2 * q as f64), &[q]);
    }
    circuit
}

fn observables(n: usize) -> Vec<Vec<PauliTerm>> {
    vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::x(1), PauliTerm::z(n - 1)],
        vec![PauliTerm::y(0), PauliTerm::y(2)],
        vec![PauliTerm::z(1), PauliTerm::z(2)],
    ]
}

fn run_probs(circuit: &Circuit, kind: BackendKind) -> (Vec<f64>, RunMetadata) {
    let outcome = simulate(circuit).backend(kind).seed(SEED).run().unwrap();
    (outcome.probabilities.unwrap().to_vec(), outcome.metadata)
}

fn noise_on_every_gate(circuit: &Circuit, channel: NoiseChannel) -> NoiseModel {
    let after_gate = circuit
        .instructions
        .iter()
        .map(|inst| match inst {
            Instruction::Gate { targets, .. } => targets
                .iter()
                .map(|&q| NoiseEvent {
                    channel: channel.clone(),
                    qubits: crate::circuit::smallvec![q],
                })
                .collect(),
            _ => Vec::new(),
        })
        .collect();
    NoiseModel {
        after_gate,
        readout: vec![None; circuit.num_classical_bits],
    }
}

fn dm_probs(circuit: &Circuit, noise: &NoiseModel) -> Vec<f64> {
    simulate(circuit)
        .backend(BackendKind::DensityMatrix)
        .noise(noise)
        .seed(SEED)
        .run()
        .unwrap()
        .probabilities
        .unwrap()
        .to_vec()
}

// ---------------------------------------------------------------------------
// Probability routes.
// ---------------------------------------------------------------------------

mod observables;
mod rewrites;
mod run;
mod shots;

use observables::{many_term_observable, observable_value};
use shots::{
    assert_plan_matches_run, assert_same_frequencies, decomposable, source_key, statevector_cap,
};
