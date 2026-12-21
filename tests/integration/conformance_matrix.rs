//! Cross-backend differential conformance over a seeded circuit corpus.
//!
//! The generator, capability matrix, and comparison engine live in
//! `tests/conformance_corpus/mod.rs`; that module's docs carry the oracle policy,
//! the comparison regimes, and the skip contract. This file is the entry point
//! and the place where the fired skip rules are pinned.

use crate::common;
use crate::conformance_corpus;

use std::collections::BTreeMap;

use conformance_corpus::{
    Anchor, AnchorPolicy, CONFORMANCE_SEED, Family, MIN_CONSENSUS_PARTICIPANTS, MPO_MAX_BOND,
    MPS_TRUNCATION_TOLERANCE, PROB_EPS, Regime, SkipReason, assert_amplitudes,
    assert_deterministic_case, assert_exact_mixture_case, assert_expectation_values,
    assert_native_sampling, assert_sampled_mixture_case, cases_in, exact_mixture, generated_cases,
    hyper_tableau_program, participants, spectral_dm_options, subspace_limits,
};
use prism_q::backend::Backend;
use prism_q::backend::mpo::MpoBackend;
use prism_q::backend::stabilizer::StabilizerBackend;
use prism_q::engines::spectral_dm::SpectralDmState;
use prism_q::{BackendKind, PlannedExactness, Query, ResolvedBackend, sim};

/// Skip rules the corpus is expected to fire. A rule that starts or stops
/// firing changes what the harness silently stops checking, so the set is
/// pinned rather than left to drift.
const EXPECTED_FIRING: &[SkipReason] = &[
    SkipReason::NonClifford,
    SkipReason::NonRealGate,
    SkipReason::EntanglingGates,
    SkipReason::StabilizerRankNoTGates,
    SkipReason::StabilizerRankNonUnitary,
    SkipReason::MpsTruncation,
    SkipReason::CampsTruncation,
    SkipReason::MpoTruncation,
    SkipReason::TnBpCyclicGraph,
    SkipReason::TnBpTruncation,
    SkipReason::DensityMatrixQubitCap,
    SkipReason::PtmBelowWidthFloor,
    SkipReason::PtmRequiresTerminalCircuit,
    SkipReason::SpectralDmRejectsMeasurement,
    SkipReason::NoU1Symmetry,
    SkipReason::DensityMatrixMixesBranches,
    SkipReason::NotDecomposable,
    SkipReason::NoDenseProbabilities,
    SkipReason::NoAmplitudeExport,
    SkipReason::FactoredBlocksHaveNoJointState,
    SkipReason::BranchingTrajectory,
    SkipReason::OutsideQueryMatrix,
    SkipReason::NoNativeSampling,
    SkipReason::NoExpectationPath,
    SkipReason::QueryNeedsUnitaryCircuit,
];

/// Rules the corpus does not reach, each with why. Encoded so the matrix still
/// carries the rule and a future corpus that does reach it fails loudly rather
/// than skipping quietly.
const EXPECTED_DORMANT: &[(SkipReason, &str)] = &[
    (
        SkipReason::StabilizerRankExpansionCost,
        "the Clifford+T family caps its T budget below the expansion bound",
    ),
    (
        SkipReason::TnBpDenseOutputLimit,
        "the widest case is 12 qubits, below the 16-qubit TN-BP dense contraction cap",
    ),
    (
        SkipReason::TensorNetworkOutputLimit,
        "the widest case is 12 qubits, far below the dense-output bound",
    ),
    (
        SkipReason::DecompositionPerBlockSeed,
        "the decomposable family is unitary, so no block branches",
    ),
];

fn check_deterministic(family: Family) {
    let participants = participants();
    let cases = cases_in(family);
    assert!(!cases.is_empty(), "{} generated no cases", family.name());
    for case in &cases {
        assert_deterministic_case(case, &participants);
    }
}

#[test]
fn conformance_clifford_unitary_agrees_across_backends() {
    check_deterministic(Family::CliffordUnitary);
}

#[test]
fn conformance_clifford_t_unitary_agrees_across_backends() {
    check_deterministic(Family::CliffordTUnitary);
}

#[test]
fn conformance_rotation_unitary_agrees_across_backends() {
    check_deterministic(Family::RotationUnitary);
}

#[test]
fn conformance_separable_agrees_across_backends() {
    check_deterministic(Family::Separable);
}

#[test]
fn conformance_forced_trajectory_agrees_across_backends() {
    check_deterministic(Family::ForcedTrajectory);
}

#[test]
fn conformance_decomposable_agrees_across_backends() {
    check_deterministic(Family::Decomposable);
}

#[test]
fn conformance_wide_entangled_agrees_across_backends() {
    check_deterministic(Family::WideEntangled);
}

#[test]
fn conformance_real_rotation_unitary_agrees_across_backends() {
    check_deterministic(Family::RealRotationUnitary);
}

#[test]
fn conformance_u1_subspace_unitary_agrees_across_backends() {
    check_deterministic(Family::U1SubspaceUnitary);
}

#[test]
fn conformance_subspace_plan_resolves_exact_above_statevector_cap() {
    for case in cases_in(Family::U1SubspaceUnitary) {
        let limits = subspace_limits(case.circuit.num_qubits);
        let observables = conformance_corpus::query_observables(case.circuit.num_qubits);
        let plan = sim::simulate(&case.circuit)
            .limits(limits)
            .require_exact()
            .plan(Query::Expectation(&observables))
            .unwrap();
        assert_eq!(
            plan.backend,
            ResolvedBackend::Statevector,
            "{}",
            case.name()
        );
        assert_eq!(plan.exactness, PlannedExactness::Exact, "{}", case.name());
        assert!(plan.would_fail.is_none(), "{}", case.name());
    }
}

#[test]
fn conformance_entangled_reset_branches_recombine_into_the_channel() {
    let participants = participants();
    let mut widest = 0;
    for case in cases_in(Family::EntangledReset) {
        assert!(
            case.profile.has_reset && case.profile.entangling,
            "{}the entangled-reset family must reset a qubit inside an entangled block",
            case.context()
        );
        widest = widest.max(assert_exact_mixture_case(&case, &participants));

        let oracle = exact_mixture(&case.circuit);

        let mut mpo = MpoBackend::new(CONFORMANCE_SEED, MPO_MAX_BOND);
        sim::run_on(&mut mpo, &case.circuit).unwrap();
        assert!(
            mpo.truncation_discarded() < MPS_TRUNCATION_TOLERANCE,
            "{}mpo discarded {:.3e} on entangled reset",
            case.context(),
            mpo.truncation_discarded()
        );
        let mpo_probs = mpo.probabilities().unwrap();
        for (i, (got, want)) in mpo_probs.iter().zip(&oracle).enumerate() {
            assert!(
                (got - want).abs() < PROB_EPS,
                "{}mpo reset channel prob[{i}]: {got} vs {want}",
                case.context()
            );
        }

        let mut spectral =
            SpectralDmState::new(case.circuit.num_qubits, spectral_dm_options()).unwrap();
        spectral.evolve(&case.circuit, None).unwrap();
        let report = spectral.report();
        assert!(
            report.discarded_trace < MPS_TRUNCATION_TOLERANCE,
            "{}spectral_dm discarded {:.3e} trace on entangled reset",
            case.context(),
            report.discarded_trace
        );
        let spectral_probs = spectral.probabilities().unwrap();
        for (i, (got, want)) in spectral_probs.iter().zip(&oracle).enumerate() {
            assert!(
                (got - want).abs() < PROB_EPS,
                "{}spectral_dm reset channel prob[{i}]: {got} vs {want}",
                case.context()
            );
        }
    }
    assert!(
        widest >= 2,
        "no entangled-reset case produced distinguishable branches, so the family never \
         exercised the trajectory split that separates the channel from a projection"
    );
}

#[test]
fn conformance_hyper_tableau_matches_stabilizer_on_clifford_branching_cases() {
    let families = [
        Family::ForcedTrajectory,
        Family::EntangledReset,
        Family::MidCircuitMeasure,
        Family::ConditionalBranch,
    ];
    for family in families {
        for case in cases_in(family) {
            assert!(case.profile.clifford_only, "{}", case.context());
            let mut circuit = case.circuit.clone();
            let base = circuit.num_classical_bits;
            circuit.num_classical_bits = base + circuit.num_qubits;
            for q in 0..circuit.num_qubits {
                circuit.add_measure(q, base + q);
            }
            let program = hyper_tableau_program(&circuit).unwrap();

            for num_shots in [64usize, 65] {
                let got = sim::simulate_program(&program)
                    .backend(BackendKind::Stabilizer)
                    .seed(CONFORMANCE_SEED)
                    .shots(num_shots)
                    .unwrap();
                let mut expected = Vec::with_capacity(num_shots);
                for shot in 0..num_shots {
                    let mut stab = StabilizerBackend::new(common::mix_seed(CONFORMANCE_SEED, shot));
                    sim::run_on(&mut stab, &circuit).unwrap();
                    expected.push(stab.classical_results().to_vec());
                }
                assert_eq!(
                    got.shots,
                    expected,
                    "{}hyper_tableau diverged from StabilizerBackend at shots={num_shots}",
                    case.context()
                );
            }
        }
    }
}

#[test]
fn conformance_mid_circuit_measurement_branches_recombine_into_the_channel() {
    let participants = participants();
    let mut widest = 0;
    for case in cases_in(Family::MidCircuitMeasure) {
        widest = widest.max(assert_exact_mixture_case(&case, &participants));
    }
    assert!(
        widest >= 2,
        "no mid-circuit measurement case produced distinguishable branches"
    );
}

#[test]
fn conformance_classical_conditioning_branches_agree_across_backends() {
    let participants = participants();
    for case in cases_in(Family::ConditionalBranch) {
        assert!(
            case.profile.has_conditional && case.profile.has_measure,
            "{}the conditional family must condition on a measured bit",
            case.context()
        );
        assert_sampled_mixture_case(&case, &participants);
    }
}

// Shot sampling on the backends that draw from their own representation, over
// the whole unitary corpus. Each participant is checked against its own
// probability vector, so a disagreement names the sampler rather than the
// evolution.
#[test]
fn conformance_native_sampling_matches_each_backend_distribution() {
    let participants = participants();
    for case in generated_cases() {
        assert_native_sampling(&case, &participants);
    }
}

// The query matrices are differential, so a unitary case that reaches fewer
// than two participants compares nothing while still reporting pass.
#[test]
fn conformance_query_matrix_compares_every_unitary_case() {
    let participants = participants();
    let mut unitary_cases = 0;
    for case in generated_cases() {
        if !case.profile.unitary() {
            continue;
        }
        unitary_cases += 1;
        let sampled: Vec<&str> = participants
            .iter()
            .filter(|participant| {
                participant
                    .sampling_eligibility(&case.profile)
                    .is_compared()
            })
            .map(|participant| participant.name)
            .collect();
        assert!(
            sampled.len() >= 2,
            "{}only {:?} reached the sampling matrix; shots need at least two participants",
            case.context(),
            sampled
        );
        let expected: Vec<&str> = participants
            .iter()
            .filter(|participant| {
                participant
                    .expectation_eligibility(&case.profile)
                    .is_compared()
            })
            .map(|participant| participant.name)
            .collect();
        assert!(
            expected.len() >= 2,
            "{}only {:?} reached the expectation matrix; observables need at least two participants",
            case.context(),
            expected
        );
    }
    assert!(
        unitary_cases > 0,
        "the corpus produced no unitary case, so the query matrices ran empty"
    );
}

#[test]
fn conformance_expectation_values_agree_where_the_matrix_exposes_them() {
    let participants = participants();
    for case in generated_cases() {
        assert_expectation_values(&case, &participants);
    }
}

#[test]
fn conformance_amplitudes_agree_where_the_matrix_exposes_them() {
    let participants = participants();
    for case in generated_cases() {
        assert_amplitudes(&case, &participants);
    }
}

#[test]
fn conformance_generator_is_reproducible_from_the_seed() {
    let first = generated_cases();
    let second = generated_cases();
    assert_eq!(first.len(), second.len());
    for (a, b) in first.iter().zip(&second) {
        assert_eq!(
            conformance_corpus::describe(&a.circuit),
            conformance_corpus::describe(&b.circuit),
            "case {} is not reproducible from seed {CONFORMANCE_SEED}",
            a.name()
        );
        assert_eq!(a.profile, b.profile, "profile drift on case {}", a.name());
    }
}

#[test]
fn conformance_corpus_covers_every_declared_shape() {
    let cases = generated_cases();
    for family in Family::ALL {
        assert!(
            cases.iter().any(|case| case.family == family),
            "family {} produced no cases",
            family.name()
        );
    }
    assert!(
        cases.iter().any(|case| case.profile.clifford_only),
        "no Clifford-only case"
    );
    assert!(
        cases.iter().any(|case| !case.profile.clifford_only),
        "no non-Clifford case"
    );
    assert!(
        cases.iter().any(|case| case.profile.has_measure),
        "no mid-circuit measurement case"
    );
    assert!(
        cases.iter().any(|case| case.profile.has_reset),
        "no reset case"
    );
    assert!(
        cases.iter().any(|case| case.profile.has_conditional),
        "no classical conditioning case"
    );
    assert!(
        cases.iter().any(|case| case.profile.decomposes),
        "no case reaches the subsystem-decomposition route"
    );
    assert!(
        cases
            .iter()
            .any(|case| case.family.regime() == Regime::ExactMixture
                && case.profile.has_reset
                && case.profile.entangling),
        "no generated case resets a qubit inside an entangled block"
    );
    assert!(
        cases
            .iter()
            .any(|case| case.profile.real_only && !case.profile.clifford_only),
        "no non-Clifford real-rotation case"
    );
    assert!(
        cases
            .iter()
            .any(|case| case.profile.real_only && case.profile.num_qubits >= 12),
        "no 12-qubit real-rotation case reaching 2q fusion"
    );
    assert!(
        cases.iter().any(|case| case.profile.u1_conserving),
        "no U(1)-conserving subspace case"
    );
    assert!(
        cases.iter().any(|case| case.profile.has_interaction_cycle),
        "no cyclic interaction graph case"
    );
    assert!(
        cases
            .iter()
            .any(|case| case.profile.entangling && !case.profile.has_interaction_cycle),
        "no acyclic entangling case"
    );
}

#[test]
fn conformance_skip_rules_are_explicit_and_pinned() {
    let ledger = conformance_corpus::skip_ledger();
    let fired: Vec<SkipReason> = ledger.keys().copied().collect();
    let expected: Vec<SkipReason> = {
        let mut sorted = EXPECTED_FIRING.to_vec();
        sorted.sort();
        sorted
    };
    assert_eq!(
        fired,
        expected,
        "the set of fired skip rules moved.\nledger: {ledger:?}\nmatrix:\n{}",
        conformance_corpus::matrix_report()
    );

    let dormant: BTreeMap<SkipReason, &str> = EXPECTED_DORMANT.iter().copied().collect();
    for reason in SkipReason::ALL {
        let in_expected = EXPECTED_FIRING.contains(&reason);
        let in_dormant = dormant.contains_key(&reason);
        assert!(
            in_expected != in_dormant,
            "skip rule `{}` must be listed as firing or as dormant with a reason, not both or \
             neither",
            reason.name()
        );
        if in_dormant {
            assert!(
                !ledger.contains_key(&reason),
                "skip rule `{}` was recorded dormant ({}) but fired {} time(s)",
                reason.name(),
                dormant[&reason],
                ledger[&reason]
            );
        }
    }
}

#[test]
fn conformance_every_case_has_an_anchor_or_a_quorum() {
    let participants = participants();
    for case in generated_cases() {
        let compared: Vec<&str> = participants
            .iter()
            .filter(|participant| participant.eligibility(&case.profile).is_compared())
            .map(|participant| participant.name)
            .collect();
        assert!(
            compared.len() >= 2,
            "{}only {:?} were compared; a differential check needs at least two",
            case.context(),
            compared
        );
        match case.family.anchor_policy() {
            AnchorPolicy::Required(anchor) => {
                let from_participant = participants.iter().any(|participant| {
                    participant.anchor == Some(anchor)
                        && participant.eligibility(&case.profile).is_compared()
                });
                let from_oracle =
                    anchor == Anchor::Channel && case.family.regime() == Regime::ExactMixture;
                assert!(
                    from_participant || from_oracle,
                    "{}declares the {anchor:?} anchor but nothing provides it",
                    case.context()
                );
            }
            AnchorPolicy::ConsensusOnly => assert!(
                compared.len() >= MIN_CONSENSUS_PARTICIPANTS,
                "{}has no independent anchor and only {} compared participants (minimum {})",
                case.context(),
                compared.len(),
                MIN_CONSENSUS_PARTICIPANTS
            ),
        }
    }
}
