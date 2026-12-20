//! Cross-backend matrix tests over the shared small-circuit corpus.

use crate::common;
use crate::{backend_matrix_fused_tests, backend_matrix_sv_tests};

use common::circuits::{
    BackendKind, CircuitCase, exact_small_cases, find_case, measurement_reset_region,
    parity_sibling_regions, product_separable_cases, real_hea_cases,
};
use common::{
    DM_EPS, FACTORED_EPS, MPS_EPS, PRODUCT_EPS, SEED, SPARSE_EPS, STAB_EPS, SV_EPS, TN_EPS,
};
use num_complex::Complex64;
use prism_q::backend::Backend;
use prism_q::backend::camps::CampsBackend;
use prism_q::backend::density_matrix::DensityMatrixBackend;
use prism_q::backend::factored::FactoredBackend;
use prism_q::backend::factored_stabilizer::FactoredStabilizerBackend;
use prism_q::backend::mpo::MpoBackend;
use prism_q::backend::mps::MpsBackend;
use prism_q::backend::product::ProductStateBackend;
use prism_q::backend::real_statevector::RealStatevectorBackend;
use prism_q::backend::sparse::SparseBackend;
use prism_q::backend::stabilizer::StabilizerBackend;
use prism_q::backend::statevector::StatevectorBackend;
use prism_q::backend::tensornetwork::TensorNetworkBackend;
use prism_q::backend::tn_bp::TensorNetworkBpBackend;
use prism_q::circuit::dynamic::{ClassicalExpr, DynamicProgramBuilder};
use prism_q::circuit::{Circuit, ClassicalCondition, Instruction, SmallVec};
use prism_q::engines::spectral_dm::{SpectralDmOptions, SpectralDmState};
use prism_q::gates::Gate;
use prism_q::sim::noise::{NoiseChannel, NoiseEvent, NoiseModel};
use prism_q::sim::{self, BackendKind as Kind};
use prism_q::{
    Exactness, Limits, PauliObservable, PauliTerm, PlannedExactness, Query, ResolvedBackend,
    simulate, simulate_program,
};

macro_rules! exact_backend_tests {
    ($suite:ident, $backend:expr, $constructor:expr, $eps:expr) => {
        $suite! {
            backend: $backend,
            constructor: $constructor,
            eps: $eps,
            cases: exact_small_cases(),
            coverage: corpus_is_complete,
            tests: {
                bell => "bell",
                ghz_3 => "ghz_3",
                ghz_4 => "ghz_4",
                ghz_5 => "ghz_5",
                qft_4 => "qft_4",
                qft_8 => "qft_8",
                random_4 => "random_4",
                random_8 => "random_8",
                hea_4 => "hea_4",
                real_hea_4 => "real_hea_4",
                real_hea_8 => "real_hea_8",
                qaoa_4 => "qaoa_4",
                qaoa_4_l3 => "qaoa_4_l3",
                qpe_4 => "qpe_4",
                qpe_8 => "qpe_8",
                cz_chain_8 => "cz_chain_8",
                w_state_4 => "w_state_4",
                single_qubit_rotations => "single_qubit_rotations",
                clifford_random_small => "clifford_random_small",
                sparse_basis_permutation => "sparse_basis_permutation",
            }
        }
    };
}

macro_rules! exact_backend {
    ($module:ident, $backend:expr, $constructor:expr, $eps:expr) => {
        mod $module {
            use super::*;

            exact_backend_tests!(backend_matrix_sv_tests, $backend, $constructor, $eps);
        }
    };
}

exact_backend!(
    sparse,
    BackendKind::Sparse,
    || SparseBackend::new(SEED),
    SPARSE_EPS
);
exact_backend!(mps, BackendKind::Mps, || MpsBackend::new(SEED, 64), MPS_EPS);
exact_backend!(
    camps,
    BackendKind::Camps,
    || CampsBackend::new(SEED, 64),
    MPS_EPS
);
exact_backend!(
    tensor_network,
    BackendKind::TensorNetwork,
    || TensorNetworkBackend::new(SEED),
    TN_EPS
);
exact_backend!(
    factored,
    BackendKind::Factored,
    || FactoredBackend::new(SEED),
    FACTORED_EPS
);

mod sparse_fused {
    use super::*;

    exact_backend_tests!(
        backend_matrix_fused_tests,
        BackendKind::Sparse,
        || SparseBackend::new(SEED),
        SPARSE_EPS
    );
}

mod camps_fused {
    use super::*;

    exact_backend_tests!(
        backend_matrix_fused_tests,
        BackendKind::Camps,
        || CampsBackend::new(SEED, 64),
        MPS_EPS
    );
}

macro_rules! mpo_backend_tests {
    ($suite:ident) => {
        $suite! {
            backend: BackendKind::Mpo,
            constructor: || MpoBackend::new(SEED, 16),
            eps: MPS_EPS,
            cases: exact_small_cases(),
            coverage: corpus_is_complete,
            tests: {
                bell => "bell",
                ghz_3 => "ghz_3",
                ghz_4 => "ghz_4",
                ghz_5 => "ghz_5",
                qft_4 => "qft_4",
                random_4 => "random_4",
                hea_4 => "hea_4",
                real_hea_4 => "real_hea_4",
                qaoa_4 => "qaoa_4",
                qaoa_4_l3 => "qaoa_4_l3",
                qpe_4 => "qpe_4",
                w_state_4 => "w_state_4",
                single_qubit_rotations => "single_qubit_rotations",
                sparse_basis_permutation => "sparse_basis_permutation",
            }
        }
    };
}

mod mpo {
    use super::*;

    mpo_backend_tests!(backend_matrix_sv_tests);
}

mod mpo_fused {
    use super::*;

    mpo_backend_tests!(backend_matrix_fused_tests);
}

macro_rules! tn_bp_backend_tests {
    ($suite:ident) => {
        $suite! {
            backend: BackendKind::TensorNetworkBp,
            constructor: || TensorNetworkBpBackend::new(SEED, 64),
            eps: MPS_EPS,
            cases: exact_small_cases(),
            coverage: corpus_is_complete,
            tests: {
                bell => "bell",
                ghz_3 => "ghz_3",
                ghz_4 => "ghz_4",
                ghz_5 => "ghz_5",
                random_4 => "random_4",
                random_8 => "random_8",
                hea_4 => "hea_4",
                real_hea_4 => "real_hea_4",
                real_hea_8 => "real_hea_8",
                qaoa_4 => "qaoa_4",
                qaoa_4_l3 => "qaoa_4_l3",
                cz_chain_8 => "cz_chain_8",
                w_state_4 => "w_state_4",
                single_qubit_rotations => "single_qubit_rotations",
                clifford_random_small => "clifford_random_small",
                sparse_basis_permutation => "sparse_basis_permutation",
            }
        }
    };
}

mod tn_bp {
    use super::*;

    tn_bp_backend_tests!(backend_matrix_sv_tests);
}

mod tn_bp_fused {
    use super::*;

    tn_bp_backend_tests!(backend_matrix_fused_tests);
}

backend_matrix_sv_tests! {
    backend: BackendKind::Stabilizer,
    constructor: || StabilizerBackend::new(SEED),
    eps: STAB_EPS,
    cases: exact_small_cases(),
    coverage: matrix_stabilizer_corpus_is_complete,
    tests: {
        matrix_stabilizer_bell_matches_statevector => "bell",
        matrix_stabilizer_ghz_3_matches_statevector => "ghz_3",
        matrix_stabilizer_ghz_4_matches_statevector => "ghz_4",
        matrix_stabilizer_ghz_5_matches_statevector => "ghz_5",
        matrix_stabilizer_clifford_random_small_matches_statevector => "clifford_random_small",
        matrix_stabilizer_basis_permutation_matches_statevector => "sparse_basis_permutation",
    }
}

backend_matrix_sv_tests! {
    backend: BackendKind::Product,
    constructor: || ProductStateBackend::new(SEED),
    eps: PRODUCT_EPS,
    cases: product_separable_cases(),
    coverage: matrix_product_corpus_is_complete,
    tests: {
        matrix_product_single_qubit_rotations_4q_matches_statevector => "single_qubit_rotations_4q",
        matrix_product_single_qubit_rotations_8q_matches_statevector => "single_qubit_rotations_8q",
        matrix_product_single_qubit_rotations_12q_matches_statevector => "single_qubit_rotations_12q",
        matrix_product_single_qubit_rotations_16q_matches_statevector => "single_qubit_rotations_16q",
    }
}

backend_matrix_fused_tests! {
    backend: BackendKind::Product,
    constructor: || ProductStateBackend::new(SEED),
    eps: PRODUCT_EPS,
    cases: product_separable_cases(),
    coverage: matrix_product_fused_corpus_is_complete,
    tests: {
        matrix_product_single_qubit_rotations_4q_fused_matches_unfused => "single_qubit_rotations_4q",
        matrix_product_single_qubit_rotations_8q_fused_matches_unfused => "single_qubit_rotations_8q",
        matrix_product_single_qubit_rotations_12q_fused_matches_unfused => "single_qubit_rotations_12q",
        matrix_product_single_qubit_rotations_16q_fused_matches_unfused => "single_qubit_rotations_16q",
    }
}

backend_matrix_sv_tests! {
    backend: BackendKind::RealStatevector,
    constructor: || RealStatevectorBackend::new(SEED),
    eps: SV_EPS,
    cases: exact_small_cases(),
    coverage: matrix_real_statevector_corpus_is_complete,
    tests: {
        matrix_real_statevector_bell_matches_statevector => "bell",
        matrix_real_statevector_ghz_3_matches_statevector => "ghz_3",
        matrix_real_statevector_ghz_4_matches_statevector => "ghz_4",
        matrix_real_statevector_ghz_5_matches_statevector => "ghz_5",
        matrix_real_statevector_real_hea_4_matches_statevector => "real_hea_4",
        matrix_real_statevector_real_hea_8_matches_statevector => "real_hea_8",
        matrix_real_statevector_w_state_4_matches_statevector => "w_state_4",
        matrix_real_statevector_basis_permutation_matches_statevector => "sparse_basis_permutation",
    }
}

backend_matrix_fused_tests! {
    backend: BackendKind::RealStatevector,
    constructor: || RealStatevectorBackend::new(SEED),
    eps: SV_EPS,
    cases: exact_small_cases(),
    coverage: matrix_real_statevector_fused_corpus_is_complete,
    tests: {
        matrix_real_statevector_bell_fused_matches_unfused => "bell",
        matrix_real_statevector_ghz_3_fused_matches_unfused => "ghz_3",
        matrix_real_statevector_ghz_4_fused_matches_unfused => "ghz_4",
        matrix_real_statevector_ghz_5_fused_matches_unfused => "ghz_5",
        matrix_real_statevector_real_hea_4_fused_matches_unfused => "real_hea_4",
        matrix_real_statevector_real_hea_8_fused_matches_unfused => "real_hea_8",
        matrix_real_statevector_w_state_4_fused_matches_unfused => "w_state_4",
        matrix_real_statevector_basis_permutation_fused_matches_unfused => "sparse_basis_permutation",
    }
}

backend_matrix_sv_tests! {
    backend: BackendKind::RealStatevector,
    constructor: || RealStatevectorBackend::new(SEED),
    eps: SV_EPS,
    cases: real_hea_cases(),
    coverage: matrix_real_statevector_hea_corpus_is_complete,
    tests: {
        matrix_real_statevector_hea_4_matches_statevector => "real_hea_4",
        matrix_real_statevector_hea_8_matches_statevector => "real_hea_8",
        matrix_real_statevector_hea_12_matches_statevector => "real_hea_12",
        matrix_real_statevector_hea_14_matches_statevector => "real_hea_14",
    }
}

backend_matrix_fused_tests! {
    backend: BackendKind::RealStatevector,
    constructor: || RealStatevectorBackend::new(SEED),
    eps: SV_EPS,
    cases: real_hea_cases(),
    coverage: matrix_real_statevector_hea_fused_corpus_is_complete,
    tests: {
        matrix_real_statevector_hea_4_fused_matches_unfused => "real_hea_4",
        matrix_real_statevector_hea_8_fused_matches_unfused => "real_hea_8",
        matrix_real_statevector_hea_12_fused_matches_unfused => "real_hea_12",
        matrix_real_statevector_hea_14_fused_matches_unfused => "real_hea_14",
    }
}

fn run_on_new<B: Backend>(mut backend: B, circuit: &Circuit) -> B {
    sim::run_on(&mut backend, circuit).unwrap();
    backend
}

/// Include contiguous cuts and a scattered subsystem.
fn entropy_cuts(n: usize) -> Vec<Vec<usize>> {
    let mut cuts: Vec<Vec<usize>> = (1..n).map(|cut| (0..cut).collect()).collect();
    if n >= 4 {
        cuts.push((0..n).step_by(2).collect());
    }
    cuts
}

fn rdm_subsystems(n: usize) -> Vec<Vec<usize>> {
    let mut sets: Vec<Vec<usize>> = (1..=3.min(n)).map(|k| (0..k).collect()).collect();
    if n >= 4 {
        sets.push(vec![3, 1]);
    }
    sets
}

fn assert_entries(actual: &[Complex64], expected: &[Complex64], eps: f64, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).norm() < eps,
            "{label}: entry {i} reads {a} against {e}"
        );
    }
}

fn assert_diagnostics_match_statevector<B: Backend>(backend: &mut B, case: CircuitCase, eps: f64) {
    let circuit = case.circuit();
    let n = circuit.num_qubits;
    let mut sv = run_on_new(StatevectorBackend::new(SEED), &circuit);
    let name = case.name;
    for subsystem in entropy_cuts(n) {
        let want = sv.entanglement_entropy(&subsystem).unwrap();
        let got = backend.entanglement_entropy(&subsystem).unwrap();
        assert!(
            (got - want).abs() < eps,
            "{name}: entropy on {subsystem:?} reads {got} against {want}"
        );
    }
    for subsystem in rdm_subsystems(n) {
        let want = sv.reduced_density_matrix(&subsystem).unwrap();
        let got = backend.reduced_density_matrix(&subsystem).unwrap();
        assert_entries(
            &got,
            &want,
            eps,
            &format!("{name}: reduced density matrix on {subsystem:?}"),
        );
    }
}

// Tableau diagnostics provide an independent check against dense partial traces.
#[test]
fn matrix_stabilizer_diagnostics_match_the_statevector() {
    for case in exact_small_cases() {
        if !case.support(BackendKind::Stabilizer).is_supported() {
            continue;
        }
        let mut backend = run_on_new(StabilizerBackend::new(SEED), &case.circuit());
        assert_diagnostics_match_statevector(&mut backend, case, STAB_EPS);
    }
}

// Cuts across clusters exercise entropy addition and marginal tensor products.
#[test]
fn matrix_factored_stabilizer_diagnostics_match_the_statevector() {
    for case in exact_small_cases() {
        if !case.support(BackendKind::Stabilizer).is_supported() {
            continue;
        }
        let mut backend = run_on_new(FactoredStabilizerBackend::new(SEED), &case.circuit());
        assert_diagnostics_match_statevector(&mut backend, case, STAB_EPS);
    }
}

#[test]
fn matrix_real_statevector_contracts_match_the_statevector() {
    let mut cases: Vec<CircuitCase> = exact_small_cases()
        .into_iter()
        .filter(|case| case.support(BackendKind::RealStatevector).is_supported())
        .collect();
    for case in real_hea_cases() {
        if !cases.iter().any(|existing| existing.name == case.name) {
            cases.push(case);
        }
    }

    for case in cases {
        let circuit = case.circuit();
        let n = circuit.num_qubits;
        let name = case.name;
        let sv = run_on_new(StatevectorBackend::new(SEED), &circuit);
        let mut real = run_on_new(RealStatevectorBackend::new(SEED), &circuit);

        assert_entries(
            &real.export_statevector().unwrap(),
            &sv.export_statevector().unwrap(),
            SV_EPS,
            &format!("{name}: export_statevector"),
        );

        for q in 0..n {
            let want = sv.reduced_density_matrix_1q(q).unwrap();
            let got = real.reduced_density_matrix_1q(q).unwrap();
            assert_entries(
                got.as_flattened(),
                want.as_flattened(),
                SV_EPS,
                &format!("{name}: reduced_density_matrix_1q({q})"),
            );
        }

        let obs = vec![
            vec![PauliTerm::z(0)],
            vec![PauliTerm::x(0), PauliTerm::z(n - 1)],
            vec![PauliTerm::y(0), PauliTerm::y(n - 1)],
        ];
        let want_exp = sv.pauli_expectations(&obs).unwrap();
        let got_exp = real.pauli_expectations(&obs).unwrap();
        for (i, (g, w)) in got_exp.iter().zip(&want_exp).enumerate() {
            assert!(
                (g - w).abs() < SV_EPS,
                "{name}: pauli_expectations[{i}] reads {g} against {w}"
            );
        }

        let auto_exp = simulate(&circuit)
            .seed(SEED)
            .expectation_values(&obs)
            .unwrap();
        for (i, (g, w)) in auto_exp.iter().zip(&want_exp).enumerate() {
            assert!(
                (g - w).abs() < SV_EPS,
                "{name}: auto expectation_values[{i}] reads {g} against {w}"
            );
        }

        let sv_probs = sv.probabilities().unwrap();
        let samples = real.sample_basis_states(256, SEED).unwrap();
        for shot in 0..samples.num_shots() {
            let idx: usize = (0..n)
                .filter(|&q| samples.bit(shot, q))
                .map(|q| 1usize << q)
                .sum();
            assert!(
                sv_probs[idx] > 1e-12,
                "{name}: real_statevector sampled zero-weight basis state {idx}"
            );
        }

        let mut shifted = circuit.clone();
        shifted.add_gate(Gate::Z, &[0]);
        let sv_shifted = run_on_new(StatevectorBackend::new(SEED), &shifted);
        let real_shifted = run_on_new(RealStatevectorBackend::new(SEED), &shifted);
        let want_ov = sv.overlap_sq(&sv_shifted).unwrap();
        let got_ov = real.overlap_sq(&real_shifted).unwrap();
        assert!(
            (got_ov - want_ov).abs() < SV_EPS,
            "{name}: overlap_sq reads {got_ov} against {want_ov}"
        );
        let self_ov = real.overlap_sq(&sv).unwrap();
        assert!(
            (self_ov - 1.0).abs() < SV_EPS,
            "{name}: overlap_sq against statevector reads {self_ov}"
        );
    }
}

#[test]
fn matrix_mpo_diagnostics_match_the_statevector() {
    for case in exact_small_cases() {
        if !case.support(BackendKind::Mpo).is_supported() {
            continue;
        }
        let circuit = case.circuit();
        let n = circuit.num_qubits;
        let name = case.name;
        let mut sv = run_on_new(StatevectorBackend::new(SEED), &circuit);
        let mut mpo = run_on_new(MpoBackend::new(SEED, 16), &circuit);
        assert!(
            mpo.truncation_discarded() < 1e-12,
            "{name}: mpo discarded {:.3e}",
            mpo.truncation_discarded()
        );
        for subsystem in rdm_subsystems(n) {
            let want = sv.reduced_density_matrix(&subsystem).unwrap();
            let got = mpo.reduced_density_matrix(&subsystem).unwrap();
            assert_entries(
                &got,
                &want,
                MPS_EPS,
                &format!("{name}: mpo reduced density matrix on {subsystem:?}"),
            );
        }
        let obs = vec![
            vec![PauliTerm::z(0)],
            vec![PauliTerm::x(0), PauliTerm::z(n - 1)],
            vec![PauliTerm::y(0), PauliTerm::y(n - 1)],
        ];
        let want_exp = sv.pauli_expectations(&obs).unwrap();
        let got_exp = mpo.pauli_expectations(&obs).unwrap();
        for (i, (g, w)) in got_exp.iter().zip(&want_exp).enumerate() {
            assert!(
                (g - w).abs() < MPS_EPS,
                "{name}: mpo pauli_expectations[{i}] reads {g} against {w}"
            );
        }
    }
}

#[test]
fn matrix_tn_bp_diagnostics_match_the_statevector() {
    for case in exact_small_cases() {
        if !case.support(BackendKind::TensorNetworkBp).is_supported() {
            continue;
        }
        let circuit = case.circuit();
        let n = circuit.num_qubits;
        let name = case.name;
        let mut bp = run_on_new(TensorNetworkBpBackend::new(SEED, 64), &circuit);
        assert_eq!(
            bp.exactness(),
            Exactness::Exact,
            "{name}: acyclic tn_bp should be exact"
        );
        assert_diagnostics_match_statevector(&mut bp, case, MPS_EPS);

        let sv = run_on_new(StatevectorBackend::new(SEED), &circuit);
        let obs = vec![
            vec![PauliTerm::z(0)],
            vec![PauliTerm::x(0), PauliTerm::z(n - 1)],
            vec![PauliTerm::y(0), PauliTerm::y(n - 1)],
        ];
        let want_exp = sv.pauli_expectations(&obs).unwrap();
        let got_exp = bp.pauli_expectations(&obs).unwrap();
        for (i, (g, w)) in got_exp.iter().zip(&want_exp).enumerate() {
            assert!(
                (g - w).abs() < MPS_EPS,
                "{name}: tn_bp pauli_expectations[{i}] reads {g} against {w}"
            );
        }
    }

    // Non-trivial cyclic entanglement reports Approximate exactness while dense contraction matches.
    let mut cyclic = Circuit::new(4, 0);
    for q in 0..4 {
        cyclic.add_gate(Gate::Ry(0.4 + 0.3 * q as f64), &[q]);
    }
    for &(a, b) in &[(0, 1), (1, 2), (2, 3), (3, 0)] {
        cyclic.add_gate(Gate::Cx, &[a, b]);
    }
    for q in 0..4 {
        cyclic.add_gate(Gate::Ry(0.2 + 0.25 * q as f64), &[q]);
    }
    for &(a, b) in &[(0, 1), (1, 2), (2, 3), (3, 0)] {
        cyclic.add_gate(Gate::Cz, &[a, b]);
    }
    let bp_cyclic = run_on_new(TensorNetworkBpBackend::new(SEED, 64), &cyclic);
    assert!(
        matches!(
            bp_cyclic.exactness(),
            Exactness::Approximate {
                fidelity_lower_bound: None
            }
        ),
        "entangled 4-qubit ring must report approximate exactness on tn_bp"
    );
    common::assert_probs_close(
        &bp_cyclic.probabilities().unwrap(),
        &common::sv_reference_probs(&cyclic),
        MPS_EPS,
        "tn_bp cyclic ring dense contraction",
    );
}

fn terminal_kind(backend: BackendKind) -> Option<Kind> {
    match backend {
        BackendKind::Sparse => Some(Kind::Sparse),
        BackendKind::Mps => Some(Kind::Mps { max_bond_dim: 64 }),
        BackendKind::Camps => Some(Kind::Camps { max_bond_dim: 64 }),
        BackendKind::Mpo => None,
        BackendKind::TensorNetworkBp => Some(Kind::TensorNetworkBp { max_bond_dim: 64 }),
        BackendKind::TensorNetwork => Some(Kind::TensorNetwork),
        BackendKind::Factored => Some(Kind::Factored),
        BackendKind::Stabilizer => Some(Kind::Stabilizer),
        BackendKind::Product => Some(Kind::ProductState),
        BackendKind::RealStatevector => None,
    }
}

fn terminal_eps(backend: BackendKind) -> f64 {
    match backend {
        BackendKind::Sparse => SPARSE_EPS,
        BackendKind::Mps | BackendKind::Camps | BackendKind::Mpo | BackendKind::TensorNetworkBp => {
            MPS_EPS
        }
        BackendKind::TensorNetwork => TN_EPS,
        BackendKind::Factored => FACTORED_EPS,
        BackendKind::Stabilizer => STAB_EPS,
        BackendKind::Product => PRODUCT_EPS,
        BackendKind::RealStatevector => SV_EPS,
    }
}

fn overlap_through(
    left: Kind,
    left_circuit: &Circuit,
    right: Kind,
    right_circuit: &Circuit,
) -> f64 {
    simulate(left_circuit)
        .backend(left)
        .seed(SEED)
        .overlap(simulate(right_circuit).backend(right).seed(SEED))
        .unwrap()
        .fidelity
}

// A trailing Z makes overlap sensitive to phase errors on both query routes.
#[test]
fn matrix_overlap_agrees_with_the_statevector() {
    for case in exact_small_cases() {
        let circuit = case.circuit();
        let mut shifted = circuit.clone();
        shifted.add_gate(Gate::Z, &[0]);
        let name = case.name;
        let reference = overlap_through(Kind::Statevector, &circuit, Kind::Statevector, &shifted);
        for backend in [
            BackendKind::Sparse,
            BackendKind::Mps,
            BackendKind::Camps,
            BackendKind::TensorNetworkBp,
            BackendKind::TensorNetwork,
            BackendKind::Factored,
            BackendKind::Stabilizer,
            BackendKind::Product,
        ] {
            if !case.support(backend).is_supported() {
                continue;
            }
            let Some(kind) = terminal_kind(backend) else {
                continue;
            };
            let eps = terminal_eps(backend);
            let same = overlap_through(kind.clone(), &circuit, kind.clone(), &shifted);
            assert!(
                (same - reference).abs() < eps,
                "{name} on {}: pair overlap reads {same} against {reference}",
                backend.name()
            );
            let against_sv = overlap_through(kind, &circuit, Kind::Statevector, &circuit);
            assert!(
                (against_sv - 1.0).abs() < eps,
                "{name} on {}: overlap with its own statevector reads {against_sv}",
                backend.name()
            );
        }
    }
}

// Truncation discards norm; normalized self-overlap must remain one.
#[test]
fn matrix_truncated_mps_overlap_normalizes() {
    let circuit = find_case(exact_small_cases(), "random_8").circuit();
    let bounded = Kind::Mps { max_bond_dim: 2 };
    let fidelity = overlap_through(bounded.clone(), &circuit, bounded, &circuit);
    assert!((fidelity - 1.0).abs() < MPS_EPS, "fidelity {fidelity}");
}

#[test]
fn matrix_spectral_dm_matches_statevector_and_density_matrix() {
    for case in exact_small_cases() {
        let circuit = case.circuit();
        let n = circuit.num_qubits;
        let name = case.name;
        let sv = run_on_new(StatevectorBackend::new(SEED), &circuit);
        let sv_probs = sv.probabilities().unwrap();
        let obs = vec![
            vec![PauliTerm::z(0)],
            vec![PauliTerm::x(0), PauliTerm::z(n - 1)],
            vec![PauliTerm::y(0), PauliTerm::y(n - 1)],
        ];
        let sv_exp = sv.pauli_expectations(&obs).unwrap();

        for fuse_unitary_runs in [true, false] {
            let opts = SpectralDmOptions {
                max_rank: 32,
                eigen_cutoff: 0.0,
                fuse_unitary_runs,
            };
            let mut spectral = SpectralDmState::new(n, opts).unwrap();
            spectral.evolve(&circuit, None).unwrap();
            let report = spectral.report();
            assert_eq!(report.rank, 1, "{name}: pure unitary should stay rank 1");
            assert!(
                report.discarded_trace < 1e-12,
                "{name}: discarded trace {:.3e}",
                report.discarded_trace
            );
            assert!((report.trace - 1.0).abs() < SV_EPS, "{name}: trace");
            assert!((report.purity - 1.0).abs() < SV_EPS, "{name}: purity");
            common::assert_probs_close(
                &spectral.probabilities().unwrap(),
                &sv_probs,
                SV_EPS,
                &format!("{name}: spectral_dm fuse={fuse_unitary_runs}"),
            );
            let got_exp = spectral.pauli_expectations(&obs).unwrap();
            for (i, (g, w)) in got_exp.iter().zip(&sv_exp).enumerate() {
                assert!(
                    (g - w).abs() < SV_EPS,
                    "{name}: spectral_dm fuse={fuse_unitary_runs} exp[{i}] reads {g} against {w}"
                );
            }
            if n <= 4 && fuse_unitary_runs {
                let dm = run_on_new(DensityMatrixBackend::new(SEED), &circuit);
                assert_entries(
                    &spectral.export_density_matrix().unwrap(),
                    &dm.density_matrix().unwrap(),
                    DM_EPS.max(SV_EPS),
                    &format!("{name}: spectral_dm export_density_matrix"),
                );
            }
        }
    }

    // Mixed evolution with a reset channel and local depolarizing/damping noise.
    let mut mixed = find_case(exact_small_cases(), "real_hea_4").circuit();
    mixed.add_reset(1);
    mixed.add_gate(Gate::H, &[1]);
    mixed.add_gate(Gate::Cx, &[1, 2]);
    let mut noise = NoiseModel::uniform_depolarizing(&mixed, 0.0);
    noise.after_gate[0].push(NoiseEvent {
        channel: NoiseChannel::Depolarizing { p: 0.08 },
        qubits: SmallVec::from_slice(&[0]),
    });
    noise.after_gate[4].push(NoiseEvent {
        channel: NoiseChannel::AmplitudeDamping { gamma: 0.12 },
        qubits: SmallVec::from_slice(&[2]),
    });

    let mut spectral = SpectralDmState::new(
        mixed.num_qubits,
        SpectralDmOptions {
            max_rank: 64,
            eigen_cutoff: 0.0,
            fuse_unitary_runs: true,
        },
    )
    .unwrap();
    spectral.evolve(&mixed, Some(&noise)).unwrap();
    assert!(
        spectral.discarded_trace() < 1e-12,
        "mixed spectral_dm discarded {:.3e}",
        spectral.discarded_trace()
    );

    let dm_run = simulate(&mixed)
        .backend(Kind::DensityMatrix)
        .noise(&noise)
        .seed(SEED)
        .run()
        .unwrap();
    common::assert_probs_close(
        &spectral.probabilities().unwrap(),
        &dm_run.probabilities.unwrap().to_vec(),
        SV_EPS,
        "spectral_dm mixed noisy probabilities",
    );

    let obs = vec![
        vec![PauliTerm::z(0)],
        vec![PauliTerm::x(1), PauliTerm::z(2)],
        vec![PauliTerm::y(0), PauliTerm::y(3)],
    ];
    let dm_exp = simulate(&mixed)
        .backend(Kind::DensityMatrix)
        .noise(&noise)
        .seed(SEED)
        .expectation_values(&obs)
        .unwrap();
    let spectral_exp = spectral.pauli_expectations(&obs).unwrap();
    for (i, (g, w)) in spectral_exp.iter().zip(&dm_exp).enumerate() {
        assert!(
            (g - w).abs() < SV_EPS,
            "spectral_dm mixed exp[{i}] reads {g} against {w}"
        );
    }

    let observable = PauliObservable::from_terms([
        (0.5, Vec::new()),
        (1.2, vec![PauliTerm::z(0)]),
        (-0.7, vec![PauliTerm::x(1), PauliTerm::z(2)]),
    ])
    .unwrap();
    let dm_obs = simulate(&mixed)
        .backend(Kind::DensityMatrix)
        .noise(&noise)
        .seed(SEED)
        .observable_expectation(&observable)
        .unwrap();
    let spectral_obs = spectral.observable_expectation(&observable).unwrap();
    assert!(
        (spectral_obs - dm_obs.mean).abs() < SV_EPS,
        "spectral_dm observable_expectation reads {spectral_obs} against {}",
        dm_obs.mean
    );
}

#[test]
fn matrix_ptm_density_matrix_matches_complex_density_matrix_mpo_and_spectral() {
    let n = 8;
    let mut zero_state = vec![Complex64::new(0.0, 0.0); 1usize << n];
    zero_state[0] = Complex64::new(1.0, 0.0);

    // 1. Dense 8-qubit real HEA under local depolarizing and amplitude damping noise.
    let real8 = find_case(exact_small_cases(), "real_hea_8").circuit();
    let mut real_noise = NoiseModel::uniform_depolarizing(&real8, 0.02);
    real_noise.after_gate[0].push(NoiseEvent {
        channel: NoiseChannel::AmplitudeDamping { gamma: 0.05 },
        qubits: SmallVec::from_slice(&[0]),
    });

    // 2. Sparse noise 8-qubit circuit with Rzz + Reset so MPO and SpectralDm stay exact too.
    let mut sparse_mixed = Circuit::new(n, 0);
    sparse_mixed.add_gate(Gate::H, &[0]);
    for q in 0..n - 1 {
        sparse_mixed.add_gate(Gate::Cx, &[q, q + 1]);
    }
    sparse_mixed.add_gate(Gate::Rzz(0.45), &[2, 3]);
    sparse_mixed.add_reset(4);
    sparse_mixed.add_gate(Gate::Ry(0.6), &[4]);
    sparse_mixed.add_gate(Gate::Cx, &[4, 5]);
    let mut sparse_noise = NoiseModel::uniform_depolarizing(&sparse_mixed, 0.0);
    sparse_noise.after_gate[0].push(NoiseEvent {
        channel: NoiseChannel::Depolarizing { p: 0.06 },
        qubits: SmallVec::from_slice(&[0]),
    });
    sparse_noise.after_gate[sparse_mixed.instructions.len() - 1].push(NoiseEvent {
        channel: NoiseChannel::AmplitudeDamping { gamma: 0.1 },
        qubits: SmallVec::from_slice(&[5]),
    });

    let obs = vec![
        Vec::new(),
        vec![PauliTerm::z(0)],
        vec![PauliTerm::x(0), PauliTerm::z(7)],
        vec![PauliTerm::y(2), PauliTerm::y(5)],
    ];
    let observable = PauliObservable::from_terms([
        (0.25, Vec::new()),
        (0.8, vec![PauliTerm::z(0)]),
        (-0.6, vec![PauliTerm::z(2), PauliTerm::z(3)]),
        (0.4, vec![PauliTerm::x(4), PauliTerm::z(5)]),
    ])
    .unwrap();

    for (label, circuit, noise, check_mpo_spectral) in [
        ("real_hea_8_noisy", &real8, &real_noise, false),
        ("ghz8_reset_noisy", &sparse_mixed, &sparse_noise, true),
    ] {
        // Explicit initial_state bypasses PTM routing and forces complex DensityMatrixBackend.
        let ptm_probs = simulate(circuit)
            .backend(Kind::DensityMatrix)
            .noise(noise)
            .seed(SEED)
            .run()
            .unwrap()
            .probabilities
            .unwrap()
            .to_vec();
        let complex_probs = simulate(circuit)
            .backend(Kind::DensityMatrix)
            .initial_state(&zero_state)
            .noise(noise)
            .seed(SEED)
            .run()
            .unwrap()
            .probabilities
            .unwrap()
            .to_vec();
        common::assert_probs_close(&ptm_probs, &complex_probs, SV_EPS, label);

        let ptm_marg = simulate(circuit)
            .backend(Kind::DensityMatrix)
            .noise(noise)
            .seed(SEED)
            .marginals()
            .unwrap();
        let complex_marg = simulate(circuit)
            .backend(Kind::DensityMatrix)
            .initial_state(&zero_state)
            .noise(noise)
            .seed(SEED)
            .marginals()
            .unwrap();
        for (q, (&(p0, p1), &(w0, w1))) in ptm_marg
            .marginals
            .iter()
            .zip(&complex_marg.marginals)
            .enumerate()
        {
            assert!(
                (p0 - w0).abs() < SV_EPS && (p1 - w1).abs() < SV_EPS,
                "{label}: marginal[{q}] PTM ({p0}, {p1}) vs complex ({w0}, {w1})"
            );
        }

        let ptm_exp = simulate(circuit)
            .backend(Kind::DensityMatrix)
            .noise(noise)
            .seed(SEED)
            .expectation_values(&obs)
            .unwrap();
        let complex_exp = simulate(circuit)
            .backend(Kind::DensityMatrix)
            .initial_state(&zero_state)
            .noise(noise)
            .seed(SEED)
            .expectation_values(&obs)
            .unwrap();
        for (i, (g, w)) in ptm_exp.iter().zip(&complex_exp).enumerate() {
            assert!(
                (g - w).abs() < SV_EPS,
                "{label}: expectation[{i}] PTM {g} vs complex {w}"
            );
        }

        let ptm_obs = simulate(circuit)
            .backend(Kind::DensityMatrix)
            .noise(noise)
            .seed(SEED)
            .observable_expectation(&observable)
            .unwrap();
        let complex_obs = simulate(circuit)
            .backend(Kind::DensityMatrix)
            .initial_state(&zero_state)
            .noise(noise)
            .seed(SEED)
            .observable_expectation(&observable)
            .unwrap();
        assert!(
            (ptm_obs.mean - complex_obs.mean).abs() < SV_EPS,
            "{label}: observable mean PTM {} vs complex {}",
            ptm_obs.mean,
            complex_obs.mean
        );

        let ptm_var = simulate(circuit)
            .backend(Kind::DensityMatrix)
            .noise(noise)
            .seed(SEED)
            .observable_variance(&observable)
            .unwrap();
        let complex_var = simulate(circuit)
            .backend(Kind::DensityMatrix)
            .initial_state(&zero_state)
            .noise(noise)
            .seed(SEED)
            .observable_variance(&observable)
            .unwrap();
        assert!(
            (ptm_var.mean - complex_var.mean).abs() < SV_EPS
                && (ptm_var.variance - complex_var.variance).abs() < SV_EPS,
            "{label}: observable_variance PTM ({}, {}) vs complex ({}, {})",
            ptm_var.mean,
            ptm_var.variance,
            complex_var.mean,
            complex_var.variance
        );

        if check_mpo_spectral {
            let mpo_probs = simulate(circuit)
                .backend(Kind::Mpo { max_bond_dim: 16 })
                .noise(noise)
                .seed(SEED)
                .run()
                .unwrap()
                .probabilities
                .unwrap()
                .to_vec();
            common::assert_probs_close(&mpo_probs, &ptm_probs, MPS_EPS, "mpo vs ptm");

            let mpo_exp = simulate(circuit)
                .backend(Kind::Mpo { max_bond_dim: 16 })
                .noise(noise)
                .seed(SEED)
                .expectation_values(&obs)
                .unwrap();
            for (i, (g, w)) in mpo_exp.iter().zip(&ptm_exp).enumerate() {
                assert!(
                    (g - w).abs() < MPS_EPS,
                    "{label}: mpo expectation[{i}] {g} vs ptm {w}"
                );
            }

            let mut spectral = SpectralDmState::new(
                n,
                SpectralDmOptions {
                    max_rank: 32,
                    eigen_cutoff: 0.0,
                    fuse_unitary_runs: true,
                },
            )
            .unwrap();
            spectral.evolve(circuit, Some(noise)).unwrap();
            assert!(spectral.discarded_trace() < 1e-12);
            common::assert_probs_close(
                &spectral.probabilities().unwrap(),
                &ptm_probs,
                SV_EPS,
                "spectral_dm vs ptm",
            );
            let spectral_exp = spectral.pauli_expectations(&obs).unwrap();
            for (i, (g, w)) in spectral_exp.iter().zip(&ptm_exp).enumerate() {
                assert!(
                    (g - w).abs() < SV_EPS,
                    "{label}: spectral_dm expectation[{i}] {g} vs ptm {w}"
                );
            }
        }
    }
}

fn build_u1_single_sector_6q() -> Circuit {
    let mut c = Circuit::new(6, 0);
    c.add_gate(Gate::X, &[0]);
    c.add_gate(Gate::X, &[3]);
    for layer in 0..2 {
        for q in 0..6 {
            c.add_gate(Gate::Rz(0.3 + 0.17 * (q + layer) as f64), &[q]);
        }
        for q in 0..5 {
            let t = 0.25 + 0.11 * (q + layer) as f64;
            c.add_pauli_rotation(t, &[PauliTerm::x(q), PauliTerm::x(q + 1)]);
            c.add_pauli_rotation(t, &[PauliTerm::y(q), PauliTerm::y(q + 1)]);
            c.add_gate(Gate::Rzz(0.19 * (q + 1) as f64), &[q, q + 1]);
        }
    }
    c
}

fn build_u1_bipartite_8q() -> Circuit {
    let mut c = Circuit::new(8, 0);
    c.add_gate(Gate::X, &[0]);
    c.add_gate(Gate::X, &[4]);
    for layer in 0..2 {
        for q in 0..8 {
            c.add_gate(Gate::Rz(0.2 + 0.13 * (q + layer) as f64), &[q]);
        }
        for &(a, b) in &[(0, 1), (1, 2), (2, 3), (4, 5), (5, 6), (6, 7)] {
            let t = 0.31 + 0.07 * (a + layer) as f64;
            c.add_pauli_rotation(t, &[PauliTerm::x(a), PauliTerm::x(b)]);
            c.add_pauli_rotation(t, &[PauliTerm::y(a), PauliTerm::y(b)]);
        }
        for site in 0..4 {
            c.add_gate(Gate::Rzz(0.23 * (site + 1) as f64), &[site, site + 4]);
        }
    }
    c
}

#[test]
fn matrix_subspace_matches_statevector_across_terminals() {
    for (label, circuit) in [
        ("single_sector_6q", build_u1_single_sector_6q()),
        ("bipartite_8q", build_u1_bipartite_8q()),
    ] {
        let n = circuit.num_qubits;
        let limits = Limits::new().max_statevector_qubits(n - 2);
        let obs = vec![
            Vec::new(),
            vec![PauliTerm::z(0)],
            vec![PauliTerm::z(0), PauliTerm::z(n - 1)],
            vec![PauliTerm::x(0), PauliTerm::x(1)],
            vec![PauliTerm::y(0), PauliTerm::y(1)],
            vec![PauliTerm::x(0)],
        ];

        let plan = simulate(&circuit)
            .limits(limits)
            .require_exact()
            .plan(Query::Expectation(&obs))
            .unwrap();
        assert_eq!(
            plan.backend,
            ResolvedBackend::Statevector,
            "{label}: expected subspace statevector route, got {:?}",
            plan.backend
        );
        assert_eq!(
            plan.exactness,
            PlannedExactness::Exact,
            "{label}: expected exact subspace plan"
        );
        assert!(
            plan.would_fail.is_none(),
            "{label}: subspace plan must fit above the dense statevector cap"
        );
        let dense_plan = simulate(&circuit)
            .backend(Kind::Statevector)
            .limits(limits)
            .plan(Query::Expectation(&obs))
            .unwrap();
        assert!(
            dense_plan.would_fail.is_some(),
            "{label}: explicit dense statevector must exceed the cap so Auto proves subspace routing"
        );

        let sub_exp = simulate(&circuit)
            .limits(limits)
            .require_exact()
            .seed(SEED)
            .expectation_values(&obs)
            .unwrap();
        let sv_exp = simulate(&circuit)
            .backend(Kind::Statevector)
            .seed(SEED)
            .expectation_values(&obs)
            .unwrap();
        for (i, (g, w)) in sub_exp.iter().zip(&sv_exp).enumerate() {
            assert!(
                (g - w).abs() < SV_EPS,
                "{label}: subspace expectation[{i}] reads {g} against {w}"
            );
        }

        let sub_marg = simulate(&circuit)
            .limits(limits)
            .require_exact()
            .seed(SEED)
            .marginals()
            .unwrap();
        let sv_marg = simulate(&circuit)
            .backend(Kind::Statevector)
            .seed(SEED)
            .marginals()
            .unwrap();
        for (q, (&(p0, p1), &(w0, w1))) in sub_marg
            .marginals
            .iter()
            .zip(&sv_marg.marginals)
            .enumerate()
        {
            assert!(
                (p0 - w0).abs() < SV_EPS && (p1 - w1).abs() < SV_EPS,
                "{label}: marginal[{q}] subspace ({p0}, {p1}) vs sv ({w0}, {w1})"
            );
        }

        let preserving_obs = PauliObservable::from_terms([
            (0.4, Vec::new()),
            (1.1, vec![PauliTerm::z(0)]),
            (-0.5, vec![PauliTerm::x(0), PauliTerm::x(1)]),
            (-0.5, vec![PauliTerm::y(0), PauliTerm::y(1)]),
        ])
        .unwrap();
        let leaking_obs = PauliObservable::from_terms([
            (0.7, vec![PauliTerm::z(0)]),
            (0.9, vec![PauliTerm::x(0)]),
            (-0.6, vec![PauliTerm::x(1), PauliTerm::z(2)]),
        ])
        .unwrap();
        for (obs_label, observable) in [("preserving", &preserving_obs), ("leaking", &leaking_obs)]
        {
            let sub_mean = simulate(&circuit)
                .limits(limits)
                .require_exact()
                .seed(SEED)
                .observable_expectation(observable)
                .unwrap();
            let sv_mean = simulate(&circuit)
                .backend(Kind::Statevector)
                .seed(SEED)
                .observable_expectation(observable)
                .unwrap();
            assert!(
                (sub_mean.mean - sv_mean.mean).abs() < SV_EPS,
                "{label}/{obs_label}: observable_expectation reads {} against {}",
                sub_mean.mean,
                sv_mean.mean
            );

            let sub_var = simulate(&circuit)
                .limits(limits)
                .require_exact()
                .seed(SEED)
                .observable_variance(observable)
                .unwrap();
            let sv_var = simulate(&circuit)
                .backend(Kind::Statevector)
                .seed(SEED)
                .observable_variance(observable)
                .unwrap();
            assert!(
                (sub_var.mean - sv_var.mean).abs() < SV_EPS
                    && (sub_var.variance - sv_var.variance).abs() < SV_EPS,
                "{label}/{obs_label}: observable_variance ({}, {}) vs ({}, {})",
                sub_var.mean,
                sub_var.variance,
                sv_var.mean,
                sv_var.variance
            );
        }

        let mut measured = Circuit::new(n, n);
        measured.instructions = circuit.instructions.clone();
        for q in 0..n {
            measured.add_measure(q, q);
        }
        let sv_probs = common::sv_reference_probs(&circuit);
        let sub_shots = simulate(&measured)
            .limits(limits)
            .require_exact()
            .seed(SEED)
            .shots(2_000)
            .unwrap();
        assert_eq!(sub_shots.shots.len(), 2_000);
        for shot in &sub_shots.shots {
            let idx: usize = shot
                .iter()
                .enumerate()
                .filter(|&(_, &b)| b)
                .map(|(q, _)| 1usize << q)
                .sum();
            assert!(
                sv_probs[idx] > 1e-12,
                "{label}: subspace sampled zero-weight basis state {idx}"
            );
        }
        let sub_counts = simulate(&measured)
            .limits(limits)
            .require_exact()
            .seed(SEED)
            .sample_counts(2_000)
            .unwrap();
        let total: u64 = sub_counts.counts.values().sum();
        assert_eq!(total, 2_000, "{label}: sample_counts total");
        assert_eq!(
            sub_counts.counts,
            sub_shots.counts(),
            "{label}: counts parity"
        );
    }
}

#[test]
fn matrix_hyper_tableau_matches_stabilizer_on_circuit_and_program_routes() {
    // 1. Static circuits whose regions or non-Pauli conditionals route Stabilizer shots
    //    through the 64-shot predicated tableau engine (ShotRoute::PerShot).
    let mut dynamic_branch = Circuit::new(3, 3);
    dynamic_branch.add_gate(Gate::H, &[0]);
    dynamic_branch.add_gate(Gate::Cx, &[0, 1]);
    dynamic_branch.add_measure(0, 0);
    dynamic_branch.instructions.push(Instruction::Conditional {
        condition: ClassicalCondition::BitIsOne(0),
        gate: Gate::H,
        targets: SmallVec::from_slice(&[2]),
    });
    dynamic_branch.instructions.push(Instruction::Conditional {
        condition: ClassicalCondition::BitIsOne(0),
        gate: Gate::Cx,
        targets: SmallVec::from_slice(&[2, 1]),
    });
    dynamic_branch.add_reset(0);
    dynamic_branch.add_measure(1, 1);
    dynamic_branch.add_measure(2, 2);

    for (label, circuit) in [
        ("measurement_reset_region", measurement_reset_region()),
        ("parity_sibling_regions", parity_sibling_regions()),
        ("non_pauli_conditional", dynamic_branch),
    ] {
        for num_shots in [16usize, 17, 64, 65, 130] {
            let got = simulate(&circuit)
                .backend(Kind::Stabilizer)
                .seed(SEED)
                .shots(num_shots)
                .unwrap();
            let mut expected = Vec::with_capacity(num_shots);
            for shot in 0..num_shots {
                let mut stab = StabilizerBackend::new(common::mix_seed(SEED, shot));
                sim::run_on(&mut stab, &circuit).unwrap();
                expected.push(stab.classical_results().to_vec());
            }
            assert_eq!(
                got.shots, expected,
                "{label}: hyper_tableau circuit shots diverged from StabilizerBackend at {num_shots}"
            );
        }
    }

    // 2. DynamicProgram with runtime if/else control flow and a repeat until zero loop.
    let mut if_else = DynamicProgramBuilder::new(2, 2);
    if_else.add_gate(Gate::H, &[0]).add_measure(0, 0);
    if_else.begin_if(ClassicalExpr::Bit(0));
    if_else.add_gate(Gate::H, &[1]).add_gate(Gate::S, &[1]);
    if_else.begin_else().unwrap();
    if_else.add_gate(Gate::X, &[1]);
    if_else.end().unwrap();
    if_else.add_measure(1, 1);
    let if_else_program = if_else.build().unwrap();

    for num_shots in [16usize, 17, 64, 65, 130] {
        let got = simulate_program(&if_else_program)
            .backend(Kind::Stabilizer)
            .seed(SEED)
            .shots(num_shots)
            .unwrap();
        let mut expected = Vec::with_capacity(num_shots);
        for shot in 0..num_shots {
            let mut stab = StabilizerBackend::new(common::mix_seed(SEED, shot));
            stab.init(2, 2).unwrap();
            stab.apply(&Instruction::Gate {
                gate: Gate::H,
                targets: SmallVec::from_slice(&[0]),
            })
            .unwrap();
            stab.apply(&Instruction::Measure {
                qubit: 0,
                classical_bit: 0,
            })
            .unwrap();
            if stab.classical_results()[0] {
                stab.apply(&Instruction::Gate {
                    gate: Gate::H,
                    targets: SmallVec::from_slice(&[1]),
                })
                .unwrap();
                stab.apply(&Instruction::Gate {
                    gate: Gate::S,
                    targets: SmallVec::from_slice(&[1]),
                })
                .unwrap();
            } else {
                stab.apply(&Instruction::Gate {
                    gate: Gate::X,
                    targets: SmallVec::from_slice(&[1]),
                })
                .unwrap();
            }
            stab.apply(&Instruction::Measure {
                qubit: 1,
                classical_bit: 1,
            })
            .unwrap();
            expected.push(stab.classical_results().to_vec());
        }
        assert_eq!(
            got.shots, expected,
            "if_else dynamic program diverged from StabilizerBackend at {num_shots}"
        );
    }

    // Repeat until zero loop: every shot must terminate with bit 0 clear.
    let mut rus = DynamicProgramBuilder::new(2, 2);
    rus.add_gate(Gate::H, &[0]).add_measure(0, 0);
    rus.begin_while("retry", ClassicalExpr::Bit(0));
    rus.add_reset(0).add_gate(Gate::H, &[0]).add_measure(0, 0);
    rus.end().unwrap();
    rus.add_gate(Gate::X, &[1]).add_measure(1, 1);
    let rus_program = rus.build().unwrap();
    for num_shots in [16usize, 65] {
        let got = simulate_program(&rus_program)
            .backend(Kind::Stabilizer)
            .seed(SEED)
            .shots(num_shots)
            .unwrap();
        assert_eq!(got.shots.len(), num_shots);
        assert!(
            got.shots.iter().all(|s| !s[0] && s[1]),
            "repeat until zero hyper_tableau produced unexpected bits at {num_shots}"
        );
    }
}
