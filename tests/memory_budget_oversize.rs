//! Oversize guards for the backend memory-budget contract and the tensor-network
//! planned peak-intermediate cap with slicing off. Isolated in its own test
//! binary: it overrides `PRISM_MAX_SV_QUBITS`, `PRISM_MAX_DM_QUBITS`,
//! `PRISM_MAX_TN_PEAK_QUBITS`, and `PRISM_MAX_TN_SLICES`, which the cap helpers
//! cache per process. Every rejection is decided before the backend reserves
//! anything, so no test allocates an oversize state.

mod common;

use common::{SEED, caps};
use num_complex::Complex64;
use prism_q::backend::Backend;
use prism_q::backend::density_matrix::DensityMatrixBackend;
use prism_q::backend::tensornetwork::TensorNetworkBackend;
use prism_q::gates::Gate;
use prism_q::{
    BackendKind, Circuit, PauliTerm, PrismError, StatevectorBackend, circuits, run_on, simulate,
};

/// A density matrix of `n` qubits is a `2n`-qubit statevector, so the effective
/// density-matrix cap is half the statevector cap. `PRISM_MAX_DM_QUBITS` is set
/// deliberately above that bound here, which is the case where an override that
/// looks accepted has no room to be honored.
const SV_CAP: usize = 8;
const DM_CAP: usize = SV_CAP / 2;
const DM_OVERRIDE: usize = DM_CAP + 2;
const TN_PEAK_CAP: usize = 8;

fn small_caps() {
    caps::set_once(&[
        ("PRISM_MAX_SV_QUBITS", "8"),
        ("PRISM_MAX_DM_QUBITS", "6"),
        ("PRISM_MAX_TN_PEAK_QUBITS", "8"),
        ("PRISM_MAX_TN_SLICES", "1"),
    ]);
}

// The path a caller reaches by driving a backend directly instead of through
// dispatch, which is what the Python `state_vector()` terminal does. Before
// the cap moved into `init` this allocated unchecked and aborted the process.
#[test]
fn statevector_init_over_cap_returns_clean_error() {
    small_caps();
    let mut backend = StatevectorBackend::new(42);
    let err = run_on(&mut backend, &circuits::ghz_circuit(SV_CAP + 2)).unwrap_err();
    caps::assert_cap_rejection(err, "statevector");
}

#[test]
fn density_matrix_init_over_cap_returns_clean_error() {
    small_caps();
    let mut backend = DensityMatrixBackend::new(42);
    let err = backend.init(DM_CAP + 2, 0).unwrap_err();
    caps::assert_cap_rejection(err, "density_matrix");
}

#[test]
fn statevector_init_at_the_cap_still_runs() {
    small_caps();
    let mut backend = StatevectorBackend::new(42);
    run_on(&mut backend, &circuits::ghz_circuit(SV_CAP))
        .expect("a circuit at the cap must still run");
    let probs = backend.probabilities().unwrap();
    assert_eq!(probs.len(), 1 << SV_CAP);
    assert!(
        (probs[0] - 0.5).abs() < 1e-12 && (probs[(1 << SV_CAP) - 1] - 0.5).abs() < 1e-12,
        "GHZ at the cap should stay correct: {probs:?}"
    );
}

#[test]
fn density_matrix_init_at_the_cap_still_runs() {
    small_caps();
    let mut backend = DensityMatrixBackend::new(42);
    backend
        .init(DM_CAP, 0)
        .expect("a circuit at the cap must still run");
    assert_eq!(backend.num_qubits(), DM_CAP);
}

// Between the clamp and the override, dispatch used to accept a width that
// `init` then rejected, advising an override the caller had already set.
#[test]
fn density_matrix_override_above_the_clamp_is_rejected_identically_at_both_gates() {
    small_caps();
    for width in [DM_CAP + 1, DM_OVERRIDE + 1] {
        let dispatched = simulate(&circuits::ghz_circuit(width))
            .backend(BackendKind::DensityMatrix)
            .seed(42)
            .run()
            .expect_err("dispatch must reject a width the backend cannot allocate");
        let initialized = DensityMatrixBackend::new(42)
            .init(width, 0)
            .expect_err("init must reject the same width");

        for (gate, err) in [("dispatch", &dispatched), ("init", &initialized)] {
            match err {
                PrismError::ResourceLimit(data) => {
                    assert_eq!(
                        data.backend, "density_matrix",
                        "{gate} named the wrong backend"
                    );
                    let reason = err.to_string();
                    assert!(
                        reason.contains(&format!("exceeding the cap of {DM_CAP}")),
                        "{width}q {gate} must report the clamped cap, got {reason}"
                    );
                    assert!(
                        reason.contains("PRISM_MAX_DM_QUBITS and PRISM_MAX_SV_QUBITS"),
                        "{width}q {gate} must name both variables that bind, got {reason}"
                    );
                }
                other => panic!("{width}q {gate}: expected a clean cap error, got {other:?}"),
            }
        }
        assert_eq!(
            format!("{dispatched:?}"),
            format!("{initialized:?}"),
            "{width}q: dispatch and init must report the same cap rejection"
        );
    }
}

#[test]
fn unaddressable_qubit_count_is_rejected_before_the_shift() {
    small_caps();
    let mut backend = StatevectorBackend::new(42);
    let err = backend.init(usize::BITS as usize, 0).unwrap_err();
    match err {
        PrismError::ResourceLimit(data) => {
            let prism_q::ResourceLimit {
                required,
                limit,
                env_var,
                ..
            } = prism_q::ResourceLimit::clone(&data);
            assert_eq!(required, usize::BITS as u128);
            assert_eq!(limit, usize::BITS as u128 - 1);
            assert_eq!(env_var, None, "no variable raises the addressable width");
        }
        other => panic!("expected a clean addressability error, got {other:?}"),
    }
}

// A 30-qubit register with one 6-qubit MCU: no path here builds a 2^30
// vector, and any contraction touching the 12-leg MCU tensor plans an
// intermediate well past the pinned peak cap.
#[test]
fn doubled_contraction_over_the_peak_cap_errors_before_allocating() {
    small_caps();
    let n = 30;
    let mut circuit = Circuit::new(n, 0);
    for q in 0..n {
        circuit.add_gate(Gate::H, &[q]);
    }
    let x_mat = [
        [Complex64::new(0.0, 0.0), Complex64::new(1.0, 0.0)],
        [Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)],
    ];
    circuit.add_gate(Gate::mcu(x_mat, 5), &[0, 1, 2, 3, 4, 5]);

    let mut tn = TensorNetworkBackend::new(SEED);
    tn.init(n, 0).unwrap();
    tn.apply_instructions(&circuit.instructions).unwrap();

    let err = tn.pauli_expectations(&[vec![PauliTerm::z(0)]]).unwrap_err();
    let (operation, peak, limit) = caps::cap_fields(err, "tensornetwork");
    assert!(operation.contains("pauli expectation"), "{operation}");
    assert_eq!(limit, 1 << TN_PEAK_CAP);
    assert!(peak > limit, "planned peak {peak}");

    let err = tn.reduced_density_matrix_1q(0).unwrap_err();
    assert!(
        caps::cap_message(err, "tensornetwork").contains("reduced density matrix"),
        "the marginal path shares the guard"
    );
    let err = tn.reduced_density_matrix(&[0, 5]).unwrap_err();
    assert!(
        caps::cap_message(err, "tensornetwork").contains("reduced density matrix"),
        "the pair path shares the guard"
    );
}
