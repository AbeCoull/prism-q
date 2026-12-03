//! Tensor-network dense probability ceiling past `PRISM_MAX_PROB_QUBITS`.

use crate::common::{SEED, caps};
use crate::{PROB_CAP, small_prob_cap};
use prism_q::{BackendKind, circuits, simulate};

// The dispatch layer reads `BackendUnsupported` from a probability query as
// "no dense terminal" and reports `None`; the ceiling must not travel that way.
#[test]
fn explicit_probabilities_one_qubit_above_the_ceiling_name_the_cap() {
    small_prob_cap();
    let n = PROB_CAP + 1;
    let err = simulate(&circuits::ghz_circuit(n))
        .backend(BackendKind::TensorNetwork)
        .seed(SEED)
        .run()
        .unwrap_err();
    let reason = caps::cap_message(err, "tensornetwork");
    assert!(
        reason.contains(&format!("{n} qubits")) && reason.contains(&format!("cap of {PROB_CAP}")),
        "{reason}"
    );

    let at_cap = simulate(&circuits::ghz_circuit(PROB_CAP))
        .backend(BackendKind::TensorNetwork)
        .seed(SEED)
        .run()
        .unwrap();
    assert!(at_cap.probabilities.is_some());
}
