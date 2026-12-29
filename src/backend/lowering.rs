//! Circuit rewrites that match a stream to what a backend accepts.

use super::Backend;

/// Expand the gate forms `backend` has no native kernel for, `QftBlock` and
/// `PauliRot`, or on a backend with the `QftBlock` kernel fold expanded QFTs into
/// blocks. The stream stays borrowed when nothing changes.
pub(crate) fn expand_for_backend<'c>(
    backend: &dyn Backend,
    circuit: &'c crate::circuit::Circuit,
) -> std::borrow::Cow<'c, crate::circuit::Circuit> {
    use std::borrow::Cow;
    let caps = backend.capabilities();
    let expanded = if caps.qft_block {
        crate::circuit::recognize_qft_blocks(circuit)
    } else {
        crate::circuit::expand_qft_blocks(circuit)
    };
    if caps.pauli_rotation {
        return expanded;
    }
    match expanded {
        Cow::Borrowed(borrowed) => crate::circuit::expand_pauli_rotations(borrowed),
        Cow::Owned(owned) => {
            let rotations = crate::circuit::expand_pauli_rotations(&owned);
            if let Cow::Owned(expanded_rotations) = rotations {
                return Cow::Owned(expanded_rotations);
            }
            Cow::Owned(owned)
        }
    }
}

/// Fuse `circuit` against what `backend` accepts and how wide a buffer it
/// sweeps, the backend facts the pass pipeline is gated on.
pub(crate) fn fuse_for_backend<'a>(
    backend: &dyn Backend,
    circuit: &'a crate::circuit::Circuit,
) -> std::borrow::Cow<'a, crate::circuit::Circuit> {
    crate::circuit::fusion::fuse_circuit_for_backend(
        circuit,
        backend.capabilities().fused_gates,
        backend.fusion_state_qubits(circuit.num_qubits),
        backend.fusion_profile(circuit.num_qubits),
        backend.uses_statevector_batching(),
    )
}
