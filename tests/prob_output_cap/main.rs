//! Queries past dense probability and export caps pinned through
//! `PRISM_MAX_PROB_QUBITS` and `PRISM_MAX_EXPORT_QUBITS`. Both caps are cached
//! per process, so every module here shares this binary and its one override.

#[path = "../common/mod.rs"]
mod common;

#[cfg(feature = "distributed")]
mod distributed;
mod export;
mod marginals;
mod statevector;
mod tensornetwork_prob;
mod tensornetwork_sample;

const PROB_CAP: usize = 4;

fn small_prob_cap() {
    common::caps::set_once(&[
        ("PRISM_MAX_PROB_QUBITS", "4"),
        ("PRISM_MAX_EXPORT_QUBITS", "4"),
    ]);
}
