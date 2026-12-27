//! Checks against references that share no code with the engine: a dense simulator on raw
//! X and Z masks, and the quotient worked out by listing every state the masks reach.

mod compiled;
mod linear;
mod numeric;
mod order;
mod rank;

use std::collections::BTreeSet;

use num_complex::Complex64;
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::flag::Flagged;
use super::frame::{Angle, Frame};
use super::numeric::{Bounds, propagate};
use super::plan::Stop;
use crate::backend::camps::prefix::SignedPauli;

/// `(x, z, angle)` of `exp(-i angle P / 2)` with `P` the Hermitian string.
type Gen = (u64, u64, f64);

fn parity(v: u64) -> bool {
    v.count_ones() & 1 == 1
}

fn pauli(x: u64, z: u64) -> SignedPauli {
    SignedPauli {
        x: vec![x],
        z: vec![z],
        phase4: 0,
    }
}

/// `P|psi>` for `P = i^|x & z| X^x Z^z`.
fn apply_pauli(x: u64, z: u64, psi: &[Complex64]) -> Vec<Complex64> {
    let phase = Complex64::i().powu((x & z).count_ones());
    let mut out = vec![Complex64::new(0.0, 0.0); psi.len()];
    for (f, amp) in psi.iter().enumerate() {
        let sign = if parity(z & f as u64) { -1.0 } else { 1.0 };
        out[f ^ x as usize] = phase * sign * amp;
    }
    out
}

/// `<0| U^dag P U |0>` for the rotations of `gens`, first gate first.
fn dense(n: usize, gens: &[Gen], (x, z): (u64, u64)) -> f64 {
    let mut psi = vec![Complex64::new(0.0, 0.0); 1 << n];
    psi[0] = Complex64::new(1.0, 0.0);
    for &(a, b, angle) in gens {
        let flipped = apply_pauli(a, b, &psi);
        let (s, c) = (angle / 2.0).sin_cos();
        for (amp, f) in psi.iter_mut().zip(flipped) {
            *amp = *amp * c - Complex64::i() * s * f;
        }
    }
    let applied = apply_pauli(x, z, &psi);
    let value: Complex64 = psi.iter().zip(applied).map(|(a, b)| a.conj() * b).sum();
    assert!(value.im.abs() < 1e-12, "a Hermitian expectation is real");
    value.re
}

fn random_gens(rng: &mut ChaCha8Rng, n: usize, m: usize) -> Vec<Gen> {
    let mask = (1u64 << n) - 1;
    (0..m)
        .map(|_| {
            let (x, z) = (rng.random::<u64>() & mask, rng.random::<u64>() & mask);
            (x, z, (rng.random::<f64>() - 0.5) * 8.0)
        })
        .collect()
}

fn constant_frame(n: usize, gens: &[Gen]) -> Frame {
    Frame::from_rotations(
        n,
        gens.iter()
            .map(|&(x, z, angle)| (pauli(x, z), Angle::Constant(angle))),
    )
}

/// Rotations of `frame`, last gate first.
fn backward(frame: &Frame) -> Vec<usize> {
    (0..frame.rotations.len()).rev().collect()
}

/// Propagate in circuit order over every rotation, light cone or not.
fn quotient(n: usize, gens: &[Gen], (x, z): (u64, u64), drop_odd: bool) -> (f64, usize) {
    let frame = constant_frame(n, gens);
    let Some(problem) = Flagged::new(&frame, &pauli(x, z), &backward(&frame)) else {
        return (0.0, 0);
    };
    let bounds = Bounds {
        max_terms: usize::MAX,
        max_visits: u64::MAX,
    };
    match propagate(&problem, &bounds, drop_odd) {
        Ok(done) => (done.mean, done.peak_terms),
        Err(Stop::Cap | Stop::Limit(_)) => unreachable!("the run has no bounds"),
    }
}

/// Every state the X masks of `gens` reach from zero.
fn span(gens: &[Gen]) -> Vec<u64> {
    let mut states = BTreeSet::from([0u64]);
    for &(a, _, _) in gens {
        let moved: Vec<u64> = states.iter().map(|f| f ^ a).collect();
        states.extend(moved);
    }
    states.into_iter().collect()
}

/// `(x, sign of z on every reachable state)`, or `None` when `x` leaves them.
fn key(states: &[u64], x: u64, z: u64) -> Option<(u64, Vec<bool>)> {
    states
        .binary_search(&x)
        .is_ok()
        .then(|| (x, states.iter().map(|&f| parity(z & f)).collect()))
}

fn seeded(seed: u64) -> ChaCha8Rng {
    ChaCha8Rng::seed_from_u64(seed)
}
