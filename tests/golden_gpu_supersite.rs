//! Device super-site engine against the statevector backend, the CPU super-site engine, and
//! the stabilizer backend. A missing device fails every test unless `PRISM_ALLOW_NO_GPU=1`
//! is set.

#![cfg(feature = "gpu")]

mod gpu_device;

use num_complex::Complex64;
use prism_q::circuit::Circuit;
use prism_q::engines::supersite::{SuperSiteOptions, SuperSiteState};
use prism_q::gates::Gate;
use prism_q::{BackendKind, PauliTerm, PrismError, ResourceKind, simulate};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

const SEED: u64 = 42;
const EPS: f64 = 1e-12;

/// Offsets of consecutive patches of the given sizes.
fn offsets(patches: &[usize]) -> Vec<usize> {
    patches
        .iter()
        .scan(0, |acc, &b| {
            let off = *acc;
            *acc += b;
            Some(off)
        })
        .collect()
}

/// Rotation and entangler brickwork inside each patch, with one or two gates per listed pair
/// of patches between the layers.
fn clustered(patches: &[usize], links: &[(usize, usize)], weak: bool, seed: u64) -> Circuit {
    let off = offsets(patches);
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut c = Circuit::new(patches.iter().sum(), 0);
    let mut layer = 0;
    let mut brickwork = |c: &mut Circuit, rng: &mut ChaCha8Rng| {
        for (p, &b) in patches.iter().enumerate() {
            for q in off[p]..off[p] + b {
                c.add_gate(Gate::Rx(rng.random_range(-1.5..1.5)), &[q]);
                c.add_gate(Gate::Rz(rng.random_range(-1.5..1.5)), &[q]);
            }
            for q in (off[p] + layer % 2..off[p] + b - 1).step_by(2) {
                c.add_gate(Gate::Cx, &[q, q + 1]);
                c.add_gate(Gate::Rzz(rng.random_range(-0.9..0.9)), &[q, q + 1]);
            }
        }
        layer += 1;
    };
    brickwork(&mut c, &mut rng);
    brickwork(&mut c, &mut rng);
    for &(pa, pb) in links {
        let qa = off[pa] + rng.random_range(0..patches[pa]);
        let qb = off[pb] + rng.random_range(0..patches[pb]);
        if weak {
            c.add_gate(Gate::Rzz(1e-5), &[qa, qb]);
        } else {
            c.add_gate(Gate::Cx, &[qa, qb]);
            c.add_gate(Gate::Rzz(rng.random_range(-0.8..0.8)), &[qb, qa]);
        }
        brickwork(&mut c, &mut rng);
    }
    c
}

fn random_pauli(n: usize, weight: usize, rng: &mut ChaCha8Rng) -> Vec<PauliTerm> {
    let mut qubits: Vec<usize> = (0..n).collect();
    (0..weight)
        .map(|_| {
            let q = qubits.swap_remove(rng.random_range(0..qubits.len()));
            match rng.random_range(0..3) {
                0 => PauliTerm::x(q),
                1 => PauliTerm::y(q),
                _ => PauliTerm::z(q),
            }
        })
        .collect()
}

fn max_deviation(a: &[Complex64], b: &[Complex64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).norm())
        .fold(0.0, f64::max)
}

fn options(max_bond_dim: usize) -> SuperSiteOptions {
    SuperSiteOptions::default()
        .with_max_bond_dim(max_bond_dim)
        .with_svd_epsilon(0.0)
}

#[test]
fn amplitudes_match_statevector_across_link_shapes() {
    let Some(ctx) = gpu_device::context() else {
        return;
    };
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    type Case = (&'static [usize], &'static [(usize, usize)], bool);
    let cases: [Case; 5] = [
        (&[8, 8], &[(0, 1), (1, 0), (0, 1)], false),
        (&[5, 5, 5], &[(0, 1), (1, 2), (0, 2), (2, 0)], false),
        (&[4, 3, 2, 6], &[(0, 3), (2, 1), (3, 0)], false),
        (&[13, 4], &[(0, 1), (1, 0), (0, 1)], false),
        (&[8, 8], &[(0, 1); 6], true),
    ];
    for (patches, links, weak) in cases {
        let circuit = clustered(patches, links, weak, SEED);
        let n = circuit.num_qubits;
        let exact = simulate(&circuit)
            .backend(BackendKind::Statevector)
            .seed(SEED)
            .state_vector()
            .unwrap();
        let mut state = SuperSiteState::new_with_gpu(patches, options(256), ctx.clone()).unwrap();
        state.apply_circuit(&circuit).unwrap();
        let err = max_deviation(&exact, &state.export_statevector().unwrap());
        assert!(err < EPS, "{patches:?} {links:?} weak={weak}: {err:.3e}");

        let norm = state.pauli_expectation(&[]).unwrap();
        assert!((norm - 1.0).abs() < EPS, "{patches:?}: norm {norm}");
        let observables: Vec<_> = (1..=4).map(|w| random_pauli(n, w, &mut rng)).collect();
        let want = simulate(&circuit)
            .backend(BackendKind::Statevector)
            .seed(SEED)
            .expectation_values(&observables)
            .unwrap();
        for (obs, want) in observables.iter().zip(want) {
            let got = state.pauli_expectation(obs).unwrap();
            assert!(
                (got - want).abs() < EPS,
                "{patches:?} {obs:?}: {got} {want}"
            );
        }
    }
}

#[test]
fn wide_state_matches_cpu_engine() {
    let Some(ctx) = gpu_device::context() else {
        return;
    };
    let patches = [12; 4];
    let circuit = clustered(
        &patches,
        &[(0, 1), (2, 3), (1, 2), (0, 2)],
        false,
        0xDEAD_BEEF,
    );
    let mut cpu = SuperSiteState::new(&patches, options(64)).unwrap();
    let mut gpu = SuperSiteState::new_with_gpu(&patches, options(64), ctx).unwrap();
    cpu.apply_circuit(&circuit).unwrap();
    gpu.apply_circuit(&circuit).unwrap();
    assert_eq!(gpu.report().truncation_discarded, 0.0);
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    for weight in 0..8 {
        let obs = random_pauli(48, weight, &mut rng);
        let (a, b) = (
            cpu.pauli_expectation(&obs).unwrap(),
            gpu.pauli_expectation(&obs).unwrap(),
        );
        assert!((a - b).abs() < EPS, "{obs:?}: cpu {a} gpu {b}");
    }
}

#[test]
fn truncation_respects_certified_fidelity() {
    let Some(ctx) = gpu_device::context() else {
        return;
    };
    let patches = [6, 6, 6];
    let links = [(0, 1), (1, 2), (0, 1), (1, 2), (0, 1), (1, 2)];
    let circuit = clustered(&patches, &links, false, SEED);
    let exact = simulate(&circuit)
        .backend(BackendKind::Statevector)
        .seed(SEED)
        .state_vector()
        .unwrap();
    let mut state = SuperSiteState::new_with_gpu(&patches, options(6), ctx).unwrap();
    state.apply_circuit(&circuit).unwrap();
    let report = state.report();
    assert!(report.peak_bond_dim <= 6 && report.truncation_discarded > 0.0);
    let approx = state.export_statevector().unwrap();
    let norm: f64 = approx.iter().map(|z| z.norm_sqr()).sum();
    let overlap: Complex64 = exact.iter().zip(&approx).map(|(a, b)| a.conj() * b).sum();
    let fidelity = overlap.norm_sqr() / norm;
    assert!(
        fidelity + EPS >= report.fidelity_lower_bound && fidelity < 1.0 - 1e-9,
        "fidelity {fidelity} bound {}",
        report.fidelity_lower_bound
    );
}

/// Pauli string `i^phase X^x Z^z`, one bit per qubit.
#[derive(Clone)]
struct Pauli {
    x: Vec<bool>,
    z: Vec<bool>,
    phase: u8,
}

impl Pauli {
    /// Conjugate by one Clifford gate: `P -> U P U^dagger`.
    fn conjugate(&mut self, gate: &Gate, t: &[usize]) {
        let q = t[0];
        match gate {
            Gate::H => {
                self.phase += 2 * u8::from(self.x[q] && self.z[q]);
                std::mem::swap(&mut self.x[q], &mut self.z[q]);
            }
            Gate::S => {
                self.phase += u8::from(self.x[q]);
                self.z[q] ^= self.x[q];
            }
            Gate::Cx => {
                let (x, z) = (self.x[q], self.z[t[1]]);
                self.x[t[1]] ^= x;
                self.z[q] ^= z;
            }
            other => unreachable!("{}", other.name()),
        }
        self.phase %= 4;
    }

    /// Sign and terms, reading `X Z = -i Y` on each qubit carrying both.
    fn terms(&self) -> (f64, Vec<PauliTerm>) {
        let mut phase = self.phase;
        let mut terms = Vec::new();
        for q in 0..self.x.len() {
            terms.extend(match (self.x[q], self.z[q]) {
                (true, true) => {
                    phase += 3;
                    Some(PauliTerm::y(q))
                }
                (true, false) => Some(PauliTerm::x(q)),
                (false, true) => Some(PauliTerm::z(q)),
                (false, false) => None,
            });
        }
        assert_eq!(phase % 2, 0, "a stabilizer is Hermitian");
        (if phase.is_multiple_of(4) { 1.0 } else { -1.0 }, terms)
    }
}

#[test]
fn eighty_qubit_clifford_matches_stabilizer() {
    let Some(ctx) = gpu_device::context() else {
        return;
    };
    let patches = [16; 5];
    let n = 80;
    let mut rng = ChaCha8Rng::seed_from_u64(SEED);
    let mut circuit = Circuit::new(n, 0);
    let mut generators: Vec<Pauli> = (0..n)
        .map(|q| Pauli {
            x: vec![false; n],
            z: (0..n).map(|i| i == q).collect(),
            phase: 0,
        })
        .collect();
    let mut add = |gate: Gate, targets: &[usize]| {
        for g in &mut generators {
            g.conjugate(&gate, targets);
        }
        circuit.add_gate(gate, targets);
    };
    for round in 0..16 {
        for p in 0..5 {
            for q in p * 16..(p + 1) * 16 {
                match rng.random_range(0..3) {
                    0 => add(Gate::H, &[q]),
                    1 => add(Gate::S, &[q]),
                    _ => {}
                }
            }
            for q in (p * 16 + round % 2..(p + 1) * 16 - 1).step_by(2) {
                add(Gate::Cx, &[q, q + 1]);
            }
        }
        let cut = round % 4;
        let a = cut * 16 + rng.random_range(0..16);
        let b = (cut + 1) * 16 + rng.random_range(0..16);
        let targets = if round % 8 < 4 { [a, b] } else { [b, a] };
        add(Gate::Cx, &targets);
    }

    let mut state = SuperSiteState::new_with_gpu(&patches, options(16), ctx).unwrap();
    state.apply_circuit(&circuit).unwrap();
    assert_eq!(state.report().num_qubits, n);
    assert!(state.report().peak_bond_dim > 4);
    assert!(state.report().truncation_discarded < 1e-28);

    let (signs, mut observables): (Vec<f64>, Vec<Vec<PauliTerm>>) =
        generators.iter().map(Pauli::terms).unzip();
    observables.extend((1..=16).map(|w| random_pauli(n, w, &mut rng)));
    let stabilizer = simulate(&circuit)
        .backend(BackendKind::Stabilizer)
        .seed(SEED)
        .expectation_values(&observables)
        .unwrap();
    for (i, (obs, want)) in observables.iter().zip(&stabilizer).enumerate() {
        if let Some(sign) = signs.get(i) {
            assert_eq!(sign, want, "generator {i}");
        }
        let got = state.pauli_expectation(obs).unwrap();
        assert!((got - want).abs() < EPS, "observable {i}: {got} vs {want}");
    }
    let spread = observables[..n].iter().filter(|obs| {
        let mut seen = [false; 5];
        obs.iter().for_each(|t| seen[t.qubit / 16] = true);
        seen.iter().filter(|&&s| s).count() >= 2
    });
    assert!(spread.count() > 10, "generators must cross patches");
}

#[test]
fn oversized_state_is_refused_before_it_changes() {
    let Some(ctx) = gpu_device::context() else {
        return;
    };
    let uncapped = options(256).with_max_memory_bytes(None);
    let vram = ctx.vram_bytes().unwrap();
    let device_limit = |err: PrismError| matches!(&err, PrismError::ResourceLimit(l) if l.resource == ResourceKind::DeviceBytes);
    let too_many = vec![24; vram / (16 << 24) + 1];
    let err = SuperSiteState::new_with_gpu(&too_many, uncapped, ctx.clone()).unwrap_err();
    assert!(device_limit(err));

    // A gate between the end patches grows every middle patch fourfold, so a state at a
    // quarter of the card is refused without crowding other processes off the device.
    let patches = vec![24; ctx.vram_available().unwrap() / (20 << 24) + 1];
    let last = 24 * (patches.len() - 1);
    let mut state = SuperSiteState::new_with_gpu(&patches, uncapped, ctx).unwrap();
    let mut bell = Circuit::new(last + 24, 0);
    bell.add_gate(Gate::H, &[0]);
    bell.add_gate(Gate::Cx, &[0, 1]);
    state.apply_circuit(&bell).unwrap();
    let mut link = Circuit::new(last + 24, 0);
    link.add_gate(Gate::Cx, &[0, last]);
    assert!(device_limit(state.apply_circuit(&link).unwrap_err()));
    assert_eq!(state.report().peak_bond_dim, 1);
    for (a, b) in [(0, 1), (24, last)] {
        let zz = [PauliTerm::z(a), PauliTerm::z(b)];
        assert!((state.pauli_expectation(&zz).unwrap() - 1.0).abs() < EPS);
    }
    assert!(state.pauli_expectation(&[PauliTerm::z(0)]).unwrap().abs() < EPS);
}

#[test]
fn partitions_the_device_cannot_hold_are_rejected() {
    let Some(ctx) = gpu_device::context() else {
        return;
    };
    let err = SuperSiteState::new_with_gpu(&[4, 1], options(4), ctx).unwrap_err();
    assert!(matches!(err, PrismError::InvalidParameter { .. }));
}
