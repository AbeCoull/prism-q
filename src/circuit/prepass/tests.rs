use num_complex::Complex64;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

use crate::backend::Backend;
use crate::backend::density_matrix::DensityMatrixBackend;
use crate::backend::statevector::StatevectorBackend;
use crate::circuit::noise::{NoiseChannel, NoiseEvent, NoiseModel};
use crate::circuit::{Circuit, Instruction};
use crate::gates::{BatchRzzData, Gate};
use crate::pauli::{PauliAxis, PauliTerm};
use crate::sim::noise::apply_noise_event_dm;

use super::cone::{compact_expectation_query, compact_rdm_query, plan_clustered_expectations};
use super::peel::peel_trailing;

fn eval_sv_exact(circuit: &Circuit, obs: &[PauliTerm]) -> f64 {
    let mut sv = StatevectorBackend::new(42);
    sv.init(circuit.num_qubits, 0).unwrap();
    for inst in &circuit.instructions {
        sv.apply(inst).unwrap();
    }
    sv.pauli_expectations(&[obs.to_vec()]).unwrap()[0]
}

fn eval_dm_exact(circuit: &Circuit, noise: &NoiseModel, obs: &[PauliTerm]) -> f64 {
    let mut dm = DensityMatrixBackend::new(42);
    dm.init(circuit.num_qubits, 0).unwrap();
    for (idx, inst) in circuit.instructions.iter().enumerate() {
        match inst {
            Instruction::Gate { .. } | Instruction::Reset { .. } => dm.apply(inst).unwrap(),
            Instruction::Barrier { .. } => {}
            _ => panic!("unexpected instruction in DM oracle"),
        }
        if let Some(evs) = noise.after_gate.get(idx) {
            for ev in evs {
                apply_noise_event_dm(&mut dm, ev);
            }
        }
    }
    dm.pauli_expectations(&[obs.to_vec()]).unwrap()[0]
}

fn prep_nonclifford_2q() -> Circuit {
    let mut c = Circuit::new(2, 0);
    c.add_gate(Gate::Ry(0.73), &[0]);
    c.add_gate(Gate::Rx(1.19), &[1]);
    c.add_gate(Gate::Rz(0.41), &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Ry(0.57), &[0]);
    c.add_gate(Gate::Rz(0.89), &[1]);
    c
}

fn build_unpeeled(circuit: &Circuit, peeled_inst: &[bool]) -> Circuit {
    let mut out = Circuit::new(circuit.num_qubits, 0);
    for (idx, inst) in circuit.instructions.iter().enumerate() {
        if !peeled_inst[idx] {
            out.instructions.push(inst.clone());
        }
    }
    out
}

#[test]
fn clifford_conjugation_matches_statevector_all_gates() {
    let base = prep_nonclifford_2q();
    let cliffords_1q = [
        Gate::Id,
        Gate::X,
        Gate::Y,
        Gate::Z,
        Gate::H,
        Gate::S,
        Gate::Sdg,
        Gate::SX,
        Gate::SXdg,
    ];
    let cliffords_2q = [Gate::Swap, Gate::Cx, Gate::Cz];
    let axes = [
        None,
        Some(PauliAxis::Z),
        Some(PauliAxis::X),
        Some(PauliAxis::Y),
    ];

    let mut all_2q_obs: Vec<Vec<PauliTerm>> = Vec::new();
    for a0 in axes {
        for a1 in axes {
            if a0.is_none() && a1.is_none() {
                continue;
            }
            let mut ts = Vec::new();
            if let Some(ax) = a0 {
                ts.push(PauliTerm::new(0, ax));
            }
            if let Some(ax) = a1 {
                ts.push(PauliTerm::new(1, ax));
            }
            all_2q_obs.push(ts);
        }
    }

    for gate in &cliffords_1q {
        for q in [0, 1] {
            let mut c = base.clone();
            c.add_gate(gate.clone(), &[q]);
            for obs in &all_2q_obs {
                let expected = eval_sv_exact(&c, obs);
                let plan = peel_trailing(&c, None, std::slice::from_ref(obs))
                    .expect("trailing 1q Clifford must peel");
                assert!(plan.peeled_inst[c.instructions.len() - 1]);
                let rem = build_unpeeled(&c, &plan.peeled_inst);
                let (scale, ref conj) = plan.observables[0];
                let actual = scale * eval_sv_exact(&rem, conj);
                assert!(
                    (actual - expected).abs() < 1e-14,
                    "1q {gate:?} on q{q} obs {obs:?}: got {actual}, want {expected}"
                );
            }
        }
    }

    for gate in &cliffords_2q {
        for (a, b) in [(0, 1), (1, 0)] {
            let mut c = base.clone();
            c.add_gate(gate.clone(), &[a, b]);
            for obs in &all_2q_obs {
                let expected = eval_sv_exact(&c, obs);
                let plan = peel_trailing(&c, None, std::slice::from_ref(obs))
                    .expect("trailing 2q Clifford must peel");
                assert!(plan.peeled_inst[c.instructions.len() - 1]);
                let rem = build_unpeeled(&c, &plan.peeled_inst);
                let (scale, ref conj) = plan.observables[0];
                let actual = scale * eval_sv_exact(&rem, conj);
                assert!(
                    (actual - expected).abs() < 1e-14,
                    "2q {gate:?} on ({a},{b}) obs {obs:?}: got {actual}, want {expected}"
                );
            }
        }
    }
}

#[test]
fn commuting_diagonal_and_pauli_rot_peeled_cleanly() {
    let mut c = Circuit::new(4, 0);
    c.add_gate(Gate::Ry(0.6), &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Rz(0.7), &[0]);
    c.add_gate(Gate::P(0.3), &[1]);
    c.add_gate(Gate::Rzz(0.5), &[0, 1]);
    c.add_gate(
        Gate::BatchRzz(Box::new(BatchRzzData::new(vec![(0, 1, 0.2), (2, 3, 0.4)]))),
        &[0, 1, 2, 3],
    );
    c.add_pauli_rotation(0.35, &[PauliTerm::z(0), PauliTerm::z(1), PauliTerm::z(2)]);

    let obs_z = vec![vec![PauliTerm::z(0), PauliTerm::z(1)]];
    let plan = peel_trailing(&c, None, &obs_z).expect("all trailing Z-diagonals must peel");
    for idx in 2..c.instructions.len() {
        assert!(plan.peeled_inst[idx], "instruction {idx} should be peeled");
    }

    // X0 anticommutes with the trailing PauliRot(ZZZ), so it blocks q0,q1,q2.
    let obs_x = vec![vec![PauliTerm::x(0)]];
    assert!(peel_trailing(&c, None, &obs_x).is_none());
}

#[test]
fn peeling_folds_pauli_noise_and_stops_at_non_pauli_noise() {
    let mut c = prep_nonclifford_2q();
    c.add_gate(Gate::H, &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    let mut nm = NoiseModel::noiseless_for(&c);
    let last = c.instructions.len() - 1;
    nm.after_gate[last].push(NoiseEvent {
        channel: NoiseChannel::Pauli {
            px: 0.03,
            py: 0.02,
            pz: 0.05,
        },
        qubits: vec![0].into(),
    });
    nm.after_gate[last].push(NoiseEvent {
        channel: NoiseChannel::Depolarizing { p: 0.06 },
        qubits: vec![1].into(),
    });
    nm.after_gate[last].push(NoiseEvent {
        channel: NoiseChannel::PhaseDamping { gamma: 0.1 },
        qubits: vec![0].into(),
    });
    nm.after_gate[last].push(NoiseEvent {
        channel: NoiseChannel::TwoQubitDepolarizing { p: 0.04 },
        qubits: vec![0, 1].into(),
    });

    let obs = vec![vec![PauliTerm::x(0), PauliTerm::y(1)]];
    let expected = eval_dm_exact(&c, &nm, &obs[0]);
    let plan =
        peel_trailing(&c, Some(&nm), &obs).expect("trailing Pauli channels + Cliffords must peel");
    assert_eq!(plan.peeled_noise_events, 4);
    assert!(plan.peeled_inst[last]);
    let rem_c = build_unpeeled(&c, &plan.peeled_inst);
    let rem_nm = NoiseModel::noiseless_for(&rem_c);
    let (scale, ref mapped_obs) = plan.observables[0];
    let actual = scale * eval_dm_exact(&rem_c, &rem_nm, mapped_obs);
    assert!((actual - expected).abs() < 1e-14, "{actual} vs {expected}");

    // Attach AmplitudeDamping after the trailing CX: peeling must NOT peel past it.
    let mut nm_ad = NoiseModel::noiseless_for(&c);
    nm_ad.after_gate[last].push(NoiseEvent {
        channel: NoiseChannel::AmplitudeDamping { gamma: 0.15 },
        qubits: vec![1].into(),
    });
    let obs_z1 = vec![vec![PauliTerm::z(1)]];
    let expected_ad = eval_dm_exact(&c, &nm_ad, &obs_z1[0]);
    assert!(
        peel_trailing(&c, Some(&nm_ad), &obs_z1).is_none(),
        "AmplitudeDamping on q1 must block peeling the preceding CX(0,1)"
    );
    let mut c4 = Circuit::new(4, 0);
    for inst in &c.instructions {
        c4.instructions.push(inst.clone());
    }
    c4.add_gate(Gate::Ry(0.5), &[2]);
    c4.add_gate(Gate::Cx, &[2, 3]);
    let mut nm4 = NoiseModel::noiseless_for(&c4);
    nm4.after_gate[last].push(NoiseEvent {
        channel: NoiseChannel::AmplitudeDamping { gamma: 0.15 },
        qubits: vec![1].into(),
    });
    let comp4 = compact_expectation_query(&c4, Some(&nm4), &obs_z1, true).unwrap();
    assert_eq!(comp4.active_qubits, 2);
    let (sub_c, sub_nm) = comp4.subcircuit.unwrap();
    let (s4, ref m4) = comp4.observables[0];
    let actual_ad = s4 * eval_dm_exact(&sub_c, sub_nm.as_ref().unwrap(), m4);
    assert!((actual_ad - expected_ad).abs() < 1e-14);
}

#[test]
fn cone_handles_reset_kraus2q_and_unsupported_ops() {
    // Reset severs backward cone on qubit 0.
    let mut c = Circuit::new(4, 0);
    c.add_gate(Gate::Ry(0.8), &[0]);
    c.add_gate(Gate::Cx, &[0, 1]);
    c.add_gate(Gate::Cx, &[1, 2]);
    c.add_reset(0);
    c.add_gate(Gate::Ry(0.4), &[0]);
    let comp = compact_expectation_query(&c, None, &[vec![PauliTerm::z(0)]], true).unwrap();
    assert_eq!(comp.active_qubits, 1);

    // Kraus2q straddling (0, 3) pulls qubit 3 into qubit 0's cone.
    let mut c_k = Circuit::new(5, 0);
    c_k.add_gate(Gate::Ry(0.7), &[0]);
    c_k.add_gate(Gate::Ry(0.9), &[3]);
    c_k.add_gate(Gate::Cx, &[1, 2]);
    let mut nm_k = NoiseModel::noiseless_for(&c_k);
    let p = 0.2_f64;
    let s0 = (1.0 - p).sqrt();
    let s1 = p.sqrt();
    let mut k0 = [[Complex64::new(0.0, 0.0); 4]; 4];
    for (i, row) in k0.iter_mut().enumerate() {
        row[i] = Complex64::new(s0, 0.0);
    }
    let mut k1 = [[Complex64::new(0.0, 0.0); 4]; 4];
    k1[0][3] = Complex64::new(s1, 0.0);
    k1[1][2] = Complex64::new(s1, 0.0);
    k1[2][1] = Complex64::new(s1, 0.0);
    k1[3][0] = Complex64::new(s1, 0.0);
    nm_k.after_gate[1].push(NoiseEvent {
        channel: NoiseChannel::Kraus2q {
            kraus: vec![k0, k1],
        },
        qubits: vec![0, 3].into(),
    });
    let comp_k =
        compact_expectation_query(&c_k, Some(&nm_k), &[vec![PauliTerm::z(0)]], true).unwrap();
    assert_eq!(comp_k.active_qubits, 2);

    // Measure aborts compaction cleanly.
    let mut c_m = Circuit::new(4, 1);
    c_m.add_gate(Gate::Ry(0.5), &[0]);
    c_m.add_measure(0, 0);
    assert!(compact_expectation_query(&c_m, None, &[vec![PauliTerm::z(0)]], true).is_none());
    assert!(compact_rdm_query(&c_m, None, &[0]).is_none());

    // QftBlock inside cone aborts cleanly.
    let mut c_qft = Circuit::new(4, 0);
    c_qft.add_gate(Gate::Ry(0.5), &[0]);
    c_qft.add_gate(
        Gate::QftBlock {
            start: 0,
            num: 3,
            inverse: false,
            swaps: true,
            big_endian: false,
        },
        &[0, 1, 2],
    );
    assert!(compact_expectation_query(&c_qft, None, &[vec![PauliTerm::z(0)]], false).is_none());
}

#[test]
fn clustering_mid_register_probe_aborts_full_cone_brickwork() {
    let mut rng = StdRng::seed_from_u64(0xDEAD_BEEF);
    let n = 20;
    let mut c = Circuit::new(n, 0);
    for layer in 0..12 {
        for q in 0..n {
            c.add_gate(Gate::Ry(rng.random_range(0.1..2.0)), &[q]);
            c.add_gate(Gate::Rz(rng.random_range(0.1..2.0)), &[q]);
        }
        let start = layer % 2;
        let mut q = start;
        while q + 1 < n {
            c.add_gate(Gate::Cx, &[q, q + 1]);
            q += 2;
        }
    }
    let obs: Vec<Vec<PauliTerm>> = (0..n).map(|q| vec![PauliTerm::z(q)]).collect();
    assert!(
        plan_clustered_expectations(&c, None, &obs, 16, 26, true).is_none(),
        "full-cone 20q depth-12 brickwork must abort clustering"
    );
}
