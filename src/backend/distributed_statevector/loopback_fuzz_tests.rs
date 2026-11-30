//! Seeded 2-rank thread-loopback differential tests across `Run`, `Marginals`,
//! `Expectation`, `ReducedDensityMatrix`, `Shots`, and `Counts`.

use std::f64::consts::PI;

use num_complex::Complex64;
use smallvec::SmallVec;

use crate::circuit::Circuit;
use crate::distributed::loopback::run_ranks;
use crate::gates::Gate;
use crate::sim::{BackendKind, Query, ResolvedBackend, simulate};
use crate::{ClassicalCondition, Instruction, PauliAxis, PauliTerm};

const SEED: u64 = 42;

struct SplitMix(u64);

impl SplitMix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn angle(&mut self) -> f64 {
        let raw = (self.next() & 0xFFFF) as f64;
        (raw / 65536.0) * 4.0 * PI - 2.0 * PI
    }

    fn distinct(&mut self, n: usize, k: usize) -> Vec<usize> {
        let mut out = Vec::with_capacity(k);
        while out.len() < k {
            let q = self.below(n);
            if !out.contains(&q) {
                out.push(q);
            }
        }
        out
    }

    fn u3(&mut self) -> [[Complex64; 2]; 2] {
        let (t, p, l) = (self.angle(), self.angle(), self.angle());
        let (s, c) = (t / 2.0).sin_cos();
        [
            [Complex64::new(c, 0.0), -Complex64::from_polar(s, l)],
            [Complex64::from_polar(s, p), Complex64::from_polar(c, p + l)],
        ]
    }
}

#[test]
fn distributed_loopback_2rank_fuzz_cases_match_the_reference() {
    let mut rng = SplitMix(0x5EED_D200);
    // 54 cases split evenly across Run, Marginals, Expectation, ReducedDensityMatrix,
    // Shots, and Counts at 11..=12 qubits (default MIN_LOCAL_QUBITS_DEFAULT = 10 on 2 ranks).
    for case_idx in 0..54 {
        let query_kind = case_idx % 6;
        let n = 11 + rng.below(2);
        let rank_q = n - 1;
        let is_sampling = matches!(query_kind, 4 | 5);
        let is_dynamic = query_kind == 0 && rng.below(3) == 0;
        let cbits = if is_sampling {
            3
        } else if is_dynamic {
            2
        } else {
            0
        };
        let mut circuit = Circuit::new(n, cbits);

        // Entangle the rank qubit with a local qubit on every case so cross-rank exchanges run.
        circuit.add_gate(Gate::H, &[rank_q]);
        circuit.add_gate(Gate::Cx, &[rank_q, rng.below(rank_q)]);

        let op_count = 6 + rng.below(16);
        for _ in 0..op_count {
            match rng.below(10) {
                0..=2 => {
                    let q = if rng.below(3) == 0 {
                        rank_q
                    } else {
                        rng.below(n)
                    };
                    let g = match rng.below(8) {
                        0 => Gate::H,
                        1 => Gate::X,
                        2 => Gate::S,
                        3 => Gate::T,
                        4 => Gate::Rx(rng.angle()),
                        5 => Gate::Ry(rng.angle()),
                        6 => Gate::Rz(rng.angle()),
                        _ => Gate::P(rng.angle()),
                    };
                    circuit.add_gate(g, &[q]);
                }
                3..=6 => {
                    let mut pair = rng.distinct(n, 2);
                    if rng.below(2) == 0 && !pair.contains(&rank_q) {
                        pair[rng.below(2)] = rank_q;
                    }
                    let g = match rng.below(5) {
                        0 => Gate::Cx,
                        1 => Gate::Cz,
                        2 => Gate::Swap,
                        3 => Gate::Rzz(rng.angle()),
                        _ => Gate::cu(rng.u3()),
                    };
                    circuit.add_gate(g, &pair);
                }
                7 => {
                    let mut targets = rng.distinct(n, 3);
                    if !targets.contains(&rank_q) {
                        targets[rng.below(3)] = rank_q;
                    }
                    circuit.add_gate(Gate::mcu(Gate::X.matrix_2x2(), 2), &targets);
                }
                8 => {
                    let w = 2 + rng.below(2);
                    let mut targets = rng.distinct(n, w);
                    if !targets.contains(&rank_q) {
                        targets[0] = rank_q;
                    }
                    let terms: Vec<PauliTerm> = targets
                        .into_iter()
                        .map(|q| {
                            let axis = match rng.below(3) {
                                0 => PauliAxis::X,
                                1 => PauliAxis::Y,
                                _ => PauliAxis::Z,
                            };
                            PauliTerm::new(q, axis)
                        })
                        .collect();
                    circuit.add_pauli_rotation(rng.angle(), &terms);
                }
                _ => {
                    let q = rng.below(n);
                    circuit.add_gate(Gate::Rz(rng.angle()), &[q]);
                }
            }
        }

        if is_dynamic {
            let meas_q = if rng.below(2) == 0 {
                rank_q
            } else {
                rng.below(rank_q)
            };
            let tgt_q = (meas_q + 1) % n;
            circuit.add_measure(meas_q, 0);
            circuit.instructions.push(Instruction::Conditional {
                condition: ClassicalCondition::BitIsOne(0),
                gate: Gate::X,
                targets: SmallVec::from_slice(&[tgt_q]),
            });
            if rng.below(2) == 0 {
                circuit.add_reset(meas_q);
                circuit.add_gate(Gate::H, &[meas_q]);
            }
        } else if is_sampling {
            let local_pair = rng.distinct(rank_q, 2);
            circuit.add_measure(rank_q, 0);
            circuit.add_measure(local_pair[0], 1);
            circuit.add_measure(local_pair[1], 2);
        }

        let check_plan = |label: &str, plan: &crate::Result<crate::Plan>, ok: bool| {
            let plan_ok = matches!(plan, Ok(p) if p.would_fail.is_none());
            assert_eq!(plan_ok, ok, "case {case_idx} {label}: plan parity mismatch");
            if let Ok(p) = plan {
                assert_eq!(
                    p.backend,
                    ResolvedBackend::Distributed,
                    "case {case_idx} {label}: unexpected backend {:?}",
                    p.backend
                );
            }
        };

        match query_kind {
            0 => {
                let ref_out = simulate(&circuit)
                    .backend(BackendKind::Statevector)
                    .seed(SEED)
                    .run()
                    .expect("sv reference run");
                let ref_probs = ref_out.probabilities.expect("sv probs").to_vec();
                let per_rank = run_ranks(2, |ctx| {
                    let req = simulate(&circuit).distributed(ctx).seed(SEED);
                    let plan = req.plan(Query::Run);
                    let res = req.run();
                    check_plan("Run", &plan, res.is_ok());
                    let out = res.expect("dist run");
                    (
                        out.probabilities.expect("dist probs").to_vec(),
                        out.classical_bits,
                    )
                });
                assert_eq!(per_rank[0], per_rank[1], "case {case_idx}: ranks disagree");
                assert_eq!(
                    per_rank[0].1, ref_out.classical_bits,
                    "case {case_idx}: cbits"
                );
                for (i, (a, e)) in per_rank[0].0.iter().zip(ref_probs.iter()).enumerate() {
                    assert!(
                        (a - e).abs() < 1e-8,
                        "case {case_idx}: Run prob[{i}] {a} vs {e}"
                    );
                }
            }
            1 => {
                let ref_m = simulate(&circuit)
                    .backend(BackendKind::Statevector)
                    .seed(SEED)
                    .marginals()
                    .expect("sv marginals");
                let per_rank = run_ranks(2, |ctx| {
                    let req = simulate(&circuit).distributed(ctx).seed(SEED);
                    let plan = req.plan(Query::Marginals);
                    let res = req.marginals();
                    check_plan("Marginals", &plan, res.is_ok());
                    res.expect("dist marginals").marginals
                });
                assert_eq!(per_rank[0], per_rank[1], "case {case_idx}: ranks disagree");
                for (q, (a, e)) in per_rank[0].iter().zip(ref_m.marginals.iter()).enumerate() {
                    assert!(
                        (a.0 - e.0).abs() < 1e-8 && (a.1 - e.1).abs() < 1e-8,
                        "case {case_idx}: Marginal[{q}] {a:?} vs {e:?}"
                    );
                }
            }
            2 => {
                let n_obs = 1 + rng.below(3);
                let mut obs: Vec<Vec<PauliTerm>> = Vec::with_capacity(n_obs);
                for _ in 0..n_obs {
                    let w = 1 + rng.below(3);
                    let mut qs = rng.distinct(n, w);
                    if !qs.contains(&rank_q) {
                        qs[0] = rank_q;
                    }
                    let terms: Vec<PauliTerm> = qs
                        .into_iter()
                        .map(|q| {
                            let axis = match rng.below(3) {
                                0 => PauliAxis::X,
                                1 => PauliAxis::Y,
                                _ => PauliAxis::Z,
                            };
                            PauliTerm::new(q, axis)
                        })
                        .collect();
                    obs.push(terms);
                }
                let ref_exp = simulate(&circuit)
                    .backend(BackendKind::Statevector)
                    .seed(SEED)
                    .expectation_values(&obs)
                    .expect("sv expectation");
                let per_rank = run_ranks(2, |ctx| {
                    let req = simulate(&circuit).distributed(ctx).seed(SEED);
                    let plan = req.plan(Query::Expectation(&obs));
                    let res = req.expectation_values(&obs);
                    check_plan("Expectation", &plan, res.is_ok());
                    res.expect("dist expectation")
                });
                assert_eq!(per_rank[0], per_rank[1], "case {case_idx}: ranks disagree");
                for (i, (a, e)) in per_rank[0].iter().zip(ref_exp.iter()).enumerate() {
                    assert!(
                        (a - e).abs() < 1e-8,
                        "case {case_idx}: Expectation[{i}] {a} vs {e}"
                    );
                }
            }
            3 => {
                let k = 1 + rng.below(3);
                let mut kept = rng.distinct(n, k);
                if !kept.contains(&rank_q) {
                    kept[rng.below(k)] = rank_q;
                }
                let ref_rdm = simulate(&circuit)
                    .backend(BackendKind::Statevector)
                    .seed(SEED)
                    .reduced_density_matrix(&kept)
                    .expect("sv rdm");
                let per_rank = run_ranks(2, |ctx| {
                    let req = simulate(&circuit).distributed(ctx).seed(SEED);
                    let plan = req.plan(Query::ReducedDensityMatrix(&kept));
                    let res = req.reduced_density_matrix(&kept);
                    check_plan("RDM", &plan, res.is_ok());
                    res.expect("dist rdm").data
                });
                assert_eq!(per_rank[0], per_rank[1], "case {case_idx}: ranks disagree");
                assert_eq!(per_rank[0].len(), ref_rdm.data.len());
                for (i, (a, e)) in per_rank[0].iter().zip(ref_rdm.data.iter()).enumerate() {
                    assert!(
                        (*a - *e).norm() < 1e-8,
                        "case {case_idx} kept={kept:?}: RDM[{i}] {a} vs {e}"
                    );
                }
            }
            4 => {
                let shots = 16usize;
                let per_rank = run_ranks(2, |ctx| {
                    let req = simulate(&circuit).distributed(ctx).seed(SEED);
                    let plan = req.plan(Query::Shots(shots));
                    let res = req.shots(shots);
                    check_plan("Shots", &plan, res.is_ok());
                    res.expect("dist shots").shots
                });
                assert_eq!(per_rank[0], per_rank[1], "case {case_idx}: ranks disagree");
                assert_eq!(per_rank[0].len(), shots);
                assert!(per_rank[0].iter().all(|row| row.len() == cbits));
            }
            _ => {
                let shots = 16usize;
                let per_rank = run_ranks(2, |ctx| {
                    let req = simulate(&circuit).distributed(ctx).seed(SEED);
                    let plan = req.plan(Query::Counts(shots));
                    let res = req.sample_counts(shots);
                    check_plan("Counts", &plan, res.is_ok());
                    res.expect("dist counts").counts
                });
                assert_eq!(per_rank[0], per_rank[1], "case {case_idx}: ranks disagree");
                let total: u64 = per_rank[0].values().sum();
                assert_eq!(total, shots as u64);
            }
        }
    }
}
