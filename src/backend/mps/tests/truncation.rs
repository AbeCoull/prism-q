use super::*;
use crate::circuit::Circuit;
use crate::sim;

#[test]
fn svd_epsilon_default_is_pinned() {
    let b = MpsBackend::new(42, 64);
    assert_eq!(b.svd_epsilon, 1e-12);
}

#[test]
#[should_panic(expected = "svd epsilon")]
fn svd_epsilon_rejects_one() {
    MpsBackend::new(42, 64).set_svd_epsilon(1.0);
}

// Uncapped brickwork saturates its width ceiling, so a raised threshold must
// show as a lower peak bond, a reported discard, and a realized error within
// a small factor of that discard (the estimate is first order, not a
// certificate, and the factor it understates by grows with the number of
// truncating SVDs; 10x is headroom, not a measured ratio).
#[test]
fn raised_epsilon_lowers_bond_and_reports_the_discard() {
    let circuit = crate::circuits::brickwork_circuit(14, 20, 42);

    let mut exact = MpsBackend::new(42, 4096);
    exact.init(14, 0).unwrap();
    exact.apply_instructions(&circuit.instructions).unwrap();
    let reference = exact.export_statevector().unwrap();
    let exact_bond = exact.current_max_bond_dim();

    let mut b = MpsBackend::new(42, 4096);
    b.set_svd_epsilon(1e-3);
    b.init(14, 0).unwrap();
    b.apply_instructions(&circuit.instructions).unwrap();

    assert!(
        b.current_max_bond_dim() < exact_bond,
        "raised threshold left the peak bond at {} against {exact_bond}",
        b.current_max_bond_dim()
    );
    let discarded = b.truncation_discarded();
    assert!(discarded > 0.0, "raised threshold reported no discard");
    let cert_bound = b.fidelity_lower_bound();
    match b.exactness() {
        crate::metadata::Exactness::Approximate {
            fidelity_lower_bound: Some(bound),
        } => assert!((bound - cert_bound).abs() < 1e-15),
        other => panic!("expected a reported bound, got {other:?}"),
    }

    let v = b.export_statevector().unwrap();
    let inner: Complex64 = reference.iter().zip(&v).map(|(r, x)| r.conj() * x).sum();
    let true_fidelity = inner.norm_sqr();
    assert!(
        cert_bound <= true_fidelity + 1e-12,
        "certified bound {cert_bound:.6e} exceeded true fidelity {true_fidelity:.6e}"
    );
    let realized_err = 1.0 - true_fidelity;
    assert!(
        realized_err < 10.0 * discarded,
        "realized error {realized_err:.3e} against reported discard {discarded:.3e}"
    );
}

// The cap ladder, which the epsilon test above does not reach: that one holds
// cap 4096 and varies the SVD threshold instead. The export is normalized, so
// the overlap reads direction error alone, and lost norm is read off the chain
// itself; an unnormalized overlap would count the same discarded weight twice,
// once as lost norm and once as direction error. Both
// halves stay inside the reported discard, at 0.69 and 0.72 of it by cap 64,
// and both go vacuous at cap 4, whose discard has passed 1. Monotonicity holds
// for this fixture rather than by construction: no canonical gauge is kept, so
// the subspace one cap keeps does not nest inside the next.
#[test]
fn tighter_caps_lose_more_and_report_it() {
    let circuit = crate::circuits::brickwork_circuit(14, 20, 42);

    let mut exact = MpsBackend::new(42, 4096);
    exact.init(14, 0).unwrap();
    exact.apply_instructions(&circuit.instructions).unwrap();
    let reference = exact.export_statevector().unwrap();
    assert!(exact.truncation_discarded() < 1e-20);

    // 2^7 bounds the Schmidt rank of any 14-qubit chain, so the 256 default
    // cannot truncate at this width and the ladder below is the coverage.
    let exact_bond = exact.current_max_bond_dim();
    assert!(exact_bond > 64, "caps under {exact_bond} have to truncate");

    let mut tighter_error = f64::INFINITY;
    for cap in [4usize, 16, 64] {
        let mut b = MpsBackend::new(42, cap);
        b.init(14, 0).unwrap();
        b.apply_instructions(&circuit.instructions).unwrap();

        let v = b.export_statevector().unwrap();
        let kept = b.pauli_expectation(&[]).unwrap().re;
        let inner: Complex64 = reference.iter().zip(&v).map(|(r, x)| r.conj() * x).sum();
        let realized = 1.0 - inner.norm_sqr();
        let discarded = b.truncation_discarded();

        assert!(
            realized <= tighter_error,
            "cap {cap} realized {realized:.3e}, no better than {tighter_error:.3e} at the cap below it"
        );
        tighter_error = realized;

        assert!(
            realized < 1.5 * discarded,
            "cap {cap} realized {realized:.3e} against reported discard {discarded:.3e}"
        );
        assert!(
            1.0 - kept < 1.5 * discarded,
            "cap {cap} kept only {kept:.3e} of the weight against reported discard {discarded:.3e}"
        );
    }
}

// Squared 2-norm distance between two chains over one site layout, taken on
// the stored tensors: a truncated chain is not normalized and every read
// rescales, which would hide the very weight under test.
fn squared_distance(a: &MpsBackend, b: &MpsBackend) -> f64 {
    a.pauli_expectation(&[]).unwrap().re - 2.0 * a.inner_product(b).unwrap().re
        + b.pauli_expectation(&[]).unwrap().re
}

// Apply `gate` to `base` twice, once with room for every singular value and
// once under `cap`, and return what the capped run booked against the distance
// it moved the state.
//
// The booked figure is the fraction of the cut's weight that went, so on a
// chain whose norm a projection or a Kraus branch has already taken below one
// it is that fraction of the norm that the distance can be compared against.
fn one_cut(base: &MpsBackend, cap: usize, gate: impl Fn(&mut MpsBackend)) -> (f64, f64) {
    let mut kept = base.clone();
    kept.max_bond_dim = usize::MAX;
    kept.svd_epsilon = 0.0;
    kept.reset_truncation_tracking();
    gate(&mut kept);
    assert!(
        kept.truncation_discarded() < 1e-30,
        "the reference run lost {:.3e}",
        kept.truncation_discarded()
    );

    let mut cut = base.clone();
    cut.max_bond_dim = cap;
    cut.reset_truncation_tracking();
    gate(&mut cut);

    let norm = base.pauli_expectation(&[]).unwrap().re;
    (
        cut.truncation_discarded() * norm,
        squared_distance(&kept, &cut),
    )
}

fn cx_at(left_site: usize) -> impl Fn(&mut MpsBackend) {
    move |b: &mut MpsBackend| {
        b.apply_adjacent_two_qubit(&Gate::Cx.matrix_4x4(), left_site, true)
            .unwrap();
    }
}

// The property the center exists for: against an orthonormal environment the
// weight a cut drops is the squared 2-norm distance it moves the state, so the
// number the cut books is the error it made rather than a bound on it. Held per
// cut, since the strict bound over a sequence is the square of the summed
// square roots and a whole-circuit version would test that looser claim
// instead. Without the center, cap 3 here books 0.28 against a realized 0.13.
#[test]
fn a_capped_cut_books_the_error_it_makes() {
    let base = mps_after(&crate::circuits::brickwork_circuit(8, 6, 42), 4096);
    for cap in [2usize, 3, 5] {
        let (booked, realized) = one_cut(&base, cap, cx_at(3));
        assert!(booked > 1e-3, "cap {cap} truncated nothing to check");
        assert!(
            (realized - booked).abs() < 1e-14,
            "cap {cap} booked {booked:.15e} and moved the state {realized:.15e}"
        );
    }
}

// Under the cap and under the gauge rank, a chain whose cuts drop nothing the
// factorization resolves takes the path it took before, untouched.
#[test]
fn a_chain_under_the_cap_stays_off_the_walk() {
    for (label, circuit, cap, peak) in [
        ("cascade_6", classical_cascade(6), 32, 1),
        ("bell_pairs_6", bell_pairs(6), 32, 2),
        (
            "brickwork_10_d4",
            crate::circuits::brickwork_circuit(10, 4, 42),
            256,
            4,
        ),
    ] {
        let b = mps_after(&circuit, cap);
        assert_eq!(b.current_max_bond_dim(), peak, "{label} bond peak");
        assert_eq!(
            b.center, None,
            "{label} recorded a center under a cap of {cap}"
        );
        assert_eq!(
            b.center_steps, 0,
            "{label} walked the chain under a cap of {cap}"
        );
    }

    // The boundary, so the assertion above is a predicate and not an accident:
    // a rank-4 cut clears a cap of 4 and does not clear a cap of 3.
    let circuit = crate::circuits::brickwork_circuit(10, 2, 42);
    assert_eq!(mps_after(&circuit, 4).current_max_bond_dim(), 2);
    assert_eq!(mps_after(&circuit, 4).center, None);
    assert!(mps_after(&circuit, 3).center.is_some());
}

// Under the gauge rank a threshold cut is judged by what it drops: a value
// the factorization resolves takes the center before it is cut, one at the
// factorization's own rounding does not. `Rzz` on `|++>` leaves the pair with
// Schmidt values `cos(t/2)` and `sin(t/2)`, so the angle places the second
// value on either side of the resolution while both sit under the default
// threshold.
#[test]
fn a_cut_gauges_when_it_drops_what_the_factorization_resolves() {
    for (angle, gauged) in [(2e-13, true), (2e-17, false)] {
        let mut circuit = Circuit::new(6, 0);
        for q in 0..6 {
            circuit.add_gate(Gate::H, &[q]);
        }
        circuit.add_gate(Gate::Rzz(angle), &[2, 3]);
        let b = mps_after(&circuit, 64);
        assert_eq!(b.current_max_bond_dim(), 1, "angle {angle:e}");
        assert_eq!(b.center.is_some(), gauged, "angle {angle:e}");
        if gauged {
            assert!(
                b.truncation_discarded() > 1e-27,
                "angle {angle:e} booked nothing"
            );
        } else {
            assert_eq!(b.center_steps, 0);
        }
    }
}

// At the gauge rank the threshold alone takes the center, whatever the cuts
// drop, and the mark outlives the bonds that set it.
#[test]
fn a_chain_whose_bonds_reach_the_gauge_rank_takes_the_center() {
    let circuit = crate::circuits::brickwork_circuit(14, 24, 42);
    let b = mps_after(&circuit, 4096);
    assert_eq!(b.current_max_bond_dim(), GAUGE_RANK);
    assert!(b.center.is_some(), "no center at the gauge rank");
    assert_eq!(b.bond_high_water, GAUGE_RANK);

    let mut b = exact_mps_after(&circuit, 4096);
    assert_eq!(b.center, None, "a threshold of zero took the center");
    assert!(b.bond_high_water >= GAUGE_RANK);
    b.set_svd_epsilon(1e-12);
    cx_at(0)(&mut b);
    assert!(
        b.center.is_some(),
        "the high-water mark did not take the center"
    );
}

// A center that claims more than the chain has is worse than none: a move
// repairs the span it walks and leaves the rest wrong. Check every step of a
// run rather than the end of one.
#[test]
fn the_gauge_holds_through_a_circuit_that_drives_the_policy() {
    let n = 8;
    let circuit = crate::circuits::brickwork_circuit(n, 10, 42);
    let mut b = MpsBackend::new(42, 8);
    b.init(n, 0).unwrap();

    let mut checked = 0usize;
    for instruction in &circuit.instructions {
        b.apply(instruction).unwrap();
        if let Some(center) = b.center {
            // The kernel factorizes with `svd`, whose isometry is looser than
            // the walk's QR, so this is the bound the SVD meets rather than the
            // 1e-14 a move is held to.
            let worst = b.gauge_deviation(center);
            assert!(
                worst < 1e-12,
                "gauge deviation {worst:.3e} about center {center}"
            );
            checked += 1;
        }
    }

    assert!(
        checked > 50,
        "the policy engaged for {checked} of {} instructions",
        circuit.instructions.len()
    );
    assert!(b.truncation_discarded() > 0.0, "the cap never bit");
}

// A write that is not an isometry breaks the gauge on a site the record claims
// one for, and a later move would repair the span it walks and leave that site
// wrong. Drop the record instead, so the next cut rebuilds.
#[test]
fn a_non_unitary_write_off_the_center_drops_it() {
    let center = 2;
    let damping = [[ONE, ZERO], [ZERO, Complex64::new(0.5, 0.0)]];

    let mut kraus = chain_with_center(center);
    kraus.apply_1q_matrix(center + 1, &damping).unwrap();
    assert_eq!(kraus.center, None, "a Kraus branch kept the record");

    // What dropping it buys: the cut after a Kraus branch still books the error
    // it makes, because it rebuilds rather than trusting a stale record.
    let (booked, realized) = one_cut(&kraus, 3, cx_at(3));
    assert!(booked > 1e-3, "the cut truncated nothing to check");
    assert!(
        (realized - booked).abs() < 1e-14,
        "after a Kraus branch the cut booked {booked:.15e} and moved the state {realized:.15e}"
    );
}

// End to end: a chain of Schmidt rank 2 under a cap of 3 drives the policy on
// every pair away from the ends, while the state itself never loses a singular
// value, which leaves the comparison exact rather than tolerant of truncation.
#[test]
fn a_policy_driven_circuit_matches_the_statevector() {
    let n = 6;
    let mut circuit = Circuit::new(n, 0);
    circuit.add_gate(Gate::Ry(0.7), &[0]);
    for q in 0..n - 1 {
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }
    for q in 0..n - 1 {
        circuit.add_gate(Gate::Rz(0.3 + q as f64), &[q]);
        circuit.add_gate(Gate::Cx, &[q, q + 1]);
    }

    let b = mps_after(&circuit, 3);
    assert!(b.center.is_some(), "the fixture never drove the policy");
    assert_eq!(b.current_max_bond_dim(), 2);
    // The walk is exact and books nothing, which the CAMPS T-gate path reads
    // as a hard error when it is not so.
    assert!(b.center_steps > 0, "the walk never moved the center");
    assert_eq!(b.truncation_discarded(), 0.0);

    let mut sv = crate::backend::statevector::StatevectorBackend::new(42);
    sv.init(n, 0).unwrap();
    sv.apply_instructions(&circuit.instructions).unwrap();

    let expected = sv.export_statevector().unwrap();
    let actual = b.export_statevector().unwrap();
    for (i, (e, a)) in expected.iter().zip(&actual).enumerate() {
        assert!(
            (e - a).norm() < 1e-15,
            "amplitude {i} reads {a} against {e}"
        );
    }
}

// The parking rule is what makes the policy affordable: the update leaves the
// center on the far side of the pair in the direction of travel, so a run of
// adjacent gates carries it along without a factorization of its own.
#[test]
fn a_run_of_adjacent_gates_carries_the_center_along() {
    let n = 10;
    let mut b = MpsBackend::new(42, 4);
    b.init(n, 0).unwrap();
    b.apply_instructions(&crate::circuits::brickwork_circuit(n, 6, 42).instructions)
        .unwrap();
    assert!(b.center.is_some(), "the fixture never drove the policy");
    b.move_center(n - 2);

    // Rightward: the run pays the reach to the first pair and one step to turn
    // the center around, after which each pair already has it on its left.
    let mark = b.center_steps;
    for q in 0..n - 1 {
        b.dispatch_gate(&Gate::Cx, &[q, q + 1]).unwrap();
    }
    assert_eq!(
        b.center_steps - mark,
        n - 2,
        "rightward run of {} gates",
        n - 1
    );

    // Leftward: the pair the center already sits on takes the weight on its
    // left instead, which turns the run around for nothing.
    let mark = b.center_steps;
    for q in (0..n - 1).rev() {
        b.dispatch_gate(&Gate::Cx, &[q, q + 1]).unwrap();
    }
    assert_eq!(b.center_steps - mark, 0, "leftward run of {} gates", n - 1);

    // A routed hop is monotone as well: with uniform bonds and the center at 0,
    // the router bubbles site 1 rightward to meet site 7, paying one step to
    // reach bond (1, 2) and nothing after it.
    assert_eq!(b.center, Some(0));
    let mark = b.center_steps;
    b.dispatch_gate(&Gate::Cx, &[1, 7]).unwrap();
    assert_eq!(b.center_steps - mark, 1, "hop from site 1 to site 7");
}

// A block gate decomposes left to right and leaves the weight on the last site
// of the block, so the center ends there and the walk owes only the distance
// into the block.
#[test]
fn a_block_gate_leaves_the_center_at_the_block_end() {
    use crate::gates::McuData;

    let n = 10;
    let mut b = MpsBackend::new(42, 4);
    b.init(n, 0).unwrap();
    b.apply_instructions(&crate::circuits::brickwork_circuit(n, 6, 42).instructions)
        .unwrap();
    // From the left of the block, so the walk into it and the re-point after
    // it land on different sites: a center left at the near edge reads a gauge
    // deviation of 9.6e-1 there.
    b.move_center(1);

    let mark = b.center_steps;
    let mat = [[ZERO, ONE], [ONE, ZERO]];
    b.dispatch_gate(
        &Gate::Mcu(Box::new(McuData {
            num_controls: 2,
            mat,
        })),
        &[3, 4, 5],
    )
    .unwrap();

    let center = b.center.expect("the block gate dropped the center");
    assert_eq!(center, 5);
    assert_eq!(b.center_steps - mark, 2, "the walk stops at the near edge");
    let worst = b.gauge_deviation(center);
    assert!(
        worst < 1e-13,
        "gauge deviation {worst:.3e} after a block gate"
    );
}

// Bubble routing makes its own kernel calls rather than going through the
// two-qubit entry point, so the policy has to reach it there.
#[test]
fn bubble_routing_keeps_the_center() {
    use crate::gates::BatchPhaseData;

    let n = 8;
    let mut b = MpsBackend::new(42, 4);
    b.init(n, 0).unwrap();
    b.apply_instructions(&crate::circuits::brickwork_circuit(n, 6, 42).instructions)
        .unwrap();
    assert!(b.center.is_some(), "the fixture never drove the policy");

    b.dispatch_gate(
        &Gate::BatchPhase(Box::new(BatchPhaseData {
            phases: smallvec::smallvec![
                (1, Complex64::from_polar(1.0, 0.5)),
                (5, Complex64::from_polar(1.0, 1.2)),
                (6, Complex64::from_polar(1.0, 2.1)),
            ],
        })),
        &[3],
    )
    .unwrap();

    let center = b.center.expect("bubble routing dropped the center");
    let worst = b.gauge_deviation(center);
    assert!(
        worst < 1e-13,
        "gauge deviation {worst:.3e} about center {center}"
    );
}

fn mcu_at(control_pair: [usize; 3]) -> impl Fn(&mut MpsBackend) {
    use crate::gates::McuData;

    let gate = Gate::Mcu(Box::new(McuData {
        num_controls: 2,
        mat: [[ZERO, ONE], [ONE, ZERO]],
    }));
    move |b: &mut MpsBackend| {
        b.dispatch_gate(&gate, &control_pair).unwrap();
    }
}

// The gauge is not bookkeeping. A cut against a non-orthogonal environment
// keeps a different subspace, so it lands further from the state the uncapped
// run holds: 2.0x, 1.5x and 4.8x further on the three caps below, and 1.8x on
// the block gate. A center claimed but not held is the only way left to reach
// such a cut, which is why the invalidation rules exist.
#[test]
fn a_centered_cut_lands_closer_than_one_in_the_wrong_gauge() {
    let base = mps_after(&crate::circuits::brickwork_circuit(8, 6, 42), 4096);
    let mut stale = base.clone();
    stale.center = Some(3);

    for cap in [2usize, 3, 5] {
        let (_, centered) = one_cut(&base, cap, cx_at(3));
        let (_, ungauged) = one_cut(&stale, cap, cx_at(3));
        assert!(
            centered < 0.9 * ungauged,
            "cap {cap} moved the state {centered:.6e} centered against {ungauged:.6e} ungauged"
        );
    }

    let (_, centered) = one_cut(&base, 3, mcu_at([3, 4, 5]));
    let (_, ungauged) = one_cut(&stale, 3, mcu_at([3, 4, 5]));
    assert!(
        centered < 0.9 * ungauged,
        "the block gate moved the state {centered:.6e} centered against {ungauged:.6e} ungauged"
    );
}

// A raised threshold cuts real weight on a chain whose bonds never approach
// the cap, so the cap alone does not decide whether the gauge matters. At 0.2
// this cut books 1.700606e-2 and moves the state by the same, where an
// ungauged one books 6.900e-3 against a realized 9.587e-3, understating by
// 28% the error it made.
#[test]
fn a_raised_epsilon_gauges_a_chain_under_the_cap() {
    let mut base = mps_after(&crate::circuits::brickwork_circuit(8, 6, 42), 4096);
    base.set_svd_epsilon(0.2);

    let (booked, realized) = one_cut(&base, 4096, cx_at(3));
    assert!(booked > 1e-3, "the raised threshold cut nothing to check");
    assert!(
        (realized - booked).abs() < 1e-14,
        "booked {booked:.15e} against a realized {realized:.15e}"
    );

    // A threshold of zero cuts nothing, so it leaves the chain on the
    // unchanged path.
    let exact = exact_mps_after(&crate::circuits::brickwork_circuit(8, 6, 42), 4096);
    assert_eq!(exact.center, None);
    assert_eq!(exact.center_steps, 0);
}

// The block decomposition truncates at every one of its cuts, so it needs a
// trigger of its own rather than only inheriting a center the two-qubit path
// left behind.
#[test]
fn a_block_gate_establishes_a_center_of_its_own() {
    let base = exact_mps_after(&crate::circuits::brickwork_circuit(8, 6, 42), 4096);
    assert_eq!(base.center, None);

    let (booked, realized) = one_cut(&base, 3, mcu_at([3, 4, 5]));

    let mut cut = base.clone();
    cut.max_bond_dim = 3;
    mcu_at([3, 4, 5])(&mut cut);
    assert_eq!(cut.center, Some(5));
    assert!(cut.center_steps > 0, "the block gate never walked");

    // Three sites decompose in two cuts and the total sums both, so it answers
    // for the accumulation rather than for one cut: 1.514759e-1 booked against
    // a realized 1.457433e-1, over rather than under.
    assert!(
        booked >= realized && booked < 1.1 * realized,
        "the block booked {booked:.6e} against a realized {realized:.6e}"
    );
}

// The block decomposition cuts where the two-site kernel does, so a block on
// a chain under both gauge marks owes the same spectrum retry: a value the
// factorization resolves takes the center before the block is cut again, one
// at the factorization's own rounding does not. A controlled phase of `angle`
// on three sites of a product of plus states leaves the block a Schmidt value
// of about `angle / 4`, which the angle places on either side of the
// resolution while both sit under the default threshold.
#[test]
fn a_block_gate_gauges_when_it_drops_what_the_factorization_resolves() {
    use crate::gates::McuData;

    for (angle, gauged) in [(2e-13, true), (2e-17, false)] {
        let mut circuit = Circuit::new(6, 0);
        for q in 0..6 {
            circuit.add_gate(Gate::H, &[q]);
        }
        circuit.add_gate(
            Gate::Mcu(Box::new(McuData {
                num_controls: 2,
                mat: [[ONE, ZERO], [ZERO, Complex64::from_polar(1.0, angle)]],
            })),
            &[2, 3, 4],
        );

        let b = mps_after(&circuit, 64);
        assert_eq!(b.current_max_bond_dim(), 1, "angle {angle:e}");
        assert_eq!(b.center.is_some(), gauged, "angle {angle:e}");
        if gauged {
            assert!(
                b.truncation_discarded() > 0.0,
                "angle {angle:e} booked nothing"
            );
        } else {
            assert_eq!(b.center_steps, 0, "angle {angle:e}");
        }
    }
}

// The retry end to end: the first cut keeps every value it has, the second
// drops one the factorization resolves and aborts, and what comes out of the
// second pass is the state the dense vector holds. The rollback itself is
// pinned field by field below.
#[test]
fn a_block_retry_lands_on_the_statevector() {
    use crate::gates::McuData;

    let n = 6;
    let mut circuit = Circuit::new(n, 0);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_gate(Gate::Cx, &[0, 1]);
    let prefix = mps_after(&circuit, 64);
    assert_eq!(prefix.center, None, "the prefix gauged before the block");
    assert_eq!(prefix.current_max_bond_dim(), 2);

    circuit.add_gate(
        Gate::Mcu(Box::new(McuData {
            num_controls: 2,
            mat: Gate::Ry(2e-13).matrix_2x2(),
        })),
        &[0, 1, 2],
    );

    let b = mps_after(&circuit, 64);
    assert!(b.center.is_some(), "the block never retried");
    assert!(b.center_steps > 0, "the retry never walked");
    assert!(b.truncation_discarded() > 0.0, "the retry booked nothing");
    assert_eq!(b.current_max_bond_dim(), 2);

    let mut sv = crate::backend::statevector::StatevectorBackend::new(42);
    sv.init(n, 0).unwrap();
    sv.apply_instructions(&circuit.instructions).unwrap();

    let expected = sv.export_statevector().unwrap();
    let actual = b.export_statevector().unwrap();
    for (i, (e, a)) in expected.iter().zip(&actual).enumerate() {
        assert!(
            (e - a).norm() < 1e-12,
            "amplitude {i} reads {a} against {e}"
        );
    }
}

// The rollback, field by field, taken straight off the aborted attempt rather
// than through the retry that follows it. The two angle pairs make different
// fields answer: under the resolution the first cut truncates and books while
// writing one value, over the threshold it writes two and raises the bond
// high-water mark. Both abort on the second cut.
#[test]
fn the_block_rollback_puts_back_every_field_it_touched() {
    let n = 6;
    let mut circuit = Circuit::new(n, 0);
    for q in 0..n {
        circuit.add_gate(Gate::H, &[q]);
    }

    for (first, expected_water) in [(2e-17, 1usize), (2e-6, 2)] {
        // Diagonal over three sites: a phase across the block's first cut, and
        // one across its second that the factorization resolves.
        let mut gate = vec![ZERO; 64];
        for state in 0..8usize {
            let mut angle = 0.0;
            if state & 6 == 6 {
                angle += first;
            }
            if state & 3 == 3 {
                angle += 2e-13;
            }
            gate[state * 8 + state] = Complex64::from_polar(1.0, angle);
        }

        let mut b = mps_after(&circuit, 64);
        assert_eq!(b.center, None, "the chain gauged before the block");
        assert_eq!(b.bond_high_water, 1);
        let sites = b.sites.clone();
        let booked = b.truncation_discarded();
        let booked_angle = b.truncation_angle();

        let mut attempt = b.clone();
        assert!(
            !attempt.cut_block(&gate, 8, 0, 3),
            "first {first:e}: the attempt did not abort"
        );
        assert_eq!(
            attempt.bond_high_water, 1,
            "first {first:e}: the attempt left its high-water mark"
        );
        assert_eq!(
            attempt.truncation_discarded(),
            booked,
            "first {first:e}: the attempt left its booking"
        );
        assert_eq!(
            attempt.truncation_angle(),
            booked_angle,
            "first {first:e}: the attempt left its truncation angle"
        );
        for (site, (x, y)) in attempt.sites.iter().zip(&sites).enumerate() {
            assert_eq!(
                (x.bond_left, x.bond_right),
                (y.bond_left, y.bond_right),
                "first {first:e}: site {site} shape"
            );
            assert!(
                x.data == y.data,
                "first {first:e}: site {site} data differs"
            );
        }

        // What the attempt would have left behind, so the assertions above are
        // predicates rather than accidents: the gauged pass writes the same
        // first cut, and its mark is the one the rollback had to undo.
        b.establish_center(0);
        assert!(b.cut_block(&gate, 8, 0, 3));
        assert_eq!(
            b.bond_high_water, expected_water,
            "first {first:e}: the cut never wrote the mark the rollback undoes"
        );
    }
}

// The rollback puts back the booking and the high-water mark as well as the
// sites. The block below carries a controlled phase across its first cut small
// enough to sit under the resolution, which that cut books and continues past,
// and one across its second cut over it, which aborts: a booking left in place
// would be counted twice. Without the restore this reads 2.500180312933e-27
// against the 2.500180287933e-27 a chain gauged up front produces.
#[test]
fn a_block_retry_puts_back_what_the_attempt_booked() {
    let n = 6;
    let mut circuit = Circuit::new(n, 0);
    for q in 0..n {
        circuit.add_gate(Gate::H, &[q]);
    }

    // Diagonal over the three sites of the block, with the first site of the
    // block in the high bit: a phase on its first pair and one on its second.
    let mut gate = vec![ZERO; 64];
    for s in 0..8usize {
        let mut angle = 0.0;
        if s & 6 == 6 {
            angle += 2e-17;
        }
        if s & 3 == 3 {
            angle += 2e-13;
        }
        gate[s * 8 + s] = Complex64::from_polar(1.0, angle);
    }

    let mut retried = mps_after(&circuit, 64);
    assert_eq!(retried.center, None, "the chain gauged before the block");
    retried.apply_adjacent_n_qubit(&gate, 8, 0).unwrap();
    assert!(retried.center.is_some(), "the block never retried");

    let mut reference = mps_after(&circuit, 64);
    reference.establish_center(0);
    reference.apply_adjacent_n_qubit(&gate, 8, 0).unwrap();

    assert_eq!(
        retried.truncation_discarded(),
        reference.truncation_discarded(),
        "the attempt left its booking behind"
    );
    assert_eq!(
        retried.truncation_angle(),
        reference.truncation_angle(),
        "the attempt left its truncation angle behind"
    );
    assert_eq!(retried.bond_high_water, reference.bond_high_water);
    for (site, (x, y)) in retried.sites.iter().zip(&reference.sites).enumerate() {
        assert_eq!(
            (x.bond_left, x.bond_right),
            (y.bond_left, y.bond_right),
            "site {site} shape"
        );
        assert!(x.data == y.data, "site {site} data differs");
    }
}

// End to end, which is what a caller sees: the error the whole run carries
// against the untruncated chain, and how close the reported total lands to it.
// The ungauged path read an infidelity of 3.566e-2 here against a booked
// 5.463e-2, so the state is 258 times further out than this one and the figure
// describing it misses by 53%.
#[test]
fn a_capped_run_lands_where_it_says_it_does() {
    let circuit = crate::circuits::brickwork_circuit(14, 24, 0xDEAD_BEEF);
    let n = circuit.num_qubits;

    let mut exact = MpsBackend::new(42, 1 << 20);
    exact.init(n, 0).unwrap();
    exact.apply_instructions(&circuit.instructions).unwrap();
    assert!(
        exact.truncation_discarded() < 1e-20,
        "the reference truncated"
    );

    let mut capped = MpsBackend::new(42, 64);
    capped.init(n, 0).unwrap();
    capped.apply_instructions(&circuit.instructions).unwrap();

    let overlap = exact.inner_product(&capped).unwrap().norm_sqr();
    let infidelity = 1.0
        - overlap
            / (exact.pauli_expectation(&[]).unwrap().re
                * capped.pauli_expectation(&[]).unwrap().re);
    assert!(
        infidelity < 1e-3,
        "the capped run sits {infidelity:.6e} from the untruncated one"
    );

    // The total sums one figure per cut, so it answers for the accumulation
    // and is not owed exactness here, only the right size.
    let booked = capped.truncation_discarded();
    assert!(
        (infidelity - booked).abs() < 0.1 * booked,
        "booked {booked:.6e} against a realized {infidelity:.6e}"
    );
}

// The construction default cuts at 1e-12 of the largest value, and what such
// a cut books is what it loses only against an orthonormal environment. At
// 12 qubits an ungauged cut of that size still lands at rounding, which is
// what made a threshold below which the gauge could be skipped look right;
// at 18 qubits the ungauged bond-512 environment turns the same cut into an
// infidelity of 4.1e-8 booked as 6.9e-26. The floor is the rounding of two
// f64 runs of a thousand gates, which the booked figure cannot answer for.
#[test]
fn a_default_epsilon_cut_books_what_it_loses_at_width() {
    // The 18-qubit arm runs every cut through the in-crate sweep without
    // `parallel` and takes minutes there, so that arm is measured with faer.
    let widths: &[usize] = if cfg!(feature = "parallel") {
        &[12, 16, 18]
    } else {
        &[12, 16]
    };
    for &n in widths {
        let circuit = crate::circuits::brickwork_circuit(n, 24, 0xDEAD_BEEF);

        let mut sv = crate::backend::statevector::StatevectorBackend::new(42);
        sv.init(n, 0).unwrap();
        sv.apply_instructions(&circuit.instructions).unwrap();
        let reference = sv.export_statevector().unwrap();

        let b = mps_after(&circuit, 1 << 20);
        let v = b.export_statevector().unwrap();
        let inner: Complex64 = reference.iter().zip(&v).map(|(r, x)| r.conj() * x).sum();
        let infidelity = 1.0 - inner.norm_sqr();
        let booked = b.truncation_discarded();
        assert!(
            infidelity <= 10.0 * booked + 1e-13,
            "{n} qubits: realized {infidelity:.3e} against a booked {booked:.3e}"
        );
    }
}

// A 24-layer brickwork carried on by ten Hadamard and CX ladders: the bonds
// saturate the width, so every cut runs in gauge and the run books a total the
// statevector can be held against.
fn brickwork_then_ladders(n: usize) -> Circuit {
    let mut circuit = crate::circuits::brickwork_circuit(n, 24, 0xDEAD_BEEF);
    for _ in 0..10 {
        for q in 0..n {
            circuit.add_gate(Gate::H, &[q]);
        }
        for q in 0..n - 1 {
            circuit.add_gate(Gate::Cx, &[q, q + 1]);
        }
    }
    circuit
}

// What the reported total answers for is the squared 2-norm error. Uncapped,
// the run below lands 6.07e-13 from the statevector, whose square 3.68e-25 is
// what the booked 3.57e-25 covers; under a cap of 80 the pair reads 5.42e-2
// against 6.39e-2. Comparing the booked figure against the distance itself
// reads twelve orders too small.
#[test]
fn a_gauged_run_lands_where_its_booked_weight_says() {
    let n = 14;
    let circuit = brickwork_then_ladders(n);

    let mut sv = crate::backend::statevector::StatevectorBackend::new(42);
    sv.init(n, 0).unwrap();
    sv.apply_instructions(&circuit.instructions).unwrap();
    let reference = sv.export_statevector().unwrap();

    for cap in [80usize, 1 << 20] {
        let b = mps_after(&circuit, cap);
        assert!(b.center.is_some(), "cap {cap} never drove the policy");
        assert_eq!(b.qr_discarded, 0.0, "cap {cap}: the walk dropped a column");

        let booked = b.truncation_discarded();
        assert!(booked > 0.0, "cap {cap} never truncated");
        let v = b.export_statevector().unwrap();
        let realized: f64 = reference
            .iter()
            .zip(&v)
            .map(|(r, x)| (r - x).norm_sqr())
            .sum();
        assert!(
            realized < 1.5 * booked && booked < 1.5 * realized,
            "cap {cap} booked {booked:.3e} against a realized {realized:.3e}"
        );
    }
}

// The row `mps/brickwork_d24/b256/12` prices the two-site update at bond with
// neither the cap nor the walk, so the fixture has to peak under the rank at
// which a threshold cut takes the center as well as under its cap. Held
// against the constant itself: lowering it to the fixture's peak would put the
// walk back on every cut of the row.
#[test]
fn the_ungauged_bench_row_stays_off_the_walk() {
    let b = mps_after(
        &crate::circuits::brickwork_circuit(12, 24, 0xDEAD_BEEF),
        256,
    );
    let peak = b.current_max_bond_dim();
    assert!(
        (2..GAUGE_RANK).contains(&peak),
        "peak bond {peak} leaves the row off the ungauged path"
    );
    assert_eq!(b.center, None, "the row recorded a center");
    assert_eq!(b.center_steps, 0, "the row walked");
    assert!(
        b.truncation_discarded() < 1e-20,
        "the row truncates, so it prices the cap"
    );
}

// Ten-qubit brickwork at depth 6 widens the middle cut to bond 8, so a cap of
// 64 holds it whole and a cap of 4 cuts real weight.
#[test]
fn a_run_that_never_cuts_weight_reports_exact_at_any_cap() {
    let circuit = crate::circuits::brickwork_circuit(10, 6, 42);
    let mut b = MpsBackend::new(42, 64);
    sim::run_on(&mut b, &circuit).unwrap();
    let bond = b.bond_report().unwrap();
    assert!(bond.peak > 1 && !bond.saturated(), "{bond:?}");
    assert_eq!(b.exactness(), crate::metadata::Exactness::Exact);
}

#[test]
fn a_run_that_cuts_at_the_cap_reports_approximate() {
    let circuit = crate::circuits::brickwork_circuit(10, 6, 42);
    let mut b = MpsBackend::new(42, 4);
    sim::run_on(&mut b, &circuit).unwrap();
    assert!(b.bond_report().unwrap().saturated());
    match b.exactness() {
        crate::metadata::Exactness::Approximate {
            fidelity_lower_bound: Some(bound),
        } => assert!(bound < 1.0, "{bound}"),
        other => panic!("expected a reported bound, got {other:?}"),
    }
}

#[test]
fn exactness_holds_up_to_the_discard_bound() {
    let mut b = MpsBackend::new(42, 4);
    b.init(2, 0).unwrap();
    b.truncation_discarded = EXACT_DISCARD_BOUND;
    assert_eq!(b.exactness(), crate::metadata::Exactness::Exact);
    b.truncation_discarded = EXACT_DISCARD_BOUND.next_up();
    assert!(matches!(
        b.exactness(),
        crate::metadata::Exactness::Approximate {
            fidelity_lower_bound: Some(_)
        }
    ));
}

#[test]
fn min_fidelity_estimate_aborts_brickwork_before_last_gate() {
    let circuit = crate::circuits::brickwork_circuit(10, 24, 42);
    let len = circuit.instructions.len();
    assert!(len > 10);

    let mut step_unfloored = MpsBackend::new(42, 2);
    step_unfloored.init(circuit.num_qubits, 0).unwrap();
    let mut first_breach = None;
    for (idx, inst) in circuit.instructions.iter().enumerate() {
        step_unfloored.apply(inst).unwrap();
        let est = step_unfloored.fidelity_lower_bound();
        if est < 0.5 && first_breach.is_none() {
            first_breach = Some((idx, step_unfloored.truncation_discarded()));
        }
    }
    let (breach_idx, breach_discarded) =
        first_breach.expect("bond-2 brickwork should drop below 0.5");
    assert!(
        breach_idx < len - 1,
        "expected breach before last gate: {breach_idx} vs {len}"
    );
    let step_full_discarded = step_unfloored.truncation_discarded();
    assert!(breach_discarded < step_full_discarded);

    let limits = crate::limits::ResolvedLimits::resolve(Some(
        &crate::Limits::new().min_fidelity_estimate(0.5),
    ));
    let mut step_floored = MpsBackend::with_limits(42, 2, &limits);
    step_floored.init(circuit.num_qubits, 0).unwrap();
    let mut failed_at = None;
    for (idx, inst) in circuit.instructions.iter().enumerate() {
        if let Err(err) = step_floored.apply(inst) {
            assert!(
                matches!(
                    &err,
                    crate::PrismError::IncompatibleBackend { backend, reason }
                        if backend == "Mps" && reason.contains("min_fidelity_estimate")
                ),
                "{err:?}"
            );
            failed_at = Some(idx);
            break;
        }
    }
    assert_eq!(failed_at, Some(breach_idx));
    assert_eq!(step_floored.truncation_discarded(), breach_discarded);

    let mut batch_unfloored = MpsBackend::new(42, 2);
    batch_unfloored.init(circuit.num_qubits, 0).unwrap();
    batch_unfloored
        .apply_instructions(&circuit.instructions)
        .unwrap();
    let batch_full_discarded = batch_unfloored.truncation_discarded();

    let mut batch_floored = MpsBackend::with_limits(42, 2, &limits);
    batch_floored.init(circuit.num_qubits, 0).unwrap();
    let err = batch_floored
        .apply_instructions(&circuit.instructions)
        .unwrap_err();
    assert!(
        matches!(
            &err,
            crate::PrismError::IncompatibleBackend { backend, reason }
                if backend == "Mps" && reason.contains("min_fidelity_estimate")
        ),
        "{err:?}"
    );
    assert!(
        batch_floored.truncation_discarded() < batch_full_discarded,
        "batch run should abort mid-circuit: {} vs {}",
        batch_floored.truncation_discarded(),
        batch_full_discarded
    );
}

#[test]
fn min_fidelity_estimate_survives_cut_block_trial_rollback() {
    let n = 6;
    let mut circuit = Circuit::new(n, 0);
    for q in 0..n {
        circuit.add_gate(Gate::H, &[q]);
    }

    let mut gate = vec![ZERO; 64];
    for s in 0..8usize {
        let mut angle = 0.0;
        if s & 6 == 6 {
            angle += 2e-17;
        }
        if s & 3 == 3 {
            angle += 2e-13;
        }
        gate[s * 8 + s] = Complex64::from_polar(1.0, angle);
    }

    let limits = crate::limits::ResolvedLimits::resolve(Some(
        &crate::Limits::new().min_fidelity_estimate(0.999999),
    ));
    let mut retried = MpsBackend::with_limits(42, 64, &limits);
    retried.init(n, 0).unwrap();
    retried.apply_instructions(&circuit.instructions).unwrap();
    assert_eq!(retried.center, None);
    retried.apply_adjacent_n_qubit(&gate, 8, 0).unwrap();
    assert!(retried.center.is_some());

    let mut reference = mps_after(&circuit, 64);
    reference.establish_center(0);
    reference.apply_adjacent_n_qubit(&gate, 8, 0).unwrap();
    assert_eq!(
        retried.truncation_discarded(),
        reference.truncation_discarded()
    );
}

#[test]
fn min_fidelity_estimate_aborts_apply_n_qubit_gate_before_trailing_gates() {
    use crate::gates::McuData;

    let mut circuit = Circuit::new(4, 0);
    for q in 0..4 {
        circuit.add_gate(Gate::H, &[q]);
    }
    circuit.add_gate(Gate::Cx, &[0, 1]);
    circuit.add_gate(Gate::Cx, &[2, 3]);
    circuit.add_gate(
        Gate::Mcu(Box::new(McuData {
            num_controls: 2,
            mat: Gate::H.matrix_2x2(),
        })),
        &[0, 2, 3],
    );
    for _ in 0..4 {
        for q in 0..4 {
            circuit.add_gate(Gate::T, &[q]);
            circuit.add_gate(Gate::H, &[q]);
        }
        circuit.add_gate(Gate::Cx, &[0, 1]);
        circuit.add_gate(Gate::Cx, &[2, 3]);
        circuit.add_gate(Gate::Cx, &[1, 2]);
    }

    let mut unfloored = MpsBackend::new(42, 2);
    unfloored.init(4, 0).unwrap();
    unfloored.apply_instructions(&circuit.instructions).unwrap();
    let full_discarded = unfloored.truncation_discarded();
    assert!((1.0 - full_discarded).max(0.0) < 0.9999);

    let limits = crate::limits::ResolvedLimits::resolve(Some(
        &crate::Limits::new().min_fidelity_estimate(0.9999),
    ));
    let mut floored = MpsBackend::with_limits(42, 2, &limits);
    floored.init(4, 0).unwrap();
    let err = floored
        .apply_instructions(&circuit.instructions)
        .unwrap_err();
    assert!(
        matches!(
            &err,
            crate::PrismError::IncompatibleBackend { backend, .. } if backend == "Mps"
        ),
        "{err:?}"
    );
    assert!(
        floored.truncation_discarded() < full_discarded,
        "expected abort before trailing gates: {} vs {}",
        floored.truncation_discarded(),
        full_discarded
    );
}

#[test]
fn min_fidelity_estimate_one_aborts_tiny_truncation_past_exact_bound() {
    let limits = crate::limits::ResolvedLimits::resolve(Some(
        &crate::Limits::new().min_fidelity_estimate(1.0),
    ));

    for theta in [2e-10, 2e-7] {
        let mut circuit = Circuit::new(2, 0);
        circuit.add_gate(Gate::H, &[0]);
        circuit.add_gate(Gate::H, &[1]);
        circuit.add_gate(Gate::Rzz(theta), &[0, 1]);

        let mut unfloored = MpsBackend::new(42, 1);
        unfloored.init(2, 0).unwrap();
        unfloored.apply_instructions(&circuit.instructions).unwrap();
        assert!(unfloored.truncation_discarded() > EXACT_DISCARD_BOUND);
        assert!(matches!(
            unfloored.exactness(),
            crate::metadata::Exactness::Approximate { .. }
        ));

        let mut floored = MpsBackend::with_limits(42, 1, &limits);
        floored.init(2, 0).unwrap();
        let err = floored
            .apply_instructions(&circuit.instructions)
            .unwrap_err();
        assert!(
            matches!(
                &err,
                crate::PrismError::IncompatibleBackend { backend, reason }
                    if backend == "Mps"
                        && reason.contains("discarded ")
                        && reason.contains("min_fidelity_estimate floor 1")
            ),
            "theta={theta}: {err:?}"
        );
    }
}

fn tfim_trotter(n: usize, steps: usize, zz_angle: f64, x_angle: f64) -> Circuit {
    let mut circuit = Circuit::new(n, 0);
    for q in 0..n {
        circuit.add_gate(Gate::H, &[q]);
    }
    for _ in 0..steps {
        for parity in [0usize, 1] {
            for q in (parity..n - 1).step_by(2) {
                circuit.add_gate(Gate::Rzz(zz_angle), &[q, q + 1]);
            }
        }
        for q in 0..n {
            circuit.add_gate(Gate::Rx(x_angle), &[q]);
        }
    }
    circuit
}

#[test]
fn fubini_study_certificate_is_sound_on_coherent_trotter_and_qaoa() {
    let tfim = tfim_trotter(12, 16, 0.35, 0.25);
    let qaoa = crate::circuits::qaoa_circuit(10, 8, 42);

    let mut linear_heuristic_violated = false;

    for (label, circuit, caps) in [
        ("tfim_12q_s16", &tfim, &[2usize, 4, 8, 16, 32][..]),
        ("qaoa_10q_l8", &qaoa, &[2usize, 4, 8, 16][..]),
    ] {
        let mut sv = crate::backend::statevector::StatevectorBackend::new(42);
        sv.init(circuit.num_qubits, 0).unwrap();
        sv.apply_instructions(&circuit.instructions).unwrap();
        let exact_sv = sv.export_statevector().unwrap();

        for &cap in caps {
            let b = mps_after(circuit, cap);
            let mps_sv = b.export_statevector().unwrap();
            let overlap: Complex64 = exact_sv
                .iter()
                .zip(&mps_sv)
                .map(|(e, a)| e.conj() * a)
                .sum();
            let true_overlap = overlap.norm().min(1.0);
            let true_fidelity = true_overlap * true_overlap;
            let true_2norm_err = (2.0 * (1.0 - true_overlap)).max(0.0).sqrt();

            let cert_fidelity = b.fidelity_lower_bound();
            let cert_2norm = b.truncation_2norm_bound();

            assert!(
                cert_fidelity <= true_fidelity + 1e-12,
                "{label} cap {cap}: fidelity_lower_bound {cert_fidelity:.6e} > true {true_fidelity:.6e}"
            );
            assert!(
                cert_2norm + 1e-12 >= true_2norm_err,
                "{label} cap {cap}: truncation_2norm_bound {cert_2norm:.6e} < true {true_2norm_err:.6e}"
            );

            let linear_est = (1.0 - b.truncation_discarded()).max(0.0);
            if linear_est > true_fidelity + 1e-4 {
                linear_heuristic_violated = true;
            }
        }
    }

    assert!(
        linear_heuristic_violated,
        "expected coherent Trotter/QAOA fixtures to include a case where 1 - sum(d_i) violates soundness"
    );
}

#[test]
fn reset_truncation_tracking_zeroes_fubini_study_state() {
    let circuit = crate::circuits::brickwork_circuit(10, 12, 42);
    let mut b = MpsBackend::new(42, 4);
    b.init(10, 0).unwrap();
    b.apply_instructions(&circuit.instructions).unwrap();

    assert!(b.truncation_discarded() > 0.0);
    assert!(b.truncation_angle() > 0.0);
    assert!(b.truncation_2norm_bound() > 0.0);
    assert!(b.fidelity_lower_bound() < 1.0);

    b.reset_truncation_tracking();
    assert_eq!(b.truncation_discarded(), 0.0);
    assert_eq!(b.truncation_angle(), 0.0);
    assert_eq!(b.truncation_2norm_bound(), 0.0);
    assert_eq!(b.fidelity_lower_bound(), 1.0);
}

#[test]
fn min_fidelity_estimate_refuses_when_fubini_study_bound_drops_below_floor() {
    let tfim = tfim_trotter(12, 16, 0.35, 0.25);
    let unfloored = mps_after(&tfim, 8);
    let cert_bound = unfloored.fidelity_lower_bound();
    let linear_est = (1.0 - unfloored.truncation_discarded()).max(0.0);
    assert!(
        cert_bound < linear_est,
        "expected Fubini-Study bound {cert_bound} strictly below linear sum {linear_est}"
    );

    let floor = 0.5 * (cert_bound + linear_est);
    let limits = crate::limits::ResolvedLimits::resolve(Some(
        &crate::Limits::new().min_fidelity_estimate(floor),
    ));
    let mut floored = MpsBackend::with_limits(42, 8, &limits);
    floored.init(tfim.num_qubits, 0).unwrap();
    let err = floored.apply_instructions(&tfim.instructions).unwrap_err();
    assert!(
        matches!(
            &err,
            crate::PrismError::IncompatibleBackend { backend, reason }
                if backend == "Mps" && reason.contains("min_fidelity_estimate")
        ),
        "{err:?}"
    );
}
