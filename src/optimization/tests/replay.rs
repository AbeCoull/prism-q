use super::*;

const VERTICES: usize = 300;

struct Xorshift(u64);

impl Xorshift {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 32) as u32
    }

    fn choice(&mut self, n: usize) -> usize {
        ((u64::from(self.next()) * n as u64) >> 32) as usize
    }
}

/// A Hamiltonian cycle with a random perfect matching, then 32 random cuts.
fn instance() -> (Graph, Vec<CutAssignment>) {
    let mut rng = Xorshift(0x243f_6a88_85a3_08d3);
    let mut order: Vec<usize> = (0..VERTICES).collect();
    let matching = loop {
        for i in (1..VERTICES).rev() {
            order.swap(i, rng.choice(i + 1));
        }
        let pairs = order.chunks(2).map(|p| (p[0].min(p[1]), p[0].max(p[1])));
        let pairs: Vec<_> = pairs.collect();
        if pairs
            .iter()
            .all(|(u, v)| ![1, VERTICES - 1].contains(&(v - u)))
        {
            break pairs;
        }
    };
    let ring = (0..VERTICES - 1).map(|v| (v, v + 1));
    let edges = ring.chain([(0, VERTICES - 1)]).chain(matching);
    let graph = Graph::new(VERTICES, edges).unwrap();
    let starts = (0..32)
        .map(|_| (0..VERTICES).map(|_| (rng.next() & 1) as u8).collect())
        .map(|sides| CutAssignment::new(sides).unwrap())
        .collect();
    (graph, starts)
}

/// The constants come from an independent C++ implementation of the same stages, run on
/// this instance. They pin the generator, the visiting order and the tie rules.
#[test]
fn stages_replay_the_reference_implementation() {
    let (graph, mut cuts) = instance();
    assert_eq!(fingerprint(&cuts), 0x9b72_44db_e90b_3160);
    let schedule = SearchSchedule::default();
    let mut search = LocalSearch::new(&graph).unwrap();
    let mut history = vec![CandidateHistory::default(); cuts.len()];

    for (i, (cut, history)) in cuts.iter_mut().zip(&mut history).enumerate() {
        history.initial = cut.cut_size(&graph);
        search.polish(cut);
        history.greedy = cut.cut_size(&graph);
        search.anneal(cut, &mut SearchRng::annealing(0, i), 800, 0.53, 0.075, None);
        history.annealed = Some(cut.cut_size(&graph));
    }
    assert_eq!(fingerprint(&cuts), 0x989c_939c_9b09_fc26);

    for (i, (cut, history)) in cuts.iter_mut().zip(&mut history).enumerate() {
        let mut rng = SearchRng::forest(0, i);
        search.reset_forest_order();
        for _ in 0..schedule.forest_updates {
            search.forest_update(cut, &mut rng);
        }
        search.polish(cut);
        history.forest = Some(cut.cut_size(&graph));
    }
    assert_eq!(fingerprint(&cuts), 0xb58e_1036_bd1d_51f8);

    let mut ranking: Vec<usize> = (0..cuts.len()).collect();
    ranking.sort_by_key(|&i| std::cmp::Reverse(history[i].forest));
    for (rank, &i) in ranking[..schedule.finalists].iter().enumerate() {
        let mut rng = SearchRng::restarts(0, rank);
        assert!(search.restarts(&mut cuts[i], &mut rng, &schedule, None));
        history[i].restarted = Some(cuts[i].cut_size(&graph));
    }
    assert_eq!(fingerprint(&cuts), 0x9f25_b58c_dd4b_d90a);

    let (graph, starts) = instance();
    let result = improve_cuts(&graph, &starts, &schedule).unwrap();
    assert_eq!(result.candidates, history);
    assert_eq!(
        (result.cut_size, result.termination),
        (409, Termination::Completed)
    );
    verify_cut(&graph, &result.best, 409).unwrap();
}

#[test]
fn certificate_trace_matches_the_reference_implementation() {
    let (graph, _) = instance();
    let CutBound::Certified(certificate) = cubic_cut_bound(&graph, 60) else {
        panic!("the instance has odd cycles");
    };
    assert_eq!(certificate.trace, 8_034_359_129_018_392_437_938);
    certificate.verify(&graph).unwrap();
}
