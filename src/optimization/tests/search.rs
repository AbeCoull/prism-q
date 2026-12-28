use std::time::Duration;

use super::*;

fn short_schedule() -> SearchSchedule {
    SearchSchedule {
        sweeps: 60,
        forest_updates: 20,
        final_forest_updates: 20,
        restarts: 3,
        restart_forest_updates: 5,
        ..Default::default()
    }
}

#[test]
fn forest_update_is_optimal_over_its_vertices() {
    let mut draws = rng(42);
    for round in 0..120 {
        let n = 2 + round % 11;
        let graph = random_graph(n, [0.1, 0.25, 0.5, 0.9][round % 4], &mut draws);
        let mut search = LocalSearch::new(&graph).unwrap();
        let mut stream = SearchRng::forest(1, round);
        let mut cut = random_starts(n, 1, round as u64).remove(0);
        for _ in 0..5 {
            let before = cut.clone();
            search.forest_update(&mut cut, &mut stream);
            let members = search.last_forest();
            let inside = |v: &u32| members.contains(&(*v as usize));
            let internal = graph.edges().iter();
            let internal = internal.filter(|(u, v)| inside(u) && inside(v)).count();
            assert!(!members.is_empty() && internal < members.len());
            for v in (0..n).filter(|v| !members.contains(v)) {
                assert_eq!(cut.sides()[v], before.sides()[v]);
            }
            let best = (0..1u32 << members.len())
                .map(|bits| {
                    let mut sides = before.sides().to_vec();
                    for (i, &v) in members.iter().enumerate() {
                        sides[v] = (bits >> i & 1) as u8;
                    }
                    CutAssignment::new(sides).unwrap().cut_size(&graph)
                })
                .max();
            assert_eq!(Some(cut.cut_size(&graph)), best);
        }
    }
}

#[test]
fn a_forest_update_covers_whole_trees() {
    let path = Graph::new(40, (0..39).map(|v| (v, v + 1))).unwrap();
    let mut search = LocalSearch::new(&path).unwrap();
    let mut cut = CutAssignment::new(vec![0; 40]).unwrap();
    search.forest_update(&mut cut, &mut SearchRng::forest(0, 0));
    assert_eq!(cut.cut_size(&path), 39);
}

#[test]
fn polish_and_forest_updates_never_lower_the_cut() {
    let mut draws = rng(7);
    let graphs = [
        random_graph(300, 0.02, &mut draws),
        Graph::random_regular(300, 3, 1).unwrap(),
        Graph::random_regular(300, 4, 1).unwrap(),
        Graph::new(200, (1..200).map(|v| (0, v))).unwrap(),
    ];
    for graph in &graphs {
        let mut search = LocalSearch::new(graph).unwrap();
        for (i, mut cut) in random_starts(graph.num_vertices(), 4, 3)
            .into_iter()
            .enumerate()
        {
            let mut stream = SearchRng::forest(0, i);
            let mut score = cut.cut_size(graph);
            for _ in 0..40 {
                search.forest_update(&mut cut, &mut stream);
                let next = cut.cut_size(graph);
                assert!(next >= score);
                score = next;
            }
            search.polish(&mut cut);
            assert!(cut.cut_size(graph) >= score);
            assert!(cut.improving_vertices(graph).is_empty());
        }
    }
}

#[test]
fn small_graphs_stay_feasible_and_below_the_optimum() {
    let mut draws = rng(11);
    let mut optimal = 0;
    for round in 0..60 {
        let n = 1 + round % 13;
        let graph = random_graph(n, 0.35, &mut draws);
        let starts = random_starts(n, 3, round as u64);
        let result = improve_cuts(&graph, &starts, &short_schedule()).unwrap();
        verify_cut(&graph, &result.best, result.cut_size).unwrap();
        assert_eq!(result.best.sides()[0], 0);
        let optimum = exhaustive_maximum(&graph);
        assert!(result.cut_size <= optimum);
        optimal += usize::from(result.cut_size == optimum);
    }
    assert_eq!(optimal, 60);
}

#[test]
fn results_do_not_depend_on_threads_and_follow_the_seed() {
    let graph = Graph::random_regular(400, 5, 2).unwrap();
    let starts = random_starts(400, 9, 4);
    let run = |seed| {
        let schedule = SearchSchedule {
            seed,
            ..short_schedule()
        };
        let mut result = improve_cuts(&graph, &starts, &schedule).unwrap();
        result.timings = StageTimings::default();
        result
    };
    let [one, four] = on_two_pools(|| run(5));
    assert_eq!(one, four);
    assert_ne!(one.candidates, run(6).candidates);
    let finalists = one.candidates.iter().filter(|c| c.restarted.is_some());
    assert_eq!(finalists.count(), 4);
}

#[test]
fn degenerate_graphs_are_searched() {
    for n in [0, 1, 7] {
        let graph = Graph::new(n, []).unwrap();
        let result = improve_cuts(&graph, &random_starts(n, 2, 0), &short_schedule()).unwrap();
        assert_eq!(
            (result.cut_size, result.best.len(), result.winner),
            (0, n, 0)
        );
    }
    let isolated = Graph::new(9, [(2, 5), (5, 7)]).unwrap();
    let result = improve_cuts(&isolated, &random_starts(9, 2, 0), &short_schedule()).unwrap();
    assert_eq!(result.cut_size, 2);
}

#[test]
fn an_expired_time_limit_keeps_the_greedy_cut() {
    let graph = Graph::random_regular(100, 3, 2).unwrap();
    let schedule = SearchSchedule {
        time_limit: Some(Duration::ZERO),
        ..Default::default()
    };
    let result = improve_cuts(&graph, &random_starts(100, 3, 0), &schedule).unwrap();
    assert_eq!(result.termination, Termination::TimeLimit);
    let best = result.candidates.iter().map(|c| c.greedy).max().unwrap();
    assert_eq!(verify_cut(&graph, &result.best, best).unwrap(), 150 - best);
    assert!(result.candidates.iter().all(|c| c.annealed.is_none()));
}

#[test]
fn skipped_stages_leave_no_score() {
    let graph = Graph::random_regular(50, 3, 2).unwrap();
    let schedule = SearchSchedule {
        sweeps: 0,
        forest_updates: 0,
        finalists: 0,
        ..Default::default()
    };
    let result = improve_cuts(&graph, &random_starts(50, 3, 0), &schedule).unwrap();
    assert_eq!(result.termination, Termination::Completed);
    for candidate in &result.candidates {
        assert!(candidate.greedy >= candidate.initial);
        assert_eq!(
            (candidate.annealed, candidate.forest, candidate.restarted),
            (None, None, None)
        );
    }
}

#[test]
fn unsupported_searches_are_rejected() {
    let graph = cycle(5);
    let starts = random_starts(5, 1, 0);
    let run = |graph: &Graph, starts: &[CutAssignment], temperature| {
        let schedule = SearchSchedule {
            final_temperature: temperature,
            ..short_schedule()
        };
        improve_cuts(graph, starts, &schedule).is_err()
    };
    assert!(!run(&graph, &starts, 0.1));
    assert!(run(&graph, &[], 0.1));
    assert!(run(&graph, &random_starts(4, 1, 0), 0.1));
    assert!(run(&graph, &starts, 0.0) && run(&graph, &starts, f64::NAN));
    let weighted = graph
        .clone()
        .with_weights(vec![1.0, 1.0, 2.0, 1.0, 1.0])
        .unwrap();
    assert!(run(&weighted, &starts, 0.1));
}
