//! Replay of a recorded 10,000-vertex run. `PRISM_MAXCUT_HANDOFF` names the directory with
//! its graph, starts, scores and assignments.

use std::path::PathBuf;
use std::time::Instant;

use super::*;

const FAMILY: usize = 32;

fn read(name: &str) -> Vec<u8> {
    let directory = std::env::var_os("PRISM_MAXCUT_HANDOFF")
        .expect("PRISM_MAXCUT_HANDOFF names the reference directory");
    let path = PathBuf::from(directory).join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn read_text(name: &str) -> String {
    String::from_utf8(read(name)).unwrap()
}

fn graph() -> Graph {
    Graph::from_csv(&read_text("graph.csv"), None).unwrap()
}

#[test]
#[ignore = "reads the reference directory named by PRISM_MAXCUT_HANDOFF"]
fn frozen_starts_replay_every_recorded_score() {
    let graph = graph();
    let n = graph.num_vertices();
    let starts: Vec<CutAssignment> = read("starts.bin")
        .chunks(n)
        .map(|row| CutAssignment::new(row.to_vec()).unwrap())
        .collect();
    let recorded = read_text("scores.csv");
    let recorded: Vec<Vec<u64>> = recorded
        .lines()
        .skip(1)
        .map(|row| row.split(',').skip(2).map(|x| x.parse().unwrap()).collect())
        .collect();
    assert_eq!((starts.len(), recorded.len()), (3 * FAMILY, 3 * FAMILY));
    let winners = ["maxcut", "graph_only", "random_start"];
    let families = starts.chunks(FAMILY).zip(recorded.chunks(FAMILY));
    for ((starts, recorded), winner) in families.zip(winners) {
        let result = improve_cuts(&graph, starts, &SearchSchedule::default()).unwrap();
        for (i, (found, recorded)) in result.candidates.iter().zip(recorded).enumerate() {
            let forest = found.forest.unwrap();
            let found = [
                found.initial,
                found.greedy,
                found.annealed.unwrap(),
                forest,
                found.restarted.unwrap_or(forest),
            ];
            assert_eq!(found, recorded[..], "{winner} start {i}");
        }
        let expected = read_text(&format!("{winner}_assignment.csv"));
        assert_eq!(result.best, CutAssignment::from_csv(&expected, n).unwrap());
        verify_cut(&graph, &result.best, result.cut_size).unwrap();
        println!(
            "{winner}: start {} cuts {}, {:?}",
            result.winner, result.cut_size, result.timings
        );
    }
}

#[test]
#[ignore = "reads the reference directory named by PRISM_MAXCUT_HANDOFF"]
fn frozen_graph_reproduces_the_recorded_bound() {
    let graph = graph();
    let mut recorded = None;
    for (degree, bound) in [(60, 14_409), (SpectralCertificate::DEFAULT_DEGREE, 14_391)] {
        let begin = Instant::now();
        let CutBound::Certified(certificate) = cubic_cut_bound(&graph, degree) else {
            panic!("the reference graph has a certificate");
        };
        println!("{certificate:?} in {:?}", begin.elapsed());
        assert_eq!((certificate.degree, certificate.bound), (degree, bound));
        recorded.get_or_insert(certificate);
    }
    let recorded = SpectralCertificate {
        r_numerator: 14_181,
        r_denominator: 5_000,
        ..recorded.unwrap()
    };
    assert_eq!(recorded.trace.to_string(), read_text("norm.txt").trim());
    recorded.verify(&graph).unwrap();
}

#[test]
#[ignore = "reads the reference directory named by PRISM_MAXCUT_HANDOFF"]
fn fresh_starts_reach_the_quality_of_the_recorded_ones() {
    let graph = graph();
    let probabilities = read_text("probabilities.csv");
    let guide: Vec<f64> = probabilities
        .lines()
        .skip(1)
        .zip(graph.edges())
        .map(|(row, &(u, v))| {
            let fields: Vec<&str> = row.split(',').collect();
            assert_eq!((fields[0], fields[1]), (&*u.to_string(), &*v.to_string()));
            1.0 - 2.0 * fields[2].parse::<f64>().unwrap()
        })
        .collect();
    for (name, guide) in [("guided", guide), ("graph", vec![-1.0; graph.num_edges()])] {
        let begin = Instant::now();
        let starts = spectral_starts(&graph, &guide, &SpectralOptions::default()).unwrap();
        let elapsed = begin.elapsed();
        let pairs = &starts.eigenpairs;
        let worst = pairs.residuals.iter().fold(0.0f64, |m, &r| m.max(r));
        println!(
            "{name}: {} products, residual {worst:.1e}, top {:.9} to {:.9}, {elapsed:?}",
            pairs.products, pairs.values[0], pairs.values[15]
        );
        assert!(pairs.converged);
        let result = improve_cuts(&graph, &starts.assignments, &SearchSchedule::default()).unwrap();
        let mean = |score: fn(&CandidateHistory) -> u64| {
            let total: u64 = result.candidates.iter().map(score).sum();
            total as f64 / result.candidates.len() as f64
        };
        println!(
            "{name}: start {} cuts {}, mean initial {:.1}, mean forest {:.1}, {:?}",
            result.winner,
            result.cut_size,
            mean(|c| c.initial),
            mean(|c| c.forest.unwrap()),
            result.timings
        );
        assert!(mean(|c| c.initial) > 13_000.0 && result.cut_size > 13_780);
    }
}
