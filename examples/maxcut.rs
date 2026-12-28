//! Cut a random cubic graph with exact QAOA correlations as the guide of a classical search.

use prism_q::PrismError;
use prism_q::engines::chronos::ChronosOptions;
use prism_q::graphs::Graph;
use prism_q::optimization::{ClassicalStart, CutBound, MaxCut, MaxCutOptions};

fn main() -> Result<(), PrismError> {
    let graph = Graph::random_regular(1000, 3, 42)?;
    let problem = MaxCut::new(graph)?;
    let mut solver = problem.clone().compile(4, &ChronosOptions::default())?;
    println!("{}\n", solver.report());

    let (mut beta, mut gamma) = (vec![0.52, 0.42, 0.29, 0.17], vec![0.38, 0.58, 0.76, 0.89]);
    let rate = 0.18 / solver.graph().num_edges() as f64;
    for step in 0..=60 {
        let (value, by_beta, by_gamma) =
            solver.compiled().expected_cut_and_gradient(&beta, &gamma)?;
        if step % 20 == 0 {
            println!("step {step:>2}: mean cut of the QAOA state {value:.3}");
        }
        for (angles, slope) in [(&mut beta, by_beta), (&mut gamma, by_gamma)] {
            for (angle, slope) in angles.iter_mut().zip(slope) {
                *angle += rate * slope;
            }
        }
    }

    let options = MaxCutOptions::default()
        .with_candidates(16)
        .with_seed(105)
        .with_upper_bound();
    let solution = solver.solve(&beta, &gamma, &options)?;
    println!(
        "\nbest cut found: {} of {} edges, proven upper bound {}",
        solution.cut_size,
        solution.num_edges,
        solution.upper_bound()
    );
    if let Some(CutBound::Certified(certificate)) = &solution.bound {
        certificate.verify(solver.graph())?;
        println!("the certificate checks out against the graph");
    }

    // The same search from starts that never saw a circuit.
    for start in [ClassicalStart::Spectral, ClassicalStart::Random] {
        let classical = problem.solve_classical(start, &options)?;
        println!("{start:?} start: {}", classical.cut_size);
    }
    Ok(())
}
