mod assignment;
mod certify;
mod eigen;
mod handoff;
mod replay;
mod search;

use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::*;

fn rng(seed: u64) -> ChaCha8Rng {
    ChaCha8Rng::seed_from_u64(seed)
}

fn random_graph(n: usize, density: f64, rng: &mut ChaCha8Rng) -> Graph {
    let pairs = (0..n).flat_map(|u| (u + 1..n).map(move |v| (u, v)));
    let edges: Vec<_> = pairs.filter(|_| rng.random::<f64>() < density).collect();
    Graph::new(n, edges).unwrap()
}

fn cycle(n: usize) -> Graph {
    Graph::new(n, (0..n).map(|v| (v, (v + 1) % n))).unwrap()
}

fn complete(n: usize) -> Graph {
    Graph::new(n, (0..n).flat_map(|u| (u + 1..n).map(move |v| (u, v)))).unwrap()
}

fn copies(graph: &Graph, count: usize) -> Graph {
    let n = graph.num_vertices();
    let shifted = (0..count).flat_map(|c| {
        let edges = graph.edges().iter();
        edges.map(move |&(u, v)| (c * n + u as usize, c * n + v as usize))
    });
    Graph::new(count * n, shifted).unwrap()
}

fn assignment_of(n: usize, bits: u32) -> CutAssignment {
    CutAssignment::new((0..n).map(|v| (bits >> v & 1) as u8).collect()).unwrap()
}

fn exhaustive_maximum(graph: &Graph) -> u64 {
    let n = graph.num_vertices();
    (0..1u32 << n)
        .map(|bits| {
            let cut = graph.edges().iter();
            cut.filter(|&&(u, v)| (bits >> u ^ bits >> v) & 1 == 1)
                .count() as u64
        })
        .max()
        .unwrap()
}

fn fingerprint<'a>(cuts: impl IntoIterator<Item = &'a CutAssignment>) -> u64 {
    let sides = cuts.into_iter().flat_map(|cut| cut.sides());
    sides.fold(0xcbf2_9ce4_8422_2325, |hash, &side| {
        (hash ^ u64::from(side)).wrapping_mul(0x100_0000_01b3)
    })
}

/// Results of `run` on pools of one and four threads, or twice in a serial build.
fn on_two_pools<T: Send>(run: impl Fn() -> T + Sync) -> [T; 2] {
    #[cfg(feature = "parallel")]
    let on = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads);
        pool.build().unwrap().install(&run)
    };
    #[cfg(not(feature = "parallel"))]
    let on = |_: usize| run();
    [on(1), on(4)]
}
