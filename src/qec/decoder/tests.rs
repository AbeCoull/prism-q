use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::*;
use crate::qec::{QecBasis, QecCircuitNoise, QecOptions, QecProgram, run_qec_program};

/// Growth by whole rounds: every active cluster rescans all of its edges, then every
/// unsaturated one grows by the smallest slack. Returns the lowest detector of the first
/// cluster that cannot grow.
fn decode_reference(
    decoder: &UnionFindDecoder,
    weights: &[f64],
    row: &[u64],
) -> std::result::Result<Vec<u64>, u32> {
    let n = decoder.num_detectors;
    let edges = weights.len();
    let mut out = vec![0u64; decoder.obs_words];
    let mut defect: Vec<bool> = (0..n).map(|v| row[v / 64] >> (v % 64) & 1 == 1).collect();
    let mut cluster: Vec<usize> = (0..n).collect();
    let mut members: Vec<Vec<usize>> = (0..n).map(|v| vec![v]).collect();
    let mut odd = defect.clone();
    let mut boundary_edge = vec![EDGE_NONE; n];
    let mut growth = vec![0.0f64; edges];
    let mut saturated = vec![false; edges];
    let mut count = vec![0u8; edges];
    let incident = |v: usize| {
        &decoder.adj_edge[decoder.adj_offsets[v] as usize..decoder.adj_offsets[v + 1] as usize]
    };

    let mut active: Vec<usize> = (0..n).filter(|&v| defect[v]).collect();
    loop {
        let mut live: Vec<usize> = Vec::new();
        for &v in &active {
            let c = cluster[v];
            if odd[c] && boundary_edge[c] == EDGE_NONE && !live.contains(&c) {
                live.push(c);
            }
        }
        active = live;
        if active.is_empty() {
            break;
        }

        let mut touched: Vec<usize> = Vec::new();
        for &c in &active {
            let mut grew = false;
            for &v in &members[c] {
                for &edge in incident(v) {
                    let e = edge as usize;
                    if saturated[e] {
                        continue;
                    }
                    grew = true;
                    if count[e] == 0 {
                        touched.push(e);
                    }
                    count[e] += 1;
                }
            }
            if !grew {
                return Err(*members[c].iter().min().unwrap() as u32);
            }
        }
        let delta = touched
            .iter()
            .map(|&e| (weights[e] - growth[e]) / f64::from(count[e]))
            .fold(f64::INFINITY, f64::min);
        let mut fused: Vec<usize> = Vec::new();
        for &e in &touched {
            growth[e] += f64::from(count[e]) * delta;
            count[e] = 0;
            if growth[e] + GROWTH_EPS >= weights[e] {
                saturated[e] = true;
                fused.push(e);
            }
        }
        fused.sort_unstable();
        for e in fused {
            let a = cluster[decoder.edge_u[e] as usize];
            if decoder.edge_v[e] == BOUNDARY {
                boundary_edge[a] = boundary_edge[a].min(e as u32);
                continue;
            }
            let b = cluster[decoder.edge_v[e] as usize];
            if a != b {
                let moved = std::mem::take(&mut members[b]);
                for &v in &moved {
                    cluster[v] = a;
                }
                members[a].extend(moved);
                odd[a] ^= odd[b];
                boundary_edge[a] = boundary_edge[a].min(boundary_edge[b]);
            }
        }
    }

    let mut correct = |e: usize| {
        for (word, mask) in out
            .iter_mut()
            .zip(&decoder.edge_obs[e * decoder.obs_words..])
        {
            *word ^= mask;
        }
    };
    let mut reached = vec![false; n];
    for c in 0..n {
        if members[c].is_empty() {
            continue;
        }
        let start = match boundary_edge[c] {
            EDGE_NONE => *members[c].iter().min().unwrap(),
            edge => decoder.edge_u[edge as usize] as usize,
        };
        reached[start] = true;
        let mut tree: Vec<(usize, usize, usize)> = Vec::new();
        let mut stack = vec![start];
        while let Some(v) = stack.pop() {
            for &edge in incident(v) {
                let e = edge as usize;
                if !saturated[e] || decoder.edge_v[e] == BOUNDARY {
                    continue;
                }
                let other = (decoder.edge_u[e] ^ decoder.edge_v[e]) as usize ^ v;
                if !std::mem::replace(&mut reached[other], true) {
                    tree.push((other, e, v));
                    stack.push(other);
                }
            }
        }
        for &(v, e, parent) in tree.iter().rev() {
            if std::mem::take(&mut defect[v]) {
                defect[parent] ^= true;
                correct(e);
            }
        }
        if defect[start] {
            correct(boundary_edge[c] as usize);
        }
    }
    Ok(out)
}

/// The same graph with one observable per edge, so a prediction is the correction itself.
fn with_edge_observables(decoder: &UnionFindDecoder) -> UnionFindDecoder {
    let edges = decoder.edge_u.len();
    let words = edges.div_ceil(64);
    let mut edge_obs = vec![0u64; edges * words];
    for e in 0..edges {
        edge_obs[e * words + e / 64] = 1 << (e % 64);
    }
    UnionFindDecoder {
        num_observables: edges,
        obs_words: words,
        edge_obs,
        ..decoder.clone()
    }
}

/// The decoder under each growth method, whichever its weights select.
fn both_methods(decoder: &UnionFindDecoder) -> [(UnionFindDecoder, DecodeScratch); 2] {
    [false, true].map(|by_rounds| {
        let decoder = UnionFindDecoder {
            by_rounds,
            ..decoder.clone()
        };
        let scratch = decoder.scratch();
        (decoder, scratch)
    })
}

/// Decode one shot, mapping a stuck one to its detector.
fn decode(
    decoder: &UnionFindDecoder,
    weights: &[f64],
    row: &[u64],
    scratch: &mut DecodeScratch,
) -> std::result::Result<Vec<u64>, u32> {
    let mut out = vec![0u64; decoder.obs_words];
    decoder
        .decode_shot_with_weights(weights, row, &mut out, scratch)
        .map(|()| out)
        .map_err(|stuck| stuck.detector)
}

/// The mechanisms of `model` flipping at most two detectors. A color code has no
/// graphlike decomposition, so some of its sampled syndromes are stuck on this graph.
fn graphlike_part(model: &DetectorErrorModel) -> DetectorErrorModel {
    let text: String = model
        .to_text()
        .lines()
        .filter(|line| line.matches(" D").count() <= 2)
        .flat_map(|line| [line, "\n"])
        .collect();
    DetectorErrorModel::from_text(&text).unwrap()
}

fn assert_memory_corrections_match(label: &str, program: QecProgram, shots: usize) {
    let mut program = program;
    program.set_options(QecOptions {
        shots,
        seed: 42,
        keep_measurements: false,
        ..QecOptions::default()
    });
    let model = program.detector_error_model().unwrap();
    let model = model
        .decompose_graphlike()
        .unwrap_or_else(|_| graphlike_part(&model));
    let decoder = with_edge_observables(&UnionFindDecoder::from_model(&model).unwrap());
    let weights = &decoder.edge_weight;
    let detectors = run_qec_program(&program).unwrap().detectors;
    let mut methods = both_methods(&decoder);
    let words = decoder.num_detectors.div_ceil(64);
    for (shot, row) in detectors.as_shot_major().chunks_exact(words).enumerate() {
        let want = decode_reference(&decoder, weights, row);
        for (decoder, scratch) in &mut methods {
            let got = decode(decoder, weights, row, scratch);
            assert_eq!(got, want, "{label} shot {shot}");
        }
    }
}

fn memory_noise(p: f64) -> [(&'static str, QecCircuitNoise); 2] {
    let phenomenological = QecCircuitNoise {
        before_measure_flip_probability: p,
        before_round_data_depolarization: p,
        ..QecCircuitNoise::default()
    };
    [
        ("circuit", QecCircuitNoise::uniform(p)),
        ("phenomenological", phenomenological),
    ]
}

#[test]
fn growth_matches_the_reference_on_memories() {
    for p in [1e-3, 5e-3, 2e-2, 8e-2] {
        for (kind, noise) in memory_noise(p) {
            for (d, shots) in [(3, 2000), (5, 1000), (9, 200)] {
                let repetition = QecProgram::repetition_memory(d, d, &noise).unwrap();
                assert_memory_corrections_match(
                    &format!("repetition d{d} {kind} p{p}"),
                    repetition,
                    shots,
                );
                for basis in [QecBasis::X, QecBasis::Z] {
                    let surface = QecProgram::surface_memory(d, d, basis, &noise).unwrap();
                    assert_memory_corrections_match(
                        &format!("surface d{d} {basis:?} {kind} p{p}"),
                        surface,
                        shots,
                    );
                }
            }
            let color = QecProgram::color_memory(5, 3, QecBasis::Z, &noise).unwrap();
            assert_memory_corrections_match(&format!("color d5 {kind} p{p}"), color, 500);
        }
    }
}

fn random_decoder(rng: &mut ChaCha8Rng) -> UnionFindDecoder {
    let vertices = rng.random_range(1..24usize);
    let edges = rng.random_range(0..3 * vertices);
    let boundary_share = [0.0, 0.05, 0.3][rng.random_range(0..3usize)];
    let mut pairs: Vec<(u32, u32)> = (0..edges)
        .filter_map(|_| {
            let u = rng.random_range(0..vertices as u32);
            let v = rng.random_range(0..vertices as u32);
            if rng.random::<f64>() < boundary_share {
                Some((u, BOUNDARY))
            } else {
                (u != v).then_some((u.min(v), u.max(v)))
            }
        })
        .collect();
    pairs.sort_unstable();
    pairs.dedup();
    for i in (1..pairs.len()).rev() {
        pairs.swap(i, rng.random_range(0..=i));
    }
    let (edge_u, edge_v): (Vec<u32>, Vec<u32>) = pairs.into_iter().unzip();
    let weights = vec![0.0; edge_u.len()];
    with_edge_observables(&UnionFindDecoder::from_edge_weights(
        vertices,
        0,
        edge_u,
        edge_v,
        weights,
        Vec::new(),
        None,
    ))
}

// Weights from a short list tie often, zero included; the rest are distinct.
#[test]
fn growth_matches_the_reference_on_random_graphs() {
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    let mut stuck = 0;
    let mut decoded = 0;
    for graph in 0..4000 {
        let decoder = random_decoder(&mut rng);
        let tied = [0.0, 0.5, 1.0][graph % 3];
        let weights: Vec<f64> = (0..decoder.edge_u.len())
            .map(|_| {
                if rng.random::<f64>() < tied {
                    [0.0, 0.1, 0.2, 0.3, 1.0, 2.0][rng.random_range(0..6usize)]
                } else {
                    rng.random_range(0.0..8.0)
                }
            })
            .collect();
        let mut methods = both_methods(&decoder);
        for shot in 0..16 {
            let rate = [0.1, 0.3, 0.6][shot % 3];
            let row = (0..decoder.num_detectors)
                .filter(|_| rng.random::<f64>() < rate)
                .fold(0u64, |row, v| row | 1 << v);
            let want = decode_reference(&decoder, &weights, &[row]);
            for (decoder, scratch) in &mut methods {
                let got = decode(decoder, &weights, &[row], scratch);
                assert_eq!(got, want, "graph {graph} shot {shot}");
            }
            match want {
                Ok(_) => decoded += 1,
                Err(_) => stuck += 1,
            }
        }
    }
    assert!(
        stuck > 1000 && decoded > 1000,
        "{stuck} stuck, {decoded} decoded"
    );
}

#[test]
fn simultaneous_stuck_clusters_name_the_first_still_growing() {
    // The paths 0-2-5 and 3-1-4 both run out of edges at time 2.5. Detectors 0 and 2
    // pair off at 0.5, so only 5 still grows there and 1 comes first.
    let decoder = with_edge_observables(&UnionFindDecoder::from_edge_weights(
        6,
        0,
        vec![0, 2, 1, 1],
        vec![2, 5, 3, 4],
        vec![1.0, 3.0, 5.0, 5.0],
        Vec::new(),
        None,
    ));
    let row = [0b11_1111u64];
    let weights = &decoder.edge_weight;
    assert_eq!(decode_reference(&decoder, weights, &row), Err(1));
    for (decoder, mut scratch) in both_methods(&decoder) {
        assert_eq!(decode(&decoder, weights, &row, &mut scratch), Err(1));
    }
}

#[test]
fn vanishing_probability_edges_still_saturate() {
    let model = DetectorErrorModel::from_text("error(1e-310) D0 D1\nerror(1e-310) D1 L0\n");
    let decoder = UnionFindDecoder::from_model(&model.unwrap()).unwrap();
    let detectors = PackedShots::from_shot_major(vec![0b01, 0b10, 0b11], 3, 2);
    let predicted = decoder.decode_packed(&detectors).unwrap();
    assert_eq!(predicted.raw_data(), [1, 1, 0]);
}

#[test]
fn event_scans_stay_linear_when_one_batch_fuses_a_whole_chain() {
    for n in [250usize, 1000, 4001] {
        let decoder = with_edge_observables(&UnionFindDecoder::from_edge_weights(
            n,
            0,
            (0..n as u32).collect(),
            (1..n as u32).chain([BOUNDARY]).collect(),
            vec![1.0; n],
            Vec::new(),
            None,
        ));
        let mut row = vec![u64::MAX; n.div_ceil(64)];
        if n % 64 != 0 {
            row[n / 64] = (1 << (n % 64)) - 1;
        }
        let weights = &decoder.edge_weight;
        let [(decoder, mut scratch), _] = both_methods(&decoder);
        assert_eq!(
            decode(&decoder, weights, &row, &mut scratch),
            decode_reference(&decoder, weights, &row)
        );
        assert!(scratch.scans <= 3 * n, "{} scans for {n}", scratch.scans);
    }
}

#[test]
fn first_batch_takes_near_ties_at_detectors_it_would_not_otherwise_reach() {
    // Edge 4 saturates first, at 0.5. Edges 1 and 3 follow 4e-10 later, within its
    // tolerance, and pair off every detector. Fused in a batch of their own they would
    // bring in 0 and 2, another 4e-10 behind, and close the cycle 0-1-2-3.
    let decoder = with_edge_observables(&UnionFindDecoder::from_edge_weights(
        6,
        0,
        vec![0, 0, 1, 2, 4],
        vec![3, 1, 2, 3, 5],
        vec![1.0 + 1.6e-9, 1.0 + 0.8e-9, 1.0 + 1.6e-9, 1.0 + 0.8e-9, 1.0],
        Vec::new(),
        None,
    ));
    let row = [0b11_1111u64];
    let weights = &decoder.edge_weight;
    let want = Ok(vec![0b1_1010]);
    assert_eq!(decode_reference(&decoder, weights, &row), want);
    for (decoder, mut scratch) in both_methods(&decoder) {
        assert_eq!(decode(&decoder, weights, &row, &mut scratch), want);
    }
}

#[test]
fn batches_start_at_a_saturation_and_not_at_an_event_queued_too_early() {
    // Detector 0 stops at 0.5, which delays edge 3 by 1e-9. Fused at its old time, it
    // would leave the two boundary edges within one tolerance of each other.
    let decoder = with_edge_observables(&UnionFindDecoder::from_edge_weights(
        3,
        0,
        vec![0, 0, 1, 0],
        vec![2, BOUNDARY, BOUNDARY, 1],
        vec![1.0, 1.0 + 1.2e-9, 1.0 + 2e-9, 1.0 + 2e-9],
        Vec::new(),
        None,
    ));
    let row = [0b111u64];
    let weights = &decoder.edge_weight;
    let want = Ok(vec![0b101]);
    assert_eq!(decode_reference(&decoder, weights, &row), want);
    for (decoder, mut scratch) in both_methods(&decoder) {
        assert_eq!(decode(&decoder, weights, &row, &mut scratch), want);
    }
}

/// Whether a memory's decoder grows by rounds, with every probability scaled by its own
/// factor from 0.6 to 1.4.
fn varied_memory_grows_by_rounds(program: QecProgram) -> bool {
    let model = program.detector_error_model().unwrap();
    let mut decoder = UnionFindDecoder::from_model(&model.decompose_graphlike().unwrap()).unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(42);
    for weight in &mut decoder.edge_weight {
        let p = rng.random_range(0.6..1.4) / (1.0 + weight.exp());
        *weight = uf_edge_weight(p);
    }
    UnionFindDecoder::from_edge_weights(
        decoder.num_detectors,
        0,
        decoder.edge_u,
        decoder.edge_v,
        decoder.edge_weight,
        Vec::new(),
        None,
    )
    .by_rounds
}

#[test]
fn growth_method_weighs_distinct_weights_against_graph_size() {
    let noise = QecCircuitNoise {
        before_round_data_depolarization: 0.02,
        ..QecCircuitNoise::default()
    };
    let small = QecProgram::repetition_memory(9, 9, &noise).unwrap();
    assert!(varied_memory_grows_by_rounds(small));
    let noise = QecCircuitNoise::uniform(0.005);
    let large = QecProgram::surface_memory(5, 5, QecBasis::Z, &noise).unwrap();
    assert!(!varied_memory_grows_by_rounds(large));
}
