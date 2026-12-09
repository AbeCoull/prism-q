use super::super::forward::{LIVE_FORWARD_DENSITY, compile_forward_dense};
use super::*;

fn key_bit(key: &[u64], bit: usize) -> bool {
    key[bit / 64] >> (bit % 64) & 1 == 1
}

fn assert_padding_clear(key: &[u64], num_bits: usize) {
    for bit in num_bits..key.len() * 64 {
        assert!(!key_bit(key, bit), "padding bit {bit} set");
    }
}

#[test]
fn independent_counts_cross_the_word_rank() {
    for rank in [63usize, 64, 65, 128] {
        let one = rank;
        let zero = rank + 1;
        let mut c = Circuit::new(rank + 2, rank + 2);
        for q in 0..rank {
            c.add_gate(Gate::H, &[q]);
        }
        c.add_gate(Gate::X, &[one]);
        for q in 0..rank + 2 {
            c.add_measure(q, q);
        }

        for shots in [0usize, 1000] {
            let mut sampler = compile_measurements(&c, 42).unwrap();
            assert_eq!(sampler.rank(), rank);
            let counts = sampler.sample_counts(shots);
            assert_eq!(counts.values().sum::<u64>(), shots as u64, "rank {rank}");
            assert_eq!(
                counts.len(),
                shots,
                "rank {rank}: draws over 2^{rank} collided"
            );
            for key in counts.keys() {
                assert_eq!(key.len(), (rank + 2).div_ceil(64));
                assert!(key_bit(key, one) && !key_bit(key, zero), "rank {rank}");
                assert_padding_clear(key, rank + 2);
            }
        }
    }
}

#[test]
fn wide_rank_counts_follow_the_measurement_map() {
    for rank in [63usize, 64, 65, 128] {
        let one = rank;
        let zero = rank + 1;
        let num_bits = rank + 4;
        let (twice, unused, wide) = (rank, rank + 2, rank + 3);
        let mut c = Circuit::new(rank + 2, num_bits);
        for q in 0..rank {
            c.add_gate(Gate::H, &[q]);
        }
        c.add_gate(Gate::X, &[one]);
        for q in 0..rank {
            c.add_measure(q, rank - 1 - q);
        }
        c.add_measure(zero, twice);
        c.add_measure(one, twice);
        c.add_measure(one, wide);
        c.add_measure(zero, rank + 1);

        for shots in [0usize, 1000] {
            let counts = crate::sim::simulate(&c)
                .seed(42)
                .sample_counts(shots)
                .unwrap()
                .counts;
            assert_eq!(counts.values().sum::<u64>(), shots as u64, "rank {rank}");
            assert_eq!(
                counts.len(),
                shots,
                "rank {rank}: draws over 2^{rank} collided"
            );
            for key in counts.keys() {
                assert_eq!(key.len(), num_bits.div_ceil(64));
                assert!(key_bit(key, twice), "rank {rank}: last write wins");
                assert!(key_bit(key, wide) && !key_bit(key, unused), "rank {rank}");
                assert!(!key_bit(key, rank + 1), "rank {rank}");
                assert_padding_clear(key, num_bits);
            }
        }
    }
}

// Rotated surface-code memory in measure-and-reset form: an ancilla per plaquette,
// `rounds` syndrome rounds, then a Z readout of every data qubit.
fn surface_memory_mr(distance: usize, rounds: usize) -> Circuit {
    let mut plaquettes: Vec<(bool, Vec<usize>)> = Vec::new();
    for i in 0..=distance {
        for j in 0..=distance {
            let cells: Vec<usize> = [(i, j), (i, j + 1), (i + 1, j), (i + 1, j + 1)]
                .into_iter()
                .filter(|&(r, c)| (1..=distance).contains(&r) && (1..=distance).contains(&c))
                .map(|(r, c)| (r - 1) * distance + (c - 1))
                .collect();
            let z_type = (i + j) % 2 == 1;
            let boundary_kept = if z_type {
                i == 0 || i == distance
            } else {
                j == 0 || j == distance
            };
            if cells.len() == 4 || (cells.len() == 2 && boundary_kept) {
                plaquettes.push((z_type, cells));
            }
        }
    }
    let data = distance * distance;
    let n = data + plaquettes.len();
    let mut c = Circuit::new(n, rounds * plaquettes.len() + data);
    let mut bit = 0;
    for _ in 0..rounds {
        for (a, (z_type, cells)) in plaquettes.iter().enumerate() {
            let anc = data + a;
            if !z_type {
                c.add_gate(Gate::H, &[anc]);
            }
            for &q in cells {
                if *z_type {
                    c.add_gate(Gate::Cx, &[q, anc]);
                } else {
                    c.add_gate(Gate::Cx, &[anc, q]);
                }
            }
            if !z_type {
                c.add_gate(Gate::H, &[anc]);
            }
            c.add_measure(anc, bit);
            c.add_reset(anc);
            bit += 1;
        }
    }
    for q in 0..data {
        c.add_measure(q, bit);
        bit += 1;
    }
    c
}

fn repetition_memory_mr(distance: usize, rounds: usize) -> Circuit {
    let n = 2 * distance - 1;
    let mut c = Circuit::new(n, rounds * (distance - 1) + distance);
    let mut bit = 0;
    for _ in 0..rounds {
        for a in 0..distance - 1 {
            let anc = distance + a;
            c.add_gate(Gate::Cx, &[a, anc]);
            c.add_gate(Gate::Cx, &[a + 1, anc]);
            c.add_measure(anc, bit);
            c.add_reset(anc);
            bit += 1;
        }
    }
    for q in 0..distance {
        c.add_measure(q, bit);
        bit += 1;
    }
    c
}

fn assert_live_matches_dense(c: &Circuit, label: &str) {
    let schedule = live_forward::LiveSchedule::plan(c);
    let live = live_forward::compile_forward_live(c, 42, &schedule).unwrap();
    let dense = compile_forward_dense(c, 42).unwrap();
    assert_eq!(live.rank(), dense.rank(), "{label}: rank");
    assert_eq!(
        live.ref_bits_packed(),
        dense.ref_bits_packed(),
        "{label}: reference bits"
    );
    assert_eq!(live.flip_rows, dense.flip_rows, "{label}: flip rows");
    let dispatched = compile_forward(c, 42).unwrap();
    assert_eq!(dispatched.flip_rows, dense.flip_rows, "{label}: dispatch");
}

#[test]
fn live_forward_matches_dense_on_deferred_memories() {
    for (d, r) in [(3, 12), (5, 6), (7, 3)] {
        let c = defer_measure_reset_circuit(&surface_memory_mr(d, r)).unwrap();
        assert!(c.num_qubits >= 64);
        assert_live_matches_dense(&c, &format!("surface d{d} r{r}"));
    }
    for (d, r) in [(15, 8), (9, 20)] {
        let c = defer_measure_reset_circuit(&repetition_memory_mr(d, r)).unwrap();
        assert!(c.num_qubits >= 64);
        assert_live_matches_dense(&c, &format!("repetition d{d} r{r}"));
    }
}

#[test]
fn live_forward_matches_dense_when_every_qubit_stays_live() {
    let n = 130;
    let order: Vec<usize> = (0..n).map(|i| (i * 67) % n).collect();
    let c = measure_in_order(circuits::clifford_heavy_circuit(n, 2, 7), &order);
    assert_live_matches_dense(&c, "clifford 130 scrambled");

    let n = 200;
    let order: Vec<usize> = (0..n).map(|i| (i * 77) % n).collect();
    let c = measure_in_order(circuits::ghz_circuit(n), &order);
    assert_live_matches_dense(&c, "ghz 200 scrambled");

    let n = 150;
    let order: Vec<usize> = (0..n).rev().step_by(3).collect();
    let c = measure_in_order(circuits::clifford_heavy_circuit(n, 3, 11), &order);
    assert_live_matches_dense(&c, "clifford 150 partial register");
}

// Long-range pairs leave about half the rows anticommuting with each early pivot,
// enough row words to split the dense collapse across the pool.
#[test]
fn live_forward_matches_dense_past_the_parallel_collapse_floor() {
    let mut c = circuits::clifford_random_pairs(768, 20, 42);
    c.measure_all();
    assert_live_matches_dense(&c, "random pairs 768");
}

// Records on untouched qubits, a qubit read twice, a readout order that differs from
// the order the qubits fall idle, and the S/SX family on the way to the readout.
#[test]
fn live_forward_matches_dense_on_irregular_schedules() {
    let n = 96;
    let mut c = circuits::clifford_heavy_circuit(70, 3, 5);
    c.num_qubits = n;
    for q in 0..20 {
        c.add_gate(Gate::S, &[q]);
        c.add_gate(Gate::SX, &[q + 20]);
        c.add_gate(Gate::Sdg, &[q + 40]);
        c.add_gate(Gate::SXdg, &[q + 1]);
    }
    let mut order: Vec<usize> = (0..n).rev().collect();
    order.push(5);
    order.push(80);
    order.push(5);
    let c = measure_in_order(c, &order);
    assert_live_matches_dense(&c, "untouched tail and repeats");

    let mut c = Circuit::new(80, 0);
    for q in 0..40 {
        c.add_gate(Gate::H, &[q]);
        c.add_gate(Gate::Cx, &[q, 40 + q]);
    }
    for q in 0..39 {
        c.add_gate(Gate::Cz, &[40 + q, 41 + q]);
    }
    let order: Vec<usize> = (0..40).chain((40..80).rev()).collect();
    let c = measure_in_order(c, &order);
    assert_live_matches_dense(&c, "readout against idle order");
}

#[test]
fn live_forward_agrees_with_tableau_runs() {
    let c = defer_measure_reset_circuit(&surface_memory_mr(3, 12)).unwrap();
    let schedule = live_forward::LiveSchedule::plan(&c);
    assert!(schedule.peak_live * schedule.peak_live <= LIVE_FORWARD_DENSITY * c.num_qubits);
    assert_forward_matches_tableau(&c, 60);
}

/// Rank 10 over `measurements` qubits as one parity block: H on the first ten, then a CX
/// chain through the register.
fn rank_ten_chain(measurements: usize) -> Circuit {
    let mut c = Circuit::new(measurements, measurements);
    for q in 0..10 {
        c.add_gate(Gate::H, &[q]);
    }
    for q in 0..measurements - 1 {
        c.add_gate(Gate::Cx, &[q, q + 1]);
    }
    for q in 0..measurements {
        c.add_measure(q, q);
    }
    c
}

#[test]
fn flip_rows_without_the_table_sample_the_same_shots() {
    let mut wide = circuits::clifford_heavy_circuit(130, 10, 42);
    wide.measure_all();
    let circuits = [wide, rank_ten_chain(65), rank_ten_chain(130)];
    for (index, circuit) in circuits.iter().enumerate() {
        let mut with_table = compile_measurements(circuit, 42).unwrap();
        let mut without = compile_measurements(circuit, 42).unwrap();
        assert!(with_table.rank() >= LUT_MIN_RANK, "circuit {index}");
        assert!(with_table.lut.get().is_none(), "circuit {index}");
        assert!(without.lut.set(None).is_ok(), "circuit {index}");
        if index > 0 {
            assert!(with_table.parity_blocks.is_none(), "circuit {index}");
        }

        for _ in 0..3 {
            assert_eq!(with_table.sample(), without.sample(), "circuit {index}");
        }
        assert!(
            matches!(with_table.lut.get(), Some(Some(_))),
            "circuit {index}: sampling must build the table"
        );
        for shots in [1, 63, 65, 200, 1000] {
            assert_eq!(
                with_table.sample_bulk_words_shot_major(shots),
                without.sample_bulk_words_shot_major(shots),
                "circuit {index}, {shots} shots"
            );
        }
        for shots in [5000, 10_000, 30_000] {
            assert_eq!(
                with_table.sample_counts(shots),
                without.sample_counts(shots),
                "circuit {index}, {shots} counted shots"
            );
        }
    }
}

#[test]
fn flip_table_is_skipped_past_the_size_cap() {
    assert_eq!(FlipLut::table_bytes(4096, 64), 64 << 20);
    assert!(FlipLut::table_bytes(4096, 64) > MAX_FLIP_LUT_BYTES);
    assert!(FlipLut::table_bytes(2048, 32) <= MAX_FLIP_LUT_BYTES);

    let flip_rows: Vec<Vec<u64>> = (0..4096)
        .map(|row| {
            let mut words = vec![0u64; 64];
            words[row / 64] = 1 << (row % 64);
            words
        })
        .collect();
    let lut = OnceLock::new();
    let groups = FlipGroups::new(&lut, &flip_rows, 64);
    assert!(groups.table.is_none());
    assert!(matches!(lut.get(), Some(None)));
    let mut dst = vec![0u64; 64];
    groups.xor_into(&mut dst, 3, 0b1000_0101);
    let mut expected = vec![0u64; 64];
    expected[0] = (1 << 24) | (1 << 26) | (1 << 31);
    assert_eq!(dst, expected);
}

// Each chunk samples the whole measurement record before reducing it to
// detectors, so the record width bounds the chunk, not the detector count.
#[test]
fn detector_chunks_are_sized_by_the_measurement_record() {
    let mut c = Circuit::new(640, 640);
    c.measure_all();
    let sampler = compile_detector_sampler(&c, vec![vec![0]], vec![], 42).unwrap();
    assert_eq!(sampler.detector_chunk_size(), default_chunk_size(640));
}

fn random_finished_sampler(rank: usize, words: usize, seed: u64) -> CompiledSampler {
    use rand::{RngExt, SeedableRng};
    let m = 64 * words - 3;
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
    let tail = (1u64 << (m % 64)) - 1;
    let flip_rows: Vec<Vec<u64>> = (0..rank)
        .map(|_| {
            let mut row: Vec<u64> = (0..words)
                .map(|_| rng.random::<u64>() & rng.random::<u64>() & rng.random::<u64>())
                .collect();
            row[words - 1] &= tail;
            row
        })
        .collect();
    let ref_bits: Vec<bool> = (0..m).map(|_| rng.random::<bool>()).collect();
    finish_sampler(flip_rows, rank, m, &ref_bits, 42)
}

fn in_pools<T: Send + PartialEq + std::fmt::Debug>(sample: impl Fn() -> T + Sync) -> T {
    let expected = sample();
    #[cfg(feature = "parallel")]
    for num_threads in [1, 4] {
        let actual = rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .build()
            .unwrap()
            .install(&sample);
        assert_eq!(actual, expected, "{num_threads} threads");
    }
    expected
}

#[test]
fn flip_table_floor_draws_the_same_shots() {
    let batches = [1, 5, 40, 17, 63, 300];
    for words in 1..=6 {
        for rank in [8, 13, 40, 61] {
            let draw = |prebuilt: bool| {
                let mut sampler = random_finished_sampler(rank, words, 42);
                let m_words = sampler.num_measurements().div_ceil(64);
                if prebuilt {
                    FlipGroups::new(&sampler.lut, &sampler.flip_rows, m_words);
                }
                let mut out = Vec::new();
                for &shots in &batches {
                    out.push(sampler.sample_bulk_words_shot_major(shots).0);
                    let shots = sampler.sample_bulk_packed(shots).to_shots().concat();
                    out.push(shots.into_iter().map(u64::from).collect());
                }
                out
            };
            let fresh = in_pools(|| draw(false));
            assert_eq!(fresh, in_pools(|| draw(true)), "words {words}, rank {rank}");

            let mut sampler = random_finished_sampler(rank, words, 42);
            sampler.sample_bulk_words_shot_major(MIN_SHOTS_FOR_FLIP_LUT - 1);
            assert!(sampler.lut.get().is_none(), "words {words}, rank {rank}");
            sampler.sample_bulk_words_shot_major(1);
            assert!(sampler.lut.get().is_some(), "words {words}, rank {rank}");
        }
    }
}

#[test]
fn direct_counts_match_the_typed_histogram() {
    for words in 1..=6 {
        for rank in [9, 20, 23, 61, 89, 150] {
            if rank > 64 * words - 3 {
                continue;
            }
            for shots in [1, 64, 1000, 2000] {
                if rank <= MAX_RANK_FOR_RANK_SPACE && shots >= MIN_SHOTS_PER_OUTCOME << rank {
                    continue;
                }
                let direct = shots_mostly_distinct(rank, shots);
                let actual = in_pools(|| {
                    let mut sampler = random_finished_sampler(rank, words, 42);
                    [sampler.sample_counts(shots), sampler.sample_counts(shots)]
                });
                let expected = in_pools(|| {
                    let mut sampler = random_finished_sampler(rank, words, 42);
                    [
                        counts_from_chunks(|acc| sampler.sample_chunked(shots, acc)),
                        counts_from_chunks(|acc| sampler.sample_chunked(shots, acc)),
                    ]
                });
                assert_eq!(
                    actual, expected,
                    "words {words}, rank {rank}, {shots} shots, direct {direct}"
                );
            }
        }
    }
    assert!(shots_mostly_distinct(20, 1024));
    assert!(!shots_mostly_distinct(20, 1025));
    assert!(shots_mostly_distinct(89, 1 << 44));
    assert!(shots_mostly_distinct(909, usize::MAX));
}

#[test]
fn set_bit_parity_build_matches_the_bit_probe() {
    use rand::{RngExt, SeedableRng};
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(42);
    for words in 1..=6 {
        for num_meas in [64 * words - 3, 64 * words] {
            for rank in [0, 1, 7, 64, 89, 300] {
                let flip_rows: Vec<Vec<u64>> = (0..rank)
                    .map(|_| {
                        (0..words)
                            .map(|_| rng.random::<u64>() & rng.random::<u64>())
                            .collect()
                    })
                    .collect();
                let actual = SparseParity::from_flip_rows(&flip_rows, num_meas);
                let expected = SparseParity::from_flip_rows_by_probe(&flip_rows, num_meas);
                let label = format!("words {words}, {num_meas} measurements, rank {rank}");
                assert_eq!(actual.row_offsets, expected.row_offsets, "{label}");
                assert_eq!(actual.col_indices, expected.col_indices, "{label}");
                assert_eq!(actual.non_det_rows, expected.non_det_rows, "{label}");
                assert_eq!(actual.num_rows, expected.num_rows, "{label}");
            }
        }
    }
}

#[test]
fn live_bound_routes_like_the_full_schedule() {
    let mut cases = Vec::new();
    for n in [8, 64, 100, 130] {
        let mut c = circuits::clifford_heavy_circuit(n, 8, 42);
        c.measure_all();
        cases.push(c);
        let mut c = circuits::clifford_random_pairs(n, 20, 42);
        c.measure_all();
        cases.push(c);
        let mut c = Circuit::new(n, n);
        for q in 0..n - 1 {
            c.add_gate(Gate::H, &[q]);
            c.add_gate(Gate::Cx, &[q, q + 1]);
        }
        c.measure_all();
        cases.push(c);
        let mut c = circuits::clifford_heavy_circuit(n, 8, 7);
        let mut tail = Circuit::new(n, n);
        tail.add_measure(n - 1, 0);
        for q in 0..n - 1 {
            tail.add_measure(q, q + 1);
        }
        c.instructions.extend(tail.instructions);
        c.num_classical_bits = n;
        cases.push(c);
    }

    let mut bound_routed = 0;
    for (index, c) in cases.iter().enumerate() {
        let bound = live_forward::peak_live_lower_bound(c);
        let schedule = live_forward::LiveSchedule::plan(c);
        assert!(bound <= schedule.peak_live, "case {index}");
        let cap = LIVE_FORWARD_DENSITY * c.num_qubits;
        let dense = schedule.peak_live * schedule.peak_live > cap;
        if bound * bound > cap {
            assert!(dense, "case {index}");
            bound_routed += 1;
        }

        let draw = |mut sampler: CompiledSampler| {
            let counts = sampler.sample_counts(100);
            (counts, sampler.sample_bulk_packed(70).to_shots())
        };
        let actual = in_pools(|| draw(compile_forward(c, 42).unwrap()));
        let expected = in_pools(|| {
            let schedule = live_forward::LiveSchedule::plan(c);
            let sampler = if dense {
                compile_forward_dense(c, 42)
            } else {
                live_forward::compile_forward_live(c, 42, &schedule)
            };
            draw(sampler.unwrap())
        });
        assert_eq!(actual, expected, "case {index}");
    }
    assert!(bound_routed >= 4);
}

#[cfg(feature = "parallel")]
#[test]
fn dense_collapse_stays_serial_on_one_thread_and_matches_the_split() {
    use super::forward::PARALLEL_COLLAPSES;
    let mut c = circuits::clifford_random_pairs(1000, 20, 42);
    c.measure_all();
    let compile = |num_threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(num_threads)
            .build()
            .unwrap()
            .install(|| {
                PARALLEL_COLLAPSES.with(|n| n.set(0));
                let sampler = compile_forward_dense(&c, 42).unwrap();
                let split = PARALLEL_COLLAPSES.with(|n| n.get());
                (sampler.flip_rows, sampler.ref_bits_packed, split)
            })
    };
    let (rows, ref_bits, split) = compile(1);
    assert_eq!(split, 0);
    let (split_rows, split_ref_bits, split) = compile(4);
    assert!(split > 0);
    assert_eq!(rows, split_rows);
    assert_eq!(ref_bits, split_ref_bits);
}

// The sampler maps by measurement index, so two blocks measured into the same
// classical bits still compile apart.
#[test]
fn blocks_sharing_classical_bits_keep_the_filtered_compile() {
    let mut c = Circuit::new(4, 2);
    for base in [0, 2] {
        c.add_gate(Gate::H, &[base]);
        c.add_gate(Gate::Cx, &[base, base + 1]);
    }
    for qubit in 0..4 {
        c.add_measure(qubit, qubit % 2);
    }
    let blocks = vec![vec![0, 1], vec![2, 3]];
    assert_eq!(c.independent_subsystems(), blocks);

    let whole = compile_measurements(&c, 42).unwrap().sample_bulk(64);
    let filtered = compile_measurements_filtered(&c, &blocks, 42)
        .unwrap()
        .sample_bulk(64);
    assert_eq!(whole, filtered);
}
