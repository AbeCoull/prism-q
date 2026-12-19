//! Stable-toolchain replay of the fuzz targets in `fuzz/`: the checked-in seeds plus a
//! seeded sweep through the same decoders, so the checks run in the ordinary suite.

#[path = "../../fuzz/src/lib.rs"]
mod fuzz_checks;

use std::path::Path;

use fuzz_checks::{
    FuzzQuery, check_fusion, check_gradient, check_parse, check_parse_bytes, check_parse_tokens,
    check_qasm_export_roundtrip, check_qasm_gate_inline, check_qasm_roundtrip, check_qec_builder,
    check_qec_text, check_qec_tokens, check_simulate, check_simulate_case,
    check_structured_engines, check_wide_simulate, simulate_case_from_bytes,
};
use prism_q::simulate;

fn seeds(target: &str) -> Vec<Vec<u8>> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("fuzz/seeds")
        .join(target);
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut inputs: Vec<Vec<u8>> = entries
        .map(|entry| std::fs::read(entry.unwrap().path()).unwrap())
        .collect();
    inputs.sort();
    inputs
}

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

    fn bytes(&mut self, len: usize) -> Vec<u8> {
        (0..len).map(|_| self.next() as u8).collect()
    }
}

#[test]
fn qasm_seeds_and_their_truncations_parse_without_panic() {
    let corpus = seeds("qasm_parse");
    assert!(
        corpus.len() > 100,
        "seed corpus holds {} files",
        corpus.len()
    );
    for seed in &corpus {
        check_parse_bytes(seed);
        for cut in (0..seed.len()).step_by(5) {
            check_parse_bytes(&seed[..cut]);
        }
    }
}

#[test]
fn spliced_qasm_seeds_parse_without_panic() {
    let corpus = seeds("qasm_parse");
    assert!(!corpus.is_empty(), "qasm_parse seed corpus is empty");
    let mut rng = SplitMix(42);
    for _ in 0..3000 {
        let text = String::from_utf8_lossy(&corpus[rng.below(corpus.len())]).into_owned();
        let donor = String::from_utf8_lossy(&corpus[rng.below(corpus.len())]).into_owned();
        let at = floor_char_boundary(&text, rng.below(text.len() + 1));
        let from = floor_char_boundary(&donor, rng.below(donor.len() + 1));
        let to = floor_char_boundary(&donor, from + rng.below(donor.len() - from + 1));
        let mut spliced = String::with_capacity(text.len() + to - from);
        spliced.push_str(&text[..at]);
        spliced.push_str(&donor[from..to]);
        spliced.push_str(&text[at..]);
        check_parse(&spliced);
    }
}

fn floor_char_boundary(s: &str, mut i: usize) -> usize {
    while !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

#[test]
fn seeded_token_programs_parse_without_panic() {
    let corpus = seeds("qasm_tokens");
    assert!(!corpus.is_empty(), "qasm_tokens seed corpus is empty");
    for seed in corpus {
        check_parse_tokens(&seed);
    }
    let mut rng = SplitMix(42);
    for _ in 0..3000 {
        let len = rng.below(96);
        check_parse_tokens(&rng.bytes(len));
    }
}

#[test]
fn seeded_fusion_circuits_match_unfused() {
    let corpus = seeds("fusion");
    assert!(!corpus.is_empty(), "fusion seed corpus is empty");
    for seed in corpus {
        check_fusion(&seed);
    }
    let mut rng = SplitMix(42);
    for _ in 0..150 {
        let len = 64 + rng.below(448);
        check_fusion(&rng.bytes(len));
    }
}

#[test]
fn seeded_simulate_cases_match_the_reference() {
    let corpus = seeds("simulate");
    assert!(corpus.len() >= 30, "expected promoted simulate seeds");
    for seed in corpus {
        check_simulate(&seed);
    }
    let mut rng = SplitMix(42);
    for _ in 0..1800 {
        let len = 12 + rng.below(120);
        let case = simulate_case_from_bytes(&rng.bytes(len));
        check_simulate_case(&case);
    }
}

#[test]
fn seeded_structured_engines_match_the_reference() {
    for name in [
        "tn_bp_tree_expectation",
        "camps_clifford_t_expectation",
        "pauli_folding_auto_expectation",
    ] {
        let bytes = std::fs::read(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("fuzz/seeds/simulate")
                .join(name),
        )
        .unwrap_or_else(|e| panic!("missing simulate seed {name}: {e}"));
        check_simulate(&bytes);
    }
    let mut rng = SplitMix(0x57A0_C7E0);
    for _ in 0..160 {
        let len = 16 + rng.below(80);
        check_structured_engines(&rng.bytes(len));
    }
    // Exercise routing through the simulate target header too.
    for _ in 0..32 {
        let len = 16 + rng.below(80);
        let mut bytes = rng.bytes(len);
        bytes[0] = 0xE8 | (bytes[0] & 0x07);
        check_simulate(&bytes);
    }
}

#[test]
fn bounded_tn_shot_seed_reports_nontrivial_fidelity_bound() {
    let bytes = std::fs::read(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("fuzz/seeds/simulate/bounded_tn_shot_bound"),
    )
    .expect("bounded_tn_shot_bound seed");
    let case = simulate_case_from_bytes(&bytes);
    let shots = match case.query {
        FuzzQuery::Shots(s) => s,
        other => panic!("expected Shots query, got {other:?}"),
    };
    let result = simulate(&case.base)
        .backend(case.kind)
        .limits(case.limits)
        .seed(42)
        .shots(shots)
        .expect("bounded TN shots");
    let bound = result
        .metadata
        .fidelity_lower_bound()
        .expect("bounded TN reports fidelity lower bound");
    assert!(
        bound < 1.0,
        "expected nontrivial truncation bound < 1.0, got {bound}"
    );
}

#[cfg(feature = "distributed")]
#[test]
fn distributed_serial_simulate_cases_match_the_reference() {
    use prism_q::{BackendKind, DistributedContext};

    let mut rng = SplitMix(0x5EED_D157);
    for _ in 0..80 {
        let len = 16 + rng.below(100);
        let mut bytes = rng.bytes(len);
        // Force Stage 2 header without batch check and select index 15 (StatevectorDistributed).
        bytes[0] = (bytes[0] & !0x20) | 0x40;
        if bytes.len() > 1 {
            bytes[1] = 15;
        }
        let mut case = simulate_case_from_bytes(&bytes);
        case.kind = BackendKind::StatevectorDistributed {
            context: DistributedContext::serial(),
        };
        check_simulate_case(&case);
    }
}

#[test]
fn seeded_qec_text_and_builder_never_panic() {
    let corpus = seeds("qec_text");
    assert!(
        corpus.len() >= 6,
        "qec_text seed corpus holds {} files",
        corpus.len()
    );
    for seed in &corpus {
        check_qec_text(seed);
        for cut in (0..seed.len()).step_by(7) {
            check_qec_text(&seed[..cut]);
        }
    }
    let mut rng = SplitMix(42);
    for _ in 0..160 {
        let len = rng.below(64);
        check_qec_tokens(&rng.bytes(len));
    }
    for _ in 0..120 {
        let len = 8 + rng.below(96);
        check_qec_builder(&rng.bytes(len));
    }
    for _ in 0..120 {
        let len = rng.below(80);
        check_qec_text(&rng.bytes(len));
    }
    // Deterministic DEM inputs exercising MWPM, Tesseract, and Relay-BP decode paths.
    let graphlike_dem =
        b"error(0.05) D0 L0\nerror(0.04) D0 D1\nerror(0.03) D1 D2\nerror(0.05) D2 L1\n";
    check_qec_text(graphlike_dem);
    let hyperedge_dem =
        b"error(0.05) D0 D1 D2 L0\nerror(0.04) D1 D2 D3\nerror(0.03) D0 D3 L1\nerror(0.02) D2\n";
    check_qec_text(hyperedge_dem);
}

#[test]
fn seeded_wide_simulate_cases_stay_in_bounds_and_match_plan() {
    let mut rng = SplitMix(42);
    for _ in 0..160 {
        let len = 16 + rng.below(96);
        let bytes = rng.bytes(len);
        check_wide_simulate(&bytes);
    }
    // Exercise routing through the simulate target header too.
    for _ in 0..24 {
        let len = 16 + rng.below(80);
        let mut bytes = rng.bytes(len);
        bytes[0] = 0xF0 | (bytes[0] & 0x07);
        check_simulate(&bytes);
    }
}

#[test]
fn seeded_gradient_cases_match_shift_and_finite_differences() {
    let mut rng = SplitMix(42);
    for _ in 0..160 {
        let len = 24 + rng.below(96);
        let bytes = rng.bytes(len);
        check_gradient(&bytes);
    }
    // Exercise routing through the simulate target header too.
    for _ in 0..24 {
        let len = 24 + rng.below(80);
        let mut bytes = rng.bytes(len);
        bytes[0] = 0xF8 | (bytes[0] & 0x07);
        check_simulate(&bytes);
    }
}

#[test]
fn seeded_qasm_roundtrip_and_gate_inlining_match_reference() {
    let corpus = seeds("qasm_roundtrip");
    assert!(
        corpus.len() >= 6,
        "qasm_roundtrip seed corpus holds {} files",
        corpus.len()
    );
    for seed in &corpus {
        check_qasm_roundtrip(seed);
    }
    let mut rng = SplitMix(42);
    for _ in 0..120 {
        let len = 16 + rng.below(96);
        check_qasm_gate_inline(&rng.bytes(len));
    }
    for _ in 0..120 {
        let len = 16 + rng.below(96);
        check_qasm_export_roundtrip(&rng.bytes(len));
    }
}
