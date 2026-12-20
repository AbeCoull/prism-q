//! QEC text, Stim circuit, and builder fuzzing: parsing, compilation, and bounded
//! execution must return `Ok` or `PrismError` without panicking.

use std::collections::HashMap;
use std::fmt::Write as _;

use prism_q::qec::compile_qec_program_rows;
use prism_q::{
    BpOsdDecoder, DetectorErrorModel, Gate, MatchingDecoder, PackedShots, QecBasis,
    QecCorrelatedBranch, QecDetectorReference, QecNoise, QecOp, QecOptions, QecPauli, QecProgram,
    QecRecordRef, QecTStrategy, TesseractDecoder, TesseractOptions, parse_qec_program,
    parse_stim_circuit, run_qec_program, run_qec_program_reference, run_qec_program_with_strategy,
};

use super::Bytes;

const MAX_EXEC_QUBITS: usize = 16;
const MAX_EXEC_OPS: usize = 128;
const MAX_EXEC_MEASUREMENTS: usize = 128;
const MAX_EXEC_DETECTORS: usize = 64;
const MAX_EXEC_OBSERVABLES: usize = 32;
const MAX_REF_QUBITS: usize = 5;
const MAX_REF_MEASUREMENTS: usize = 20;

/// QEC and Stim fragments drawn from by [`qec_from_tokens`]. Whole valid lines sit beside
/// bare tokens so short byte sequences reach compilation and execution.
pub const QEC_TOKENS: &[&str] = &[
    "I",
    "X",
    "Y",
    "Z",
    "H",
    "S",
    "S_DAG",
    "SDAG",
    "T",
    "T_DAG",
    "TDG",
    "SQRT_X",
    "SQRT_X_DAG",
    "SQRT_Y",
    "SQRT_Y_DAG",
    "SQRT_Z",
    "SQRT_Z_DAG",
    "C_XYZ",
    "C_ZYX",
    "CX",
    "CNOT",
    "CY",
    "CZ",
    "SWAP",
    "ISWAP",
    "ISWAP_DAG",
    "CXSWAP",
    "SWAPCX",
    "R",
    "RX",
    "RY",
    "RZ",
    "M",
    "MX",
    "MY",
    "MZ",
    "MR",
    "MRX",
    "MRY",
    "MRZ",
    "MPP",
    "MXX",
    "MYY",
    "MZZ",
    "MPAD",
    "DETECTOR",
    "DETECTOR(0, 1)",
    "OBSERVABLE_INCLUDE(0)",
    "OBSERVABLE_INCLUDE(1)",
    "POSTSELECT(0)",
    "POSTSELECT(1)",
    "EXP_VAL(1.0)",
    "EXP_VAL(-0.5)",
    "X_ERROR(0.05)",
    "Y_ERROR(0.05)",
    "Z_ERROR(0.05)",
    "DEPOLARIZE1(0.05)",
    "DEPOLARIZE2(0.05)",
    "PAULI_CHANNEL_1(0.01, 0.02, 0.01)",
    "PAULI_CHANNEL_2(0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001, 0.001)",
    "E(0.05)",
    "CORRELATED_ERROR(0.05)",
    "ELSE_CORRELATED_ERROR(0.05)",
    "HERALDED_ERASE(0.05)",
    "HERALDED_PAULI_CHANNEL_1(0.01, 0.01, 0.01, 0.01)",
    "RECORD_FLIP(0.05)",
    "LEAK(0.05)",
    "SEEP(0.2)",
    "LEAK_TRANSPORT(0.1)",
    "TICK",
    "QUBIT_COORDS(0, 1)",
    "SHIFT_COORDS(1, 0)",
    "REPEAT 2 {",
    "REPEAT 3 {",
    "}",
    "0",
    "1",
    "2",
    "3",
    "4",
    "!0",
    "!1",
    "rec[-1]",
    "rec[-2]",
    "rec[-3]",
    "X0",
    "Y1",
    "Z2",
    "X0*Z1",
    "!X0*Z1",
    "Z0*Z1",
    "sweep[0]",
    "(0.0)",
    "(0.1)",
    "(1.0)",
    "(1.5)",
    "(-0.1)",
    "(nan)",
    "()",
    "# comment",
    "\n",
    "R 0 1 2\n",
    "H 0\n",
    "CX 0 1 2 1\n",
    "MR 1\n",
    "M 0 2\n",
    "M(0.02) 0 1\n",
    "MPP X0*Z1\n",
    "DETECTOR rec[-1]\n",
    "OBSERVABLE_INCLUDE(0) rec[-1] rec[-2]\n",
    "CX rec[-1] 0\n",
    "X_ERROR(0.05) 0 1\n",
    "EXP_VAL(1.0) Z0*Z2\n",
];

/// Join one token per input byte into a QEC or Stim program.
pub fn qec_from_tokens(data: &[u8]) -> String {
    let mut text = String::with_capacity(data.len() * 6);
    for &byte in data {
        let tok = QEC_TOKENS[byte as usize % QEC_TOKENS.len()];
        text.push_str(tok);
        if !tok.ends_with('\n') {
            text.push(' ');
        }
    }
    text
}

fn check_sample_invariants(program: &QecProgram, res: &prism_q::QecSampleResult) {
    assert_eq!(res.accepted_shots + res.discarded_shots, res.total_shots);
    assert!(res.accepted_shots <= program.options().shots);
    assert_eq!(res.logical_errors.len(), program.num_observables());
    if let Some(estimates) = &res.expectation_values {
        assert_eq!(estimates.len(), program.num_expectation_values());
        for est in estimates {
            assert!(est.mean.is_finite(), "non-finite QEC expectation mean");
            assert!(
                est.variance.is_finite(),
                "non-finite QEC expectation variance"
            );
        }
    } else {
        assert_eq!(program.num_expectation_values(), 0);
    }
}

const MAX_BPOSD_DETECTORS: usize = 32;
const MAX_BPOSD_MECHANISMS: usize = 64;
const MAX_TESSERACT_DETECTORS: usize = 16;
const MAX_TESSERACT_MECHANISMS: usize = 32;

fn check_matching_on_shots(
    decoder: &MatchingDecoder,
    num_obs: usize,
    shots_sm: &PackedShots,
    shots_mm: &PackedShots,
    tag: &str,
) {
    if let Ok(pred_sm) = decoder.decode_packed(shots_sm) {
        assert_eq!(
            pred_sm.num_shots(),
            shots_sm.num_shots(),
            "{tag}: shot count mismatch"
        );
        assert_eq!(
            pred_sm.num_measurements(),
            num_obs,
            "{tag}: observable count mismatch"
        );
        let pred_mm = decoder
            .decode_packed(shots_mm)
            .unwrap_or_else(|e| panic!("{tag}: MeasMajor failed after ShotMajor ok: {e}"));
        assert_eq!(
            pred_sm.raw_data(),
            pred_mm.raw_data(),
            "{tag}: ShotMajor vs MeasMajor mismatch"
        );
    }
}

fn check_tesseract_on_shots(
    decoder: &TesseractDecoder,
    num_obs: usize,
    shots_sm: &PackedShots,
    shots_mm: &PackedShots,
    tag: &str,
) {
    if let Ok(pred_sm) = decoder.decode_packed(shots_sm) {
        assert_eq!(
            pred_sm.num_shots(),
            shots_sm.num_shots(),
            "{tag}: shot count mismatch"
        );
        assert_eq!(
            pred_sm.num_measurements(),
            num_obs,
            "{tag}: observable count mismatch"
        );
        let pred_mm = decoder
            .decode_packed(shots_mm)
            .unwrap_or_else(|e| panic!("{tag}: MeasMajor failed after ShotMajor ok: {e}"));
        assert_eq!(
            pred_sm.raw_data(),
            pred_mm.raw_data(),
            "{tag}: ShotMajor vs MeasMajor mismatch"
        );
        let detailed = decoder
            .decode_batch_detailed(shots_sm)
            .unwrap_or_else(|e| panic!("{tag}: detailed decode failed after packed ok: {e}"));
        assert_eq!(
            detailed.predictions.raw_data(),
            pred_sm.raw_data(),
            "{tag}: decode_batch_detailed mismatch"
        );
    }
}

fn exercise_decoders_on_dem(dem: &DetectorErrorModel, sampled_detectors: Option<&PackedShots>) {
    let num_det = dem.num_detectors();
    if num_det == 0 || num_det > MAX_BPOSD_DETECTORS || dem.num_mechanisms() > MAX_BPOSD_MECHANISMS
    {
        return;
    }
    let Ok(osd) = BpOsdDecoder::from_model(dem) else {
        return;
    };
    let lsd = osd.clone().with_localized_statistics(true);
    let relay = osd.clone().with_relay_legs(2);

    // Deduplicate active columns by detector mask identically to BpOsdDecoder so synthetic
    // syndromes are guaranteed to lie in the check matrix column space.
    let mut mask_to_idx: HashMap<u64, usize> = HashMap::new();
    let mut columns: Vec<(u64, f64)> = Vec::new();
    for mech in dem.mechanisms() {
        let p = mech.probability();
        if !(p > 0.0 && p < 1.0) {
            continue;
        }
        let mut mask = 0u64;
        for &d in mech.detectors() {
            if d < num_det {
                mask ^= 1u64 << d;
            }
        }
        if mask == 0 {
            continue;
        }
        if let Some(&idx) = mask_to_idx.get(&mask) {
            if p > columns[idx].1 {
                columns[idx].1 = p;
            }
        } else {
            let idx = columns.len();
            mask_to_idx.insert(mask, idx);
            columns.push((mask, p));
        }
    }

    let mut syn_masks = vec![0u64];
    for &(mask, _) in columns.iter().take(5) {
        syn_masks.push(mask);
    }
    if columns.len() >= 2 {
        syn_masks.push(columns[0].0 ^ columns[1].0);
    }
    if columns.len() >= 3 {
        syn_masks.push(columns[1].0 ^ columns[2].0);
    }
    let num_shots = syn_masks.len();
    let syn_sm = PackedShots::from_shot_major(syn_masks.clone(), num_shots, num_det);
    let syn_mm = syn_sm.to_meas_major();

    for (decoder, tag) in [(&osd, "bposd"), (&lsd, "bplsd"), (&relay, "bprelay")] {
        let pred_sm = decoder
            .decode_packed(&syn_sm)
            .unwrap_or_else(|e| panic!("{tag}: in-column-space decode failed: {e}"));
        let pred_mm = decoder
            .decode_packed(&syn_mm)
            .unwrap_or_else(|e| panic!("{tag}: MeasMajor decode failed: {e}"));
        assert_eq!(pred_sm.num_shots(), num_shots, "{tag}: shot count mismatch");
        assert_eq!(
            pred_sm.num_measurements(),
            dem.num_observables(),
            "{tag}: observable count mismatch"
        );
        assert_eq!(
            pred_sm.raw_data(),
            pred_mm.raw_data(),
            "{tag}: ShotMajor vs MeasMajor mismatch"
        );
    }

    if let Ok(mwpm) = MatchingDecoder::from_model(dem) {
        check_matching_on_shots(&mwpm, dem.num_observables(), &syn_sm, &syn_mm, "mwpm");
    }
    if let Ok(graphlike) = dem.decompose_graphlike()
        && let Ok(mwpm) = MatchingDecoder::from_model(&graphlike)
    {
        check_matching_on_shots(
            &mwpm,
            graphlike.num_observables(),
            &syn_sm,
            &syn_mm,
            "mwpm-decomposed",
        );
    }

    if num_det <= MAX_TESSERACT_DETECTORS && dem.num_mechanisms() <= MAX_TESSERACT_MECHANISMS {
        let tess_opts = TesseractOptions::default().with_pqlimit(Some(2_000));
        if let Ok(tess) = TesseractDecoder::with_options(dem, tess_opts) {
            check_tesseract_on_shots(&tess, dem.num_observables(), &syn_sm, &syn_mm, "tesseract");
        }
    }

    if let Some(dets) = sampled_detectors
        && dets.num_shots() > 0
        && dets.num_measurements() == num_det
    {
        let dets_sm = dets.to_shot_major();
        let dets_mm = dets.to_meas_major();
        for (decoder, tag) in [
            (&osd, "bposd-sampled"),
            (&lsd, "bplsd-sampled"),
            (&relay, "bprelay-sampled"),
        ] {
            if let Ok(pred_sm) = decoder.decode_packed(&dets_sm) {
                assert_eq!(pred_sm.num_shots(), dets.num_shots(), "{tag}: shot count");
                assert_eq!(
                    pred_sm.num_measurements(),
                    dem.num_observables(),
                    "{tag}: observable count"
                );
                let pred_mm = decoder
                    .decode_packed(&dets_mm)
                    .unwrap_or_else(|e| panic!("{tag}: MeasMajor failed after ShotMajor ok: {e}"));
                assert_eq!(
                    pred_sm.raw_data(),
                    pred_mm.raw_data(),
                    "{tag}: ShotMajor vs MeasMajor mismatch on sampled detectors"
                );
            }
        }
        if let Ok(mwpm) = MatchingDecoder::from_model(dem) {
            check_matching_on_shots(
                &mwpm,
                dem.num_observables(),
                &dets_sm,
                &dets_mm,
                "mwpm-sampled",
            );
        }
        if num_det <= MAX_TESSERACT_DETECTORS && dem.num_mechanisms() <= MAX_TESSERACT_MECHANISMS {
            let tess_opts = TesseractOptions::default().with_pqlimit(Some(2_000));
            if let Ok(tess) = TesseractDecoder::with_options(dem, tess_opts) {
                check_tesseract_on_shots(
                    &tess,
                    dem.num_observables(),
                    &dets_sm,
                    &dets_mm,
                    "tesseract-sampled",
                );
            }
        }
    }

    // Build an identity-observable mirror DEM where column `k` flips observable `L{k}` so
    // the decoded observable vector is the error vector `e`, allowing direct parity checks
    // `H * e == syndrome` on BP+OSD, BP+LSD, and Relay-BP through the public API.
    if !columns.is_empty() {
        let mut text = String::new();
        for (col_idx, &(mask, p)) in columns.iter().enumerate() {
            let _ = write!(text, "error({p:.17e})");
            for d in 0..num_det {
                if (mask >> d) & 1 != 0 {
                    let _ = write!(text, " D{d}");
                }
            }
            let _ = writeln!(text, " L{col_idx}");
        }
        let _ = writeln!(text, "detector D{}", num_det - 1);
        if let Ok(mirror_dem) = DetectorErrorModel::from_text(&text)
            && let Ok(mirror_osd) = BpOsdDecoder::from_model(&mirror_dem)
        {
            let mirror_lsd = mirror_osd.clone().with_localized_statistics(true);
            let mirror_relay = mirror_osd.clone().with_relay_legs(2);
            for (decoder, tag) in [
                (&mirror_osd, "bposd-parity"),
                (&mirror_lsd, "bplsd-parity"),
                (&mirror_relay, "bprelay-parity"),
            ] {
                let sol = decoder
                    .decode_packed(&syn_sm)
                    .unwrap_or_else(|e| panic!("{tag}: mirror decode failed: {e}"));
                assert_eq!(sol.num_shots(), num_shots, "{tag}: shot count");
                assert_eq!(sol.num_measurements(), columns.len(), "{tag}: column count");
                for (shot, &want_syn) in syn_masks.iter().enumerate() {
                    let mut got_syn = 0u64;
                    for (col_idx, &(col_mask, _)) in columns.iter().enumerate() {
                        if sol.get_bit(shot, col_idx) {
                            got_syn ^= col_mask;
                        }
                    }
                    assert_eq!(
                        got_syn, want_syn,
                        "{tag}: shot {shot} parity mismatch (got {got_syn:#x}, want {want_syn:#x})"
                    );
                }
            }
        }
    }
}

/// Exercise compilation, DEM extraction, text export, and bounded execution on a valid
/// [`QecProgram`]. Errors are expected for unsupported combinations; only panics fail.
pub fn exercise_qec_program(mut program: QecProgram) {
    if program.num_qubits() > MAX_EXEC_QUBITS
        || program.ops().len() > MAX_EXEC_OPS
        || program.num_measurements() > MAX_EXEC_MEASUREMENTS
        || program.num_detectors() > MAX_EXEC_DETECTORS
        || program.num_observables() > MAX_EXEC_OBSERVABLES
    {
        return;
    }

    let _ = program.detector_rows();
    let _ = program.observable_rows();
    let _ = program.postselection_rows();

    if let Ok(rendered) = program.to_text() {
        let _ = parse_qec_program(&rendered);
    }

    let mut opts = program.options();
    opts.shots = opts.shots.clamp(1, 16);
    opts.seed = 42;
    program.set_options(opts);

    let _ = compile_qec_program_rows(&program);
    let _ = program.compile_sampler();

    let mut sampled_detectors: Option<PackedShots> = None;
    if let Ok(res) = run_qec_program(&program) {
        check_sample_invariants(&program, &res);
        sampled_detectors = Some(res.detectors);
    }

    if let Ok(dem) = program.detector_error_model() {
        let rendered = dem.to_text();
        let _ = DetectorErrorModel::from_text(&rendered);
        let _ = dem.decompose_graphlike();
        exercise_decoders_on_dem(&dem, sampled_detectors.as_ref());
    }

    if program.num_qubits() <= MAX_REF_QUBITS && program.num_measurements() <= MAX_REF_MEASUREMENTS
    {
        if let Ok(res) = run_qec_program_reference(&program) {
            check_sample_invariants(&program, &res);
        }
        if program.num_expectation_values() > 0 {
            for strategy in [QecTStrategy::Auto, QecTStrategy::Spd, QecTStrategy::Camps] {
                if let Ok(res) = run_qec_program_with_strategy(&program, strategy) {
                    check_sample_invariants(&program, &res);
                }
            }
        }
    }
}

/// Parse `text` through native QEC, Stim, and DEM parsers and exercise any resulting
/// program.
pub fn check_qec_raw_text(text: &str) {
    if let Ok(program) = parse_qec_program(text) {
        exercise_qec_program(program);
    }
    if let Ok(program) = parse_stim_circuit(text) {
        exercise_qec_program(program);
    }
    if let Ok(dem) = DetectorErrorModel::from_text(text) {
        exercise_decoders_on_dem(&dem, None);
    }
}

/// Assemble a token stream from `data` and run [`check_qec_raw_text`].
pub fn check_qec_tokens(data: &[u8]) {
    check_qec_raw_text(&qec_from_tokens(data));
}

fn basis_from_byte(b: u8) -> QecBasis {
    match b % 3 {
        0 => QecBasis::X,
        1 => QecBasis::Y,
        _ => QecBasis::Z,
    }
}

fn prob_from_byte(b: u8) -> f64 {
    match b % 8 {
        0 => 0.0,
        1 => 0.01,
        2 => 0.05,
        3 => 0.25,
        4 => 0.5,
        5 => 1.0,
        6 => -0.1,
        _ => 1.2,
    }
}

fn record_refs(b: &mut Bytes<'_>, num_meas: usize) -> Vec<QecRecordRef> {
    let count = 1 + b.below(3);
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let pick = b.byte();
        if num_meas > 0 && !pick.is_multiple_of(4) {
            if pick.is_multiple_of(2) {
                let dist = 1 + b.below(num_meas);
                if let Ok(r) = QecRecordRef::lookback(dist) {
                    out.push(r);
                }
            } else {
                out.push(QecRecordRef::absolute(b.below(num_meas)));
            }
        } else {
            // Exercise out-of-range record validation as well as valid refs.
            let _ = QecRecordRef::lookback(0);
            out.push(QecRecordRef::absolute(num_meas + b.below(3)));
        }
    }
    out
}

fn qec_pauli_terms(b: &mut Bytes<'_>, n: usize) -> Vec<QecPauli> {
    if n == 0 {
        return Vec::new();
    }
    let weight = 1 + b.below(n.min(3));
    b.distinct(n, weight)
        .into_iter()
        .map(|q| QecPauli::new(basis_from_byte(b.byte()), q))
        .collect()
}

/// Decode a byte tape into builder operations on a [`QecProgram`] and exercise the built
/// program through compilation and execution.
pub fn check_qec_builder(data: &[u8]) {
    let mut b = Bytes::new(data);
    let n = 1 + b.below(6);
    let flags = b.byte();
    let shots = 4 + b.below(13);
    let chunk_size = match flags & 3 {
        0 => None,
        1 => Some(2),
        2 => Some(8),
        _ => Some(0),
    };
    let options = QecOptions {
        shots,
        seed: 42,
        chunk_size,
        keep_measurements: (flags & 4) == 0,
        detector_reference: if (flags & 8) == 0 {
            QecDetectorReference::Noiseless
        } else {
            QecDetectorReference::Raw
        },
    };

    let mut program = QecProgram::with_options(n, options);
    let op_budget = 24;
    while !b.exhausted() && program.ops().len() < op_budget {
        let num_meas = program.num_measurements();
        match b.below(18) {
            0..=3 => {
                let gate = match b.below(11) {
                    0 => Gate::Id,
                    1 => Gate::X,
                    2 => Gate::Y,
                    3 => Gate::Z,
                    4 => Gate::H,
                    5 => Gate::S,
                    6 => Gate::Sdg,
                    7 => Gate::SX,
                    8 => Gate::SXdg,
                    9 => Gate::T,
                    _ => Gate::Tdg,
                };
                let q = b.below(n + 1);
                let _ = program.push_gate(gate, &[q]);
            }
            4 | 5 if n >= 2 => {
                let gate = match b.below(3) {
                    0 => Gate::Cx,
                    1 => Gate::Cz,
                    _ => Gate::Swap,
                };
                let targets = if b.byte().is_multiple_of(8) {
                    let q = b.below(n);
                    vec![q, q]
                } else {
                    b.distinct(n, 2)
                };
                let _ = program.push_gate(gate, &targets);
            }
            6 => {
                let basis = basis_from_byte(b.byte());
                let q = b.below(n + 1);
                let _ = program.reset(basis, q);
            }
            7 | 8 => {
                let basis = basis_from_byte(b.byte());
                let q = b.below(n + 1);
                let _ = program.measure(basis, q);
            }
            9 => {
                let terms = qec_pauli_terms(&mut b, n);
                let _ = program.measure_pauli_product(&terms);
            }
            10 => {
                let refs = record_refs(&mut b, num_meas);
                let coords = if b.byte().is_multiple_of(2) {
                    vec![f64::from(b.byte()), f64::from(b.byte())]
                } else {
                    Vec::new()
                };
                let _ = program.detector_with_coords(&refs, &coords);
            }
            11 => {
                let obs = b.below(4);
                let refs = record_refs(&mut b, num_meas);
                let _ = program.observable_include(obs, &refs);
            }
            12 => {
                let refs = record_refs(&mut b, num_meas);
                let expected = b.byte().is_multiple_of(2);
                let _ = program.postselect(&refs, expected);
            }
            13 => {
                let terms = qec_pauli_terms(&mut b, n);
                let coeff = (f64::from(b.byte()) - 128.0) / 64.0;
                let _ = program.expectation_value(&terms, coeff);
            }
            14 => {
                let p = prob_from_byte(b.byte());
                let channel = match b.below(10) {
                    0 => QecNoise::XError(p),
                    1 => QecNoise::YError(p),
                    2 => QecNoise::ZError(p),
                    3 => QecNoise::Depolarize1(p),
                    4 => QecNoise::Depolarize2(p),
                    5 => QecNoise::PauliChannel1([p * 0.25, p * 0.25, p * 0.25]),
                    6 => QecNoise::PauliChannel2(Box::new([p * 0.05; 15])),
                    7 => QecNoise::Leak(p),
                    8 => QecNoise::Seep(p),
                    _ => QecNoise::LeakTransport(p),
                };
                let is_pair = matches!(
                    channel,
                    QecNoise::Depolarize2(_)
                        | QecNoise::PauliChannel2(_)
                        | QecNoise::LeakTransport(_)
                );
                let targets = if is_pair && n >= 2 {
                    b.distinct(n, 2)
                } else {
                    vec![b.below(n)]
                };
                let _ = program.noise(channel, &targets);
            }
            15 => {
                let refs = record_refs(&mut b, num_meas);
                let expected = b.byte().is_multiple_of(2);
                let body = match b.below(3) {
                    0 => vec![QecOp::Gate {
                        gate: [Gate::X, Gate::Y, Gate::Z, Gate::Id][b.below(4)].clone(),
                        targets: vec![b.below(n)],
                    }],
                    1 => vec![QecOp::Gate {
                        gate: Gate::H,
                        targets: vec![b.below(n)],
                    }],
                    _ => vec![QecOp::Reset {
                        basis: basis_from_byte(b.byte()),
                        qubit: b.below(n),
                    }],
                };
                let _ = program.feedforward(&refs, expected, body);
            }
            16 => {
                let op = match b.below(5) {
                    0 => QecOp::CorrelatedError {
                        branches: vec![
                            QecCorrelatedBranch {
                                probability: prob_from_byte(b.byte()),
                                terms: qec_pauli_terms(&mut b, n),
                            },
                            QecCorrelatedBranch {
                                probability: prob_from_byte(b.byte()),
                                terms: qec_pauli_terms(&mut b, n),
                            },
                        ],
                    },
                    1 => QecOp::HeraldedErase {
                        probability: prob_from_byte(b.byte()),
                        qubit: b.below(n),
                    },
                    2 => QecOp::Pad {
                        value: b.byte().is_multiple_of(2),
                    },
                    3 => QecOp::RecordFlip {
                        probability: prob_from_byte(b.byte()),
                    },
                    _ => QecOp::HeraldedPauliChannel1 {
                        probabilities: [
                            prob_from_byte(b.byte()) * 0.2,
                            prob_from_byte(b.byte()) * 0.2,
                            prob_from_byte(b.byte()) * 0.2,
                            prob_from_byte(b.byte()) * 0.2,
                        ],
                        qubit: b.below(n),
                    },
                };
                let _ = program.push_op(op);
            }
            _ => {
                let _ = program.push_op(QecOp::Tick);
            }
        }
    }

    exercise_qec_program(program);
}

/// Top-level `qec_text` fuzz target entry point.
///
/// Inputs beginning with an ASCII byte (`< 0x80`) parse as raw QEC and Stim text, so
/// human-readable seed files exercise the text parsers directly. Inputs starting with
/// `>= 0x80` alternate between token-assembled text and builder-constructed programs.
pub fn check_qec_text(data: &[u8]) {
    match data.first().copied() {
        None => {
            check_qec_raw_text("");
            check_qec_builder(&[]);
        }
        Some(tag) if tag >= 0x80 && tag.is_multiple_of(2) => check_qec_tokens(&data[1..]),
        Some(tag) if tag >= 0x80 => check_qec_builder(&data[1..]),
        Some(_) => check_qec_raw_text(&String::from_utf8_lossy(data)),
    }
}
