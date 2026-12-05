//! Integration tests for herald-aware dynamic erasure DEM derivation,
//! unified parity-route herald sampling, and dynamic BP+OSD/LSD, MWPM, and
//! Union-Find decoding.

use prism_q::{
    BpMethod, BpOsdDecoder, BpOsdOptions, DetectorErrorModel, Gate, HeraldedDem, MatchingDecoder,
    OsdMethod, PackedShots, QecBasis, QecCircuitNoise, QecOp, QecOptions, QecProgram, QecRecordRef,
    UnionFindDecoder, run_qec_program, run_qec_program_reference,
};

fn add_erasure_noise(
    base: &QecProgram,
    num_data: usize,
    p_data: f64,
    p_cx: f64,
    options: QecOptions,
) -> QecProgram {
    let mut old_to_new: Vec<usize> = Vec::with_capacity(base.num_measurements());
    let mut old_meas = 0usize;
    let mut new_meas = 0usize;
    let mut ops = Vec::with_capacity(base.ops().len() * 2);

    let resolve_old = |rec: QecRecordRef, cur_old: usize| -> usize {
        match rec {
            QecRecordRef::Absolute(i) => i,
            QecRecordRef::Lookback(k) => cur_old - k,
            _ => unreachable!(),
        }
    };

    let total_reset_ticks = base
        .ops()
        .iter()
        .enumerate()
        .filter(|&(i, op)| {
            matches!(op, QecOp::Tick)
                && base.ops()[..i]
                    .iter()
                    .rev()
                    .find(|prev| !matches!(prev, QecOp::Noise { .. }))
                    .is_some_and(|prev| matches!(prev, QecOp::Reset { .. }))
        })
        .count();
    let mut seen_reset_ticks = 0usize;
    let mut last_non_noise_was_reset = false;

    for op in base.ops() {
        match op {
            QecOp::Tick => {
                ops.push(QecOp::Tick);
                if last_non_noise_was_reset {
                    seen_reset_ticks += 1;
                    if p_data > 0.0 && seen_reset_ticks < total_reset_ticks {
                        for q in 0..num_data {
                            ops.push(QecOp::HeraldedErase {
                                probability: p_data,
                                qubit: q,
                            });
                            new_meas += 1;
                        }
                    }
                }
                last_non_noise_was_reset = false;
            }
            QecOp::Reset { .. } => {
                ops.push(op.clone());
                last_non_noise_was_reset = true;
            }
            QecOp::Noise { .. } => {
                ops.push(op.clone());
            }
            QecOp::Gate { gate, targets } => {
                ops.push(op.clone());
                if p_cx > 0.0 && matches!(gate, Gate::Cx) {
                    for &q in targets {
                        ops.push(QecOp::HeraldedErase {
                            probability: p_cx,
                            qubit: q,
                        });
                        new_meas += 1;
                    }
                }
                last_non_noise_was_reset = false;
            }
            QecOp::Measure { .. }
            | QecOp::MeasurePauliProduct { .. }
            | QecOp::HeraldedErase { .. }
            | QecOp::HeraldedPauliChannel1 { .. }
            | QecOp::Pad { .. } => {
                old_to_new.push(new_meas);
                old_meas += 1;
                new_meas += 1;
                ops.push(op.clone());
                last_non_noise_was_reset = false;
            }
            QecOp::Detector { records, coords } => {
                let remapped = records
                    .iter()
                    .map(|&r| QecRecordRef::Absolute(old_to_new[resolve_old(r, old_meas)]))
                    .collect();
                ops.push(QecOp::Detector {
                    records: remapped,
                    coords: coords.clone(),
                });
            }
            QecOp::ObservableInclude {
                observable,
                records,
            } => {
                let remapped = records
                    .iter()
                    .map(|&r| QecRecordRef::Absolute(old_to_new[resolve_old(r, old_meas)]))
                    .collect();
                ops.push(QecOp::ObservableInclude {
                    observable: *observable,
                    records: remapped,
                });
            }
            other => {
                ops.push(other.clone());
                last_non_noise_was_reset = false;
            }
        }
    }
    QecProgram::from_ops(base.num_qubits(), options, ops).unwrap()
}

fn pure_erasure_surface(
    distance: usize,
    rounds: usize,
    p_data: f64,
    p_cx: f64,
    options: QecOptions,
) -> QecProgram {
    let clean =
        QecProgram::surface_memory(distance, rounds, QecBasis::Z, &QecCircuitNoise::default())
            .unwrap();
    add_erasure_noise(&clean, distance * distance, p_data, p_cx, options)
}

fn background_only_dem(hdem: &HeraldedDem) -> DetectorErrorModel {
    let mut text = String::new();
    for (m, &bg) in hdem
        .static_model()
        .mechanisms()
        .iter()
        .zip(hdem.background_probabilities())
    {
        if bg == 0.0 {
            continue;
        }
        text.push_str(&format!("error({bg})"));
        for &d in m.detectors() {
            text.push_str(&format!(" D{d}"));
        }
        for &o in m.observables() {
            text.push_str(&format!(" L{o}"));
        }
        text.push('\n');
    }
    for d in 0..hdem.num_detectors() {
        text.push_str(&format!("detector D{d}\n"));
    }
    for o in 0..hdem.num_observables() {
        text.push_str(&format!("logical_observable L{o}\n"));
    }
    DetectorErrorModel::from_text(&text).unwrap()
}

#[test]
fn parity_records_compiled_and_reference_agree_on_heralds() {
    let text = "
        R 0 1 2 3 4
        HERALDED_ERASE(0.12) 0 2 4
        HERALDED_PAULI_CHANNEL_1(0.02, 0.04, 0.01, 0.03) 2
        X_ERROR(0.005) 0 2 4
        CX 0 1 2 1 2 3 4 3
        M 1 3
        DETECTOR rec[-2]
        DETECTOR rec[-1]
        M 0 2 4
        OBSERVABLE_INCLUDE(0) rec[-3] rec[-2] rec[-1]
    ";
    let mut prog_parity = QecProgram::from_text(text).unwrap();
    prog_parity.set_options(QecOptions {
        shots: 512,
        seed: 42,
        keep_measurements: false,
        ..QecOptions::default()
    });
    let res_parity = run_qec_program(&prog_parity).unwrap();
    let h_parity = res_parity
        .heralds
        .as_ref()
        .expect("parity route must populate heralds");
    assert_eq!(h_parity.num_shots(), 512);
    assert_eq!(h_parity.num_measurements(), 4);

    let mut prog_records = QecProgram::from_text(text).unwrap();
    prog_records.set_options(QecOptions {
        shots: 512,
        seed: 42,
        keep_measurements: true,
        ..QecOptions::default()
    });
    let res_records = run_qec_program(&prog_records).unwrap();
    let h_records = res_records
        .heralds
        .as_ref()
        .expect("records route must populate heralds");
    assert_eq!(
        res_parity.detectors.to_shots(),
        res_records.detectors.to_shots()
    );
    assert_eq!(
        res_parity.observables.to_shots(),
        res_records.observables.to_shots()
    );
    assert_eq!(h_parity.to_shots(), h_records.to_shots());

    let hdem = prog_parity.heralded_detector_error_model().unwrap();
    assert_eq!(hdem.num_heralds(), 4);
    let extracted = hdem.extract_heralds(&res_records.measurements).unwrap();
    assert_eq!(extracted.to_shots(), h_records.to_shots());

    // Chunked records route matches bit-for-bit.
    let mut prog_chunked = prog_records.clone();
    prog_chunked.set_options(QecOptions {
        shots: 512,
        seed: 42,
        keep_measurements: true,
        chunk_size: Some(37),
        ..QecOptions::default()
    });
    let res_chunked = run_qec_program(&prog_chunked).unwrap();
    assert_eq!(
        res_chunked.heralds.as_ref().unwrap().to_shots(),
        h_parity.to_shots()
    );

    // Compiled sampler matches bit-for-bit on both keep_measurements=false and true.
    let mut sampler_parity = prog_parity.compile_sampler().unwrap();
    let samp_p = sampler_parity.sample(512, Some(42)).unwrap();
    assert_eq!(
        samp_p.heralds.as_ref().unwrap().to_shots(),
        h_parity.to_shots()
    );
    assert_eq!(samp_p.detectors.to_shots(), res_parity.detectors.to_shots());

    let mut sampler_records = prog_records.compile_sampler().unwrap();
    let samp_r = sampler_records.sample(512, Some(42)).unwrap();
    assert_eq!(
        samp_r.heralds.as_ref().unwrap().to_shots(),
        h_parity.to_shots()
    );

    // Reference runner also populates heralds with matching column count.
    let mut prog_ref = prog_records.clone();
    prog_ref.set_options(QecOptions {
        shots: 64,
        seed: 42,
        keep_measurements: true,
        ..QecOptions::default()
    });
    let res_ref = run_qec_program_reference(&prog_ref).unwrap();
    let h_ref = res_ref
        .heralds
        .as_ref()
        .expect("reference runner populates heralds");
    assert_eq!(h_ref.num_shots(), 64);
    assert_eq!(h_ref.num_measurements(), 4);

    // Non-heralded program leaves heralds as None.
    let mut plain = QecProgram::from_text(
        "R 0 1\nX_ERROR(0.05) 0\nCX 0 1\nM 1\nDETECTOR rec[-1]\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]",
    )
    .unwrap();
    plain.set_options(QecOptions {
        shots: 32,
        seed: 42,
        keep_measurements: false,
        ..QecOptions::default()
    });
    assert!(run_qec_program(&plain).unwrap().heralds.is_none());

    // Zero-probability heralded op still aligns column counts between sampler and HeraldedDem.
    let mut zero_h = QecProgram::from_text(
        "R 0 1\nHERALDED_ERASE(0.0) 0\nCX 0 1\nM 1\nDETECTOR rec[-1]\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]",
    )
    .unwrap();
    zero_h.set_options(QecOptions {
        shots: 16,
        seed: 42,
        keep_measurements: false,
        ..QecOptions::default()
    });
    let zero_dem = zero_h.heralded_detector_error_model().unwrap();
    let zero_res = run_qec_program(&zero_h).unwrap();
    let zero_heralds = zero_res.heralds.as_ref().unwrap();
    assert_eq!(zero_dem.num_heralds(), 1);
    assert_eq!(zero_heralds.num_measurements(), 1);
    assert!(zero_heralds.raw_data().iter().all(|&w| w == 0));
}

#[test]
fn product_factorization_and_multi_herald_combining() {
    // Distinct X (D0) and Z (D1) symptoms on qubit 0: HERALDED_ERASE factorizes into
    // exact independent X (q=0.5) and Z (q=0.5) mechanisms with no Y hyperedge.
    let prog = QecProgram::from_text(
        "R 0 1 2
         H 0
         CX 0 1
         HERALDED_ERASE(0.08) 0
         CX 0 1
         H 0
         M 0 1
         DETECTOR rec[-2]
         DETECTOR rec[-1]",
    )
    .unwrap();
    let dem = prog.heralded_detector_error_model().unwrap();
    assert_eq!(dem.num_heralds(), 1);
    let begin = dem.herald_offsets()[0] as usize;
    let end = dem.herald_offsets()[1] as usize;
    let targets = &dem.herald_targets()[begin..end];
    assert_eq!(targets.len(), 2);
    for &(m, q) in targets {
        assert!(
            (q - 0.5).abs() < 1e-12,
            "expected exact 0.5 factor, got {q}"
        );
        assert_eq!(
            dem.static_model().mechanisms()[m as usize]
                .detectors()
                .len(),
            1,
            "product factorization must emit weight-1 X and Z mechanisms, not weight-2 Y"
        );
    }

    // Non-factorizable channel q = [0, 1/3, 1/3, 1/3] emits X, Y, Z directly.
    let non_prod = QecProgram::from_text(
        "R 0 1 2
         H 0
         CX 0 1
         HERALDED_PAULI_CHANNEL_1(0.0, 0.03, 0.03, 0.03) 0
         CX 0 1
         H 0
         M 0 1
         DETECTOR rec[-2]
         DETECTOR rec[-1]",
    )
    .unwrap();
    let np_dem = non_prod.heralded_detector_error_model().unwrap();
    let np_targets = &np_dem.herald_targets()
        [np_dem.herald_offsets()[0] as usize..np_dem.herald_offsets()[1] as usize];
    assert_eq!(np_targets.len(), 3);
    for &(_, q) in np_targets {
        assert!((q - 1.0 / 3.0).abs() < 1e-12);
    }

    // Multi-herald + background Pauli on same symptom.
    let multi = QecProgram::from_text(
        "R 0 1
         HERALDED_ERASE(0.04) 0
         HERALDED_ERASE(0.04) 0
         X_ERROR(0.01) 0
         CX 0 1
         M 1
         DETECTOR rec[-1]
         M 0
         OBSERVABLE_INCLUDE(0) rec[-1]",
    )
    .unwrap();
    let m_dem = multi.heralded_detector_error_model().unwrap();
    assert_eq!(m_dem.num_heralds(), 2);
    assert_eq!(m_dem.num_mechanisms(), 1);
    assert!((m_dem.background_probabilities()[0] - 0.01).abs() < 1e-12);
    assert_eq!(m_dem.herald_targets().len(), 2);
    assert!((m_dem.herald_targets()[0].1 - 0.5).abs() < 1e-12);
    assert!((m_dem.herald_targets()[1].1 - 0.5).abs() < 1e-12);
}

#[test]
fn zero_herald_fast_path_matches_background_only_bit_for_bit() {
    let base =
        QecProgram::surface_memory(3, 3, QecBasis::Z, &QecCircuitNoise::uniform(0.005)).unwrap();
    let opts = QecOptions {
        shots: 512,
        seed: 42,
        keep_measurements: false,
        ..QecOptions::default()
    };
    let heralded = add_erasure_noise(&base, 9, 0.02, 0.005, opts);
    let hdem = heralded.heralded_detector_error_model().unwrap();
    let gdem = hdem.decompose_graphlike().unwrap();

    // Build static DEMs using exact background probabilities.
    let bg_static = background_only_dem(&hdem);
    let bg_graph_static = background_only_dem(&gdem);

    // Sample from the background-only program so every defect comes from background mechanisms
    // (zero heralds fired) and both decoders solve the exact same background graph.
    let mut base_sampled = base.clone();
    base_sampled.set_options(opts);
    let sample = run_qec_program(&base_sampled).unwrap();
    let zero_heralds = PackedShots::from_shot_major(
        vec![0u64; sample.total_shots * hdem.num_heralds().div_ceil(64)],
        sample.total_shots,
        hdem.num_heralds(),
    );

    let bg_mwpm = MatchingDecoder::from_model(&bg_graph_static).unwrap();
    let dyn_mwpm = MatchingDecoder::from_heralded_model(&gdem).unwrap();
    assert_eq!(
        bg_mwpm.decode_packed(&sample.detectors).unwrap().to_shots(),
        dyn_mwpm
            .decode_packed_heralded(&sample.detectors, &zero_heralds)
            .unwrap()
            .to_shots()
    );

    let bg_uf = UnionFindDecoder::from_model(&bg_graph_static).unwrap();
    let dyn_uf = UnionFindDecoder::from_heralded_model(&gdem).unwrap();
    assert_eq!(
        bg_uf.decode_packed(&sample.detectors).unwrap().to_shots(),
        dyn_uf
            .decode_packed_heralded(&sample.detectors, &zero_heralds)
            .unwrap()
            .to_shots()
    );

    let bg_bp = BpOsdDecoder::from_model(&bg_static).unwrap();
    let dyn_bp = BpOsdDecoder::from_heralded_model(&hdem).unwrap();
    assert_eq!(
        bg_bp.decode_packed(&sample.detectors).unwrap().to_shots(),
        dyn_bp
            .decode_packed_heralded(&sample.detectors, &zero_heralds)
            .unwrap()
            .to_shots()
    );
}

#[test]
fn pure_erasure_zero_background_decodes_cleanly() {
    let opts = QecOptions {
        shots: 1024,
        seed: 42,
        keep_measurements: false,
        ..QecOptions::default()
    };
    let prog = pure_erasure_surface(5, 5, 0.02, 0.005, opts);
    let hdem = prog.heralded_detector_error_model().unwrap();
    assert!(hdem.background_probabilities().iter().all(|&p| p == 0.0));
    let gdem = hdem.decompose_graphlike().unwrap();
    assert!(gdem.background_probabilities().iter().all(|&p| p == 0.0));

    let res = run_qec_program(&prog).unwrap();
    let heralds = res.heralds.as_ref().unwrap();

    let static_mwpm = MatchingDecoder::from_model(gdem.static_model()).unwrap();
    let dyn_mwpm = MatchingDecoder::from_heralded_model(&gdem).unwrap();
    let dyn_uf = UnionFindDecoder::from_heralded_model(&gdem).unwrap();
    let dyn_bp = BpOsdDecoder::from_heralded_model(&hdem).unwrap();
    let dyn_lsd = dyn_bp.clone().with_localized_statistics(true);

    let ler_static = static_mwpm
        .logical_error_rate(&res.detectors, &res.observables)
        .unwrap();
    let ler_mwpm = dyn_mwpm
        .logical_error_rate_heralded(&res.detectors, heralds, &res.observables)
        .unwrap();
    let ler_uf = dyn_uf
        .logical_error_rate_heralded(&res.detectors, heralds, &res.observables)
        .unwrap();
    let ler_bp = dyn_bp
        .logical_error_rate_heralded(&res.detectors, heralds, &res.observables)
        .unwrap();
    let ler_lsd = dyn_lsd
        .logical_error_rate_heralded(&res.detectors, heralds, &res.observables)
        .unwrap();

    assert!(
        ler_static > 0.01,
        "expected nonzero static LER, got {ler_static}"
    );
    assert!(
        ler_mwpm < ler_static * 0.25,
        "MWPM {ler_mwpm} vs {ler_static}"
    );
    assert!(ler_uf < ler_static * 0.25, "UF {ler_uf} vs {ler_static}");
    assert!(
        ler_bp < ler_static * 0.25,
        "BP+OSD {ler_bp} vs {ler_static}"
    );
    assert!(
        ler_lsd < ler_static * 0.25,
        "BP+LSD {ler_lsd} vs {ler_static}"
    );
}

#[test]
fn negative_llr_bypasses_zero_syndrome_shortcut_and_decodes_biased_channel() {
    // Three distinct columns forming a zero-syndrome cycle {D0}, {D0, D1}, {D1} with L0 on
    // column 0: selecting all three gives syndrome [0, 0] and flips L0. When all three heralds
    // fire with q = 0.9 (LLR = -ln(9) < 0), the zero-syndrome shortcut must be bypassed so
    // BP+OSD selects all three columns and predicts L0 = true.
    let model = DetectorErrorModel::from_text(
        "error(0.05) D0 L0\nerror(0.05) D0 D1\nerror(0.05) D1\ndetector D0\ndetector D1\nlogical_observable L0\n",
    )
    .unwrap();
    let hdem = HeraldedDem::from_parts(
        model,
        vec![0.01, 0.01, 0.01],
        vec![0, 1, 2],
        vec![0, 1, 2, 3],
        vec![(0, 0.9), (1, 0.9), (2, 0.9)],
    )
    .unwrap();

    for bp_method in [BpMethod::MinSum { scaling: 0.625 }, BpMethod::ProductSum] {
        let opts = BpOsdOptions {
            max_iterations: 20,
            bp_method,
            osd_method: OsdMethod::Exhaustive { order: 4 },
        };
        let dec = BpOsdDecoder::with_heralded_options(&hdem, opts).unwrap();
        // Zero syndrome, no heralds -> L0 = false.
        assert_eq!(
            dec.decode_shot_heralded(&[false, false], &[false, false, false])
                .unwrap(),
            vec![false]
        );
        // Zero syndrome, all three q=0.9 heralds fired -> negative total LLR -> L0 = true.
        assert_eq!(
            dec.decode_shot_heralded(&[false, false], &[true, true, true])
                .unwrap(),
            vec![true]
        );

        // Packed batch agrees.
        let dets = PackedShots::from_shot_major(vec![0, 0], 2, 2);
        let hers = PackedShots::from_shot_major(vec![0b000, 0b111], 2, 3);
        let pred = dec.decode_packed_heralded(&dets, &hers).unwrap();
        assert!(!pred.get_bit(0, 0));
        assert!(pred.get_bit(1, 0));
    }

    // Biased Z-erasure circuit check (HERALDED_PAULI_CHANNEL_1).
    let mut biased = QecProgram::from_text(
        "R 0 1 2 3 4
         H 0 2 4
         HERALDED_PAULI_CHANNEL_1(0.08, 0.0, 0.0, 0.08) 0 2 4
         Z_ERROR(0.002) 0 2 4
         H 0 2 4
         CX 0 1 2 1 2 3 4 3
         M 1 3
         DETECTOR rec[-2]
         DETECTOR rec[-1]
         M 0 2 4
         OBSERVABLE_INCLUDE(0) rec[-3] rec[-2] rec[-1]",
    )
    .unwrap();
    biased.set_options(QecOptions {
        shots: 2000,
        seed: 42,
        keep_measurements: false,
        ..QecOptions::default()
    });
    let bdem = biased.heralded_detector_error_model().unwrap();
    let bres = run_qec_program(&biased).unwrap();
    let bh = bres.heralds.as_ref().unwrap();
    let st = BpOsdDecoder::from_model(bdem.static_model()).unwrap();
    let dy = BpOsdDecoder::from_heralded_model(&bdem).unwrap();
    let ler_st = st
        .logical_error_rate(&bres.detectors, &bres.observables)
        .unwrap();
    let ler_dy = dy
        .logical_error_rate_heralded(&bres.detectors, bh, &bres.observables)
        .unwrap();
    assert!(
        ler_dy < ler_st,
        "biased Z-erasure dynamic {ler_dy} vs static {ler_st}"
    );
}

#[test]
fn bposd_avx2_heralded_batch_matches_scalar_bit_for_bit() {
    // Circuit-level surface code d=5 has nnz >> 512, exercising AVX2 8-wide layered f32 BP.
    let base =
        QecProgram::surface_memory(5, 5, QecBasis::Z, &QecCircuitNoise::uniform(0.002)).unwrap();
    let opts = QecOptions {
        shots: 128,
        seed: 42,
        keep_measurements: false,
        ..QecOptions::default()
    };
    let prog = add_erasure_noise(&base, 25, 0.02, 0.005, opts);
    let hdem = prog.heralded_detector_error_model().unwrap();
    let res = run_qec_program(&prog).unwrap();
    let heralds = res.heralds.as_ref().unwrap();

    for use_lsd in [false, true] {
        let dec = BpOsdDecoder::from_heralded_model(&hdem)
            .unwrap()
            .with_localized_statistics(use_lsd);
        let packed = dec.decode_packed_heralded(&res.detectors, heralds).unwrap();
        let det_shots = res.detectors.to_shots();
        let her_shots = heralds.to_shots();
        for shot in 0..res.total_shots {
            let scalar = dec
                .decode_shot_heralded(&det_shots[shot], &her_shots[shot])
                .unwrap();
            assert_eq!(
                scalar[0],
                packed.get_bit(shot, 0),
                "AVX2 batch vs scalar mismatch at shot {shot} (lsd={use_lsd})"
            );
        }
    }
}

#[test]
fn mwpm_lazy_boundary_matches_precomputed_dijkstra_bit_for_bit() {
    let mut prog =
        QecProgram::surface_memory(5, 5, QecBasis::Z, &QecCircuitNoise::uniform(0.005)).unwrap();
    prog.set_options(QecOptions {
        shots: 1000,
        seed: 42,
        keep_measurements: false,
        ..QecOptions::default()
    });
    let static_dem = prog
        .detector_error_model()
        .unwrap()
        .decompose_graphlike()
        .unwrap();
    let bg_probs: Vec<f64> = static_dem
        .mechanisms()
        .iter()
        .map(|m| m.probability())
        .collect();
    // Dummy herald with q=0.0 targeting mechanism 0: leaves every edge weight identical
    // while forcing dynamic lazy boundary discovery on every shot.
    let dummy_hdem = HeraldedDem::from_parts(
        static_dem.clone(),
        bg_probs,
        vec![0],
        vec![0, 1],
        vec![(0, 0.0)],
    )
    .unwrap();

    let res = run_qec_program(&prog).unwrap();
    let all_one_heralds =
        PackedShots::from_shot_major(vec![1u64; res.total_shots], res.total_shots, 1);

    let static_mwpm = MatchingDecoder::from_model(&static_dem).unwrap();
    let lazy_mwpm = MatchingDecoder::from_heralded_model(&dummy_hdem).unwrap();
    assert_eq!(
        static_mwpm
            .decode_packed(&res.detectors)
            .unwrap()
            .to_shots(),
        lazy_mwpm
            .decode_packed_heralded(&res.detectors, &all_one_heralds)
            .unwrap()
            .to_shots()
    );
}

#[test]
fn heralded_decoding_suppresses_ler_on_hypergraph_color_code() {
    let base =
        QecProgram::color_memory(3, 3, QecBasis::Z, &QecCircuitNoise::uniform(0.001)).unwrap();
    let opts = QecOptions {
        shots: 2000,
        seed: 42,
        keep_measurements: false,
        ..QecOptions::default()
    };
    let prog = add_erasure_noise(&base, 7, 0.03, 0.008, opts);
    let hdem = prog.heralded_detector_error_model().unwrap();
    let res = run_qec_program(&prog).unwrap();
    let heralds = res.heralds.as_ref().unwrap();

    let static_bp = BpOsdDecoder::from_model(hdem.static_model()).unwrap();
    let dyn_bp = BpOsdDecoder::from_heralded_model(&hdem).unwrap();
    let dyn_lsd = dyn_bp.clone().with_localized_statistics(true);

    let ler_static = static_bp
        .logical_error_rate(&res.detectors, &res.observables)
        .unwrap();
    let ler_bp = dyn_bp
        .logical_error_rate_heralded(&res.detectors, heralds, &res.observables)
        .unwrap();
    let ler_lsd = dyn_lsd
        .logical_error_rate_heralded(&res.detectors, heralds, &res.observables)
        .unwrap();
    assert!(ler_bp < ler_static, "color BP+OSD {ler_bp} vs {ler_static}");
    assert!(
        ler_lsd < ler_static,
        "color BP+LSD {ler_lsd} vs {ler_static}"
    );
}

#[test]
fn mismatched_dimensions_and_invalid_parts_return_error() {
    let mut prog = QecProgram::from_text(
        "R 0 1 2
         HERALDED_ERASE(0.1) 0 2
         CX 0 1 2 1
         M 1
         DETECTOR rec[-1]
         M 0 2
         OBSERVABLE_INCLUDE(0) rec[-2] rec[-1]",
    )
    .unwrap();
    prog.set_options(QecOptions {
        shots: 16,
        seed: 42,
        keep_measurements: false,
        ..QecOptions::default()
    });
    let hdem = prog.heralded_detector_error_model().unwrap();
    let gdem = hdem.decompose_graphlike().unwrap();
    let res = run_qec_program(&prog).unwrap();
    let heralds = res.heralds.as_ref().unwrap();

    let bp = BpOsdDecoder::from_heralded_model(&hdem).unwrap();
    let mwpm = MatchingDecoder::from_heralded_model(&gdem).unwrap();
    let uf = UnionFindDecoder::from_heralded_model(&gdem).unwrap();

    let bad_shots = PackedShots::from_shot_major(vec![0u64; 8], 8, 2);
    let bad_width = PackedShots::from_shot_major(vec![0u64; 16], 16, 1);
    let bad_det_width = PackedShots::from_shot_major(vec![0u64; 16], 16, 3);

    assert!(
        bp.decode_packed_heralded(&res.detectors, &bad_shots)
            .is_err()
    );
    assert!(
        bp.decode_packed_heralded(&res.detectors, &bad_width)
            .is_err()
    );
    assert!(bp.decode_packed_heralded(&bad_det_width, heralds).is_err());
    assert!(
        bp.decode_shot_heralded(&[false, false], &[false, false])
            .is_err()
    );
    assert!(bp.decode_shot_heralded(&[false], &[false]).is_err());

    assert!(
        mwpm.decode_packed_heralded(&res.detectors, &bad_shots)
            .is_err()
    );
    assert!(
        mwpm.decode_packed_heralded(&res.detectors, &bad_width)
            .is_err()
    );
    assert!(
        mwpm.decode_packed_heralded(&bad_det_width, heralds)
            .is_err()
    );
    assert!(
        mwpm.decode_shot_heralded(&[false, false], &[false, false])
            .is_err()
    );
    assert!(mwpm.decode_shot_heralded(&[false], &[false]).is_err());

    assert!(
        uf.decode_packed_heralded(&res.detectors, &bad_shots)
            .is_err()
    );
    assert!(
        uf.decode_packed_heralded(&res.detectors, &bad_width)
            .is_err()
    );
    assert!(uf.decode_packed_heralded(&bad_det_width, heralds).is_err());
    assert!(
        uf.decode_shot_heralded(&[false, false], &[false, false])
            .is_err()
    );
    assert!(uf.decode_shot_heralded(&[false], &[false]).is_err());

    // Invalid HeraldedDem::from_parts rejections.
    let static_m = hdem.static_model().clone();
    assert!(
        HeraldedDem::from_parts(static_m.clone(), vec![], vec![0], vec![0, 0], vec![]).is_err()
    );
    assert!(
        HeraldedDem::from_parts(
            static_m.clone(),
            vec![0.0; static_m.num_mechanisms()],
            vec![0],
            vec![0],
            vec![]
        )
        .is_err()
    );
    assert!(
        HeraldedDem::from_parts(
            static_m.clone(),
            vec![0.0; static_m.num_mechanisms()],
            vec![0],
            vec![0, 1],
            vec![(999, 0.5)]
        )
        .is_err()
    );
    assert!(
        HeraldedDem::from_parts(
            static_m.clone(),
            vec![0.0; static_m.num_mechanisms()],
            vec![0],
            vec![0, 1],
            vec![(0, 1.5)]
        )
        .is_err()
    );
}
