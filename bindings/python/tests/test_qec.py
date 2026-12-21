import numpy as np
import pytest

import prism_q
from prism_q import QecBasis, QecNoise, QecProgram, QecRecordRef


def _repetition_round():
    qp = QecProgram(3)
    qp.set_options(shots=128, seed=42)
    for q in range(3):
        qp.reset(QecBasis.Z, q)
    qp.push_gate(prism_q.Gate.x(), [0])
    r0 = qp.measure_pauli_product([(QecBasis.Z, 0), (QecBasis.Z, 1)])
    qp.measure_pauli_product([(QecBasis.Z, 1), (QecBasis.Z, 2)])
    qp.detector([QecRecordRef.absolute(r0)])
    qp.detector_lookback([1])
    m0 = qp.measure_z(0)
    qp.observable_include(0, [QecRecordRef.absolute(m0)])
    return qp


def test_program_counts():
    qp = _repetition_round()
    assert qp.num_qubits == 3
    assert qp.num_measurements == 3
    assert qp.num_detectors == 2
    assert qp.num_observables == 1


def test_detectors_and_observables_are_bool_arrays():
    qp = _repetition_round()
    res = qp.run()
    det = res.detectors
    obs = res.observables
    assert det.dtype == np.bool_
    assert det.shape == (128, 2)
    assert obs.shape == (128, 1)
    assert not det.any()
    assert not obs.any()
    assert res.total_shots == 128
    assert res.accepted_shots == 128
    assert res.logical_error_rates() == [0.0]
    assert res.survivor_rate() == 1.0

    qp.set_options(shots=128, seed=42, detector_reference="raw")
    res = qp.run()
    assert res.detectors[:, 0].all()
    assert not res.detectors[:, 1].any()
    assert res.observables[:, 0].all()
    assert res.logical_error_rates() == [1.0]


def test_noise_randomizes_detector():
    qp = QecProgram(2)
    qp.set_options(shots=1024, seed=7)
    qp.reset(QecBasis.Z, 0)
    qp.reset(QecBasis.Z, 1)
    qp.noise(QecNoise.x_error(0.5), [1])
    rr = qp.measure_pauli_product([(QecBasis.Z, 0), (QecBasis.Z, 1)])
    qp.detector([QecRecordRef.absolute(rr)])
    res = qp.run()
    frac = res.detectors[:, 0].mean()
    assert 0.4 < frac < 0.6


def test_postselect_rejects_shots():
    qp = QecProgram(1)
    qp.set_options(shots=512, seed=1)
    qp.reset(QecBasis.Z, 0)
    qp.push_gate(prism_q.Gate.h(), [0])
    r = qp.measure_z(0)
    qp.postselect([QecRecordRef.absolute(r)], False)
    res = qp.run()
    assert res.accepted_shots + res.discarded_shots == res.total_shots == 512
    assert 0 < res.accepted_shots < 512


def test_from_text_parses():
    qp = QecProgram.from_text("R 0 1\nM 0\nM 1\nDETECTOR rec[-2]\n")
    assert qp.num_qubits == 2
    assert qp.num_measurements == 2
    assert qp.num_detectors == 1


def test_from_stim_parses():
    qp = QecProgram.from_stim("R 0 1\nM !0\nCX rec[-1] 1\nM 1\nDETECTOR rec[-1]\n")
    assert qp.num_qubits == 2
    assert qp.num_measurements == 2
    assert qp.num_detectors == 1

    import pytest

    with pytest.raises(prism_q.PrismError, match="native QEC extension"):
        QecProgram.from_stim("T 0")


def test_from_stim_and_dem_from_text_accept_str_objects_and_reject_primitives():
    import pytest

    class StrWrapper:
        def __init__(self, text):
            self._text = text

        def __str__(self):
            return self._text

    class TextSub(str):
        pass

    class NoCustomStr:
        pass

    stim_text = "R 0 1\nH 0\nCX 0 1\nM 0 1\nDETECTOR rec[-1] rec[-2]\n"
    for source in (StrWrapper(stim_text), TextSub(stim_text)):
        qp = QecProgram.from_stim(source)
        assert qp.num_qubits == 2
        assert qp.num_measurements == 2
        assert qp.num_detectors == 1

    dem_text = "error(0.05) D0 L0\ndetector(0, 1) D0\n"
    for source in (StrWrapper(dem_text), TextSub(dem_text)):
        dem = prism_q.DetectorErrorModel.from_text(source)
        assert dem.num_mechanisms == 1
        assert dem.num_detectors == 1
        assert dem.num_observables == 1
        assert dem.detector_coords() == [[0.0, 1.0]]

    for bad in (
        None,
        42,
        3.14,
        True,
        b"H 0\n",
        bytearray(b"H 0\n"),
        ["H 0"],
        ("H 0",),
        {"a": 1},
        {1},
        object(),
        NoCustomStr(),
    ):
        with pytest.raises(TypeError):
            QecProgram.from_stim(bad)
        with pytest.raises(TypeError):
            prism_q.DetectorErrorModel.from_text(bad)


def test_lookback_zero_raises():
    import pytest

    with pytest.raises(prism_q.PrismError):
        QecRecordRef.lookback(0)


def test_detector_error_model_matches_program():
    qp = QecProgram(3)
    qp.noise(QecNoise.x_error(0.05), [0, 1, 2])
    r0 = qp.measure_pauli_product([(QecBasis.Z, 0), (QecBasis.Z, 1)])
    r1 = qp.measure_pauli_product([(QecBasis.Z, 1), (QecBasis.Z, 2)])
    qp.detector([QecRecordRef.absolute(r0)], coords=[0.5, 0.0])
    qp.detector([QecRecordRef.absolute(r1)])
    m0 = qp.measure_z(0)
    qp.observable_include(0, [QecRecordRef.absolute(m0)])

    dem = qp.detector_error_model()
    assert dem.num_detectors == qp.num_detectors == 2
    assert dem.num_observables == qp.num_observables == 1
    # X on qubit 0 flips check 0 and the observable, X on qubit 1 both checks,
    # X on qubit 2 check 1.
    assert dem.num_mechanisms == 3
    probs = dem.probabilities()
    assert probs.dtype == np.float64
    assert np.allclose(probs, 0.05)
    det = dem.detector_matrix()
    obs = dem.observable_matrix()
    assert det.dtype == np.bool_ and det.shape == (2, 3)
    assert obs.shape == (1, 3)
    assert det.tolist() == [[True, True, False], [False, True, True]]
    assert obs.tolist() == [[True, False, False]]
    assert dem.detector_coords() == [[0.5, 0.0], []]
    text = dem.to_text()
    assert text.count("error(") == 3
    assert "detector(0.5, 0) D0" in text
    assert "logical_observable L0" in text

    graphlike = dem.decompose_graphlike()
    assert graphlike.num_mechanisms == dem.num_mechanisms
    assert (graphlike.detector_matrix() == dem.detector_matrix()).all()


def _repetition_memory(rounds, p, shots):
    qp = QecProgram(3)
    qp.set_options(shots=shots, seed=42, chunk_size=4096, keep_measurements=False)
    prev = None
    for _ in range(rounds):
        qp.noise(QecNoise.depolarize1(p), [0, 1, 2])
        checks = [
            qp.measure_pauli_product([(QecBasis.Z, q), (QecBasis.Z, q + 1)])
            for q in range(2)
        ]
        if prev is None:
            for record in checks:
                qp.detector([QecRecordRef.absolute(record)])
        else:
            for record, prior in zip(checks, prev):
                qp.detector([QecRecordRef.absolute(record), QecRecordRef.absolute(prior)])
        prev = checks
    readout = [qp.measure_z(q) for q in range(3)]
    for check in range(2):
        qp.detector(
            [
                QecRecordRef.absolute(readout[check]),
                QecRecordRef.absolute(readout[check + 1]),
                QecRecordRef.absolute(prev[check]),
            ]
        )
    qp.observable_include(0, [QecRecordRef.absolute(readout[0])])
    return qp


def test_decoder_beats_physical_error_rate():
    p = 0.02
    qp = _repetition_memory(3, p, 20_000)
    decoder = prism_q.UnionFindDecoder(qp.detector_error_model())
    assert decoder.num_detectors == qp.num_detectors == 8
    assert decoder.num_observables == 1

    res = qp.run()
    predicted = decoder.decode(res.detectors)
    assert predicted.dtype == np.bool_
    assert predicted.shape == (res.total_shots, 1)
    failures = int((predicted[:, 0] != res.observables[:, 0]).sum())
    # The fixed-seed golden decode count, pinned in `tests/integration/qec_decoder.rs`.
    assert failures == 27
    assert failures / res.total_shots < p


def test_decoder_rejects_bad_inputs():
    import pytest

    qp = _repetition_memory(1, 0.05, 16)
    dem = qp.detector_error_model()
    decoder = prism_q.UnionFindDecoder(dem)
    with pytest.raises(prism_q.PrismError):
        decoder.decode(np.zeros((4, 2), dtype=np.bool_))

    hyper = QecProgram(1)
    hyper.noise(QecNoise.x_error(0.1), [0])
    for _ in range(3):
        record = hyper.measure_pauli_product([(QecBasis.Z, 0)])
        hyper.detector([QecRecordRef.absolute(record)])
    with pytest.raises(prism_q.PrismError, match="decompose_graphlike"):
        prism_q.UnionFindDecoder(hyper.detector_error_model())


def _corrected_bell_pair(shots=256):
    qp = QecProgram(2)
    qp.set_options(shots=shots, seed=11)
    qp.push_gate(prism_q.Gate.h(), [0])
    qp.push_gate(prism_q.Gate.cx(), [0, 1])
    record = qp.measure_z(0)
    body = QecProgram(2)
    body.push_gate(prism_q.Gate.x(), [1])
    qp.feedforward([QecRecordRef.absolute(record)], True, body)
    qp.measure_z(1)
    return qp


def test_feedforward_corrects_on_the_reference_path():
    res = _corrected_bell_pair().run_reference()
    measurements = res.measurements
    assert measurements.shape == (256, 2)
    assert 0 < measurements[:, 0].sum() < 256
    assert not measurements[:, 1].any()


def test_feedforward_pauli_body_runs_compiled():
    measurements = _corrected_bell_pair().run().measurements
    assert 0 < measurements[:, 0].sum() < 256
    assert not measurements[:, 1].any()


def test_feedforward_non_pauli_body_needs_the_reference_path():
    qp = QecProgram(2)
    record = qp.measure_z(0)
    body = QecProgram(2)
    body.push_gate(prism_q.Gate.h(), [1])
    qp.feedforward([QecRecordRef.absolute(record)], True, body)
    qp.measure_z(1)
    with pytest.raises(prism_q.PrismError, match="run_qec_program_reference"):
        qp.run()


def test_feedforward_body_takes_gates_and_resets_only():
    qp = QecProgram(2)
    r = qp.measure_z(0)
    measuring = QecProgram(2)
    measuring.measure_z(1)
    with pytest.raises(prism_q.PrismError):
        qp.feedforward([QecRecordRef.absolute(r)], True, measuring)
    with pytest.raises(prism_q.PrismError):
        qp.feedforward([QecRecordRef.absolute(r)], True, QecProgram(2))
    wide = QecProgram(3)
    wide.push_gate(prism_q.Gate.x(), [2])
    with pytest.raises(prism_q.PrismError):
        qp.feedforward([QecRecordRef.absolute(r)], True, wide)
    resetting = QecProgram(2)
    resetting.reset(QecBasis.Z, 1)
    qp.feedforward([QecRecordRef.lookback(1)], False, resetting)


def _bell_channel_program(channel, shots=4096):
    qp = QecProgram(2)
    qp.set_options(shots=shots, seed=42)
    qp.push_gate(prism_q.Gate.h(), [0])
    qp.push_gate(prism_q.Gate.cx(), [0, 1])
    qp.noise(channel, [0])
    zz = qp.measure_pauli_product([(QecBasis.Z, 0), (QecBasis.Z, 1)])
    xx = qp.measure_pauli_product([(QecBasis.X, 0), (QecBasis.X, 1)])
    qp.detector([QecRecordRef.absolute(zz)])
    qp.detector([QecRecordRef.absolute(xx)])
    return qp


def test_pauli_channels_flip_their_detectors():
    det = _bell_channel_program(QecNoise.y_error(1.0)).run().detectors
    assert det.all()

    channel = QecNoise.pauli_channel_1(0.0, 0.0, 1.0)
    det = _bell_channel_program(channel).run().detectors
    assert not det[:, 0].any() and det[:, 1].all()

    channel = QecNoise.pauli_channel_1(0.1, 0.2, 0.3)
    dem = _bell_channel_program(channel).detector_error_model()
    assert sorted(dem.probabilities().tolist()) == [0.1, 0.2, 0.3]


def test_pauli_channel_2_branches_reach_the_model():
    rates = [0.005 * (k + 1) for k in range(15)]
    qp = QecProgram(2)
    qp.noise(QecNoise.pauli_channel_2(rates), [0, 1])
    qp.detector([QecRecordRef.absolute(qp.measure_z(0))])
    qp.detector([QecRecordRef.absolute(qp.measure_z(1))])
    dem = qp.detector_error_model()
    # Z readout flips on X or Y: first letter on qubit 0, second on qubit 1.
    x_or_y = {1, 2}
    expected = {}
    for k, p in enumerate(rates):
        first, second = (k + 1) // 4, (k + 1) % 4
        key = (first in x_or_y, second in x_or_y)
        if any(key):
            expected[key] = expected.get(key, 0.0) + p
    matrix = dem.detector_matrix()
    got = {
        (bool(matrix[0, m]), bool(matrix[1, m])): p
        for m, p in enumerate(dem.probabilities())
    }
    assert got.keys() == expected.keys()
    for key, p in expected.items():
        assert abs(got[key] - p) < 1e-12


def test_pauli_channel_2_requires_fifteen_rates():
    import pytest

    with pytest.raises((TypeError, ValueError)):
        QecNoise.pauli_channel_2([0.1] * 14)


def test_program_text_round_trips():
    text = "R 0 1\nH 0\nCX 0 1\nDEPOLARIZE2(0.01) 0 1\nM 0 1\nDETECTOR(0, 1) rec[-1] rec[-2]\n"
    qp = QecProgram.from_text(text)
    assert qp.to_text() == text
    again = QecProgram.from_text(qp.to_text())
    assert again.num_detectors == qp.num_detectors == 1


def test_detector_error_model_text_round_trips():
    dem = prism_q.DetectorErrorModel.from_text(
        "error(0.1) D0 D1 ^ D2 L0\nrepeat 2 {\n error(0.01) D0\n shift_detectors(0, 1) 1\n}\n"
        "detector(1, 2) D0\n"
    )
    assert dem.num_mechanisms == 3
    assert dem.num_detectors == 3
    assert dem.num_observables == 1
    assert dem.detector_coords()[2] == [1.0, 4.0]
    assert dem.suggested_decompositions()[0] == [([0, 1], []), ([2], [0])]
    assert dem.suggested_decompositions()[1] == []
    again = prism_q.DetectorErrorModel.from_text(dem.to_text())
    assert again.to_text() == dem.to_text()
    assert (again.detector_matrix() == dem.detector_matrix()).all()

    import pytest

    with pytest.raises(prism_q.PrismError):
        prism_q.DetectorErrorModel.from_text("error(2) D0")


def test_memory_generators_are_deterministic_without_noise():
    programs = [
        QecProgram.repetition_memory(3, 2),
        QecProgram.surface_memory(3, 2),
        QecProgram.surface_memory(3, 2, basis=QecBasis.X),
        QecProgram.color_memory(5, 2, QecBasis.Z),
    ]
    for qp in programs:
        qp.set_options(shots=256, seed=42)
        res = qp.run()
        assert not res.detectors.any()
        assert not res.observables.any()
    assert programs[1].num_qubits == 17
    assert programs[3].num_qubits == 19 + 9


def test_memory_generator_noise_and_decoding():
    noise = prism_q.QecCircuitNoise(
        after_clifford_depolarization=0.01, before_measure_flip_probability=0.01
    )
    assert noise.after_reset_flip_probability == 0.0
    assert prism_q.QecCircuitNoise.uniform(0.02).before_round_data_depolarization == 0.02

    rates = []
    for d in (3, 7):
        qp = QecProgram.repetition_memory(d, d, prism_q.QecCircuitNoise.uniform(0.02))
        qp.set_options(shots=20_000, seed=42)
        decoder = prism_q.UnionFindDecoder(qp.detector_error_model().decompose_graphlike())
        res = qp.run()
        predicted = decoder.decode(res.detectors)
        rates.append(float((predicted[:, 0] != res.observables[:, 0]).mean()))
    assert rates[1] < rates[0]

    qp = QecProgram.surface_memory(3, 3, QecBasis.Z, noise)
    again = QecProgram.from_text(qp.to_text())
    assert again.num_detectors == qp.num_detectors
    assert again.detector_error_model().to_text() == qp.detector_error_model().to_text()


def test_memory_generators_reject_bad_parameters():
    import pytest

    with pytest.raises(prism_q.PrismError):
        QecProgram.color_memory(4, 2)
    with pytest.raises(prism_q.PrismError):
        QecProgram.surface_memory(3, 2, basis=QecBasis.Y)
    with pytest.raises(prism_q.PrismError):
        QecProgram.repetition_memory(3, 0)


def _hypergraph_program():
    hyper = QecProgram(1)
    hyper.set_options(shots=256, seed=42)
    hyper.noise(QecNoise.x_error(0.1), [0])
    for _ in range(3):
        record = hyper.measure_pauli_product([(QecBasis.Z, 0)])
        hyper.detector([QecRecordRef.absolute(record)])
    return hyper


def test_matching_decoder_never_worse_than_union_find():
    p = 0.02
    qp = _repetition_memory(3, p, 20_000)
    dem = qp.detector_error_model()
    res = qp.run()
    union_find = prism_q.UnionFindDecoder(dem)
    matching = prism_q.MatchingDecoder(dem)
    assert matching.num_detectors == 8
    assert matching.num_observables == 1

    predicted = matching.decode(res.detectors)
    assert predicted.dtype == np.bool_
    assert predicted.shape == (res.total_shots, 1)
    failures = int((predicted[:, 0] != res.observables[:, 0]).sum())
    rate = matching.logical_error_rate(res.detectors, res.observables)
    assert rate == failures / res.total_shots
    assert rate <= union_find.logical_error_rate(res.detectors, res.observables)
    assert rate < p


def test_matching_decoder_rejects_hypergraph_models():
    import pytest

    with pytest.raises(prism_q.PrismError, match="decompose_graphlike"):
        prism_q.MatchingDecoder(_hypergraph_program().detector_error_model())


def test_bposd_decoder_accepts_hypergraph_models():
    hyper = _hypergraph_program()
    dem = hyper.detector_error_model()
    decoder = prism_q.BpOsdDecoder(dem, osd_method="exhaustive", osd_order=4)
    assert decoder.num_detectors == 3
    res = hyper.run()
    predicted = decoder.decode(res.detectors)
    assert predicted.shape == (res.total_shots, 0)
    assert decoder.logical_error_rate(res.detectors, res.observables) == 0.0


def test_bposd_decoder_matches_union_find_on_repetition_memory():
    p = 0.02
    qp = _repetition_memory(3, p, 20_000)
    dem = qp.detector_error_model()
    res = qp.run()
    union_find = prism_q.UnionFindDecoder(dem).logical_error_rate(res.detectors, res.observables)
    for bp_method in ("min_sum", "product_sum"):
        decoder = prism_q.BpOsdDecoder(dem, bp_method=bp_method, max_iterations=20)
        rate = decoder.logical_error_rate(res.detectors, res.observables)
        assert rate <= union_find


def test_bposd_decoder_rejects_bad_options():
    import pytest

    dem = _repetition_memory(1, 0.05, 16).detector_error_model()
    with pytest.raises(prism_q.PrismError, match="bp_method"):
        prism_q.BpOsdDecoder(dem, bp_method="sum_product")
    with pytest.raises(prism_q.PrismError, match="osd_method"):
        prism_q.BpOsdDecoder(dem, osd_method="osd1")
    with pytest.raises(prism_q.PrismError, match="scaling"):
        prism_q.BpOsdDecoder(dem, min_sum_scaling=0.0)
    with pytest.raises(prism_q.PrismError, match="exhaustive"):
        prism_q.BpOsdDecoder(dem, osd_method="exhaustive", osd_order=40)
    decoder = prism_q.BpOsdDecoder(dem)
    with pytest.raises(prism_q.PrismError):
        decoder.decode(np.zeros((4, 2), dtype=np.bool_))


def test_decoders_take_packed_rows():
    import pytest

    qp = _repetition_memory(3, 0.02, 2_000)
    dem = qp.detector_error_model()
    res = qp.run()
    for decoder in (
        prism_q.UnionFindDecoder(dem),
        prism_q.MatchingDecoder(dem),
        prism_q.BpOsdDecoder(dem),
        prism_q.TesseractDecoder(dem),
    ):
        packed = decoder.decode_packed(res.packed_detectors())
        assert packed.dtype == np.uint8
        assert packed.shape == (res.total_shots, 1)
        unpacked = np.unpackbits(packed, axis=1, bitorder="little")[:, :1].astype(bool)
        assert np.array_equal(unpacked, decoder.decode(res.detectors))
        assert decoder.logical_error_rate(
            res.packed_detectors(), res.packed_observables()
        ) == decoder.logical_error_rate(res.detectors, res.observables)
        with pytest.raises(prism_q.PrismError):
            decoder.decode_packed(np.zeros((4, 3), dtype=np.uint8))


def test_expectation_values_reach_python():
    qp = QecProgram(2)
    qp.set_options(shots=64, seed=42)
    qp.push_gate(prism_q.Gate.x(), [0])
    qp.expectation_value([(QecBasis.Z, 0)], 2.0)
    qp.expectation_value([(QecBasis.Z, 0), (QecBasis.Z, 1)])
    assert qp.num_expectation_values == 2
    for result in (qp.run(), qp.run_reference()):
        estimates = result.expectation_values
        assert [e.mean for e in estimates] == [-2.0, -1.0]
        assert all(e.variance == 0.0 for e in estimates)
    assert QecProgram.from_text("EXP_VAL Z0").run().expectation_values[0].mean == 1.0
    assert _repetition_memory(3, 0.02, 16).run().expectation_values is None


def test_wilson_intervals_bracket_the_rates():
    res = _repetition_memory(3, 0.05, 4_000).run()
    low, high = res.survivor_rate_wilson_interval()
    assert low <= res.survivor_rate() <= high
    (low, high), = res.logical_error_rate_wilson_intervals(1.0)
    assert low <= res.logical_error_rates()[0] <= high


def test_renamed_qec_types_drop_their_old_names():
    for old in ("Decoder", "QecResult", "RecordRef"):
        assert not hasattr(prism_q, old)
    assert isinstance(QecProgram(1).run(), prism_q.QecSampleResult)


_FLIPPED_RECORD = "R 0\nX 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]\n"


def test_a_noiselessly_flipped_record_reports_no_detection_event():
    qp = QecProgram.from_text(_FLIPPED_RECORD)
    qp.set_options(shots=1000)
    res = qp.run()
    assert not res.detectors.any()
    assert not res.observables.any()
    assert res.logical_error_rates() == [0.0]
    detectors, observables = qp.compile_sampler().sample(1000, bit_packed=False)
    assert not detectors.any() and not observables.any()


def test_detector_reference_rejects_unknown_conventions():
    with pytest.raises(prism_q.PrismError, match="detector_reference"):
        QecProgram(1).set_options(shots=1, detector_reference="reference")


def test_compiled_sampler_draws_what_run_draws_at_each_seed():
    qp = _repetition_memory(5, 0.02, 777)
    sampler = qp.compile_sampler()
    assert (sampler.num_detectors, sampler.num_observables) == (
        qp.num_detectors,
        qp.num_observables,
    )
    assert sampler.num_measurements == qp.num_measurements
    for seed in (42, 7, 1 << 40):
        qp.set_options(shots=777, seed=seed, chunk_size=4096, keep_measurements=False)
        expected = qp.run()
        detectors, observables = sampler.sample(777, seed=seed, bit_packed=False)
        assert np.array_equal(detectors, expected.detectors)
        assert np.array_equal(observables, expected.observables)
        result = sampler.sample_result(777, seed=seed)
        assert np.array_equal(result.detectors, expected.detectors)
        assert result.logical_errors == expected.logical_errors


def test_compiled_sampler_streams_from_the_program_seed():
    qp = _repetition_memory(3, 0.05, 300)
    first, second = qp.compile_sampler(), qp.compile_sampler()
    a = [first.sample(300, bit_packed=False)[0] for _ in range(3)]
    b = [second.sample(300, bit_packed=False)[0] for _ in range(3)]
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not np.array_equal(a[0], a[1])
    qp.set_options(shots=300, seed=42, chunk_size=4096, keep_measurements=False)
    assert np.array_equal(a[0], qp.run().detectors)


def test_compiled_sampler_output_shapes():
    qp = _repetition_memory(5, 0.05, 1)
    sampler = qp.compile_sampler()
    n_det, n_obs = sampler.num_detectors, sampler.num_observables
    detectors, observables = sampler.sample(70, seed=3)
    assert detectors.dtype == np.uint8 and detectors.shape == (70, (n_det + 7) // 8)
    assert observables.shape == (70, (n_obs + 7) // 8)
    bools = sampler.sample(70, seed=3, bit_packed=False, separate_observables=False)
    assert bools.dtype == np.bool_ and bools.shape == (70, n_det + n_obs)
    joined = sampler.sample(70, seed=3, separate_observables=False)
    assert joined.shape == (70, (n_det + n_obs + 7) // 8)
    unpacked = np.unpackbits(joined, axis=1, bitorder="little")[:, : n_det + n_obs]
    assert np.array_equal(unpacked.astype(bool), bools)
    assert np.array_equal(
        np.unpackbits(detectors, axis=1, bitorder="little")[:, :n_det].astype(bool),
        bools[:, :n_det],
    )
    assert np.array_equal(
        np.packbits(bools[:, n_det:], axis=1, bitorder="little"), observables
    )
    assert sampler.sample(0, seed=3, bit_packed=False)[0].shape == (0, n_det)
    assert "QecCompiledSampler" in repr(sampler)


def test_compiled_sampler_keeps_measurements_on_request():
    qp = _repetition_memory(3, 0.05, 50)
    assert qp.compile_sampler().sample_result(50).measurements.shape == (0, qp.num_measurements)
    kept = qp.compile_sampler(keep_measurements=True).sample_result(50)
    assert kept.measurements.shape == (50, qp.num_measurements)


def test_compiled_sampler_rejects_expectation_values():
    with pytest.raises(prism_q.PrismError):
        QecProgram.from_text("EXP_VAL Z0").compile_sampler()


@pytest.mark.parametrize("n_meas", [1, 7, 8, 9, 63, 64, 65, 127, 129, 300])
@pytest.mark.parametrize("shots", [1, 63, 64, 65, 300])
def test_packed_export_matches_numpy_packbits(n_meas, shots):
    qp = QecProgram(n_meas)
    qp.set_options(shots=shots, seed=n_meas * 1000 + shots)
    for q in range(n_meas):
        qp.reset(QecBasis.Z, q)
        qp.push_gate(prism_q.Gate.h(), [q])
        qp.detector([QecRecordRef.absolute(qp.measure_z(q))])
    res = qp.run()
    bools = res.measurements
    assert bools.shape == (shots, n_meas)
    expected = np.packbits(bools, axis=1, bitorder="little")
    assert np.array_equal(res.packed_measurements(), expected)
    assert np.array_equal(
        np.unpackbits(res.packed_detectors(), axis=1, bitorder="little")[:, :n_meas],
        res.detectors.astype(np.uint8),
    )


def test_qec_to_stim_and_heralded_pauli_channel_1():
    import pickle

    noise = prism_q.QecCircuitNoise.uniform(0.01)
    for prog in (
        QecProgram.repetition_memory(5, 3, noise),
        QecProgram.surface_memory(3, 3, QecBasis.Z, noise),
        QecProgram.color_memory(3, 3, QecBasis.Z, noise),
    ):
        stim = prog.to_stim()
        rt = QecProgram.from_stim(stim)
        assert rt.to_stim() == stim
        assert rt.detector_error_model().to_text() == prog.detector_error_model().to_text()

    heralded = QecProgram.from_stim(
        "R 0\nHERALDED_PAULI_CHANNEL_1(0.05, 0.2, 0.1, 0.15) 0\nM(0.02) 0\nCX rec[-1] 0\n"
    )
    assert "HERALDED_PAULI_CHANNEL_1(0.05, 0.2, 0.1, 0.15) 0" in heralded.to_stim()
    assert "M(0.02) 0" in heralded.to_stim()
    assert "CX rec[-1] 0" in heralded.to_stim()
    restored = pickle.loads(pickle.dumps(heralded))
    assert restored.to_stim() == heralded.to_stim()


def test_qec_run_with_t_strategy():
    import pickle
    from prism_q import QecTStrategy

    prog = QecProgram.from_text("H 0\nT 0\nH 0\nEXP_VAL Z0\n")
    prog.set_options(shots=256, seed=42)
    auto = prog.run(strategy=QecTStrategy.Auto)
    camps = prog.run(strategy=QecTStrategy.Camps)
    spd = prog.run(strategy=QecTStrategy.Spd)
    ref = prog.run(strategy=QecTStrategy.Reference)

    expected = np.cos(np.pi / 4.0)
    assert abs(auto.expectation_values[0].mean - expected) < 1e-12
    assert abs(camps.expectation_values[0].mean - expected) < 1e-12
    assert abs(spd.expectation_values[0].mean - expected) < 1e-12
    assert abs(ref.expectation_values[0].mean - expected) < 1e-12
    for s in (
        QecTStrategy.Auto,
        QecTStrategy.Reference,
        QecTStrategy.Camps,
        QecTStrategy.Spd,
    ):
        assert pickle.loads(pickle.dumps(s)) == s


def test_multilevel_splitting_decoders():
    noise = prism_q.QecCircuitNoise.uniform(0.001)
    prog = QecProgram.surface_memory(3, 3, QecBasis.Z, noise)
    dem = prog.detector_error_model().decompose_graphlike()
    matcher = prism_q.MatchingDecoder(dem)
    uf = prism_q.UnionFindDecoder(dem)

    opts = prism_q.SplittingOptions(
        seed=7,
        top_level_shots=2000,
        num_walkers=4,
        burn_steps=300,
        sample_steps=800,
        thin=10,
    )
    assert opts.seed == 7
    assert opts.top_level_shots == 2000
    assert opts.num_walkers == 4
    assert opts.burn_steps == 300
    assert opts.sample_steps == 800
    assert opts.thin == 10
    assert opts.initial_scale is None

    est = matcher.estimate_logical_error_rate_splitting(dem, opts)
    est_repeat = matcher.estimate_logical_error_rate_splitting(dem, opts)
    assert est == est_repeat
    assert 1e-5 < est.logical_error_rate < 1e-2
    assert np.isfinite(est.log10_error_rate)
    assert est.standard_error >= 0.0
    assert est.relative_error >= 0.0
    assert est.total_decoder_calls > 0
    assert len(est.levels) >= 1
    assert est.levels[-1].scale == 1.0
    assert "SplittingEstimate" in repr(est)

    uf_est = uf.estimate_logical_error_rate_splitting(dem, opts)
    assert uf_est.logical_error_rate > 0.0

    color_dem = QecProgram.color_memory(3, 3, QecBasis.Z, noise).detector_error_model()
    bposd = prism_q.BpOsdDecoder(color_dem)
    bp_est = bposd.estimate_logical_error_rate_splitting(color_dem, opts)
    assert bp_est.logical_error_rate > 0.0

    with pytest.raises(prism_q.PrismError):
        matcher.estimate_logical_error_rate_splitting(
            dem, prism_q.SplittingOptions(num_walkers=0)
        )


def test_tesseract_decoder_and_report():
    noise = prism_q.QecCircuitNoise.uniform(0.005)
    prog = QecProgram.color_memory(3, 3, QecBasis.Z, noise)
    prog.set_options(shots=256, seed=42)
    dem = prog.detector_error_model()
    res = prog.run()

    dec = prism_q.TesseractDecoder(dem)
    assert dec.num_detectors == dem.num_detectors
    assert dec.num_observables == dem.num_observables
    assert dec.det_beam == 10
    assert dec.pqlimit == 50_000
    assert dec.no_revisit_dets is True
    assert dec.num_det_orders == 1
    assert "TesseractDecoder" in repr(dec)

    pred_bool = dec.decode(res.detectors)
    pred_packed = dec.decode_packed(res.packed_detectors())
    unpacked = np.unpackbits(pred_packed, axis=1, bitorder="little")[
        :, : dem.num_observables
    ].astype(bool)
    assert np.array_equal(pred_bool, unpacked)

    report = dec.decode_detailed(res.detectors)
    assert np.array_equal(report.predictions, pred_bool)
    assert np.array_equal(report.packed_predictions(), pred_packed)
    assert report.low_confidence_count == 0
    assert report.fallback_count == 0
    assert report.total_node_expansions >= 0
    assert "TesseractDecodeReport" in repr(report)

    ler = dec.logical_error_rate(res.detectors, res.observables)
    assert ler == dec.logical_error_rate(res.packed_detectors(), res.packed_observables())
    assert ler < 0.08

    fb_dec = prism_q.TesseractDecoder(dem, pqlimit=2, fallback="bposd")
    fb_report = fb_dec.decode_detailed(res.packed_detectors())
    assert fb_report.low_confidence_count == 0

    lsd_dec = prism_q.TesseractDecoder(dem, pqlimit=2, fallback="bplsd")
    lsd_report = lsd_dec.decode_detailed(res.packed_detectors())
    assert lsd_report.low_confidence_count == 0

    opts = prism_q.SplittingOptions(
        seed=42, top_level_shots=500, num_walkers=2, burn_steps=100, sample_steps=200, thin=10
    )
    est = prism_q.TesseractDecoder(dem, det_beam=5, pqlimit=5000, fallback="bposd").estimate_logical_error_rate_splitting(
        dem, opts
    )
    assert est.logical_error_rate > 0.0

    with pytest.raises(prism_q.PrismError, match="fallback"):
        prism_q.TesseractDecoder(dem, fallback="invalid")
    with pytest.raises(prism_q.PrismError, match="num_det_orders"):
        prism_q.TesseractDecoder(dem, num_det_orders=0)
    with pytest.raises(prism_q.PrismError, match="pqlimit"):
        prism_q.TesseractDecoder(dem, pqlimit=0)


def test_heralded_dem_and_decoders():
    prog = QecProgram.from_text(
        """
        R 0 1 2 3 4
        HERALDED_ERASE(0.08) 0 2 4
        X_ERROR(0.002) 0 2 4
        CX 0 1 2 1 2 3 4 3
        M 1 3
        DETECTOR rec[-2]
        DETECTOR rec[-1]
        M 0 2 4
        OBSERVABLE_INCLUDE(0) rec[-3] rec[-2] rec[-1]
        """
    )
    prog.set_options(shots=2000, seed=42, keep_measurements=False)
    res_parity = prog.run()
    assert res_parity.heralds is not None
    assert res_parity.heralds.shape == (2000, 3)
    assert res_parity.packed_heralds() is not None

    prog.set_options(shots=2000, seed=42, keep_measurements=True)
    res_records = prog.run()
    assert res_records.heralds is not None
    assert np.array_equal(res_parity.detectors, res_records.detectors)
    assert np.array_equal(res_parity.observables, res_records.observables)
    assert np.array_equal(res_parity.heralds, res_records.heralds)

    hdem = prog.heralded_detector_error_model()
    assert hdem.num_heralds == 3
    assert hdem.num_detectors == 2
    assert hdem.num_observables == 1
    assert len(hdem.background_probabilities()) == hdem.num_mechanisms
    assert len(hdem.herald_records()) == 3
    assert len(hdem.herald_offsets()) == 4
    assert len(hdem.herald_targets()) >= 3
    assert np.array_equal(hdem.extract_heralds(res_records.measurements), res_records.heralds)
    assert "HeraldedDem" in repr(hdem)

    gdem = hdem.decompose_graphlike()
    static_bp = prism_q.BpOsdDecoder(hdem.static_model())
    dyn_bp = prism_q.BpOsdDecoder.from_heralded_model(hdem)
    dyn_lsd = prism_q.BpOsdDecoder.from_heralded_model(hdem, localized_statistics=True)
    dyn_mwpm = prism_q.MatchingDecoder.from_heralded_model(gdem)
    dyn_uf = prism_q.UnionFindDecoder.from_heralded_model(gdem)

    assert dyn_bp.num_heralds == 3
    assert dyn_mwpm.num_heralds == 3
    assert dyn_uf.num_heralds == 3

    ler_static = static_bp.logical_error_rate(res_parity.detectors, res_parity.observables)
    ler_bp = dyn_bp.logical_error_rate_heralded(
        res_parity.detectors, res_parity.heralds, res_parity.observables
    )
    ler_lsd = dyn_lsd.logical_error_rate_heralded(
        res_parity.packed_detectors(), res_parity.packed_heralds(), res_parity.packed_observables()
    )
    ler_mwpm = dyn_mwpm.logical_error_rate_heralded(
        res_parity.detectors, res_parity.heralds, res_parity.observables
    )
    ler_uf = dyn_uf.logical_error_rate_heralded(
        res_parity.detectors, res_parity.heralds, res_parity.observables
    )
    assert ler_bp < ler_static
    assert ler_lsd < ler_static
    assert ler_mwpm < ler_static
    assert ler_uf < ler_static

    pred_bool = dyn_bp.decode_heralded(res_parity.detectors, res_parity.heralds)
    pred_packed = dyn_bp.decode_packed_heralded(
        res_parity.packed_detectors(), res_parity.packed_heralds()
    )
    unpacked = np.unpackbits(pred_packed, axis=1, count=1, bitorder="little").astype(bool)
    assert np.array_equal(pred_bool, unpacked)

    pred_mwpm_bool = dyn_mwpm.decode_heralded(res_parity.detectors, res_parity.heralds)
    pred_mwpm_packed = dyn_mwpm.decode_packed_heralded(
        res_parity.packed_detectors(), res_parity.packed_heralds()
    )
    unpacked_mwpm = np.unpackbits(pred_mwpm_packed, axis=1, count=1, bitorder="little").astype(bool)
    assert np.array_equal(pred_mwpm_bool, unpacked_mwpm)

    with pytest.raises(prism_q.PrismError):
        dyn_bp.decode_heralded(res_parity.detectors, res_parity.heralds[:, :2])
    with pytest.raises(prism_q.PrismError):
        dyn_mwpm.decode_heralded(res_parity.detectors[:10], res_parity.heralds)
