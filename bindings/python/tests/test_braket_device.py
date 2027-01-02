"""Integration tests for PRISM-Q as an Amazon Braket LocalSimulator backend."""

import math
import subprocess
import sys
from collections import Counter

import numpy as np
import pytest

pytest.importorskip("braket.devices")

import prism_q
from braket.circuits import Circuit, FreeParameter, Gate, observables
from braket.circuits.noise_model import GateCriteria, NoiseModel
from braket.circuits.noises import BitFlip
from braket.devices import LocalSimulator
from braket.ir.openqasm import Program as OpenQASMProgram
from braket.program_sets import ProgramSet
from braket.tasks import GateModelQuantumTaskResult
from prism_q.braket import PrismQSimulator


def test_entry_point_is_registered_and_lazy():
    assert "prism_q" in LocalSimulator.registered_backends()
    assert "braket" not in prism_q.__all__
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, prism_q; assert 'braket' not in sys.modules and 'prism_q.braket' not in sys.modules",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert probe.returncode == 0


def test_device_properties_reflect_prism_q_capabilities():
    props = LocalSimulator("prism_q").properties
    assert props.paradigm.qubitCount > 26
    openqasm_action = props.action["braket.ir.openqasm.program"]
    assert "bit_flip" in openqasm_action.supportedOperations
    assert "braket_noise_bit_flip" in openqasm_action.supportedPragmas
    assert "braket_result_type_adjoint_gradient" in openqasm_action.forbiddenPragmas


def test_exact_results_match_braket_sv():
    circuit = (
        Circuit()
        .h(0)
        .cnot(0, 1)
        .x(2)
        .probability()
        .expectation(observables.Z() @ observables.Z(), target=[0, 1])
        .expectation(observables.Z())
        .variance(observables.X(), target=[0])
        .state_vector()
        .amplitude(["001", "101"])
        .density_matrix()
    )
    pq = LocalSimulator("prism_q").run(circuit, shots=0).result()
    sv = LocalSimulator("braket_sv").run(circuit, shots=0).result()

    # Targeted expectation and variance are scalars; untargeted expectation is a per-qubit list.
    assert isinstance(pq.values[1], float)
    assert isinstance(pq.values[2], list)
    assert len(pq.values[2]) == 3
    assert isinstance(pq.values[3], float)

    for got, expected in zip(pq.values, sv.values, strict=True):
        if isinstance(expected, dict):
            assert set(got) == set(expected)
            for key in expected:
                assert np.allclose(got[key], expected[key])
        else:
            assert np.allclose(got, expected)


def test_shots_on_bell_plus_x():
    circuit = Circuit().h(0).cnot(0, 1).x(2)
    result = LocalSimulator("prism_q").run(circuit, shots=2000).result()
    counts = result.measurement_counts
    assert set(counts) == {"001", "111"}
    assert sum(counts.values()) == 2000


def test_partial_and_reordered_measurements():
    circuit = Circuit().x(0).x(2).measure([2, 0])
    pq = LocalSimulator("prism_q").run(circuit, shots=100).result()
    sv = LocalSimulator("braket_sv").run(circuit, shots=100).result()
    assert dict(pq.measurement_counts) == {"11": 100}
    assert pq.measured_qubits == [2, 0]
    assert pq.measured_qubits == sv.measured_qubits

    asymmetric = Circuit().x(2).measure([2, 0])
    pq_asym = LocalSimulator("prism_q").run(asymmetric, shots=100).result()
    sv_asym = LocalSimulator("braket_sv").run(asymmetric, shots=100).result()
    assert dict(pq_asym.measurement_counts) == dict(sv_asym.measurement_counts) == {"10": 100}
    assert pq_asym.measured_qubits == sv_asym.measured_qubits == [2, 0]


def test_measurement_values_dtype_and_column_order():
    circuit = Circuit().i(0).x(1).h(2).cnot(2, 3).measure([3, 0, 1, 2])
    result = LocalSimulator("prism_q").run(circuit, shots=200, seed=42).result()
    measurements = result.measurements
    assert measurements.dtype == np.dtype(int)
    assert measurements.shape == (200, 4)
    assert result.measured_qubits == [3, 0, 1, 2]
    assert not measurements[:, 1].any()
    assert measurements[:, 2].all()
    assert np.array_equal(measurements[:, 0], measurements[:, 3])
    assert set(result.measurement_counts) == {"0010", "1011"}
    assert result.measurement_counts == Counter(
        "".join(map(str, row)) for row in measurements.tolist()
    )


def test_measurements_survive_json_and_program_sets():
    # Braket's result schema accepts rows as lists only, and JSON cannot hold NumPy values.
    source = "OPENQASM 3.0;\nqubit[3] q;\nbit[2] b;\nx q[2];\nb[0] = measure q[2];\nb[1] = measure q[0];\n"
    raw = PrismQSimulator().run(OpenQASMProgram(source=source), shots=20)
    assert raw.measurements == [[1, 0]] * 20
    assert {type(bit) for row in raw.measurements for bit in row} == {int}
    parsed = GateModelQuantumTaskResult.from_string(raw.json())
    assert parsed.measurements.tolist() == raw.measurements
    assert parsed.measured_qubits == [2, 0]

    programs = ProgramSet([Circuit().x(2).measure([2, 0])], shots_per_executable=20)
    entry = LocalSimulator("prism_q").run(programs).result()[0][0]
    assert entry.measurements.tolist() == raw.measurements
    assert entry.counts == {"10": 20}


def test_free_parameters_match_braket_sv():
    theta = FreeParameter("theta")
    circuit = Circuit().rx(0, theta).probability()
    pq = LocalSimulator("prism_q").run(circuit, shots=0, inputs={"theta": math.pi / 3}).result()
    sv = LocalSimulator("braket_sv").run(circuit, shots=0, inputs={"theta": math.pi / 3}).result()
    assert np.allclose(pq.values[0], sv.values[0])

    # Gates without a single rotation slot still resolve through OpenQASM constant folding.
    xy_circuit = Circuit().x(0).xy(0, 1, theta).probability()
    pq_xy = LocalSimulator("prism_q").run(xy_circuit, shots=0, inputs={"theta": math.pi / 3}).result()
    sv_xy = LocalSimulator("braket_sv").run(xy_circuit, shots=0, inputs={"theta": math.pi / 3}).result()
    assert np.allclose(pq_xy.values[0], sv_xy.values[0])


def test_sampled_expectation_variance_and_sample():
    circuit = (
        Circuit()
        .h(0)
        .cnot(0, 1)
        .expectation(observables.Z() @ observables.Z(), target=[0, 1])
        .variance(observables.Z() @ observables.Z(), target=[0, 1])
        .sample(observables.Z() @ observables.Z(), target=[0, 1])
    )
    result = LocalSimulator("prism_q").run(circuit, shots=1000).result()
    assert np.isclose(result.values[0], 1.0)
    assert np.isclose(result.values[1], 0.0)
    samples = np.asarray(result.values[2])
    assert samples.shape == (1000,)
    assert np.allclose(samples, 1.0)


def test_noise_channels_and_device_noise_model():
    circuit = Circuit().h(0).cnot(0, 1).bit_flip(0, 0.1).probability()
    pq = LocalSimulator("prism_q").run(circuit, shots=0).result()
    dm = LocalSimulator("braket_dm").run(circuit, shots=0).result()
    assert np.allclose(pq.values[0], [0.45, 0.05, 0.05, 0.45])
    assert np.allclose(pq.values[0], dm.values[0])

    noise_model = NoiseModel().add_noise(BitFlip(0.1), GateCriteria(Gate.X))
    noisy_dev = LocalSimulator("prism_q", noise_model=noise_model)
    noisy_res = noisy_dev.run(Circuit().x(0).probability(), shots=0).result()
    assert np.allclose(noisy_res.values[0], [0.1, 0.9])


def test_mid_circuit_measurement_branching():
    program = OpenQASMProgram(
        source=(
            "OPENQASM 3.0;\n"
            "qubit[2] q;\n"
            "bit[2] c;\n"
            "h q[0];\n"
            "c[0] = measure q[0];\n"
            "if (c[0]) { x q[1]; }\n"
            "c[1] = measure q[1];\n"
        )
    )
    pq = LocalSimulator("prism_q").run(program, shots=200).result()
    sv = LocalSimulator("braket_sv").run(program, shots=200).result()
    assert set(pq.measurement_counts) == {"00", "11"}
    assert pq.measured_qubits == sv.measured_qubits == [0, 1]


def _drawn(circuit, **kwargs):
    """Measurements and sampled result values of one 64-shot run."""
    result = LocalSimulator("prism_q").run(circuit, shots=64, **kwargs).result()
    return result.measurements.tolist(), [np.asarray(v).tolist() for v in result.values]


def test_runs_without_a_seed_draw_afresh():
    circuit = Circuit()
    for q in range(8):
        circuit.h(q)
    # 512 fair bits a run, so two equal runs mean a repeated seed.
    first, _ = _drawn(circuit)
    second, _ = _drawn(circuit)
    assert first != second

    circuit.sample(observables.Z())
    first, first_values = _drawn(circuit)
    second, second_values = _drawn(circuit)
    assert first != second
    assert first_values != second_values


def test_a_seed_repeats_a_run():
    circuit = Circuit()
    for q in range(8):
        circuit.h(q)
    circuit.sample(observables.Z())
    for seed in (0, 7):
        assert _drawn(circuit, seed=seed) == _drawn(circuit, seed=seed)
    assert _drawn(circuit, seed=0) != _drawn(circuit, seed=7)


def test_clifford_circuit_beyond_statevector_limit():
    ghz = Circuit().h(0)
    for q in range(39):
        ghz.cnot(q, q + 1)
    result = LocalSimulator("prism_q").run(ghz, shots=100).result()
    assert set(result.measurement_counts) <= {"0" * 40, "1" * 40}
    assert sum(result.measurement_counts.values()) == 100


def test_unmeasured_custom_register_name():
    program = OpenQASMProgram(source="OPENQASM 3.0;\nqubit[2] r;\nx r[0];\ni r[1];\n")
    pq = LocalSimulator("prism_q").run(program, shots=20).result()
    sv = LocalSimulator("braket_sv").run(program, shots=20).result()
    assert dict(pq.measurement_counts) == dict(sv.measurement_counts) == {"10": 20}
    assert pq.measured_qubits == sv.measured_qubits == [0, 1]

    partial_touch = OpenQASMProgram(source="OPENQASM 3.0;\nqubit[2] r;\nx r[0];\n")
    pq_p = LocalSimulator("prism_q").run(partial_touch, shots=20).result()
    sv_p = LocalSimulator("braket_sv").run(partial_touch, shots=20).result()
    assert dict(pq_p.measurement_counts) == dict(sv_p.measurement_counts) == {"1": 20}
    assert pq_p.measured_qubits == sv_p.measured_qubits == [0]


def test_unmeasured_program_with_predeclared_bit_registers():
    vector_bits = OpenQASMProgram(
        source="OPENQASM 3.0;\nqubit[2] q;\nbit[2] c;\nx q[0];\nx q[1];\n"
    )
    pq = LocalSimulator("prism_q").run(vector_bits, shots=20).result()
    sv = LocalSimulator("braket_sv").run(vector_bits, shots=20).result()
    assert dict(pq.measurement_counts) == dict(sv.measurement_counts) == {"11": 20}
    assert pq.measured_qubits == sv.measured_qubits == [0, 1]

    scalar_bit = OpenQASMProgram(
        source="OPENQASM 3.0;\nqubit[2] q;\nbit c;\nx q[0];\ni q[1];\n"
    )
    pq_s = LocalSimulator("prism_q").run(scalar_bit, shots=20).result()
    sv_s = LocalSimulator("braket_sv").run(scalar_bit, shots=20).result()
    assert dict(pq_s.measurement_counts) == dict(sv_s.measurement_counts) == {"10": 20}
    assert pq_s.measured_qubits == sv_s.measured_qubits == [0, 1]

    mixed_bits_partial = OpenQASMProgram(
        source="OPENQASM 3.0;\nqubit[2] r;\nbit a;\nbit[3] b;\nx r[0];\n"
    )
    pq_m = LocalSimulator("prism_q").run(mixed_bits_partial, shots=20).result()
    sv_m = LocalSimulator("braket_sv").run(mixed_bits_partial, shots=20).result()
    assert dict(pq_m.measurement_counts) == dict(sv_m.measurement_counts) == {"1": 20}
    assert pq_m.measured_qubits == sv_m.measured_qubits == [0]


def test_unmeasured_program_avoids_temp_bit_register_collision():
    bit_collision = OpenQASMProgram(
        source="OPENQASM 3.0;\nqubit[2] q;\nbit[2] __b;\nx q[0];\nx q[1];\n"
    )
    pq = LocalSimulator("prism_q").run(bit_collision, shots=20).result()
    sv = LocalSimulator("braket_sv").run(bit_collision, shots=20).result()
    assert dict(pq.measurement_counts) == dict(sv.measurement_counts) == {"11": 20}
    assert pq.measured_qubits == sv.measured_qubits == [0, 1]

    chained_collision = OpenQASMProgram(
        source="OPENQASM 3.0;\nqubit[2] __b;\nbit __b_0;\nx __b[0];\ni __b[1];\n"
    )
    pq_c = LocalSimulator("prism_q").run(chained_collision, shots=20).result()
    sv_c = LocalSimulator("braket_sv").run(chained_collision, shots=20).result()
    assert dict(pq_c.measurement_counts) == dict(sv_c.measurement_counts) == {"10": 20}
    assert pq_c.measured_qubits == sv_c.measured_qubits == [0, 1]


def test_unmeasured_multiple_qubit_registers_with_predeclared_bits():
    multi_reg = OpenQASMProgram(
        source=(
            "OPENQASM 3.0;\n"
            "qubit[2] a;\n"
            "qubit b;\n"
            "qubit[1] d;\n"
            "bit s;\n"
            "bit[2] c;\n"
            "i a[0];\n"
            "x a[1];\n"
            "x b;\n"
            "x d[0];\n"
        )
    )
    pq = LocalSimulator("prism_q").run(multi_reg, shots=20).result()
    sv = LocalSimulator("braket_sv").run(multi_reg, shots=20).result()
    assert dict(pq.measurement_counts) == dict(sv.measurement_counts) == {"0111": 20}
    assert pq.measured_qubits == sv.measured_qubits == [0, 1, 2, 3]

    partial_multi = OpenQASMProgram(
        source=(
            "OPENQASM 3.0;\n"
            "qubit[2] a;\n"
            "qubit b;\n"
            "bit[2] c;\n"
            "i a[1];\n"
            "x b;\n"
        )
    )
    pq_p = LocalSimulator("prism_q").run(partial_multi, shots=20).result()
    sv_p = LocalSimulator("braket_sv").run(partial_multi, shots=20).result()
    assert dict(pq_p.measurement_counts) == dict(sv_p.measurement_counts) == {"01": 20}
    assert pq_p.measured_qubits == [1, 2]
    assert sv_p.measured_qubits == [0, 1]

    symbolic_width = OpenQASMProgram(
        source=(
            "OPENQASM 3.0;\n"
            "const int N = 2;\n"
            "qubit[N] a;\n"
            "qubit b;\n"
            "bit[2] c;\n"
            "x a[1];\n"
            "x b;\n"
        )
    )
    pq_sym = LocalSimulator("prism_q").run(symbolic_width, shots=20).result()
    sv_sym = LocalSimulator("braket_sv").run(symbolic_width, shots=20).result()
    assert dict(pq_sym.measurement_counts) == dict(sv_sym.measurement_counts) == {"11": 20}
    assert pq_sym.measured_qubits == [1, 2]
    assert sv_sym.measured_qubits == [0, 1]

    inline_and_comment = OpenQASMProgram(
        source="OPENQASM 3.0; /* qubit[3] fake; */ qubit[2] q; bit c; x q[0]; x q[1];"
    )
    pq_inline = LocalSimulator("prism_q").run(inline_and_comment, shots=20).result()
    sv_inline = LocalSimulator("braket_sv").run(inline_and_comment, shots=20).result()
    assert dict(pq_inline.measurement_counts) == dict(sv_inline.measurement_counts) == {"11": 20}
    assert pq_inline.measured_qubits == sv_inline.measured_qubits == [0, 1]


def test_unmeasured_noisy_program_with_predeclared_bits():
    noisy = OpenQASMProgram(
        source=(
            "OPENQASM 3.0;\n"
            "qubit[2] q;\n"
            "bit[2] c;\n"
            "x q[0];\n"
            "#pragma braket noise bit_flip(0.5) q[0]\n"
            "x q[1];\n"
        )
    )
    pq = LocalSimulator("prism_q").run(noisy, shots=200, seed=42).result()
    assert set(pq.measurement_counts) == {"01", "11"}
    assert sum(pq.measurement_counts.values()) == 200
    assert pq.measured_qubits == [0, 1]


def test_unsupported_and_invalid_programs_raise():
    dev = LocalSimulator("prism_q")

    with pytest.raises(ValueError):
        dev.run(Circuit().h(0), shots=0)

    with pytest.raises(NameError):
        dev.run(
            OpenQASMProgram(
                source="OPENQASM 3.0;\ninput float theta;\nqubit[1] q;\nrx(theta) q[0];\n#pragma braket result probability all\n"
            ),
            shots=0,
        )

    with pytest.raises(prism_q.PrismError) as excinfo:
        dev.run(
            OpenQASMProgram(
                source=(
                    "OPENQASM 3.0;\n"
                    "input float alpha;\n"
                    "qubit[1] q;\n"
                    "rx(alpha) q[0];\n"
                    "#pragma braket result adjoint_gradient expectation(z(q[0])) alpha\n"
                ),
                inputs={"alpha": 0.5},
            ),
            shots=0,
        )
    assert excinfo.value.kind == "unsupported_construct"

    with pytest.raises(prism_q.PrismError) as loop_exc:
        dev.run(
            OpenQASMProgram(
                source="OPENQASM 3.0;\nqubit[1] q;\nbit c = 1;\nwhile (c) { h q[0]; c = measure q[0]; }\n"
            ),
            shots=10,
        )
    assert loop_exc.value.kind == "unsupported_construct"
