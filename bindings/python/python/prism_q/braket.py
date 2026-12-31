"""Run Amazon Braket programs on PRISM-Q through Braket's LocalSimulator."""

from __future__ import annotations

import functools
import re
import secrets
import sys
import uuid
from typing import Any

import numpy as np
import prism_q
from braket.default_simulator import StateVectorSimulator
from braket.device_schema.simulators import (
    GateModelSimulatorDeviceCapabilities,
    GateModelSimulatorDeviceParameters,
)
from braket.ir.openqasm import Program as OpenQASMProgram
from braket.task_result import (
    AdditionalMetadata,
    GateModelTaskResult,
    ResultTypeValue,
    TaskMetadata,
)

__all__ = ["PrismQSimulator"]

_INPUT_DECL = re.compile(
    r"(?m)^[ \t]*input\s+(?:float|angle)(?:\[\d+\])?\s+(\w+)\s*;"
)
_COMMENTS_AND_STRINGS = re.compile(
    r"//[^\n]*|/\*.*?\*/|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'",
    re.DOTALL,
)
_QUBIT_DECL = re.compile(
    r"\b(?:qubit(?:\s*\[\s*([^\]\n;]+?)\s*\])?\s+(\w+)"
    r"|qreg\s+(\w+)\s*\[\s*([^\]\n;]+?)\s*\])\s*;"
)
_PHYSICAL_QUBIT = re.compile(r"\$\d+")

_SUPPORTED_GATES: tuple[str, ...] = (
    "U",
    "GPhase",
    "ccnot",
    "cnot",
    "cphaseshift",
    "cphaseshift00",
    "cphaseshift01",
    "cphaseshift10",
    "cswap",
    "cv",
    "cy",
    "cz",
    "ecr",
    "gpi",
    "gpi2",
    "h",
    "i",
    "iswap",
    "ms",
    "pswap",
    "phaseshift",
    "prx",
    "rx",
    "ry",
    "rz",
    "s",
    "si",
    "swap",
    "t",
    "ti",
    "unitary",
    "v",
    "vi",
    "x",
    "xx",
    "xy",
    "y",
    "yy",
    "z",
    "zz",
)

_SUPPORTED_NOISE_OPERATIONS: tuple[str, ...] = (
    "amplitude_damping",
    "bit_flip",
    "depolarizing",
    "generalized_amplitude_damping",
    "kraus",
    "pauli_channel",
    "phase_damping",
    "phase_flip",
    "two_qubit_dephasing",
    "two_qubit_depolarizing",
)

_SUPPORTED_PRAGMAS: tuple[str, ...] = (
    "braket_unitary_matrix",
    "braket_result_type_state_vector",
    "braket_result_type_density_matrix",
    "braket_result_type_sample",
    "braket_result_type_expectation",
    "braket_result_type_variance",
    "braket_result_type_probability",
    "braket_result_type_amplitude",
    "braket_noise_amplitude_damping",
    "braket_noise_bit_flip",
    "braket_noise_depolarizing",
    "braket_noise_generalized_amplitude_damping",
    "braket_noise_kraus",
    "braket_noise_pauli_channel",
    "braket_noise_phase_damping",
    "braket_noise_phase_flip",
    "braket_noise_two_qubit_dephasing",
    "braket_noise_two_qubit_depolarizing",
)

_SUPPORTED_OBSERVABLES: tuple[str, ...] = ("x", "y", "z", "h", "i", "hermitian")


def _inline_inputs(source: str, inputs: dict[str, Any] | None) -> str:
    """Substitute supplied float/angle ``input`` declarations as constants."""
    values = inputs or {}

    def swap(match: re.Match[str]) -> str:
        name = match.group(1)
        if name not in values:
            return match.group(0)
        return f"const float {name} = {float(values[name])!r};"

    return _INPUT_DECL.sub(swap, source)


def _fresh_register_name(used: set[str], base: str = "__b") -> str:
    """Return an identifier not present in ``used`` and record it."""
    candidate = base
    suffix = 0
    while candidate in used:
        candidate = f"{base}_{suffix}"
        suffix += 1
    used.add(candidate)
    return candidate


def _append_measure_all(source: str, qubit_count: int) -> str:
    """Append terminal computational-basis measurements for all declared qubits."""
    stripped = _COMMENTS_AND_STRINGS.sub(" ", source)
    decls = [
        (m.group(1), m.group(2)) if m.group(2) is not None else (m.group(4), m.group(3))
        for m in _QUBIT_DECL.finditer(stripped)
    ]
    used = set(re.findall(r"\w+", source))

    if not decls:
        reg = _fresh_register_name(used)
        if _PHYSICAL_QUBIT.search(stripped):
            lines = [f"\nbit[{qubit_count}] {reg};"]
            lines.extend(f"{reg}[{idx}] = measure ${idx};" for idx in range(qubit_count))
            return source + "\n".join(lines) + "\n"
        return source + f"\nbit[{qubit_count}] {reg};\n{reg} = measure q;\n"

    if len(decls) == 1:
        size_expr, name = decls[0]
        reg = _fresh_register_name(used)
        if size_expr is not None:
            return source + f"\nbit[{qubit_count}] {reg};\n{reg} = measure {name};\n"
        return source + f"\nbit[1] {reg};\n{reg}[0] = measure {name};\n"

    if all(
        size_expr is None or (size_expr.isascii() and size_expr.isdigit())
        for size_expr, _ in decls
    ):
        reg = _fresh_register_name(used)
        lines = [f"\nbit[{qubit_count}] {reg};"]
        offset = 0
        for size_expr, name in decls:
            if size_expr is not None:
                width = int(size_expr)
                lines.append(f"{reg}[{offset}:{offset + width - 1}] = measure {name};")
                offset += width
            else:
                lines.append(f"{reg}[{offset}] = measure {name};")
                offset += 1
        return source + "\n".join(lines) + "\n"

    lines = [""]
    for size_expr, name in decls:
        reg = _fresh_register_name(used)
        if size_expr is not None:
            lines.append(f"bit[{size_expr}] {reg};")
            lines.append(f"{reg} = measure {name};")
        else:
            lines.append(f"bit {reg};")
            lines.append(f"{reg} = measure {name};")
    return source + "\n".join(lines) + "\n"


@functools.cache
def _device_properties() -> GateModelSimulatorDeviceCapabilities:
    observables = list(_SUPPORTED_OBSERVABLES)
    max_shots = sys.maxsize
    return GateModelSimulatorDeviceCapabilities.parse_obj(
        {
            "service": {
                "executionWindows": [
                    {
                        "executionDay": "Everyday",
                        "windowStartHour": "00:00",
                        "windowEndHour": "23:59:59",
                    }
                ],
                "shotsRange": [0, max_shots],
            },
            "action": {
                "braket.ir.openqasm.program": {
                    "actionType": "braket.ir.openqasm.program",
                    "version": ["1"],
                    "supportedOperations": sorted(
                        (*_SUPPORTED_GATES, *_SUPPORTED_NOISE_OPERATIONS)
                    ),
                    "supportedModifiers": [
                        {"name": "ctrl"},
                        {"name": "negctrl"},
                        {"name": "pow", "exponent_types": ["int", "float"]},
                        {"name": "inv"},
                    ],
                    "supportedPragmas": list(_SUPPORTED_PRAGMAS),
                    "forbiddenPragmas": ["braket_result_type_adjoint_gradient"],
                    "supportedResultTypes": [
                        {
                            "name": "Sample",
                            "observables": observables,
                            "minShots": 1,
                            "maxShots": max_shots,
                        },
                        {
                            "name": "Expectation",
                            "observables": observables,
                            "minShots": 0,
                            "maxShots": max_shots,
                        },
                        {
                            "name": "Variance",
                            "observables": observables,
                            "minShots": 0,
                            "maxShots": max_shots,
                        },
                        {"name": "Probability", "minShots": 0, "maxShots": max_shots},
                        {"name": "StateVector", "minShots": 0, "maxShots": 0},
                        {"name": "DensityMatrix", "minShots": 0, "maxShots": 0},
                        {"name": "Amplitude", "minShots": 0, "maxShots": 0},
                    ],
                    "supportPhysicalQubits": False,
                    "supportsPartialVerbatimBox": False,
                    "requiresContiguousQubitIndices": False,
                    "requiresAllQubitsMeasurement": False,
                    "supportsUnassignedMeasurements": True,
                    "disabledQubitRewiringSupported": False,
                },
                "braket.ir.openqasm.program_set": {
                    "actionType": "braket.ir.openqasm.program_set",
                    "version": ["1"],
                    "maximumExecutables": 100,
                    "maximumTotalShots": 200_000,
                },
            },
            "paradigm": {"qubitCount": 1000},
            "deviceParameters": GateModelSimulatorDeviceParameters.schema(),
        }
    )


class PrismQSimulator(StateVectorSimulator):
    """Amazon Braket local simulator backed by PRISM-Q."""

    DEVICE_ID = "prism_q"

    @property
    def properties(self) -> GateModelSimulatorDeviceCapabilities:
        """Device capabilities reflecting PRISM-Q's Braket OpenQASM support."""
        return _device_properties()

    def _validate_ir_instructions_compatibility(
        self,
        circuit_ir: Any,
        device_action_type: Any,
    ) -> None:
        # PRISM-Q routes noiseless and noisy circuits automatically, so skip the
        # base class warning meant for Braket's dedicated density matrix simulator.
        return None

    def run_openqasm(
        self,
        openqasm_ir: OpenQASMProgram,
        shots: int = 0,
        **kwargs: Any,
    ) -> GateModelTaskResult:
        created_at = self._timestamp()

        # Braket's parser validates the IR and supplies result-type objects and
        # measured qubit slots in the layout the Braket SDK expects.
        context = self.parse_program(openqasm_ir)
        braket_circuit = context.circuit
        self._validate_input_provided(braket_circuit)
        result_irs = braket_circuit.results
        qubit_count = braket_circuit.num_qubits
        self._validate_shots_and_ir_results(shots, result_irs, qubit_count)
        slots = braket_circuit.reported_measurement_slots()
        measured_qubits = [q for _, _, q in slots]

        source = _inline_inputs(openqasm_ir.source, openqasm_ir.inputs)
        program = prism_q.parse_braket(source)

        # Braket's own simulators draw afresh on every run, where PRISM-Q's default seed
        # would repeat the same shots.
        seed = kwargs.get("seed")
        if seed is None:
            seed = secrets.randbits(64)
        result_types: list[ResultTypeValue] = []
        if result_irs:
            values = program.evaluate(seed=seed, shots=shots)
            for ir, entry in zip(result_irs, values, strict=True):
                value = entry["value"]
                # PRISM-Q always returns a list for expectation/variance/sample;
                # Braket unwraps the single entry when targets are specified.
                if (
                    entry["type"] in ("expectation", "variance", "sample")
                    and getattr(ir, "targets", None)
                ):
                    value = value[0]
                result_types.append(ResultTypeValue.construct(type=ir, value=value))

        measurements = None
        if shots > 0:
            if not measured_qubits:
                measured_qubits = sorted(braket_circuit.qubit_set) or list(range(qubit_count))
                measured = prism_q.parse_braket(
                    _append_measure_all(source, program.circuit.num_qubits)
                )
                circuit, noise = measured.circuit, measured.noise
                # Appended measurements land after any pre-declared classical registers.
                measured_bits = dict(circuit.measurement_map())
                slot_indices = [measured_bits[q] for q in measured_qubits]
            else:
                circuit, noise = program.circuit, program.noise
                slot_indices = [bit_index for _, bit_index, _ in slots]
            sim = prism_q.simulate(circuit).seed(seed)
            if noise is not None:
                sim = sim.noise(noise)
            bits = np.asarray(sim.shots(shots).shots, dtype=np.uint8)
            measurements = bits[:, slot_indices].tolist()

        return GateModelTaskResult.construct(
            taskMetadata=TaskMetadata(
                id=str(uuid.uuid4()),
                shots=shots,
                deviceId=self.DEVICE_ID,
                createdAt=created_at,
                endedAt=self._timestamp(),
            ),
            additionalMetadata=AdditionalMetadata(action=openqasm_ir),
            resultTypes=result_types,
            measurements=measurements,
            measuredQubits=measured_qubits or list(range(qubit_count)),
        )
