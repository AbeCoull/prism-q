"""Deterministic circuit corpus generator covering all 24 families, operations, and edge cases."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .oracles import encode_complex_matrix
from .schema import NoiseSpec, OpSpec, ValidationCase

ALL_FAMILIES: tuple[str, ...] = (
    "bell",
    "ghz",
    "w_state",
    "qft_inverse",
    "grover",
    "bernstein_vazirani",
    "deutsch_jozsa",
    "qpe",
    "quantum_volume",
    "random_clifford",
    "random_clifford_t",
    "random_universal",
    "brickwork",
    "hea",
    "qaoa",
    "vqe",
    "hamiltonian_evolution",
    "product_state",
    "weakly_entangled",
    "highly_entangled",
    "disconnected",
    "sparse_support",
    "surface_code",
    "repetition_code",
)

EDGE_ANGLES: tuple[float, ...] = (
    0.0,
    1e-12,
    -1e-9,
    1e-6,
    math.pi / 4.0,
    math.pi / 2.0,
    math.pi - 1e-7,
    math.pi,
    math.pi + 1e-7,
    2.0 * math.pi,
    100.0 * math.pi + 0.12345,
    -73.0 * math.pi - 1e-5,
)


def _haar_unitary(rng: np.random.Generator, dim: int) -> np.ndarray:
    """Deterministic Haar-random unitary via QR decomposition (Mezzadri 2007)."""
    z = (rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))) / math.sqrt(2.0)
    q, r = np.linalg.qr(z)
    diag = np.diag(r)
    ph = diag / np.where(np.abs(diag) > 0, np.abs(diag), 1.0)
    return q * ph[np.newaxis, :]


def _qft_ops(qubits: list[int], inverse: bool = False) -> list[OpSpec]:
    ops: list[OpSpec] = []
    n = len(qubits)
    if not inverse:
        for i in range(n):
            q_i = qubits[n - 1 - i]
            ops.append(OpSpec("h", [q_i]))
            for j in range(i + 1, n):
                q_j = qubits[n - 1 - j]
                angle = math.pi / (1 << (j - i))
                ops.append(OpSpec("cp", [q_j, q_i], [angle]))
        for i in range(n // 2):
            ops.append(OpSpec("swap", [qubits[i], qubits[n - 1 - i]]))
    else:
        for i in range(n // 2):
            ops.append(OpSpec("swap", [qubits[i], qubits[n - 1 - i]]))
        for i in reversed(range(n)):
            q_i = qubits[n - 1 - i]
            for j in reversed(range(i + 1, n)):
                q_j = qubits[n - 1 - j]
                angle = -math.pi / (1 << (j - i))
                ops.append(OpSpec("cp", [q_j, q_i], [angle]))
            ops.append(OpSpec("h", [q_i]))
    return ops


def _family_ops(
    family: str,
    rng: np.random.Generator,
    n: int,
    depth: int,
) -> tuple[list[OpSpec], int, dict[str, float], list[dict[str, Any]], dict[str, Any] | None]:
    """Generate `(ops, num_clbits, param_bindings, observables, analytical_expected)` for a family."""
    ops: list[OpSpec] = []
    clbits = 0
    bindings: dict[str, float] = {}
    observables: list[dict[str, Any]] = []
    analytical: dict[str, Any] | None = None

    if family == "bell":
        n = max(2, n)
        ops = [OpSpec("h", [0]), OpSpec("cx", [0, 1])]
        if n > 2:
            # Idle qubits remain |0>
            probs = [0.0] * (1 << n)
            probs[0] = 0.5
            probs[3] = 0.5
            analytical = {"probabilities": probs}
        else:
            analytical = {"probabilities": [0.5, 0.0, 0.0, 0.5]}

    elif family == "ghz":
        ops.append(OpSpec("h", [0]))
        for q in range(n - 1):
            ops.append(OpSpec("cx", [q, q + 1]))
        probs = [0.0] * (1 << n)
        probs[0] = 0.5
        probs[(1 << n) - 1] = 0.5
        analytical = {"probabilities": probs}

    elif family == "w_state":
        # Exact W state preparation: (|10..0> + |01..0> + ... + |00..1>) / sqrt(n)
        ops.append(OpSpec("x", [0]))
        for k in range(n - 1):
            theta = 2.0 * math.acos(math.sqrt(1.0 / (n - k)))
            ops.append(OpSpec("cry", [k, k + 1], [theta]))
            ops.append(OpSpec("cx", [k + 1, k]))
        probs = [0.0] * (1 << n)
        for q in range(n):
            probs[1 << q] = 1.0 / n
        analytical = {"probabilities": probs}

    elif family == "qft_inverse":
        # Prepare a basis state, apply QFT then inverse QFT -> restores exact basis state
        target_state = int(rng.integers(0, 1 << n))
        for q in range(n):
            if (target_state >> q) & 1:
                ops.append(OpSpec("x", [q]))
        qs = list(range(n))
        ops.extend(_qft_ops(qs, inverse=False))
        ops.extend(_qft_ops(qs, inverse=True))
        probs = [0.0] * (1 << n)
        probs[target_state] = 1.0
        analytical = {"probabilities": probs}

    elif family == "grover":
        # 2-qubit or 3-qubit exact Grover search on a marked state
        n_eff = min(n, 3)
        marked = int(rng.integers(0, 1 << n_eff))
        for q in range(n_eff):
            ops.append(OpSpec("h", [q]))
        iters = 1 if n_eff == 2 else 2
        for _ in range(iters):
            # Phase oracle for |marked>
            for q in range(n_eff):
                if ((marked >> q) & 1) == 0:
                    ops.append(OpSpec("x", [q]))
            if n_eff == 2:
                ops.append(OpSpec("cz", [0, 1]))
            else:
                ops.append(OpSpec("h", [2]))
                ops.append(OpSpec("ccx", [0, 1, 2]))
                ops.append(OpSpec("h", [2]))
            for q in range(n_eff):
                if ((marked >> q) & 1) == 0:
                    ops.append(OpSpec("x", [q]))
            # Diffusion
            for q in range(n_eff):
                ops.append(OpSpec("h", [q]))
                ops.append(OpSpec("x", [q]))
            if n_eff == 2:
                ops.append(OpSpec("cz", [0, 1]))
            else:
                ops.append(OpSpec("h", [2]))
                ops.append(OpSpec("ccx", [0, 1, 2]))
                ops.append(OpSpec("h", [2]))
            for q in range(n_eff):
                ops.append(OpSpec("x", [q]))
                ops.append(OpSpec("h", [q]))
        if n_eff == 2 and n == 2:
            probs = [0.0] * 4
            probs[marked] = 1.0
            analytical = {"probabilities": probs}

    elif family == "bernstein_vazirani":
        # Secret bitstring s on qubits 0..n-2 with ancilla n-1
        s_bits = int(rng.integers(1, 1 << (n - 1)))
        anc = n - 1
        ops.append(OpSpec("x", [anc]))
        for q in range(n):
            ops.append(OpSpec("h", [q]))
        for q in range(n - 1):
            if (s_bits >> q) & 1:
                ops.append(OpSpec("cx", [q, anc]))
        for q in range(n - 1):
            ops.append(OpSpec("h", [q]))
        # Output has |s> on 0..n-2 and |-> on ancilla (50% 0, 50% 1)
        probs = [0.0] * (1 << n)
        probs[s_bits] = 0.5
        probs[s_bits | (1 << anc)] = 0.5
        analytical = {"probabilities": probs}

    elif family == "deutsch_jozsa":
        balanced = bool(rng.integers(0, 2))
        anc = n - 1
        ops.append(OpSpec("x", [anc]))
        for q in range(n):
            ops.append(OpSpec("h", [q]))
        if balanced:
            for q in range(n - 1):
                ops.append(OpSpec("cx", [q, anc]))
        for q in range(n - 1):
            ops.append(OpSpec("h", [q]))

    elif family == "qpe":
        # QPE estimating phase phi = k / 2^(n-1) on target qubit n-1
        m = n - 1
        tgt = n - 1
        k_val = int(rng.integers(0, 1 << m))
        phi = 2.0 * math.pi * k_val / (1 << m)
        ops.append(OpSpec("x", [tgt]))
        for q in range(m):
            ops.append(OpSpec("h", [q]))
        for q in range(m):
            angle = phi * (1 << q)
            ops.append(OpSpec("cp", [q, tgt], [angle]))
        ops.extend(_qft_ops(list(range(m)), inverse=True))
        probs = [0.0] * (1 << n)
        probs[k_val | (1 << tgt)] = 1.0
        analytical = {"probabilities": probs}

    elif family == "quantum_volume":
        for _ in range(max(2, depth)):
            perm = list(rng.permutation(n))
            for i in range(0, n - 1, 2):
                u4 = _haar_unitary(rng, 4)
                ops.append(OpSpec("unitary", [int(perm[i]), int(perm[i + 1])], matrix=encode_complex_matrix(u4)))

    elif family == "random_clifford":
        g1 = ("h", "s", "sdg", "sx", "sxdg", "x", "y", "z")
        g2 = ("cx", "cz", "swap")
        for _ in range(depth):
            for q in range(n):
                ops.append(OpSpec(str(rng.choice(g1)), [q]))
            if n >= 2:
                pair = rng.choice(n, size=2, replace=False)
                ops.append(OpSpec(str(rng.choice(g2)), [int(pair[0]), int(pair[1])]))

    elif family == "random_clifford_t":
        g1 = ("h", "s", "sdg", "x", "z")
        for layer in range(depth):
            for q in range(n):
                if rng.random() < 0.25:
                    ops.append(OpSpec("t" if rng.random() < 0.5 else "tdg", [q]))
                else:
                    ops.append(OpSpec(str(rng.choice(g1)), [q]))
            if n >= 2:
                a, b = int(rng.integers(0, n)), int(rng.integers(0, n - 1))
                if b >= a:
                    b += 1
                ops.append(OpSpec("cx" if layer % 2 == 0 else "cz", [a, b]))

    elif family == "random_universal":
        rot1 = ("rx", "ry", "rz", "p")
        g2 = ("cx", "cz", "cy", "swap", "rzz", "rxx", "ryy", "cp", "crx", "cry", "crz")
        for _ in range(depth):
            for q in range(n):
                if rng.random() < 0.15:
                    angle = float(rng.choice(EDGE_ANGLES))
                else:
                    angle = float(rng.uniform(-2.0 * math.pi, 2.0 * math.pi))
                ops.append(OpSpec(str(rng.choice(rot1)), [q], [angle]))
            if n >= 2:
                pair = rng.choice(n, size=2, replace=False)
                kind = str(rng.choice(g2))
                if kind in ("rzz", "rxx", "ryy", "cp", "crx", "cry", "crz"):
                    ops.append(OpSpec(kind, [int(pair[0]), int(pair[1])], [float(rng.uniform(-math.pi, math.pi))]))
                else:
                    ops.append(OpSpec(kind, [int(pair[0]), int(pair[1])]))

    elif family == "brickwork":
        for layer in range(depth):
            for q in range(n):
                ops.append(OpSpec("ry", [q], [float(rng.uniform(-math.pi, math.pi))]))
                ops.append(OpSpec("rz", [q], [float(rng.uniform(-math.pi, math.pi))]))
            start = layer % 2
            for q in range(start, n - 1, 2):
                ops.append(OpSpec("cx" if layer % 2 == 0 else "cz", [q, q + 1]))

    elif family in ("hea", "vqe"):
        p_idx = 0
        for _ in range(max(2, depth // 2)):
            for q in range(n):
                name = f"p{p_idx}"
                val = float(rng.uniform(-math.pi, math.pi))
                bindings[name] = val
                ops.append(OpSpec("ry", [q], [val], [name]))
                p_idx += 1
            for q in range(n - 1):
                ops.append(OpSpec("cx", [q, q + 1]))
            # Shared parameter reuse across a final rz layer
            shared_name = "p0"
            for q in range(n):
                ops.append(OpSpec("rz", [q], [bindings[shared_name]], [shared_name]))
        observables = [
            {"coeff": 0.8, "paulis": [(0, "Z"), (n - 1, "Z")]},
            {"coeff": -0.5, "paulis": [(min(1, n - 1), "X")]},
            {"coeff": 0.3, "paulis": [(0, "Y"), (min(1, n - 1), "Y")]},
        ]

    elif family == "qaoa":
        layers = max(2, depth // 2)
        for l_idx in range(layers):
            gamma_name = f"gamma_{l_idx}"
            beta_name = f"beta_{l_idx}"
            g_val = float(rng.uniform(0.1, 1.5))
            b_val = float(rng.uniform(0.1, 1.5))
            bindings[gamma_name] = g_val
            bindings[beta_name] = b_val
        for q in range(n):
            ops.append(OpSpec("h", [q]))
        for l_idx in range(layers):
            g_name = f"gamma_{l_idx}"
            b_name = f"beta_{l_idx}"
            for q in range(n - 1):
                ops.append(OpSpec("rzz", [q, q + 1], [bindings[g_name]], [g_name]))
            for q in range(n):
                ops.append(OpSpec("rx", [q], [bindings[b_name]], [b_name]))
        observables = [{"coeff": 1.0, "paulis": [(q, "Z"), (q + 1, "Z")]} for q in range(n - 1)]

    elif family == "hamiltonian_evolution":
        # Multi-qubit Pauli rotations mimicking Trotterized Ising + Heisenberg terms
        for _ in range(max(2, depth // 2)):
            for q in range(n - 1):
                ops.append(OpSpec("pauli_rot", [q, q + 1], [float(rng.uniform(-0.8, 0.8))], pauli_axes=["X", "X"]))
                ops.append(OpSpec("pauli_rot", [q, q + 1], [float(rng.uniform(-0.8, 0.8))], pauli_axes=["Y", "Y"]))
                ops.append(OpSpec("rzz", [q, q + 1], [float(rng.uniform(-0.8, 0.8))]))
            if n >= 3:
                ops.append(OpSpec("pauli_rot", [0, 1, 2], [0.37], pauli_axes=["X", "Y", "Z"]))

    elif family == "product_state":
        for _ in range(depth):
            for q in range(n):
                kind = str(rng.choice(["rx", "ry", "rz", "p", "h", "t", "sx"]))
                if kind in ("rx", "ry", "rz", "p"):
                    ops.append(OpSpec(kind, [q], [float(rng.uniform(-math.pi, math.pi))]))
                else:
                    ops.append(OpSpec(kind, [q]))

    elif family == "weakly_entangled":
        # Near-product state with tiny entangling angles (tests Schmidt spectrum / MPS edge cases)
        for q in range(n):
            ops.append(OpSpec("ry", [q], [float(rng.uniform(0.2, 1.2))]))
        for q in range(n - 1):
            ops.append(OpSpec("rzz", [q, q + 1], [float(rng.choice([1e-5, 1e-3, 0.02]))]))

    elif family == "highly_entangled":
        # Deep all-to-all entangling circuit
        for _ in range(max(4, depth)):
            for q in range(n):
                ops.append(OpSpec("u", [q], [
                    float(rng.uniform(0, math.pi)),
                    float(rng.uniform(-math.pi, math.pi)),
                    float(rng.uniform(-math.pi, math.pi)),
                ]))
            for q in range(n):
                ops.append(OpSpec("cx", [q, (q + 1) % n]))

    elif family == "disconnected":
        # Two disjoint qubit components (exercises Factored & FactoredStabilizer)
        mid = max(1, n // 2)
        for _ in range(depth):
            for q in range(n):
                ops.append(OpSpec("ry", [q], [float(rng.uniform(-math.pi, math.pi))]))
            for q in range(mid - 1):
                ops.append(OpSpec("cx", [q, q + 1]))
            for q in range(mid, n - 1):
                ops.append(OpSpec("cz", [q, q + 1]))

    elif family == "sparse_support":
        # Mostly computational basis permutations + a single superposition split
        ops.append(OpSpec("h", [0]))
        for q in range(1, n):
            if rng.random() < 0.5:
                ops.append(OpSpec("x", [q]))
        if n >= 3:
            ops.append(OpSpec("ccx", [0, 1, 2]))
        if n >= 2:
            ops.append(OpSpec("cx", [0, n - 1]))
            ops.append(OpSpec("t", [0]))

    elif family == "surface_code":
        # Small distance-2 rotated surface-code stabilizer syndrome extraction (4 data + 2 ancilla)
        n_sc = max(4, n)
        ops.append(OpSpec("h", [0]))
        ops.append(OpSpec("h", [2]))
        ops.append(OpSpec("cx", [0, 1]))
        ops.append(OpSpec("cx", [2, 3]))
        if n_sc >= 5:
            # ZZZZ plaquette check into ancilla 4
            for d in range(4):
                ops.append(OpSpec("cx", [d, 4]))
        if n_sc >= 6:
            # XX check into ancilla 5
            ops.append(OpSpec("h", [5]))
            ops.append(OpSpec("cx", [5, 0]))
            ops.append(OpSpec("cx", [5, 1]))
            ops.append(OpSpec("h", [5]))

    elif family == "repetition_code":
        # Logical |+> or |0> encoded across 3 data qubits with 2 syndrome ancillas
        d_q = min(3, n)
        ops.append(OpSpec("h", [0]))
        for q in range(1, d_q):
            ops.append(OpSpec("cx", [0, q]))
        if n >= 5:
            ops.append(OpSpec("cx", [0, 3]))
            ops.append(OpSpec("cx", [1, 3]))
            ops.append(OpSpec("cx", [1, 4]))
            ops.append(OpSpec("cx", [2, 4]))
    else:
        raise ValueError(f"Unknown circuit family: {family!r}")

    return ops, clbits, bindings, observables, analytical


def _special_operation_cases(seed: int) -> list[ValidationCase]:
    """Targeted cases explicitly exercising every operation family & numerical edge case."""
    rng = np.random.default_rng(seed ^ 0x5A5A_1234)
    cases: list[ValidationCase] = []

    # 1. Arbitrary 3-qubit unitary + non-contiguous reversed targets
    u8 = _haar_unitary(rng, 8)
    cases.append(
        ValidationCase(
            case_id="ops_arbitrary_3q_unitary_reversed",
            family="special_operations",
            gen_seed=seed,
            exec_seed=seed,
            num_qubits=5,
            num_clbits=0,
            ops=[
                OpSpec("h", [0]),
                OpSpec("ry", [2], [0.7]),
                OpSpec("unitary", [4, 1, 2], matrix=encode_complex_matrix(u8)),
                OpSpec("cx", [3, 0]),
            ],
            backend="statevector",
            terminal="state_vector",
            tolerance_policy="exact_dense",
            tags=["arbitrary_unitary", "reversed_targets", "non_contiguous"],
        )
    )

    # 2. Multi-controlled unitary with negative controls (control_values=[False, True])
    u2 = _haar_unitary(rng, 2)
    cases.append(
        ValidationCase(
            case_id="ops_mcu_negative_controls",
            family="special_operations",
            gen_seed=seed,
            exec_seed=seed,
            num_qubits=4,
            num_clbits=0,
            ops=[
                OpSpec("h", [0]),
                OpSpec("h", [1]),
                OpSpec("h", [2]),
                OpSpec(
                    "controlled_unitary",
                    targets=[3],
                    controls=[2, 0],
                    control_values=[False, True],
                    matrix=encode_complex_matrix(u2),
                ),
            ],
            backend="statevector",
            terminal="state_vector",
            tolerance_policy="exact_dense",
            tags=["mcu", "negative_controls", "non_contiguous"],
        )
    )

    # 3. Diagonal + permutation + deep self-inverse cancellation edge case
    deep_ops: list[OpSpec] = [OpSpec("h", [0]), OpSpec("ry", [1], [1e-10]), OpSpec("rz", [2], [math.pi - 1e-9])]
    for _ in range(12):
        deep_ops.append(OpSpec("cx", [0, 2]))
        deep_ops.append(OpSpec("swap", [1, 2]))
        deep_ops.append(OpSpec("swap", [1, 2]))
        deep_ops.append(OpSpec("cx", [0, 2]))
    deep_ops.extend([OpSpec("p", [0], [100.0 * math.pi + 1e-6]), OpSpec("rzz", [2, 0], [-1e-8])])
    cases.append(
        ValidationCase(
            case_id="edge_deep_inverse_and_extreme_angles",
            family="numerical_edge_cases",
            gen_seed=seed,
            exec_seed=seed,
            num_qubits=3,
            num_clbits=0,
            ops=deep_ops,
            backend="auto",
            terminal="state_vector",
            tolerance_policy="exact_dense",
            tags=["extreme_angles", "deep_inverse"],
        )
    )

    # 4. Near-canceling amplitudes (Mach-Zehnder interference near destructive cancellation)
    cases.append(
        ValidationCase(
            case_id="edge_near_canceling_amplitudes",
            family="numerical_edge_cases",
            gen_seed=seed,
            exec_seed=seed,
            num_qubits=2,
            num_clbits=0,
            ops=[
                OpSpec("h", [0]),
                OpSpec("rz", [0], [math.pi + 1e-7]),
                OpSpec("h", [0]),
                OpSpec("cx", [0, 1]),
            ],
            backend="statevector",
            terminal="run",
            tolerance_policy="exact_dense",
            tags=["near_zero_prob", "near_canceling"],
        )
    )

    # 5. Nearly degenerate Schmidt spectrum on MPS (exact regime vs truncated certified regime)
    schmidt_ops = [
        OpSpec("h", [0]),
        OpSpec("cx", [0, 1]),
        OpSpec("ry", [1], [1e-6]),
        OpSpec("cx", [1, 2]),
        OpSpec("rx", [2], [0.4]),
        OpSpec("cx", [2, 3]),
    ]
    cases.append(
        ValidationCase(
            case_id="edge_degenerate_schmidt_mps_exact",
            family="numerical_edge_cases",
            gen_seed=seed,
            exec_seed=seed,
            num_qubits=4,
            num_clbits=0,
            ops=schmidt_ops,
            backend="mps",
            backend_params={"max_bond_dim": 16},
            terminal="run",
            tolerance_policy="exact_mps",
            tags=["schmidt_spectrum", "mps"],
        )
    )
    cases.append(
        ValidationCase(
            case_id="edge_truncated_mps_certified_bound",
            family="numerical_edge_cases",
            gen_seed=seed,
            exec_seed=seed,
            num_qubits=5,
            num_clbits=0,
            ops=[
                OpSpec("h", [0]),
                OpSpec("h", [1]),
                OpSpec("h", [2]),
                OpSpec("cx", [0, 3]),
                OpSpec("cx", [1, 4]),
                OpSpec("ry", [2], [0.9]),
                OpSpec("cx", [2, 3]),
                OpSpec("cx", [0, 4]),
                OpSpec("rx", [3], [0.7]),
                OpSpec("cx", [1, 2]),
            ],
            backend="mps",
            backend_params={"max_bond_dim": 2},
            terminal="run",
            tolerance_policy="certified_approximate",
            expected_semantics="certified_approximate",
            tags=["approximate", "certified_bound", "mps"],
        )
    )

    # 6. Dynamic mid-circuit measurement + reset + scrambled cbit mapping + classical condition
    cases.append(
        ValidationCase(
            case_id="ops_dynamic_midcircuit_cond_reset",
            family="special_operations",
            gen_seed=seed,
            exec_seed=seed,
            num_qubits=3,
            num_clbits=3,
            ops=[
                OpSpec("h", [0]),
                OpSpec("cx", [0, 1]),
                OpSpec("measure", [0], clbit=2),  # scrambled qubit -> cbit mapping
                OpSpec("reset", [0]),
                OpSpec("conditional", [1], condition={"kind": "bit", "bit": 2, "value": True, "gate": "x"}),
                OpSpec("ry", [2], [0.8]),
                OpSpec("measure", [1], clbit=0),
                OpSpec("measure", [2], clbit=1),
            ],
            backend="auto",
            terminal="shots",
            shots=8000,
            reference="textbook_dynamic_branches",
            tolerance_policy="exact_dense",
            expected_semantics="statistical",
            tags=["mid_circuit", "reset", "classical_condition", "cbit_mapping"],
        )
    )

    # 7. Save instructions + custom initial state
    init_sv = _haar_unitary(rng, 4)[:, 0]
    cases.append(
        ValidationCase(
            case_id="ops_initial_state_and_save",
            family="special_operations",
            gen_seed=seed,
            exec_seed=seed,
            num_qubits=2,
            num_clbits=0,
            ops=[
                OpSpec("h", [0]),
                OpSpec("save", save_spec="probabilities", save_label="mid_probs"),
                OpSpec("cx", [0, 1]),
                OpSpec("rz", [1], [0.5]),
            ],
            initial_state=[[float(z.real), float(z.imag)] for z in init_sv],
            backend="statevector",
            terminal="run",
            tolerance_policy="exact_dense",
            tags=["initial_state", "save"],
        )
    )

    # 8. Custom Kraus noise channel + mixed 1q/2q noise on DensityMatrix
    gamma = 0.2
    k0 = np.array([[1.0, 0.0], [0.0, math.sqrt(1.0 - gamma)]], dtype=np.complex128)
    k1 = np.array([[0.0, math.sqrt(gamma)], [0.0, 0.0]], dtype=np.complex128)
    cases.append(
        ValidationCase(
            case_id="ops_custom_kraus_and_2q_depolarizing",
            family="special_operations",
            gen_seed=seed,
            exec_seed=seed,
            num_qubits=3,
            num_clbits=0,
            ops=[
                OpSpec("h", [0]),
                OpSpec("cx", [0, 1]),
                OpSpec("ry", [2], [0.65]),
                OpSpec("cx", [1, 2]),
            ],
            noise=NoiseSpec(
                "mixed",
                {
                    "1q": {"kind": "custom_1q", "params": {"kraus": [encode_complex_matrix(k0), encode_complex_matrix(k1)]}},
                    "2q": {"kind": "depolarizing_2q", "params": {"p": 0.06}},
                },
            ),
            backend="density_matrix",
            terminal="run",
            reference="textbook_density_matrix",
            tolerance_policy="exact_dense",
            tags=["noise", "kraus", "density_matrix"],
        )
    )

    # 9. Noisy trajectory sampling validated statistically against exact textbook density matrix
    cases.append(
        ValidationCase(
            case_id="ops_noisy_trajectories_vs_dm",
            family="special_operations",
            gen_seed=seed,
            exec_seed=seed,
            num_qubits=2,
            num_clbits=2,
            ops=[
                OpSpec("h", [0]),
                OpSpec("cx", [0, 1]),
                OpSpec("measure", [0], clbit=0),
                OpSpec("measure", [1], clbit=1),
            ],
            noise=NoiseSpec("depolarizing_1q", {"p": 0.1}),
            backend="auto",
            terminal="shots",
            shots=8000,
            reference="textbook_density_matrix",
            tolerance_policy="exact_dense",
            expected_semantics="statistical",
            tags=["noise_trajectories", "statistical"],
        )
    )

    # 10. RDM, Entanglement Entropy, Observable Expectation, Observable Variance, and Counts
    rdm_ops = [OpSpec("h", [0]), OpSpec("cx", [0, 1]), OpSpec("ry", [2], [0.9]), OpSpec("cx", [1, 2])]
    cases.append(
        ValidationCase(
            case_id="ops_rdm_partial_trace",
            family="special_operations",
            gen_seed=seed,
            exec_seed=seed,
            num_qubits=3,
            num_clbits=0,
            ops=rdm_ops,
            subsystem=[0, 2],
            backend="statevector",
            terminal="rdm",
            reference="textbook_density_matrix",
            tolerance_policy="exact_dense",
            tags=["rdm", "partial_trace"],
        )
    )
    cases.append(
        ValidationCase(
            case_id="ops_entanglement_entropy",
            family="special_operations",
            gen_seed=seed,
            exec_seed=seed,
            num_qubits=3,
            num_clbits=0,
            ops=rdm_ops,
            subsystem=[0],
            backend="statevector",
            terminal="entropy",
            reference="textbook_density_matrix",
            tolerance_policy="exact_dense",
            tags=["entropy"],
        )
    )
    obs_ham = [
        {"coeff": 0.6, "paulis": [(0, "Z"), (2, "Z")]},
        {"coeff": -0.5, "paulis": [(1, "X")]},
    ]
    cases.append(
        ValidationCase(
            case_id="ops_observable_expectation",
            family="special_operations",
            gen_seed=seed,
            exec_seed=seed,
            num_qubits=3,
            num_clbits=0,
            ops=rdm_ops,
            observables=obs_ham,
            backend="statevector",
            terminal="observable",
            tolerance_policy="exact_dense",
            tags=["observable"],
        )
    )
    cases.append(
        ValidationCase(
            case_id="ops_observable_variance",
            family="special_operations",
            gen_seed=seed,
            exec_seed=seed,
            num_qubits=3,
            num_clbits=0,
            ops=rdm_ops,
            observables=obs_ham,
            backend="statevector",
            terminal="variance",
            tolerance_policy="exact_dense",
            tags=["observable", "variance"],
        )
    )
    cases.append(
        ValidationCase(
            case_id="ops_sample_counts_statistical",
            family="special_operations",
            gen_seed=seed,
            exec_seed=seed,
            num_qubits=3,
            num_clbits=3,
            ops=rdm_ops + [OpSpec("measure", [q], clbit=q) for q in range(3)],
            backend="auto",
            terminal="counts",
            shots=8000,
            reference="textbook_dynamic_branches",
            tolerance_policy="exact_dense",
            expected_semantics="statistical",
            tags=["counts", "statistical"],
        )
    )

    # 11. QEC repetition code exact enumeration check
    cases.append(
        ValidationCase(
            case_id="qec_repetition_d3_exact_ler",
            family="repetition_code",
            gen_seed=seed,
            exec_seed=seed,
            num_qubits=5,
            num_clbits=5,
            ops=[],
            backend="stabilizer",
            backend_params={"distance": 3, "p_flip": 0.08},
            terminal="qec",
            shots=6000,
            reference="exact_qec_enumeration",
            expected_semantics="statistical",
            tags=["qec", "repetition_code", "statistical"],
        )
    )

    return cases


def generate_invalid_cases(seed: int) -> list[ValidationCase]:
    """Separate suite verifying invalid inputs are rejected gracefully."""
    kinds = (
        "bad_qasm",
        "out_of_range_qubit",
        "duplicate_2q_target",
        "non_unitary_matrix",
        "unnormalized_initial_state",
        "non_clifford_on_stabilizer",
        "entangling_on_product_state",
        "invalid_noise_prob",
        "zero_bond_dim",
        "require_exact_rejects_approx",
    )
    return [
        ValidationCase(
            case_id=f"invalid_{kind}",
            family="invalid_inputs",
            gen_seed=seed,
            exec_seed=seed,
            num_qubits=2,
            num_clbits=0,
            ops=[],
            backend="auto",
            terminal="run",
            reference="graceful_rejection",
            expect_error=kind,
            tags=["invalid_input"],
        )
        for kind in kinds
    ]


def generate_corpus(
    *,
    seed: int = 42,
    num_random_cases: int = 48,
    backends: list[str] | None = None,
    families: list[str] | None = None,
    include_special: bool = True,
    include_invalid: bool = True,
    shots: int = 4000,
) -> list[ValidationCase]:
    """Generate a deterministic corpus covering all 24 families, backends, terminals, and edge cases."""
    chosen_families = tuple(families) if families else ALL_FAMILIES
    cases: list[ValidationCase] = []

    if include_special:
        cases.extend(_special_operation_cases(seed))
    if include_invalid:
        cases.extend(generate_invalid_cases(seed))

    # 1. Guaranteed baseline pass across all 24 families x compatible backends
    for f_idx, fam in enumerate(chosen_families):
        case_seed = int(seed + 1000 + f_idx * 17)
        frng = np.random.default_rng(case_seed)
        n = 5 if fam in ("surface_code", "repetition_code") else int(frng.integers(3, 6))
        if fam == "bell":
            n = 2
        depth = 4
        ops, clbits, bindings, observables, analytical = _family_ops(fam, frng, n, depth)

        compatible = _compatible_backends_for_family(fam)
        if backends:
            compatible = [b for b in compatible if b[0] in backends]

        for b_name, b_params, tol_policy, sem in compatible:
            cases.append(
                ValidationCase(
                    case_id=f"fam_{fam}_{b_name}_n{n}_s{case_seed}",
                    family=fam,
                    gen_seed=case_seed,
                    exec_seed=case_seed,
                    num_qubits=n,
                    num_clbits=clbits,
                    ops=list(ops),
                    backend=b_name,
                    backend_params=dict(b_params),
                    terminal="run",
                    reference="analytical" if analytical else "textbook_numpy",
                    tolerance_policy=tol_policy,
                    expected_semantics=sem,
                    param_bindings=dict(bindings),
                    observables=list(observables),
                    analytical_expected=analytical,
                    tags=["family_baseline", fam],
                )
            )

        # Add gradient checks (adjoint + parameter-shift) for parametric families
        if bindings and observables and (not backends or "statevector" in backends or "auto" in backends):
            for term in ("gradient", "gradient_shift"):
                cases.append(
                    ValidationCase(
                        case_id=f"fam_{fam}_{term}_n{n}_s{case_seed}",
                        family=fam,
                        gen_seed=case_seed,
                        exec_seed=case_seed,
                        num_qubits=n,
                        num_clbits=0,
                        ops=list(ops),
                        backend="statevector",
                        terminal=term,
                        reference="textbook_finite_diff",
                        tolerance_policy="exact_dense",
                        param_bindings=dict(bindings),
                        observables=list(observables),
                        tags=["gradient", fam],
                    )
                )

    # 2. Scalable randomized differential cases (supports 100k - 1M cases across shards)
    all_backend_specs: dict[str, tuple[str, dict[str, Any], str, str]] = {
        "auto": ("auto", {}, "exact_dense", "exact"),
        "statevector": ("statevector", {}, "exact_dense", "exact"),
        "sparse": ("sparse", {}, "exact_dense", "exact"),
        "factored": ("factored", {}, "exact_dense", "exact"),
        "mps": ("mps", {"max_bond_dim": 32}, "exact_mps", "exact"),
        "mpo": ("mpo", {"max_bond_dim": 32}, "exact_mps", "exact"),
        "camps": ("camps", {"max_bond_dim": 32}, "exact_mps", "exact"),
        "tensor_network": ("tensor_network", {}, "exact_tensor", "exact"),
        "tensor_network_bounded": ("tensor_network_bounded", {"tolerance": 1e-3}, "heuristic_approximate", "heuristic_approximate"),
        "tensor_network_bp": ("tensor_network_bp", {"max_bond_dim": 8}, "heuristic_approximate", "heuristic_approximate"),
        "density_matrix": ("density_matrix", {}, "exact_dense", "exact"),
        "stabilizer": ("stabilizer", {}, "exact_stabilizer", "exact"),
        "factored_stabilizer": ("factored_stabilizer", {}, "exact_stabilizer", "exact"),
        "product_state": ("product_state", {}, "exact_dense", "exact"),
        "stabilizer_rank": ("stabilizer_rank", {}, "exact_dense", "exact"),
    }
    default_pool = [
        all_backend_specs[k]
        for k in ("auto", "statevector", "sparse", "factored", "mps", "tensor_network", "density_matrix")
    ]
    if backends:
        random_pool = [all_backend_specs[b] for b in backends if b in all_backend_specs]
    else:
        random_pool = default_pool

    for idx in range(num_random_cases):
        if not random_pool:
            break
        r_seed = int(seed + 100_000 + idx)
        rrng = np.random.default_rng(r_seed)
        b_name, b_params, tol_policy, sem = random_pool[idx % len(random_pool)]
        if b_name in ("stabilizer", "factored_stabilizer"):
            fam_candidates = [f for f in chosen_families if f in ("bell", "ghz", "random_clifford", "surface_code", "repetition_code")]
            fam = fam_candidates[idx % len(fam_candidates)] if fam_candidates else chosen_families[idx % len(chosen_families)]
        elif b_name == "product_state":
            fam = "product_state" if "product_state" in chosen_families else chosen_families[idx % len(chosen_families)]
        elif b_name == "stabilizer_rank":
            fam = "random_clifford_t" if "random_clifford_t" in chosen_families else chosen_families[idx % len(chosen_families)]
        else:
            fam = chosen_families[idx % len(chosen_families)]
            if not backends and fam in ("random_clifford", "ghz", "bell", "surface_code", "repetition_code") and idx % 3 == 0:
                b_name, b_params, tol_policy, sem = all_backend_specs["stabilizer"]
            elif not backends and fam == "product_state" and idx % 2 == 0:
                b_name, b_params, tol_policy, sem = all_backend_specs["product_state"]

        n = 5 if fam in ("surface_code", "repetition_code") else int(rrng.integers(2, 6))
        if fam in ("bell",):
            n = 2
        depth = int(rrng.integers(2, 7))
        ops, clbits, bindings, observables, analytical = _family_ops(fam, rrng, n, depth)

        terminal = "run"
        case_shots = 0
        if idx % 7 == 0 and b_name in ("auto", "statevector", "sparse", "mps") and sem == "exact":
            terminal = "state_vector"
        elif idx % 7 == 1 and sem == "exact":
            terminal = "marginals"
        elif idx % 7 == 2 and observables and sem == "exact":
            terminal = "expectation"
        elif idx % 11 == 0 and n <= 4 and sem == "exact":
            terminal = "counts" if (idx // 11) % 2 == 1 else "shots"
            case_shots = shots
            clbits = n
            ops = list(ops) + [OpSpec("measure", [q], clbit=q) for q in range(n)]
            sem = "statistical"

        cases.append(
            ValidationCase(
                case_id=f"rand_{idx:06d}_{fam}_{b_name}_n{n}",
                family=fam,
                gen_seed=r_seed,
                exec_seed=r_seed,
                num_qubits=n,
                num_clbits=clbits,
                ops=ops,
                backend=b_name,
                backend_params=dict(b_params),
                terminal=terminal,
                reference="textbook_numpy",
                tolerance_policy=tol_policy,
                expected_semantics=sem,
                param_bindings=dict(bindings),
                observables=list(observables),
                shots=case_shots,
                analytical_expected=analytical if terminal == "run" else None,
                tags=["random_corpus", fam],
            )
        )

    if backends:
        allowed = set(backends)
        cases = [c for c in cases if c.backend in allowed]
    return cases


def _compatible_backends_for_family(fam: str) -> list[tuple[str, dict[str, Any], str, str]]:
    base: list[tuple[str, dict[str, Any], str, str]] = [
        ("auto", {}, "exact_dense", "exact"),
        ("statevector", {}, "exact_dense", "exact"),
        ("sparse", {}, "exact_dense", "exact"),
        ("factored", {}, "exact_dense", "exact"),
        ("mps", {"max_bond_dim": 32}, "exact_mps", "exact"),
        ("mpo", {"max_bond_dim": 32}, "exact_mps", "exact"),
        ("tensor_network", {}, "exact_tensor", "exact"),
        ("density_matrix", {}, "exact_dense", "exact"),
    ]
    if fam in ("bell", "ghz", "random_clifford", "surface_code", "repetition_code", "bernstein_vazirani", "deutsch_jozsa"):
        base.append(("stabilizer", {}, "exact_stabilizer", "exact"))
        base.append(("factored_stabilizer", {}, "exact_stabilizer", "exact"))
    if fam == "product_state":
        base.append(("product_state", {}, "exact_dense", "exact"))
    if fam in ("random_clifford_t", "sparse_support"):
        base.append(("camps", {"max_bond_dim": 32}, "exact_mps", "exact"))
        base.append(("stabilizer_rank", {}, "exact_dense", "exact"))
    if fam in ("weakly_entangled", "brickwork"):
        # tensor_network_bounded bounds per-cut weight rather than global TVD; classify honestly as heuristic_approximate.
        base.append(("tensor_network_bounded", {"tolerance": 1e-3}, "heuristic_approximate", "heuristic_approximate"))
        base.append(("tensor_network_bp", {"max_bond_dim": 8}, "heuristic_approximate", "heuristic_approximate"))
    return base
