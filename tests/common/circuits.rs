use prism_q::circuit::{Circuit, ClassicalCondition, Instruction, SmallVec, guarded};
use prism_q::circuits as builtins;
use prism_q::gates::Gate;
use prism_q::{CircuitBuilder, PauliAxis, PauliTerm};
use rand::{RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::SEED;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendKind {
    Sparse,
    Mps,
    Camps,
    Mpo,
    TensorNetworkBp,
    TensorNetwork,
    Factored,
    Stabilizer,
    Product,
    RealStatevector,
}

impl BackendKind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Sparse => "sparse",
            Self::Mps => "mps",
            Self::Camps => "camps",
            Self::Mpo => "mpo",
            Self::TensorNetworkBp => "tn_bp",
            Self::TensorNetwork => "tensor_network",
            Self::Factored => "factored",
            Self::Stabilizer => "stabilizer",
            Self::Product => "product",
            Self::RealStatevector => "real_statevector",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendSupport {
    Supported,
    Rejected,
}

impl BackendSupport {
    pub const fn is_supported(self) -> bool {
        matches!(self, BackendSupport::Supported)
    }
}

/// The circuit properties that decide which backends a case may run on.
///
/// Every field here has a reader in [`CircuitCase::support`]. A property that
/// only documents the case belongs in the case name or a comment, not in this
/// struct, where an unread field reads as a rule that is being enforced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CircuitCapabilities {
    pub requires_non_clifford: bool,
    pub product_separable: bool,
    pub requires_complex: bool,
    pub cyclic_graph: bool,
    pub wide_entangled: bool,
}

impl CircuitCapabilities {
    pub const fn new() -> Self {
        Self {
            requires_non_clifford: false,
            product_separable: false,
            requires_complex: false,
            cyclic_graph: false,
            wide_entangled: false,
        }
    }

    pub const fn requires_non_clifford(mut self) -> Self {
        self.requires_non_clifford = true;
        self
    }

    pub const fn product_separable(mut self) -> Self {
        self.product_separable = true;
        self
    }

    pub const fn requires_complex(mut self) -> Self {
        self.requires_complex = true;
        self
    }

    pub const fn cyclic_graph(mut self) -> Self {
        self.cyclic_graph = true;
        self
    }

    pub const fn wide_entangled(mut self) -> Self {
        self.wide_entangled = true;
        self
    }
}

#[derive(Clone, Copy)]
pub struct CircuitCase {
    pub name: &'static str,
    pub build: fn() -> Circuit,
    pub capabilities: CircuitCapabilities,
}

impl CircuitCase {
    pub const fn new(
        name: &'static str,
        build: fn() -> Circuit,
        capabilities: CircuitCapabilities,
    ) -> Self {
        Self {
            name,
            build,
            capabilities,
        }
    }

    pub fn circuit(self) -> Circuit {
        (self.build)()
    }

    pub const fn support(self, backend: BackendKind) -> BackendSupport {
        let supported = BackendSupport::Supported;
        let rejected = BackendSupport::Rejected;
        match backend {
            BackendKind::Sparse
            | BackendKind::Factored
            | BackendKind::Mps
            | BackendKind::Camps
            | BackendKind::TensorNetwork => supported,
            BackendKind::Mpo if !self.capabilities.wide_entangled => supported,
            BackendKind::TensorNetworkBp if !self.capabilities.cyclic_graph => supported,
            BackendKind::Stabilizer if !self.capabilities.requires_non_clifford => supported,
            BackendKind::Product if self.capabilities.product_separable => supported,
            BackendKind::RealStatevector if !self.capabilities.requires_complex => supported,
            _ => rejected,
        }
    }
}

pub fn find_case<I>(cases: I, name: &str) -> CircuitCase
where
    I: IntoIterator<Item = CircuitCase>,
{
    cases
        .into_iter()
        .find(|case| case.name == name)
        .unwrap_or_else(|| panic!("missing circuit case {name}"))
}

pub fn bell() -> Circuit {
    builtins::ghz_circuit(2)
}

pub fn ghz_3() -> Circuit {
    builtins::ghz_circuit(3)
}

pub fn ghz_5() -> Circuit {
    builtins::ghz_circuit(5)
}

pub fn qft_4() -> Circuit {
    builtins::qft_circuit(4)
}

pub fn qft_8() -> Circuit {
    builtins::qft_circuit(8)
}

pub fn random_4() -> Circuit {
    builtins::random_circuit(4, 10, SEED)
}

pub fn random_8() -> Circuit {
    builtins::random_circuit(8, 10, SEED)
}

pub fn hea_4() -> Circuit {
    builtins::hardware_efficient_ansatz(4, 3, SEED)
}

/// Strictly real hardware-efficient ansatz using seeded `Ry`, real Cliffords
/// (`H`, `X`, `Z`), and brick-layer `Cx`/`Cz` entanglers.
pub fn real_hea_circuit(n: usize, layers: usize, seed: u64) -> Circuit {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut c = Circuit::new(n, 0);
    for layer in 0..layers {
        for q in 0..n {
            c.add_gate(Gate::Ry(rng.random::<f64>() * std::f64::consts::TAU), &[q]);
            if layer == 0 {
                let gate = match rng.random_range(0..3) {
                    0 => Gate::H,
                    1 => Gate::X,
                    _ => Gate::Z,
                };
                c.add_gate(gate, &[q]);
            }
        }
        for q in (layer % 2..n.saturating_sub(1)).step_by(2) {
            let gate = if (q + layer).is_multiple_of(2) {
                Gate::Cx
            } else {
                Gate::Cz
            };
            c.add_gate(gate, &[q, q + 1]);
        }
        for q in 0..n {
            c.add_gate(Gate::Ry(rng.random::<f64>() * std::f64::consts::TAU), &[q]);
        }
        for q in ((layer + 1) % 2..n.saturating_sub(1)).step_by(2) {
            let gate = if (q + layer).is_multiple_of(2) {
                Gate::Cz
            } else {
                Gate::Cx
            };
            c.add_gate(gate, &[q, q + 1]);
        }
    }
    for q in 0..n {
        c.add_gate(Gate::Ry(rng.random::<f64>() * std::f64::consts::TAU), &[q]);
    }
    c
}

pub fn real_hea_4() -> Circuit {
    real_hea_circuit(4, 3, SEED)
}

pub fn real_hea_8() -> Circuit {
    real_hea_circuit(8, 3, SEED)
}

pub fn real_hea_12() -> Circuit {
    real_hea_circuit(12, 2, SEED)
}

pub fn real_hea_14() -> Circuit {
    real_hea_circuit(14, 2, SEED)
}

pub fn ghz_4() -> Circuit {
    builtins::ghz_circuit(4)
}

pub fn qaoa_4() -> Circuit {
    builtins::qaoa_circuit(4, 2, SEED)
}

pub fn qaoa_4_l3() -> Circuit {
    builtins::qaoa_circuit(4, 3, SEED)
}

pub fn qpe_4() -> Circuit {
    builtins::phase_estimation_circuit(4)
}

pub fn qpe_8() -> Circuit {
    builtins::phase_estimation_circuit(8)
}

pub fn cz_chain_8() -> Circuit {
    builtins::cz_chain_circuit(8, 5, SEED)
}

pub fn w_state_4() -> Circuit {
    builtins::w_state_circuit(4)
}

pub fn single_qubit_rotations() -> Circuit {
    builtins::single_qubit_rotation_circuit(6, 5, SEED)
}

pub fn single_qubit_rotations_4q() -> Circuit {
    builtins::single_qubit_rotation_circuit(4, 5, SEED)
}

pub fn single_qubit_rotations_8q() -> Circuit {
    builtins::single_qubit_rotation_circuit(8, 10, SEED)
}

pub fn single_qubit_rotations_12q() -> Circuit {
    builtins::single_qubit_rotation_circuit(12, 10, SEED)
}

pub fn single_qubit_rotations_16q() -> Circuit {
    builtins::single_qubit_rotation_circuit(16, 5, SEED)
}

pub fn clifford_random_small() -> Circuit {
    builtins::clifford_heavy_circuit(6, 8, SEED)
}

pub fn sparse_basis_permutation() -> Circuit {
    let mut circuit = Circuit::new(4, 0);
    circuit.add_gate(Gate::X, &[0]);
    circuit.add_gate(Gate::X, &[2]);
    circuit.add_gate(Gate::Swap, &[0, 3]);
    circuit.add_gate(Gate::Cx, &[2, 1]);
    circuit
}

pub fn deterministic_measurement() -> Circuit {
    let mut circuit = Circuit::new(1, 1);
    circuit.add_gate(Gate::X, &[0]);
    circuit.add_measure(0, 0);
    circuit
}

pub fn reset_from_one() -> Circuit {
    let mut circuit = Circuit::new(1, 1);
    circuit.add_gate(Gate::X, &[0]);
    circuit.add_reset(0);
    circuit.add_measure(0, 0);
    circuit
}

/// Reset a qubit holding |1> while another qubit is in superposition. The
/// reset outcome is forced, so the case stays deterministic, but the spectator
/// is what makes it discriminating: an implementation that reinitializes the
/// whole register instead of the reset qubit collapses qubit 0 as well.
/// One-qubit `reset_from_one` cannot see that.
pub fn reset_from_one_with_spectator() -> Circuit {
    let mut circuit = Circuit::new(2, 1);
    circuit.add_gate(Gate::X, &[1]);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_reset(1);
    circuit.add_measure(1, 0);
    circuit
}

pub fn superposition_measurement() -> Circuit {
    let mut circuit = Circuit::new(1, 1);
    circuit.add_gate(Gate::H, &[0]);
    circuit.add_measure(0, 0);
    circuit
}

pub fn measurement_reset_conditional() -> Circuit {
    let mut circuit = Circuit::new(2, 1);
    circuit.add_gate(Gate::X, &[0]);
    circuit.add_measure(0, 0);
    circuit.add_reset(0);
    circuit.instructions.push(Instruction::Conditional {
        condition: ClassicalCondition::BitIsOne(0),
        gate: Gate::X,
        targets: SmallVec::from_slice(&[1]),
    });
    circuit
}

pub fn product_separable_cases() -> [CircuitCase; 4] {
    [
        CircuitCase::new(
            "single_qubit_rotations_4q",
            single_qubit_rotations_4q,
            CircuitCapabilities::new()
                .requires_non_clifford()
                .product_separable(),
        ),
        CircuitCase::new(
            "single_qubit_rotations_8q",
            single_qubit_rotations_8q,
            CircuitCapabilities::new()
                .requires_non_clifford()
                .product_separable(),
        ),
        CircuitCase::new(
            "single_qubit_rotations_12q",
            single_qubit_rotations_12q,
            CircuitCapabilities::new()
                .requires_non_clifford()
                .product_separable(),
        ),
        CircuitCase::new(
            "single_qubit_rotations_16q",
            single_qubit_rotations_16q,
            CircuitCapabilities::new()
                .requires_non_clifford()
                .product_separable(),
        ),
    ]
}

pub fn real_hea_cases() -> [CircuitCase; 4] {
    [
        CircuitCase::new(
            "real_hea_4",
            real_hea_4,
            CircuitCapabilities::new().requires_non_clifford(),
        ),
        CircuitCase::new(
            "real_hea_8",
            real_hea_8,
            CircuitCapabilities::new()
                .requires_non_clifford()
                .wide_entangled(),
        ),
        CircuitCase::new(
            "real_hea_12",
            real_hea_12,
            CircuitCapabilities::new()
                .requires_non_clifford()
                .wide_entangled(),
        ),
        CircuitCase::new(
            "real_hea_14",
            real_hea_14,
            CircuitCapabilities::new()
                .requires_non_clifford()
                .wide_entangled(),
        ),
    ]
}

pub fn exact_small_cases() -> [CircuitCase; 20] {
    [
        CircuitCase::new("bell", bell, CircuitCapabilities::new()),
        CircuitCase::new("ghz_3", ghz_3, CircuitCapabilities::new()),
        CircuitCase::new("ghz_4", ghz_4, CircuitCapabilities::new()),
        CircuitCase::new("ghz_5", ghz_5, CircuitCapabilities::new()),
        CircuitCase::new(
            "qft_4",
            qft_4,
            CircuitCapabilities::new()
                .requires_non_clifford()
                .requires_complex()
                .cyclic_graph(),
        ),
        CircuitCase::new(
            "qft_8",
            qft_8,
            CircuitCapabilities::new()
                .requires_non_clifford()
                .requires_complex()
                .cyclic_graph()
                .wide_entangled(),
        ),
        CircuitCase::new(
            "random_4",
            random_4,
            CircuitCapabilities::new()
                .requires_non_clifford()
                .requires_complex(),
        ),
        CircuitCase::new(
            "random_8",
            random_8,
            CircuitCapabilities::new()
                .requires_non_clifford()
                .requires_complex()
                .wide_entangled(),
        ),
        CircuitCase::new(
            "hea_4",
            hea_4,
            CircuitCapabilities::new()
                .requires_non_clifford()
                .requires_complex(),
        ),
        CircuitCase::new(
            "real_hea_4",
            real_hea_4,
            CircuitCapabilities::new().requires_non_clifford(),
        ),
        CircuitCase::new(
            "real_hea_8",
            real_hea_8,
            CircuitCapabilities::new()
                .requires_non_clifford()
                .wide_entangled(),
        ),
        CircuitCase::new(
            "qaoa_4",
            qaoa_4,
            CircuitCapabilities::new()
                .requires_non_clifford()
                .requires_complex(),
        ),
        CircuitCase::new(
            "qaoa_4_l3",
            qaoa_4_l3,
            CircuitCapabilities::new()
                .requires_non_clifford()
                .requires_complex(),
        ),
        CircuitCase::new(
            "qpe_4",
            qpe_4,
            CircuitCapabilities::new()
                .requires_non_clifford()
                .requires_complex()
                .cyclic_graph(),
        ),
        CircuitCase::new(
            "qpe_8",
            qpe_8,
            CircuitCapabilities::new()
                .requires_non_clifford()
                .requires_complex()
                .cyclic_graph()
                .wide_entangled(),
        ),
        CircuitCase::new(
            "cz_chain_8",
            cz_chain_8,
            CircuitCapabilities::new()
                .requires_non_clifford()
                .requires_complex()
                .wide_entangled(),
        ),
        CircuitCase::new(
            "w_state_4",
            w_state_4,
            CircuitCapabilities::new().requires_non_clifford(),
        ),
        CircuitCase::new(
            "single_qubit_rotations",
            single_qubit_rotations,
            CircuitCapabilities::new()
                .requires_non_clifford()
                .product_separable()
                .requires_complex(),
        ),
        CircuitCase::new(
            "clifford_random_small",
            clifford_random_small,
            CircuitCapabilities::new()
                .requires_complex()
                .wide_entangled(),
        ),
        CircuitCase::new(
            "sparse_basis_permutation",
            sparse_basis_permutation,
            CircuitCapabilities::new(),
        ),
    ]
}

// The region body holds a gate, a measure, and a reset, so a backend that
// handled only the guarded-gate case cannot pass it.
pub fn measurement_reset_region() -> Circuit {
    let mut circuit = Circuit::new(3, 2);
    circuit.add_gate(Gate::X, &[0]);
    circuit.add_measure(0, 0);
    circuit.instructions.push(
        guarded(
            ClassicalCondition::BitIsOne(0),
            vec![
                Instruction::Gate {
                    gate: Gate::X,
                    targets: SmallVec::from_slice(&[1]),
                },
                Instruction::Reset { qubit: 0 },
                Instruction::Measure {
                    qubit: 1,
                    classical_bit: 1,
                },
                Instruction::Gate {
                    gate: Gate::Cx,
                    targets: SmallVec::from_slice(&[1, 2]),
                },
            ],
        )
        .expect("body is not empty"),
    );
    circuit
}

// The shape `else` and `switch` lower to: sibling guards on a condition and its
// negation, each re-reading the classical bits after the previous body ran, and
// each body measuring. The condition is a parity, so every backend's shared
// `ClassicalCondition::evaluate` carries that variant here too.
pub fn parity_sibling_regions() -> Circuit {
    let mut circuit = Circuit::new(4, 4);
    circuit.add_gate(Gate::X, &[0]);
    circuit.add_measure(0, 0);
    circuit.add_measure(1, 1);
    let parity = ClassicalCondition::Parity {
        bits: vec![0, 1].into(),
        expected: true,
    };
    circuit.instructions.push(
        guarded(
            parity.clone(),
            vec![
                Instruction::Gate {
                    gate: Gate::X,
                    targets: SmallVec::from_slice(&[2]),
                },
                Instruction::Measure {
                    qubit: 2,
                    classical_bit: 2,
                },
            ],
        )
        .expect("body is not empty"),
    );
    circuit.instructions.push(
        guarded(
            parity.negate(),
            vec![
                Instruction::Gate {
                    gate: Gate::X,
                    targets: SmallVec::from_slice(&[3]),
                },
                Instruction::Gate {
                    gate: Gate::Cx,
                    targets: SmallVec::from_slice(&[3, 2]),
                },
            ],
        )
        .expect("body is not empty"),
    );
    circuit
}

pub fn measurement_cases() -> [CircuitCase; 6] {
    [
        CircuitCase::new(
            "deterministic_measurement",
            deterministic_measurement,
            CircuitCapabilities::new().product_separable(),
        ),
        CircuitCase::new(
            "reset_from_one",
            reset_from_one,
            CircuitCapabilities::new().product_separable(),
        ),
        CircuitCase::new(
            "reset_from_one_with_spectator",
            reset_from_one_with_spectator,
            CircuitCapabilities::new().product_separable(),
        ),
        CircuitCase::new(
            "measurement_reset_conditional",
            measurement_reset_conditional,
            CircuitCapabilities::new().product_separable(),
        ),
        CircuitCase::new(
            "measurement_reset_region",
            measurement_reset_region,
            CircuitCapabilities::new(),
        ),
        CircuitCase::new(
            "parity_sibling_regions",
            parity_sibling_regions,
            CircuitCapabilities::new(),
        ),
    ]
}

// Frontend basis and Pauli-product measurements, each on an eigenstate so the
// recorded bit is forced. Every case has a closed-form anchor in
// `tests/integration/golden_small_circuits.rs`; the matrix only checks agreement.

pub fn measure_x_basis_on_plus() -> Circuit {
    CircuitBuilder::new_with_classical(1, 1)
        .h(0)
        .measure_in_basis(0, PauliAxis::X, 0)
        .build()
}

pub fn measure_y_basis_on_plus_i() -> Circuit {
    CircuitBuilder::new_with_classical(1, 1)
        .h(0)
        .s(0)
        .measure_in_basis(0, PauliAxis::Y, 0)
        .build()
}

pub fn parity_zz_on_bell() -> Circuit {
    CircuitBuilder::new_with_classical(2, 1)
        .h(0)
        .cx(0, 1)
        .measure_pauli_product(&[PauliTerm::z(0), PauliTerm::z(1)], 0)
        .build()
}

pub fn parity_xx_on_plus_plus() -> Circuit {
    CircuitBuilder::new_with_classical(2, 1)
        .h(0)
        .h(1)
        .measure_pauli_product(&[PauliTerm::x(0), PauliTerm::x(1)], 0)
        .build()
}

pub fn parity_yy_on_bell() -> Circuit {
    CircuitBuilder::new_with_classical(2, 1)
        .h(0)
        .cx(0, 1)
        .measure_pauli_product(&[PauliTerm::y(0), PauliTerm::y(1)], 0)
        .build()
}

pub fn parity_xz_on_plus_one() -> Circuit {
    CircuitBuilder::new_with_classical(2, 1)
        .h(0)
        .x(1)
        .measure_pauli_product(&[PauliTerm::x(0), PauliTerm::z(1)], 0)
        .build()
}

/// Weight-4 product with the scratch on the far side of every term, so the
/// CX ladder is non-adjacent on a chain layout.
pub fn parity_xzxz_weight_4() -> Circuit {
    CircuitBuilder::new_with_classical(4, 1)
        .h(0)
        .h(2)
        .x(3)
        .measure_pauli_product(
            &[
                PauliTerm::x(0),
                PauliTerm::z(1),
                PauliTerm::x(2),
                PauliTerm::z(3),
            ],
            0,
        )
        .build()
}

pub fn pauli_measurement_cases() -> [CircuitCase; 7] {
    [
        CircuitCase::new(
            "measure_x_basis_on_plus",
            measure_x_basis_on_plus,
            CircuitCapabilities::new().product_separable(),
        ),
        CircuitCase::new(
            "measure_y_basis_on_plus_i",
            measure_y_basis_on_plus_i,
            CircuitCapabilities::new()
                .product_separable()
                .requires_complex(),
        ),
        CircuitCase::new(
            "parity_zz_on_bell",
            parity_zz_on_bell,
            CircuitCapabilities::new(),
        ),
        CircuitCase::new(
            "parity_xx_on_plus_plus",
            parity_xx_on_plus_plus,
            CircuitCapabilities::new(),
        ),
        CircuitCase::new(
            "parity_yy_on_bell",
            parity_yy_on_bell,
            CircuitCapabilities::new().requires_complex(),
        ),
        CircuitCase::new(
            "parity_xz_on_plus_one",
            parity_xz_on_plus_one,
            CircuitCapabilities::new(),
        ),
        CircuitCase::new(
            "parity_xzxz_weight_4",
            parity_xzxz_weight_4,
            CircuitCapabilities::new(),
        ),
    ]
}

pub fn random_measurement_cases() -> [CircuitCase; 1] {
    [CircuitCase::new(
        "superposition_measurement",
        superposition_measurement,
        CircuitCapabilities::new().product_separable(),
    )]
}

/// One case per qubit count from 9 to 19, straddling every fusion threshold.
/// The shape changes with size because the passes that switch on at each
/// threshold need a circuit that exercises them: random and ansatz circuits
/// below the diagonal-batch thresholds, QFT above them.
pub fn fusion_threshold_cases() -> [CircuitCase; 11] {
    type NamedBuilder = (&'static str, fn() -> Circuit);
    const BUILDERS: [NamedBuilder; 11] = [
        ("fusion_threshold_9", || {
            builtins::random_circuit(9, 10, SEED)
        }),
        ("fusion_threshold_10", || {
            builtins::random_circuit(10, 10, SEED)
        }),
        ("fusion_threshold_11", || {
            builtins::hardware_efficient_ansatz(11, 3, SEED)
        }),
        ("fusion_threshold_12", || {
            builtins::hardware_efficient_ansatz(12, 3, SEED)
        }),
        ("fusion_threshold_13", || {
            builtins::random_circuit(13, 10, SEED)
        }),
        ("fusion_threshold_14", || {
            builtins::random_circuit(14, 10, SEED)
        }),
        ("fusion_threshold_15", || builtins::qft_circuit(15)),
        ("fusion_threshold_16", || builtins::qft_circuit(16)),
        ("fusion_threshold_17", || builtins::qft_circuit(17)),
        ("fusion_threshold_18", || builtins::qft_circuit(18)),
        ("fusion_threshold_19", || builtins::qft_circuit(19)),
    ];
    BUILDERS.map(|(name, build)| {
        CircuitCase::new(
            name,
            build,
            CircuitCapabilities::new().requires_non_clifford(),
        )
    })
}
