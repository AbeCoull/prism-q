//! `Circuit` and `SaveSpec` Python methods.

use prism_q::circuit::qasm_export;
use prism_q::{Circuit, SaveSpec, SvgOptions, TextOptions};
use pyo3::prelude::*;

use crate::codec::{self};
use crate::error::PyPrismResult;
use crate::gate::PyGate;
use crate::pickle::{Reduced, ReducedMember, reduce, reduce_member};
use crate::sim::Hamiltonian;

use super::*;

/// What a save point records.
#[pyclass(name = "SaveSpec", module = "prism_q", eq, eq_int, from_py_object)]
#[derive(Clone, Copy, PartialEq)]
pub enum PySaveSpec {
    StateVector,
    Probabilities,
    DensityMatrix,
}

#[pymethods]
impl PySaveSpec {
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<ReducedMember<'py>> {
        let name = match *slf.borrow() {
            PySaveSpec::StateVector => "StateVector",
            PySaveSpec::Probabilities => "Probabilities",
            PySaveSpec::DensityMatrix => "DensityMatrix",
        };
        reduce_member(slf.as_any(), name)
    }
}

impl PySaveSpec {
    fn to_core(self) -> SaveSpec {
        match self {
            PySaveSpec::StateVector => SaveSpec::StateVector,
            PySaveSpec::Probabilities => SaveSpec::Probabilities,
            PySaveSpec::DensityMatrix => SaveSpec::DensityMatrix,
        }
    }
}

#[pymethods]
impl PyCircuit {
    #[new]
    #[pyo3(signature = (num_qubits, num_classical_bits = 0))]
    fn new(num_qubits: usize, num_classical_bits: usize) -> Self {
        Self(Circuit::new(num_qubits, num_classical_bits))
    }

    #[getter]
    fn num_qubits(&self) -> usize {
        self.0.num_qubits
    }

    #[getter]
    fn num_classical_bits(&self) -> usize {
        self.0.num_classical_bits
    }

    fn gate_count(&self) -> usize {
        self.0.gate_count()
    }

    fn t_count(&self) -> usize {
        self.0.t_count()
    }

    /// Layers when every operation takes the earliest layer its qubits are free
    /// in. A measurement counts as one layer and a barrier as none.
    fn depth(&self) -> usize {
        self.0.depth()
    }

    fn is_clifford_only(&self) -> bool {
        self.0.is_clifford_only()
    }

    /// Qubit and classical bit of every measurement, as `(qubit, bit)` pairs in
    /// record order.
    ///
    /// Measurements inside a guarded region are included: whether the region is
    /// taken is a runtime fact, so the map covers what the circuit can write.
    fn measurement_map(&self) -> Vec<(usize, usize)> {
        self.0.measurement_map()
    }

    fn add_gate(&mut self, gate: &PyGate, targets: Vec<usize>) -> PyPrismResult<()> {
        check_targets(self.0.num_qubits, gate.inner(), &targets)?;
        self.0.add_gate(gate.inner().clone(), &targets);
        Ok(())
    }

    /// Append a `2^k x 2^k` complex unitary matrix on `targets`, lowering
    /// diagonal, controlled, and small unitaries into native gate variants.
    fn add_unitary(&mut self, matrix: &Bound<'_, PyAny>, targets: Vec<usize>) -> PyPrismResult<()> {
        let (flat, num_qubits) = crate::gate::extract_square_complex_matrix(matrix)?;
        if targets.len() != num_qubits {
            return Err(crate::error::PyPrismError(prism_q::PrismError::GateArity {
                gate: "unitary".into(),
                expected: num_qubits,
                got: targets.len(),
            }));
        }
        for (idx, &q) in targets.iter().enumerate() {
            check_qubit(self.0.num_qubits, q, format!("target[{idx}]"))?;
        }
        check_distinct(&targets)?;
        self.0.add_unitary(flat, &targets)?;
        Ok(())
    }

    /// Append a `2^k x 2^k` unitary matrix on `targets`, controlled on `controls`
    /// taking `control_values` (`True`/`1` for `|1>`, `False`/`0` for `|0>`).
    #[pyo3(signature = (matrix, controls, targets, control_values = None))]
    fn add_controlled_unitary(
        &mut self,
        matrix: &Bound<'_, PyAny>,
        controls: Vec<usize>,
        targets: Vec<usize>,
        control_values: Option<Vec<bool>>,
    ) -> PyPrismResult<()> {
        let (flat, num_qubits) = crate::gate::extract_square_complex_matrix(matrix)?;
        if targets.len() != num_qubits {
            return Err(crate::error::PyPrismError(prism_q::PrismError::GateArity {
                gate: "unitary".into(),
                expected: num_qubits,
                got: targets.len(),
            }));
        }
        let values = control_values.unwrap_or_else(|| vec![true; controls.len()]);
        self.0
            .add_controlled_unitary(flat, &controls, &values, &targets)?;
        Ok(())
    }

    /// Append the Pauli rotation `exp(-i * theta * P / 2)` for the Pauli string
    /// `P` given as `(qubit, axis)` factors, where `axis` is one of `"X"`,
    /// `"Y"`, `"Z"` and identity factors are omitted.
    ///
    /// A weight-1 string lowers to `rx`, `ry`, or `rz` and a two-qubit `ZZ`
    /// string to `rzz`, so fusion and Clifford recognition keep firing on them;
    /// any other string appends the native multi-qubit rotation.
    fn add_pauli_rotation(
        &mut self,
        theta: f64,
        factors: Vec<(usize, String)>,
    ) -> PyPrismResult<()> {
        if !theta.is_finite() {
            return Err(invalid(format!(
                "Pauli rotation angle must be finite, got {theta}"
            )));
        }
        let terms = check_pauli_factors(self.0.num_qubits, factors)?;
        self.0.add_pauli_rotation(theta, &terms);
        Ok(())
    }

    /// Append `steps` product-formula steps approximating `exp(-i H t)` for
    /// `hamiltonian = sum c P`, each term as the rotation `exp(-i c P dt)` with
    /// `dt = t / steps` through `add_pauli_rotation`. `order` is 1 (Lie-Trotter),
    /// 2 (symmetric), or an even `2k` (Suzuki, costing `5^(k - 1)` second-order
    /// substeps). Identity terms are dropped as a global phase. `hamiltonian` is a
    /// `PauliObservable` or a list of `(coefficient, pauli)` terms, each `pauli` a
    /// string such as `"ZZI"` or `(qubit, axis)` factors.
    #[pyo3(signature = (hamiltonian, t, steps=1, order=2))]
    fn add_trotter(
        &mut self,
        hamiltonian: Hamiltonian<'_>,
        t: f64,
        steps: usize,
        order: usize,
    ) -> PyPrismResult<()> {
        hamiltonian.check_width(self.0.num_qubits)?;
        let observable = hamiltonian.observable()?;
        let order = check_trotter(self.0.num_qubits, &observable, steps, order)?;
        self.0.add_trotter(&observable, t, steps, order);
        Ok(())
    }

    fn add_measure(&mut self, qubit: usize, classical_bit: usize) -> PyPrismResult<()> {
        check_qubit(self.0.num_qubits, qubit, "qubit")?;
        check_classical_bit(self.0.num_classical_bits, classical_bit)?;
        self.0.add_measure(qubit, classical_bit);
        Ok(())
    }

    fn add_reset(&mut self, qubit: usize) -> PyPrismResult<()> {
        check_qubit(self.0.num_qubits, qubit, "qubit")?;
        self.0.add_reset(qubit);
        Ok(())
    }

    /// Append a save point recording `spec` under `label`.
    ///
    /// A save observes the whole register and is a fusion barrier across every
    /// qubit. Only `run` returns the records; every other terminal declines a
    /// circuit carrying one.
    fn add_save(&mut self, spec: PySaveSpec, label: String) {
        self.0.add_save(spec.to_core(), label);
    }

    #[getter]
    fn save_count(&self) -> usize {
        self.0.save_count()
    }

    fn add_barrier(&mut self, qubits: Vec<usize>) -> PyPrismResult<()> {
        for (idx, &qubit) in qubits.iter().enumerate() {
            check_qubit(self.0.num_qubits, qubit, format!("qubits[{idx}]"))?;
        }
        self.0.add_barrier(&qubits);
        Ok(())
    }

    /// Render as an OpenQASM 3.0 program that `parse_qasm` reads back.
    ///
    /// A multi-letter Pauli rotation keeps its `r<letters>` spelling, an
    /// extension only PRISM-Q parses; `expand_pauli_rotations=True` lowers it
    /// to basis changes around a CNOT ladder for other toolchains. Save points
    /// and dense gates on three or more qubits have no spelling and raise.
    #[pyo3(signature = (*, expand_pauli_rotations = false))]
    fn to_qasm(&self, expand_pauli_rotations: bool) -> PyPrismResult<String> {
        if expand_pauli_rotations {
            let expanded = prism_q::circuit::expand_pauli_rotations(&self.0);
            Ok(qasm_export::to_qasm3(&expanded)?)
        } else {
            Ok(qasm_export::to_qasm3(&self.0)?)
        }
    }

    /// Text wire diagram, folded at `fold_width` columns. Past 64 qubits or
    /// 500 moments it returns `summary()` instead.
    #[pyo3(signature = (
        *,
        fold_width = TextOptions::default().fold_width,
        show_idle_wires = true,
        show_barriers = true,
        max_qubits = None,
        max_moments = None,
    ))]
    fn draw(
        &self,
        fold_width: usize,
        show_idle_wires: bool,
        show_barriers: bool,
        max_qubits: Option<usize>,
        max_moments: Option<usize>,
    ) -> String {
        self.0.draw(&TextOptions {
            fold_width,
            show_idle_wires,
            show_barriers,
            max_qubits,
            max_moments,
        })
    }

    /// Gate-density heatmap of qubits by moments as text, bucketed to fit
    /// `fold_width` columns.
    #[pyo3(signature = (
        *,
        fold_width = TextOptions::default().fold_width,
        show_idle_wires = true,
        show_barriers = true,
        max_qubits = None,
        max_moments = None,
    ))]
    fn heatmap(
        &self,
        fold_width: usize,
        show_idle_wires: bool,
        show_barriers: bool,
        max_qubits: Option<usize>,
        max_moments: Option<usize>,
    ) -> String {
        self.0.heatmap(&TextOptions {
            fold_width,
            show_idle_wires,
            show_barriers,
            max_qubits,
            max_moments,
        })
    }

    /// Gate counts, connectivity, and depth profile as text.
    fn summary(&self) -> String {
        self.0.summary()
    }

    /// Self-contained SVG wire diagram. Lengths are SVG user units and
    /// `font_size` is in pixels. `ellipsis` as `(first, last)` draws only those
    /// leading and trailing moments when the circuit does not fit.
    #[pyo3(signature = (
        *,
        dark_mode = false,
        auto_theme = false,
        animate = false,
        compact = false,
        show_legend = false,
        show_stats_header = false,
        show_topology = false,
        show_idle_wires = true,
        show_barriers = true,
        max_qubits = None,
        max_moments = None,
        ellipsis = None,
        wire_spacing = SvgOptions::default().wire_spacing,
        moment_width = SvgOptions::default().moment_width,
        gate_height = SvgOptions::default().gate_height,
        gate_min_width = SvgOptions::default().gate_min_width,
        font_size = SvgOptions::default().font_size,
        control_radius = SvgOptions::default().control_radius,
        padding = (
            SvgOptions::default().padding_left,
            SvgOptions::default().padding_top,
            SvgOptions::default().padding_right,
            SvgOptions::default().padding_bottom,
        ),
    ))]
    #[allow(clippy::too_many_arguments)]
    fn to_svg(
        &self,
        dark_mode: bool,
        auto_theme: bool,
        animate: bool,
        compact: bool,
        show_legend: bool,
        show_stats_header: bool,
        show_topology: bool,
        show_idle_wires: bool,
        show_barriers: bool,
        max_qubits: Option<usize>,
        max_moments: Option<usize>,
        ellipsis: Option<(usize, usize)>,
        wire_spacing: f64,
        moment_width: f64,
        gate_height: f64,
        gate_min_width: f64,
        font_size: f64,
        control_radius: f64,
        padding: (f64, f64, f64, f64),
    ) -> String {
        self.0.to_svg(&SvgOptions {
            dark_mode,
            auto_theme,
            animate,
            compact,
            show_legend,
            show_stats_header,
            show_topology,
            show_idle_wires,
            show_barriers,
            max_qubits,
            max_moments,
            ellipsis_mode: ellipsis,
            wire_spacing,
            moment_width,
            gate_height,
            gate_min_width,
            font_size,
            control_radius,
            padding_left: padding.0,
            padding_top: padding.1,
            padding_right: padding.2,
            padding_bottom: padding.3,
        })
    }

    /// Gate-density heatmap as self-contained SVG, with marginal activity bars
    /// and a color legend.
    #[pyo3(signature = (*, dark_mode = false, auto_theme = false))]
    fn to_svg_heatmap(&self, dark_mode: bool, auto_theme: bool) -> String {
        self.0.to_svg_heatmap(&SvgOptions {
            dark_mode,
            auto_theme,
            ..SvgOptions::default()
        })
    }

    /// Jupyter rich display: a static diagram following the page theme, cut to
    /// 64 wires and 200 moments.
    fn _repr_svg_(&self) -> String {
        self.0.to_svg(&SvgOptions {
            auto_theme: true,
            animate: false,
            max_qubits: Some(REPR_MAX_QUBITS),
            max_moments: Some(REPR_MAX_MOMENTS),
            ..SvgOptions::default()
        })
    }

    /// Return a new circuit with `other`'s instructions appended after this one's.
    fn compose(&self, other: &PyCircuit) -> PyPrismResult<PyCircuit> {
        Ok(PyCircuit(self.0.compose(&other.0)?))
    }

    /// Return the unitary adjoint of this circuit (reversed instruction order,
    /// each gate inverted).
    fn inverse(&self) -> PyPrismResult<PyCircuit> {
        Ok(PyCircuit(self.0.inverse()?))
    }

    /// Run budgeted ZX phase teleportation to cancel or merge non-Clifford rotations.
    #[pyo3(signature = (*, max_ops=None, max_millis=None, angle_tolerance=None))]
    fn zx_phase_teleport(
        &self,
        max_ops: Option<usize>,
        max_millis: Option<u64>,
        angle_tolerance: Option<f64>,
    ) -> PyPrismResult<(PyCircuit, PyZxTeleportReport)> {
        let mut opts = prism_q::ZxTeleportOptions::default();
        if let Some(v) = max_ops {
            opts = opts.with_max_ops(v);
        }
        if let Some(v) = max_millis {
            opts = opts.with_max_millis(v);
        }
        if let Some(v) = angle_tolerance {
            opts = opts.with_angle_tolerance(v);
        }
        let (circuit, report) = self.0.zx_phase_teleport(&opts)?;
        Ok((PyCircuit(circuit), PyZxTeleportReport(report)))
    }

    fn __str__(&self) -> String {
        self.0.to_string()
    }

    #[staticmethod]
    fn _from_pickle(data: &[u8]) -> PyPrismResult<Self> {
        Ok(Self(codec::decode_circuit(data)?))
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Reduced<'py>> {
        let data = codec::encode_circuit(&slf.borrow().0)?;
        reduce(slf.as_any(), data)
    }

    fn __repr__(&self) -> String {
        format!(
            "Circuit(num_qubits={}, num_classical_bits={}, gates={})",
            self.0.num_qubits,
            self.0.num_classical_bits,
            self.0.gate_count()
        )
    }
}

impl PyCircuit {
    pub fn inner(&self) -> &Circuit {
        &self.0
    }
}

/// Summary returned by `Circuit.zx_phase_teleport`.
#[pyclass(name = "ZxTeleportReport", module = "prism_q", frozen)]
#[derive(Clone)]
pub struct PyZxTeleportReport(prism_q::ZxTeleportReport);

#[pymethods]
impl PyZxTeleportReport {
    #[getter]
    fn t_count_before(&self) -> usize {
        self.0.t_count_before
    }

    #[getter]
    fn t_count_after(&self) -> usize {
        self.0.t_count_after
    }

    #[getter]
    fn non_clifford_before(&self) -> usize {
        self.0.non_clifford_before
    }

    #[getter]
    fn non_clifford_after(&self) -> usize {
        self.0.non_clifford_after
    }

    #[getter]
    fn teleports(&self) -> usize {
        self.0.teleports
    }

    #[getter]
    fn graph_ops(&self) -> usize {
        self.0.graph_ops
    }

    #[getter]
    fn budget_reached(&self) -> bool {
        self.0.budget_reached
    }

    fn __repr__(&self) -> String {
        format!(
            "ZxTeleportReport(t_count={}->{}, teleports={}, budget_reached={})",
            self.0.t_count_before, self.0.t_count_after, self.0.teleports, self.0.budget_reached
        )
    }
}
