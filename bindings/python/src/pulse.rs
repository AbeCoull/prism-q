//! Experimental `prism_q.pulse` submodule wrapping `prism_q::pulse`.
//!
//! The submodule is registered in every wheel so the Python surface stays stable;
//! without the `unstable-pulse` feature its constructors and functions raise
//! `PrismError` and `is_supported()` returns `False`.

use num_complex::Complex64;
use numpy::{PyArray1, PyArray2};
use pyo3::prelude::*;

use crate::error::PyPrismResult;
use crate::gate::PyGate;
use crate::noise::PyNoiseChannel;

#[cfg(not(feature = "unstable-pulse"))]
use crate::error::PyPrismError;
#[cfg(feature = "unstable-pulse")]
use crate::error::invalid;
#[cfg(feature = "unstable-pulse")]
use crate::numpy_util::{complex_matrix, f64_array, f64_matrix};

#[cfg(not(feature = "unstable-pulse"))]
fn unsupported() -> PyPrismError {
    PyPrismError(prism_q::PrismError::IncompatibleBackend {
        backend: "pulse".into(),
        reason: "this build was built without pulse support; rebuild the bindings with the \
                 `unstable-pulse` feature"
            .into(),
    })
}

/// Parameters of one transmon site.
#[pyclass(name = "Transmon", module = "prism_q.pulse", frozen, from_py_object)]
#[derive(Clone, Copy)]
pub struct PyTransmon {
    #[cfg(feature = "unstable-pulse")]
    inner: prism_q::pulse::Transmon,
    #[cfg(not(feature = "unstable-pulse"))]
    frequency: f64,
    #[cfg(not(feature = "unstable-pulse"))]
    anharmonicity: f64,
    #[cfg(not(feature = "unstable-pulse"))]
    levels: usize,
}

#[pymethods]
impl PyTransmon {
    #[new]
    #[pyo3(signature = (frequency, anharmonicity, levels = 3))]
    fn new(frequency: f64, anharmonicity: f64, levels: usize) -> PyPrismResult<Self> {
        #[cfg(feature = "unstable-pulse")]
        {
            Ok(Self {
                inner: prism_q::pulse::Transmon {
                    frequency,
                    anharmonicity,
                    levels,
                },
            })
        }
        #[cfg(not(feature = "unstable-pulse"))]
        {
            let _ = (frequency, anharmonicity, levels);
            Err(unsupported())
        }
    }

    #[getter]
    fn frequency(&self) -> f64 {
        #[cfg(feature = "unstable-pulse")]
        {
            self.inner.frequency
        }
        #[cfg(not(feature = "unstable-pulse"))]
        {
            self.frequency
        }
    }

    #[getter]
    fn anharmonicity(&self) -> f64 {
        #[cfg(feature = "unstable-pulse")]
        {
            self.inner.anharmonicity
        }
        #[cfg(not(feature = "unstable-pulse"))]
        {
            self.anharmonicity
        }
    }

    #[getter]
    fn levels(&self) -> usize {
        #[cfg(feature = "unstable-pulse")]
        {
            self.inner.levels
        }
        #[cfg(not(feature = "unstable-pulse"))]
        {
            self.levels
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "Transmon(frequency={}, anharmonicity={}, levels={})",
            self.frequency(),
            self.anharmonicity(),
            self.levels()
        )
    }
}

/// Coupled transmon device for pulse compilation and evolution.
#[pyclass(name = "Device", module = "prism_q.pulse", from_py_object)]
#[derive(Clone)]
pub struct PyDevice {
    #[cfg(feature = "unstable-pulse")]
    inner: prism_q::pulse::Device,
}

#[pymethods]
impl PyDevice {
    #[new]
    fn new(sites: Vec<PyTransmon>) -> PyPrismResult<Self> {
        #[cfg(feature = "unstable-pulse")]
        {
            Ok(Self {
                inner: prism_q::pulse::Device::new(sites.into_iter().map(|t| t.inner)),
            })
        }
        #[cfg(not(feature = "unstable-pulse"))]
        {
            let _ = sites;
            Err(unsupported())
        }
    }

    /// Add capacitive exchange coupling `g` (Hz) between sites `a` and `b`.
    fn couple(&self, a: usize, b: usize, g: f64) -> PyPrismResult<Self> {
        #[cfg(feature = "unstable-pulse")]
        {
            let n = self.inner.sites().len();
            if a >= n || b >= n {
                return Err(invalid(format!(
                    "coupling sites ({a}, {b}) out of range for device with {n} site(s)"
                )));
            }
            if a == b {
                return Err(invalid(format!("cannot couple site {a} to itself")));
            }
            Ok(Self {
                inner: self.inner.clone().couple(a, b, g),
            })
        }
        #[cfg(not(feature = "unstable-pulse"))]
        {
            let _ = (a, b, g);
            Err(unsupported())
        }
    }

    /// Set T1 and T2 relaxation times (seconds) on `site`.
    fn relaxation(&self, site: usize, t1: f64, t2: f64) -> PyPrismResult<Self> {
        #[cfg(feature = "unstable-pulse")]
        {
            let n = self.inner.sites().len();
            if site >= n {
                return Err(invalid(format!(
                    "site {site} out of range for device with {n} site(s)"
                )));
            }
            Ok(Self {
                inner: self.inner.clone().relaxation(site, t1, t2),
            })
        }
        #[cfg(not(feature = "unstable-pulse"))]
        {
            let _ = (site, t1, t2);
            Err(unsupported())
        }
    }

    #[getter]
    fn sites(&self) -> Vec<PyTransmon> {
        #[cfg(feature = "unstable-pulse")]
        {
            self.inner
                .sites()
                .iter()
                .copied()
                .map(|inner| PyTransmon { inner })
                .collect()
        }
        #[cfg(not(feature = "unstable-pulse"))]
        {
            unreachable!("no Device exists without the feature")
        }
    }

    #[getter]
    fn dimension(&self) -> usize {
        #[cfg(feature = "unstable-pulse")]
        {
            self.inner.dimension()
        }
        #[cfg(not(feature = "unstable-pulse"))]
        {
            unreachable!("no Device exists without the feature")
        }
    }

    fn __repr__(&self) -> String {
        #[cfg(feature = "unstable-pulse")]
        {
            format!(
                "Device(sites={}, dimension={})",
                self.inner.sites().len(),
                self.inner.dimension()
            )
        }
        #[cfg(not(feature = "unstable-pulse"))]
        {
            "Device()".to_string()
        }
    }
}

/// Complex baseband envelope of a drive pulse.
#[pyclass(name = "Envelope", module = "prism_q.pulse", frozen, from_py_object)]
#[derive(Clone)]
pub struct PyEnvelope {
    #[cfg(feature = "unstable-pulse")]
    inner: prism_q::pulse::Envelope,
}

#[pymethods]
impl PyEnvelope {
    #[staticmethod]
    fn constant(amp: f64) -> PyPrismResult<Self> {
        #[cfg(feature = "unstable-pulse")]
        {
            Ok(Self {
                inner: prism_q::pulse::Envelope::Constant { amp },
            })
        }
        #[cfg(not(feature = "unstable-pulse"))]
        {
            let _ = amp;
            Err(unsupported())
        }
    }

    #[staticmethod]
    fn gaussian(amp: f64, sigma: f64) -> PyPrismResult<Self> {
        #[cfg(feature = "unstable-pulse")]
        {
            Ok(Self {
                inner: prism_q::pulse::Envelope::Gaussian { amp, sigma },
            })
        }
        #[cfg(not(feature = "unstable-pulse"))]
        {
            let _ = (amp, sigma);
            Err(unsupported())
        }
    }

    #[staticmethod]
    fn drag(amp: f64, sigma: f64, beta: f64) -> PyPrismResult<Self> {
        #[cfg(feature = "unstable-pulse")]
        {
            Ok(Self {
                inner: prism_q::pulse::Envelope::Drag { amp, sigma, beta },
            })
        }
        #[cfg(not(feature = "unstable-pulse"))]
        {
            let _ = (amp, sigma, beta);
            Err(unsupported())
        }
    }

    #[staticmethod]
    fn gaussian_square(amp: f64, sigma: f64, width: f64) -> PyPrismResult<Self> {
        #[cfg(feature = "unstable-pulse")]
        {
            Ok(Self {
                inner: prism_q::pulse::Envelope::GaussianSquare { amp, sigma, width },
            })
        }
        #[cfg(not(feature = "unstable-pulse"))]
        {
            let _ = (amp, sigma, width);
            Err(unsupported())
        }
    }

    #[staticmethod]
    fn samples(values: Vec<Complex64>) -> PyPrismResult<Self> {
        #[cfg(feature = "unstable-pulse")]
        {
            Ok(Self {
                inner: prism_q::pulse::Envelope::Samples(values),
            })
        }
        #[cfg(not(feature = "unstable-pulse"))]
        {
            let _ = values;
            Err(unsupported())
        }
    }
}

/// Timed sequence of drive pulses and carrier updates.
#[pyclass(name = "Schedule", module = "prism_q.pulse", from_py_object)]
#[derive(Clone)]
pub struct PySchedule {
    #[cfg(feature = "unstable-pulse")]
    inner: prism_q::pulse::Schedule,
}

#[pymethods]
impl PySchedule {
    #[new]
    fn new(sample_period: f64) -> PyPrismResult<Self> {
        #[cfg(feature = "unstable-pulse")]
        {
            Ok(Self {
                inner: prism_q::pulse::Schedule::new(sample_period),
            })
        }
        #[cfg(not(feature = "unstable-pulse"))]
        {
            let _ = sample_period;
            Err(unsupported())
        }
    }

    #[getter]
    fn sample_period(&self) -> f64 {
        #[cfg(feature = "unstable-pulse")]
        {
            self.inner.sample_period()
        }
        #[cfg(not(feature = "unstable-pulse"))]
        {
            unreachable!("no Schedule exists without the feature")
        }
    }

    #[cfg_attr(not(feature = "unstable-pulse"), allow(unused_mut))]
    fn play<'py>(
        mut slf: PyRefMut<'py, Self>,
        site: usize,
        start: f64,
        duration: f64,
        envelope: &PyEnvelope,
    ) -> PyRefMut<'py, Self> {
        #[cfg(feature = "unstable-pulse")]
        {
            slf.inner
                .play(site, start, duration, envelope.inner.clone());
        }
        #[cfg(not(feature = "unstable-pulse"))]
        {
            let _ = (site, start, duration, envelope);
        }
        slf
    }

    #[cfg_attr(not(feature = "unstable-pulse"), allow(unused_mut))]
    fn set_frequency<'py>(
        mut slf: PyRefMut<'py, Self>,
        site: usize,
        at: f64,
        hz: f64,
    ) -> PyRefMut<'py, Self> {
        #[cfg(feature = "unstable-pulse")]
        {
            slf.inner.set_frequency(site, at, hz);
        }
        #[cfg(not(feature = "unstable-pulse"))]
        {
            let _ = (site, at, hz);
        }
        slf
    }

    #[cfg_attr(not(feature = "unstable-pulse"), allow(unused_mut))]
    fn shift_phase<'py>(
        mut slf: PyRefMut<'py, Self>,
        site: usize,
        at: f64,
        radians: f64,
    ) -> PyRefMut<'py, Self> {
        #[cfg(feature = "unstable-pulse")]
        {
            slf.inner.shift_phase(site, at, radians);
        }
        #[cfg(not(feature = "unstable-pulse"))]
        {
            let _ = (site, at, radians);
        }
        slf
    }
}

/// Result of compiling a pulse schedule on a device.
#[pyclass(name = "CompiledGate", module = "prism_q.pulse", frozen)]
pub struct PyCompiledGate {
    #[cfg(feature = "unstable-pulse")]
    inner: prism_q::pulse::CompiledGate,
    #[cfg(feature = "unstable-pulse")]
    levels: Vec<usize>,
    #[cfg(feature = "unstable-pulse")]
    dimension: usize,
}

#[pymethods]
impl PyCompiledGate {
    /// Full propagator in the device's mixed-radix basis, shape `(dimension, dimension)`.
    fn propagator<'py>(&self, py: Python<'py>) -> PyPrismResult<Bound<'py, PyArray2<Complex64>>> {
        #[cfg(feature = "unstable-pulse")]
        {
            complex_matrix(
                py,
                self.dimension,
                self.dimension,
                self.inner.propagator().to_vec(),
            )
        }
        #[cfg(not(feature = "unstable-pulse"))]
        {
            let _ = py;
            Err(unsupported())
        }
    }

    /// Computational-subspace block, shape `(2^sites, 2^sites)` in `Gate.unitary` order.
    fn subspace<'py>(&self, py: Python<'py>) -> PyPrismResult<Bound<'py, PyArray2<Complex64>>> {
        #[cfg(feature = "unstable-pulse")]
        {
            let dim = 1usize << self.levels.len();
            complex_matrix(py, dim, dim, self.inner.subspace().to_vec())
        }
        #[cfg(not(feature = "unstable-pulse"))]
        {
            let _ = py;
            Err(unsupported())
        }
    }

    /// Nearest unitary (polar factor) to `subspace`, shape `(2^sites, 2^sites)`.
    fn unitary<'py>(&self, py: Python<'py>) -> PyPrismResult<Bound<'py, PyArray2<Complex64>>> {
        #[cfg(feature = "unstable-pulse")]
        {
            let dim = 1usize << self.levels.len();
            complex_matrix(py, dim, dim, self.inner.unitary())
        }
        #[cfg(not(feature = "unstable-pulse"))]
        {
            let _ = py;
            Err(unsupported())
        }
    }

    /// Per-site leakage array of shape `(sites, 2)` for `[from |0>, from |1>]`.
    fn leakage<'py>(&self, py: Python<'py>) -> PyPrismResult<Bound<'py, PyArray2<f64>>> {
        #[cfg(feature = "unstable-pulse")]
        {
            let rows = self.inner.leakage();
            let flat: Vec<f64> = rows.iter().flat_map(|pair| pair.iter().copied()).collect();
            f64_matrix(py, rows.len(), 2, flat)
        }
        #[cfg(not(feature = "unstable-pulse"))]
        {
            let _ = py;
            Err(unsupported())
        }
    }

    /// Total leakage out of the computational subspace from the product level `levels`.
    fn leakage_from(&self, levels: Vec<usize>) -> PyPrismResult<f64> {
        #[cfg(feature = "unstable-pulse")]
        {
            if levels.len() != self.levels.len() {
                return Err(invalid(format!(
                    "expected {} level(s), got {}",
                    self.levels.len(),
                    levels.len()
                )));
            }
            for (site, (&level, &max_levels)) in levels.iter().zip(&self.levels).enumerate() {
                if level >= max_levels {
                    return Err(invalid(format!(
                        "level {level} out of range for site {site} ({max_levels} levels)"
                    )));
                }
            }
            Ok(self.inner.leakage_from(&levels))
        }
        #[cfg(not(feature = "unstable-pulse"))]
        {
            let _ = levels;
            Err(unsupported())
        }
    }

    /// Average gate fidelity against `ideal`.
    fn average_fidelity(&self, ideal: &PyGate) -> PyPrismResult<f64> {
        #[cfg(feature = "unstable-pulse")]
        {
            let sites = self.levels.len();
            let gate = ideal.inner();
            if gate.num_qubits() != sites {
                return Err(invalid(format!(
                    "ideal gate acts on {} qubit(s), expected {sites}",
                    gate.num_qubits()
                )));
            }
            if sites == 3 && !matches!(gate, prism_q::Gate::Unitary(_) | prism_q::Gate::Mcu(_)) {
                return Err(invalid(format!(
                    "3-site average_fidelity requires Gate.unitary or a multi-controlled gate, got `{}`",
                    gate.name()
                )));
            }
            Ok(self.inner.average_fidelity(gate))
        }
        #[cfg(not(feature = "unstable-pulse"))]
        {
            let _ = ideal;
            Err(unsupported())
        }
    }

    /// Kraus error channel following `ideal` (1 or 2 sites).
    fn error_after(&self, ideal: &PyGate) -> PyPrismResult<PyNoiseChannel> {
        #[cfg(feature = "unstable-pulse")]
        {
            let sites = self.levels.len();
            let gate = ideal.inner();
            if sites > 2 {
                return Err(invalid(format!(
                    "error_after supports 1 or 2 sites, got {sites}"
                )));
            }
            if gate.num_qubits() != sites {
                return Err(invalid(format!(
                    "ideal gate acts on {} qubit(s), expected {sites}",
                    gate.num_qubits()
                )));
            }
            Ok(PyNoiseChannel(self.inner.error_after(gate)))
        }
        #[cfg(not(feature = "unstable-pulse"))]
        {
            let _ = ideal;
            Err(unsupported())
        }
    }

    /// Pauli-twirled error rates following `ideal` (3 rates for 1 site, 15 for 2 sites).
    fn pauli_rates<'py>(
        &self,
        py: Python<'py>,
        ideal: &PyGate,
    ) -> PyPrismResult<Bound<'py, PyArray1<f64>>> {
        #[cfg(feature = "unstable-pulse")]
        {
            let sites = self.levels.len();
            let gate = ideal.inner();
            if sites > 2 {
                return Err(invalid(format!(
                    "pauli_rates supports 1 or 2 sites, got {sites}"
                )));
            }
            if gate.num_qubits() != sites {
                return Err(invalid(format!(
                    "ideal gate acts on {} qubit(s), expected {sites}",
                    gate.num_qubits()
                )));
            }
            Ok(f64_array(py, self.inner.pauli_rates(gate)))
        }
        #[cfg(not(feature = "unstable-pulse"))]
        {
            let _ = (py, ideal);
            Err(unsupported())
        }
    }
}

/// Whether this build includes the `unstable-pulse` feature.
#[pyfunction]
fn is_supported() -> bool {
    cfg!(feature = "unstable-pulse")
}

/// Compile `schedule` on `device` into a [`CompiledGate`].
#[pyfunction]
#[pyo3(signature = (device, schedule, substeps = 4))]
fn compile(
    py: Python<'_>,
    device: &PyDevice,
    schedule: &PySchedule,
    substeps: usize,
) -> PyPrismResult<PyCompiledGate> {
    #[cfg(feature = "unstable-pulse")]
    {
        let dev = device.inner.clone();
        let sched = schedule.inner.clone();
        let levels: Vec<usize> = dev.sites().iter().map(|t| t.levels).collect();
        let dimension = dev.dimension();
        let compiled = py
            .detach(|| prism_q::pulse::compile(&dev, &sched, substeps))
            .map_err(|err| invalid(err.to_string()))?;
        Ok(PyCompiledGate {
            inner: compiled,
            levels,
            dimension,
        })
    }
    #[cfg(not(feature = "unstable-pulse"))]
    {
        let _ = (py, device, schedule, substeps);
        Err(unsupported())
    }
}

/// Evolve `initial` through `schedule` on `device`, returning level populations
/// of shape `(samples, device.dimension)`.
#[pyfunction]
#[pyo3(signature = (device, schedule, initial, substeps = 4))]
fn evolve<'py>(
    py: Python<'py>,
    device: &PyDevice,
    schedule: &PySchedule,
    initial: Vec<Complex64>,
    substeps: usize,
) -> PyPrismResult<Bound<'py, PyArray2<f64>>> {
    #[cfg(feature = "unstable-pulse")]
    {
        let dev = device.inner.clone();
        let sched = schedule.inner.clone();
        let dim = dev.dimension();
        if initial.len() != dim {
            return Err(invalid(format!(
                "initial state has length {}, expected device dimension {dim}",
                initial.len()
            )));
        }
        let rows = py
            .detach(|| prism_q::pulse::evolve(&dev, &sched, &initial, substeps))
            .map_err(|err| invalid(err.to_string()))?;
        let n_rows = rows.len();
        let flat: Vec<f64> = rows.into_iter().flatten().collect();
        f64_matrix(py, n_rows, dim, flat)
    }
    #[cfg(not(feature = "unstable-pulse"))]
    {
        let _ = (py, device, schedule, initial, substeps);
        Err(unsupported())
    }
}

pub fn register_pulse(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(parent.py(), "pulse")?;
    #[cfg(feature = "unstable-pulse")]
    m.add("MAX_DIMENSION", prism_q::pulse::MAX_DIMENSION)?;
    #[cfg(not(feature = "unstable-pulse"))]
    m.add("MAX_DIMENSION", 4096usize)?;
    m.add_class::<PyTransmon>()?;
    m.add_class::<PyDevice>()?;
    m.add_class::<PyEnvelope>()?;
    m.add_class::<PySchedule>()?;
    m.add_class::<PyCompiledGate>()?;
    m.add_function(wrap_pyfunction!(is_supported, &m)?)?;
    m.add_function(wrap_pyfunction!(compile, &m)?)?;
    m.add_function(wrap_pyfunction!(evolve, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
