//! QEC decoder and multilevel splitting Python bindings.

use numpy::{PyArray2, PyReadonlyArray2};
use prism_q::{
    BpMethod, BpOsdDecoder, BpOsdOptions, MatchingDecoder, OsdMethod, PrismError,
    SplittingEstimate, SplittingLevel, SplittingOptions, TesseractDecodeReport, TesseractDecoder,
    TesseractFallback, TesseractOptions, UnionFindDecoder,
};
use pyo3::prelude::*;

use crate::error::PyPrismResult;

use super::results::*;
use super::*;

macro_rules! impl_py_decoder_methods {
    ($ty:ty, $py_name:literal, { $($extra:tt)* }) => {
        #[pymethods]
        impl $ty {
            $($extra)*

            #[getter]
            fn num_detectors(&self) -> usize {
                self.inner.num_detectors()
            }

            #[getter]
            fn num_observables(&self) -> usize {
                self.inner.num_observables()
            }

            /// Decode a `(shots, num_detectors)` bool array of detector samples into
            /// a `(shots, num_observables)` bool array of predicted observable flips.
            fn decode<'py>(
                &self,
                py: Python<'py>,
                detectors: PyReadonlyArray2<'py, bool>,
            ) -> PyPrismResult<Bound<'py, PyArray2<bool>>> {
                let packed = pack_bool_rows(&detectors)?;
                let decoded = py.detach(|| self.inner.decode_packed(&packed))?;
                packed_to_2d(py, &decoded)
            }

            /// Decode detector rows in the `QecSampleResult.packed_detectors()` layout
            /// into predicted observable flips in the same layout.
            fn decode_packed<'py>(
                &self,
                py: Python<'py>,
                detectors: &Bound<'py, PyAny>,
            ) -> PyPrismResult<Bound<'py, PyArray2<u8>>> {
                let packed = pack_rows(detectors, self.inner.num_detectors(), "detectors")?;
                let decoded = py.detach(|| self.inner.decode_packed(&packed))?;
                packed_to_bytes(py, &decoded)
            }

            /// Fraction of shots whose predicted flips differ from `observables` in any
            /// observable. Both arrays are bool rows, or both are packed in the
            /// `packed_detectors()` layout.
            fn logical_error_rate<'py>(
                &self,
                py: Python<'py>,
                detectors: &Bound<'py, PyAny>,
                observables: &Bound<'py, PyAny>,
            ) -> PyPrismResult<f64> {
                let detectors = pack_rows(detectors, self.inner.num_detectors(), "detectors")?;
                let observables = pack_rows(observables, self.inner.num_observables(), "observables")?;
                Ok(py.detach(|| self.inner.logical_error_rate(&detectors, &observables))?)
            }

            /// Estimate the logical error rate under `model` via Bravyi-Vargo
            /// multilevel splitting.
            #[pyo3(signature = (model, options = None))]
            fn estimate_logical_error_rate_splitting(
                &self,
                py: Python<'_>,
                model: &PyDetectorErrorModel,
                options: Option<PySplittingOptions>,
            ) -> PyPrismResult<PySplittingEstimate> {
                let options = options.map_or_else(SplittingOptions::default, |o| o.0);
                let estimate = py.detach(|| {
                    self.inner
                        .estimate_logical_error_rate_splitting(&model.inner, &options)
                })?;
                Ok(PySplittingEstimate { inner: estimate })
            }

            fn __repr__(&self) -> String {
                format!(
                    concat!($py_name, "(detectors={}, observables={})"),
                    self.inner.num_detectors(),
                    self.inner.num_observables()
                )
            }
        }
    };
}

macro_rules! impl_py_heralded_decoder_methods {
    ($ty:ty, $py_name:literal, { $($extra:tt)* }) => {
        impl_py_decoder_methods!($ty, $py_name, {
            $($extra)*

            #[getter]
            fn num_heralds(&self) -> usize {
                self.inner.num_heralds()
            }

            /// Decode `(shots, num_detectors)` bool detector samples using per-shot
            /// `(shots, num_heralds)` bool heralds.
            fn decode_heralded<'py>(
                &self,
                py: Python<'py>,
                detectors: PyReadonlyArray2<'py, bool>,
                heralds: PyReadonlyArray2<'py, bool>,
            ) -> PyPrismResult<Bound<'py, PyArray2<bool>>> {
                let dets = pack_bool_rows(&detectors)?;
                let hers = pack_bool_rows(&heralds)?;
                let decoded = py.detach(|| self.inner.decode_packed_heralded(&dets, &hers))?;
                packed_to_2d(py, &decoded)
            }

            /// Decode packed detector and herald rows into packed predicted observable flips.
            fn decode_packed_heralded<'py>(
                &self,
                py: Python<'py>,
                detectors: &Bound<'py, PyAny>,
                heralds: &Bound<'py, PyAny>,
            ) -> PyPrismResult<Bound<'py, PyArray2<u8>>> {
                let dets = pack_rows(detectors, self.inner.num_detectors(), "detectors")?;
                let hers = pack_rows(heralds, self.inner.num_heralds(), "heralds")?;
                let decoded = py.detach(|| self.inner.decode_packed_heralded(&dets, &hers))?;
                packed_to_bytes(py, &decoded)
            }

            /// Fraction of shots whose herald-aware predicted flips differ from `observables`.
            fn logical_error_rate_heralded<'py>(
                &self,
                py: Python<'py>,
                detectors: &Bound<'py, PyAny>,
                heralds: &Bound<'py, PyAny>,
                observables: &Bound<'py, PyAny>,
            ) -> PyPrismResult<f64> {
                let dets = pack_rows(detectors, self.inner.num_detectors(), "detectors")?;
                let hers = pack_rows(heralds, self.inner.num_heralds(), "heralds")?;
                let obs = pack_rows(observables, self.inner.num_observables(), "observables")?;
                Ok(py.detach(|| self.inner.logical_error_rate_heralded(&dets, &hers, &obs))?)
            }
        });
    };
}

/// Union-find decoder over a graphlike detector error model: predicts
/// observable flips from detector samples.
#[pyclass(name = "UnionFindDecoder", module = "prism_q", frozen)]
pub struct PyUnionFindDecoder {
    inner: UnionFindDecoder,
}

impl_py_heralded_decoder_methods!(PyUnionFindDecoder, "UnionFindDecoder", {
    /// Compile a decoder from a graphlike model (at most two detectors per
    /// mechanism; apply `decompose_graphlike` first when needed).
    #[new]
    fn new(model: &PyDetectorErrorModel) -> PyPrismResult<Self> {
        Ok(Self {
            inner: UnionFindDecoder::from_model(&model.inner)?,
        })
    }

    /// Compile a herald-aware union-find decoder from a graphlike `HeraldedDem`.
    #[staticmethod]
    fn from_heralded_model(dem: &PyHeraldedDem) -> PyPrismResult<Self> {
        Ok(Self {
            inner: UnionFindDecoder::from_heralded_model(&dem.inner)?,
        })
    }
});

/// Exact minimum-weight perfect matching decoder over a graphlike detector
/// error model: predicts observable flips from detector samples.
#[pyclass(name = "MatchingDecoder", module = "prism_q", frozen)]
pub struct PyMatchingDecoder {
    pub(super) inner: MatchingDecoder,
}

impl_py_heralded_decoder_methods!(PyMatchingDecoder, "MatchingDecoder", {
    /// Compile a decoder from a graphlike model (at most two detectors per
    /// mechanism; apply `decompose_graphlike` first when needed).
    #[new]
    fn new(model: &PyDetectorErrorModel) -> PyPrismResult<Self> {
        Ok(Self {
            inner: MatchingDecoder::from_model(&model.inner)?,
        })
    }

    /// Compile a herald-aware MWPM decoder from a graphlike `HeraldedDem`.
    #[staticmethod]
    fn from_heralded_model(dem: &PyHeraldedDem) -> PyPrismResult<Self> {
        Ok(Self {
            inner: MatchingDecoder::from_heralded_model(&dem.inner)?,
        })
    }
});

pub(super) fn parse_bp_osd_options(
    max_iterations: usize,
    bp_method: &str,
    min_sum_scaling: f64,
    osd_method: &str,
    osd_order: usize,
) -> PyPrismResult<BpOsdOptions> {
    let bp_method = match bp_method {
        "min_sum" => BpMethod::MinSum {
            scaling: min_sum_scaling,
        },
        "product_sum" => BpMethod::ProductSum,
        other => {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "unknown bp_method `{other}`; expected `min_sum` or `product_sum`"
                ),
            }
            .into());
        }
    };
    let osd_method = match osd_method {
        "osd0" => OsdMethod::Zero,
        "cs" => OsdMethod::CombinationSweep { order: osd_order },
        "exhaustive" => OsdMethod::Exhaustive { order: osd_order },
        other => {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "unknown osd_method `{other}`; expected `osd0`, `cs`, or `exhaustive`"
                ),
            }
            .into());
        }
    };
    Ok(BpOsdOptions {
        max_iterations,
        bp_method,
        osd_method,
    })
}

/// Belief propagation with ordered-statistics post-processing over any
/// detector error model, hypergraph mechanisms included.
#[pyclass(name = "BpOsdDecoder", module = "prism_q", frozen)]
pub struct PyBpOsdDecoder {
    inner: BpOsdDecoder,
}

impl_py_heralded_decoder_methods!(PyBpOsdDecoder, "BpOsdDecoder", {
    /// Compile a decoder. `bp_method` is `"min_sum"` (messages scaled by
    /// `min_sum_scaling`) or `"product_sum"`; `osd_method` is `"osd0"`,
    /// `"cs"` (combination sweep), or `"exhaustive"`, searching `osd_order`
    /// free columns.
    #[new]
    #[pyo3(signature = (
        model,
        *,
        max_iterations = 30,
        bp_method = "min_sum",
        min_sum_scaling = 0.625,
        osd_method = "cs",
        osd_order = 7,
        localized_statistics = false,
        relay_legs = 0,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        model: &PyDetectorErrorModel,
        max_iterations: usize,
        bp_method: &str,
        min_sum_scaling: f64,
        osd_method: &str,
        osd_order: usize,
        localized_statistics: bool,
        relay_legs: usize,
    ) -> PyPrismResult<Self> {
        let options = parse_bp_osd_options(
            max_iterations,
            bp_method,
            min_sum_scaling,
            osd_method,
            osd_order,
        )?;
        Ok(Self {
            inner: BpOsdDecoder::with_options(&model.inner, options)?
                .with_localized_statistics(localized_statistics)
                .with_relay_legs(relay_legs),
        })
    }

    /// Compile a herald-aware BP+OSD (or BP+LSD) decoder from a `HeraldedDem`.
    #[staticmethod]
    #[pyo3(signature = (
        dem,
        *,
        max_iterations = 30,
        bp_method = "min_sum",
        min_sum_scaling = 0.625,
        osd_method = "cs",
        osd_order = 7,
        localized_statistics = false,
        relay_legs = 0,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn from_heralded_model(
        dem: &PyHeraldedDem,
        max_iterations: usize,
        bp_method: &str,
        min_sum_scaling: f64,
        osd_method: &str,
        osd_order: usize,
        localized_statistics: bool,
        relay_legs: usize,
    ) -> PyPrismResult<Self> {
        let options = parse_bp_osd_options(
            max_iterations,
            bp_method,
            min_sum_scaling,
            osd_method,
            osd_order,
        )?;
        Ok(Self {
            inner: BpOsdDecoder::with_heralded_options(&dem.inner, options)?
                .with_localized_statistics(localized_statistics)
                .with_relay_legs(relay_legs),
        })
    }

    #[getter]
    fn localized_statistics(&self) -> bool {
        self.inner.localized_statistics()
    }

    #[getter]
    fn relay_legs(&self) -> usize {
        self.inner.relay_legs()
    }
});

/// Batch decode output and search diagnostics returned by
/// `TesseractDecoder.decode_detailed`.
#[pyclass(name = "TesseractDecodeReport", module = "prism_q", frozen)]
pub struct PyTesseractDecodeReport {
    inner: TesseractDecodeReport,
}

#[pymethods]
impl PyTesseractDecodeReport {
    /// Predicted observable flips as a `(shots, num_observables)` bool array.
    #[getter]
    fn predictions<'py>(&self, py: Python<'py>) -> PyPrismResult<Bound<'py, PyArray2<bool>>> {
        packed_to_2d(py, &self.inner.predictions)
    }

    /// Predicted observable flips in the `QecSampleResult.packed_observables()` layout.
    fn packed_predictions<'py>(&self, py: Python<'py>) -> PyPrismResult<Bound<'py, PyArray2<u8>>> {
        packed_to_bytes(py, &self.inner.predictions)
    }

    #[getter]
    fn low_confidence_count(&self) -> usize {
        self.inner.low_confidence_count
    }

    #[getter]
    fn fallback_count(&self) -> usize {
        self.inner.fallback_count
    }

    #[getter]
    fn total_node_expansions(&self) -> usize {
        self.inner.total_node_expansions
    }

    fn __repr__(&self) -> String {
        format!(
            "TesseractDecodeReport(shots={}, low_confidence_count={}, fallback_count={}, \
             total_node_expansions={})",
            self.inner.predictions.num_shots(),
            self.inner.low_confidence_count,
            self.inner.fallback_count,
            self.inner.total_node_expansions
        )
    }
}

/// A* shortest-path maximum-likelihood hypergraph decoder (Tesseract) over any
/// detector error model, hypergraph mechanisms included.
#[pyclass(name = "TesseractDecoder", module = "prism_q", frozen)]
pub struct PyTesseractDecoder {
    inner: TesseractDecoder,
}

impl_py_decoder_methods!(PyTesseractDecoder, "TesseractDecoder", {
    /// Compile a Tesseract decoder. `fallback` is `"none"`, `"bposd"`, or `"bplsd"`.
    #[new]
    #[pyo3(signature = (
        model,
        *,
        det_beam = Some(10),
        pqlimit = Some(50_000),
        no_revisit_dets = true,
        num_det_orders = 1,
        fallback = "none",
    ))]
    fn new(
        model: &PyDetectorErrorModel,
        det_beam: Option<usize>,
        pqlimit: Option<usize>,
        no_revisit_dets: bool,
        num_det_orders: usize,
        fallback: &str,
    ) -> PyPrismResult<Self> {
        let fallback = match fallback {
            "none" => TesseractFallback::None,
            "bposd" => TesseractFallback::BpOsd(BpOsdOptions::default()),
            "bplsd" => TesseractFallback::BpLsd(BpOsdOptions::default()),
            other => {
                return Err(PrismError::InvalidParameter {
                    message: format!(
                        "unknown fallback `{other}`; expected `none`, `bposd`, or `bplsd`"
                    ),
                }
                .into());
            }
        };
        let options = TesseractOptions {
            det_beam,
            pqlimit,
            no_revisit_dets,
            num_det_orders,
            fallback,
        };
        Ok(Self {
            inner: TesseractDecoder::with_options(&model.inner, options)?,
        })
    }

    #[getter]
    fn det_beam(&self) -> Option<usize> {
        self.inner.options().det_beam
    }

    #[getter]
    fn pqlimit(&self) -> Option<usize> {
        self.inner.options().pqlimit
    }

    #[getter]
    fn no_revisit_dets(&self) -> bool {
        self.inner.options().no_revisit_dets
    }

    #[getter]
    fn num_det_orders(&self) -> usize {
        self.inner.options().num_det_orders
    }

    /// Decode bool or packed detector rows and return a `TesseractDecodeReport`
    /// with predictions and search diagnostics.
    fn decode_detailed<'py>(
        &self,
        py: Python<'py>,
        detectors: &Bound<'py, PyAny>,
    ) -> PyPrismResult<PyTesseractDecodeReport> {
        let packed = pack_rows(detectors, self.inner.num_detectors(), "detectors")?;
        let report = py.detach(|| self.inner.decode_batch_detailed(&packed))?;
        Ok(PyTesseractDecodeReport { inner: report })
    }
});

/// Configuration for Bravyi-Vargo Metropolis-Hastings multilevel splitting.
#[pyclass(
    name = "SplittingOptions",
    module = "prism_q",
    frozen,
    eq,
    from_py_object
)]
#[derive(Clone, Copy, PartialEq)]
pub struct PySplittingOptions(SplittingOptions);

#[pymethods]
impl PySplittingOptions {
    #[new]
    #[pyo3(signature = (
        seed = 42,
        top_level_shots = 8_000,
        num_walkers = 8,
        burn_steps = 1_500,
        sample_steps = 4_000,
        thin = 10,
        initial_scale = None,
    ))]
    fn new(
        seed: u64,
        top_level_shots: usize,
        num_walkers: usize,
        burn_steps: usize,
        sample_steps: usize,
        thin: usize,
        initial_scale: Option<f64>,
    ) -> Self {
        Self(SplittingOptions {
            seed,
            top_level_shots,
            num_walkers,
            burn_steps,
            sample_steps,
            thin,
            initial_scale,
        })
    }

    #[getter]
    fn seed(&self) -> u64 {
        self.0.seed
    }
    #[getter]
    fn top_level_shots(&self) -> usize {
        self.0.top_level_shots
    }
    #[getter]
    fn num_walkers(&self) -> usize {
        self.0.num_walkers
    }
    #[getter]
    fn burn_steps(&self) -> usize {
        self.0.burn_steps
    }
    #[getter]
    fn sample_steps(&self) -> usize {
        self.0.sample_steps
    }
    #[getter]
    fn thin(&self) -> usize {
        self.0.thin
    }
    #[getter]
    fn initial_scale(&self) -> Option<f64> {
        self.0.initial_scale
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.0)
    }
}

/// Summary of one noise-scale level in a multilevel splitting ladder.
#[pyclass(
    name = "SplittingLevel",
    module = "prism_q",
    frozen,
    eq,
    from_py_object
)]
#[derive(Clone, Copy, PartialEq)]
pub struct PySplittingLevel(SplittingLevel);

#[pymethods]
impl PySplittingLevel {
    #[getter]
    fn scale(&self) -> f64 {
        self.0.scale
    }
    #[getter]
    fn ratio(&self) -> f64 {
        self.0.ratio
    }
    #[getter]
    fn cumulative_rate(&self) -> f64 {
        self.0.cumulative_rate
    }
    #[getter]
    fn mean_weight(&self) -> f64 {
        self.0.mean_weight
    }
    #[getter]
    fn acceptance_rate(&self) -> f64 {
        self.0.acceptance_rate
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.0)
    }
}

/// Logical error rate estimate produced by multilevel splitting.
#[pyclass(name = "SplittingEstimate", module = "prism_q", frozen, eq)]
#[derive(PartialEq)]
pub struct PySplittingEstimate {
    inner: SplittingEstimate,
}

#[pymethods]
impl PySplittingEstimate {
    #[getter]
    fn logical_error_rate(&self) -> f64 {
        self.inner.logical_error_rate
    }
    #[getter]
    fn log10_error_rate(&self) -> f64 {
        self.inner.log10_error_rate
    }
    #[getter]
    fn standard_error(&self) -> f64 {
        self.inner.standard_error
    }
    #[getter]
    fn relative_error(&self) -> f64 {
        self.inner.relative_error
    }
    #[getter]
    fn total_decoder_calls(&self) -> usize {
        self.inner.total_decoder_calls
    }
    #[getter]
    fn levels(&self) -> Vec<PySplittingLevel> {
        self.inner
            .levels
            .iter()
            .copied()
            .map(PySplittingLevel)
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "SplittingEstimate(logical_error_rate={:.6e}, log10_error_rate={:.3}, \
             relative_error={:.4}, levels={}, total_decoder_calls={})",
            self.inner.logical_error_rate,
            self.inner.log10_error_rate,
            self.inner.relative_error,
            self.inner.levels.len(),
            self.inner.total_decoder_calls
        )
    }
}
