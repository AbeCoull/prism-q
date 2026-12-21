//! Parameter, observable, gradient, expectation result, and metadata pickle codecs.

use std::fmt::Debug;

use prism_q::{
    BondReport, Circuit, Engine, Exactness, Instruction, Parameters, PauliObservable, PauliTerm,
    Placement, ResolvedBackend, RouteRule, RunMetadata,
};
use smallvec::SmallVec;

use crate::error::{PyPrismResult, invalid};

use super::*;

pub(crate) fn encode_parameters(params: &Parameters, pin: Option<&Pin>) -> PyPrismResult<Vec<u8>> {
    let mut w = Writer::new(Kind::Parameters);
    w.usize(params.num_slots());
    w.usize(params.links().len());
    for link in params.links() {
        w.usize(link.instruction);
        w.usize(link.slot);
    }
    let named = params.num_slots() > 0 && params.name_of(0).is_some();
    w.bool(named);
    if named {
        for slot in 0..params.num_slots() {
            w.str(params.name_of(slot).unwrap_or_default());
        }
    }
    match pin {
        Some(pin) => {
            w.bool(true);
            w.usize(pin.len());
            for (gate, targets) in pin {
                w.usizes(targets);
                write_gate(&mut w, gate)?;
            }
        }
        None => w.bool(false),
    }
    let affine = params
        .links()
        .iter()
        .any(|link| link.scale != 1.0 || link.offset != 0.0);
    if affine {
        w.bool(true);
        for link in params.links() {
            w.f64(link.scale);
            w.f64(link.offset);
        }
    }
    Ok(w.finish())
}

pub(crate) fn decode_parameters(data: &[u8]) -> PyPrismResult<(Parameters, Option<Pin>)> {
    let mut r = Reader::new(data, Kind::Parameters)?;
    let num_slots = r.usize()?;
    let num_links = r.len(16)?;
    let mut links = Vec::with_capacity(num_links);
    for _ in 0..num_links {
        let (instruction, slot) = (r.usize()?, r.usize()?);
        if slot >= num_slots {
            return Err(invalid(
                "pickle payload links a slot past the declared count",
            ));
        }
        links.push(prism_q::ParamLink::new(instruction, slot));
    }
    let names = if r.bool()? {
        Some(
            (0..num_slots)
                .map(|_| r.str())
                .collect::<PyPrismResult<Vec<_>>>()?,
        )
    } else {
        None
    };
    let pin = if r.bool()? {
        let len = r.len(9)?;
        let mut pin = Vec::with_capacity(len);
        for _ in 0..len {
            let targets = r.usizes()?;
            let gate = read_gate(&mut r, &targets)?;
            pin.push((gate, SmallVec::from_vec(targets)));
        }
        Some(pin)
    } else {
        None
    };
    if !r.at_end() && r.bool()? {
        for link in &mut links {
            link.scale = r.f64()?;
            link.offset = r.f64()?;
        }
    }
    r.finish()?;
    let params = restore_parameters(num_slots, links, names, pin.as_ref())?;
    Ok((params, pin))
}

/// Rebuild a parameter set, re-pinning the leading links against a scratch
/// circuit that holds the recorded gates at their instruction indices.
pub(crate) fn restore_parameters(
    num_slots: usize,
    links: Vec<prism_q::ParamLink>,
    names: Option<Vec<String>>,
    pin: Option<&Pin>,
) -> PyPrismResult<Parameters> {
    let pinned = pin.map_or(0, Vec::len);
    if pinned > links.len() {
        return Err(invalid("pickle payload pins more links than it holds"));
    }
    let mut params = Parameters::from_links(links[..pinned].to_vec(), num_slots);
    if let Some(names) = names {
        params = params.with_names(names);
    }
    if let Some(pin) = pin {
        let len = links[..pinned]
            .iter()
            .map(|link| link.instruction + 1)
            .max()
            .unwrap_or(0);
        let width = pin
            .iter()
            .flat_map(|(_, targets)| targets.iter().map(|&q| q + 1))
            .max()
            .unwrap_or(0);
        let mut scratch = Circuit::new(width, 0);
        scratch.instructions = vec![
            Instruction::Barrier {
                qubits: SmallVec::new()
            };
            len
        ];
        for (link, (gate, targets)) in links.iter().zip(pin) {
            scratch.instructions[link.instruction] = Instruction::Gate {
                gate: gate.clone(),
                targets: targets.clone(),
            };
        }
        params = params.pinned_to(&scratch);
    }
    for link in &links[pinned..] {
        params.link_affine(link.instruction, link.slot, link.scale, link.offset);
    }
    Ok(params)
}

/// `text_width` is the longest Pauli text the observable was built from, which
/// the canonical terms do not record.
pub(crate) fn encode_observable(observable: &PauliObservable, text_width: usize) -> Vec<u8> {
    let mut w = Writer::new(Kind::PauliObservable);
    w.usize(observable.terms().len());
    for (coefficient, factors) in observable.terms() {
        w.f64(*coefficient);
        w.usize(factors.len());
        for term in factors {
            w.usize(term.qubit);
            w.u8(axis_tag(term.axis));
        }
    }
    w.usize(text_width);
    w.finish()
}

pub(crate) fn decode_observable(data: &[u8]) -> PyPrismResult<(PauliObservable, usize)> {
    let mut r = Reader::new(data, Kind::PauliObservable)?;
    let len = r.len(16)?;
    let mut terms = Vec::with_capacity(len);
    for _ in 0..len {
        let coefficient = r.f64()?;
        let factors = r.len(9)?;
        let factors = (0..factors)
            .map(|_| Ok(PauliTerm::new(r.usize()?, axis_of(r.u8()?)?)))
            .collect::<PyPrismResult<Vec<_>>>()?;
        terms.push((coefficient, factors));
    }
    // Payloads written before the text width existed end after the terms.
    let text_width = if r.at_end() { 0 } else { r.usize()? };
    r.finish()?;
    Ok((PauliObservable::from_terms(terms)?, text_width))
}

pub(crate) fn encode_gradient(value: f64, gradient: &[f64]) -> Vec<u8> {
    let mut w = Writer::new(Kind::ExpectationGradient);
    w.f64(value);
    w.f64s(gradient);
    w.finish()
}

pub(crate) fn decode_gradient(data: &[u8]) -> PyPrismResult<(f64, Vec<f64>)> {
    let mut r = Reader::new(data, Kind::ExpectationGradient)?;
    let value = r.f64()?;
    let gradient = r.f64s()?;
    r.finish()?;
    Ok((value, gradient))
}

pub(crate) fn encode_expectation_result(
    values: &[f64],
    std_errors: Option<&[f64]>,
    metadata: &RunMetadata,
) -> PyPrismResult<Vec<u8>> {
    let mut w = Writer::new(Kind::ExpectationResult);
    w.f64s(values);
    w.bool(std_errors.is_some());
    if let Some(std_errors) = std_errors {
        w.f64s(std_errors);
    }
    write_metadata(&mut w, metadata)?;
    Ok(w.finish())
}

pub(crate) fn decode_expectation_result(
    data: &[u8],
) -> PyPrismResult<(Vec<f64>, Option<Vec<f64>>, RunMetadata)> {
    let mut r = Reader::new(data, Kind::ExpectationResult)?;
    let values = r.f64s()?;
    let std_errors = if r.bool()? { Some(r.f64s()?) } else { None };
    let metadata = read_metadata(&mut r)?;
    r.finish()?;
    Ok((values, std_errors, metadata))
}

pub(super) const BACKENDS: &[ResolvedBackend] = &[
    ResolvedBackend::ProductState,
    ResolvedBackend::Stabilizer,
    ResolvedBackend::FactoredStabilizer,
    ResolvedBackend::Sparse,
    ResolvedBackend::Mps,
    ResolvedBackend::Mpo,
    ResolvedBackend::Camps,
    ResolvedBackend::Factored,
    ResolvedBackend::TensorNetwork,
    ResolvedBackend::TensorNetworkBp,
    ResolvedBackend::Statevector,
    ResolvedBackend::RealStatevector,
    ResolvedBackend::CubicPhase,
    ResolvedBackend::OrbitQuotient,
    ResolvedBackend::DensityMatrix,
    ResolvedBackend::Distributed,
    ResolvedBackend::StabilizerRank,
    ResolvedBackend::FermionicGaussian,
    ResolvedBackend::StochasticPauli,
    ResolvedBackend::DeterministicPauli,
    ResolvedBackend::PauliPath,
    ResolvedBackend::CompiledStabilizer,
    ResolvedBackend::Decomposed,
];

pub(super) const ENGINES: &[Engine] = &[
    Engine::CompiledSampler,
    Engine::NoisyCompiledSampler,
    Engine::FrameSampler,
];

pub(super) const RULES: &[RouteRule] = &[
    RouteRule::ExplicitBackend,
    RouteRule::NoEntanglingGates,
    RouteRule::CliffordOnly,
    RouteRule::LargeCliffordBlocks,
    RouteRule::IndependentBlocks,
    RouteRule::PartialIndependence,
    RouteRule::OverStatevectorCapSparse,
    RouteRule::OverStatevectorCapMps,
    RouteRule::TemporalCliffordPrefix,
    RouteRule::CompiledCliffordSampler,
    RouteRule::CliffordRegister,
    RouteRule::TerminalStatevector,
    RouteRule::NativeSampling,
    RouteRule::PerShot,
    RouteRule::SpdExact,
    RouteRule::TensorExpectation,
    RouteRule::TensorOverMps,
    RouteRule::NoisyPauliPath,
    RouteRule::StartState,
    RouteRule::ExactMixture,
    RouteRule::DiagnosticReroute,
    RouteRule::SpdBudgetFallback,
    RouteRule::DeviceInitializationFallback,
    RouteRule::ParameterShift,
    RouteRule::PreparedBackend,
    RouteRule::RealStatevector,
    RouteRule::CubicPhaseHypergraph,
    RouteRule::OrbitSymmetry,
    RouteRule::ZxPhaseTeleport,
    RouteRule::FermionicGaussian,
    RouteRule::Default,
];

/// Write a variant by its `Debug` name, which survives reordering in the core
/// enum; [`read_named`] looks it up in the same table.
pub(super) fn write_named<T: Debug>(
    w: &mut Writer,
    what: &str,
    table: &[T],
    value: &T,
) -> PyPrismResult<()> {
    let name = format!("{value:?}");
    if !table.iter().any(|known| format!("{known:?}") == name) {
        return Err(invalid(format!(
            "this build cannot pickle the {what} {name}"
        )));
    }
    w.str(&name);
    Ok(())
}

pub(super) fn read_named<T: Debug + Copy>(
    r: &mut Reader<'_>,
    what: &str,
    table: &[T],
) -> PyPrismResult<T> {
    let name = r.str()?;
    table
        .iter()
        .copied()
        .find(|known| format!("{known:?}") == name)
        .ok_or_else(|| invalid(format!("pickle payload has unknown {what} {name:?}")))
}

pub(super) fn write_metadata(w: &mut Writer, metadata: &RunMetadata) -> PyPrismResult<()> {
    write_named(w, "route rule", RULES, &metadata.reason)?;
    write_named(w, "backend", BACKENDS, &metadata.backend)?;
    w.bool(metadata.engine.is_some());
    if let Some(engine) = &metadata.engine {
        write_named(w, "engine", ENGINES, engine)?;
    }
    match metadata.exactness {
        Exactness::Exact => w.u8(0),
        Exactness::Approximate {
            fidelity_lower_bound,
        } => {
            w.u8(1);
            w.bool(fidelity_lower_bound.is_some());
            w.f64(fidelity_lower_bound.unwrap_or(0.0));
        }
        _ => return Err(invalid("this build cannot pickle the run's exactness")),
    }
    w.u8(match metadata.placement {
        Placement::Host => 0,
        Placement::Device => 1,
        _ => return Err(invalid("this build cannot pickle the run's placement")),
    });
    w.bool(metadata.shots.is_some());
    w.usize(metadata.shots.unwrap_or(0));
    w.bool(metadata.bond.is_some());
    if let Some(bond) = metadata.bond {
        w.usize(bond.peak);
        w.usize(bond.cap);
    }
    w.usize(metadata.blocks.len());
    for block in &metadata.blocks {
        write_named(w, "backend", BACKENDS, block)?;
    }
    Ok(())
}

pub(super) fn read_metadata(r: &mut Reader<'_>) -> PyPrismResult<RunMetadata> {
    let reason = read_named(r, "route rule", RULES)?;
    let backend = read_named(r, "backend", BACKENDS)?;
    let engine = if r.bool()? {
        Some(read_named(r, "engine", ENGINES)?)
    } else {
        None
    };
    let exactness = match r.u8()? {
        0 => Exactness::Exact,
        1 => {
            let bounded = r.bool()?;
            let bound = r.f64()?;
            Exactness::Approximate {
                fidelity_lower_bound: bounded.then_some(bound),
            }
        }
        other => return Err(bad_tag("exactness", other)),
    };
    let placement = match r.u8()? {
        0 => Placement::Host,
        1 => Placement::Device,
        other => return Err(bad_tag("placement", other)),
    };
    let mut metadata = RunMetadata::new(backend, exactness, placement);
    metadata.reason = reason;
    metadata.engine = engine;
    let counted = r.bool()?;
    let shots = r.usize()?;
    metadata.shots = counted.then_some(shots);
    if r.bool()? {
        metadata.bond = Some(BondReport {
            peak: r.usize()?,
            cap: r.usize()?,
        });
    }
    let blocks = r.len(9)?;
    metadata.blocks = (0..blocks)
        .map(|_| read_named(r, "backend", BACKENDS))
        .collect::<PyPrismResult<_>>()?;
    Ok(metadata)
}
