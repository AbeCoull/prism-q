//! Gradients of expectation values, by the adjoint method and by parameter
//! shift.
//!
//! Both compute `⟨H⟩ = ⟨0|U†HU|0⟩` and `d⟨H⟩/dθ` for a Hermitian
//! `H = Σ c_k P_k`. The adjoint method ([`run_expectation_gradient`]) is exact
//! in one pair of statevectors and costs one circuit evaluation regardless of
//! the parameter count, but runs only on the statevector backend. Parameter
//! shift ([`run_expectation_gradient_shift`]) costs two evaluations per
//! trainable gate and reaches any backend with a native observable path,
//! including widths past the statevector cap.
//!
//! The differentiated circuit must be unitary (no measurement, reset, or
//! conditional) on both paths. Differentiable gates are `Rx`, `Ry`, `Rz`,
//! `Rzz`, `P`, and `PauliRot` for both: those are the `Gate` variants carrying
//! a rotation angle, so the shift rule reaches no gate the adjoint rejects.

use std::borrow::Cow;

use crate::circuit::Circuit;
use crate::circuit::fusion::MIN_QUBITS_FOR_FUSION;
use crate::circuit::parameter::{ParamLink, Parameters, angle_mut, angle_of};
use crate::circuit::prepass::cone::ObservableCone;
use crate::engines::unified_pauli::quotient::CompiledPauliQuotient;
use crate::engines::unified_pauli::{CompiledPauliGradient, gates_reaching};
use crate::error::{PrismError, Result};
use crate::limits::{Limits, ResolvedLimits};
use crate::observable::PauliObservable;
use crate::sim::prepared::PreparedCircuit;
use crate::sim::thresholds::SHIFT_DAG_MAX_TERMS;

#[cfg(feature = "distributed")]
pub(crate) use crate::engines::adjoint_gradient::expectation_gradient_distributed;
#[cfg(test)]
use crate::engines::adjoint_gradient::generator_masks;
pub use crate::engines::adjoint_gradient::{
    ExpectationGradient, ExpectationJacobian, ExpectationVjp, run_expectation_gradient,
};
pub(crate) use crate::engines::adjoint_gradient::{
    adjoint_is_real_eligible, expectation_gradient_within, expectation_jacobian_within,
    expectation_vjp_within,
};
#[cfg(feature = "gpu")]
pub(crate) use crate::engines::adjoint_gradient_gpu::{
    adjoint_gpu_required_bytes, expectation_gradient_gpu_decided, expectation_jacobian_with_gpu,
    expectation_vjp_with_gpu,
};
pub use crate::engines::prepared_adjoint::PreparedAdjoint;
pub use crate::engines::unified_pauli::{
    PauliDagAd, PauliDagGradient, PauliDagOptions, run_noisy_expectation_gradient,
};

use super::BackendKind;
use super::batch::ShiftTensorVerdict;
use super::noise::NoiseModel;
use super::unified_pauli::PauliTerm;

/// Compute `⟨H⟩` and its gradient by the parameter-shift rule, routing every
/// evaluation through automatic backend selection.
///
/// Unlike [`run_expectation_gradient`] this places no ceiling on the qubit
/// count of its own: it inherits whatever the selected backend can represent,
/// holding one backend state at a time from 17 qubits up. Below that, under the
/// `parallel` feature, the shifted evaluations split across Rayon workers with a
/// state each, and the gradient is bit-identical to the sequential sum. It also
/// accepts `QftBlock`. The price is up to `1 + 2 * params.links().len()` circuit
/// evaluations against the adjoint's one, so prefer the adjoint wherever it
/// applies. A gate no term of the observable can see costs nothing, and routes that
/// pay for each term evaluate only the terms the shifted gate can move. Select an
/// explicit backend with [`crate::simulate`] and `expectation_gradient_shift`.
///
/// # Examples
///
/// ```
/// use prism_q::sim::gradient::run_expectation_gradient_shift;
/// use prism_q::{Circuit, Gate, Parameters, PauliObservable, PauliTerm};
///
/// let theta = 0.5_f64;
/// let mut circuit = Circuit::new(2, 0);
/// circuit.add_gate(Gate::Rx(theta), &[0]);
///
/// let hamiltonian = PauliObservable::from_terms([(1.0, vec![PauliTerm::z(0)])])?;
/// let params = Parameters::all_rotations(&circuit);
/// let g = run_expectation_gradient_shift(&circuit, &hamiltonian, &params, 42)?;
/// assert!((g.gradient[0] + theta.sin()).abs() < 1e-9);
/// # Ok::<(), prism_q::PrismError>(())
/// ```
pub fn run_expectation_gradient_shift(
    circuit: &Circuit,
    hamiltonian: &PauliObservable,
    params: &Parameters,
    seed: u64,
) -> Result<ExpectationGradient> {
    shift_gradient(
        &BackendKind::Auto,
        circuit,
        hamiltonian.terms(),
        params,
        None,
        None,
        seed,
        None,
        false,
    )
}

/// Parameter-shift gradient on the backend `kind` selects, optionally from a
/// start state.
///
/// Every differentiable gate is `exp(-iθG/2)` with `G` of eigenvalues `±1`, so
/// `⟨H⟩` is a degree-1 trigonometric polynomial in each angle and
/// `d⟨H⟩/dθ = (f(θ+π/2) - f(θ-π/2)) / 2` is exact. `P(θ) = diag(1, e^{iθ})` has
/// the projector `|1⟩⟨1|` for a generator, eigenvalues `{0, 1}` rather than
/// `{-1, +1}`, but `P(θ) = e^{iθ/2} Rz(θ)`: the θ-dependent factor is a scalar
/// wherever the gate sits, so it cancels against its conjugate in `⟨ψ|H|ψ⟩` and
/// the same shift applies unchanged.
///
/// Gates sharing a parameter slot are shifted one at a time and summed. Shifting
/// them together is a different quantity: two `Rx(θ)` on one qubit under `⟨Z⟩`
/// give `cos 2θ`, whose joint ±π/2 shift is zero rather than `-2 sin 2θ`.
///
pub(super) fn validate_shift_noise(
    kind: &BackendKind,
    circuit: &Circuit,
    noise_model: Option<&NoiseModel>,
) -> Result<()> {
    let Some(noise_model) = noise_model else {
        return Ok(());
    };
    super::reject_readout_at(circuit, noise_model, "expectation_gradient_shift")?;
    if !kind.is_density_matrix()
        && !matches!(
            kind,
            BackendKind::Mpo { .. } | BackendKind::PauliPath { .. }
        )
    {
        return Err(PrismError::IncompatibleBackend {
            backend: format!("{kind:?}"),
            reason: "a parameter-shift gradient under a noise model evaluates the mixed \
                     state directly; select `BackendKind::DensityMatrix` (or its device \
                     sibling), `BackendKind::Mpo`, or `BackendKind::PauliPath`, or drop the \
                     noise model"
                .into(),
        });
    }
    Ok(())
}

/// Under `noise`, `kind` must be a density-matrix kind, whose evaluations read the
/// exact mixture, or `PauliPath`, which carries the channels through its truncated
/// Pauli sum; the caller checks. The channels do not depend on the shifted angle,
/// so `⟨H⟩` stays a degree-1 trigonometric polynomial in it and the shift rule holds.
#[allow(clippy::too_many_arguments)]
pub(crate) fn shift_gradient(
    kind: &BackendKind,
    circuit: &Circuit,
    hamiltonian: &[(f64, Vec<PauliTerm>)],
    params: &Parameters,
    noise: Option<&NoiseModel>,
    initial_state: Option<super::StartState<'_>>,
    seed: u64,
    request: Option<&Limits>,
    require_exact: bool,
) -> Result<ExpectationGradient> {
    let limits = ResolvedLimits::resolve(request);
    limits.validate()?;
    let req = super::RouteRequest {
        circuit,
        kind,
        noise_model: noise,
        shadow_noise: None,
        initial_state,
        limits: &limits,
        raw_limits: request,
    };
    let decision = super::decide_shift_gradient_request(req)?;
    shift_gradient_with_decision(decision, req, hamiltonian, params, seed, require_exact)
}

pub(super) fn shift_gradient_with_decision(
    decision: super::ShiftGradientDecision,
    req: super::RouteRequest<'_>,
    hamiltonian: &[(f64, Vec<PauliTerm>)],
    params: &Parameters,
    seed: u64,
    require_exact: bool,
) -> Result<ExpectationGradient> {
    params.validate(req.circuit)?;
    if matches!(decision, super::ShiftGradientDecision::Prepared) {
        return prepared_shift_gradient(
            req.kind,
            req.circuit,
            hamiltonian,
            params,
            seed,
            req.raw_limits,
            require_exact,
        );
    }
    let kind = req.kind;
    let circuit = req.circuit;
    let noise = req.noise_model;
    let initial_state = req.initial_state;
    let limits = req.limits;
    let request = req.raw_limits;

    let observables: Vec<Vec<PauliTerm>> =
        hamiltonian.iter().map(|(_, terms)| terms.clone()).collect();
    let evaluate = |c: &Circuit| -> Result<f64> {
        if require_exact || matches!(kind, BackendKind::Mpo { .. }) {
            let mut simulation = super::simulate(c).backend(kind.clone()).seed(seed);
            if require_exact {
                simulation = simulation.require_exact();
            }
            if let Some(request) = request {
                simulation = simulation.limits(*request);
            }
            if let Some(noise) = noise {
                simulation = simulation.noise(noise);
            }
            if let Some(state) = initial_state {
                simulation = match state {
                    super::StartState::Amplitudes(a) => simulation.initial_state(a),
                    super::StartState::DensityMatrix(rho) => simulation.initial_density_matrix(rho),
                };
            }
            let values = simulation.expectation_values(&observables)?;
            return Ok(hamiltonian
                .iter()
                .zip(values)
                .map(|((coefficient, _), value)| coefficient * value)
                .sum());
        }

        if let BackendKind::PauliPath { epsilon, max_terms } = kind {
            super::reject_pauli_path_initial_state(initial_state)?;
            let per_term =
                super::pauli_path_expectations(c, noise, &observables, *epsilon, *max_terms)?
                    .into_values();
            return Ok(hamiltonian
                .iter()
                .zip(per_term)
                .map(|((coeff, _), v)| coeff * v)
                .sum());
        }
        let per_term = match (noise, initial_state) {
            (Some(noise), _) => super::noise::dm_expectation_values(
                kind,
                c,
                &observables,
                Some(noise),
                initial_state,
                seed,
                limits,
            )?,
            (None, Some(state)) => super::expectation_values_from_initial_state(
                kind,
                c,
                state,
                &observables,
                seed,
                limits,
            )?
            .into_values(),
            (None, None) => {
                super::run_expectation_values_with(kind.clone(), c, &observables, seed, limits)?
            }
        };
        Ok(hamiltonian
            .iter()
            .zip(per_term)
            .map(|((coeff, _), v)| coeff * v)
            .sum())
    };

    let value = evaluate(circuit)?;
    let mut gradient = vec![0.0; params.num_slots()];
    if params.is_empty() {
        return Ok(ExpectationGradient { value, gradient });
    }

    let shift = std::f64::consts::FRAC_PI_2;
    let term = |shifted: &mut Circuit, instruction: usize| -> Result<f64> {
        let base = *angle_mut(&mut shifted.instructions[instruction]);
        *angle_mut(&mut shifted.instructions[instruction]) = base + shift;
        let plus = evaluate(shifted)?;
        *angle_mut(&mut shifted.instructions[instruction]) = base - shift;
        let minus = evaluate(shifted)?;
        *angle_mut(&mut shifted.instructions[instruction]) = base;
        Ok(0.5 * (plus - minus))
    };

    // Terms are summed into their slots in link order on both paths, so the
    // parallel gradient is bit-identical to the sequential one.
    let links = params.links();
    #[cfg(feature = "parallel")]
    if links.len() > 1 && super::runs_split_across_workers(kind, circuit.num_qubits) {
        use rayon::prelude::*;
        let terms: Vec<Result<f64>> = links
            .par_iter()
            .map_init(
                || circuit.clone(),
                |shifted, link| {
                    crate::backend::with_serial_kernels(|| term(shifted, link.instruction))
                },
            )
            .collect();
        for (link, t) in links.iter().zip(terms) {
            gradient[link.slot] += link.scale * t?;
        }
        return Ok(ExpectationGradient { value, gradient });
    }

    let mut shifted = circuit.clone();
    for link in links {
        gradient[link.slot] += link.scale * term(&mut shifted, link.instruction)?;
    }

    Ok(ExpectationGradient { value, gradient })
}

/// How often a compiled shift gradient is expected to run, which sets how much its
/// compile may cost.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ShiftReuse {
    Once,
    /// A [`PreparedCircuit`] keeps it across bindings.
    Held,
}

/// The gradient of `hamiltonian` compiled to one graph per term, or `None` where the
/// shifted evaluations are the cheaper way to it.
///
/// `Auto` only, since any other kind asks for one engine's evaluations. The verdict
/// reads the circuit's structure and the Hamiltonian, never an angle a parameter drives,
/// a clock or the thread count, so every binding of one template gets the same answer.
pub(super) fn compile_shift(
    kind: &BackendKind,
    circuit: &Circuit,
    hamiltonian: &[(f64, Vec<PauliTerm>)],
    params: &Parameters,
    reuse: ShiftReuse,
) -> Option<CompiledPauliGradient> {
    let n = circuit.num_qubits;
    if !matches!(kind, BackendKind::Auto) || params.is_empty() || n < MIN_QUBITS_FOR_FUSION {
        return None;
    }
    let (max_terms, dense_edges, wide_edges) = match reuse {
        ShiftReuse::Once => (SHIFT_DAG_MAX_TERMS, 2, 16),
        ShiftReuse::Held => (4 * SHIFT_DAG_MAX_TERMS, 16, 64),
    };
    // A dense run costs its gates times 2^n and answers every term at once. A wide one
    // pays per term for the gates that reach it. One edge costs 50 to 80 ns to compile.
    // Terms compile in parallel, so few of them get less of the dense run's price, whose
    // shifts run in parallel however many terms there are.
    let site_gates = (params.links().len() * circuit.instructions.len()) as u64;
    let dense = site_gates.saturating_mul(dense_edges << (n.min(40) - MIN_QUBITS_FOR_FUSION));
    let dense = dense / 8 * hamiltonian.len().min(8) as u64;
    let reach = gates_reaching(circuit, hamiltonian, params)?;
    let wide = reach.iter().map(|&(links, gates)| (links * gates) as u64);
    let max_edges = dense.min(wide_edges * wide.sum::<u64>());
    CompiledPauliQuotient::compile_within(
        circuit,
        hamiltonian,
        params,
        max_terms,
        SHIFT_DAG_MAX_TERMS / 4,
        max_edges,
    )
}

/// [`shift_gradient`] with neither noise nor a start state: every evaluation binds
/// one [`PreparedCircuit`], so the route is settled and the fusion plan captured
/// once rather than per shifted circuit.
fn prepared_shift_gradient(
    kind: &BackendKind,
    circuit: &Circuit,
    hamiltonian: &[(f64, Vec<PauliTerm>)],
    params: &Parameters,
    seed: u64,
    request: Option<&Limits>,
    require_exact: bool,
) -> Result<ExpectationGradient> {
    // One slot per linked instruction rather than per parameter slot, so each
    // gate starts from its own angle even where its slot drives several.
    let mut sites: Vec<usize> = params.links().iter().map(|link| link.instruction).collect();
    sites.sort_unstable();
    sites.dedup();
    let base: Vec<f64> = sites
        .iter()
        .map(|&i| angle_of(&circuit.instructions[i]))
        .collect();
    let site_params = Parameters::from_links(
        sites
            .iter()
            .enumerate()
            .map(|(slot, &instruction)| ParamLink::new(instruction, slot))
            .collect(),
        sites.len(),
    );

    crate::sim::validate_weighted_observable(hamiltonian, circuit.num_qubits)?;
    if let Some(compiled) = compile_shift(kind, circuit, hamiltonian, params, ShiftReuse::Once) {
        let (value, gradient) = compiled.evaluate(None);
        return Ok(ExpectationGradient { value, gradient });
    }
    let mut prepared = PreparedCircuit::with_limits_opt(
        circuit.clone(),
        site_params,
        kind.clone(),
        request.copied(),
    )?;
    let split = prepared.splits_runs();
    prepared_shift(
        &mut prepared,
        &base,
        params.links(),
        params.num_slots(),
        hamiltonian,
        seed,
        require_exact,
        split,
    )
}

/// The Hamiltonian terms one link's pair of shifted evaluations reads.
#[derive(Debug, PartialEq)]
pub(super) enum ShiftTerms {
    All,
    Only(Vec<usize>),
}

impl ShiftTerms {
    pub(super) fn is_empty(&self) -> bool {
        matches!(self, Self::Only(terms) if terms.is_empty())
    }

    /// The selected entries of `items`, or `None` when that is all of them.
    pub(super) fn select<T: Clone>(&self, items: &[T]) -> Option<Vec<T>> {
        match self {
            Self::All => None,
            Self::Only(terms) => Some(terms.iter().map(|&t| items[t].clone()).collect()),
        }
    }
}

/// The terms the shift of each link can move, in link order. A term outside a gate's
/// backward cone has the same value at both shifts, whatever the angles: the cone reads
/// a bindable gate by its kind and never by its angle.
///
/// With `per_term` each term gets its own cone, for routes that pay for every term.
/// Otherwise one state answers all of them, so a link reads every term unless no term
/// sees its gate. `circuit` must be one that has already evaluated: the cone walk
/// indexes gate targets without checking them.
pub(super) fn shift_terms(
    circuit: &Circuit,
    links: &[ParamLink],
    observables: &[Vec<PauliTerm>],
    per_term: bool,
) -> Vec<ShiftTerms> {
    if !per_term {
        let cone = ObservableCone::new(circuit, observables.iter().map(Vec::as_slice));
        return links
            .iter()
            .map(|link| match &cone {
                Some(cone) if !cone.keeps(link.instruction) => ShiftTerms::Only(Vec::new()),
                _ => ShiftTerms::All,
            })
            .collect();
    }
    let mut moved: Vec<Vec<usize>> = vec![Vec::new(); links.len()];
    for (index, observable) in observables.iter().enumerate() {
        let cone = ObservableCone::new(circuit, [observable.as_slice()]);
        for (terms, link) in moved.iter_mut().zip(links) {
            if cone.as_ref().is_none_or(|c| c.keeps(link.instruction)) {
                terms.push(index);
            }
        }
    }
    moved
        .into_iter()
        .map(|terms| {
            if terms.len() == observables.len() {
                ShiftTerms::All
            } else {
                ShiftTerms::Only(terms)
            }
        })
        .collect()
}

/// Parameter-shift gradient of `prepared` bound at `values`, with one pair of
/// shifted evaluations per entry of `links` summed into `num_slots` slots. A link
/// evaluates only the terms [`shift_terms`] gives it, and none when that is empty.
///
/// A shift moves the angle of `link.instruction` alone, which must be linked in
/// `prepared`'s own parameters so the next binding restores it. With `split` the
/// links spread across Rayon workers; terms are summed in link order either way,
/// so the gradient does not depend on the thread count.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepared_shift(
    prepared: &mut PreparedCircuit,
    values: &[f64],
    links: &[ParamLink],
    num_slots: usize,
    hamiltonian: &[(f64, Vec<PauliTerm>)],
    seed: u64,
    require_exact: bool,
    split: bool,
) -> Result<ExpectationGradient> {
    let coefficients: Vec<f64> = hamiltonian.iter().map(|(coeff, _)| *coeff).collect();
    let observables: Vec<Vec<PauliTerm>> =
        hamiltonian.iter().map(|(_, terms)| terms.clone()).collect();
    let energy = |prepared: &mut PreparedCircuit,
                  shift: Option<(usize, f64)>,
                  coefficients: &[f64],
                  observables: &[Vec<PauliTerm>]|
     -> Result<f64> {
        let per_term =
            prepared.expectation_values_shifted(values, shift, observables, seed, require_exact)?;
        Ok(coefficients
            .iter()
            .zip(per_term)
            .map(|(coeff, v)| coeff * v)
            .sum())
    };

    let _tensor_scope = super::batch::ShiftTensorScope::enter();
    let value = energy(prepared, None, &coefficients, &observables)?;
    let mut gradient = vec![0.0; num_slots];
    if links.is_empty() {
        return Ok(ExpectationGradient { value, gradient });
    }

    let cached_verdict = super::batch::ShiftTensorScope::current();
    let per_term =
        prepared.evaluates_terms_apart(cached_verdict == Some(ShiftTensorVerdict::UseTensor));
    let selected = shift_terms(prepared.bound(), links, &observables, per_term);
    let moving: Vec<(&ParamLink, ShiftTerms)> = links
        .iter()
        .zip(selected)
        .filter(|(_, terms)| !terms.is_empty())
        .collect();
    let shift = std::f64::consts::FRAC_PI_2;
    let terms = prepared.map_split_if(split, &moving, |worker, (link, terms)| {
        let _worker_scope = super::batch::ShiftTensorScope::enter_with(cached_verdict);
        let coefficients = terms
            .select(&coefficients)
            .map_or(Cow::Borrowed(&coefficients[..]), Cow::Owned);
        let observables = terms
            .select(&observables)
            .map_or(Cow::Borrowed(&observables[..]), Cow::Owned);
        let plus = energy(
            worker,
            Some((link.instruction, shift)),
            &coefficients,
            &observables,
        )?;
        let minus = energy(
            worker,
            Some((link.instruction, -shift)),
            &coefficients,
            &observables,
        )?;
        Ok(0.5 * (plus - minus))
    })?;
    for ((link, _), term) in moving.iter().zip(terms) {
        gradient[link.slot] += link.scale * term;
    }

    Ok(ExpectationGradient { value, gradient })
}

#[cfg(test)]
#[path = "gradient_tests.rs"]
mod tests;
