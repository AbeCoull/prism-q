//! Adjoint-method expectation-value gradients on the dense statevector backend.

use std::borrow::Cow;

use num_complex::Complex64;

use crate::backend::pauli_eval::{pauli_sandwiches_from_masks, pauli_sandwiches_real_im};
use crate::backend::real_statevector::{RealStatevectorBackend, gate_is_structurally_real};
use crate::backend::statevector::StatevectorBackend;
use crate::backend::{Backend, expand_for_backend, fuse_for_backend, reserve_dense_output};
use crate::circuit::parameter::{ParamLink, Parameters};
use crate::circuit::{Circuit, Instruction, SmallVec, has_nonunitary_or_classical_ops, smallvec};
use crate::engines::unified_pauli::{PauliTerm, inverse_light_cone};
use crate::error::{PrismError, Result};
use crate::gates::{Gate, GeneratorKind, is_diagonal_2x2, pauli_rot_masks};
use crate::limits::ResolvedLimits;
use crate::observable::{PauliObservable, i_pow, pauli_masks};

/// Expectation value and its gradient with respect to each parameter slot.
#[derive(Debug, Clone, PartialEq)]
pub struct ExpectationGradient {
    /// `⟨H⟩` at the circuit's current parameter values.
    pub value: f64,
    /// `d⟨H⟩/dθ`, one entry per parameter slot.
    pub gradient: Vec<f64>,
}

/// Expectation values for multiple observables and their vector-Jacobian product
/// `sum_k cotangents[k] * d<O_k>/dtheta`.
#[derive(Debug, Clone, PartialEq)]
pub struct ExpectationVjp {
    /// `<O_k>` for each observable in order.
    pub values: Vec<f64>,
    /// `sum_k cotangents[k] * d<O_k>/dtheta`, one entry per parameter slot.
    pub gradient: Vec<f64>,
}

/// Expectation values for multiple observables and the full Jacobian matrix
/// `d<O_k>/dtheta`.
#[derive(Debug, Clone, PartialEq)]
pub struct ExpectationJacobian {
    /// `<O_k>` for each observable in order.
    pub values: Vec<f64>,
    /// `jacobian[k]` is `d<O_k>/dtheta` for observable `k`.
    pub jacobian: Vec<Vec<f64>>,
}

/// Compute `⟨H⟩` and its exact gradient with respect to the trainable
/// parameters using the adjoint method on the statevector backend.
///
/// `params` declares which gate instructions are trainable and how they map to
/// the gradient vector. The returned gradient has length `params.num_slots()`.
///
/// # Examples
///
/// ```
/// use prism_q::sim::gradient::run_expectation_gradient;
/// use prism_q::{Circuit, Gate, Parameters, PauliObservable, PauliTerm};
///
/// let theta = 0.5_f64;
/// let mut circuit = Circuit::new(2, 0);
/// circuit.add_gate(Gate::Rx(theta), &[0]);
///
/// let hamiltonian = PauliObservable::from_terms([(1.0, vec![PauliTerm::z(0)])])?;
/// let params = Parameters::all_rotations(&circuit);
/// let g = run_expectation_gradient(&circuit, &hamiltonian, &params, 42)?;
/// // <Z0> = cos(theta), d<Z0>/dtheta = -sin(theta).
/// assert!((g.value - theta.cos()).abs() < 1e-12);
/// assert!((g.gradient[0] + theta.sin()).abs() < 1e-9);
/// # Ok::<(), prism_q::PrismError>(())
/// ```
pub fn run_expectation_gradient(
    circuit: &Circuit,
    hamiltonian: &PauliObservable,
    params: &Parameters,
    seed: u64,
) -> Result<ExpectationGradient> {
    expectation_gradient_within(
        circuit,
        hamiltonian.terms(),
        params,
        seed,
        &ResolvedLimits::process_default(),
        None,
        None,
    )
}

/// Return true when an optional initial state has negligible imaginary components
/// (or is absent, meaning `|0...0>`).
#[inline]
pub(crate) fn initial_state_is_real(initial_state: Option<&[Complex64]>) -> bool {
    initial_state.is_none_or(|amps| {
        amps.iter()
            .all(|z| z.im.abs() <= crate::gates::REAL_EPS && z.re.is_finite())
    })
}

/// Return true if every in-cone gate is structurally real and every nonzero Hamiltonian
/// term has an even Y count (so both `|phi>` and `|lambda> = H|phi>` stay strictly real).
pub(crate) fn adjoint_is_real_eligible(
    circuit: &Circuit,
    hamiltonian: &[(f64, Vec<PauliTerm>)],
) -> bool {
    let even_y = hamiltonian.iter().all(|(c, ts)| {
        *c == 0.0
            || ts
                .iter()
                .filter(|t| matches!(t.axis, crate::pauli::PauliAxis::Y))
                .count()
                .is_multiple_of(2)
    });
    if !even_y {
        return false;
    }
    let is_real_inst = |inst: &Instruction| {
        matches!(inst, Instruction::Gate { gate, .. } if gate_is_structurally_real(gate))
            || matches!(inst, Instruction::Barrier { .. })
    };
    if circuit.instructions.iter().all(is_real_inst) {
        return true;
    }
    let in_cone = observable_light_cone(circuit, hamiltonian);
    circuit
        .instructions
        .iter()
        .enumerate()
        .filter(|&(i, _)| in_cone[i])
        .all(|(_, inst)| is_real_inst(inst))
}

pub(crate) fn adjoint_kept_and_masks_are_real(
    circuit: &Circuit,
    kept: &[usize],
    masked: &[(f64, usize, usize, u32)],
) -> bool {
    kept.iter().all(|&i| {
        matches!(
            &circuit.instructions[i],
            Instruction::Gate { gate, .. } if gate_is_structurally_real(gate)
        )
    }) && masked
        .iter()
        .all(|&(coeff, _, _, num_y)| coeff == 0.0 || num_y.is_multiple_of(2))
}

pub(crate) fn validate_adjoint_circuit(
    circuit: &Circuit,
    params: &Parameters,
    limits: &ResolvedLimits,
) -> Result<()> {
    limits.validate()?;
    if has_nonunitary_or_classical_ops(circuit) {
        return Err(PrismError::IncompatibleBackend {
            backend: "Statevector".into(),
            reason: "adjoint gradients require a unitary circuit without measurements, resets, or conditionals".into(),
        });
    }

    if circuit.instructions.iter().any(|inst| {
        matches!(
            inst,
            Instruction::Gate {
                gate: Gate::QftBlock { .. },
                ..
            }
        )
    }) {
        return Err(PrismError::IncompatibleBackend {
            backend: "Statevector".into(),
            reason: "adjoint gradients do not support QftBlock; expand it to primitive gates first"
                .into(),
        });
    }

    params.validate(circuit)?;
    Ok(())
}

#[allow(clippy::type_complexity)]
pub(crate) fn reduce_adjoint_observable(
    circuit: &Circuit,
    hamiltonian: &[(f64, Vec<PauliTerm>)],
) -> Result<(Vec<(f64, usize, usize, u32)>, Vec<bool>, Vec<usize>)> {
    let mut masked = Vec::with_capacity(hamiltonian.len());
    for (coeff, terms) in hamiltonian {
        let (xmask, zmask, num_y) = pauli_masks(terms, circuit.num_qubits)?;
        masked.push((*coeff, xmask, zmask, num_y));
    }

    let in_cone = observable_light_cone(circuit, hamiltonian);
    let kept: Vec<usize> = (0..circuit.instructions.len())
        .filter(|&i| in_cone[i])
        .collect();
    Ok((masked, in_cone, kept))
}

pub(crate) struct TaperedAdjoint {
    pub(crate) circuit: Circuit,
    pub(crate) hamiltonian: Vec<(f64, Vec<PauliTerm>)>,
    pub(crate) params: Parameters,
}

/// Attempt automatic Z_2 qubit tapering for an adjoint gradient request.
pub(crate) fn try_taper_adjoint(
    circuit: &Circuit,
    hamiltonian: &[(f64, Vec<PauliTerm>)],
    params: &Parameters,
    limits: &ResolvedLimits,
) -> Option<TaperedAdjoint> {
    let (tapered, t_params) = crate::circuit::tapering::taper_circuit(
        circuit,
        Some(params),
        None,
        crate::circuit::tapering::TaperOptions::for_statevector(limits.statevector_qubits.value),
    )?;
    let t_params = t_params?;
    let t_ham = tapered.taper_weighted_terms(hamiltonian);
    Some(TaperedAdjoint {
        circuit: tapered.circuit,
        hamiltonian: t_ham,
        params: t_params,
    })
}

#[inline]
pub(crate) fn with_adjoint_pool<R: Send>(num_qubits: usize, f: impl FnOnce() -> R + Send) -> R {
    #[cfg(feature = "parallel")]
    {
        let narrow = crate::backend::hybrid::route_wants_narrow_pool(
            crate::metadata::ResolvedBackend::Statevector,
            num_qubits,
        );
        crate::backend::hybrid::on_narrow_pool(narrow, f)
    }
    #[cfg(not(feature = "parallel"))]
    {
        let _ = num_qubits;
        f()
    }
}

/// [`run_expectation_gradient`] under `limits`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn expectation_gradient_within(
    circuit: &Circuit,
    hamiltonian: &[(f64, Vec<PauliTerm>)],
    params: &Parameters,
    seed: u64,
    limits: &ResolvedLimits,
    decided_real: Option<bool>,
    initial_state: Option<&[Complex64]>,
) -> Result<ExpectationGradient> {
    validate_adjoint_circuit(circuit, params, limits)?;
    if let Some(amps) = initial_state {
        crate::backend::validate_initial_amplitudes(amps)?;
    }
    let tapered_owned = if decided_real.is_none() && initial_state.is_none() {
        if let Some(grad) = crate::engines::subspace::try_subspace_adjoint_gradient(
            circuit,
            hamiltonian,
            params,
            limits,
        )? {
            return Ok(grad);
        }
        try_taper_adjoint(circuit, hamiltonian, params, limits)
    } else {
        None
    };
    let (circuit, hamiltonian, params) = match &tapered_owned {
        Some(t) => (&t.circuit, t.hamiltonian.as_slice(), &t.params),
        None => (circuit, hamiltonian, params),
    };
    let cap = limits.statevector_qubits;
    if circuit.num_qubits > cap.value {
        return Err(crate::limits::resource_limit_error(
            "Statevector",
            "adjoint gradients, which hold two statevectors,",
            crate::error::ResourceKind::Qubits,
            circuit.num_qubits as u128,
            cap.value as u128,
            crate::limits::LimitKnob::StatevectorQubits,
            cap.source,
        ));
    }

    let (masked, in_cone, kept) = reduce_adjoint_observable(circuit, hamiltonian)?;
    let use_real = decided_real.unwrap_or_else(|| {
        initial_state_is_real(initial_state)
            && adjoint_kept_and_masks_are_real(circuit, &kept, &masked)
    });
    if use_real {
        return with_adjoint_pool(circuit.num_qubits, || {
            expectation_gradient_real_cpu(
                circuit,
                &masked,
                &in_cone,
                &kept,
                params,
                seed,
                limits,
                initial_state,
            )
        });
    }

    with_adjoint_pool(circuit.num_qubits, || {
        let mut phi = StatevectorBackend::with_limits(seed, limits);
        run_forward_pass_from(&mut phi, circuit, &kept, None, initial_state)?;

        let (value, lambda_state) = build_lambda_and_value(phi.state_vector(), &masked)?;

        let mut gradient = vec![0.0; params.num_slots()];
        let Some(setup) = SweepSetup::build(params, &in_cone, &kept) else {
            return Ok(ExpectationGradient { value, gradient });
        };

        let mut lambda = StatevectorBackend::with_limits(seed, limits);
        lambda.init_from_state(lambda_state, circuit.num_classical_bits)?;

        run_complex_cpu_backward(circuit, &setup, &mut phi, &mut lambda, &mut gradient)?;

        Ok(ExpectationGradient { value, gradient })
    })
}

fn run_complex_cpu_backward(
    circuit: &Circuit,
    setup: &SweepSetup<'_>,
    phi: &mut StatevectorBackend,
    lambda: &mut StatevectorBackend,
    gradient: &mut [f64],
) -> Result<()> {
    if crate::engines::adjoint_cotile::should_cotile_complex(circuit.num_qubits) {
        let plan = crate::engines::adjoint_cotile::ComplexCoTilePlan::build(
            circuit,
            setup.sweep,
            &setup.trainable,
        );
        plan.execute(circuit, phi, lambda, |s, im| {
            setup.accumulate(s, im, gradient);
        })
    } else {
        run_planned_backward_sweep(circuit, setup, phi, lambda, gradient, |lam, st, masks| {
            Ok(pauli_sandwiches_from_masks(
                lam.state_vector(),
                st.state_vector(),
                masks,
            ))
        })
    }
}

fn run_real_cpu_backward(
    circuit: &Circuit,
    setup: &SweepSetup<'_>,
    phi: &mut RealStatevectorBackend,
    lambda: &mut RealStatevectorBackend,
    gradient: &mut [f64],
) -> Result<()> {
    if crate::engines::adjoint_cotile::should_cotile_real(circuit.num_qubits) {
        let plan = crate::engines::adjoint_cotile::RealCoTilePlan::build(
            circuit,
            setup.sweep,
            &setup.trainable,
        );
        plan.execute(circuit, phi, lambda, |s, im| {
            setup.accumulate(s, im, gradient);
        })
    } else {
        run_planned_backward_sweep(circuit, setup, phi, lambda, gradient, |lam, st, masks| {
            Ok(pauli_sandwiches_real_im(
                lam.real_state_vector(),
                st.real_state_vector(),
                masks,
            ))
        })
    }
}

/// Distributed adjoint gradient on a caller-constructed distributed backend.
#[cfg(feature = "distributed")]
pub(crate) fn expectation_gradient_distributed(
    mut phi: crate::backend::distributed_statevector::DistributedStatevectorBackend,
    circuit: &Circuit,
    hamiltonian: &[(f64, Vec<PauliTerm>)],
    params: &Parameters,
    limits: &ResolvedLimits,
    initial_state: Option<&[Complex64]>,
) -> Result<ExpectationGradient> {
    use crate::backend::distributed_statevector::DistributedStatevectorBackend;

    validate_adjoint_circuit(circuit, params, limits)?;
    let (masked, in_cone, kept) = reduce_adjoint_observable(circuit, hamiltonian)?;

    run_forward_pass_from(&mut phi, circuit, &kept, None, initial_state)?;

    let terms: Vec<(f64, (usize, usize, u32))> =
        masked.iter().map(|&(c, x, z, y)| (c, (x, z, y))).collect();
    let (value, lambda_shard) = phi.expectation_value_and_lambda_shard(&terms)?;

    let mut gradient = vec![0.0; params.num_slots()];
    let Some(setup) = SweepSetup::build(params, &in_cone, &kept) else {
        return Ok(ExpectationGradient { value, gradient });
    };

    let mut lambda = phi.clone_with_shard(lambda_shard)?;
    run_planned_backward_sweep(
        circuit,
        &setup,
        &mut phi,
        &mut lambda,
        &mut gradient,
        DistributedStatevectorBackend::pauli_sandwiches_im,
    )?;

    Ok(ExpectationGradient { value, gradient })
}

#[allow(clippy::too_many_arguments)]
fn expectation_gradient_real_cpu(
    circuit: &Circuit,
    masked: &[(f64, usize, usize, u32)],
    in_cone: &[bool],
    kept: &[usize],
    params: &Parameters,
    seed: u64,
    limits: &ResolvedLimits,
    initial_state: Option<&[Complex64]>,
) -> Result<ExpectationGradient> {
    let mut phi = RealStatevectorBackend::with_limits(seed, limits);
    run_forward_pass_real_from(&mut phi, circuit, kept, initial_state)?;

    let (value, lambda_state) = build_lambda_and_value_real(phi.real_state_vector(), masked)?;

    let mut gradient = vec![0.0; params.num_slots()];
    let Some(setup) = SweepSetup::build(params, in_cone, kept) else {
        return Ok(ExpectationGradient { value, gradient });
    };

    let mut lambda = RealStatevectorBackend::with_limits(seed, limits);
    lambda.init_from_real_state(lambda_state, circuit.num_classical_bits)?;

    run_real_cpu_backward(circuit, &setup, &mut phi, &mut lambda, &mut gradient)?;

    Ok(ExpectationGradient { value, gradient })
}

/// Evaluate `<O_k>` for each observable and the VJP `sum_k cotangents[k] * d<O_k>/dtheta`
/// in one forward pass and one backward sweep.
pub(crate) fn expectation_vjp_within(
    circuit: &Circuit,
    observables: &[PauliObservable],
    cotangents: &[f64],
    params: &Parameters,
    seed: u64,
    limits: &ResolvedLimits,
    initial_state: Option<&[Complex64]>,
) -> Result<ExpectationVjp> {
    validate_adjoint_circuit(circuit, params, limits)?;
    validate_vjp_cotangents(observables.len(), cotangents)?;
    if let Some(amps) = initial_state {
        crate::backend::validate_initial_amplitudes(amps)?;
    }
    for obs in observables {
        crate::observable::validate_weighted_observable(obs.terms(), circuit.num_qubits)?;
    }
    if observables.is_empty() {
        return Ok(ExpectationVjp {
            values: Vec::new(),
            gradient: vec![0.0; params.num_slots()],
        });
    }

    let cap = limits.statevector_qubits;
    if circuit.num_qubits > cap.value {
        return Err(crate::limits::resource_limit_error(
            "Statevector",
            "adjoint gradients, which hold two statevectors,",
            crate::error::ResourceKind::Qubits,
            circuit.num_qubits as u128,
            cap.value as u128,
            crate::limits::LimitKnob::StatevectorQubits,
            cap.source,
        ));
    }

    let reduced = reduce_multi_observables(circuit, observables)?;
    let vjp_masked = build_vjp_masked(&reduced.per_obs_masks, cotangents);
    let all_real = multi_observables_are_real(circuit, &reduced, initial_state);

    with_adjoint_pool(circuit.num_qubits, || {
        if all_real {
            let mut phi = RealStatevectorBackend::with_limits(seed, limits);
            run_forward_pass_real_from(&mut phi, circuit, &reduced.union_kept, initial_state)?;
            let values = eval_observables_real(&phi, observables)?;
            let mut gradient = vec![0.0; params.num_slots()];
            if vjp_masked.is_empty() {
                return Ok(ExpectationVjp { values, gradient });
            }
            let Some(setup) =
                SweepSetup::build(params, &reduced.union_in_cone, &reduced.union_kept)
            else {
                return Ok(ExpectationVjp { values, gradient });
            };
            let (_, lambda_state) =
                build_lambda_and_value_real(phi.real_state_vector(), &vjp_masked)?;
            let mut lambda = RealStatevectorBackend::with_limits(seed, limits);
            lambda.init_from_real_state(lambda_state, circuit.num_classical_bits)?;
            run_real_cpu_backward(circuit, &setup, &mut phi, &mut lambda, &mut gradient)?;
            return Ok(ExpectationVjp { values, gradient });
        }

        let mut phi = StatevectorBackend::with_limits(seed, limits);
        run_forward_pass_from(&mut phi, circuit, &reduced.union_kept, None, initial_state)?;
        let values = eval_observables_complex(phi.state_vector(), &reduced.per_obs_masks);
        let mut gradient = vec![0.0; params.num_slots()];
        if vjp_masked.is_empty() {
            return Ok(ExpectationVjp { values, gradient });
        }
        let Some(setup) = SweepSetup::build(params, &reduced.union_in_cone, &reduced.union_kept)
        else {
            return Ok(ExpectationVjp { values, gradient });
        };
        let (_, lambda_state) = build_lambda_and_value(phi.state_vector(), &vjp_masked)?;
        let mut lambda = StatevectorBackend::with_limits(seed, limits);
        lambda.init_from_state(lambda_state, circuit.num_classical_bits)?;
        run_complex_cpu_backward(circuit, &setup, &mut phi, &mut lambda, &mut gradient)?;
        Ok(ExpectationVjp { values, gradient })
    })
}

/// Evaluate `<O_k>` and the full Jacobian `d<O_k>/dtheta` across `observables` from one
/// shared forward pass.
pub(crate) fn expectation_jacobian_within(
    circuit: &Circuit,
    observables: &[PauliObservable],
    params: &Parameters,
    seed: u64,
    limits: &ResolvedLimits,
    initial_state: Option<&[Complex64]>,
) -> Result<ExpectationJacobian> {
    validate_adjoint_circuit(circuit, params, limits)?;
    if let Some(amps) = initial_state {
        crate::backend::validate_initial_amplitudes(amps)?;
    }
    for obs in observables {
        crate::observable::validate_weighted_observable(obs.terms(), circuit.num_qubits)?;
    }
    if observables.is_empty() {
        return Ok(ExpectationJacobian {
            values: Vec::new(),
            jacobian: Vec::new(),
        });
    }

    let cap = limits.statevector_qubits;
    if circuit.num_qubits > cap.value {
        return Err(crate::limits::resource_limit_error(
            "Statevector",
            "adjoint gradients, which hold two statevectors,",
            crate::error::ResourceKind::Qubits,
            circuit.num_qubits as u128,
            cap.value as u128,
            crate::limits::LimitKnob::StatevectorQubits,
            cap.source,
        ));
    }

    let n = circuit.num_qubits;
    let cbits = circuit.num_classical_bits;
    let m = observables.len();
    let reduced = reduce_multi_observables(circuit, observables)?;
    let all_real = multi_observables_are_real(circuit, &reduced, initial_state);

    with_adjoint_pool(n, || {
        let mut values = Vec::with_capacity(m);
        let mut jacobian = Vec::with_capacity(m);
        if all_real {
            let mut phi_final = RealStatevectorBackend::with_limits(seed, limits);
            run_forward_pass_real_from(
                &mut phi_final,
                circuit,
                &reduced.union_kept,
                initial_state,
            )?;
            let saved = if m > 1 {
                Some(phi_final.real_state_vector().to_vec())
            } else {
                None
            };
            let mut lambda = RealStatevectorBackend::with_limits(seed, limits);
            for (k, (masks, in_cone)) in reduced
                .per_obs_masks
                .iter()
                .zip(&reduced.per_obs_cones)
                .enumerate()
            {
                let mut grad = vec![0.0; params.num_slots()];
                if masks.iter().all(|&(c, ..)| c == 0.0) {
                    values.push(0.0);
                    jacobian.push(grad);
                    continue;
                }
                if k > 0
                    && let Some(ref base) = saved
                {
                    phi_final.load_host_real_state_in_place(base, n, cbits)?;
                }
                let lam_buf = lambda.ensure_host_real_state_mut(n, cbits)?;
                let val =
                    build_lambda_into_real_dispatch(phi_final.real_state_vector(), masks, lam_buf);
                values.push(val);
                if let Some(setup) = SweepSetup::build(params, in_cone, &reduced.union_kept) {
                    run_real_cpu_backward(circuit, &setup, &mut phi_final, &mut lambda, &mut grad)?;
                }
                jacobian.push(grad);
            }
            return Ok(ExpectationJacobian { values, jacobian });
        }

        let mut phi_final = StatevectorBackend::with_limits(seed, limits);
        run_forward_pass_from(
            &mut phi_final,
            circuit,
            &reduced.union_kept,
            None,
            initial_state,
        )?;
        let saved = if m > 1 {
            Some(phi_final.state_vector().to_vec())
        } else {
            None
        };
        let mut lambda = StatevectorBackend::with_limits(seed, limits);
        for (k, (masks, in_cone)) in reduced
            .per_obs_masks
            .iter()
            .zip(&reduced.per_obs_cones)
            .enumerate()
        {
            let mut grad = vec![0.0; params.num_slots()];
            if masks.iter().all(|&(c, ..)| c == 0.0) {
                values.push(0.0);
                jacobian.push(grad);
                continue;
            }
            if k > 0
                && let Some(ref base) = saved
            {
                phi_final.load_host_state_in_place(base, n, cbits)?;
            }
            let lam_buf = lambda.ensure_host_state_mut(n, cbits)?;
            let val = build_lambda_into_complex_dispatch(phi_final.state_vector(), masks, lam_buf);
            values.push(val);
            if let Some(setup) = SweepSetup::build(params, in_cone, &reduced.union_kept) {
                run_complex_cpu_backward(circuit, &setup, &mut phi_final, &mut lambda, &mut grad)?;
            }
            jacobian.push(grad);
        }
        Ok(ExpectationJacobian { values, jacobian })
    })
}

pub(crate) struct ReducedMultiObservables {
    pub(crate) per_obs_masks: Vec<Vec<(f64, usize, usize, u32)>>,
    pub(crate) per_obs_cones: Vec<Vec<bool>>,
    pub(crate) union_in_cone: Vec<bool>,
    pub(crate) union_kept: Vec<usize>,
}

pub(crate) fn validate_vjp_cotangents(num_observables: usize, cotangents: &[f64]) -> Result<()> {
    if num_observables != cotangents.len() {
        return Err(PrismError::InvalidParameter {
            message: format!(
                "cotangents length ({}) must match observables length ({num_observables})",
                cotangents.len(),
            ),
        });
    }
    if let Some((i, &w)) = cotangents.iter().enumerate().find(|(_, w)| !w.is_finite()) {
        return Err(PrismError::InvalidParameter {
            message: format!("cotangent {i} has non-finite value {w}"),
        });
    }
    Ok(())
}

pub(crate) fn reduce_multi_observables(
    circuit: &Circuit,
    observables: &[PauliObservable],
) -> Result<ReducedMultiObservables> {
    let mut per_obs_masks = Vec::with_capacity(observables.len());
    let mut per_obs_cones = Vec::with_capacity(observables.len());
    let mut union_in_cone = vec![false; circuit.instructions.len()];
    for obs in observables {
        let (masked, in_cone, _) = reduce_adjoint_observable(circuit, obs.terms())?;
        for (dst, &src) in union_in_cone.iter_mut().zip(&in_cone) {
            *dst |= src;
        }
        per_obs_masks.push(masked);
        per_obs_cones.push(in_cone);
    }
    let union_kept: Vec<usize> = (0..circuit.instructions.len())
        .filter(|&i| union_in_cone[i])
        .collect();
    Ok(ReducedMultiObservables {
        per_obs_masks,
        per_obs_cones,
        union_in_cone,
        union_kept,
    })
}

pub(crate) fn multi_observables_are_real(
    circuit: &Circuit,
    reduced: &ReducedMultiObservables,
    initial_state: Option<&[Complex64]>,
) -> bool {
    initial_state_is_real(initial_state)
        && reduced.union_kept.iter().all(|&i| {
            matches!(
                &circuit.instructions[i],
                Instruction::Gate { gate, .. } if gate_is_structurally_real(gate)
            )
        })
        && reduced.per_obs_masks.iter().all(|masks| {
            masks
                .iter()
                .all(|&(coeff, _, _, num_y)| coeff == 0.0 || num_y.is_multiple_of(2))
        })
}

pub(crate) fn build_vjp_masked(
    per_obs_masks: &[Vec<(f64, usize, usize, u32)>],
    cotangents: &[f64],
) -> Vec<(f64, usize, usize, u32)> {
    let mut vjp_masked = Vec::new();
    for (masks, &w) in per_obs_masks.iter().zip(cotangents) {
        if w == 0.0 {
            continue;
        }
        for &(c, x, z, y) in masks {
            let cw = c * w;
            if cw != 0.0 {
                vjp_masked.push((cw, x, z, y));
            }
        }
    }
    vjp_masked
}

fn eval_observables_complex(
    phi: &[Complex64],
    per_obs_masks: &[Vec<(f64, usize, usize, u32)>],
) -> Vec<f64> {
    let mut flat_masks: Vec<(usize, usize, u32)> = Vec::new();
    for masks in per_obs_masks {
        for &(_, x, z, y) in masks {
            flat_masks.push((x, z, y));
        }
    }
    if flat_masks.is_empty() {
        return vec![0.0; per_obs_masks.len()];
    }
    let (exps, _) = crate::backend::pauli_eval::pauli_expectations_from_masks(phi, &flat_masks);
    let mut out = Vec::with_capacity(per_obs_masks.len());
    let mut cursor = 0usize;
    for masks in per_obs_masks {
        let mut sum = 0.0;
        for &(coeff, _, _, _) in masks {
            sum += coeff * exps[cursor];
            cursor += 1;
        }
        out.push(sum);
    }
    out
}

fn eval_observables_real(
    phi: &RealStatevectorBackend,
    observables: &[PauliObservable],
) -> Result<Vec<f64>> {
    let mut flat_terms: Vec<Vec<PauliTerm>> = Vec::new();
    for obs in observables {
        for (_, terms) in obs.terms() {
            flat_terms.push(terms.clone());
        }
    }
    if flat_terms.is_empty() {
        return Ok(vec![0.0; observables.len()]);
    }
    let exps = phi.pauli_expectations(&flat_terms)?;
    let mut out = Vec::with_capacity(observables.len());
    let mut cursor = 0usize;
    for obs in observables {
        let mut sum = 0.0;
        for &(coeff, _) in obs.terms() {
            sum += coeff * exps[cursor];
            cursor += 1;
        }
        out.push(sum);
    }
    Ok(out)
}

fn build_lambda_into_complex_dispatch(
    phi: &[Complex64],
    masked: &[(f64, usize, usize, u32)],
    lambda: &mut [Complex64],
) -> f64 {
    if masked.is_empty() {
        lambda.fill(Complex64::new(0.0, 0.0));
        return 0.0;
    }
    if phi.len() >= crate::backend::tiled_pauli::TILE_LEN
        && masked.len() >= crate::backend::tiled_pauli::MIN_TILED_TERMS
    {
        return crate::backend::tiled_pauli::build_lambda_and_value_tiled(phi, masked, lambda);
    }
    let groups = group_terms_by_xmask(masked);
    build_lambda_into_with(phi, &groups, lambda, gather_lambda_chunk)
}

fn build_lambda_into_real_dispatch(
    phi: &[f64],
    masked: &[(f64, usize, usize, u32)],
    lambda: &mut [f64],
) -> f64 {
    if masked.is_empty() {
        lambda.fill(0.0);
        return 0.0;
    }
    if phi.len() >= crate::backend::tiled_pauli::TILE_LEN
        && masked.len() >= crate::backend::tiled_pauli::MIN_TILED_TERMS
    {
        return crate::backend::tiled_pauli::build_real_lambda_and_value_tiled(phi, masked, lambda);
    }
    let groups = group_real_terms_by_xmask(masked);
    build_lambda_into_with(phi, &groups, lambda, gather_real_lambda_chunk)
}

pub(crate) fn run_forward_pass_from<B: Backend>(
    backend: &mut B,
    circuit: &Circuit,
    kept: &[usize],
    fused_forward: Option<&Circuit>,
    initial_state: Option<&[Complex64]>,
) -> Result<()> {
    match initial_state {
        Some(amps) => backend.init_from_amplitudes(amps.to_vec(), circuit.num_classical_bits)?,
        None => backend.init(circuit.num_qubits, circuit.num_classical_bits)?,
    }
    let forward = kept_subcircuit(circuit, kept);
    let expanded = expand_for_backend(backend, &forward);
    let fused = match fused_forward {
        Some(fused)
            if kept.len() == circuit.instructions.len() && matches!(expanded, Cow::Borrowed(_)) =>
        {
            Cow::Borrowed(fused)
        }
        _ => fuse_for_backend(backend, &expanded),
    };
    backend.apply_instructions(&fused.instructions)
}

pub(crate) fn run_forward_pass_real_from(
    backend: &mut RealStatevectorBackend,
    circuit: &Circuit,
    kept: &[usize],
    initial_state: Option<&[Complex64]>,
) -> Result<()> {
    match initial_state {
        Some(amps) => {
            let real_amps: Vec<f64> = amps.iter().map(|z| z.re).collect();
            backend.init_from_real_state(real_amps, circuit.num_classical_bits)?;
        }
        None => backend.init(circuit.num_qubits, circuit.num_classical_bits)?,
    }
    let forward = kept_subcircuit(circuit, kept);
    let expanded = expand_for_backend(backend, &forward);
    let fused = fuse_for_backend(backend, &expanded);
    backend.apply_instructions(&fused.instructions)
}

/// Precomputed in-cone parameter links and reverse-sweep tail shared by all
/// adjoint backends (complex CPU, real CPU, complex GPU, real GPU).
pub(crate) struct SweepSetup<'a> {
    pub(crate) links: Vec<ParamLink>,
    pub(crate) sweep: &'a [usize],
    pub(crate) first_link: Vec<usize>,
    pub(crate) trainable: Vec<bool>,
}

impl<'a> SweepSetup<'a> {
    pub(crate) fn build(params: &Parameters, in_cone: &[bool], kept: &'a [usize]) -> Option<Self> {
        // In-cone links sorted by instruction index. Out-of-cone trainable
        // gates have provably zero gradient.
        let mut links: Vec<ParamLink> = params
            .links()
            .iter()
            .filter(|l| in_cone[l.instruction])
            .copied()
            .collect();
        links.sort_by_key(|l| l.instruction);

        // Stop at the earliest in-cone trainable gate: nothing before it
        // contributes, so a non-trainable prefix costs no inverse applications.
        let earliest = links.first()?.instruction;
        let sweep = &kept[kept.partition_point(|&i| i < earliest)..];
        let mut first_link = Vec::with_capacity(sweep.len() + 1);
        let mut cursor = 0;
        for &i in sweep {
            first_link.push(cursor);
            while cursor < links.len() && links[cursor].instruction == i {
                cursor += 1;
            }
        }
        first_link.push(cursor);

        let trainable: Vec<bool> = first_link.windows(2).map(|w| w[0] < w[1]).collect();
        Some(Self {
            links,
            sweep,
            first_link,
            trainable,
        })
    }

    pub(crate) fn footprints(&self, circuit: &Circuit) -> Vec<Footprint> {
        self.sweep
            .iter()
            .map(|&i| {
                let Instruction::Gate { gate, targets } = &circuit.instructions[i] else {
                    unreachable!("the light cone keeps gate instructions only")
                };
                Footprint::of(gate, targets)
            })
            .collect()
    }

    #[inline]
    pub(crate) fn accumulate(&self, s: usize, im_val: f64, gradient: &mut [f64]) {
        for link in &self.links[self.first_link[s]..self.first_link[s + 1]] {
            gradient[link.slot] += link.scale * im_val;
        }
    }
}

pub(crate) trait SandwichIm: Copy {
    fn im_part(self) -> f64;
}

impl SandwichIm for Complex64 {
    #[inline(always)]
    fn im_part(self) -> f64 {
        self.im
    }
}

impl SandwichIm for f64 {
    #[inline(always)]
    fn im_part(self) -> f64 {
        self
    }
}

pub(crate) fn run_planned_backward_sweep<B, V, F>(
    circuit: &Circuit,
    setup: &SweepSetup<'_>,
    phi: &mut B,
    lambda: &mut B,
    gradient: &mut [f64],
    mut eval_sandwiches: F,
) -> Result<()>
where
    B: Backend,
    V: SandwichIm,
    F: FnMut(&B, &B, &[(usize, usize, u32)]) -> Result<Vec<V>>,
{
    let footprints = setup.footprints(circuit);
    let plan = plan_sweep(&footprints, &setup.trainable, circuit.num_qubits);

    let mut masks: Vec<(usize, usize, u32)> = Vec::new();
    let (mut evaluated, mut inverted) = (0, 0);
    for step in 0..=plan.last_step {
        let evaluate = evaluated..plan.evaluate.partition_point(|&(t, _)| t <= step);
        evaluated = evaluate.end;
        if !evaluate.is_empty() {
            masks.clear();
            masks.extend(plan.evaluate[evaluate.clone()].iter().map(|&(_, s)| {
                let f = &footprints[s];
                (f.xmask, f.zmask, f.num_y)
            }));
            let values = eval_sandwiches(lambda, phi, &masks)?;
            for (&(_, s), &val) in plan.evaluate[evaluate].iter().zip(&values) {
                setup.accumulate(s, val.im_part(), gradient);
            }
        }

        let invert = inverted..plan.invert.partition_point(|&(t, _)| t <= step);
        inverted = invert.end;
        if !invert.is_empty() {
            let stretch = circuit.with_instructions(
                plan.invert[invert]
                    .iter()
                    .map(|&(_, s)| inverse_instruction(&circuit.instructions[setup.sweep[s]]))
                    .collect(),
            );
            let expanded = expand_for_backend(phi, &stretch);
            let fused = fuse_for_backend(phi, &expanded);
            phi.apply_instructions(&fused.instructions)?;
            lambda.apply_instructions(&fused.instructions)?;
        }
    }

    Ok(())
}

/// How a gate acts on one qubit: within the algebra of `I` and one Pauli, or
/// anything. Two gates commute when their actions agree on every shared qubit
/// and neither is `Any`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LocalAction {
    Z,
    X,
    Y,
    Any,
}

impl LocalAction {
    fn from_bits(x: bool, z: bool) -> Option<Self> {
        match (x, z) {
            (false, false) => None,
            (true, false) => Some(Self::X),
            (false, true) => Some(Self::Z),
            (true, true) => Some(Self::Y),
        }
    }

    fn bit(self) -> u8 {
        match self {
            Self::Z => 1,
            Self::X => 2,
            Self::Y => 4,
            Self::Any => 7,
        }
    }
}

/// What the sweep planner knows about how one gate commutes.
///
/// `pauli` marks a gate in the span of `I` and one Pauli string with masks
/// `(xmask, zmask, num_y)`, the generator for a rotation. Two such gates commute
/// exactly when their strings do, which the per-qubit `support` test misses for
/// strings that anticommute on an even number of qubits; every other pair falls
/// back to it.
pub(crate) struct Footprint {
    pauli: bool,
    pub(crate) xmask: usize,
    pub(crate) zmask: usize,
    pub(crate) num_y: u32,
    support: SmallVec<[(usize, LocalAction); 4]>,
}

impl Footprint {
    pub(crate) fn pauli((xmask, zmask, num_y): (usize, usize, u32), targets: &[usize]) -> Self {
        let support = targets
            .iter()
            .filter_map(|&q| {
                LocalAction::from_bits(xmask >> q & 1 == 1, zmask >> q & 1 == 1).map(|a| (q, a))
            })
            .collect();
        Self {
            pauli: true,
            xmask,
            zmask,
            num_y,
            support,
        }
    }

    pub(crate) fn of(gate: &Gate, targets: &[usize]) -> Self {
        use LocalAction::{Any, X, Z};
        if let Some(kind) = gate.pauli_generator() {
            return Self::pauli(generator_masks(kind, targets), targets);
        }
        let bit = || 1usize << targets[0];
        let diagonal_or_any = |diagonal: bool| if diagonal { Z } else { Any };
        let support: SmallVec<[(usize, LocalAction); 4]> = match gate {
            Gate::Id => SmallVec::new(),
            Gate::X | Gate::SX | Gate::SXdg => return Self::pauli((bit(), 0, 0), targets),
            Gate::Y => return Self::pauli((bit(), bit(), 1), targets),
            Gate::Z | Gate::S | Gate::Sdg | Gate::T | Gate::Tdg => {
                return Self::pauli((0, bit(), 0), targets);
            }
            Gate::Cx => smallvec![(targets[0], Z), (targets[1], X)],
            Gate::Cu(mat) => smallvec![
                (targets[0], Z),
                (targets[1], diagonal_or_any(is_diagonal_2x2(mat)))
            ],
            Gate::Mcu(data) => {
                let (&target, controls) = targets.split_last().expect("Mcu has a target");
                controls
                    .iter()
                    .map(|&q| (q, Z))
                    .chain([(target, diagonal_or_any(is_diagonal_2x2(&data.mat)))])
                    .collect()
            }
            Gate::Fused(mat) => smallvec![(targets[0], diagonal_or_any(is_diagonal_2x2(mat)))],
            Gate::BatchPhase(data) => {
                let mut sup: SmallVec<[(usize, LocalAction); 4]> = SmallVec::new();
                for q in targets
                    .iter()
                    .copied()
                    .chain(data.phases.iter().map(|&(q, _)| q))
                {
                    if !sup.iter().any(|&(p, _)| p == q) {
                        sup.push((q, Z));
                    }
                }
                sup
            }
            Gate::Cz | Gate::BatchRzz(_) | Gate::DiagonalBatch(_) => {
                targets.iter().map(|&q| (q, Z)).collect()
            }
            Gate::MultiFused(data) => {
                let action = diagonal_or_any(data.all_diagonal);
                targets.iter().map(|&q| (q, action)).collect()
            }
            Gate::H
            | Gate::Rx(_)
            | Gate::Ry(_)
            | Gate::Rz(_)
            | Gate::P(_)
            | Gate::Rzz(_)
            | Gate::Swap
            | Gate::Fused2q(_)
            | Gate::Multi2q(_)
            | Gate::QftBlock { .. }
            | Gate::PauliRot(_)
            | Gate::MultiPauliRot(_)
            | Gate::Unitary(_) => targets.iter().map(|&q| (q, Any)).collect(),
        };
        Self {
            pauli: false,
            xmask: 0,
            zmask: 0,
            num_y: 0,
            support,
        }
    }

    pub(crate) fn commutes_with(&self, other: &Footprint) -> bool {
        if self.pauli && other.pauli {
            let anticommuting =
                (self.xmask & other.zmask).count_ones() + (self.zmask & other.xmask).count_ones();
            return anticommuting.is_multiple_of(2);
        }
        self.support.iter().all(|&(q, a)| {
            other
                .support
                .iter()
                .all(|&(p, b)| p != q || (a == b && a != LocalAction::Any))
        })
    }

    /// Whether a conflicting action on any one shared qubit already stops this
    /// gate commuting with another, as it does for all but a Pauli string over
    /// several qubits.
    fn decides_locally(&self) -> bool {
        !self.pauli || self.support.len() == 1
    }

    fn action_on(&self, qubit: usize) -> LocalAction {
        self.support
            .iter()
            .find_map(|&(q, a)| (q == qubit).then_some(a))
            .expect("a gate is listed only under qubits it acts on")
    }
}

/// Pauli masks `(xmask, zmask, num_y)` of a rotation's generator.
pub(crate) fn generator_masks(kind: GeneratorKind<'_>, targets: &[usize]) -> (usize, usize, u32) {
    match kind {
        GeneratorKind::RotX => (1usize << targets[0], 0, 0),
        GeneratorKind::RotY => {
            let bit = 1usize << targets[0];
            (bit, bit, 1)
        }
        GeneratorKind::RotZ => (0, 1usize << targets[0], 0),
        GeneratorKind::RotZz => (0, (1usize << targets[0]) | (1usize << targets[1]), 0),
        // The projector generator differs from Z by the identity, whose
        // sandwich `⟨λ|φ⟩ = ⟨φ|H|φ⟩` is real and contributes nothing to the
        // imaginary part, so `P(θ) = e^{iθ/2} Rz(θ)` differentiates as `Rz`.
        GeneratorKind::Phase => (0, 1usize << targets[0], 0),
        GeneratorKind::RotPauli(axes) => pauli_rot_masks(targets, axes),
    }
}

pub(crate) fn inverse_instruction(instruction: &Instruction) -> Instruction {
    crate::circuit::inverse_instruction(instruction)
        .expect("the light cone keeps gate instructions only")
}

/// Gates the planner checks above a gate on one qubit before it counts every
/// gate left there as blocking. The bound keeps planning near linear through a
/// long commuting stretch; past it the plan stays exact but may take more steps.
const SWEEP_SCAN_LIMIT: usize = 64;

/// Backward-sweep schedule, as `(step, sweep position)` pairs sorted by step.
///
/// Step `t` reads the sandwiches of `evaluate`'s entries at `t` from one state
/// pair, then applies the inverses of `invert`'s entries at `t`, highest
/// position first.
pub(crate) struct SweepPlan {
    pub(crate) evaluate: Vec<(usize, usize)>,
    pub(crate) invert: Vec<(usize, usize)>,
    pub(crate) last_step: usize,
}

/// Schedule the backward sweep so every trainable gate is evaluated at the
/// earliest step its sandwich is exact.
///
/// The states always sit after the gates not yet inverted, applied in order. A
/// gate may be inverted once every gate above it that it does not commute with
/// has been, since it then commutes past the rest to the end of the circuit. A
/// trainable gate's sandwich at that frontier equals the one at its own place
/// once every gate left above it commutes with its generator. A top-down pass
/// gives each gate its earliest step, and a bottom-up pass keeps only the gates
/// some trainable gate below transitively waits on, so the earliest trainable
/// gate is never inverted.
pub(crate) fn plan_sweep(
    footprints: &[Footprint],
    trainable: &[bool],
    num_qubits: usize,
) -> SweepPlan {
    let len = footprints.len();
    let mut on_qubit: Vec<Vec<usize>> = vec![Vec::new(); num_qubits];
    let rows: Vec<SmallVec<[usize; 4]>> = footprints
        .iter()
        .enumerate()
        .map(|(s, f)| {
            f.support
                .iter()
                .map(|&(q, _)| {
                    on_qubit[q].push(s);
                    on_qubit[q].len() - 1
                })
                .collect()
        })
        .collect();

    // `blockers[blocker_start[s]..blocker_start[s + 1]]` holds gates above `s`
    // that it does not commute with. A scan on a qubit stops once its blockers
    // there take two different actions, or one `Any`, from gates that decide
    // locally: every later gate on the qubit then fails to commute with one of
    // them and waits on it already. A scan that hits the limit instead leaves a
    // `(s, qubit, row)` spill standing for every gate from `row` up.
    let mut blocker_start = Vec::with_capacity(len + 1);
    let mut blockers: Vec<usize> = Vec::new();
    let mut spills: Vec<(usize, usize, usize)> = Vec::new();
    blocker_start.push(0);
    for (s, f) in footprints.iter().enumerate() {
        for (&(q, _), &row) in f.support.iter().zip(&rows[s]) {
            let list = &on_qubit[q];
            let limit = list.len().min(row + 1 + SWEEP_SCAN_LIMIT);
            let mut covered = 0u8;
            let mut next = row + 1;
            while next < limit && covered.count_ones() < 2 {
                let above = &footprints[list[next]];
                if !f.commutes_with(above) {
                    blockers.push(list[next]);
                    if above.decides_locally() {
                        covered |= above.action_on(q).bit();
                    }
                }
                next += 1;
            }
            if covered.count_ones() < 2 && next < list.len() {
                spills.push((s, q, next));
            }
        }
        blocker_start.push(blockers.len());
    }

    // A trainable gate is evaluated one step after the last of its blockers is
    // inverted and inverted in the step it is evaluated; any other gate is
    // inverted in the step its last blocker is.
    let mut step = vec![0usize; len];
    let mut latest_from: Vec<Vec<usize>> = on_qubit.iter().map(|l| vec![0; l.len()]).collect();
    let mut spill = spills.len();
    for s in (0..len).rev() {
        let mut latest = blockers[blocker_start[s]..blocker_start[s + 1]]
            .iter()
            .map(|&i| step[i])
            .max();
        while spill > 0 && spills[spill - 1].0 == s {
            spill -= 1;
            let (_, q, row) = spills[spill];
            latest = latest.max(Some(latest_from[q][row]));
        }
        step[s] = match latest {
            Some(t) if trainable[s] => t + 1,
            Some(t) => t,
            None => 0,
        };
        for (&(q, _), &row) in footprints[s].support.iter().zip(&rows[s]) {
            let above = latest_from[q].get(row + 1).copied().unwrap_or(0);
            latest_from[q][row] = step[s].max(above);
        }
    }

    let mut needed = vec![false; len];
    let mut needed_from = vec![usize::MAX; num_qubits];
    let mut spill = 0;
    for s in 0..len {
        needed[s] = needed[s]
            || footprints[s]
                .support
                .iter()
                .zip(&rows[s])
                .any(|(&(q, _), &row)| row >= needed_from[q]);
        let waits = needed[s] || trainable[s];
        if waits {
            for &i in &blockers[blocker_start[s]..blocker_start[s + 1]] {
                needed[i] = true;
            }
        }
        while spill < spills.len() && spills[spill].0 == s {
            let (_, q, row) = spills[spill];
            if waits {
                needed_from[q] = needed_from[q].min(row);
            }
            spill += 1;
        }
    }

    let last_step = (0..len)
        .filter(|&s| trainable[s])
        .map(|s| step[s])
        .max()
        .unwrap_or(0);
    let mut evaluate: Vec<(usize, usize)> = (0..len)
        .filter(|&s| trainable[s])
        .map(|s| (step[s], s))
        .collect();
    evaluate.sort_unstable();
    let mut invert: Vec<(usize, usize)> = (0..len)
        .filter(|&s| needed[s] && step[s] < last_step)
        .map(|s| (step[s], s))
        .collect();
    invert.sort_unstable_by_key(|&(t, s)| (t, std::cmp::Reverse(s)));
    SweepPlan {
        evaluate,
        invert,
        last_step,
    }
}

/// The gates `kept` indexes, as a circuit of the original width so the fusion
/// floors read the same qubit count. Borrowed when the cone keeps every
/// instruction.
pub(crate) fn kept_subcircuit<'a>(circuit: &'a Circuit, kept: &[usize]) -> Cow<'a, Circuit> {
    if kept.len() == circuit.instructions.len() {
        return Cow::Borrowed(circuit);
    }
    let instructions = kept
        .iter()
        .map(|&i| circuit.instructions[i].clone())
        .collect();
    Cow::Owned(circuit.with_instructions(instructions))
}

/// Per-instruction flag: true if the gate lies in the Hamiltonian's inverse
/// light cone (its support is connected to some observable term through the
/// gates that follow it).
fn observable_light_cone(circuit: &Circuit, hamiltonian: &[(f64, Vec<PauliTerm>)]) -> Vec<bool> {
    let union: Vec<PauliTerm> = hamiltonian
        .iter()
        .flat_map(|(_, terms)| terms.iter().copied())
        .collect();
    inverse_light_cone(circuit, &union)
}

/// Hamiltonian terms sharing one X mask. The gather reads `phi[i ^ xmask]`
/// once per group; each `(Zmask, factor)` pair then contributes its own sign to
/// that one amplitude.
#[derive(Clone)]
pub(crate) struct TermGroup<T = Complex64> {
    pub(crate) xmask: usize,
    pub(crate) terms: Vec<(usize, T)>,
}

fn group_by_xmask<T>(
    masked: &[(f64, usize, usize, u32)],
    mut make_factor: impl FnMut(f64, u32) -> Option<T>,
) -> Vec<TermGroup<T>> {
    let mut flat: Vec<(usize, usize, T)> = masked
        .iter()
        .filter_map(|&(coeff, xmask, zmask, num_y)| {
            make_factor(coeff, num_y).map(|factor| (xmask, zmask, factor))
        })
        .collect();
    flat.sort_by_key(|&(xmask, _, _)| xmask);

    let mut groups: Vec<TermGroup<T>> = Vec::with_capacity(flat.len());
    for (xmask, zmask, factor) in flat {
        match groups.last_mut() {
            Some(group) if group.xmask == xmask => group.terms.push((zmask, factor)),
            _ => groups.push(TermGroup {
                xmask,
                terms: vec![(zmask, factor)],
            }),
        }
    }
    groups
}

/// Group masked terms by X mask, ascending, so the diagonal terms (X mask 0)
/// lead and the gather's first read is the sequential stream.
pub(crate) fn group_terms_by_xmask(
    masked: &[(f64, usize, usize, u32)],
) -> Vec<TermGroup<Complex64>> {
    group_by_xmask(masked, |coeff, num_y| {
        Some(Complex64::new(coeff, 0.0) * i_pow(num_y))
    })
}

pub(crate) fn group_real_terms_by_xmask(
    masked: &[(f64, usize, usize, u32)],
) -> Vec<TermGroup<f64>> {
    group_by_xmask(masked, |coeff, num_y| {
        if coeff == 0.0 {
            return None;
        }
        debug_assert!(num_y.is_multiple_of(2));
        let sign = if (num_y & 3) == 2 { -1.0 } else { 1.0 };
        Some(coeff * sign)
    })
}

/// Gather `|λ⟩ = Σ c_k P_k|φ⟩` over `out`, the slice of `λ` starting at `base`,
/// and return that slice's share of `Re⟨φ|λ⟩`.
///
/// Each output element is written once, from
/// `Σ_k factor_k · (-1)^popcount((i ⊕ Xmask_k) & Zmask_k) · phi[i ⊕ Xmask_k]`, so
/// the terms batch into one pass over the register instead of one scattering
/// pass each.
#[inline(always)]
pub(crate) fn gather_lambda_chunk(
    groups: &[TermGroup<Complex64>],
    phi: &[Complex64],
    base: usize,
    out: &mut [Complex64],
) -> f64 {
    let mut value = 0.0;
    for (offset, slot) in out.iter_mut().enumerate() {
        let i = base + offset;
        let mut acc = Complex64::new(0.0, 0.0);
        for group in groups {
            let j = i ^ group.xmask;
            let mut weight = Complex64::new(0.0, 0.0);
            for &(zmask, factor) in &group.terms {
                let sign = if (j & zmask).count_ones() & 1 == 1 {
                    -1.0
                } else {
                    1.0
                };
                weight += factor * sign;
            }
            // SAFETY: callers pass `out` as a chunk of a buffer of `phi`'s
            // length starting at `base`, so `i < phi.len()`, and every X mask
            // below the power-of-two `phi.len()`, so `i ^ xmask` stays in range.
            // `build_lambda_and_value_with` asserts both before it fans out.
            let amp = unsafe { *phi.get_unchecked(j) };
            acc += weight * amp;
        }
        // SAFETY: same range argument with an X mask of zero.
        let p = unsafe { *phi.get_unchecked(i) };
        value += p.re * acc.re + p.im * acc.im;
        *slot = acc;
    }
    value
}

#[inline(always)]
pub(crate) fn gather_real_lambda_chunk(
    groups: &[TermGroup<f64>],
    phi: &[f64],
    base: usize,
    out: &mut [f64],
) -> f64 {
    let mut value = 0.0;
    for (offset, slot) in out.iter_mut().enumerate() {
        let i = base + offset;
        let mut acc = 0.0;
        for group in groups {
            let j = i ^ group.xmask;
            let mut weight = 0.0;
            for &(zmask, factor) in &group.terms {
                let sign = if (j & zmask).count_ones() & 1 == 1 {
                    -1.0
                } else {
                    1.0
                };
                weight += factor * sign;
            }
            // SAFETY: `i < phi.len()` and `group.xmask < phi.len()` (power of two), asserted by caller.
            let amp = unsafe { *phi.get_unchecked(j) };
            acc += weight * amp;
        }
        // SAFETY: `i < phi.len()`.
        let p = unsafe { *phi.get_unchecked(i) };
        value += p * acc;
        *slot = acc;
    }
    value
}

pub(crate) fn build_lambda_into_with<T, G>(
    phi: &[T],
    groups: &[TermGroup<T>],
    lambda: &mut [T],
    gather_chunk: G,
) -> f64
where
    T: Copy + Send + Sync,
    G: Fn(&[TermGroup<T>], &[T], usize, &mut [T]) -> f64 + Sync,
{
    let dim = phi.len();
    assert!(
        dim == lambda.len() && dim.is_power_of_two() && groups.iter().all(|g| g.xmask < dim),
        "observable masks must index the state dimension"
    );

    #[cfg(feature = "parallel")]
    if dim >= (1 << crate::backend::PARALLEL_THRESHOLD_QUBITS) {
        use crate::backend::MIN_PAR_ELEMS;
        use rayon::prelude::*;

        return lambda
            .par_chunks_mut(MIN_PAR_ELEMS)
            .enumerate()
            .map(|(chunk, out)| gather_chunk(groups, phi, chunk * MIN_PAR_ELEMS, out))
            .sum();
    }

    gather_chunk(groups, phi, 0, lambda)
}

fn build_lambda_and_value_with<T, G>(
    phi: &[T],
    groups: &[TermGroup<T>],
    zero: T,
    backend_name: &str,
    label: &str,
    gather_chunk: G,
) -> Result<(f64, Vec<T>)>
where
    T: Copy + Send + Sync,
    G: Fn(&[TermGroup<T>], &[T], usize, &mut [T]) -> f64 + Sync,
{
    let dim = phi.len();
    let mut lambda: Vec<T> = Vec::new();
    reserve_dense_output(&mut lambda, dim, backend_name, label)?;
    lambda.resize(dim, zero);
    let value = build_lambda_into_with(phi, groups, &mut lambda, gather_chunk);
    Ok((value, lambda))
}

/// Build `|λ⟩ = Σ c_k P_k|φ⟩` into a fresh buffer and return `(⟨H⟩, |λ⟩)`,
/// where `⟨H⟩ = Re⟨φ|λ⟩`.
///
/// # Panics
///
/// If `phi`'s length is not a power of two or a term's X mask indexes past it.
pub(crate) fn build_lambda_and_value(
    phi: &[Complex64],
    masked: &[(f64, usize, usize, u32)],
) -> Result<(f64, Vec<Complex64>)> {
    let dim = phi.len();
    if dim >= crate::backend::tiled_pauli::TILE_LEN
        && masked.len() >= crate::backend::tiled_pauli::MIN_TILED_TERMS
    {
        assert!(
            dim.is_power_of_two() && masked.iter().all(|&(_, xmask, _, _)| xmask < dim),
            "observable masks must index the state dimension"
        );
        let mut lambda: Vec<Complex64> = Vec::new();
        reserve_dense_output(
            &mut lambda,
            dim,
            "Statevector",
            "adjoint gradient lambda state",
        )?;
        lambda.resize(dim, Complex64::new(0.0, 0.0));
        let value =
            crate::backend::tiled_pauli::build_lambda_and_value_tiled(phi, masked, &mut lambda);
        return Ok((value, lambda));
    }
    let groups = group_terms_by_xmask(masked);
    build_lambda_and_value_with(
        phi,
        &groups,
        Complex64::new(0.0, 0.0),
        "Statevector",
        "adjoint gradient lambda state",
        gather_lambda_chunk,
    )
}

pub(crate) fn build_lambda_and_value_real(
    phi: &[f64],
    masked: &[(f64, usize, usize, u32)],
) -> Result<(f64, Vec<f64>)> {
    let dim = phi.len();
    if dim >= crate::backend::tiled_pauli::TILE_LEN
        && masked.len() >= crate::backend::tiled_pauli::MIN_TILED_TERMS
    {
        assert!(
            dim.is_power_of_two() && masked.iter().all(|&(_, xmask, _, _)| xmask < dim),
            "observable masks must index the state dimension"
        );
        let mut lambda: Vec<f64> = Vec::new();
        reserve_dense_output(
            &mut lambda,
            dim,
            "RealStatevector",
            "real adjoint gradient lambda state",
        )?;
        lambda.resize(dim, 0.0);
        let value = crate::backend::tiled_pauli::build_real_lambda_and_value_tiled(
            phi,
            masked,
            &mut lambda,
        );
        return Ok((value, lambda));
    }
    let groups = group_real_terms_by_xmask(masked);
    build_lambda_and_value_with(
        phi,
        &groups,
        0.0,
        "RealStatevector",
        "real adjoint gradient lambda state",
        gather_real_lambda_chunk,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pauli::PauliAxis;

    #[test]
    fn cpu_real_adjoint_matches_complex_and_shift_across_tile_boundaries() {
        // 13 qubits crosses REAL_SANDWICH_TILE (2^12 = 4096), exercising q=0, q=1,
        // low-tile AVX2 (q=2..11), high-tile contiguous dot AVX2 (q=12), and odd-Y PauliRot.
        let n = 13;
        let mut c = Circuit::new(n, 0);
        for layer in 0..2 {
            for q in 0..n {
                c.add_gate(Gate::Ry(0.25 + 0.13 * ((q + 3 * layer) as f64)), &[q]);
            }
            for q in (layer % 2..n - 1).step_by(2) {
                c.add_gate(Gate::Cx, &[q, q + 1]);
            }
        }
        c.add_pauli_rotation(0.31, &[PauliTerm::y(0), PauliTerm::x(5), PauliTerm::z(12)]);
        c.add_gate(Gate::Cz, &[2, 12]);
        c.add_gate(Gate::Ry(-0.42), &[12]);

        let params = Parameters::all_rotations(&c);
        let ham = PauliObservable::from_terms([
            (0.9, vec![PauliTerm::z(0), PauliTerm::z(12)]),
            (-0.5, vec![PauliTerm::x(3), PauliTerm::x(10)]),
            (0.4, vec![PauliTerm::y(1), PauliTerm::y(8)]),
        ])
        .unwrap();

        assert!(adjoint_is_real_eligible(&c, ham.terms()));
        let real_res = run_expectation_gradient(&c, &ham, &params, 42).unwrap();

        // Compare against parameter-shift on Statevector for exact oracle parity.
        let spot = Parameters::from_links(
            [
                0,
                1,
                2,
                12,
                params.links().len() - 2,
                params.links().len() - 1,
            ]
            .into_iter()
            .enumerate()
            .map(|(slot, idx)| {
                crate::circuit::ParamLink::new(params.links()[idx].instruction, slot)
            })
            .collect(),
            6,
        );
        let shift = crate::simulate(&c)
            .backend(crate::BackendKind::Statevector)
            .seed(42)
            .expectation_gradient_shift(&ham, &spot)
            .unwrap();
        assert!((real_res.value - shift.value).abs() < 1e-12);
        for (slot, &orig_idx) in [
            0,
            1,
            2,
            12,
            params.links().len() - 2,
            params.links().len() - 1,
        ]
        .iter()
        .enumerate()
        {
            assert!(
                (real_res.gradient[orig_idx] - shift.gradient[slot]).abs() < 1e-9,
                "slot {orig_idx} mismatch: real={} shift={}",
                real_res.gradient[orig_idx],
                shift.gradient[slot]
            );
        }

        // Verify odd-Y Hamiltonian disables real-only eligibility.
        let odd_ham =
            PauliObservable::from_terms([(1.0, vec![PauliTerm::new(0, PauliAxis::Y)])]).unwrap();
        assert!(!adjoint_is_real_eligible(&c, odd_ham.terms()));
    }

    #[test]
    fn batch_phase_footprint_deduplicates_qubits_across_sweep_scan_limit() {
        use crate::gates::BatchPhaseData;

        let bp = Gate::BatchPhase(Box::new(BatchPhaseData::new([(
            0,
            Complex64::new(-1.0, 0.0),
        )])));
        let fp_with_target = Footprint::of(&bp, &[2, 0]);
        assert_eq!(fp_with_target.support.len(), 2);
        assert!(fp_with_target.support.contains(&(2, LocalAction::Z)));
        assert!(fp_with_target.support.contains(&(0, LocalAction::Z)));

        let fp_control_only = Footprint::of(&bp, &[2]);
        assert_eq!(fp_control_only.support.len(), 2);
        assert!(fp_control_only.support.contains(&(2, LocalAction::Z)));
        assert!(fp_control_only.support.contains(&(0, LocalAction::Z)));

        let mut c = Circuit::new(3, 0);
        c.add_gate(Gate::H, &[2]);
        c.add_gate(Gate::Rx(0.43), &[0]);
        for _ in 0..SWEEP_SCAN_LIMIT {
            c.add_gate(Gate::X, &[0]);
        }
        c.add_gate(bp, &[2, 0]);
        c.add_gate(Gate::Rzz(0.61), &[0, 1]);
        c.add_gate(Gate::H, &[1]);
        c.add_gate(Gate::Rx(0.29), &[1]);
        c.add_gate(Gate::H, &[1]);
        c.add_gate(Gate::Rx(-0.37), &[1]);

        let params = Parameters::all_rotations(&c);
        let ham = PauliObservable::from_terms([
            (1.0, vec![PauliTerm::z(0)]),
            (0.7, vec![PauliTerm::z(1)]),
            (0.5, vec![PauliTerm::x(0), PauliTerm::z(1)]),
            (0.4, vec![PauliTerm::y(0), PauliTerm::y(1), PauliTerm::z(2)]),
        ])
        .unwrap();

        let adj = run_expectation_gradient(&c, &ham, &params, 42).unwrap();
        let shift = crate::simulate(&c)
            .backend(crate::BackendKind::Statevector)
            .seed(42)
            .expectation_gradient_shift(&ham, &params)
            .unwrap();

        assert!((adj.value - shift.value).abs() < 1e-12);
        assert_eq!(adj.gradient.len(), shift.gradient.len());
        for (slot, (&a, &s)) in adj.gradient.iter().zip(&shift.gradient).enumerate() {
            assert!(
                (a - s).abs() < 1e-9,
                "slot {slot} mismatch: adjoint={a} shift={s}"
            );
        }
    }
}
