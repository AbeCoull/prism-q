//! Forward guide cursor, checkpoint storage, and circuit layer packing for primal-dual simulation.

use std::f64::consts::FRAC_PI_2;

use super::{ForwardGuideKind, MAX_BRANCHING_PER_LAYER, PrimalDualOptions};
use crate::backend::Backend;
use crate::backend::camps::CampsBackend;
use crate::backend::mpo::MpoBackend;
use crate::backend::mps::{MpsBackend, PAULI_I, PAULI_X, PAULI_Y, PAULI_Z, SitePauliTerm};
use crate::circuit::noise::{NoiseEvent, NoiseModel};
use crate::circuit::{Circuit, Instruction, SmallVec, smallvec};
use crate::engines::unified_pauli::lower::lower_gate_for_pauli;
use crate::engines::unified_pauli::pauli_path::{
    ChannelAction, PathOp, channel_action, validate_channel_event_qubits, validate_pauli_path_noise,
};
use crate::engines::unified_pauli::sum::SpdKey;
use crate::engines::unified_pauli::{PauliTerm, is_spd_native};
use crate::error::{PrismError, Result};

fn is_branching_op(op: &PathOp) -> bool {
    use crate::gates::Gate;
    match op {
        PathOp::Gate(gate, _) => matches!(
            gate,
            Gate::T
                | Gate::Tdg
                | Gate::Rx(_)
                | Gate::Ry(_)
                | Gate::Rz(_)
                | Gate::P(_)
                | Gate::Rzz(_)
                | Gate::PauliRot(_)
        ),
        PathOp::Channel(action, _) => match action {
            ChannelAction::Local { z_to_identity, .. } => *z_to_identity != 0.0,
            ChannelAction::Depolarizing2q { .. } => false,
            ChannelAction::Ptm1q { diagonal, .. } | ChannelAction::Ptm2q { diagonal, .. } => {
                !*diagonal
            }
        },
    }
}

pub(super) struct LayerStep {
    pub(super) forward_inst: Instruction,
    pub(super) noise_events: Vec<NoiseEvent>,
    pub(super) backward_ops: Vec<PathOp>,
}

pub(super) struct CircuitLayer {
    pub(super) steps: Vec<LayerStep>,
}

pub(super) enum ForwardSnapshot {
    Mps {
        state: MpsBackend,
        truncation_angle: f64,
    },
    Camps {
        state: Box<CampsBackend>,
        truncation_angle: f64,
    },
    Mpo {
        state: MpoBackend,
    },
}

impl ForwardSnapshot {
    pub(super) fn contract_pauli_terms<K: SpdKey>(
        &self,
        terms: &[(K, f64)],
        num_qubits: usize,
    ) -> f64 {
        if terms.is_empty() {
            return 0.0;
        }
        match self {
            ForwardSnapshot::Mps { state, .. } => {
                let site_terms =
                    to_site_pauli_terms_slice(terms, num_qubits, |q| state.site_of_logical(q));
                state.contract_pauli_sum_default(&site_terms)
            }
            ForwardSnapshot::Camps { state, .. } => {
                let words: Vec<(&[u64], &[u64], f64)> =
                    terms.iter().map(|(k, c)| (k.x(), k.z(), *c)).collect();
                state.contract_pauli_words(&words)
            }
            ForwardSnapshot::Mpo { state } => {
                let site_terms =
                    to_site_pauli_terms_slice(terms, num_qubits, |q| state.site_for_logical(q));
                state.contract_pauli_sum(&site_terms)
            }
        }
    }

    pub(super) fn trace_distance_bound(&self) -> Option<f64> {
        match self {
            ForwardSnapshot::Mps {
                truncation_angle, ..
            }
            | ForwardSnapshot::Camps {
                truncation_angle, ..
            } => Some(2.0 * truncation_angle.min(FRAC_PI_2).sin()),
            ForwardSnapshot::Mpo { .. } => None,
        }
    }
}

#[derive(Clone)]
pub(super) enum ForwardCursor {
    Mps(MpsBackend),
    Camps(Box<CampsBackend>),
    Mpo(MpoBackend),
}

impl ForwardCursor {
    pub(super) fn resolve_kind(
        requested: ForwardGuideKind,
        needs_mpo: bool,
    ) -> Result<ForwardGuideKind> {
        match (requested, needs_mpo) {
            (ForwardGuideKind::Auto, false) => Ok(ForwardGuideKind::Mps),
            (ForwardGuideKind::Auto, true) | (ForwardGuideKind::Mpo, _) => {
                Ok(ForwardGuideKind::Mpo)
            }
            (ForwardGuideKind::Mps, false) => Ok(ForwardGuideKind::Mps),
            (ForwardGuideKind::Camps, false) => Ok(ForwardGuideKind::Camps),
            (ForwardGuideKind::Mps | ForwardGuideKind::Camps, true) => {
                Err(PrismError::IncompatibleBackend {
                    backend: "primal_dual".to_string(),
                    reason: "pure-state MPS/CAMPS forward guide cannot simulate noise channels \
                             or resets; use ForwardGuideKind::Auto or ForwardGuideKind::Mpo"
                        .to_string(),
                })
            }
        }
    }

    pub(super) fn new(
        kind: ForwardGuideKind,
        num_qubits: usize,
        options: PrimalDualOptions,
    ) -> Result<Self> {
        match kind {
            ForwardGuideKind::Mps | ForwardGuideKind::Auto => {
                let mut mps = MpsBackend::new(options.seed, options.forward_max_bond_dim);
                mps.set_svd_epsilon(options.forward_svd_epsilon);
                mps.init(num_qubits, 0)?;
                Ok(Self::Mps(mps))
            }
            ForwardGuideKind::Camps => {
                let mut camps = CampsBackend::new(options.seed, options.forward_max_bond_dim);
                camps.set_svd_epsilon(options.forward_svd_epsilon);
                camps.init(num_qubits, 0)?;
                Ok(Self::Camps(Box::new(camps)))
            }
            ForwardGuideKind::Mpo => {
                let mut mpo = MpoBackend::new(options.seed, options.forward_max_bond_dim);
                mpo.set_svd_epsilon(options.forward_svd_epsilon);
                mpo.init(num_qubits, 0)?;
                Ok(Self::Mpo(mpo))
            }
        }
    }

    pub(super) fn apply_layer(&mut self, layer: &CircuitLayer) -> Result<()> {
        match self {
            Self::Mps(mps) => {
                for step in &layer.steps {
                    mps.apply(&step.forward_inst)?;
                }
            }
            Self::Camps(camps) => {
                for step in &layer.steps {
                    camps.apply(&step.forward_inst)?;
                }
            }
            Self::Mpo(mpo) => {
                for step in &layer.steps {
                    mpo.apply(&step.forward_inst)?;
                    for event in &step.noise_events {
                        mpo.apply_noise_channel(&event.channel, &event.qubits)?;
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn is_exact(&self) -> bool {
        match self {
            Self::Mps(mps) => mps.truncation_angle() == 0.0,
            Self::Camps(camps) => camps.truncation_angle() == 0.0,
            Self::Mpo(mpo) => mpo.truncation_discarded() == 0.0,
        }
    }

    pub(super) fn is_pure(&self) -> bool {
        matches!(self, Self::Mps(_) | Self::Camps(_))
    }

    pub(super) fn trace_distance_bound(&self) -> Option<f64> {
        match self {
            Self::Mps(mps) => Some(2.0 * mps.truncation_angle().min(FRAC_PI_2).sin()),
            Self::Camps(camps) => Some(2.0 * camps.truncation_angle().min(FRAC_PI_2).sin()),
            Self::Mpo(_) => None,
        }
    }

    pub(super) fn peak_bond_dim(&self) -> usize {
        match self {
            Self::Mps(mps) => mps.current_peak_bond_dim(),
            Self::Camps(camps) => camps.current_peak_bond_dim(),
            Self::Mpo(mpo) => mpo.bond_report().map_or(1, |r| r.peak),
        }
    }

    pub(super) fn observable_expectation(&self, observable: &[PauliTerm]) -> Result<f64> {
        let obs = [observable.to_vec()];
        Ok(match self {
            Self::Mps(mps) => mps.pauli_expectations(&obs)?[0],
            Self::Camps(camps) => camps.pauli_expectations(&obs)?[0],
            Self::Mpo(mpo) => mpo.pauli_expectations(&obs)?[0],
        })
    }

    pub(super) fn contract_pauli_terms<K: SpdKey>(
        &self,
        terms: &[(K, f64)],
        num_qubits: usize,
    ) -> f64 {
        if terms.is_empty() {
            return 0.0;
        }
        match self {
            Self::Mps(mps) => {
                let site_terms =
                    to_site_pauli_terms_slice(terms, num_qubits, |q| mps.site_of_logical(q));
                mps.contract_pauli_sum_default(&site_terms)
            }
            Self::Camps(camps) => {
                let words: Vec<(&[u64], &[u64], f64)> =
                    terms.iter().map(|(k, c)| (k.x(), k.z(), *c)).collect();
                camps.contract_pauli_words(&words)
            }
            Self::Mpo(mpo) => {
                let site_terms =
                    to_site_pauli_terms_slice(terms, num_qubits, |q| mpo.site_for_logical(q));
                mpo.contract_pauli_sum(&site_terms)
            }
        }
    }

    pub(super) fn to_snapshot(&self) -> ForwardSnapshot {
        match self {
            Self::Mps(mps) => ForwardSnapshot::Mps {
                state: mps.clone(),
                truncation_angle: mps.truncation_angle(),
            },
            Self::Camps(camps) => ForwardSnapshot::Camps {
                state: camps.clone(),
                truncation_angle: camps.truncation_angle(),
            },
            Self::Mpo(mpo) => ForwardSnapshot::Mpo { state: mpo.clone() },
        }
    }
}

pub(super) struct ForwardGuide {
    pub(super) snapshots: Vec<Option<ForwardSnapshot>>,
    /// Highest checkpoint index `t` where the forward guide is exact (`truncation_angle == 0`),
    /// allowing the backward pass to terminate at `t` with zero boundary error.
    pub(super) exact_prefix_layer: usize,
    pub(super) standalone_forward_value: f64,
    pub(super) peak_bond: usize,
    pub(super) num_checkpoints: usize,
    pub(super) is_pure_mps: bool,
}

pub(super) fn build_layers(
    circuit: &Circuit,
    noise: Option<&NoiseModel>,
    backend: &str,
) -> Result<(Vec<CircuitLayer>, bool)> {
    if let Some(model) = noise {
        model.validate_for(circuit)?;
        validate_pauli_path_noise(model, backend)?;
        if model
            .readout
            .iter()
            .take(circuit.num_classical_bits)
            .any(|r| r.as_ref().is_some_and(|ro| !ro.is_inert()))
        {
            return Err(PrismError::IncompatibleBackend {
                backend: backend.to_string(),
                reason: "readout error has no Pauli-basis form on an expectation value".to_string(),
            });
        }
    }

    let n = circuit.num_qubits;
    let mut qubit_layer = vec![0usize; n];
    let mut layers: Vec<CircuitLayer> = Vec::new();
    let mut layer_branches: Vec<usize> = Vec::new();
    let mut needs_mpo = noise.is_some();

    for (index, inst) in circuit.instructions.iter().enumerate() {
        let mut backward_ops = Vec::new();
        let mut touched: SmallVec<[usize; 6]> = SmallVec::new();
        let is_barrier = matches!(inst, Instruction::Barrier { .. });

        match inst {
            Instruction::Gate { gate, targets } => {
                for &q in targets {
                    if q >= n {
                        return Err(PrismError::InvalidQubit {
                            index: q,
                            register_size: n,
                        });
                    }
                    touched.push(q);
                }
                if is_spd_native(gate) {
                    backward_ops.push(PathOp::Gate(gate.clone(), targets.clone()));
                } else {
                    lower_gate_for_pauli(gate, targets, is_spd_native, &mut |g, tgts| {
                        backward_ops.push(PathOp::Gate(g, SmallVec::from_slice(tgts)));
                    })
                    .map_err(|operation| PrismError::BackendUnsupported {
                        backend: backend.to_string(),
                        operation,
                    })?;
                }
            }
            Instruction::Reset { qubit } => {
                if *qubit >= n {
                    return Err(PrismError::InvalidQubit {
                        index: *qubit,
                        register_size: n,
                    });
                }
                needs_mpo = true;
                touched.push(*qubit);
                backward_ops.push(PathOp::Channel(
                    ChannelAction::Local {
                        lambda: [0.0, 0.0, 0.0],
                        z_to_identity: 1.0,
                    },
                    smallvec![*qubit],
                ));
            }
            Instruction::Barrier { .. } => {}
            Instruction::Save { .. }
            | Instruction::Measure { .. }
            | Instruction::Conditional { .. }
            | Instruction::Region(_) => {
                return Err(PrismError::IncompatibleBackend {
                    backend: backend.to_string(),
                    reason: "primal-dual propagation requires a circuit without measurements or \
                             conditionals"
                        .to_string(),
                });
            }
        }

        let mut noise_events = Vec::new();
        if let Some(model) = noise {
            for event in model.after_gate.get(index).into_iter().flatten() {
                let Some(action) = channel_action::<f64>(&event.channel) else {
                    return Err(PrismError::BackendUnsupported {
                        backend: backend.to_string(),
                        operation: format!("channel `{:?}` has no Pauli-basis form", event.channel),
                    });
                };
                validate_channel_event_qubits(&event.qubits, action.arity(), n)?;
                for &q in &event.qubits {
                    touched.push(q);
                }
                backward_ops.push(PathOp::Channel(action, event.qubits.clone()));
                noise_events.push(event.clone());
            }
        }

        if is_barrier && noise_events.is_empty() {
            continue;
        }

        let mut layer_idx = touched.iter().map(|&q| qubit_layer[q]).max().unwrap_or(0);
        let step_branches = backward_ops.iter().filter(|op| is_branching_op(op)).count();
        while layer_idx < layers.len()
            && step_branches > 0
            && layer_branches[layer_idx] + step_branches > MAX_BRANCHING_PER_LAYER
        {
            layer_idx += 1;
        }
        while layer_idx >= layers.len() {
            layers.push(CircuitLayer { steps: Vec::new() });
            layer_branches.push(0);
        }
        layers[layer_idx].steps.push(LayerStep {
            forward_inst: inst.clone(),
            noise_events,
            backward_ops,
        });
        layer_branches[layer_idx] += step_branches;
        for &q in &touched {
            qubit_layer[q] = layer_idx + 1;
        }
    }

    Ok((layers, needs_mpo))
}

pub(super) fn build_forward_guide(
    num_qubits: usize,
    layers: &[CircuitLayer],
    observable: &[PauliTerm],
    needs_mpo: bool,
    options: PrimalDualOptions,
) -> Result<ForwardGuide> {
    let kind = ForwardCursor::resolve_kind(options.forward_guide, needs_mpo)?;
    let total_layers = layers.len();
    let mut snapshots: Vec<Option<ForwardSnapshot>> = (0..total_layers).map(|_| None).collect();
    let mut num_checkpoints = 0usize;

    let mut cursor = ForwardCursor::new(kind, num_qubits, options)?;
    let mut exact_prefix_layer = 0usize;
    let mut last_exact: Option<(usize, ForwardSnapshot)> = None;

    for (layer_idx, layer) in layers.iter().enumerate() {
        cursor.apply_layer(layer)?;
        let t = layer_idx + 1;
        if t < total_layers {
            if cursor.is_exact() {
                exact_prefix_layer = t;
                last_exact = Some((t, cursor.to_snapshot()));
            } else if t % options.checkpoint_stride == 0 {
                snapshots[t] = Some(cursor.to_snapshot());
                num_checkpoints += 1;
            }
        }
    }
    if let Some((t_ex, exact_snap)) = last_exact {
        if snapshots[t_ex].is_none() {
            num_checkpoints += 1;
        }
        snapshots[t_ex] = Some(exact_snap);
    }

    let standalone_forward_value = cursor.observable_expectation(observable)?;
    let peak_bond = cursor.peak_bond_dim();
    let is_pure_mps = cursor.is_pure();
    Ok(ForwardGuide {
        snapshots,
        exact_prefix_layer,
        standalone_forward_value,
        peak_bond,
        num_checkpoints,
        is_pure_mps,
    })
}

pub(super) fn to_site_pauli_terms_slice<K: SpdKey>(
    terms: &[(K, f64)],
    num_qubits: usize,
    site_of_logical: impl Fn(usize) -> usize,
) -> Vec<SitePauliTerm> {
    let mut out = Vec::with_capacity(terms.len());
    for (key, coeff) in terms {
        let weight = *coeff;
        if weight == 0.0 {
            continue;
        }
        let x = key.x();
        let z = key.z();
        let mut letters = vec![PAULI_I; num_qubits];
        let mut first = usize::MAX;
        let mut last = 0usize;
        for (word_idx, (&xw, &zw)) in x.iter().zip(z.iter()).enumerate() {
            let mut active = xw | zw;
            let base_q = word_idx * 64;
            while active != 0 {
                let bit = active.trailing_zeros() as usize;
                active &= active - 1;
                let q = base_q + bit;
                if q >= num_qubits {
                    break;
                }
                let xb = ((xw >> bit) & 1) != 0;
                let zb = ((zw >> bit) & 1) != 0;
                let s = site_of_logical(q);
                letters[s] = match (xb, zb) {
                    (true, false) => PAULI_X,
                    (true, true) => PAULI_Y,
                    (false, true) => PAULI_Z,
                    (false, false) => unreachable!(),
                };
                first = first.min(s);
                last = last.max(s);
            }
        }
        out.push(SitePauliTerm {
            letters,
            first,
            last,
            weight,
        });
    }
    out
}
