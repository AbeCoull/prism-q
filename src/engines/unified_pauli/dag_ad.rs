//! Compiled flat-arena Pauli-DAG reverse-mode automatic differentiation for
//! exact and truncated expectation gradients of noisy and noiseless circuits.

use num_complex::Complex64;
use smallvec::SmallVec as SmallVecArray;

use super::pauli_path::{ordered_code, pauli_letter, set_ordered_code, validate_pauli_path_noise};
use super::spd::{InlinePauli, SpdDiscardStats, SpdKey, pauli_rotation_words, with_spd_key};
use super::{
    SPD_MAX_TERMS_CEILING, check_spd_term_ceiling, clifford_conjugation_phase, is_spd_native,
    snapped_sin_cos,
};
use crate::circuit::clifford_t::lower_to_pauli_forms;
use crate::circuit::noise::{
    AnalyticalPauliChannel, NoiseChannel, NoiseModel, analytical_pauli_channel,
};
use crate::circuit::parameter::{ParamLink, Parameters, angle_of};
use crate::circuit::{Circuit, Instruction, SmallVec, smallvec};
use crate::engines::compiled::{PauliVec, flip_bit, get_bit, propagate_backward_words};
use crate::error::{PrismError, Result};
use crate::gates::{Gate, GeneratorKind};
use crate::hash::{FxBuildHasher, FxHashMap};
use crate::observable::PauliObservable;

const CONST_SLOT: u32 = 0;
const PTM_EPS_SQ: f64 = 1e-30;
const MAX_INLINE_FANIN: usize = 8;

/// Configuration for compiling a Pauli-DAG automatic differentiation arena.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PauliDagOptions {
    /// Maximum active Pauli terms kept during compilation (`0` runs exact up to the term ceiling).
    pub max_terms: usize,
    /// Minimum term weight retained when `max_terms` is nonzero.
    pub prune_threshold: f64,
}

impl Default for PauliDagOptions {
    fn default() -> Self {
        Self {
            max_terms: 4096,
            prune_threshold: 1e-12,
        }
    }
}

impl PauliDagOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_max_terms(mut self, max_terms: usize) -> Self {
        self.max_terms = max_terms;
        self
    }

    pub fn with_prune_threshold(mut self, prune_threshold: f64) -> Self {
        self.prune_threshold = prune_threshold;
        self
    }

    fn validate(&self) -> Result<()> {
        if !self.prune_threshold.is_finite() || self.prune_threshold < 0.0 {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "prune_threshold must be finite and non-negative, got {}",
                    self.prune_threshold
                ),
            });
        }
        Ok(())
    }

    fn effective_max_terms(&self) -> usize {
        if self.max_terms == 0 {
            0
        } else {
            self.max_terms.min(SPD_MAX_TERMS_CEILING)
        }
    }
}

/// Expectation value, gradient, and truncation diagnostics from a compiled Pauli-DAG evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct PauliDagGradient {
    /// Expectation value `<H>` evaluated on the compiled DAG.
    pub value: f64,
    /// Gradient `d<H>/dtheta` with one entry per declared parameter slot.
    pub gradient: Vec<f64>,
    /// Peak active Pauli term count reached during compilation.
    pub peak_terms: usize,
    /// Sum of magnitudes of Pauli coefficients discarded during compilation.
    pub l1_discarded: f64,
    /// Frobenius (L2) norm of Pauli coefficients discarded during compilation.
    pub l2_discarded: f64,
    /// True when zero terms were pruned or truncated during compilation.
    pub exact: bool,
}

#[derive(Debug, Clone, Copy)]
struct StaticEdge {
    dst: u32,
    src: u32,
    coeff: f64,
}

#[derive(Debug, Clone, Copy)]
struct RotEdge {
    dst: u32,
    src: u32,
}

#[derive(Debug, Clone, Copy)]
enum DagStep {
    Static {
        edge_start: u32,
        edge_end: u32,
    },
    Rot {
        slot: u32,
        scale: f64,
        offset: f64,
        template_angle: f64,
        cos_start: u32,
        cos_end: u32,
        sin_pos_start: u32,
        sin_pos_end: u32,
        sin_neg_start: u32,
        sin_neg_end: u32,
    },
}

/// Compiled flat-arena Pauli-DAG for O(1)-pass reverse-mode expectation gradients.
///
/// Compilation propagates the observable backward through the circuit and optional
/// noise model once, folding consecutive Clifford and channel layers into sparse linear
/// maps and stripping non-diagonal dead branches. Each [`evaluate`](Self::evaluate)
/// call runs one forward pass and one reverse adjoint sweep over contiguous `f64` arrays.
#[derive(Debug, Clone)]
pub struct PauliDagAd {
    num_params: usize,
    num_slots: usize,
    num_rot_steps: usize,
    const_offset: f64,
    readout: Vec<(u32, f64)>,
    steps: Vec<DagStep>,
    static_edges: Vec<StaticEdge>,
    cos_edges: Vec<RotEdge>,
    sin_pos_edges: Vec<RotEdge>,
    sin_neg_edges: Vec<RotEdge>,
    peak_terms: usize,
    l1_discarded: f64,
    l2_discarded: f64,
    exact: bool,
}

impl PauliDagAd {
    /// Compile `circuit`, `hamiltonian`, `params`, and optional `noise` into a reusable AD arena.
    ///
    /// # Errors
    /// Rejects circuits containing measurements, resets, conditionals, saves, regions,
    /// or `QftBlock`, unsupported noise channels or active readout error, invalid
    /// parameter links, out-of-range observable qubits, or invalid `options`.
    pub fn compile(
        circuit: &Circuit,
        hamiltonian: &PauliObservable,
        params: &Parameters,
        noise: Option<&NoiseModel>,
        options: &PauliDagOptions,
    ) -> Result<Self> {
        options.validate()?;
        params.validate(circuit)?;
        validate_hamiltonian(hamiltonian, circuit.num_qubits)?;

        let ops = build_dag_ops(circuit, params, noise)?;
        let n = circuit.num_qubits;
        with_spd_key!(n, K => compile_typed::<K>(
            n,
            hamiltonian,
            params.num_slots(),
            &ops,
            options,
        ))
    }

    /// Evaluate `<H>` and its gradient at `values`.
    ///
    /// # Errors
    /// Returns [`PrismError::InvalidParameter`] when `values.len() != self.num_params()`
    /// or any entry is non-finite.
    pub fn evaluate(&self, values: &[f64]) -> Result<PauliDagGradient> {
        if values.len() != self.num_params {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "expected {} parameter values, got {}",
                    self.num_params,
                    values.len()
                ),
            });
        }
        if let Some(i) = values.iter().position(|v| !v.is_finite()) {
            return Err(PrismError::InvalidParameter {
                message: format!(
                    "parameter value {i} is {}, expected a finite angle",
                    values[i]
                ),
            });
        }
        Ok(self.evaluate_inner(Some(values)))
    }

    /// Evaluate `<H>` and its gradient at the template circuit's compiled angles.
    pub fn evaluate_at_template(&self) -> PauliDagGradient {
        self.evaluate_inner(None)
    }

    pub fn num_params(&self) -> usize {
        self.num_params
    }

    pub fn peak_terms(&self) -> usize {
        self.peak_terms
    }

    pub fn l1_discarded(&self) -> f64 {
        self.l1_discarded
    }

    pub fn l2_discarded(&self) -> f64 {
        self.l2_discarded
    }

    pub fn is_exact(&self) -> bool {
        self.exact
    }

    fn evaluate_inner(&self, values: Option<&[f64]>) -> PauliDagGradient {
        if self.num_slots == 0 || self.readout.is_empty() {
            return PauliDagGradient {
                value: self.const_offset,
                gradient: vec![0.0; self.num_params],
                peak_terms: self.peak_terms,
                l1_discarded: self.l1_discarded,
                l2_discarded: self.l2_discarded,
                exact: self.exact,
            };
        }

        let mut vals = vec![0.0_f64; self.num_slots];
        vals[CONST_SLOT as usize] = 1.0;

        let mut trig: SmallVecArray<[(f64, f64); 64]> =
            SmallVecArray::with_capacity(self.num_rot_steps);

        for step in &self.steps {
            match *step {
                DagStep::Static {
                    edge_start,
                    edge_end,
                } => {
                    for e in &self.static_edges[edge_start as usize..edge_end as usize] {
                        vals[e.dst as usize] += e.coeff * vals[e.src as usize];
                    }
                }
                DagStep::Rot {
                    slot,
                    scale,
                    offset,
                    template_angle,
                    cos_start,
                    cos_end,
                    sin_pos_start,
                    sin_pos_end,
                    sin_neg_start,
                    sin_neg_end,
                } => {
                    let theta = match values {
                        Some(v) => scale * v[slot as usize] + offset,
                        None => template_angle,
                    };
                    let (s, c) = theta.sin_cos();
                    trig.push((s, c));
                    for e in &self.cos_edges[cos_start as usize..cos_end as usize] {
                        vals[e.dst as usize] += c * vals[e.src as usize];
                    }
                    for e in &self.sin_pos_edges[sin_pos_start as usize..sin_pos_end as usize] {
                        vals[e.dst as usize] += s * vals[e.src as usize];
                    }
                    for e in &self.sin_neg_edges[sin_neg_start as usize..sin_neg_end as usize] {
                        vals[e.dst as usize] -= s * vals[e.src as usize];
                    }
                }
            }
        }

        let mut value = self.const_offset;
        let mut adj = vec![0.0_f64; self.num_slots];
        for &(slot, w) in &self.readout {
            value += w * vals[slot as usize];
            adj[slot as usize] += w;
        }

        let mut grad = vec![0.0_f64; self.num_params];
        let mut trig_idx = trig.len();
        for step in self.steps.iter().rev() {
            match *step {
                DagStep::Static {
                    edge_start,
                    edge_end,
                } => {
                    for e in &self.static_edges[edge_start as usize..edge_end as usize] {
                        adj[e.src as usize] += e.coeff * adj[e.dst as usize];
                    }
                }
                DagStep::Rot {
                    slot,
                    scale,
                    cos_start,
                    cos_end,
                    sin_pos_start,
                    sin_pos_end,
                    sin_neg_start,
                    sin_neg_end,
                    ..
                } => {
                    trig_idx -= 1;
                    let (s, c) = trig[trig_idx];
                    let mut d_cos = 0.0_f64;
                    let mut d_sin = 0.0_f64;
                    for e in &self.cos_edges[cos_start as usize..cos_end as usize] {
                        let a = adj[e.dst as usize];
                        adj[e.src as usize] += c * a;
                        d_cos += vals[e.src as usize] * a;
                    }
                    for e in &self.sin_pos_edges[sin_pos_start as usize..sin_pos_end as usize] {
                        let a = adj[e.dst as usize];
                        adj[e.src as usize] += s * a;
                        d_sin += vals[e.src as usize] * a;
                    }
                    for e in &self.sin_neg_edges[sin_neg_start as usize..sin_neg_end as usize] {
                        let a = adj[e.dst as usize];
                        adj[e.src as usize] -= s * a;
                        d_sin -= vals[e.src as usize] * a;
                    }
                    let d_theta = d_sin * c - d_cos * s;
                    grad[slot as usize] += scale * d_theta;
                }
            }
        }

        PauliDagGradient {
            value,
            gradient: grad,
            peak_terms: self.peak_terms,
            l1_discarded: self.l1_discarded,
            l2_discarded: self.l2_discarded,
            exact: self.exact,
        }
    }
}

/// Compile and evaluate `<H>` and its gradient under `noise` at the circuit's current angles.
///
/// # Examples
///
/// ```
/// use prism_q::{
///     Circuit, Gate, NoiseModel, Parameters, PauliDagOptions, PauliObservable, PauliTerm,
///     run_noisy_expectation_gradient,
/// };
///
/// let mut circuit = Circuit::new(1, 0);
/// circuit.add_gate(Gate::Rx(0.4), &[0]);
/// let noise = NoiseModel::uniform_depolarizing(&circuit, 0.05);
/// let hamiltonian = PauliObservable::from_terms([(1.0, vec![PauliTerm::z(0)])])?;
/// let params = Parameters::all_rotations(&circuit);
/// let result = run_noisy_expectation_gradient(
///     &circuit,
///     &hamiltonian,
///     &params,
///     &noise,
///     &PauliDagOptions::default().with_max_terms(0),
/// )?;
/// assert!(result.exact);
/// # Ok::<(), prism_q::PrismError>(())
/// ```
pub fn run_noisy_expectation_gradient(
    circuit: &Circuit,
    hamiltonian: &PauliObservable,
    params: &Parameters,
    noise: &NoiseModel,
    options: &PauliDagOptions,
) -> Result<PauliDagGradient> {
    let dag = PauliDagAd::compile(circuit, hamiltonian, params, Some(noise), options)?;
    Ok(dag.evaluate_at_template())
}

type RealPtmRow1q = SmallVecArray<[(u8, f64); 4]>;
type RealPtmRow2q = Vec<(u8, f64)>;

enum HermitianChannel {
    Local {
        lambda: [f64; 3],
        z_to_identity: f64,
    },
    Depolarizing2q {
        lambda: f64,
    },
    Ptm1q {
        rows: Box<[RealPtmRow1q; 4]>,
        diagonal: bool,
    },
    Ptm2q {
        rows: Box<[RealPtmRow2q; 16]>,
        diagonal: bool,
    },
}

enum DagOp {
    StaticGate(Gate, SmallVec<[usize; 4]>),
    TrainableRot {
        gate: Gate,
        targets: SmallVec<[usize; 4]>,
        link: ParamLink,
        template_angle: f64,
    },
    Channel(HermitianChannel, SmallVec<[usize; 2]>),
}

#[inline]
fn hermitian_pauli_1q(code: usize) -> [[Complex64; 2]; 2] {
    const Z: Complex64 = Complex64::new(0.0, 0.0);
    const P: Complex64 = Complex64::new(1.0, 0.0);
    const N: Complex64 = Complex64::new(-1.0, 0.0);
    const I: Complex64 = Complex64::new(0.0, 1.0);
    const NI: Complex64 = Complex64::new(0.0, -1.0);
    match code {
        0 => [[P, Z], [Z, P]],
        1 => [[P, Z], [Z, N]],
        2 => [[Z, P], [P, Z]],
        3 => [[Z, NI], [I, Z]],
        _ => unreachable!(),
    }
}

fn hermitian_pauli_2q(code: usize) -> [[Complex64; 4]; 4] {
    let hi = hermitian_pauli_1q(code >> 2);
    let lo = hermitian_pauli_1q(code & 3);
    let mut out = [[Complex64::new(0.0, 0.0); 4]; 4];
    for r0 in 0..2 {
        for r1 in 0..2 {
            for c0 in 0..2 {
                for c1 in 0..2 {
                    out[r0 * 2 + r1][c0 * 2 + c1] = hi[r0][c0] * lo[r1][c1];
                }
            }
        }
    }
    out
}

fn build_hermitian_ptm_1q(kraus: &[[[Complex64; 2]; 2]]) -> HermitianChannel {
    let basis: [[[Complex64; 2]; 2]; 4] = std::array::from_fn(hermitian_pauli_1q);
    let mut rows: [RealPtmRow1q; 4] = Default::default();
    let mut diagonal = true;

    for (a, oa) in basis.iter().enumerate() {
        let mut adj = [[Complex64::new(0.0, 0.0); 2]; 2];
        for k in kraus {
            let mut oak = [[Complex64::new(0.0, 0.0); 2]; 2];
            for r in 0..2 {
                for c in 0..2 {
                    oak[r][c] = oa[r][0] * k[0][c] + oa[r][1] * k[1][c];
                }
            }
            for r in 0..2 {
                for c in 0..2 {
                    adj[r][c] += k[0][r].conj() * oak[0][c] + k[1][r].conj() * oak[1][c];
                }
            }
        }
        for (b, ob) in basis.iter().enumerate() {
            let mut tr = Complex64::new(0.0, 0.0);
            for r in 0..2 {
                for c in 0..2 {
                    tr += ob[r][c].conj() * adj[r][c];
                }
            }
            let entry = tr.re * 0.5;
            if entry * entry > PTM_EPS_SQ {
                if b != a {
                    diagonal = false;
                }
                rows[a].push((b as u8, entry));
            }
        }
    }

    HermitianChannel::Ptm1q {
        rows: Box::new(rows),
        diagonal,
    }
}

fn build_hermitian_ptm_2q(kraus: &[[[Complex64; 4]; 4]]) -> HermitianChannel {
    let basis: [[[Complex64; 4]; 4]; 16] = std::array::from_fn(hermitian_pauli_2q);
    let mut rows: [Vec<(u8, f64)>; 16] = std::array::from_fn(|_| Vec::new());
    let mut diagonal = true;

    for (a, oa) in basis.iter().enumerate() {
        let mut adj = [[Complex64::new(0.0, 0.0); 4]; 4];
        for k in kraus {
            let mut oak = [[Complex64::new(0.0, 0.0); 4]; 4];
            for r in 0..4 {
                for m in 0..4 {
                    let o_rm = oa[r][m];
                    if o_rm == Complex64::new(0.0, 0.0) {
                        continue;
                    }
                    for c in 0..4 {
                        oak[r][c] += o_rm * k[m][c];
                    }
                }
            }
            for r in 0..4 {
                for m in 0..4 {
                    let kd_rm = k[m][r].conj();
                    if kd_rm == Complex64::new(0.0, 0.0) {
                        continue;
                    }
                    for c in 0..4 {
                        adj[r][c] += kd_rm * oak[m][c];
                    }
                }
            }
        }
        for (b, ob) in basis.iter().enumerate() {
            let mut tr = Complex64::new(0.0, 0.0);
            for r in 0..4 {
                for c in 0..4 {
                    tr += ob[r][c].conj() * adj[r][c];
                }
            }
            let entry = tr.re * 0.25;
            if entry * entry > PTM_EPS_SQ {
                if b != a {
                    diagonal = false;
                }
                rows[a].push((b as u8, entry));
            }
        }
    }

    HermitianChannel::Ptm2q {
        rows: Box::new(rows),
        diagonal,
    }
}

fn hermitian_channel(channel: &NoiseChannel) -> Option<HermitianChannel> {
    if let Some(form) = analytical_pauli_channel(channel) {
        return Some(match form {
            AnalyticalPauliChannel::Local1q { lambda, z_shift } => HermitianChannel::Local {
                lambda,
                z_to_identity: z_shift,
            },
            AnalyticalPauliChannel::Depolarizing2q { lambda } => {
                HermitianChannel::Depolarizing2q { lambda }
            }
        });
    }
    match channel {
        NoiseChannel::Custom { kraus } => Some(build_hermitian_ptm_1q(kraus)),
        NoiseChannel::Kraus2q { kraus } => Some(build_hermitian_ptm_2q(kraus)),
        _ => None,
    }
}

fn validate_hamiltonian(hamiltonian: &PauliObservable, num_qubits: usize) -> Result<()> {
    for (_, factors) in hamiltonian.terms() {
        for term in factors {
            if term.qubit >= num_qubits {
                return Err(PrismError::InvalidQubit {
                    index: term.qubit,
                    register_size: num_qubits,
                });
            }
        }
    }
    Ok(())
}

fn build_dag_ops(
    circuit: &Circuit,
    params: &Parameters,
    noise: Option<&NoiseModel>,
) -> Result<Vec<DagOp>> {
    if let Some(noise_model) = noise {
        validate_pauli_path_noise(noise_model, "PauliDagAd")?;
        if noise_model
            .readout
            .iter()
            .take(circuit.num_classical_bits)
            .any(|r| r.as_ref().is_some_and(|ro| !ro.is_inert()))
        {
            return Err(PrismError::IncompatibleBackend {
                backend: "PauliDagAd".into(),
                reason: "readout error has no Pauli-basis form on an expectation value; drop it \
                         from the model or use shots"
                    .into(),
            });
        }
    }

    let mut link_at: Vec<Option<ParamLink>> = vec![None; circuit.instructions.len()];
    for &link in params.links() {
        link_at[link.instruction] = Some(link);
    }

    let mut ops = Vec::with_capacity(circuit.instructions.len() * 2);
    for (index, inst) in circuit.instructions.iter().enumerate() {
        match inst {
            Instruction::Gate {
                gate: Gate::QftBlock { .. },
                ..
            } => {
                return Err(PrismError::IncompatibleBackend {
                    backend: "PauliDagAd".into(),
                    reason:
                        "Pauli-DAG gradients do not support QftBlock; expand it to primitive gates first"
                            .into(),
                });
            }
            Instruction::Gate { gate, targets } => {
                if let Some(link) = link_at[index] {
                    ops.push(DagOp::TrainableRot {
                        gate: gate.clone(),
                        targets: targets.clone(),
                        link,
                        template_angle: angle_of(inst),
                    });
                } else if is_spd_native(gate) {
                    ops.push(DagOp::StaticGate(gate.clone(), targets.clone()));
                } else {
                    lower_to_pauli_forms(gate, targets, &mut |g, tgts| {
                        ops.push(DagOp::StaticGate(g, SmallVec::from_slice(tgts)));
                    })
                    .map_err(|operation| PrismError::BackendUnsupported {
                        backend: "PauliDagAd".into(),
                        operation,
                    })?;
                }
            }
            Instruction::Barrier { .. } => {}
            Instruction::Save { .. }
            | Instruction::Measure { .. }
            | Instruction::Reset { .. }
            | Instruction::Conditional { .. }
            | Instruction::Region(_) => {
                return Err(PrismError::IncompatibleBackend {
                    backend: "PauliDagAd".into(),
                    reason: "Pauli-DAG gradients require a unitary circuit without measurements, \
                             resets, or conditionals"
                        .into(),
                });
            }
        }

        if let Some(noise_model) = noise {
            for event in noise_model.after_gate.get(index).into_iter().flatten() {
                for &q in &event.qubits {
                    if q >= circuit.num_qubits {
                        return Err(PrismError::InvalidQubit {
                            index: q,
                            register_size: circuit.num_qubits,
                        });
                    }
                }
                let Some(action) = hermitian_channel(&event.channel) else {
                    return Err(PrismError::BackendUnsupported {
                        backend: "PauliDagAd".into(),
                        operation: format!(
                            "channel `{:?}` has no Pauli-basis form; use BackendKind::DensityMatrix",
                            event.channel
                        ),
                    });
                };
                ops.push(DagOp::Channel(action, event.qubits.clone()));
            }
        }
    }

    Ok(ops)
}

type Deps = SmallVecArray<[(u32, f64); 2]>;

struct ActiveTerm<K> {
    pauli: K,
    val: f64,
    dmag: f64,
    deps: Deps,
}

#[inline]
fn scale_deps(deps: &mut Deps, factor: f64) {
    if factor == 0.0 {
        deps.clear();
    } else if factor != 1.0 {
        for (_, w) in deps.iter_mut() {
            *w *= factor;
        }
    }
}

#[inline]
fn add_scaled_deps(dst: &mut Deps, src: &[(u32, f64)], factor: f64) {
    if factor == 0.0 {
        return;
    }
    for &(slot, w) in src {
        let contrib = w * factor;
        if contrib == 0.0 {
            continue;
        }
        if let Some(existing) = dst.iter_mut().find(|(s, _)| *s == slot) {
            existing.1 += contrib;
        } else {
            dst.push((slot, contrib));
        }
    }
    dst.retain(|(_, w)| *w != 0.0);
}

#[inline]
fn scaled_deps(src: &[(u32, f64)], factor: f64) -> Deps {
    let mut out = Deps::new();
    if factor == 0.0 {
        return out;
    }
    for &(slot, w) in src {
        let contrib = w * factor;
        if contrib != 0.0 {
            out.push((slot, contrib));
        }
    }
    out
}

#[inline(always)]
fn hermitian_clifford_backward<K: SpdKey>(pauli: &mut K, gate: &Gate, targets: &[usize]) -> f64 {
    let mut y_before: i32 = 0;
    for &q in targets {
        y_before += i32::from(get_bit(pauli.x(), q) && get_bit(pauli.z(), q));
    }
    let phase = clifford_conjugation_phase(gate, targets, pauli.x(), pauli.z());
    let (x, z) = pauli.words_mut();
    propagate_backward_words(x, z, gate, targets);
    let mut y_after: i32 = 0;
    for &q in targets {
        y_after += i32::from(get_bit(pauli.x(), q) && get_bit(pauli.z(), q));
    }
    let dy = (y_before - y_after).rem_euclid(4);
    let adjusted = match dy {
        0 => phase,
        1 => Complex64::new(-phase.im, phase.re),
        2 => -phase,
        _ => Complex64::new(phase.im, -phase.re),
    };
    adjusted.re
}

#[inline(always)]
fn anticommutes_with<K: SpdKey>(pauli: &K, gx: &[u64], gz: &[u64]) -> bool {
    let overlap = pauli
        .x()
        .iter()
        .zip(pauli.z())
        .zip(gx.iter().zip(gz))
        .fold(0u64, |acc, ((&qx, &qz), (&px, &pz))| {
            acc ^ (qx & pz) ^ (qz & px)
        });
    overlap.count_ones() & 1 == 1
}

#[inline(always)]
fn xor_key<K: SpdKey>(pauli: &mut K, gx: &[u64], gz: &[u64]) {
    let (x, z) = pauli.words_mut();
    for (w, &p) in x.iter_mut().zip(gx) {
        *w ^= p;
    }
    for (w, &p) in z.iter_mut().zip(gz) {
        *w ^= p;
    }
}

/// Real sign `s(P, G) in {+1, -1}` satisfying `-i P G = s(P, G) (P xor G)` in the
/// Hermitian Pauli basis `P(x, z) = i^|x & z| X^x Z^z`.
#[inline(always)]
fn hermitian_rot_sign<K: SpdKey>(pauli: &K, gx: &[u64], gz: &[u64], g_num_y: u32) -> f64 {
    let mut y_p = 0i32;
    let mut y_q = 0i32;
    let mut passed = 0u32;
    for (((&px, &pz), &gxw), &gzw) in pauli.x().iter().zip(pauli.z()).zip(gx).zip(gz) {
        y_p += (px & pz).count_ones() as i32;
        y_q += ((px ^ gxw) & (pz ^ gzw)).count_ones() as i32;
        passed += (pz & gxw).count_ones();
    }
    let exp = (y_p + g_num_y as i32 - y_q - 1 + 2 * (passed as i32)).rem_euclid(4);
    debug_assert!(exp == 0 || exp == 2);
    if exp == 0 { 1.0 } else { -1.0 }
}

type WordVec = SmallVec<[u64; 2]>;

struct StaticRotation {
    gx: WordVec,
    gz: WordVec,
    num_y: u32,
    theta: f64,
}

fn generator_words(
    kind: GeneratorKind<'_>,
    targets: &[usize],
    num_words: usize,
) -> (WordVec, WordVec, u32) {
    match kind {
        GeneratorKind::RotX => {
            let mut gx = smallvec![0u64; num_words];
            flip_bit(&mut gx, targets[0]);
            (gx, smallvec![0u64; num_words], 0)
        }
        GeneratorKind::RotY => {
            let mut gx = smallvec![0u64; num_words];
            let mut gz = smallvec![0u64; num_words];
            flip_bit(&mut gx, targets[0]);
            flip_bit(&mut gz, targets[0]);
            (gx, gz, 1)
        }
        GeneratorKind::RotZ | GeneratorKind::Phase => {
            let mut gz = smallvec![0u64; num_words];
            flip_bit(&mut gz, targets[0]);
            (smallvec![0u64; num_words], gz, 0)
        }
        GeneratorKind::RotZz => {
            let mut gz = smallvec![0u64; num_words];
            flip_bit(&mut gz, targets[0]);
            flip_bit(&mut gz, targets[1]);
            (smallvec![0u64; num_words], gz, 0)
        }
        GeneratorKind::RotPauli(axes) => pauli_rotation_words(num_words, targets, axes),
    }
}

fn static_rotation_spec(
    gate: &Gate,
    targets: &[usize],
    num_words: usize,
) -> Option<StaticRotation> {
    if let Some(kind) = gate.pauli_generator() {
        let theta = gate.angle().expect("pauli_generator implies an angle");
        let (gx, gz, num_y) = generator_words(kind, targets, num_words);
        return Some(StaticRotation {
            gx,
            gz,
            num_y,
            theta,
        });
    }
    if matches!(gate, Gate::T) {
        let mut gz = smallvec![0u64; num_words];
        flip_bit(&mut gz, targets[0]);
        return Some(StaticRotation {
            gx: smallvec![0u64; num_words],
            gz,
            num_y: 0,
            theta: std::f64::consts::FRAC_PI_4,
        });
    }
    if matches!(gate, Gate::Tdg) {
        let mut gz = smallvec![0u64; num_words];
        flip_bit(&mut gz, targets[0]);
        return Some(StaticRotation {
            gx: smallvec![0u64; num_words],
            gz,
            num_y: 0,
            theta: -std::f64::consts::FRAC_PI_4,
        });
    }
    None
}

struct ArenaBuilder {
    next_slot: u32,
    steps: Vec<DagStep>,
    static_edges: Vec<StaticEdge>,
    cos_edges: Vec<RotEdge>,
    sin_pos_edges: Vec<RotEdge>,
    sin_neg_edges: Vec<RotEdge>,
}

impl ArenaBuilder {
    fn new() -> Self {
        Self {
            next_slot: CONST_SLOT + 1,
            steps: Vec::new(),
            static_edges: Vec::new(),
            cos_edges: Vec::new(),
            sin_pos_edges: Vec::new(),
            sin_neg_edges: Vec::new(),
        }
    }

    #[inline]
    fn alloc_slot(&mut self) -> Result<u32> {
        let id = self.next_slot;
        self.next_slot = id
            .checked_add(1)
            .ok_or_else(|| PrismError::BackendUnsupported {
                backend: "PauliDagAd".into(),
                operation: "compiled Pauli-DAG arena exceeded u32::MAX slots".into(),
            })?;
        Ok(id)
    }

    fn flush_term_deps<K>(&mut self, terms: &mut [ActiveTerm<K>], indices: &[usize]) -> Result<()> {
        let edge_start =
            u32::try_from(self.static_edges.len()).map_err(|_| PrismError::BackendUnsupported {
                backend: "PauliDagAd".into(),
                operation: "compiled Pauli-DAG arena exceeded u32::MAX edges".into(),
            })?;
        for &idx in indices {
            let term = &mut terms[idx];
            if term.deps.len() == 1 && term.deps[0].1 == 1.0 {
                continue;
            }
            let dst = self.alloc_slot()?;
            for &(src, coeff) in &term.deps {
                self.static_edges.push(StaticEdge { dst, src, coeff });
            }
            term.deps.clear();
            term.deps.push((dst, 1.0));
        }
        let edge_end =
            u32::try_from(self.static_edges.len()).map_err(|_| PrismError::BackendUnsupported {
                backend: "PauliDagAd".into(),
                operation: "compiled Pauli-DAG arena exceeded u32::MAX edges".into(),
            })?;
        if edge_end > edge_start {
            self.steps.push(DagStep::Static {
                edge_start,
                edge_end,
            });
        }
        Ok(())
    }

    fn maybe_flush_fanin<K>(&mut self, terms: &mut [ActiveTerm<K>]) -> Result<()> {
        let mut total = 0usize;
        let mut wide = false;
        for t in terms.iter() {
            let len = t.deps.len();
            total += len;
            if len > MAX_INLINE_FANIN {
                wide = true;
            }
        }
        if !wide && total <= 4 * terms.len().max(32) {
            return Ok(());
        }
        let edge_start =
            u32::try_from(self.static_edges.len()).map_err(|_| PrismError::BackendUnsupported {
                backend: "PauliDagAd".into(),
                operation: "compiled Pauli-DAG arena exceeded u32::MAX edges".into(),
            })?;
        for t in terms.iter_mut() {
            if t.deps.len() <= 1 && t.deps.first().is_none_or(|&(_, w)| w == 1.0) {
                continue;
            }
            let dst = self.alloc_slot()?;
            for &(src, coeff) in &t.deps {
                self.static_edges.push(StaticEdge { dst, src, coeff });
            }
            t.deps.clear();
            t.deps.push((dst, 1.0));
        }
        let edge_end =
            u32::try_from(self.static_edges.len()).map_err(|_| PrismError::BackendUnsupported {
                backend: "PauliDagAd".into(),
                operation: "compiled Pauli-DAG arena exceeded u32::MAX edges".into(),
            })?;
        if edge_end > edge_start {
            self.steps.push(DagStep::Static {
                edge_start,
                edge_end,
            });
        }
        Ok(())
    }
}

struct CompileScratch<K> {
    in_support: Vec<usize>,
    partner: Vec<usize>,
    probe: K,
    index: FxHashMap<K, usize>,
}

impl<K: SpdKey> CompileScratch<K> {
    fn new(num_words: usize) -> Self {
        let zeros: SmallVec<[u64; 2]> = smallvec![0u64; num_words];
        Self {
            in_support: Vec::new(),
            partner: Vec::new(),
            probe: K::from_words(&zeros, &zeros),
            index: FxHashMap::with_hasher(FxBuildHasher),
        }
    }
}

fn compile_typed<K: SpdKey>(
    num_qubits: usize,
    hamiltonian: &PauliObservable,
    num_params: usize,
    ops: &[DagOp],
    options: &PauliDagOptions,
) -> Result<PauliDagAd> {
    let num_words = num_qubits.div_ceil(64).max(1);
    let zeros: SmallVec<[u64; 2]> = smallvec![0u64; num_words];

    let mut terms: Vec<ActiveTerm<K>> = Vec::with_capacity(hamiltonian.num_terms());
    for (coeff, factors) in hamiltonian.terms() {
        if *coeff == 0.0 {
            continue;
        }
        let mut key = K::from_words(&zeros, &zeros);
        let (x, z) = key.words_mut();
        for factor in factors {
            match factor.axis {
                super::PauliAxis::X => flip_bit(x, factor.qubit),
                super::PauliAxis::Z => flip_bit(z, factor.qubit),
                super::PauliAxis::Y => {
                    flip_bit(x, factor.qubit);
                    flip_bit(z, factor.qubit);
                }
            }
        }
        let mut deps = Deps::new();
        deps.push((CONST_SLOT, *coeff));
        terms.push(ActiveTerm {
            pauli: key,
            val: *coeff,
            dmag: 0.0,
            deps,
        });
    }

    let max_terms = options.effective_max_terms();
    let prune_threshold = options.prune_threshold;
    let mut discard = SpdDiscardStats::default();
    let mut any_pruned = false;

    enforce_pruning(
        &mut terms,
        max_terms,
        prune_threshold,
        &mut discard,
        &mut any_pruned,
    )?;
    let mut peak_terms = terms.len();

    let mut builder = ArenaBuilder::new();
    let mut scratch = CompileScratch::<K>::new(num_words);

    for op in ops.iter().rev() {
        if terms.is_empty() {
            break;
        }
        match op {
            DagOp::StaticGate(gate, targets) => {
                if let Some(rot) = static_rotation_spec(gate, targets, num_words) {
                    apply_static_rotation(
                        &mut terms,
                        &mut scratch,
                        &rot.gx,
                        &rot.gz,
                        rot.num_y,
                        rot.theta,
                    );
                    builder.maybe_flush_fanin(&mut terms)?;
                } else {
                    for t in &mut terms {
                        let sign = hermitian_clifford_backward(&mut t.pauli, gate, targets);
                        if sign < 0.0 {
                            t.val = -t.val;
                            scale_deps(&mut t.deps, -1.0);
                        }
                    }
                }
            }
            DagOp::TrainableRot {
                gate,
                targets,
                link,
                template_angle,
            } => {
                let kind = gate
                    .pauli_generator()
                    .expect("validated trainable gate carries a Pauli generator");
                let (gx, gz, num_y) = generator_words(kind, targets, num_words);
                apply_trainable_rotation(
                    &mut terms,
                    &mut builder,
                    &mut scratch,
                    &gx,
                    &gz,
                    num_y,
                    *link,
                    *template_angle,
                )?;
            }
            DagOp::Channel(action, qubits) => {
                let mixed = apply_channel(&mut terms, &mut scratch, action, qubits);
                if mixed {
                    builder.maybe_flush_fanin(&mut terms)?;
                }
            }
        }

        enforce_pruning(
            &mut terms,
            max_terms,
            prune_threshold,
            &mut discard,
            &mut any_pruned,
        )?;
        peak_terms = peak_terms.max(terms.len());
    }

    let mut const_offset = 0.0_f64;
    let mut readout_map: FxHashMap<u32, f64> = FxHashMap::with_hasher(FxBuildHasher);
    for t in &terms {
        if t.pauli.x().iter().all(|&w| w == 0) {
            for &(slot, w) in &t.deps {
                if slot == CONST_SLOT {
                    const_offset += w;
                } else {
                    *readout_map.entry(slot).or_insert(0.0) += w;
                }
            }
        }
    }

    let mut raw_readout: Vec<(u32, f64)> =
        readout_map.into_iter().filter(|&(_, w)| w != 0.0).collect();
    raw_readout.sort_unstable_by_key(|&(slot, _)| slot);

    Ok(compact_arena(
        num_params,
        const_offset,
        raw_readout,
        builder,
        peak_terms,
        discard.total_discarded,
        discard.l2_discarded(),
        !any_pruned,
    ))
}

fn enforce_pruning<K>(
    terms: &mut Vec<ActiveTerm<K>>,
    max_terms: usize,
    prune_threshold: f64,
    discard: &mut SpdDiscardStats,
    any_pruned: &mut bool,
) -> Result<()> {
    if max_terms == 0 {
        check_spd_term_ceiling(terms.len(), "PauliDagAd")?;
        return Ok(());
    }
    if prune_threshold > 0.0 {
        terms.retain(|t| {
            if t.val.abs() < prune_threshold && t.dmag < prune_threshold {
                discard.record_real(t.val);
                *any_pruned = true;
                false
            } else {
                true
            }
        });
    }
    if terms.len() > max_terms {
        let surplus = terms.len() - max_terms;
        terms.select_nth_unstable_by(surplus - 1, |a, b| {
            a.val.abs().max(a.dmag).total_cmp(&b.val.abs().max(b.dmag))
        });
        for dropped in terms.drain(..surplus) {
            discard.record_real(dropped.val);
        }
        *any_pruned = true;
    }
    Ok(())
}

fn apply_static_rotation<K: SpdKey>(
    terms: &mut Vec<ActiveTerm<K>>,
    scratch: &mut CompileScratch<K>,
    gx: &[u64],
    gz: &[u64],
    num_y: u32,
    theta: f64,
) {
    let (sin, cos) = snapped_sin_cos(theta);
    if sin == 0.0 {
        if cos != 1.0 {
            for t in terms.iter_mut() {
                if anticommutes_with(&t.pauli, gx, gz) {
                    t.val *= cos;
                    scale_deps(&mut t.deps, cos);
                }
            }
        }
        return;
    }

    scratch.in_support.clear();
    scratch.in_support.extend(
        terms
            .iter()
            .enumerate()
            .filter(|(_, t)| anticommutes_with(&t.pauli, gx, gz))
            .map(|(i, _)| i),
    );
    if scratch.in_support.is_empty() {
        return;
    }

    scratch.partner.clear();
    if scratch.in_support.len() > 1 {
        scratch.index.clear();
        scratch.index.reserve(scratch.in_support.len());
        for &i in &scratch.in_support {
            scratch.index.insert(terms[i].pauli.clone(), i);
        }
        for &i in &scratch.in_support {
            scratch.probe.clone_from(&terms[i].pauli);
            xor_key(&mut scratch.probe, gx, gz);
            scratch.partner.push(
                scratch
                    .index
                    .get(&scratch.probe)
                    .copied()
                    .unwrap_or(usize::MAX),
            );
        }
    } else {
        scratch.partner.resize(scratch.in_support.len(), usize::MAX);
    }

    for k in 0..scratch.in_support.len() {
        let i = scratch.in_support[k];
        let j = scratch.partner[k];
        if j != usize::MAX {
            if i < j {
                let s_i = hermitian_rot_sign(&terms[i].pauli, gx, gz, num_y);
                let (vi, vj) = (terms[i].val, terms[j].val);
                let (di, dj) = (terms[i].dmag, terms[j].dmag);
                let deps_i = terms[i].deps.clone();
                let deps_j = terms[j].deps.clone();

                terms[i].val = vi * cos - s_i * vj * sin;
                terms[j].val = vj * cos + s_i * vi * sin;
                terms[i].dmag = (di * cos).hypot(dj * sin);
                terms[j].dmag = (dj * cos).hypot(di * sin);

                let mut new_i = scaled_deps(&deps_i, cos);
                add_scaled_deps(&mut new_i, &deps_j, -s_i * sin);
                let mut new_j = scaled_deps(&deps_j, cos);
                add_scaled_deps(&mut new_j, &deps_i, s_i * sin);
                terms[i].deps = new_i;
                terms[j].deps = new_j;
            }
        } else if cos == 0.0 {
            let s_i = hermitian_rot_sign(&terms[i].pauli, gx, gz, num_y);
            xor_key(&mut terms[i].pauli, gx, gz);
            terms[i].val *= s_i * sin;
            terms[i].dmag *= sin.abs();
            scale_deps(&mut terms[i].deps, s_i * sin);
        } else {
            let s_i = hermitian_rot_sign(&terms[i].pauli, gx, gz, num_y);
            let mut flipped_pauli = terms[i].pauli.clone();
            xor_key(&mut flipped_pauli, gx, gz);
            let flipped_val = terms[i].val * (s_i * sin);
            let flipped_dmag = terms[i].dmag * sin.abs();
            let flipped_deps = scaled_deps(&terms[i].deps, s_i * sin);

            terms[i].val *= cos;
            terms[i].dmag *= cos.abs();
            scale_deps(&mut terms[i].deps, cos);
            terms.push(ActiveTerm {
                pauli: flipped_pauli,
                val: flipped_val,
                dmag: flipped_dmag,
                deps: flipped_deps,
            });
        }
    }

    terms.retain(|t| !t.deps.is_empty());
}

#[allow(clippy::too_many_arguments)]
fn apply_trainable_rotation<K: SpdKey>(
    terms: &mut Vec<ActiveTerm<K>>,
    builder: &mut ArenaBuilder,
    scratch: &mut CompileScratch<K>,
    gx: &[u64],
    gz: &[u64],
    num_y: u32,
    link: ParamLink,
    template_angle: f64,
) -> Result<()> {
    scratch.in_support.clear();
    scratch.in_support.extend(
        terms
            .iter()
            .enumerate()
            .filter(|(_, t)| anticommutes_with(&t.pauli, gx, gz))
            .map(|(i, _)| i),
    );
    if scratch.in_support.is_empty() {
        return Ok(());
    }

    builder.flush_term_deps(terms, &scratch.in_support)?;

    scratch.partner.clear();
    if scratch.in_support.len() > 1 {
        scratch.index.clear();
        scratch.index.reserve(scratch.in_support.len());
        for &i in &scratch.in_support {
            scratch.index.insert(terms[i].pauli.clone(), i);
        }
        for &i in &scratch.in_support {
            scratch.probe.clone_from(&terms[i].pauli);
            xor_key(&mut scratch.probe, gx, gz);
            scratch.partner.push(
                scratch
                    .index
                    .get(&scratch.probe)
                    .copied()
                    .unwrap_or(usize::MAX),
            );
        }
    } else {
        scratch.partner.resize(scratch.in_support.len(), usize::MAX);
    }

    let (s0, c0) = template_angle.sin_cos();
    let cos_start = u32::try_from(builder.cos_edges.len()).map_err(edge_overflow)?;
    let sin_pos_start = u32::try_from(builder.sin_pos_edges.len()).map_err(edge_overflow)?;
    let sin_neg_start = u32::try_from(builder.sin_neg_edges.len()).map_err(edge_overflow)?;

    for k in 0..scratch.in_support.len() {
        let i = scratch.in_support[k];
        let j = scratch.partner[k];
        if j != usize::MAX {
            if i < j {
                let u_i = terms[i].deps[0].0;
                let u_j = terms[j].deps[0].0;
                let s_i = hermitian_rot_sign(&terms[i].pauli, gx, gz, num_y);
                let dst_i = builder.alloc_slot()?;
                let dst_j = builder.alloc_slot()?;

                builder.cos_edges.push(RotEdge {
                    dst: dst_i,
                    src: u_i,
                });
                builder.cos_edges.push(RotEdge {
                    dst: dst_j,
                    src: u_j,
                });
                if s_i > 0.0 {
                    builder.sin_neg_edges.push(RotEdge {
                        dst: dst_i,
                        src: u_j,
                    });
                    builder.sin_pos_edges.push(RotEdge {
                        dst: dst_j,
                        src: u_i,
                    });
                } else {
                    builder.sin_pos_edges.push(RotEdge {
                        dst: dst_i,
                        src: u_j,
                    });
                    builder.sin_neg_edges.push(RotEdge {
                        dst: dst_j,
                        src: u_i,
                    });
                }

                let (vi, vj) = (terms[i].val, terms[j].val);
                let (di, dj) = (terms[i].dmag, terms[j].dmag);
                terms[i].val = vi * c0 - s_i * vj * s0;
                terms[j].val = vj * c0 + s_i * vi * s0;
                let d_self_i = (-vi * s0 - s_i * vj * c0).abs();
                let d_self_j = (-vj * s0 + s_i * vi * c0).abs();
                terms[i].dmag = (di * c0).hypot(dj * s0).max(d_self_i);
                terms[j].dmag = (dj * c0).hypot(di * s0).max(d_self_j);
                terms[i].deps.clear();
                terms[i].deps.push((dst_i, 1.0));
                terms[j].deps.clear();
                terms[j].deps.push((dst_j, 1.0));
            }
        } else {
            let u_i = terms[i].deps[0].0;
            let s_i = hermitian_rot_sign(&terms[i].pauli, gx, gz, num_y);
            let dst_keep = builder.alloc_slot()?;
            let dst_flip = builder.alloc_slot()?;

            builder.cos_edges.push(RotEdge {
                dst: dst_keep,
                src: u_i,
            });
            if s_i > 0.0 {
                builder.sin_pos_edges.push(RotEdge {
                    dst: dst_flip,
                    src: u_i,
                });
            } else {
                builder.sin_neg_edges.push(RotEdge {
                    dst: dst_flip,
                    src: u_i,
                });
            }

            let mut flipped_pauli = terms[i].pauli.clone();
            xor_key(&mut flipped_pauli, gx, gz);
            let (vi, di) = (terms[i].val, terms[i].dmag);

            terms[i].val = vi * c0;
            terms[i].dmag = (di * c0.abs()).max((vi * s0).abs());
            terms[i].deps.clear();
            terms[i].deps.push((dst_keep, 1.0));

            let mut flipped_deps = Deps::new();
            flipped_deps.push((dst_flip, 1.0));
            terms.push(ActiveTerm {
                pauli: flipped_pauli,
                val: s_i * vi * s0,
                dmag: (di * s0.abs()).max((vi * c0).abs()),
                deps: flipped_deps,
            });
        }
    }

    let cos_end = u32::try_from(builder.cos_edges.len()).map_err(edge_overflow)?;
    let sin_pos_end = u32::try_from(builder.sin_pos_edges.len()).map_err(edge_overflow)?;
    let sin_neg_end = u32::try_from(builder.sin_neg_edges.len()).map_err(edge_overflow)?;
    let slot = u32::try_from(link.slot).map_err(|_| PrismError::InvalidParameter {
        message: format!("parameter slot {} exceeds u32::MAX", link.slot),
    })?;

    builder.steps.push(DagStep::Rot {
        slot,
        scale: link.scale,
        offset: link.offset,
        template_angle,
        cos_start,
        cos_end,
        sin_pos_start,
        sin_pos_end,
        sin_neg_start,
        sin_neg_end,
    });
    Ok(())
}

fn edge_overflow(_: std::num::TryFromIntError) -> PrismError {
    PrismError::BackendUnsupported {
        backend: "PauliDagAd".into(),
        operation: "compiled Pauli-DAG arena exceeded u32::MAX edges".into(),
    }
}

/// Apply one noise channel backward, returning true if terms mixed across distinct slots.
fn apply_channel<K: SpdKey>(
    terms: &mut Vec<ActiveTerm<K>>,
    scratch: &mut CompileScratch<K>,
    action: &HermitianChannel,
    qubits: &[usize],
) -> bool {
    match action {
        &HermitianChannel::Local {
            lambda,
            z_to_identity,
        } => {
            let q = qubits[0];
            let orig_len = terms.len();
            if z_to_identity != 0.0 {
                add_identity_branches(terms, scratch, q, z_to_identity);
            }
            for t in &mut terms[..orig_len] {
                if let Some(letter) = pauli_letter(&t.pauli, q) {
                    let lam = lambda[letter];
                    t.val *= lam;
                    t.dmag *= lam.abs();
                    scale_deps(&mut t.deps, lam);
                }
            }
            terms.retain(|t| !t.deps.is_empty());
            z_to_identity != 0.0
        }
        &HermitianChannel::Depolarizing2q { lambda } => {
            let (a, b) = (qubits[0], qubits[1]);
            for t in terms.iter_mut() {
                if pauli_letter(&t.pauli, a).is_some() || pauli_letter(&t.pauli, b).is_some() {
                    t.val *= lambda;
                    t.dmag *= lambda.abs();
                    scale_deps(&mut t.deps, lambda);
                }
            }
            terms.retain(|t| !t.deps.is_empty());
            false
        }
        HermitianChannel::Ptm1q { rows, diagonal } => {
            let q = qubits[0];
            if *diagonal {
                for t in terms.iter_mut() {
                    let a = ordered_code(&t.pauli, q);
                    let f = rows[a].first().map_or(0.0, |&(_, factor)| factor);
                    t.val *= f;
                    t.dmag *= f.abs();
                    scale_deps(&mut t.deps, f);
                }
                terms.retain(|t| !t.deps.is_empty());
                return false;
            }
            let prev = std::mem::take(terms);
            scratch.index.clear();
            scratch.index.reserve(prev.len());
            for src in prev {
                let a = ordered_code(&src.pauli, q);
                for &(b, factor) in &rows[a] {
                    let mut key = src.pauli.clone();
                    set_ordered_code(&mut key, q, b);
                    if let Some(&pos) = scratch.index.get(&key) {
                        terms[pos].val += src.val * factor;
                        terms[pos].dmag += src.dmag * factor.abs();
                        add_scaled_deps(&mut terms[pos].deps, &src.deps, factor);
                    } else {
                        let deps = scaled_deps(&src.deps, factor);
                        if deps.is_empty() {
                            continue;
                        }
                        let pos = terms.len();
                        scratch.index.insert(key.clone(), pos);
                        terms.push(ActiveTerm {
                            pauli: key,
                            val: src.val * factor,
                            dmag: src.dmag * factor.abs(),
                            deps,
                        });
                    }
                }
            }
            terms.retain(|t| !t.deps.is_empty());
            true
        }
        HermitianChannel::Ptm2q { rows, diagonal } => {
            let (q0, q1) = (qubits[0], qubits[1]);
            if *diagonal {
                for t in terms.iter_mut() {
                    let a = (ordered_code(&t.pauli, q0) << 2) | ordered_code(&t.pauli, q1);
                    let f = rows[a].first().map_or(0.0, |&(_, factor)| factor);
                    t.val *= f;
                    t.dmag *= f.abs();
                    scale_deps(&mut t.deps, f);
                }
                terms.retain(|t| !t.deps.is_empty());
                return false;
            }
            let prev = std::mem::take(terms);
            scratch.index.clear();
            scratch.index.reserve(prev.len());
            for src in prev {
                let a = (ordered_code(&src.pauli, q0) << 2) | ordered_code(&src.pauli, q1);
                for &(b, factor) in &rows[a] {
                    let mut key = src.pauli.clone();
                    set_ordered_code(&mut key, q0, b >> 2);
                    set_ordered_code(&mut key, q1, b & 3);
                    if let Some(&pos) = scratch.index.get(&key) {
                        terms[pos].val += src.val * factor;
                        terms[pos].dmag += src.dmag * factor.abs();
                        add_scaled_deps(&mut terms[pos].deps, &src.deps, factor);
                    } else {
                        let deps = scaled_deps(&src.deps, factor);
                        if deps.is_empty() {
                            continue;
                        }
                        let pos = terms.len();
                        scratch.index.insert(key.clone(), pos);
                        terms.push(ActiveTerm {
                            pauli: key,
                            val: src.val * factor,
                            dmag: src.dmag * factor.abs(),
                            deps,
                        });
                    }
                }
            }
            terms.retain(|t| !t.deps.is_empty());
            true
        }
    }
}

fn add_identity_branches<K: SpdKey>(
    terms: &mut Vec<ActiveTerm<K>>,
    scratch: &mut CompileScratch<K>,
    qubit: usize,
    weight: f64,
) {
    scratch.in_support.clear();
    scratch.in_support.extend(
        terms
            .iter()
            .enumerate()
            .filter(|(_, t)| pauli_letter(&t.pauli, qubit) == Some(2))
            .map(|(i, _)| i),
    );
    if scratch.in_support.is_empty() {
        return;
    }
    scratch.partner.clear();
    scratch.partner.resize(scratch.in_support.len(), usize::MAX);
    scratch.index.clear();
    scratch.index.reserve(scratch.in_support.len());
    for (k, &i) in scratch.in_support.iter().enumerate() {
        scratch.index.insert(terms[i].pauli.clone(), k);
    }
    for (i, t) in terms.iter().enumerate() {
        if pauli_letter(&t.pauli, qubit).is_none() {
            scratch.probe.clone_from(&t.pauli);
            flip_bit(scratch.probe.words_mut().1, qubit);
            if let Some(&k) = scratch.index.get(&scratch.probe) {
                scratch.partner[k] = i;
            }
        }
    }
    for k in 0..scratch.in_support.len() {
        let i = scratch.in_support[k];
        let src_val = terms[i].val * weight;
        let src_dmag = terms[i].dmag * weight.abs();
        match scratch.partner[k] {
            usize::MAX => {
                let mut identity = terms[i].pauli.clone();
                flip_bit(identity.words_mut().1, qubit);
                let deps = scaled_deps(&terms[i].deps, weight);
                terms.push(ActiveTerm {
                    pauli: identity,
                    val: src_val,
                    dmag: src_dmag,
                    deps,
                });
            }
            j => {
                let src_deps = terms[i].deps.clone();
                terms[j].val += src_val;
                terms[j].dmag += src_dmag;
                add_scaled_deps(&mut terms[j].deps, &src_deps, weight);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn compact_arena(
    num_params: usize,
    const_offset: f64,
    raw_readout: Vec<(u32, f64)>,
    builder: ArenaBuilder,
    peak_terms: usize,
    l1_discarded: f64,
    l2_discarded: f64,
    exact: bool,
) -> PauliDagAd {
    if raw_readout.is_empty() {
        return PauliDagAd {
            num_params,
            num_slots: 0,
            num_rot_steps: 0,
            const_offset,
            readout: Vec::new(),
            steps: Vec::new(),
            static_edges: Vec::new(),
            cos_edges: Vec::new(),
            sin_pos_edges: Vec::new(),
            sin_neg_edges: Vec::new(),
            peak_terms,
            l1_discarded,
            l2_discarded,
            exact,
        };
    }

    let raw_slots = builder.next_slot as usize;
    let mut alive = vec![false; raw_slots];
    for &(slot, _) in &raw_readout {
        alive[slot as usize] = true;
    }

    for step in builder.steps.iter().rev() {
        match *step {
            DagStep::Static {
                edge_start,
                edge_end,
            } => {
                for e in &builder.static_edges[edge_start as usize..edge_end as usize] {
                    if alive[e.dst as usize] {
                        alive[e.src as usize] = true;
                    }
                }
            }
            DagStep::Rot {
                cos_start,
                cos_end,
                sin_pos_start,
                sin_pos_end,
                sin_neg_start,
                sin_neg_end,
                ..
            } => {
                for e in &builder.cos_edges[cos_start as usize..cos_end as usize] {
                    if alive[e.dst as usize] {
                        alive[e.src as usize] = true;
                    }
                }
                for e in &builder.sin_pos_edges[sin_pos_start as usize..sin_pos_end as usize] {
                    if alive[e.dst as usize] {
                        alive[e.src as usize] = true;
                    }
                }
                for e in &builder.sin_neg_edges[sin_neg_start as usize..sin_neg_end as usize] {
                    if alive[e.dst as usize] {
                        alive[e.src as usize] = true;
                    }
                }
            }
        }
    }

    let mut remap = vec![u32::MAX; raw_slots];
    remap[CONST_SLOT as usize] = CONST_SLOT;
    let mut next_id = CONST_SLOT + 1;
    for s in 1..raw_slots {
        if alive[s] {
            remap[s] = next_id;
            next_id += 1;
        }
    }

    let mut steps = Vec::with_capacity(builder.steps.len());
    let mut static_edges = Vec::new();
    let mut cos_edges = Vec::new();
    let mut sin_pos_edges = Vec::new();
    let mut sin_neg_edges = Vec::new();
    let mut num_rot_steps = 0usize;

    for step in builder.steps {
        match step {
            DagStep::Static {
                edge_start,
                edge_end,
            } => {
                let start = static_edges.len() as u32;
                for e in &builder.static_edges[edge_start as usize..edge_end as usize] {
                    if alive[e.dst as usize] {
                        static_edges.push(StaticEdge {
                            dst: remap[e.dst as usize],
                            src: remap[e.src as usize],
                            coeff: e.coeff,
                        });
                    }
                }
                let end = static_edges.len() as u32;
                if end > start {
                    steps.push(DagStep::Static {
                        edge_start: start,
                        edge_end: end,
                    });
                }
            }
            DagStep::Rot {
                slot,
                scale,
                offset,
                template_angle,
                cos_start,
                cos_end,
                sin_pos_start,
                sin_pos_end,
                sin_neg_start,
                sin_neg_end,
            } => {
                let cs = cos_edges.len() as u32;
                for e in &builder.cos_edges[cos_start as usize..cos_end as usize] {
                    if alive[e.dst as usize] {
                        cos_edges.push(RotEdge {
                            dst: remap[e.dst as usize],
                            src: remap[e.src as usize],
                        });
                    }
                }
                let ce = cos_edges.len() as u32;

                let ps = sin_pos_edges.len() as u32;
                for e in &builder.sin_pos_edges[sin_pos_start as usize..sin_pos_end as usize] {
                    if alive[e.dst as usize] {
                        sin_pos_edges.push(RotEdge {
                            dst: remap[e.dst as usize],
                            src: remap[e.src as usize],
                        });
                    }
                }
                let pe = sin_pos_edges.len() as u32;

                let ns = sin_neg_edges.len() as u32;
                for e in &builder.sin_neg_edges[sin_neg_start as usize..sin_neg_end as usize] {
                    if alive[e.dst as usize] {
                        sin_neg_edges.push(RotEdge {
                            dst: remap[e.dst as usize],
                            src: remap[e.src as usize],
                        });
                    }
                }
                let ne = sin_neg_edges.len() as u32;

                if ce > cs || pe > ps || ne > ns {
                    num_rot_steps += 1;
                    steps.push(DagStep::Rot {
                        slot,
                        scale,
                        offset,
                        template_angle,
                        cos_start: cs,
                        cos_end: ce,
                        sin_pos_start: ps,
                        sin_pos_end: pe,
                        sin_neg_start: ns,
                        sin_neg_end: ne,
                    });
                }
            }
        }
    }

    let readout = raw_readout
        .into_iter()
        .map(|(slot, w)| (remap[slot as usize], w))
        .collect();

    PauliDagAd {
        num_params,
        num_slots: next_id as usize,
        num_rot_steps,
        const_offset,
        readout,
        steps,
        static_edges,
        cos_edges,
        sin_pos_edges,
        sin_neg_edges,
        peak_terms,
        l1_discarded,
        l2_discarded,
        exact,
    }
}
