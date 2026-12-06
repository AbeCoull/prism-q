//! Trigonometric tensor cross interpolation (TCI) surrogate for smooth expectation values
//! `E(theta)` and exact analytic gradients over the parameter space of a [`PreparedCircuit`].

use crate::circuit::noise::{NoiseChannel, NoiseModel};
use crate::circuit::{Circuit, Instruction, Parameters, PreparedCircuit};
use crate::error::{PrismError, Result};
use crate::hash::FxHashMap;
use crate::observable::{PauliObservable, validate_weighted_observable};
use crate::pauli::PauliTerm;

mod tci;
#[cfg(test)]
mod tests;

use tci::{TciConfig, TtCore, fit_tci, trig_weights, trig_weights_and_derivs};

fn invalid(message: impl Into<String>) -> PrismError {
    PrismError::InvalidParameter {
        message: message.into(),
    }
}

/// Controls for [`PreparedCircuit::compile_surrogate`].
#[derive(Debug, Clone, PartialEq)]
pub struct SurrogateOptions {
    /// Target cross interpolation tolerance relative to `max(1, max |E|)`. Default: `1e-6`.
    pub tolerance: f64,
    /// Maximum tensor train bond dimension per cut. Default: `24`.
    pub max_bond_dim: usize,
    /// Maximum alternating two-site TCI sweeps. Default: `6`.
    pub max_sweeps: usize,
    /// Hard cap on unique oracle evaluations before aborting. Default: `50_000`.
    pub max_oracle_calls: usize,
    /// Maximum inferred trigonometric degree per parameter (`N_k = 2 * K_k + 1`).
    /// Compilation rejects parameters whose causal cone degree exceeds this cap unless
    /// `degrees` overrides them explicitly. Default: `8`.
    pub max_degree_per_param: usize,
    /// Optional explicit trigonometric degree `K_k` per parameter slot in original slot
    /// order, giving `2 * K_k + 1` equidistant Dirichlet nodes. `None` infers exact
    /// causal cone degrees from the circuit and observable. Explicit degrees smaller than
    /// the true harmonic degree alias silently on the grid because residual checks only
    /// sample grid points.
    pub degrees: Option<Vec<usize>>,
    /// Return an unconverged surrogate instead of an error when `max_bond_dim` or
    /// `max_sweeps` stops before reaching `tolerance`. Default: `false`.
    pub allow_unconverged: bool,
}

impl Default for SurrogateOptions {
    fn default() -> Self {
        Self {
            tolerance: 1e-6,
            max_bond_dim: 24,
            max_sweeps: 6,
            max_oracle_calls: 50_000,
            max_degree_per_param: 8,
            degrees: None,
            allow_unconverged: false,
        }
    }
}

impl SurrogateOptions {
    pub fn with_tolerance(mut self, tolerance: f64) -> Self {
        self.tolerance = tolerance;
        self
    }

    pub fn with_max_bond_dim(mut self, max_bond_dim: usize) -> Self {
        self.max_bond_dim = max_bond_dim;
        self
    }

    pub fn with_max_sweeps(mut self, max_sweeps: usize) -> Self {
        self.max_sweeps = max_sweeps;
        self
    }

    pub fn with_max_oracle_calls(mut self, max_oracle_calls: usize) -> Self {
        self.max_oracle_calls = max_oracle_calls;
        self
    }

    pub fn with_max_degree_per_param(mut self, max_degree_per_param: usize) -> Self {
        self.max_degree_per_param = max_degree_per_param;
        self
    }

    pub fn with_degrees(mut self, degrees: Vec<usize>) -> Self {
        self.degrees = Some(degrees);
        self
    }

    pub fn with_allow_unconverged(mut self, allow: bool) -> Self {
        self.allow_unconverged = allow;
        self
    }

    fn validate(&self, num_slots: usize) -> Result<()> {
        if !self.tolerance.is_finite() || self.tolerance <= 0.0 {
            return Err(invalid(format!(
                "surrogate tolerance must be finite and positive, got {}",
                self.tolerance
            )));
        }
        if self.max_bond_dim == 0 {
            return Err(invalid("surrogate max_bond_dim must be at least 1"));
        }
        if self.max_sweeps == 0 {
            return Err(invalid("surrogate max_sweeps must be at least 1"));
        }
        if self.max_oracle_calls == 0 {
            return Err(invalid("surrogate max_oracle_calls must be at least 1"));
        }
        if let Some(degs) = &self.degrees {
            if degs.len() != num_slots {
                return Err(invalid(format!(
                    "surrogate degrees length {} does not match parameter count {num_slots}",
                    degs.len()
                )));
            }
            for (slot, &deg) in degs.iter().enumerate() {
                check_degree_fits_u16(slot, deg)?;
            }
        }
        Ok(())
    }
}

fn check_degree_fits_u16(slot: usize, deg: usize) -> Result<usize> {
    let nodes = deg.saturating_mul(2).saturating_add(1);
    if nodes > usize::from(u16::MAX) {
        return Err(invalid(format!(
            "surrogate degree {deg} for slot {slot} exceeds maximum grid size ({})",
            u16::MAX
        )));
    }
    Ok(nodes)
}

/// Compilation diagnostics returned alongside a [`TrigonometricSurrogate`].
#[derive(Debug, Clone, PartialEq)]
pub struct SurrogateReport {
    /// Number of parameter slots on the compiled template.
    pub num_params: usize,
    /// Equidistant Dirichlet node count `2 * K_k + 1` per slot in original slot order.
    pub grid_dims: Vec<usize>,
    /// Internal spatial ordering mapping tensor train sites to original parameter slots.
    pub param_order: Vec<usize>,
    /// Unique oracle evaluations performed during compilation.
    pub oracle_calls: usize,
    /// Peak tensor train bond dimension realized across all cuts.
    pub max_bond_dim: usize,
    /// Alternating TCI sweeps executed.
    pub sweeps: usize,
    /// Maximum residual relative to `max(1, max |E|)` over sweep pivots and holdout probes.
    pub residual: f64,
    /// Whether `residual <= options.tolerance`.
    pub converged: bool,
}

/// Compiled trigonometric tensor train surrogate for `E(theta)` and its analytic gradient.
#[derive(Debug, Clone, PartialEq)]
pub struct TrigonometricSurrogate {
    num_params: usize,
    /// Maps tensor train site index `k` to original parameter slot `param_order[k]`.
    param_order: Vec<usize>,
    cores: Vec<TtCore>,
    max_n: usize,
    max_r: usize,
    total_mat_elems: usize,
    total_left_elems: usize,
    report: SurrogateReport,
}

impl TrigonometricSurrogate {
    pub fn num_params(&self) -> usize {
        self.num_params
    }

    pub fn report(&self) -> &SurrogateReport {
        &self.report
    }

    fn eval_with_scratch(&self, values: &[f64], scratch: &mut [f64]) -> Result<f64> {
        validate_angles(values, self.num_params)?;
        if self.num_params == 0 {
            return Ok(self.cores[0].data[0]);
        }
        let (w, rest) = scratch.split_at_mut(self.max_n);
        let (mut cur, mut next) = rest.split_at_mut(self.max_r);
        cur[0] = 1.0;
        let mut cur_len = 1usize;

        for (k, core) in self.cores.iter().enumerate() {
            let theta = values[self.param_order[k]];
            let n = core.n_phys;
            let r_right = core.r_right;
            trig_weights(theta, n, &mut w[..n]);

            let dst = &mut next[..r_right];
            dst.fill(0.0);
            for (i, &ci) in cur[..cur_len].iter().enumerate() {
                for (s, &ws) in w[..n].iter().enumerate() {
                    let scale = ci * ws;
                    let off = (i * n + s) * r_right;
                    let row = &core.data[off..off + r_right];
                    for (acc, &g) in dst.iter_mut().zip(row) {
                        *acc += scale * g;
                    }
                }
            }
            std::mem::swap(&mut cur, &mut next);
            cur_len = r_right;
        }
        Ok(cur[0])
    }

    /// Evaluate the surrogate `E(values)` at angles in original parameter slot order.
    ///
    /// # Errors
    /// Rejects a slice whose length differs from [`num_params`](Self::num_params) or that
    /// contains a value that is not finite.
    pub fn eval(&self, values: &[f64]) -> Result<f64> {
        if self.num_params == 0 {
            validate_angles(values, 0)?;
            return Ok(self.cores[0].data[0]);
        }
        let mut scratch = vec![0.0; self.max_n + 2 * self.max_r];
        self.eval_with_scratch(values, &mut scratch)
    }

    /// Evaluate `E(values)` for every binding in `batch` in order.
    ///
    /// # Errors
    /// Returns the error of the first invalid binding.
    pub fn eval_many<V: AsRef<[f64]>>(&self, batch: &[V]) -> Result<Vec<f64>> {
        let mut out = Vec::with_capacity(batch.len());
        if batch.is_empty() {
            return Ok(out);
        }
        if self.num_params == 0 {
            for values in batch {
                validate_angles(values.as_ref(), 0)?;
                out.push(self.cores[0].data[0]);
            }
            return Ok(out);
        }
        let mut scratch = vec![0.0; self.max_n + 2 * self.max_r];
        for values in batch {
            out.push(self.eval_with_scratch(values.as_ref(), &mut scratch)?);
        }
        Ok(out)
    }

    /// Evaluate `E(values)` and its analytic gradient in original parameter slot order.
    ///
    /// # Errors
    /// Same arity and finiteness conditions as [`eval`](Self::eval).
    pub fn eval_and_grad(&self, values: &[f64]) -> Result<(f64, Vec<f64>)> {
        let mut grad = vec![0.0; self.num_params];
        let val = self.eval_and_grad_into(values, &mut grad)?;
        Ok((val, grad))
    }

    /// Evaluate `E(values)` and write its analytic gradient into `grad_out` in original
    /// parameter slot order.
    ///
    /// # Errors
    /// Same arity and finiteness conditions as [`eval`](Self::eval), plus length mismatch
    /// on `grad_out`.
    pub fn eval_and_grad_into(&self, values: &[f64], grad_out: &mut [f64]) -> Result<f64> {
        validate_angles(values, self.num_params)?;
        if grad_out.len() != self.num_params {
            return Err(invalid(format!(
                "expected gradient buffer of length {}, got {}",
                self.num_params,
                grad_out.len()
            )));
        }
        if self.num_params == 0 {
            return Ok(self.cores[0].data[0]);
        }

        let d = self.num_params;
        let scratch_len =
            2 * self.max_n + 2 * self.total_mat_elems + self.total_left_elems + 2 * self.max_r;
        let mut scratch = vec![0.0; scratch_len];
        let (w, rest) = scratch.split_at_mut(self.max_n);
        let (dw, rest) = rest.split_at_mut(self.max_n);
        let (mats, rest) = rest.split_at_mut(self.total_mat_elems);
        let (dmats, rest) = rest.split_at_mut(self.total_mat_elems);
        let (left, rest) = rest.split_at_mut(self.total_left_elems);
        let (mut right_cur, mut right_next) = rest.split_at_mut(self.max_r);

        left[0] = 1.0;
        let mut mat_off = 0usize;
        let mut left_off = 0usize;

        for (k, core) in self.cores.iter().enumerate() {
            let theta = values[self.param_order[k]];
            let n = core.n_phys;
            let r_l = core.r_left;
            let r_r = core.r_right;
            let mat_size = r_l * r_r;
            trig_weights_and_derivs(theta, n, &mut w[..n], &mut dw[..n]);

            let m = &mut mats[mat_off..mat_off + mat_size];
            let dm = &mut dmats[mat_off..mat_off + mat_size];
            for i in 0..r_l {
                let row_off = i * r_r;
                let m_row = &mut m[row_off..row_off + r_r];
                let dm_row = &mut dm[row_off..row_off + r_r];
                for s in 0..n {
                    let ws = w[s];
                    let dws = dw[s];
                    let off = (i * n + s) * r_r;
                    let g_row = &core.data[off..off + r_r];
                    for ((m_cell, dm_cell), &g) in
                        m_row.iter_mut().zip(dm_row.iter_mut()).zip(g_row)
                    {
                        *m_cell += ws * g;
                        *dm_cell += dws * g;
                    }
                }
            }

            let (prev_slice, nxt_slice) = left[left_off..left_off + r_l + r_r].split_at_mut(r_l);
            for (i, &pi) in prev_slice.iter().enumerate() {
                let m_row = &m[i * r_r..(i + 1) * r_r];
                for (dst, &mv) in nxt_slice.iter_mut().zip(m_row) {
                    *dst += pi * mv;
                }
            }

            mat_off += mat_size;
            left_off += r_l;
        }
        let val = left[left_off];

        right_cur[0] = 1.0;
        for k in (0..d).rev() {
            let core = &self.cores[k];
            let r_l = core.r_left;
            let r_r = core.r_right;
            let mat_size = r_l * r_r;
            mat_off -= mat_size;
            left_off -= r_l;

            let m = &mats[mat_off..mat_off + mat_size];
            let dm = &dmats[mat_off..mat_off + mat_size];
            let l_vec = &left[left_off..left_off + r_l];
            let r_vec = &right_cur[..r_r];

            let mut grad_acc = 0.0;
            for (i, (&li, next_i)) in l_vec.iter().zip(right_next[..r_l].iter_mut()).enumerate() {
                let row_off = i * r_r;
                let m_row = &m[row_off..row_off + r_r];
                let dm_row = &dm[row_off..row_off + r_r];
                let mut d_inner = 0.0;
                let mut m_inner = 0.0;
                for ((&mv, &dmv), &rv) in m_row.iter().zip(dm_row).zip(r_vec) {
                    m_inner += mv * rv;
                    d_inner += dmv * rv;
                }
                grad_acc += li * d_inner;
                *next_i = m_inner;
            }
            grad_out[self.param_order[k]] = grad_acc;
            std::mem::swap(&mut right_cur, &mut right_next);
        }
        Ok(val)
    }
}

fn validate_angles(values: &[f64], expected: usize) -> Result<()> {
    if values.len() != expected {
        return Err(invalid(format!(
            "expected {expected} parameter values, got {}",
            values.len()
        )));
    }
    if let Some((slot, &val)) = values.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(invalid(format!(
            "parameter slot {slot} is not finite: {val}"
        )));
    }
    Ok(())
}

const LETTER_I: u8 = 1 << 0;
const LETTER_Z: u8 = 1 << 1;
const LETTER_X: u8 = 1 << 2;
const LETTER_Y: u8 = 1 << 3;
const LETTER_ALL: u8 = 0b1111;

#[inline]
fn swap_letter_bits(m: u8, a: u8, b: u8) -> u8 {
    let ba = (m >> a) & 1;
    let bb = (m >> b) & 1;
    if ba != bb { m ^ (1 << a) ^ (1 << b) } else { m }
}

/// Backward Pauli letter causal cone of `factors` including noise channels.
///
/// Tracks each qubit's reachable Pauli letters `{I, Z, X, Y}` backward from `factors` so
/// commuting diagonal layers (such as QAOA `Rzz` layers) do not expand across qubits that
/// only carry `I` or `Z`.
fn causal_cone_with_noise(
    circuit: &Circuit,
    noise: Option<&NoiseModel>,
    factors: &[PauliTerm],
) -> Vec<bool> {
    use crate::gates::Gate;
    use crate::pauli::PauliAxis;

    let m = circuit.instructions.len();
    let has_dynamic = circuit.instructions.iter().any(|inst| {
        matches!(
            inst,
            Instruction::Measure { .. }
                | Instruction::Reset { .. }
                | Instruction::Conditional { .. }
                | Instruction::Region(_)
        )
    });
    if has_dynamic {
        return vec![true; m];
    }

    let mut keep = vec![false; m];
    if factors.is_empty() {
        return keep;
    }
    let mut bwd = vec![LETTER_I; circuit.num_qubits];
    for term in factors {
        bwd[term.qubit] = match term.axis {
            PauliAxis::Z => LETTER_Z,
            PauliAxis::X => LETTER_X,
            PauliAxis::Y => LETTER_Y,
        };
    }

    for (idx, inst) in circuit.instructions.iter().enumerate().rev() {
        if let Some(nm) = noise
            && let Some(events) = nm.after_gate.get(idx)
        {
            for ev in events.iter().rev() {
                if ev.qubits.iter().all(|&q| bwd[q] == LETTER_I) {
                    continue;
                }
                match &ev.channel {
                    NoiseChannel::Pauli { .. }
                    | NoiseChannel::Depolarizing { .. }
                    | NoiseChannel::PhaseDamping { .. } => {}
                    NoiseChannel::AmplitudeDamping { .. }
                    | NoiseChannel::ThermalRelaxation { .. } => {
                        for &q in &ev.qubits {
                            if (bwd[q] & LETTER_Z) != 0 {
                                bwd[q] |= LETTER_I;
                            }
                        }
                    }
                    _ => {
                        for &q in &ev.qubits {
                            bwd[q] = LETTER_ALL;
                        }
                    }
                }
            }
        }

        let Instruction::Gate { gate, targets } = inst else {
            continue;
        };
        if let Gate::BatchPhase(data) = gate {
            let active = targets.iter().any(|&q| bwd[q] != LETTER_I)
                || data.phases.iter().any(|&(q, _)| bwd[q] != LETTER_I);
            if active {
                keep[idx] = true;
                for &q in targets {
                    bwd[q] = LETTER_ALL;
                }
                for &(q, _) in &data.phases {
                    bwd[q] = LETTER_ALL;
                }
            }
            continue;
        }
        if targets.iter().all(|&q| bwd[q] == LETTER_I) {
            continue;
        }
        match gate {
            Gate::Id | Gate::X | Gate::Y | Gate::Z => {}
            Gate::H => {
                let q = targets[0];
                keep[idx] = true;
                bwd[q] = swap_letter_bits(bwd[q], 1, 2);
            }
            Gate::S | Gate::Sdg => {
                let q = targets[0];
                if (bwd[q] & (LETTER_X | LETTER_Y)) != 0 {
                    keep[idx] = true;
                    bwd[q] = swap_letter_bits(bwd[q], 2, 3);
                }
            }
            Gate::SX | Gate::SXdg => {
                let q = targets[0];
                if (bwd[q] & (LETTER_Z | LETTER_Y)) != 0 {
                    keep[idx] = true;
                    bwd[q] = swap_letter_bits(bwd[q], 1, 3);
                }
            }
            Gate::T | Gate::Tdg | Gate::Rz(_) | Gate::P(_) => {
                let q = targets[0];
                if (bwd[q] & (LETTER_X | LETTER_Y)) != 0 {
                    keep[idx] = true;
                    bwd[q] |= LETTER_X | LETTER_Y;
                }
            }
            Gate::Rx(_) => {
                let q = targets[0];
                if (bwd[q] & (LETTER_Z | LETTER_Y)) != 0 {
                    keep[idx] = true;
                    bwd[q] |= LETTER_Z | LETTER_Y;
                }
            }
            Gate::Ry(_) => {
                let q = targets[0];
                if (bwd[q] & (LETTER_Z | LETTER_X)) != 0 {
                    keep[idx] = true;
                    bwd[q] |= LETTER_Z | LETTER_X;
                }
            }
            Gate::Swap => {
                keep[idx] = true;
                bwd.swap(targets[0], targets[1]);
            }
            Gate::Cx => {
                let (c, t) = (targets[0], targets[1]);
                let (mc, mt) = (bwd[c], bwd[t]);
                let (mut nc, mut nt) = (0u8, 0u8);
                for ca in 0..4u8 {
                    if ((mc >> ca) & 1) == 0 {
                        continue;
                    }
                    for cb in 0..4u8 {
                        if ((mt >> cb) & 1) == 0 {
                            continue;
                        }
                        nc |= 1 << (ca ^ (cb & 1));
                        nt |= 1 << (cb ^ (ca & 2));
                    }
                }
                keep[idx] = true;
                bwd[c] = nc;
                bwd[t] = nt;
            }
            Gate::Cz => {
                let (a, b) = (targets[0], targets[1]);
                if (bwd[a] & (LETTER_X | LETTER_Y)) != 0 || (bwd[b] & (LETTER_X | LETTER_Y)) != 0 {
                    let (ma, mb) = (bwd[a], bwd[b]);
                    let (mut na, mut nb) = (0u8, 0u8);
                    for ca in 0..4u8 {
                        if ((ma >> ca) & 1) == 0 {
                            continue;
                        }
                        for cb in 0..4u8 {
                            if ((mb >> cb) & 1) == 0 {
                                continue;
                            }
                            na |= 1 << (ca ^ ((cb >> 1) & 1));
                            nb |= 1 << (cb ^ ((ca >> 1) & 1));
                        }
                    }
                    keep[idx] = true;
                    bwd[a] = na;
                    bwd[b] = nb;
                }
            }
            Gate::Rzz(_) => {
                let (a, b) = (targets[0], targets[1]);
                let (ma, mb) = (bwd[a], bwd[b]);
                let mut anticommutes = false;
                let (mut na, mut nb) = (ma, mb);
                for ca in 0..4u8 {
                    if ((ma >> ca) & 1) == 0 {
                        continue;
                    }
                    for cb in 0..4u8 {
                        if ((mb >> cb) & 1) == 0 {
                            continue;
                        }
                        if ((ca >> 1) ^ (cb >> 1)) != 0 {
                            anticommutes = true;
                            na |= 1 << (ca ^ 1);
                            nb |= 1 << (cb ^ 1);
                        }
                    }
                }
                if anticommutes {
                    keep[idx] = true;
                    bwd[a] = na;
                    bwd[b] = nb;
                }
            }
            Gate::BatchPhase(_) => unreachable!("BatchPhase handled before target check"),
            Gate::Cu(_)
            | Gate::Mcu(_)
            | Gate::Fused(_)
            | Gate::BatchRzz(_)
            | Gate::DiagonalBatch(_)
            | Gate::MultiFused(_)
            | Gate::Fused2q(_)
            | Gate::Multi2q(_)
            | Gate::QftBlock { .. }
            | Gate::PauliRot(_)
            | Gate::MultiPauliRot(_)
            | Gate::Unitary(_) => {
                keep[idx] = true;
                for &q in targets {
                    bwd[q] = LETTER_ALL;
                }
            }
        }
    }
    keep
}

/// Infer each slot's periodic grid node count `2 * K_k + 1` in original slot order.
fn resolve_grid_dims(
    template: &Circuit,
    params: &Parameters,
    noise: Option<&NoiseModel>,
    observable: &PauliObservable,
    options: &SurrogateOptions,
) -> Result<Vec<usize>> {
    let num_slots = params.num_slots();

    // Every linked scale must be an integer so E(theta) stays periodic with period 2*pi.
    // Deduplicate by instruction, keeping the last link to match Parameters::bind.
    let mut effective_links: FxHashMap<usize, (usize, usize)> = FxHashMap::default();
    for link in params.links() {
        let abs_scale = link.scale.abs();
        if !abs_scale.is_finite() {
            return Err(invalid(format!(
                "parameter slot {} has a scale that is not finite: {}",
                link.slot, link.scale
            )));
        }
        if abs_scale == 0.0 {
            effective_links.insert(link.instruction, (link.slot, 0));
            continue;
        }
        let rounded = abs_scale.round();
        if (abs_scale - rounded).abs() > 1e-12
            || rounded < 1.0
            || rounded > ((usize::from(u16::MAX) - 1) / 2) as f64
        {
            return Err(invalid(format!(
                "trigonometric surrogate requires integer parameter scales for 2*pi \
                 periodicity; slot {} has scale {}",
                link.slot, link.scale
            )));
        }
        effective_links.insert(link.instruction, (link.slot, rounded as usize));
    }

    if let Some(degs) = &options.degrees {
        return degs
            .iter()
            .enumerate()
            .map(|(slot, &k)| check_degree_fits_u16(slot, k))
            .collect();
    }

    let mut max_deg = vec![0usize; num_slots];
    let mut term_deg = vec![0usize; num_slots];
    for (coeff, factors) in observable.terms() {
        if *coeff == 0.0 || factors.is_empty() {
            continue;
        }
        let keep = causal_cone_with_noise(template, noise, factors);
        term_deg.fill(0);
        for (&inst_idx, &(slot, scale_int)) in &effective_links {
            if keep.get(inst_idx).copied().unwrap_or(false) {
                term_deg[slot] = term_deg[slot].saturating_add(scale_int);
            }
        }
        for s in 0..num_slots {
            max_deg[s] = max_deg[s].max(term_deg[s]);
        }
    }

    let mut grid_dims = Vec::with_capacity(num_slots);
    for (slot, &deg) in max_deg.iter().enumerate() {
        if deg > options.max_degree_per_param {
            return Err(invalid(format!(
                "parameter slot {slot} has inferred causal cone harmonic degree {deg}, \
                 exceeding max_degree_per_param ({}); raise max_degree_per_param or pass \
                 explicit degrees",
                options.max_degree_per_param
            )));
        }
        grid_dims.push(check_degree_fits_u16(slot, deg)?);
    }
    Ok(grid_dims)
}

/// Spatial qubit ordering `(min_qubit, scaled_mean_qubit, first_instruction, slot)` that
/// keeps local entangling circuits at bounded tensor train rank across qubit cuts.
fn compute_param_order(template: &Circuit, params: &Parameters) -> Vec<usize> {
    let num_slots = params.num_slots();
    let mut min_q = vec![usize::MAX; num_slots];
    let mut sum_q = vec![0usize; num_slots];
    let mut cnt_q = vec![0usize; num_slots];
    let mut first_inst = vec![usize::MAX; num_slots];

    for link in params.links() {
        let s = link.slot;
        first_inst[s] = first_inst[s].min(link.instruction);
        if let Some(Instruction::Gate { targets, .. }) = template.instructions.get(link.instruction)
        {
            for &q in targets {
                min_q[s] = min_q[s].min(q);
                sum_q[s] = sum_q[s].saturating_add(q);
                cnt_q[s] += 1;
            }
        }
    }

    let mut order: Vec<usize> = (0..num_slots).collect();
    order.sort_by_key(|&s| {
        let mean_scaled = sum_q[s]
            .saturating_mul(1024)
            .checked_div(cnt_q[s])
            .unwrap_or(usize::MAX);
        (min_q[s], mean_scaled, first_inst[s], s)
    });
    order
}

/// Compile a [`TrigonometricSurrogate`] over `prepared` for `observable`.
pub(crate) fn compile_prepared_surrogate(
    prepared: &mut PreparedCircuit,
    template: &Circuit,
    params: &Parameters,
    noise: Option<&NoiseModel>,
    observable: &PauliObservable,
    options: &SurrogateOptions,
    seed: u64,
) -> Result<TrigonometricSurrogate> {
    validate_weighted_observable(observable.terms(), template.num_qubits)?;
    let num_slots = params.num_slots();
    options.validate(num_slots)?;

    let grid_dims = resolve_grid_dims(template, params, noise, observable, options)?;
    let param_order = compute_param_order(template, params);
    let tt_dims: Vec<usize> = param_order.iter().map(|&s| grid_dims[s]).collect();

    let cfg = TciConfig {
        tolerance: options.tolerance,
        max_bond_dim: options.max_bond_dim,
        max_sweeps: options.max_sweeps,
        max_oracle_calls: options.max_oracle_calls,
        allow_unconverged: options.allow_unconverged,
        seed,
    };

    let fit = fit_tci(&tt_dims, &cfg, |tt_batch| {
        let mut orig_batch: Vec<Vec<f64>> = Vec::with_capacity(tt_batch.len());
        for tt_angles in tt_batch {
            let mut orig = vec![0.0; num_slots];
            for (k, &val) in tt_angles.iter().enumerate() {
                orig[param_order[k]] = val;
            }
            orig_batch.push(orig);
        }
        let results = prepared.observable_expectation_many(&orig_batch, observable, seed)?;
        if results.iter().any(|r| r.std_error.is_some()) {
            return Err(PrismError::IncompatibleBackend {
                backend: "stochastic".to_string(),
                reason: "trigonometric surrogate compilation requires a deterministic \
                         expectation oracle"
                    .to_string(),
            });
        }
        Ok(results.into_iter().map(|r| r.mean).collect())
    })?;

    let max_n = fit.cores.iter().map(|c| c.n_phys).max().unwrap_or(1);
    let max_r = fit
        .cores
        .iter()
        .map(|c| c.r_left.max(c.r_right))
        .max()
        .unwrap_or(1);
    let total_mat_elems: usize = fit.cores.iter().map(|c| c.r_left * c.r_right).sum();
    let total_left_elems: usize = fit.cores.iter().map(|c| c.r_left).sum::<usize>() + 1;

    let report = SurrogateReport {
        num_params: num_slots,
        grid_dims,
        param_order: param_order.clone(),
        oracle_calls: fit.oracle_calls,
        max_bond_dim: fit.max_bond_dim,
        sweeps: fit.sweeps,
        residual: fit.residual,
        converged: fit.converged,
    };

    Ok(TrigonometricSurrogate {
        num_params: num_slots,
        param_order,
        cores: fit.cores,
        max_n,
        max_r,
        total_mat_elems,
        total_left_elems,
        report,
    })
}
