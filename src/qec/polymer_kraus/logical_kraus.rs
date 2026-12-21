//! Sparse logical Kraus operators, `O(log T)` Kraus segment trees, exact logical `T`
//! frame operators, and single-round Kraus assembly.

use num_complex::Complex64;
use smallvec::SmallVec;

use super::code::StabilizerCode;
use super::core_elim::ScaledComplex;
use super::noise::{CoherentRoundNoise, UrsellConfig};
use super::pauli::{I_POW, LogicalPauli, PAULI_I, PAULI_X, PAULI_Y, PAULI_Z, PauliOp};
use super::topology::PolymerTopology;
use super::ursell::{CosetEvalOutput, UrsellScratch, eval_coset_amplitude};

const ZERO: Complex64 = Complex64::new(0.0, 0.0);
const ONE: Complex64 = Complex64::new(1.0, 0.0);

/// Sparse logical Kraus operator `exp(log_scale) * sum_r coeff_r * L_r` on `C^{2^k}`.
#[derive(Debug, Clone)]
pub struct SparseLogicalKraus {
    pub k: usize,
    pub(crate) terms: SmallVec<[(LogicalPauli, Complex64); 64]>,
    pub log_scale: f64,
}

impl SparseLogicalKraus {
    /// Construct the identity logical operator `I_{2^k}`.
    pub fn identity(k: usize) -> Self {
        let mut terms = SmallVec::new();
        terms.push((LogicalPauli::IDENTITY, ONE));
        Self {
            k,
            terms,
            log_scale: 0.0,
        }
    }

    /// Construct the zero logical operator.
    pub fn zero(k: usize) -> Self {
        Self {
            k,
            terms: SmallVec::new(),
            log_scale: f64::NEG_INFINITY,
        }
    }

    /// Build a normalized logical Kraus operator from `(LogicalPauli, ScaledComplex)` terms.
    pub fn from_scaled_terms(k: usize, raw: &[(LogicalPauli, ScaledComplex)]) -> Self {
        let mut max_log = f64::NEG_INFINITY;
        for &(_, sc) in raw {
            if !sc.is_zero() && sc.log_scale > max_log {
                max_log = sc.log_scale;
            }
        }
        if !max_log.is_finite() {
            return Self::zero(k);
        }
        let mut terms: SmallVec<[(LogicalPauli, Complex64); 64]> = SmallVec::new();
        let mut norm_sq = 0.0f64;
        for &(lp, sc) in raw {
            if sc.is_zero() {
                continue;
            }
            let diff = sc.log_scale - max_log;
            if diff < -36.0 {
                continue;
            }
            let c = sc.val * diff.exp();
            if c.norm_sqr() > 0.0 {
                norm_sq += c.norm_sqr();
                terms.push((lp, c));
            }
        }
        if norm_sq == 0.0 || !norm_sq.is_finite() {
            return Self::zero(k);
        }
        let norm = norm_sq.sqrt();
        let inv = 1.0 / norm;
        for (_, c) in &mut terms {
            *c *= inv;
        }
        Self {
            k,
            terms,
            log_scale: max_log + norm.ln(),
        }
    }

    /// Exact logical `T` gate `diag(1, exp(i pi/4))` on logical qubit `target_l`.
    pub fn logical_t_gate(k: usize, target_l: usize) -> Self {
        let ang = std::f64::consts::FRAC_PI_8;
        let phase = Complex64::new(ang.cos(), ang.sin());
        let c_i = phase * ang.cos();
        let c_z = phase * Complex64::new(0.0, -ang.sin());
        let mut terms = SmallVec::new();
        terms.push((LogicalPauli::IDENTITY, c_i));
        terms.push((LogicalPauli::single(target_l, PAULI_Z), c_z));
        Self {
            k,
            terms,
            log_scale: 0.0,
        }
    }

    /// Exact logical `T^dag` gate `diag(1, exp(-i pi/4))` on logical qubit `target_l`.
    pub fn logical_t_dag_gate(k: usize, target_l: usize) -> Self {
        let ang = std::f64::consts::FRAC_PI_8;
        let phase = Complex64::new(ang.cos(), -ang.sin());
        let c_i = phase * ang.cos();
        let c_z = phase * Complex64::new(0.0, ang.sin());
        let mut terms = SmallVec::new();
        terms.push((LogicalPauli::IDENTITY, c_i));
        terms.push((LogicalPauli::single(target_l, PAULI_Z), c_z));
        Self {
            k,
            terms,
            log_scale: 0.0,
        }
    }

    /// Exact logical `T` gate conjugated into Pauli frame `frame_lp` (`frame_lp * T * frame_lp`).
    pub fn logical_t_in_pauli_frame(k: usize, target_l: usize, frame_lp: LogicalPauli) -> Self {
        if ((frame_lp.x_bits >> target_l) & 1) == 0 {
            Self::logical_t_gate(k, target_l)
        } else {
            let ang = std::f64::consts::FRAC_PI_8;
            let phase = Complex64::new(ang.cos(), ang.sin());
            let c_i = phase * ang.cos();
            let c_z = phase * Complex64::new(0.0, ang.sin());
            let mut terms = SmallVec::new();
            terms.push((LogicalPauli::IDENTITY, c_i));
            terms.push((LogicalPauli::single(target_l, PAULI_Z), c_z));
            Self {
                k,
                terms,
                log_scale: 0.0,
            }
        }
    }

    /// Construct a single logical Pauli operator `lp`.
    pub fn logical_pauli(k: usize, lp: LogicalPauli) -> Self {
        let mut terms = SmallVec::new();
        terms.push((lp, ONE));
        Self {
            k,
            terms,
            log_scale: 0.0,
        }
    }

    /// Multiply `self * rhs`, preserving exact `Z_4` Pauli phases and log-scale normalization.
    #[allow(clippy::should_implement_trait)]
    pub fn mul(&self, rhs: &Self) -> Self {
        debug_assert_eq!(self.k, rhs.k);
        if !self.log_scale.is_finite() || !rhs.log_scale.is_finite() {
            return Self::zero(self.k);
        }
        if self.terms.len() == 1 && rhs.terms.len() == 1 {
            let (la, ca) = self.terms[0];
            let (lb, cb) = rhs.terms[0];
            let (lp, ph) = la.mul_with_phase(lb);
            let c = ca * cb * I_POW[ph as usize];
            let n = c.norm();
            if n == 0.0 {
                return Self::zero(self.k);
            }
            let mut terms = SmallVec::new();
            terms.push((lp, c / n));
            return Self {
                k: self.k,
                terms,
                log_scale: self.log_scale + rhs.log_scale + n.ln(),
            };
        }

        let mut acc: SmallVec<[(LogicalPauli, Complex64); 128]> = SmallVec::new();
        let mut max_term = 0.0f64;
        for &(la, ca) in &self.terms {
            if ca.norm() < 1e-16 {
                continue;
            }
            for &(lb, cb) in &rhs.terms {
                let prod_c = ca * cb;
                if prod_c.norm() < 1e-16 {
                    continue;
                }
                let (lp, ph) = la.mul_with_phase(lb);
                let contrib = prod_c * I_POW[ph as usize];
                if let Some((_, slot)) = acc.iter_mut().find(|(p, _)| *p == lp) {
                    *slot += contrib;
                } else {
                    acc.push((lp, contrib));
                }
            }
        }

        for &(_, c) in &acc {
            max_term = max_term.max(c.norm());
        }
        if max_term == 0.0 || !max_term.is_finite() {
            return Self::zero(self.k);
        }
        let cutoff = 1e-15 * max_term;
        acc.retain(|(_, c)| c.norm() > cutoff);

        let norm_sq: f64 = acc.iter().map(|(_, c)| c.norm_sqr()).sum();
        if norm_sq == 0.0 {
            return Self::zero(self.k);
        }
        let norm = norm_sq.sqrt();
        let inv = 1.0 / norm;
        let mut terms: SmallVec<[(LogicalPauli, Complex64); 64]> = SmallVec::new();
        for (lp, c) in acc {
            terms.push((lp, c * inv));
        }
        Self {
            k: self.k,
            terms,
            log_scale: self.log_scale + rhs.log_scale + norm.ln(),
        }
    }

    /// Materialize the `2x2` matrix and log scale for a `k = 1` logical Kraus operator.
    pub fn to_mat2(&self) -> ([[Complex64; 2]; 2], f64) {
        debug_assert_eq!(self.k, 1);
        let mut m = [[ZERO; 2]; 2];
        if !self.log_scale.is_finite() {
            return (m, f64::NEG_INFINITY);
        }
        for &(lp, c) in &self.terms {
            match lp.get(0) {
                PAULI_I => {
                    m[0][0] += c;
                    m[1][1] += c;
                }
                PAULI_X => {
                    m[0][1] += c;
                    m[1][0] += c;
                }
                PAULI_Y => {
                    m[0][1] += Complex64::new(0.0, -1.0) * c;
                    m[1][0] += Complex64::new(0.0, 1.0) * c;
                }
                PAULI_Z => {
                    m[0][0] += c;
                    m[1][1] -= c;
                }
                _ => {}
            }
        }
        (m, self.log_scale)
    }

    pub(crate) fn apply_to_sparse_ket(
        &self,
        psi: &[(usize, Complex64)],
    ) -> (SmallVec<[(usize, Complex64); 128]>, f64) {
        if !self.log_scale.is_finite() || self.terms.is_empty() || psi.is_empty() {
            return (SmallVec::new(), f64::NEG_INFINITY);
        }
        let mut out: SmallVec<[(usize, Complex64); 128]> = SmallVec::new();
        for &(lp, coeff) in &self.terms {
            let x_mask = lp.x_bits as usize;
            let z_mask = lp.z_bits as usize;
            let y_count = (x_mask & z_mask).count_ones() as u8;
            let scaled = coeff * I_POW[(y_count & 3) as usize];
            for &(in_idx, amp) in psi {
                let sign_odd = (in_idx & z_mask).count_ones() & 1 != 0;
                let out_idx = in_idx ^ x_mask;
                let c = if sign_odd {
                    -(scaled * amp)
                } else {
                    scaled * amp
                };
                if let Some((_, slot)) = out.iter_mut().find(|(idx, _)| *idx == out_idx) {
                    *slot += c;
                } else {
                    out.push((out_idx, c));
                }
            }
        }
        let norm_sq: f64 = out.iter().map(|(_, a)| a.norm_sqr()).sum();
        if norm_sq <= 0.0 || !norm_sq.is_finite() {
            return (SmallVec::new(), f64::NEG_INFINITY);
        }
        let norm = norm_sq.sqrt();
        let inv = 1.0 / norm;
        for (_, a) in &mut out {
            *a *= inv;
        }
        (out, self.log_scale + norm.ln())
    }

    /// Exact log Born probability `ln(<psi| K^dag K |psi>)` for a sparse logical input ket.
    pub fn log_born_prob_sparse(&self, psi: &[(usize, Complex64)]) -> f64 {
        let (_, log_norm) = self.apply_to_sparse_ket(psi);
        if log_norm.is_finite() {
            2.0 * log_norm
        } else {
            f64::NEG_INFINITY
        }
    }

    /// Apply this operator to a dense `2^k` logical statevector, returning `(ket, log_norm)`.
    pub fn apply_to_dense_ket(&self, src: &[Complex64]) -> (Vec<Complex64>, f64) {
        let dim = 1usize << self.k;
        debug_assert_eq!(src.len(), dim);
        let mut dst = vec![ZERO; dim];
        if !self.log_scale.is_finite() {
            return (dst, f64::NEG_INFINITY);
        }
        for &(lp, coeff) in &self.terms {
            lp.apply_add_to_state(self.k, coeff, src, &mut dst);
        }
        let norm_sq: f64 = dst.iter().map(|z| z.norm_sqr()).sum();
        if norm_sq <= 0.0 || !norm_sq.is_finite() {
            return (dst, f64::NEG_INFINITY);
        }
        let norm = norm_sq.sqrt();
        let inv = 1.0 / norm;
        for z in &mut dst {
            *z *= inv;
        }
        (dst, self.log_scale + norm.ln())
    }
}

#[cfg(test)]
pub(crate) fn apply_logical_t_teleportation_dense(
    k: usize,
    psi: &[Complex64],
    target_l: usize,
    meas_outcome: u8,
) -> (Vec<Complex64>, f64) {
    let dim = 1usize << k;
    debug_assert_eq!(psi.len(), dim);
    debug_assert!(target_l < k);
    let bit = 1usize << target_l;
    let e_pi4 = Complex64::new(
        std::f64::consts::FRAC_PI_4.cos(),
        std::f64::consts::FRAC_PI_4.sin(),
    );
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;

    let mut out = vec![ZERO; dim];
    for (x, &amp) in psi.iter().enumerate() {
        let is_one = (x & bit) != 0;
        let v = match (meas_outcome & 1, is_one) {
            (0, false) => amp * inv_sqrt2,
            (0, true) => amp * e_pi4 * inv_sqrt2,
            (1, false) => amp * e_pi4 * inv_sqrt2,
            (1, true) => amp * inv_sqrt2,
            _ => unreachable!(),
        };
        out[x] = if (meas_outcome & 1) == 1 && is_one {
            v * Complex64::new(0.0, 1.0)
        } else {
            v
        };
    }

    let prob: f64 = out.iter().map(|z| z.norm_sqr()).sum();
    if prob > 0.0 {
        let inv = 1.0 / prob.sqrt();
        for z in &mut out {
            *z *= inv;
        }
    }
    (out, prob)
}

#[derive(Debug, Clone)]
pub(crate) struct KrausSegmentTree {
    pub len: usize,
    pub size: usize,
    nodes: Vec<SparseLogicalKraus>,
}

impl KrausSegmentTree {
    pub fn build(k: usize, leaves: &[SparseLogicalKraus]) -> Self {
        let len = leaves.len();
        let size = len.max(1).next_power_of_two();
        let mut nodes = vec![SparseLogicalKraus::identity(k); 2 * size];
        for (i, leaf) in leaves.iter().enumerate() {
            nodes[size + i] = leaf.clone();
        }
        for i in (1..size).rev() {
            nodes[i] = nodes[2 * i + 1].mul(&nodes[2 * i]);
        }
        Self { len, size, nodes }
    }

    pub fn update(&mut self, idx: usize, leaf: SparseLogicalKraus) {
        debug_assert!(idx < self.len);
        let mut pos = self.size + idx;
        self.nodes[pos] = leaf;
        pos >>= 1;
        while pos >= 1 {
            self.nodes[pos] = self.nodes[2 * pos + 1].mul(&self.nodes[2 * pos]);
            pos >>= 1;
        }
    }

    #[inline]
    pub fn leaf(&self, idx: usize) -> &SparseLogicalKraus {
        &self.nodes[self.size + idx]
    }

    #[inline]
    pub fn total(&self) -> &SparseLogicalKraus {
        &self.nodes[1]
    }
}

/// Summary diagnostics from evaluating one round's sparse logical Kraus operator.
#[derive(Debug, Clone, Copy)]
pub struct RoundEvalStats {
    pub leading_amp: ScaledComplex,
    pub kappa_kp: f64,
    pub tw_core: usize,
    pub active_core_frac: f64,
    pub treewidth_exceeded: bool,
    pub delta_pade: f64,
    pub d_ly: f64,
    pub pole_on_contour: bool,
}

impl Default for RoundEvalStats {
    fn default() -> Self {
        Self {
            leading_amp: ScaledComplex::ZERO,
            kappa_kp: 0.0,
            tw_core: 0,
            active_core_frac: 0.0,
            treewidth_exceeded: false,
            delta_pade: 0.0,
            d_ly: f64::INFINITY,
            pole_on_contour: false,
        }
    }
}

pub(crate) fn sound_coset_log_ub(noise: &CoherentRoundNoise, tau: &[u8]) -> (f64, f64) {
    let mut tx_max = 1e-15f64;
    let mut ty_max = 1e-15f64;
    let mut tz_max = 1e-15f64;
    let mut max_1q_flip = 0.0f64;
    for q in 0..tau.len() {
        let c0 = noise.u_pauli[q][PAULI_I as usize].norm().max(1e-30);
        let rx = noise.u_pauli[q][PAULI_X as usize].norm() / c0;
        let ry = noise.u_pauli[q][PAULI_Y as usize].norm() / c0;
        let rz = noise.u_pauli[q][PAULI_Z as usize].norm() / c0;
        if rx > tx_max {
            tx_max = rx;
        }
        if ry > ty_max {
            ty_max = ry;
        }
        if rz > tz_max {
            tz_max = rz;
        }
        max_1q_flip = max_1q_flip.max(rx).max(ry).max(rz);
    }
    let max_kappa = noise
        .bonds
        .iter()
        .map(|b| b.kappa.norm())
        .fold(0.0f64, f64::max);
    let pair_z = max_kappa.max(tz_max * tz_max).clamp(1e-30, 0.999);
    let tz_iso = tz_max.max(max_kappa).clamp(1e-15, 0.999);
    let ln_x = tx_max.clamp(1e-15, 0.999).ln();
    let ln_y = ty_max.clamp(1e-15, 0.999).ln();
    let ln_pair_z = pair_z.ln();
    let ln_z_iso = tz_iso.ln();

    let mut log_ub = 0.0f64;
    let mut n_z_paired = 0usize;
    let mut n_z_iso = 0usize;
    for (q, &p) in tau.iter().enumerate() {
        match p {
            PAULI_X => log_ub += ln_x,
            PAULI_Y => log_ub += ln_y,
            PAULI_Z => {
                let has_z_bond_nb = noise.qubit_bonds_desc[q].iter().any(|&(e, _)| {
                    let b = &noise.bonds[e];
                    let other = if b.u == q { b.v } else { b.u };
                    tau[other] == PAULI_Z || tau[other] == PAULI_Y
                });
                if has_z_bond_nb {
                    n_z_paired += 1;
                } else {
                    n_z_iso += 1;
                }
            }
            _ => {}
        }
    }
    log_ub += ((n_z_paired / 2) as f64) * ln_pair_z;
    log_ub += ((n_z_iso + (n_z_paired & 1)) as f64) * ln_z_iso;
    (log_ub, max_1q_flip)
}

/// Filter `active_cosets` to those not exponentially suppressed relative to `e_star_slice`
/// in the gapped regime, returning `(kept_cosets, omitted_l2_rel_bound)`.
pub(crate) fn filter_significant_cosets(
    code: &StabilizerCode,
    noise: &CoherentRoundNoise,
    e_star_slice: &[u8],
    active_cosets: &[LogicalPauli],
) -> (Vec<LogicalPauli>, f64) {
    let (e_log_ub, max_1q_flip) = sound_coset_log_ub(noise, e_star_slice);
    if max_1q_flip >= 0.1 || code.d <= 3 {
        return (active_cosets.to_vec(), 0.0);
    }
    let cutoff = if code.k == 1 && code.d >= 5 {
        -13.8
    } else {
        -18.0
    };
    let e_op = pauli_from_slice(code.n, e_star_slice);
    let mut tau = vec![PAULI_I; code.n];
    let mut kept = Vec::with_capacity(active_cosets.len());
    let mut omitted_sq = 0.0f64;
    for &bar_lp in active_cosets {
        if bar_lp == LogicalPauli::IDENTITY {
            kept.push(bar_lp);
            continue;
        }
        let lp_op = code.logical_pauli_op(bar_lp);
        let prod = lp_op.mul(&e_op);
        for (q, slot) in tau.iter_mut().enumerate() {
            *slot = prod.get(q);
        }
        let (t_log_ub, _) = sound_coset_log_ub(noise, &tau);
        let rel_log_ub = t_log_ub - e_log_ub;
        if rel_log_ub >= cutoff {
            kept.push(bar_lp);
        } else {
            omitted_sq += (2.0 * rel_log_ub).exp();
        }
    }
    (kept, omitted_sq.sqrt())
}

/// Evaluate one round's sparse logical Kraus operator for witness `e_star_slice`, input
/// syndrome `s_in`, and cosets `active_cosets` relative to `e_star_slice`.
#[allow(clippy::too_many_arguments)]
pub fn eval_round_sparse_kraus(
    code: &StabilizerCode,
    noise: &CoherentRoundNoise,
    topo: &PolymerTopology,
    s_in: &[u8],
    e_star_slice: &[u8],
    active_cosets: &[LogicalPauli],
    config: &UrsellConfig,
    scratch: &mut UrsellScratch,
) -> (SparseLogicalKraus, RoundEvalStats) {
    let e_op = pauli_from_slice(code.n, e_star_slice);
    let decomp = code.decompose_witness(&e_op);

    let mut sin_dot_astar = 0u8;
    for (pos, &bit) in decomp.alpha_indep.iter().enumerate() {
        if bit != 0 {
            sin_dot_astar ^= s_in[code.indep_indices[pos]] & 1;
        }
    }
    let sin_phase = if sin_dot_astar != 0 { 2u8 } else { 0u8 };

    let mut raw: SmallVec<[(LogicalPauli, ScaledComplex); 64]> = SmallVec::new();
    let mut stats = RoundEvalStats::default();
    let mut tau = vec![PAULI_I; code.n];
    let (e_log_ub, max_1q_flip) = sound_coset_log_ub(noise, e_star_slice);

    for &bar_lp in active_cosets {
        let (bar_l, prod_phase) = bar_lp.mul_with_phase(decomp.logical);
        let eta_phase = (4 - prod_phase) & 3;

        let mut rel_log_ub = 0.0f64;
        let total_phase = if bar_lp == LogicalPauli::IDENTITY {
            tau.copy_from_slice(e_star_slice);
            (decomp.omega_phase + eta_phase + sin_phase) & 3
        } else {
            let lp_op = code.logical_pauli_op(bar_lp);
            let prod = lp_op.mul(&e_op);
            for (q, slot) in tau.iter_mut().enumerate() {
                *slot = prod.get(q);
            }
            if max_1q_flip < 0.1 && code.d >= 5 {
                let (t_log_ub, _) = sound_coset_log_ub(noise, &tau);
                rel_log_ub = t_log_ub - e_log_ub;
                if rel_log_ub < -18.0 {
                    continue;
                }
            }
            (decomp.omega_phase + eta_phase + sin_phase + prod.phase) & 3
        };

        let mut coset_cfg = *config;
        if bar_lp != LogicalPauli::IDENTITY && rel_log_ub < -6.0 {
            coset_cfg.force_pade = false;
        }
        let out: CosetEvalOutput = eval_coset_amplitude(
            code,
            noise,
            topo,
            s_in,
            &tau,
            total_phase,
            &coset_cfg,
            scratch,
        );
        if bar_lp == LogicalPauli::IDENTITY {
            stats.leading_amp = out.amplitude;
        }
        let is_significant = bar_lp == LogicalPauli::IDENTITY
            || (stats.leading_amp.is_zero() && rel_log_ub >= -9.21)
            || (!out.amplitude.is_zero()
                && out.amplitude.log_scale >= stats.leading_amp.log_scale - 9.21);
        if is_significant {
            stats.kappa_kp = stats.kappa_kp.max(out.kappa_kp);
            stats.delta_pade = stats.delta_pade.max(out.delta_pade);
            if out.d_ly < stats.d_ly {
                stats.d_ly = out.d_ly;
            }
            stats.pole_on_contour |= out.pole_on_contour;
            stats.tw_core = stats.tw_core.max(out.tw_core);
            stats.active_core_frac = stats.active_core_frac.max(out.active_core_frac);
            stats.treewidth_exceeded |= out.treewidth_exceeded;
        }
        raw.push((bar_l, out.amplitude));
    }

    let kraus = SparseLogicalKraus::from_scaled_terms(code.k, &raw);
    (kraus, stats)
}

pub(crate) fn pauli_from_slice(n: usize, slice: &[u8]) -> PauliOp {
    let mut op = PauliOp::identity(n);
    for (q, &p) in slice.iter().enumerate() {
        if p != PAULI_I {
            op.set(q, p);
        }
    }
    op
}

pub(crate) fn reduced_density_qubit0(psi: &[(usize, Complex64)]) -> [[Complex64; 2]; 2] {
    let mut rho = [[ZERO; 2]; 2];
    for &(i, ai) in psi {
        let bi = i & 1;
        let rest_i = i >> 1;
        for &(j, aj) in psi {
            if (j >> 1) == rest_i {
                let bj = j & 1;
                rho[bi][bj] += ai * aj.conj();
            }
        }
    }
    rho
}
