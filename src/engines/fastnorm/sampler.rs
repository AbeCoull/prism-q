//! Sequential FastNorm Born sampler over Chained-Cat stabilizer decompositions.

use std::f64::consts::FRAC_1_SQRT_2;

use num_complex::Complex64;
use rand::{Rng, RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;

use super::cat::chained_cat_magic_states;
use super::equatorial::{EquatorialState, equatorial_overlap_both, equatorial_overlap_single};
use super::qstate::{QOp, QState};
use super::{
    FastNormConfig, MAX_FASTNORM_T, MAX_FASTNORM_TERMS, MAX_TAIL_QUBITS, PHASE4_LUT,
    chained_cat_term_count,
};
use crate::circuit::Circuit;
use crate::engines::clifford_register::{
    ProductGauge, RegisterGate, RegisterPauli, bit, diagonalize_plan, measured_rows,
};
use crate::error::Result;
use crate::limits::ResolvedLimits;

#[derive(Clone, Copy)]
enum BranchKind {
    OnlyZero,
    OnlyOne,
    Both,
}

/// Terminal Clifford+T Born sampler backed by Chained-Cat stabilizer decomposition and
/// FastNorm sequential estimation.
pub(crate) struct FastNormSampler {
    /// Compiled `k`-qubit Q-form stabilizer terms for the diagonalized register state.
    terms: Vec<QState>,
    /// Total active register qubits (`k`).
    register_width: usize,
    /// Independent measured register rows (`r <= k`), placed at qubits `0..r`.
    measured_rank: usize,
    /// Classical bit keys XORed when uniform coin row `i` draws 1.
    coin_keys: Vec<Vec<u64>>,
    /// Classical bit keys XORed when measured register qubit `j` draws 1 (`len == r`).
    reg_keys: Vec<Vec<u64>>,
    /// Base classical bit vector (fixed rows and diagonalization sign flips).
    base: Vec<u64>,
    num_classical_bits: usize,
    config: FastNormConfig,
}

/// Memory budget derived from `limits`, ignoring overrides that only tighten
/// `max_statevector_qubits` because stabilizer-rank paths bypass the dense statevector cap.
fn fastnorm_memory_budget(limits: &ResolvedLimits) -> u128 {
    let sv_bytes = 16u128 << limits.statevector_qubits.value.min(60);
    let sparse_bytes = 64u128 << limits.sparse_qubits.value.min(58);
    sv_bytes.max(sparse_bytes)
}

/// Estimated RAM in bytes for a Chained-Cat expansion with `chi` terms.
pub(crate) fn estimate_fastnorm_bytes(chi: usize) -> u128 {
    (chi as u128) * (std::mem::size_of::<QState>() as u128)
}

impl FastNormSampler {
    /// Check without building Q-form terms whether `circuit` (lowered to Clifford+T,
    /// terminal measurements only, no resets) fits the FastNorm term and memory budgets.
    pub(crate) fn can_compile(circuit: &Circuit, limits: &ResolvedLimits) -> bool {
        let mut measures = Vec::new();
        let Ok(Some(gauge)) =
            ProductGauge::walk(circuit, MAX_FASTNORM_T, MAX_FASTNORM_T, &mut measures)
        else {
            return false;
        };
        let t_eff = gauge.register.width + gauge.excess.len();
        if t_eff > MAX_FASTNORM_T {
            return false;
        }
        let Some(chi) = chained_cat_term_count(t_eff) else {
            return false;
        };
        chi <= MAX_FASTNORM_TERMS && estimate_fastnorm_bytes(chi) <= fastnorm_memory_budget(limits)
    }

    /// Compile `circuit` (already lowered to Clifford+T) with default FastNorm settings,
    /// returning `Ok(None)` when the active T count, term count, or memory budget declines.
    pub(crate) fn compile(circuit: &Circuit, limits: &ResolvedLimits) -> Result<Option<Self>> {
        Self::compile_with_config(circuit, limits, FastNormConfig::default())
    }

    /// Compile `circuit` with explicit FastNorm parameters.
    pub(crate) fn compile_with_config(
        circuit: &Circuit,
        limits: &ResolvedLimits,
        config: FastNormConfig,
    ) -> Result<Option<Self>> {
        debug_assert!(config.num_samples >= 1);
        debug_assert!(config.tail_qubits <= MAX_TAIL_QUBITS);

        let mut measures = Vec::new();
        let Some(gauge) =
            ProductGauge::walk(circuit, MAX_FASTNORM_T, MAX_FASTNORM_T, &mut measures)?
        else {
            return Ok(None);
        };
        let k = gauge.register.width;
        let e = gauge.excess.len();
        let t_eff = k + e;
        if t_eff > MAX_FASTNORM_T {
            return Ok(None);
        }
        let Some(chi) = chained_cat_term_count(t_eff) else {
            return Ok(None);
        };
        if chi > MAX_FASTNORM_TERMS || estimate_fastnorm_bytes(chi) > fastnorm_memory_budget(limits)
        {
            return Ok(None);
        }

        let words = circuit.num_classical_bits.div_ceil(64).max(1);
        let measured = measured_rows(&gauge.register.prefix, &gauge.register.slot, &measures);

        let mut writer = vec![usize::MAX; circuit.num_classical_bits];
        for &(q, cb) in &measures {
            writer[cb] = measured.row_of_qubit[q];
        }
        let row_keys: Vec<Vec<u64>> = measured
            .inverse
            .iter()
            .map(|column| {
                let mut key = vec![0u64; words];
                for (cb, &row) in writer.iter().enumerate() {
                    if row != usize::MAX && bit(column, row) {
                        key[cb >> 6] |= 1u64 << (cb & 63);
                    }
                }
                key
            })
            .collect();

        let mut coin_keys = Vec::new();
        let mut base = vec![0u64; words];
        let mut reg_rows: Vec<(usize, RegisterPauli)> = Vec::new();
        for (r, &is_uniform) in measured.uniform.iter().enumerate() {
            if is_uniform {
                coin_keys.push(row_keys[r].clone());
            } else {
                reg_rows.push((r, gauge.register.restrict(&measured.rows[r])));
            }
        }

        // GF(2) reduction of register rows, mirroring TerminalSampler::reduce.
        let mut row_keys_mut = row_keys;
        let mut independent: Vec<usize> = Vec::new();
        for column in 0..2 * k {
            let has = |p: &RegisterPauli| {
                let word = if column < k { p.x } else { p.z };
                (word >> (column % k.max(1))) & 1 == 1
            };
            let Some(pivot) =
                (0..reg_rows.len()).find(|&i| !independent.contains(&i) && has(&reg_rows[i].1))
            else {
                continue;
            };
            independent.push(pivot);
            let pivot_pauli = reg_rows[pivot].1;
            let pivot_row = reg_rows[pivot].0;
            for (i, (r, pauli)) in reg_rows.iter_mut().enumerate() {
                if i != pivot && has(pauli) {
                    *pauli = pauli.mul(pivot_pauli);
                    let src = row_keys_mut[*r].clone();
                    for (d, s) in row_keys_mut[pivot_row].iter_mut().zip(&src) {
                        *d ^= s;
                    }
                }
            }
        }
        for (i, &(r, p)) in reg_rows.iter().enumerate() {
            if !independent.contains(&i) {
                debug_assert!(p.x == 0 && p.z == 0 && p.phase4 & 1 == 0);
                if p.phase4 == 2 {
                    for (b, s) in base.iter_mut().zip(&row_keys_mut[r]) {
                        *b ^= s;
                    }
                }
            }
        }

        let mut diag_rows: Vec<RegisterPauli> =
            independent.iter().map(|&i| reg_rows[i].1).collect();
        let measured_rank = diag_rows.len();
        let (diag_gates, pivots, flips) = diagonalize_plan(&mut diag_rows, measured_rank, k);

        let mut reg_keys = Vec::with_capacity(measured_rank);
        for ((&i, flip), _) in independent.iter().zip(&flips).zip(&pivots) {
            let key = &row_keys_mut[reg_rows[i].0];
            if *flip {
                for (b, s) in base.iter_mut().zip(key) {
                    *b ^= s;
                }
            }
            reg_keys.push(key.clone());
        }

        if measured_rank == 0 {
            return Ok(Some(Self {
                terms: Vec::new(),
                register_width: k,
                measured_rank: 0,
                coin_keys,
                reg_keys,
                base,
                num_classical_bits: circuit.num_classical_bits,
                config,
            }));
        }

        // Permute register slots so measured pivots sit on qubits 0..measured_rank.
        let mut perm = vec![usize::MAX; k];
        for (new_idx, &old_pivot) in pivots.iter().enumerate() {
            perm[old_pivot] = new_idx;
        }
        let mut next_free = measured_rank;
        for slot in &mut perm {
            if *slot == usize::MAX {
                *slot = next_free;
                next_free += 1;
            }
        }

        let ops = build_compiled_ops(&gauge, &diag_gates, &perm);
        let raw_terms = chained_cat_magic_states(t_eff);

        #[cfg(feature = "parallel")]
        let terms: Vec<QState> = if raw_terms.len() >= 64 {
            use rayon::prelude::*;
            raw_terms
                .into_par_iter()
                .filter_map(|mut term| term.apply_ops(&ops).then_some(term))
                .collect()
        } else {
            raw_terms
                .into_iter()
                .filter_map(|mut term| term.apply_ops(&ops).then_some(term))
                .collect()
        };

        #[cfg(not(feature = "parallel"))]
        let terms: Vec<QState> = raw_terms
            .into_iter()
            .filter_map(|mut term| term.apply_ops(&ops).then_some(term))
            .collect();

        Ok(Some(Self {
            terms,
            register_width: k,
            measured_rank,
            coin_keys,
            reg_keys,
            base,
            num_classical_bits: circuit.num_classical_bits,
            config,
        }))
    }

    #[cfg(test)]
    pub(crate) fn term_count(&self) -> usize {
        self.terms.len()
    }

    #[cfg(test)]
    pub(crate) fn register_width(&self) -> usize {
        self.register_width
    }

    #[cfg(test)]
    pub(crate) fn estimated_memory_bytes(&self) -> usize {
        self.terms.len() * std::mem::size_of::<QState>()
    }

    /// Draw `num_shots` classical bitstrings using one deterministic ChaCha8 substream per
    /// shot (`stream = shot_idx + 2`), independent of thread count and total shot count.
    pub(crate) fn sample(&self, num_shots: usize, seed: u64) -> Vec<Vec<bool>> {
        let mut shots = vec![Vec::new(); num_shots];

        #[cfg(feature = "parallel")]
        if num_shots >= 2 && self.measured_rank > 0 {
            use rayon::prelude::*;
            shots.par_iter_mut().enumerate().for_each(|(idx, out)| {
                let mut rng = ChaCha8Rng::seed_from_u64(seed);
                rng.set_stream(idx as u64 + 2);
                *out = self.sample_one(&mut rng);
            });
            return shots;
        }

        for (idx, out) in shots.iter_mut().enumerate() {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            rng.set_stream(idx as u64 + 2);
            *out = self.sample_one(&mut rng);
        }
        shots
    }

    fn sample_one(&self, rng: &mut ChaCha8Rng) -> Vec<bool> {
        let mut key = self.base.clone();
        for coin_key in &self.coin_keys {
            if rng.next_u64() & 1 == 1 {
                for (k, c) in key.iter_mut().zip(coin_key) {
                    *k ^= c;
                }
            }
        }
        if self.measured_rank > 0 {
            let reg_bits = self.sample_register_bits(rng);
            for (j, reg_key) in self.reg_keys.iter().enumerate() {
                if (reg_bits >> j) & 1 == 1 {
                    for (k, r) in key.iter_mut().zip(reg_key) {
                        *k ^= r;
                    }
                }
            }
        }
        (0..self.num_classical_bits)
            .map(|cb| (key[cb >> 6] >> (cb & 63)) & 1 == 1)
            .collect()
    }

    /// Sequentially sample bits `0..self.measured_rank` of the `k`-qubit register state.
    fn sample_register_bits(&self, rng: &mut ChaCha8Rng) -> u64 {
        let k = self.register_width;
        let r = self.measured_rank;
        let mut cur = self.terms.clone();
        let mut next = Vec::with_capacity(cur.len());
        let mut kinds = Vec::with_capacity(cur.len());
        let mut outcome_bits = 0u64;

        for q in 0..r {
            let rem = k - q;
            if rem <= self.config.tail_qubits {
                let tail = sample_dense_tail(&cur, q, rem, rng);
                let take = r - q;
                let take_mask = (1u64 << take) - 1;
                outcome_bits |= (tail & take_mask) << q;
                return outcome_bits;
            }

            // Prepare every active term in place for bit q so the b=0/b=1 FastNorm step
            // shares G^T M_theta G and the winning projection costs O(1) per term.
            kinds.clear();
            let mut has_zero = false;
            let mut has_one = false;
            for term in &mut cur {
                if term.pivot_bit_to_last(q) {
                    kinds.push(BranchKind::Both);
                    has_zero = true;
                    has_one = true;
                } else if (term.h >> q) & 1 == 0 {
                    kinds.push(BranchKind::OnlyZero);
                    has_zero = true;
                } else {
                    kinds.push(BranchKind::OnlyOne);
                    has_one = true;
                }
            }

            let chosen = if !has_zero {
                true
            } else if !has_one {
                false
            } else if q + 1 == k {
                // Single qubit left: exact norm without random equatorial states.
                let mut a0 = Complex64::new(0.0, 0.0);
                let mut a1 = Complex64::new(0.0, 0.0);
                for (term, &kind) in cur.iter().zip(&kinds) {
                    match kind {
                        BranchKind::OnlyZero => a0 += term.coeff,
                        BranchKind::OnlyOne => a1 += term.coeff,
                        BranchKind::Both => {
                            let c0 = term.coeff * FRAC_1_SQRT_2;
                            let c1 = c0 * PHASE4_LUT[usize::from(term.get_l(0))];
                            if (term.h >> q) & 1 == 0 {
                                a0 += c0;
                                a1 += c1;
                            } else {
                                a0 += c1;
                                a1 += c0;
                            }
                        }
                    }
                }
                let p0 = a0.norm_sqr();
                let p1 = a1.norm_sqr();
                let total = p0 + p1;
                if total <= 0.0 {
                    rng.random_bool(0.5)
                } else {
                    rng.random::<f64>() < (p1 / total).clamp(0.0, 1.0)
                }
            } else {
                let rem_mask = ((1u64 << k) - 1) & !((1u64 << (q + 1)) - 1);
                let mut p0 = 0.0f64;
                let mut p1 = 0.0f64;
                for _ in 0..self.config.num_samples {
                    let theta = EquatorialState::sample(rng, q + 1, k);
                    let mut sum0 = Complex64::new(0.0, 0.0);
                    let mut sum1 = Complex64::new(0.0, 0.0);
                    for (term, &kind) in cur.iter().zip(&kinds) {
                        match kind {
                            BranchKind::OnlyZero => {
                                sum0 += equatorial_overlap_single(term, &theta, rem_mask);
                            }
                            BranchKind::OnlyOne => {
                                sum1 += equatorial_overlap_single(term, &theta, rem_mask);
                            }
                            BranchKind::Both => {
                                let (v0, v1) = equatorial_overlap_both(term, q, &theta, rem_mask);
                                sum0 += v0;
                                sum1 += v1;
                            }
                        }
                    }
                    p0 += sum0.norm_sqr();
                    p1 += sum1.norm_sqr();
                }
                let total = p0 + p1;
                if total <= 0.0 {
                    rng.random_bool(0.5)
                } else {
                    rng.random::<f64>() < (p1 / total).clamp(0.0, 1.0)
                }
            };

            if chosen {
                outcome_bits |= 1u64 << q;
            }

            // Project onto the chosen bit and rescale so surviving norms stay O(1).
            next.clear();
            let mut max_abs = 0.0f64;
            for (mut term, &kind) in cur.drain(..).zip(&kinds) {
                match (kind, chosen) {
                    (BranchKind::OnlyZero, false) | (BranchKind::OnlyOne, true) => {
                        term.h &= !(1u64 << q);
                        max_abs = max_abs.max(term.coeff.norm());
                        next.push(term);
                    }
                    (BranchKind::Both, b) => {
                        term.project_pivoted_last(q, b);
                        term.h &= !(1u64 << q);
                        max_abs = max_abs.max(term.coeff.norm());
                        next.push(term);
                    }
                    _ => {}
                }
            }
            if max_abs > 0.0 && !(1e-6..=1e6).contains(&max_abs) {
                let inv = 1.0 / max_abs;
                for term in &mut next {
                    term.coeff *= inv;
                }
            }
            std::mem::swap(&mut cur, &mut next);
        }

        outcome_bits
    }

    /// Exact classical distribution over `2^num_classical_bits` entries for small validation
    /// circuits (`k <= 16`).
    #[cfg(test)]
    pub(crate) fn exact_distribution(&self) -> Vec<f64> {
        let k = self.register_width;
        assert!(k <= 16 && self.num_classical_bits <= 16);
        let r = self.measured_rank;
        let reg_dist = if r == 0 {
            vec![1.0f64]
        } else {
            let mut amps = vec![Complex64::new(0.0, 0.0); 1 << k];
            for term in &self.terms {
                term.accumulate_dense(k, &mut amps);
            }
            let mut d = vec![0.0f64; 1 << r];
            let r_mask = (1usize << r) - 1;
            for (idx, a) in amps.iter().enumerate() {
                d[idx & r_mask] += a.norm_sqr();
            }
            d
        };
        let base_idx = self.base[0] as usize;
        let mut dist = vec![0.0f64; 1 << self.num_classical_bits];
        let coin_weight = 0.5_f64.powi(self.coin_keys.len() as i32);
        for (reg_bits, &p) in reg_dist.iter().enumerate() {
            if p == 0.0 {
                continue;
            }
            let mut key = base_idx;
            for (j, rk) in self.reg_keys.iter().enumerate() {
                if (reg_bits >> j) & 1 == 1 {
                    key ^= rk[0] as usize;
                }
            }
            for c_mask in 0..(1usize << self.coin_keys.len()) {
                let mut ckey = key;
                for (ci, ck) in self.coin_keys.iter().enumerate() {
                    if (c_mask >> ci) & 1 == 1 {
                        ckey ^= ck[0] as usize;
                    }
                }
                dist[ckey] += p * coin_weight;
            }
        }
        dist
    }
}

/// Exact dense contraction of the remaining `rem <= MAX_TAIL_QUBITS` qubits into a stack
/// buffer, returning a sampled `rem`-bit outcome.
fn sample_dense_tail(terms: &[QState], shift: usize, rem: usize, rng: &mut ChaCha8Rng) -> u64 {
    let dim = 1usize << rem;
    let mut amps = [Complex64::new(0.0, 0.0); 1 << MAX_TAIL_QUBITS];
    let slice = &mut amps[..dim];
    for term in terms {
        term.accumulate_shifted(shift, rem, slice);
    }
    let mut total = 0.0f64;
    let mut cum = [0.0f64; 1 << MAX_TAIL_QUBITS];
    for (c, a) in cum[..dim].iter_mut().zip(slice.iter()) {
        total += a.norm_sqr();
        *c = total;
    }
    if total <= 0.0 {
        return rng.next_u64() & ((1u64 << rem) - 1);
    }
    let draw = rng.random::<f64>() * total;
    let idx = cum[..dim].partition_point(|&c| c <= draw).min(dim - 1);
    idx as u64
}

/// Compile anchor Cliffords, excess magic-state injection gadgets, and measurement
/// diagonalization into one flat operation list on qubits `0..(k + e)`.
fn build_compiled_ops(
    gauge: &ProductGauge,
    diag_gates: &[RegisterGate],
    perm: &[usize],
) -> Vec<QOp> {
    let k = gauge.register.width;
    let mut ops = Vec::with_capacity(k * 4 + gauge.excess.len() * 16 + diag_gates.len());

    // Anchors: each starts in |T>, mapped to {H, Z H, S H, Sdg H} |T>.
    for (old_b, &[_, one]) in gauge.anchors.iter().enumerate() {
        let q = perm[old_b];
        ops.push(QOp::H(q));
        if one.im == 0.0 {
            if one.re > 0.0 {
                ops.push(QOp::S(q));
            } else {
                ops.push(QOp::Sdg(q));
            }
        } else if one.im > 0.0 {
            ops.push(QOp::Z(q));
        }
    }

    // Excess rotations exp(-i theta R) via ancilla a = k + j in |T>, postselected on <0|.
    for (j, &(mut pauli, theta)) in gauge.excess.iter().enumerate() {
        let anc = k + j;
        if theta < 0.0 {
            pauli.phase4 = (pauli.phase4 + 2) & 3;
        }
        let mut px = 0u64;
        let mut pz = 0u64;
        for (old_b, &new_b) in perm.iter().enumerate() {
            if (pauli.x >> old_b) & 1 != 0 {
                px |= 1u64 << new_b;
            }
            if (pauli.z >> old_b) & 1 != 0 {
                pz |= 1u64 << new_b;
            }
        }
        let support = px | pz;
        if support == 0 {
            // Pure scalar phase: just postselect ancilla on <0| (projects |T> to 1/sqrt(2)).
            ops.push(QOp::ProjectZeroScaleSqrt2(anc));
            continue;
        }
        let pivot = support.trailing_zeros() as usize;
        // Map R -> (+-1) Z_pivot with V_R.
        let mut basis_ops: Vec<QOp> = Vec::new();
        let mut x_bits = px;
        while x_bits != 0 {
            let b = x_bits.trailing_zeros() as usize;
            x_bits &= x_bits - 1;
            if (pz >> b) & 1 != 0 {
                basis_ops.push(QOp::Sdg(b));
            }
            basis_ops.push(QOp::H(b));
        }
        let controls = support & !(1u64 << pivot);
        if controls != 0 {
            basis_ops.push(QOp::CxFan {
                controls,
                target: pivot,
            });
        }
        ops.extend_from_slice(&basis_ops);
        ops.push(QOp::Cx(pivot, anc));
        if pauli.phase4 == 2 {
            ops.push(QOp::X(anc));
        }
        // Undo V_R in reverse.
        for &op in basis_ops.iter().rev() {
            match op {
                QOp::Sdg(b) => ops.push(QOp::S(b)),
                other => ops.push(other),
            }
        }
        ops.push(QOp::ProjectZeroScaleSqrt2(anc));
    }

    // Diagonalizing Clifford W on the register, remapped through `perm`.
    for gate in diag_gates {
        match *gate {
            RegisterGate::H(b) => ops.push(QOp::H(perm[b])),
            RegisterGate::Sdg(b) => ops.push(QOp::Sdg(perm[b])),
            RegisterGate::CxFan { controls, target } => {
                let mut remapped = 0u64;
                let mut rest = controls;
                while rest != 0 {
                    let b = rest.trailing_zeros() as usize;
                    rest &= rest - 1;
                    remapped |= 1u64 << perm[b];
                }
                ops.push(QOp::CxFan {
                    controls: remapped,
                    target: perm[target],
                });
            }
        }
    }

    ops
}
